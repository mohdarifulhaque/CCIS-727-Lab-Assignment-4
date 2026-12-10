"""
prepare_data.py - builds the shared COCO 2017 subset used by EVERY model.

Steps (all deterministic with SEED = 42):
  1. Make sure COCO 2017 instance annotations exist (download the official
     annotation zip if allowed and missing).
  2. Candidate images = images that contain at least one NON-crowd instance of
     person / car / bicycle / dog / cat.
  3. Train split  : `train_size` images sampled from COCO train2017 candidates.
     Val / test   : one permutation of COCO val2017 candidates; the first
                    `val_size` ids -> val, the next `test_size` ids -> test.
     Because the test images come from val2017, COCO-pretrained checkpoints
     (Mask R-CNN, YOLO) were never trained on them.
     If `data.instructor_split_dir` is set, the instructor's id lists are used.
  4. Save split manifests (txt + json with the generation procedure).
  5. Download only the selected images (if missing).
  6. Write per-split COCO-format instance annotations with category ids
     remapped to 1..5 (crowd annotations are kept with iscrowd=1 so the COCO
     evaluator ignores them).
  7. Write per-split semantic masks (PNG, original resolution) with the policy
     documented in mask_utils.py.
  8. Export the same splits in Ultralytics YOLO-seg format (polygons).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .mask_utils import ann_to_mask, build_semantic_mask
from .utils import get_logger, save_json

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/{split}/{file}"
SPLITS = ["train", "val", "test"]
SOURCE = {"train": "train2017", "val": "val2017", "test": "val2017"}


# ---------------------------------------------------------------------------
def _ensure_annotations(cfg, log):
    ann_dir = cfg.coco_root / "annotations"
    need = [ann_dir / "instances_train2017.json", ann_dir / "instances_val2017.json"]
    if all(p.exists() for p in need):
        return need
    if not cfg["data"]["download_missing"]:
        raise FileNotFoundError(f"COCO annotations not found in {ann_dir}. Place "
                                "instances_train2017.json and instances_val2017.json there.")
    ann_dir.mkdir(parents=True, exist_ok=True)
    zpath = cfg.coco_root / "annotations_trainval2017.zip"
    if not zpath.exists():
        log.info(f"Downloading COCO annotations (~241 MB) from {ANN_URL}")
        urllib.request.urlretrieve(ANN_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for name in ["annotations/instances_train2017.json", "annotations/instances_val2017.json"]:
            log.info(f"Extracting {name}")
            with z.open(name) as src, open(cfg.coco_root / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return need


def _load(path):
    with open(path) as f:
        return json.load(f)


def _index(coco):
    imgs = {im["id"]: im for im in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    return imgs, anns


def _candidates(imgs, anns, cat_ids, min_area):
    out = []
    for iid in imgs:
        if any(a["category_id"] in cat_ids and not a.get("iscrowd", 0) and a["area"] >= min_area
               for a in anns.get(iid, [])):
            out.append(iid)
    return sorted(out)


def _download_one(args):
    url, dst = args
    if dst.exists() and dst.stat().st_size > 0:
        return True
    try:
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
        return True
    except Exception:
        return False


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
def prepare_dataset(cfg, force: bool = False):
    log = get_logger("prepare", cfg.logs_dir / "prepare_data.log")
    dcfg = cfg["data"]
    seed = cfg["project"]["seed"]
    done_flag = cfg.data_dir / "PREPARED.json"
    if done_flag.exists() and not force:
        log.info(f"Dataset already prepared ({done_flag}); use --force to rebuild.")
        return

    train_json, val_json = _ensure_annotations(cfg, log)
    log.info("Loading COCO annotations ...")
    sources = {"train2017": _load(train_json), "val2017": _load(val_json)}

    names = dcfg["coco_names"]
    name_to_cid = {c["name"]: c["id"] for c in sources["val2017"]["categories"]}
    cat_to_label = {name_to_cid[n]: i + 1 for i, n in enumerate(names)}
    log.info(f"Class mapping (COCO id -> label): {cat_to_label}")

    idx = {k: _index(v) for k, v in sources.items()}
    cand = {k: _candidates(*idx[k], set(cat_to_label), dcfg["min_instance_area"]) for k in idx}
    log.info(f"Candidates: train2017={len(cand['train2017'])}, val2017={len(cand['val2017'])}")

    # ---- split generation -------------------------------------------------
    if dcfg.get("instructor_split_dir"):
        sdir = Path(dcfg["instructor_split_dir"])
        splits = {s: [int(x) for x in (sdir / f"{s}.txt").read_text().split()] for s in SPLITS}
        procedure = f"Instructor-provided split files from {sdir}"
    else:
        rng = np.random.default_rng(seed)
        n_tr = min(dcfg["train_size"], len(cand["train2017"]))
        train = sorted(rng.choice(cand["train2017"], n_tr, replace=False).tolist())
        perm = rng.permutation(cand["val2017"]).tolist()
        n_va = min(dcfg["val_size"], len(perm))
        n_te = min(dcfg["test_size"], len(perm) - n_va)
        splits = {"train": train, "val": sorted(perm[:n_va]), "test": sorted(perm[n_va:n_va + n_te])}
        procedure = (f"numpy.random.default_rng({seed}); train = rng.choice(sorted train2017 "
                     f"candidates, {n_tr}, replace=False); then perm = rng.permutation(sorted "
                     f"val2017 candidates); val = perm[:{n_va}], test = perm[{n_va}:{n_va + n_te}]. "
                     "Candidate = image with >=1 non-crowd instance of a selected class.")
    assert not set(splits["val"]) & set(splits["test"]), "val/test overlap"

    for s in SPLITS:
        (cfg.split_dir / f"{s}.txt").write_text("\n".join(map(str, splits[s])) + "\n")

    # ---- download images ----------------------------------------------------
    jobs = []
    for s in SPLITS:
        src = SOURCE[s]
        (cfg.coco_root / src).mkdir(parents=True, exist_ok=True)
        imgs = idx[src][0]
        for iid in splits[s]:
            fn = imgs[iid]["file_name"]
            jobs.append((IMG_URL.format(split=src, file=fn), cfg.coco_root / src / fn))
    missing = [j for j in jobs if not j[1].exists()]
    if missing:
        if not dcfg["download_missing"]:
            raise FileNotFoundError(f"{len(missing)} images missing under {cfg.coco_root}")
        log.info(f"Downloading {len(missing)} missing images ...")
        with ThreadPoolExecutor(16) as ex:
            ok = list(ex.map(_download_one, missing))
        if not all(ok):
            raise RuntimeError(f"{ok.count(False)} image downloads failed; re-run to retry.")

    # ---- per-split annotation json + semantic masks + YOLO ----------------
    categories = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(names)]
    stats = {}
    for s in SPLITS:
        src = SOURCE[s]
        imgs, anns = idx[src]
        out_imgs, out_anns = [], []
        mdir = cfg.mask_dir / s
        mdir.mkdir(parents=True, exist_ok=True)
        inst_counter, crowd = Counter(), 0
        for iid in splits[s]:
            im = dict(imgs[iid])
            im["file_name"] = f"{src}/{im['file_name']}"       # relative to coco_root
            out_imgs.append({k: im[k] for k in ["id", "file_name", "height", "width"]})
            a_img = anns.get(iid, [])
            for a in a_img:
                if a["category_id"] not in cat_to_label:
                    continue
                b = dict(a)
                b["category_id"] = cat_to_label[a["category_id"]]
                out_anns.append(b)
                if a.get("iscrowd", 0):
                    crowd += 1
                else:
                    inst_counter[names[b["category_id"] - 1]] += 1
            mpath = mdir / f"{iid:012d}.png"
            if force or not mpath.exists():
                sem = build_semantic_mask(a_img, im["height"], im["width"], cat_to_label)
                cv2.imwrite(str(mpath), sem)
        coco_out = {"info": {"description": f"COCO2017 subset ({s}) for segmentation benchmark",
                             "source": src},
                    "images": out_imgs, "annotations": out_anns, "categories": categories}
        save_json(coco_out, cfg.ann_dir / f"instances_{s}.json")
        stats[s] = {"images": len(out_imgs), "source": src, "instances": dict(inst_counter),
                    "crowd_annotations": crowd}
        log.info(f"{s}: {stats[s]}")

    export_yolo(cfg, log)

    manifest = {
        "seed": seed, "procedure": procedure, "classes": dcfg["classes"],
        "coco_category_to_label": {str(k): v for k, v in cat_to_label.items()},
        "label_policy": {"0": "background incl. non-selected COCO classes",
                         "255": "ignore: crowd regions of selected classes; aug padding",
                         "overlap": "paint largest->smallest; smaller object wins"},
        "splits": stats,
        "split_files_md5": {s: _md5(cfg.split_dir / f"{s}.txt") for s in SPLITS},
    }
    save_json(manifest, cfg.split_dir / "split_manifest.json")
    save_json({"ok": True, **{s: len(splits[s]) for s in SPLITS}}, done_flag)
    log.info("Dataset preparation complete.")


# ---------------------------------------------------------------------------
def _polygon_for_yolo(ann, h, w):
    """Return ONE normalised polygon (N x 2) for an instance."""
    seg = ann["segmentation"]
    if isinstance(seg, list):
        polys = [np.array(p, dtype=np.float64).reshape(-1, 2) for p in seg if len(p) >= 6]
        if not polys:
            return None
        if len(polys) > 1:
            try:  # same strategy Ultralytics uses for its own COCO converter
                from ultralytics.data.converter import merge_multi_segment
                merged = merge_multi_segment([p.reshape(-1).tolist() for p in polys])
                poly = np.concatenate(merged, axis=0)
            except Exception:
                poly = max(polys, key=lambda p: cv2.contourArea(p.astype(np.float32)))
        else:
            poly = polys[0]
    else:  # RLE -> largest external contour
        m = ann_to_mask(ann, h, w)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        poly = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        if len(poly) < 3:
            return None
    poly = poly / np.array([w, h])
    return poly.clip(0, 1)


def export_yolo(cfg, log=None):
    """Write data/yolo/{images,labels}/{split} + data.yaml (class k -> label k+1)."""
    ydir = cfg.yolo_dir
    names = cfg["data"]["coco_names"]
    for s in SPLITS:
        coco = _load(cfg.ann_dir / f"instances_{s}.json")
        by_img = defaultdict(list)
        for a in coco["annotations"]:
            by_img[a["image_id"]].append(a)
        idir, ldir = ydir / "images" / s, ydir / "labels" / s
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        for im in coco["images"]:
            src = (cfg.coco_root / im["file_name"]).resolve()
            dst = idir / Path(im["file_name"]).name
            if not dst.exists():
                try:
                    os.link(src, dst)          # hard link: no extra disk space
                except OSError:
                    shutil.copy(src, dst)
            lines = []
            for a in by_img[im["id"]]:
                if a.get("iscrowd", 0):
                    continue  # crowd regions are not used as YOLO training targets
                poly = _polygon_for_yolo(a, im["height"], im["width"])
                if poly is None:
                    continue
                lines.append(f"{a['category_id'] - 1} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1)))
            (ldir / (dst.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    yaml_txt = (f"path: {ydir.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (ydir / "data.yaml").write_text(yaml_txt)
    if log:
        log.info(f"YOLO dataset written to {ydir}")
