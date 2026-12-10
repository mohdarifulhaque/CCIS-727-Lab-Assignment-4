"""
evaluate.py - held-out TEST evaluation for the semantic and instance tracks.

Semantic: every model is evaluated on the same test images at
image_size x image_size (GT resized with nearest neighbour). Outputs:
  results/predictions/<model>/masks/<image_id>.png    predicted class ids (all test images)
  results/predictions/<model>/panels/*.png            image | GT | prediction | error map
  results/confusion_matrices/<model>.csv / .png
Instance: predictions are produced at ORIGINAL image resolution and scored
with pycocotools COCOeval against data/annotations/instances_test.json.
  results/predictions/<model>/test_detections.json   COCO result format (RLE masks)
  results/predictions/<model>/panels/*.png            overlays (score >= vis threshold)
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import SemanticSegDataset, load_split_json, read_rgb
from .mask_utils import ann_to_mask, colorize, error_map, mask_to_rle, resize_mask
from .metrics import BoundaryF1, ConfusionMatrix, SmallObjectAccumulator, coco_evaluate
from .transforms import denormalize
from .utils import get_logger


# ---------------------------------------------------------------------------
# Semantic
# ---------------------------------------------------------------------------
def _instances_by_image(cfg, split):
    coco = load_split_json(cfg, split)
    by = {}
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0):
            by.setdefault(a["image_id"], []).append(a)
    return {im["id"]: im for im in coco["images"]}, by


def evaluate_semantic(cfg, name: str, predict_fn, split: str = "test") -> dict:
    """predict_fn(x normalised tensor [B,3,S,S]) -> predicted class ids [B,S,S] (cpu int64)."""
    log = get_logger(name, cfg.logs_dir / name / "eval.log")
    S = cfg["data"]["image_size"]
    ds = SemanticSegDataset(cfg, split)
    loader = DataLoader(ds, batch_size=cfg["semantic_training"]["eval_batch_size"], shuffle=False,
                        num_workers=cfg["project"]["num_workers"])
    names = cfg["data"]["classes"]
    ecfg = cfg["evaluation"]
    cm = ConfusionMatrix(cfg.num_classes)
    bf = BoundaryF1(cfg.num_classes, ecfg["boundary_tolerance_px"])
    so = SmallObjectAccumulator(ecfg["small_object_bins"]["small"], ecfg["small_object_bins"]["medium"])
    imgs_meta, inst = _instances_by_image(cfg, split)
    out_dir = cfg.pred_dir / name
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)
    nvis, k = ecfg["num_visualizations"], 0
    for x, y, ids in loader:
        pred = predict_fn(x).cpu()
        cm.update(pred, y)
        for b in range(x.size(0)):
            iid = int(ids[b]); p = pred[b].numpy().astype(np.uint8); g = y[b].numpy().astype(np.uint8)
            bf.update(p, g)
            meta = imgs_meta[iid]
            anns = inst.get(iid, [])
            if anns:
                ms = [resize_mask(ann_to_mask(a, meta["height"], meta["width"]), S) for a in anns]
                so.update(p, ms, [a["category_id"] for a in anns], [a["area"] for a in anns])
            if ecfg["save_all_pred_masks"] or k < nvis:
                cv2.imwrite(str(out_dir / "masks" / f"{iid:012d}.png"), p)
            if k < nvis:
                img = denormalize(x[b], cfg["data"]["mean"], cfg["data"]["std"])
                panel = np.concatenate([img, colorize(g), colorize(p), error_map(p, g)], 1)
                cv2.imwrite(str(out_dir / "panels" / f"{iid:012d}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            k += 1
    metrics = cm.compute(names)
    metrics.update(bf.compute(names))
    metrics["small_objects"] = so.compute()
    metrics["evaluated_images"] = len(ds)
    metrics["eval_resolution"] = f"{S}x{S}"
    np.savetxt(cfg.cm_dir / f"{name}.csv", cm.mat.numpy(), fmt="%d", delimiter=",",
               header=",".join(names), comments="rows=GT,cols=pred: ")
    from .visualize import plot_confusion_matrix
    plot_confusion_matrix(cm.mat.numpy(), names, cfg.cm_dir / f"{name}.png", title=name)
    log.info(f"[{split}] {name}: mIoU={metrics['mIoU']:.4f} mDice={metrics['mDice']:.4f} "
             f"PA={metrics['pixel_accuracy']:.4f} BF1={metrics['boundary_f1']:.4f}")
    return metrics


def semantic_predictor(model, device, amp=False):
    model.eval()

    @torch.no_grad()
    def fn(x):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            return model(x.to(device)).argmax(1)
    return fn


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------
@torch.no_grad()
def maskrcnn_predict(model, imgs_rgb: list[np.ndarray], device):
    """-> list of dicts(boxes xyxy, scores, labels 1..5, masks bool N,H,W) at original resolution."""
    model.eval()
    xs = [torch.from_numpy(im).permute(2, 0, 1).float().div(255).to(device) for im in imgs_rgb]
    outs = model(xs)
    res = []
    for o in outs:
        res.append({"boxes": o["boxes"].cpu().numpy(), "scores": o["scores"].cpu().numpy(),
                    "labels": o["labels"].cpu().numpy(),
                    "masks": (o["masks"][:, 0] > 0.5).cpu().numpy()})
    return res


def yolo_predict(model, paths, cfg, device, imgs_rgb=None):
    from .train import yolo_device_arg
    y, ie = cfg["instance_models"]["yolo_seg"], cfg["instance_eval"]
    src = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in imgs_rgb] if imgs_rgb is not None else [str(p) for p in paths]
    results = model.predict(source=src, imgsz=y["imgsz"], conf=ie["score_threshold"], iou=ie["nms_iou"],
                            max_det=ie["max_detections"], retina_masks=True, verbose=False,
                            device=yolo_device_arg(device))
    out = []
    for r in results:
        h, w = r.orig_shape
        if r.boxes is None or len(r.boxes) == 0:
            out.append({"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0, int),
                        "masks": np.zeros((0, h, w), bool)})
            continue
        m = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else np.zeros((len(r.boxes), h, w), bool)
        if m.shape[1:] != (h, w):
            m = np.stack([cv2.resize(mm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for mm in m])
        out.append({"boxes": r.boxes.xyxy.cpu().numpy(), "scores": r.boxes.conf.cpu().numpy(),
                    "labels": r.boxes.cls.cpu().numpy().astype(int) + 1, "masks": m})
    return out


def collect_detections(cfg, predict_fn, split="test", batch_size=None, keep_raw: int = 0):
    """Run predict_fn(paths, imgs) over a split -> COCO-format detections list.

    keep_raw: number of leading images whose raw outputs are returned for visualisation."""
    coco = load_split_json(cfg, split)
    bs = batch_size or cfg["instance_training"]["batch_size"]
    dets, raw = [], []
    images = coco["images"]
    for i in range(0, len(images), bs):
        chunk = images[i:i + bs]
        paths = [cfg.coco_root / im["file_name"] for im in chunk]
        imgs = [read_rgb(p) for p in paths]
        outs = predict_fn(paths, imgs)
        for im, img, o in zip(chunk, imgs, outs):
            for j in range(len(o["scores"])):
                x1, y1, x2, y2 = [float(v) for v in o["boxes"][j]]
                dets.append({"image_id": im["id"], "category_id": int(o["labels"][j]),
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(o["scores"][j]),
                             "segmentation": mask_to_rle(o["masks"][j])})
            if len(raw) < keep_raw:
                raw.append((im, img, o))
    return (dets, raw) if keep_raw else dets


def draw_instances(img, o, thr, names):
    vis = img.copy()
    rng = np.random.default_rng(0)
    for j in np.where(o["scores"] >= thr)[0]:
        col = rng.integers(60, 255, 3)
        m = o["masks"][j]
        vis[m] = (0.5 * vis[m] + 0.5 * col).astype(np.uint8)
        x1, y1, x2, y2 = o["boxes"][j].astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col.tolist(), 2)
        cv2.putText(vis, f"{names[int(o['labels'][j])]} {o['scores'][j]:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col.tolist(), 1, cv2.LINE_AA)
    return vis


def gt_instance_view(cfg, im, img, anns):
    o = {"boxes": [], "scores": [], "labels": [], "masks": []}
    for a in anns:
        m = ann_to_mask(a, im["height"], im["width"]) > 0
        x, y, w, h = a["bbox"]
        o["boxes"].append([x, y, x + w, y + h]); o["scores"].append(1.0)
        o["labels"].append(a["category_id"]); o["masks"].append(m)
    o = {k: np.array(v) for k, v in o.items()}
    if len(anns) == 0:
        o["masks"] = np.zeros((0, *img.shape[:2]), bool)
    return draw_instances(img, o, 0.0, cfg["data"]["classes"])


def evaluate_instance(cfg, name: str, predict_fn, split="test", batch_size=None) -> dict:
    log = get_logger(name, cfg.logs_dir / name / "eval.log")
    nvis = cfg["evaluation"]["num_visualizations"]
    dets, raw = collect_detections(cfg, predict_fn, split, batch_size, keep_raw=nvis)
    out_dir = cfg.pred_dir / name
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{split}_detections.json", "w") as f:
        json.dump(dets, f)
    gt = cfg.ann_dir / f"instances_{split}.json"
    md = cfg["instance_eval"]["max_detections"]
    segm = coco_evaluate(gt, dets, "segm", md)
    bbox = coco_evaluate(gt, dets, "bbox", md)
    _, inst = _instances_by_image(cfg, split)
    thr = cfg["instance_eval"]["vis_score_threshold"]
    for im, img, o in raw:
        panel = np.concatenate([gt_instance_view(cfg, im, img, inst.get(im["id"], [])),
                                draw_instances(img, o, thr, cfg["data"]["classes"])], 1)
        cv2.imwrite(str(out_dir / "panels" / f"{im['id']:012d}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    metrics = {"mask": {k: v for k, v in segm.items() if k != "summary_text"},
               "box": {k: v for k, v in bbox.items() if k != "summary_text"},
               "evaluator": "pycocotools COCOeval; AP@[.50:.05:.95], 101-pt interpolation, macro over 5 classes",
               "score_threshold": cfg["instance_eval"]["score_threshold"], "max_detections": md,
               "num_detections": len(dets), "evaluated_images": len(load_split_json(cfg, split)["images"])}
    (out_dir / "coco_eval_summary.txt").write_text("SEGM\n" + segm.get("summary_text", "") +
                                                  "\nBBOX\n" + bbox.get("summary_text", ""))
    log.info(f"[{split}] {name}: mask AP={segm['AP']:.4f} AP50={segm['AP50']:.4f} AP75={segm['AP75']:.4f} "
             f"AR100={segm['AR100']:.4f} | box AP={bbox['AP']:.4f}")
    return metrics
