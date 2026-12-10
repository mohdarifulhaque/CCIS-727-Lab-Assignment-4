"""
benchmark.py - efficiency measurements and result aggregation.

INFERENCE TIMING PROTOCOL (all models)
  * the first `timed_images` images of the held-out TEST split;
  * eval mode, torch.no_grad(); `warmup_iters` untimed warm-up calls first;
  * the device is synchronised before and after every timed call (CUDA/MPS);
  * latency   = mean ms per image at batch size 1;
  * throughput = images / s at batch size `throughput_batch_size`;
  * semantic models: timing covers forward pass + argmax on already-normalised
    tensors already on the device (decoding/resizing/host->device transfer are
    EXCLUDED);
  * Mask R-CNN: timing covers the full torchvision model call, i.e. its
    internal resize/normalise + forward + box/mask post-processing (mask
    pasting to original resolution), from an image tensor on the device;
  * YOLO-seg: timing covers Ultralytics `predict()` from an in-memory image
    (letterbox pre-processing + forward + NMS + mask upsampling to original
    resolution), so both instance models are timed end-to-end comparably;
  * K-Means: CPU, feature extraction + cluster assignment + mapping per image.
Model size: 1 MB = 1,000,000 bytes; "weights" = fp32 state_dict only;
"training checkpoint" also contains optimiser/scheduler state.
"""
from __future__ import annotations

import csv
import time

import numpy as np
import torch

from .config import INSTANCE_MODELS, SEMANTIC_MODELS, environment_info
from .dataset import SemanticSegDataset, load_split_json, read_rgb
from .models import MODEL_INFO
from .utils import MemoryTracker, count_parameters, device_sync, file_size_mb, load_json, save_json


def time_callable(fn, items, device, warmup, batch_size):
    mem = MemoryTracker(device)
    mem.reset()
    for i in range(warmup):
        fn([items[i % len(items)]])
    device_sync(device)
    lat = []
    for it in items:
        device_sync(device)
        t0 = time.perf_counter()
        fn([it])
        device_sync(device)
        lat.append(time.perf_counter() - t0)
        mem.sample()
    # batched throughput
    n_done, t_tot = 0, 0.0
    for i in range(0, len(items), batch_size):
        b = items[i:i + batch_size]
        device_sync(device)
        t0 = time.perf_counter()
        fn(b)
        device_sync(device)
        t_tot += time.perf_counter() - t0
        n_done += len(b)
        mem.sample()
    return {"latency_ms_bs1": 1000 * float(np.mean(lat)), "latency_ms_bs1_std": 1000 * float(np.std(lat)),
            "throughput_img_s": n_done / t_tot if t_tot > 0 else None,
            "throughput_batch_size": batch_size, "timed_images": len(items), "warmup_iters": warmup,
            "peak_infer_gpu_mem_mb": mem.peak_mb()}


def semantic_efficiency(cfg, model, device, amp=False):
    e = cfg["efficiency"]
    ds = SemanticSegDataset(cfg, "test")
    items = [ds[i][0].unsqueeze(0).to(device) for i in range(min(e["timed_images"], len(ds)))]
    model.eval()

    @torch.no_grad()
    def fn(batch):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            return model(torch.cat(batch)).argmax(1)
    r = time_callable(fn, items, device, e["warmup_iters"], e["throughput_batch_size"])
    r["timing_scope"] = "forward + argmax; tensors pre-normalised on device"
    return r


def _test_images(cfg):
    coco = load_split_json(cfg, "test")
    n = min(cfg["efficiency"]["timed_images"], len(coco["images"]))
    return [read_rgb(cfg.coco_root / im["file_name"]) for im in coco["images"][:n]]


def maskrcnn_efficiency(cfg, model, device):
    e = cfg["efficiency"]
    items = [torch.from_numpy(im).permute(2, 0, 1).float().div(255).to(device) for im in _test_images(cfg)]
    model.eval()

    @torch.no_grad()
    def fn(batch):
        return model(batch)
    r = time_callable(fn, items, device, e["warmup_iters"], e["throughput_batch_size"])
    r["timing_scope"] = "full model call: internal resize/normalise + forward + post-processing"
    return r


def yolo_efficiency(cfg, yolo, device):
    import cv2
    from .train import yolo_device_arg
    e, y, ie = cfg["efficiency"], cfg["instance_models"]["yolo_seg"], cfg["instance_eval"]
    items = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in _test_images(cfg)]

    def fn(batch):
        return yolo.predict(source=list(batch), imgsz=y["imgsz"], conf=ie["score_threshold"],
                            iou=ie["nms_iou"], max_det=ie["max_detections"], retina_masks=True,
                            verbose=False, device=yolo_device_arg(device))
    r = time_callable(fn, items, device, e["warmup_iters"], e["throughput_batch_size"])
    r["timing_scope"] = "Ultralytics predict(): letterbox + forward + NMS + mask upsampling"
    return r


def kmeans_efficiency(cfg, seg):
    import cv2
    e = cfg["efficiency"]
    S = cfg["data"]["image_size"]
    items = [cv2.resize(im, (S, S)) for im in _test_images(cfg)]
    r = time_callable(lambda b: [seg.predict_image(im) for im in b], items, torch.device("cpu"),
                      min(2, e["warmup_iters"]), e["throughput_batch_size"])
    r["timing_scope"] = "CPU: Lab features + cluster assignment + mapping"
    r["peak_infer_gpu_mem_mb"] = None
    return r


# ---------------------------------------------------------------------------
def build_record(cfg, name, task, metrics, eff, model=None, device=None, extra=None) -> dict:
    disp = (cfg["semantic_models"].get(name) or cfg["instance_models"].get(name) or {}).get("display", name)
    if name == "kmeans":
        disp = "K-Means (traditional)"
    summ_p = cfg.logs_dir / name / "training_summary.json"
    training = load_json(summ_p) if summ_p.exists() else {}
    rec = {"model": name, "display": disp, "task": task, "run_id": cfg["project"]["run_id"],
           "seed": cfg["project"]["seed"], "metrics": metrics, "efficiency": eff, "training": training,
           "model_info": dict(MODEL_INFO.get(name, {})), "environment": environment_info(device)}
    if task == "semantic" and not cfg["semantic_training"]["pretrained"]:
        rec["model_info"]["init"] = "random initialisation (no pretrained weights)"
    if name == "maskrcnn":
        wt = str(cfg["instance_models"]["maskrcnn"]["weights"]).upper()
        if wt != "COCO_V1":
            rec["model_info"]["init"] = ("ImageNet-1k ResNet-50 backbone only" if wt == "IMAGENET"
                                         else "random initialisation") + "; new box/mask predictors"
    if model is not None:
        tot, trn = count_parameters(model)
        rec["params_total"], rec["params_trainable"] = tot, trn
    w = cfg.ckpt_dir / (f"best_{name}.pkl" if name == "kmeans" else f"best_{name}.pt")
    rec["weights_file"] = str(w.relative_to(cfg.ckpt_dir.parent)) if w.exists() else None
    rec["weights_size_mb"] = file_size_mb(w)
    rec["train_checkpoint_size_mb"] = file_size_mb(cfg.ckpt_dir / f"last_{name}_train.pt")
    if task == "semantic":
        rec["input_resolution"] = f"{cfg['data']['image_size']}x{cfg['data']['image_size']}"
        rec["train_batch_size"] = cfg["semantic_training"]["batch_size"]
    elif name == "maskrcnn":
        m = cfg["instance_models"]["maskrcnn"]
        rec["input_resolution"] = f"resize min_size={m['min_size']}, max_size={m['max_size']}"
        rec["train_batch_size"] = cfg["instance_training"]["batch_size"]
    elif name == "yolo_seg":
        y = cfg["instance_models"]["yolo_seg"]
        rec["input_resolution"] = f"letterbox imgsz={y['imgsz']}"
        rec["train_batch_size"] = y["batch"]
    else:
        rec["input_resolution"] = f"{cfg['data']['image_size']}x{cfg['data']['image_size']}"
        rec["train_batch_size"] = None
    if extra:
        rec.update(extra)
    rec["config_snapshot"] = {k: cfg[k] for k in ["data", "augmentation", "semantic_training", "instance_training",
                                                  "instance_models", "instance_eval", "evaluation", "efficiency",
                                                  "traditional"]}
    save_json(rec, cfg.raw_dir / f"{name}.json")
    return rec


# ---------------------------------------------------------------------------
def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "N/A"
    if isinstance(v, float):
        return round(v, nd)
    return v


def _write_csv(rows, path):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in keys})


def load_records(cfg):
    recs = {}
    for name in ["kmeans"] + SEMANTIC_MODELS + INSTANCE_MODELS:
        p = cfg.raw_dir / f"{name}.json"
        if p.exists():
            recs[name] = load_json(p)
    return recs


def aggregate_results(cfg) -> dict:
    """Generate every results CSV directly from results/raw/*.json."""
    recs = load_records(cfg)
    R = cfg.results_dir
    classes = cfg["data"]["classes"]
    sem_rows, iou_rows, bnd_rows = [], [], []
    for name, r in recs.items():
        if r["task"] not in ("semantic", "traditional"):
            continue
        m, e = r["metrics"], r.get("efficiency", {})
        sem_rows.append({"model": r["display"], "key": name, "task": r["task"],
                         "pixel_accuracy": m["pixel_accuracy"], "mIoU": m["mIoU"], "mIoU_fg": m["mIoU_fg"],
                         "Dice": m["mDice"], "Dice_fg": m["mDice_fg"], "precision": m["mPrecision"],
                         "recall": m["mRecall"], "boundary_f1": m.get("boundary_f1"),
                         "params_total": r.get("params_total"), "weights_size_mb": r.get("weights_size_mb"),
                         "latency_ms_bs1": e.get("latency_ms_bs1"), "throughput_img_s": e.get("throughput_img_s"),
                         "evaluated_images": m.get("evaluated_images"), "eval_resolution": m.get("eval_resolution"),
                         "note": ("training-only majority-vote cluster mapping; not a learned segmenter"
                                  if name == "kmeans" else "")})
        iou_rows.append((r["display"], {c: m["per_class"][c]["IoU"] for c in classes}))
        so = m.get("small_objects", {})
        bnd_rows.append({"model": r["display"], "key": name, "boundary_precision": m.get("boundary_precision"),
                         "boundary_recall": m.get("boundary_recall"), "boundary_f1": m.get("boundary_f1"),
                         "tolerance_px": m.get("boundary_tolerance_px"),
                         **{f"bf1_{k}": v for k, v in m.get("per_class_boundary_f1", {}).items()},
                         **{f"so_{k}": v for k, v in so.items()}})
    _write_csv(sem_rows, R / "semantic_segmentation_results.csv")
    _write_csv(bnd_rows, R / "boundary_small_object_results.csv")
    if iou_rows:
        rows = [{"class": c, **{d: v[c] for d, v in iou_rows}} for c in classes]
        _write_csv(rows, R / "per_class_iou.csv")

    inst_rows = []
    for name, r in recs.items():
        if r["task"] != "instance":
            continue
        mk, bx, e = r["metrics"]["mask"], r["metrics"]["box"], r.get("efficiency", {})
        inst_rows.append({"model": r["display"], "key": name, "mask_AP": mk["AP"], "mask_AP50": mk["AP50"],
                          "mask_AP75": mk["AP75"], "mask_AR100": mk["AR100"], "mask_AP_small": mk["AP_small"],
                          "mask_AP_medium": mk["AP_medium"], "mask_AP_large": mk["AP_large"],
                          "mask_AR_small": mk["AR_small"], "box_AP": bx["AP"], "box_AP50": bx["AP50"],
                          **{f"AP_{k}": v for k, v in mk.get("per_class_AP", {}).items()},
                          "params_total": r.get("params_total"), "weights_size_mb": r.get("weights_size_mb"),
                          "latency_ms_bs1": e.get("latency_ms_bs1"), "throughput_img_s": e.get("throughput_img_s"),
                          "score_threshold": r["metrics"]["score_threshold"],
                          "max_detections": r["metrics"]["max_detections"]})
    _write_csv(inst_rows, R / "instance_segmentation_results.csv")

    eff_rows = []
    for name, r in recs.items():
        e, t, env = r.get("efficiency", {}), r.get("training", {}), r.get("environment", {})
        na = []
        if r.get("params_total") is None:
            na.append("params: not a neural network")
        if e.get("peak_infer_gpu_mem_mb") is None:
            na.append("GPU memory: CPU run or not measurable for this runtime")
        if t.get("train_time_per_epoch_s") is None and name != "kmeans":
            na.append("train-only epoch time: framework reports wall clock only")
        eff_rows.append({"model": r["display"], "key": name, "task": r["task"],
                         "params_total": r.get("params_total"), "params_trainable": r.get("params_trainable"),
                         "weights_size_mb": r.get("weights_size_mb"),
                         "train_checkpoint_size_mb": r.get("train_checkpoint_size_mb"),
                         "total_train_time_s": t.get("total_train_time_s"),
                         "train_time_per_epoch_s": t.get("train_time_per_epoch_s"),
                         "total_time_per_epoch_s": t.get("total_time_per_epoch_s"),
                         "epochs_completed": t.get("epochs_completed"), "best_epoch": t.get("best_epoch"),
                         "latency_ms_bs1": e.get("latency_ms_bs1"), "throughput_img_s": e.get("throughput_img_s"),
                         "throughput_batch_size": e.get("throughput_batch_size"),
                         "timed_images": e.get("timed_images"),
                         "peak_train_gpu_mem_mb": t.get("peak_train_gpu_mem_mb"),
                         "peak_infer_gpu_mem_mb": e.get("peak_infer_gpu_mem_mb"),
                         "precision": t.get("precision", "fp32"), "input_resolution": r.get("input_resolution"),
                         "train_batch_size": r.get("train_batch_size"), "seed": r.get("seed"),
                         "device": env.get("device"), "hardware": f"{env.get('gpu')} / {env.get('processor')}",
                         "run_id": r.get("run_id"), "timing_scope": e.get("timing_scope"),
                         "na_reasons": "; ".join(na)})
    _write_csv(eff_rows, R / "segmentation_efficiency_results.csv")
    save_json({"semantic": sem_rows, "instance": inst_rows, "efficiency": eff_rows}, R / "all_results.json")
    return recs
