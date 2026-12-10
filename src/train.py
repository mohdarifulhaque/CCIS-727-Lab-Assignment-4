"""
train.py - training loops.

  train_model(...)        generic semantic loop (any model from the factory)
  train_semantic(...)     builds model/optimiser/scheduler from the config and calls train_model
  train_maskrcnn(...)     Mask R-CNN loop with native losses, checkpoint by validation mask AP
  train_yolo(...)         Ultralytics YOLO-seg training on the exported YOLO dataset

Checkpoint files (checkpoints/):
  best_<model>.pt          inference weights only (state_dict, fp32) - selected on VALIDATION
  last_<model>_train.pt    full training checkpoint (weights + optimiser + scheduler + history) for --resume
Training-time accounting: `total_train_time_s` is wall-clock for the whole
loop INCLUDING data loading, validation and checkpoint writing;
`train_time_per_epoch_s` is the training phase only (data loading + forward/backward).
"""
from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .config import set_seed, use_amp
from .dataset import build_instance_loaders, build_semantic_loaders
from .losses import build_semantic_loss
from .metrics import ConfusionMatrix
from .models import get_segmentation_model
from .utils import MemoryTracker, device_sync, get_logger, load_json, save_json


def _write_history_csv(history: list[dict], path: Path):
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for h in history for k in h))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)


# ---------------------------------------------------------------------------
# Semantic
# ---------------------------------------------------------------------------
def train_model(model, train_loader, val_loader, optimizer, epochs, device, *, loss_fn, num_classes,
                class_names, scheduler=None, amp=False, ckpt_best=None, ckpt_last=None,
                log=None, start_epoch=0, history=None, best_miou=-1.0, hist_csv=None):
    """Generic semantic training loop. Selects the checkpoint by VALIDATION mIoU."""
    history = history or []
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mem = MemoryTracker(device)
    best_epoch = max([h["epoch"] for h in history if h.get("is_best")], default=-1)
    t_loop = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        mem.reset()
        # ---------------- train ----------------
        model.train()
        t0 = time.perf_counter()
        cm, tot, n = ConfusionMatrix(num_classes), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tot += loss.item() * x.size(0); n += x.size(0)
            cm.update(logits.argmax(1), y)
            mem.sample()
        device_sync(device)
        t_train = time.perf_counter() - t0
        tr = cm.compute(class_names)
        # ---------------- validate -------------
        model.eval()
        t1 = time.perf_counter()
        vcm, vtot, vn = ConfusionMatrix(num_classes), 0.0, 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x)
                    vtot += loss_fn(logits, y).item() * x.size(0)
                vn += x.size(0)
                vcm.update(logits.argmax(1), y)
                mem.sample()
        device_sync(device)
        t_val = time.perf_counter() - t1
        va = vcm.compute(class_names)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        is_best = va["mIoU"] > best_miou
        rec = {"epoch": epoch + 1, "lr": lr, "train_loss": tot / max(n, 1), "val_loss": vtot / max(vn, 1),
               "train_mIoU": tr["mIoU"], "val_mIoU": va["mIoU"], "train_mDice": tr["mDice"],
               "val_mDice": va["mDice"], "train_pixel_acc": tr["pixel_accuracy"],
               "val_pixel_acc": va["pixel_accuracy"], "epoch_train_time_s": t_train,
               "epoch_val_time_s": t_val, "peak_gpu_mem_mb": mem.peak_mb(), "is_best": is_best}
        if is_best:
            best_miou, best_epoch = va["mIoU"], epoch + 1
            if ckpt_best:
                torch.save({k: v.detach().float().cpu() if v.is_floating_point() else v.cpu()
                            for k, v in model.state_dict().items()}, ckpt_best)
        history.append(rec)
        if ckpt_last:
            torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler else None,
                        "history": history, "best_miou": best_miou}, ckpt_last)
        if hist_csv:
            _write_history_csv(history, hist_csv)
        if log:
            log.info(f"epoch {epoch + 1}/{epochs} | loss {rec['train_loss']:.4f}/{rec['val_loss']:.4f} | "
                     f"mIoU {tr['mIoU']:.4f}/{va['mIoU']:.4f} | {t_train:.0f}s+{t_val:.0f}s"
                     f"{' *best*' if is_best else ''}")
    total = time.perf_counter() - t_loop
    return history, {"best_epoch": best_epoch, "best_val_mIoU": best_miou, "loop_time_s": total}


def train_semantic(cfg, name: str, device, resume: bool = False) -> dict:
    set_seed(cfg["project"]["seed"])
    t = cfg["semantic_training"]
    log = get_logger(name, cfg.logs_dir / name / "train.log")
    model = get_segmentation_model(name, cfg.num_classes, t["pretrained"], cfg).to(device)
    train_loader, val_loader = build_semantic_loaders(cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["lr"],
                            weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"]) if t["scheduler"] == "cosine" else None
    amp = use_amp(t["amp"], device)
    ckpt_best = cfg.ckpt_dir / f"best_{name}.pt"
    ckpt_last = cfg.ckpt_dir / f"last_{name}_train.pt"
    start, history, best, prev_time = 0, [], -1.0, 0.0
    summary_path = cfg.logs_dir / name / "training_summary.json"
    if resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        if sched and ck["scheduler"]:
            sched.load_state_dict(ck["scheduler"])
        start, history, best = ck["epoch"], ck["history"], ck["best_miou"]
        if summary_path.exists():
            prev_time = load_json(summary_path).get("total_train_time_s", 0.0)
        log.info(f"Resumed from epoch {start}")
    log.info(f"Training {name}: {len(train_loader.dataset)} train / {len(val_loader.dataset)} val images, "
             f"device={device}, amp={amp}")
    history, info = train_model(model, train_loader, val_loader, opt, t["epochs"], device,
                                loss_fn=build_semantic_loss(cfg), num_classes=cfg.num_classes,
                                class_names=cfg["data"]["classes"], scheduler=sched, amp=amp,
                                ckpt_best=ckpt_best, ckpt_last=ckpt_last, log=log, start_epoch=start,
                                history=history, best_miou=best, hist_csv=cfg.logs_dir / name / "history.csv")
    summary = _summarise(history, info["loop_time_s"] + prev_time, info["best_epoch"],
                         "val_mIoU", info["best_val_mIoU"], amp, t["batch_size"])
    save_json(history, cfg.logs_dir / name / "history.json")
    save_json(summary, summary_path)
    return summary


def _summarise(history, total_time, best_epoch, metric, best_value, amp, batch):
    tr = [h.get("epoch_train_time_s") for h in history if h.get("epoch_train_time_s") is not None]
    mems = [h.get("peak_gpu_mem_mb") for h in history if h.get("peak_gpu_mem_mb") is not None]
    return {"epochs_completed": len(history), "best_epoch": best_epoch, "selection_metric": metric,
            "best_val_value": best_value, "total_train_time_s": total_time,
            "train_time_per_epoch_s": float(np.mean(tr)) if tr else None,
            "total_time_per_epoch_s": total_time / max(len(history), 1),
            "peak_train_gpu_mem_mb": max(mems) if mems else None,
            "precision": "mixed fp16 (AMP)" if amp else "fp32", "batch_size": batch,
            "time_includes": "data loading + training + validation + checkpoint writing"}


# ---------------------------------------------------------------------------
# Mask R-CNN
# ---------------------------------------------------------------------------
def train_maskrcnn(cfg, device, resume: bool = False) -> dict:
    from .evaluate import maskrcnn_predict, collect_detections
    from .metrics import coco_evaluate
    name = "maskrcnn"
    set_seed(cfg["project"]["seed"])
    t = cfg["instance_training"]
    log = get_logger(name, cfg.logs_dir / name / "train.log")
    model = get_segmentation_model(name, cfg.num_classes, True, cfg).to(device)
    train_loader, val_loader = build_instance_loaders(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    amp = use_amp(t["amp"], device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ckpt_best, ckpt_last = cfg.ckpt_dir / "best_maskrcnn.pt", cfg.ckpt_dir / "last_maskrcnn_train.pt"
    summary_path = cfg.logs_dir / name / "training_summary.json"
    start, history, best, prev_time = 0, [], -1.0, 0.0
    if resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        start, history, best = ck["epoch"], ck["history"], ck["best_ap"]
        if summary_path.exists():
            prev_time = load_json(summary_path).get("total_train_time_s", 0.0)
    mem = MemoryTracker(device)
    val_gt = cfg.ann_dir / "instances_val.json"
    log.info(f"Training Mask R-CNN on {len(train_loader.dataset)} images, device={device}, amp={amp}")
    t_loop = time.perf_counter()
    best_epoch = max([h["epoch"] for h in history if h.get("is_best")], default=-1)
    for epoch in range(start, t["epochs"]):
        mem.reset()
        model.train()
        t0 = time.perf_counter()
        sums, n = {}, 0
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in tg.items()} for tg in targets]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                losses = model(images, targets)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            sums["loss_total"] = sums.get("loss_total", 0.0) + loss.item()
            n += 1
            mem.sample()
        device_sync(device)
        t_train = time.perf_counter() - t0
        t1 = time.perf_counter()
        dets = collect_detections(cfg, lambda paths, imgs: maskrcnn_predict(model, imgs, device), "val")
        ap = coco_evaluate(val_gt, dets, "segm")
        mem.sample()
        t_val = time.perf_counter() - t1
        lr = opt.param_groups[0]["lr"]
        sched.step()
        is_best = ap["AP"] > best
        rec = {"epoch": epoch + 1, "lr": lr, **{f"train_{k}": v / max(n, 1) for k, v in sums.items()},
               "val_mask_AP": ap["AP"], "val_mask_AP50": ap["AP50"], "val_mask_AP75": ap["AP75"],
               "epoch_train_time_s": t_train, "epoch_val_time_s": t_val, "peak_gpu_mem_mb": mem.peak_mb(),
               "is_best": is_best}
        if is_best:
            best, best_epoch = ap["AP"], epoch + 1
            torch.save({k: v.detach().float().cpu() if v.is_floating_point() else v.cpu()
                        for k, v in model.state_dict().items()}, ckpt_best)
        history.append(rec)
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "history": history, "best_ap": best}, ckpt_last)
        _write_history_csv(history, cfg.logs_dir / name / "history.csv")
        log.info(f"epoch {epoch + 1}/{t['epochs']} | loss {rec['train_loss_total']:.4f} | "
                 f"val mask AP {ap['AP']:.4f} | {t_train:.0f}s+{t_val:.0f}s{' *best*' if is_best else ''}")
    summary = _summarise(history, time.perf_counter() - t_loop + prev_time, best_epoch, "val_mask_AP",
                         best, amp, t["batch_size"])
    save_json(history, cfg.logs_dir / name / "history.json")
    save_json(summary, summary_path)
    return summary


# ---------------------------------------------------------------------------
# YOLO segmentation
# ---------------------------------------------------------------------------
def yolo_device_arg(device):
    return 0 if device.type == "cuda" else device.type


def train_yolo(cfg, device, resume: bool = False) -> dict:
    from ultralytics import YOLO
    import pandas as pd
    name = "yolo_seg"
    y = cfg["instance_models"]["yolo_seg"]
    t = cfg["instance_training"]
    log = get_logger(name, cfg.logs_dir / name / "train.log")
    project = (cfg.ckpt_dir / "yolo_seg_runs").resolve()
    last = project / "train" / "weights" / "last.pt"
    amp = use_amp(t["amp"], device)
    t0 = time.perf_counter()
    if resume and last.exists():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(y["checkpoint"])
        model.train(data=str(cfg.yolo_dir / "data.yaml"), epochs=t["epochs"], imgsz=y["imgsz"],
                    batch=y["batch"], optimizer="AdamW", lr0=t["lr"], weight_decay=t["weight_decay"],
                    cos_lr=True, seed=cfg["project"]["seed"], deterministic=True,
                    device=yolo_device_arg(device), workers=y["workers"], project=str(project),
                    name="train", exist_ok=True, pretrained=True, amp=amp, degrees=10.0, fliplr=0.5,
                    plots=True, verbose=False)
    total = time.perf_counter() - t0
    run = project / "train"
    best_pt = run / "weights" / "best.pt"
    shutil.copy(best_pt, cfg.ckpt_dir / "best_yolo_seg_ultralytics.pt")
    # equivalent artefact for size comparison: fp32 state_dict only
    ym = YOLO(str(best_pt))
    torch.save({k: v.detach().float().cpu() if v.is_floating_point() else v.cpu()
                for k, v in ym.model.state_dict().items()}, cfg.ckpt_dir / "best_yolo_seg.pt")
    history, best_epoch, best_val = [], -1, None
    rcsv = run / "results.csv"
    if rcsv.exists():
        df = pd.read_csv(rcsv)
        df.columns = [c.strip() for c in df.columns]
        def col(c):
            return df[c] if c in df.columns else 0
        fit = (0.1 * col("metrics/mAP50(B)") + 0.9 * col("metrics/mAP50-95(B)") +
               0.1 * col("metrics/mAP50(M)") + 0.9 * col("metrics/mAP50-95(M)"))
        df["fitness"] = fit
        bi = int(np.argmax(df["fitness"].values))
        best_epoch = int(df["epoch"].iloc[bi]) if "epoch" in df else bi + 1
        best_val = float(df["metrics/mAP50-95(M)"].iloc[bi]) if "metrics/mAP50-95(M)" in df else None
        history = df.to_dict("records")
        _write_history_csv(history, cfg.logs_dir / name / "history.csv")
    summary = {"epochs_completed": len(history), "best_epoch": best_epoch,
               "selection_metric": "Ultralytics fitness on VAL (0.1*AP50+0.9*AP50-95, box+mask)",
               "best_val_value": best_val, "total_train_time_s": total,
               "train_time_per_epoch_s": None,
               "total_time_per_epoch_s": total / max(len(history), 1),
               "peak_train_gpu_mem_mb": None, "precision": "mixed (AMP)" if amp else "fp32",
               "batch_size": y["batch"], "ultralytics_run_dir": str(run),
               "time_includes": "Ultralytics train() wall clock incl. data caching, validation, checkpointing"}
    if history and "train/seg_loss" in history[0]:
        summary["loss_components"] = ["train/box_loss", "train/seg_loss", "train/cls_loss", "train/dfl_loss"]
    save_json(history, cfg.logs_dir / name / "history.json")
    save_json(summary, cfg.logs_dir / name / "training_summary.json")
    log.info(f"YOLO training done in {total:.0f}s; best epoch {best_epoch}")
    return summary
