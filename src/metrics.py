"""
metrics.py - semantic, boundary, small-object and instance (COCO) metrics.

SEMANTIC CONVENTIONS (used for every semantic model)
  * Metrics are computed from ONE dataset-level confusion matrix accumulated
    over all valid pixels of the split at the 512x512 evaluation resolution.
  * Pixels with ground truth 255 (ignore) are excluded everywhere.
  * Per class c:  IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN),
                  Precision = TP/(TP+FP), Recall = TP/(TP+FN).
  * A class that never appears in GT and is never predicted gives 0/0 -> NaN
    and is excluded from the mean ("absent class" rule).
  * mIoU / mDice / mPrecision / mRecall = MACRO mean over the 6 classes
    INCLUDING background (primary numbers). *_fg variants exclude background.
  * Pixel accuracy = sum(TP) / number of valid pixels.
  Dice and pixel-F1 are identical under these conventions.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .mask_utils import IGNORE, boundary


# ---------------------------------------------------------------------------
class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = IGNORE):
        self.C, self.ignore = num_classes, ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred, target = pred.reshape(-1).cpu(), target.reshape(-1).cpu()
        k = target != self.ignore
        idx = target[k] * self.C + pred[k]
        self.mat += torch.bincount(idx, minlength=self.C ** 2).reshape(self.C, self.C)

    def compute(self, class_names=None) -> dict:
        return semantic_metrics_from_cm(self.mat.numpy(), class_names)


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.maximum(b, 1e-12), np.nan)


def semantic_metrics_from_cm(cm: np.ndarray, class_names=None) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp          # predicted c, GT other
    fn = cm.sum(1) - tp          # GT c, predicted other
    iou = _div(tp, tp + fp + fn)
    dice = _div(2 * tp, 2 * tp + fp + fn)
    prec = _div(tp, tp + fp)
    rec = _div(tp, tp + fn)
    names = class_names or [str(i) for i in range(len(tp))]
    out = {
        "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mIoU": float(np.nanmean(iou)), "mDice": float(np.nanmean(dice)),
        "mPrecision": float(np.nanmean(prec)), "mRecall": float(np.nanmean(rec)),
        "mIoU_fg": float(np.nanmean(iou[1:])), "mDice_fg": float(np.nanmean(dice[1:])),
        "mPrecision_fg": float(np.nanmean(prec[1:])), "mRecall_fg": float(np.nanmean(rec[1:])),
        "per_class": {n: {"IoU": float(iou[i]), "Dice": float(dice[i]), "Precision": float(prec[i]),
                          "Recall": float(rec[i]), "gt_pixels": int(cm.sum(1)[i])}
                      for i, n in enumerate(names)},
    }
    return out


# ---------------------------------------------------------------------------
class BoundaryF1:
    """Boundary precision / recall / F1 with a pixel tolerance.

    For every image and every foreground class c, the 1-pixel boundaries of
    the predicted and GT binary masks are extracted. A predicted boundary pixel
    is correct if a GT boundary pixel lies within `tol` pixels (Euclidean
    distance transform), and vice versa for recall. Counts are summed over the
    whole split per class; the reported numbers are the macro mean over the 5
    foreground classes. Boundary pixels inside ignore regions are skipped.
    """

    def __init__(self, num_classes: int, tol: int = 2):
        self.C, self.tol = num_classes, tol
        self.p_hit = np.zeros(num_classes); self.p_tot = np.zeros(num_classes)
        self.r_hit = np.zeros(num_classes); self.r_tot = np.zeros(num_classes)

    @staticmethod
    def _dist_to(b: np.ndarray) -> np.ndarray:
        if not b.any():
            return np.full(b.shape, np.inf, np.float32)
        return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        valid = gt != IGNORE
        for c in range(1, self.C):
            pb = boundary(pred == c) & valid
            gb = boundary(gt == c) & valid
            if not pb.any() and not gb.any():
                continue
            self.p_tot[c] += pb.sum(); self.r_tot[c] += gb.sum()
            if pb.any():
                self.p_hit[c] += (self._dist_to(gb)[pb] <= self.tol).sum()
            if gb.any():
                self.r_hit[c] += (self._dist_to(pb)[gb] <= self.tol).sum()

    def compute(self, class_names=None) -> dict:
        p = _div(self.p_hit, self.p_tot)[1:]
        r = _div(self.r_hit, self.r_tot)[1:]
        with np.errstate(invalid="ignore"):
            f = np.where((p + r) > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
        # boundaries on only one side (e.g. class never predicted) -> F1 = 0; on neither side -> NaN (absent)
        f = np.where(np.isnan(p) & np.isnan(r), np.nan, np.where(np.isnan(p) | np.isnan(r), 0.0, f))
        names = (class_names or [str(i) for i in range(self.C)])[1:]
        return {"boundary_precision": float(np.nanmean(p)), "boundary_recall": float(np.nanmean(r)),
                "boundary_f1": float(np.nanmean(f)), "boundary_tolerance_px": self.tol,
                "per_class_boundary_f1": {n: float(v) for n, v in zip(names, f)}}


# ---------------------------------------------------------------------------
class SmallObjectAccumulator:
    """Per-instance coverage of semantic predictions, binned by COCO object size.

    coverage(instance) = fraction of the instance's GT pixels (at evaluation
    resolution) that the semantic model labels with the instance's class.
    "Detected" = coverage >= 0.5. Size bins use the ORIGINAL COCO area:
    small < 32^2, medium < 96^2, large otherwise.
    """

    def __init__(self, small=32 ** 2, medium=96 ** 2):
        self.small, self.medium = small, medium
        self.cov = {"small": [], "medium": [], "large": []}

    def bin(self, area):
        return "small" if area < self.small else "medium" if area < self.medium else "large"

    def update(self, pred: np.ndarray, inst_masks: list[np.ndarray], labels: list[int], areas: list[float]):
        for m, l, a in zip(inst_masks, labels, areas):
            n = m.sum()
            if n == 0:
                continue
            self.cov[self.bin(a)].append(float((pred[m > 0] == l).mean()))

    def compute(self) -> dict:
        out = {}
        for k, v in self.cov.items():
            v = np.array(v)
            out[f"{k}_coverage"] = float(v.mean()) if len(v) else float("nan")
            out[f"{k}_detect_rate"] = float((v >= 0.5).mean()) if len(v) else float("nan")
            out[f"{k}_count"] = int(len(v))
        return out


# ---------------------------------------------------------------------------
COCO_STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                   "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def coco_evaluate(gt_json, detections: list[dict], iou_type: str = "segm", max_dets: int = 100) -> dict:
    """Standard COCOeval (AP averaged over IoU 0.50:0.05:0.95, 101-point
    interpolation, macro average over the 5 categories, maxDets=100)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_json))
    if not detections:
        return {k: 0.0 for k in COCO_STAT_NAMES}
    dets = detections
    if iou_type == "bbox":
        dets = [{k: v for k, v in d.items() if k != "segmentation"} for d in detections]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, iou_type)
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    stats = {k: float(v) for k, v in zip(COCO_STAT_NAMES, ev.stats)}
    # per-category mask AP (IoU 0.50:0.95)
    prec = ev.eval["precision"]  # T,R,K,A,M
    per_cat = {}
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        p = p[p > -1]
        per_cat[gt.cats[cid]["name"]] = float(p.mean()) if p.size else float("nan")
    stats["per_class_AP"] = per_cat
    stats["summary_text"] = buf.getvalue()
    return stats
