"""
visualize.py - all figures are generated automatically from results/raw/*.json
and saved predictions (nothing is typed by hand).

Required figures (results/plots/):
  1 miou_comparison.png        2 dice_comparison.png       3 parameters.png
  4 model_size.png             5 training_time.png         6 inference_speed.png
  7 miou_vs_parameters.png     8 miou_vs_latency.png       9 per_class_iou.png
 10 instance_mask_ap.png
Extra: training_curves_*.png, qualitative_semantic_grid.png,
boundary_zoom.png, instance_comparison.png, augmentation_check*.png,
boundary_small_objects.png.
"""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .mask_utils import IGNORE, boundary, colorize  # noqa: E402

# Reference categorical palette (fixed order, validated for CVD separation)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
TASK_COLOR = {"semantic": SERIES[0], "instance": SERIES[1], "traditional": SERIES[2]}
INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _bar(ax, labels, values, colors, fmt="{:.3f}", log=False):
    vals = [np.nan if v is None else v for v in values]
    bars = ax.bar(range(len(labels)), [0 if np.isnan(v) else v for v in vals], color=colors, width=0.6,
                  edgecolor=SURF, linewidth=2)
    for b, v in zip(bars, vals):
        txt = "N/A" if np.isnan(v) else fmt.format(v)
        ax.annotate(txt, (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    fontsize=8, color=INK2, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


def _task_legend(ax, tasks):
    from matplotlib.patches import Patch
    present = [t for t in ["semantic", "instance", "traditional"] if t in tasks]
    if len(present) > 1:
        ax.legend(handles=[Patch(color=TASK_COLOR[t], label=t) for t in present], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0))


def plot_confusion_matrix(cm, names, path, title=""):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.6 else INK)
    ax.set_title(f"Row-normalised confusion matrix - {title}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


# ---------------------------------------------------------------------------
def make_all_plots(cfg, recs: dict):
    P = cfg.plots_dir
    classes = cfg["data"]["classes"]
    sem = {k: r for k, r in recs.items() if r["task"] == "semantic"}
    inst = {k: r for k, r in recs.items() if r["task"] == "instance"}
    allm = recs

    def lab(r):
        return r["display"]

    # 1, 2 semantic quality (K-Means shown separately in hatched colour if present)
    semq = {k: r for k, r in recs.items() if r["task"] in ("semantic", "traditional")}
    for key, fname, title in [("mIoU", "miou_comparison.png", "Semantic models - test mIoU (6 classes incl. bg)"),
                              ("mDice", "dice_comparison.png", "Semantic models - test Dice (macro, 6 classes)")]:
        if not semq:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.2))
        _bar(ax, [lab(r) for r in semq.values()], [r["metrics"][key] for r in semq.values()],
             [TASK_COLOR[r["task"]] for r in semq.values()])
        ax.set_ylabel(key); ax.set_ylim(0, 1); ax.set_title(title)
        _task_legend(ax, {r["task"] for r in semq.values()})
        _save(fig, P / fname)

    # 3-6 efficiency for all models
    specs = [("params_total", None, "parameters.png", "Total parameters", "{:.2e}", True),
             ("weights_size_mb", None, "model_size.png", "Saved weights (MB, fp32 state_dict; 1 MB = 1e6 B)", "{:.1f}", False),
             ("total_train_time_s", "training", "training_time.png", "Total training time (s)", "{:.0f}", True),
             ("throughput_img_s", "efficiency", "inference_speed.png", "Inference throughput (images / s)", "{:.1f}", True)]
    for key, sub, fname, title, fmt, log in specs:
        vals = [(r.get(sub, {}) or {}).get(key) if sub else r.get(key) for r in allm.values()]
        if all(v is None for v in vals):
            continue
        fig, ax = plt.subplots(figsize=(9, 4.4))
        _bar(ax, [lab(r) for r in allm.values()], vals, [TASK_COLOR[r["task"]] for r in allm.values()], fmt, log)
        ax.set_title(title)
        _task_legend(ax, {r["task"] for r in allm.values()})
        _save(fig, P / fname)

    # 7, 8 scatter: semantic mIoU vs params / latency
    for xkey, sub, fname, xl in [("params_total", None, "miou_vs_parameters.png", "Total parameters"),
                                 ("latency_ms_bs1", "efficiency", "miou_vs_latency.png", "Latency, batch 1 (ms / image)")]:
        pts = [((r.get(sub) or {}).get(xkey) if sub else r.get(xkey), r["metrics"]["mIoU"], lab(r)) for r in sem.values()]
        pts = [p for p in pts if p[0] is not None]
        if not pts:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for i, (x, y, n) in enumerate(pts):
            ax.scatter(x, y, s=70, color=SERIES[i % len(SERIES)], edgecolor=SURF, linewidth=2, zorder=3, label=n)
            ax.annotate(n, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("Test mIoU")
        ax.set_title(f"Semantic mIoU vs {xl.split(',')[0].lower()}")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _save(fig, P / fname)

    # 9 per-class IoU grouped bars
    if semq:
        names = list(semq.keys())
        fig, ax = plt.subplots(figsize=(10, 4.8))
        w = 0.8 / len(names)
        x = np.arange(len(classes))
        for i, k in enumerate(names):
            ious = [semq[k]["metrics"]["per_class"][c]["IoU"] or 0 for c in classes]
            ax.bar(x + i * w - 0.4 + w / 2, ious, w, color=SERIES[i % len(SERIES)], label=lab(semq[k]),
                   edgecolor=SURF, linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(classes); ax.set_ylim(0, 1); ax.set_ylabel("IoU")
        ax.set_title("Per-class test IoU across semantic models"); ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _save(fig, P / "per_class_iou.png")

    # 10 instance AP
    if inst:
        mets = ["AP", "AP50", "AP75", "AR100"]
        fig, ax = plt.subplots(figsize=(7, 4.4))
        x = np.arange(len(mets)); w = 0.35
        for i, (k, r) in enumerate(inst.items()):
            v = [r["metrics"]["mask"][m] for m in mets]
            bars = ax.bar(x + (i - (len(inst) - 1) / 2) * w, v, w, color=SERIES[i], label=lab(r), edgecolor=SURF, linewidth=2)
            for b, vv in zip(bars, v):
                ax.annotate(f"{vv:.3f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                            va="bottom", fontsize=8, color=INK2, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(x); ax.set_xticklabels(["mask AP\n(.50:.95)", "mask AP50", "mask AP75", "mask AR@100"])
        ax.set_ylim(0, 1); ax.set_title("Instance segmentation - Mask R-CNN vs YOLO-seg (test)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.grid(axis="x", visible=False)
        _save(fig, P / "instance_mask_ap.png")

    # boundary F1 and small-object coverage
    if sem:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        _bar(axs[0], [lab(r) for r in sem.values()], [r["metrics"].get("boundary_f1") for r in sem.values()],
             [SERIES[0]] * len(sem))
        axs[0].set_ylim(0, 1)
        axs[0].set_title(f"Boundary F1 (tol {cfg['evaluation']['boundary_tolerance_px']} px @ {cfg['data']['image_size']})")
        bins = ["small", "medium", "large"]
        x = np.arange(len(bins)); w = 0.8 / len(sem)
        for i, (k, r) in enumerate(sem.items()):
            so = r["metrics"].get("small_objects", {})
            axs[1].bar(x + i * w - 0.4 + w / 2, [so.get(f"{b}_coverage") or 0 for b in bins], w,
                       color=SERIES[i % len(SERIES)], label=lab(r))
        axs[1].set_xticks(x); axs[1].set_xticklabels(["small (<32²)", "medium", "large (>96²)"])
        axs[1].set_ylim(0, 1); axs[1].set_title("Mean instance pixel coverage by object size")
        axs[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0)); axs[1].grid(axis="x", visible=False)
        _save(fig, P / "boundary_small_objects.png")

    plot_training_curves(cfg, recs)
    qualitative_grid(cfg, list(semq.keys()))
    boundary_zoom(cfg, list(sem.keys()))
    instance_comparison(cfg, list(inst.keys()))


# ---------------------------------------------------------------------------
def plot_training_curves(cfg, recs):
    import pandas as pd
    sem_hist = {}
    for k, r in recs.items():
        p = cfg.logs_dir / k / "history.csv"
        if p.exists() and r["task"] == "semantic":
            sem_hist[r["display"]] = pd.read_csv(p)
    if sem_hist:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        for i, (n, df) in enumerate(sem_hist.items()):
            c = SERIES[i % len(SERIES)]
            axs[0].plot(df["epoch"], df["train_loss"], color=c, lw=2, label=f"{n}")
            axs[0].plot(df["epoch"], df["val_loss"], color=c, lw=2, ls="--")
            axs[1].plot(df["epoch"], df["train_mIoU"], color=c, lw=2, label=n)
            axs[1].plot(df["epoch"], df["val_mIoU"], color=c, lw=2, ls="--")
        axs[0].set_title("Loss (solid = train, dashed = val)"); axs[0].set_xlabel("epoch")
        axs[1].set_title("mIoU (solid = train, dashed = val)"); axs[1].set_xlabel("epoch")
        axs[0].legend(fontsize=7); axs[1].legend(fontsize=7)
        _save(fig, cfg.plots_dir / "training_curves_semantic.png")
    p = cfg.logs_dir / "maskrcnn" / "history.csv"
    if p.exists():
        df = pd.read_csv(p)
        cols = [c for c in df.columns if c.startswith("train_loss")]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, c in enumerate(cols):
            axs[0].plot(df["epoch"], df[c], lw=2, color=SERIES[i % len(SERIES)], label=c.replace("train_", ""))
        axs[0].legend(fontsize=7); axs[0].set_title("Mask R-CNN loss components")
        axs[1].plot(df["epoch"], df["val_mask_AP"], lw=2, color=SERIES[0]); axs[1].set_title("Mask R-CNN val mask AP")
        _save(fig, cfg.plots_dir / "training_curves_maskrcnn.png")
    p = cfg.logs_dir / "yolo_seg" / "history.csv"
    if p.exists():
        df = pd.read_csv(p)
        cols = [c for c in df.columns if c.startswith("train/")]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, c in enumerate(cols):
            axs[0].plot(df["epoch"], df[c], lw=2, color=SERIES[i % len(SERIES)], label=c)
        axs[0].legend(fontsize=7); axs[0].set_title("YOLO-seg loss components")
        if "metrics/mAP50-95(M)" in df:
            axs[1].plot(df["epoch"], df["metrics/mAP50-95(M)"], lw=2, color=SERIES[1])
        axs[1].set_title("YOLO-seg val mask mAP50-95")
        _save(fig, cfg.plots_dir / "training_curves_yolo_seg.png")


def _load_test_view(cfg, n):
    from .dataset import SemanticSegDataset
    ds = SemanticSegDataset(cfg, "test")
    S = cfg["data"]["image_size"]
    out = []
    for i in range(min(n, len(ds))):
        img, m = ds.load_raw(i)
        out.append((ds.images[i]["id"], cv2.resize(img, (S, S)), cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)))
    return out


def qualitative_grid(cfg, models, n=4):
    views = _load_test_view(cfg, n)
    models = [m for m in models if (cfg.pred_dir / m / "masks").exists()]
    if not views or not models:
        return
    cols = 2 + len(models)
    fig, axs = plt.subplots(len(views), cols, figsize=(2.1 * cols, 2.1 * len(views)), squeeze=False)
    for r, (iid, img, gt) in enumerate(views):
        tiles = [("image", img), ("ground truth", colorize(gt))]
        for m in models:
            p = cv2.imread(str(cfg.pred_dir / m / "masks" / f"{iid:012d}.png"), cv2.IMREAD_UNCHANGED)
            tiles.append((m, colorize(p) if p is not None else np.zeros_like(img)))
        for c, (t, im) in enumerate(tiles):
            axs[r, c].imshow(im); axs[r, c].axis("off")
            if r == 0:
                axs[r, c].set_title(t, fontsize=8)
    _save(fig, cfg.plots_dir / "qualitative_semantic_grid.png")


def boundary_zoom(cfg, models, n_search=20):
    """Zoomed crop around a GT object boundary: GT contour (white) vs each model's contour."""
    views = _load_test_view(cfg, n_search)
    models = [m for m in models if (cfg.pred_dir / m / "masks").exists()]
    if not views or not models:
        return
    best = None
    for iid, img, gt in views:   # choose the image with the largest foreground object of medium size
        fg = (gt > 0) & (gt != IGNORE)
        frac = fg.mean()
        if 0.05 < frac < 0.5 and (best is None or abs(frac - 0.2) < abs(best[3] - 0.2)):
            best = (iid, img, gt, frac)
    if best is None:
        best = (*views[0], 0)
    iid, img, gt = best[:3]
    S = gt.shape[0]
    ys, xs = np.where((gt > 0) & (gt != IGNORE))
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (S // 2, S // 2)
    h = S // 4
    y0, x0 = np.clip(cy - h, 0, S - 2 * h), np.clip(cx - h, 0, S - 2 * h)
    fig, axs = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.9), squeeze=False)
    for i, m in enumerate(models):
        p = cv2.imread(str(cfg.pred_dir / m / "masks" / f"{iid:012d}.png"), cv2.IMREAD_UNCHANGED)
        vis = img.copy()
        gb = boundary((gt > 0) & (gt != IGNORE))
        pb = boundary(p > 0) if p is not None else np.zeros_like(gb)
        vis[gb] = (255, 255, 255)
        vis[pb] = (235, 104, 52)
        vis[gb & pb] = (27, 175, 122)
        axs[0, i].imshow(vis[y0:y0 + 2 * h, x0:x0 + 2 * h], interpolation="nearest")
        axs[0, i].set_title(m, fontsize=8); axs[0, i].axis("off")
    fig.suptitle("Zoomed boundaries: white = GT, orange = prediction, green = overlap", fontsize=9)
    _save(fig, cfg.plots_dir / "boundary_zoom.png")


def instance_comparison(cfg, models, n=3):
    panels = []
    for m in models:
        d = cfg.pred_dir / m / "panels"
        if d.exists():
            panels.append((m, sorted(d.glob("*.png"))[:n]))
    if not panels:
        return
    rows = max(len(p) for _, p in panels)
    fig, axs = plt.subplots(rows, len(panels), figsize=(6 * len(panels), 2.8 * rows), squeeze=False)
    for c, (m, files) in enumerate(panels):
        for r in range(rows):
            axs[r, c].axis("off")
            if r < len(files):
                axs[r, c].imshow(cv2.cvtColor(cv2.imread(str(files[r])), cv2.COLOR_BGR2RGB))
                if r == 0:
                    axs[r, c].set_title(f"{m}: ground truth | prediction (score >= "
                                        f"{cfg['instance_eval']['vis_score_threshold']})", fontsize=9)
    _save(fig, cfg.plots_dir / "instance_comparison.png")


# ---------------------------------------------------------------------------
def augmentation_check(cfg, n=4, reps=3):
    """Visual check that geometric transforms move image AND mask together."""
    import random
    from .dataset import InstanceSegDataset, SemanticSegDataset
    from .transforms import denormalize
    from .mask_utils import overlay
    random.seed(cfg["project"]["seed"])
    ds = SemanticSegDataset(cfg, "train", train=True)
    fig, axs = plt.subplots(n, 1 + reps, figsize=(2.6 * (1 + reps), 2.6 * n), squeeze=False)
    S = cfg["data"]["image_size"]
    for r in range(min(n, len(ds))):
        img, m = ds.load_raw(r)
        axs[r, 0].imshow(overlay(cv2.resize(img, (S, S)), cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)))
        axs[r, 0].set_title("original + mask" if r == 0 else "", fontsize=8)
        for k in range(reps):
            x, y = ds[r][:2]
            im = denormalize(x, cfg["data"]["mean"], cfg["data"]["std"])
            yy = y.numpy().astype(np.uint8)
            axs[r, k + 1].imshow(overlay(im, yy))
            axs[r, k + 1].contour((yy > 0) & (yy != IGNORE), levels=[0.5], colors="white", linewidths=0.6)
            if r == 0:
                axs[r, k + 1].set_title(f"augmented #{k + 1}", fontsize=8)
        for a in axs[r]:
            a.axis("off")
    fig.suptitle("Semantic augmentation check (mask overlay + white mask contour; white fill = ignore)", fontsize=9)
    _save(fig, cfg.plots_dir / "augmentation_check_semantic.png")

    ids = InstanceSegDataset(cfg, "train", train=True)
    fig, axs = plt.subplots(1, min(n, len(ids)), figsize=(3.2 * min(n, len(ids)), 3.2), squeeze=False)
    for i in range(min(n, len(ids))):
        x, t = ids[i]
        im = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
        for j, (b, mk) in enumerate(zip(t["boxes"].numpy(), t["masks"].numpy())):
            col = np.array(matplotlib.colors.to_rgb(SERIES[j % len(SERIES)])) * 255
            im[mk > 0] = (0.5 * im[mk > 0] + 0.5 * col).astype(np.uint8)
            cv2.rectangle(im, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), col.tolist(), 2)
        axs[0, i].imshow(im); axs[0, i].axis("off")
    fig.suptitle("Instance augmentation check (masks + boxes recomputed after flip)", fontsize=9)
    _save(fig, cfg.plots_dir / "augmentation_check_instance.png")
