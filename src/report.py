"""
report.py - writes report/REPORT.md from the saved results.

Every number in the generated report is read from results/raw/*.json,
results/*.csv, logs/*/history.csv or the split manifest; nothing is typed by
hand. Data-driven discussion answers are produced by explicit, documented
rules (e.g. "highest test mIoU"); conceptual answers are fixed text. Answers
that need an experiment that has not been run are reported as N/A together
with the command that produces the missing measurement.
"""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

from .utils import load_json


# ---------------------------------------------------------------------------
def _f(v, nd=3, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "N/A"
    if isinstance(v, (int, np.integer)) and not pct:
        return f"{v:,}"
    return f"{100 * v:.1f}%" if pct else f"{v:.{nd}f}"


def _csv_md(path: Path, cols=None, rename=None) -> str:
    if not path.exists():
        return "_(not generated yet)_\n"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return "_(empty)_\n"
    cols = cols or list(rows[0].keys())
    cols = [c for c in cols if c in rows[0]]
    head = [rename.get(c, c) if rename else c for c in cols]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _rel(p: Path, report_dir: Path) -> str:
    import os
    return os.path.relpath(p, report_dir).replace("\\", "/")


def _history(cfg, name):
    import pandas as pd
    p = cfg.logs_dir / name / "history.csv"
    return pd.read_csv(p) if p.exists() else None


def _ablation(cfg, tag, model):
    p = cfg.results_dir / "ablations" / tag / "raw" / f"{model}.json"
    if not p.exists():
        p = cfg.results_dir.parent / "results" / "ablations" / tag / "raw" / f"{model}.json"
    return load_json(p) if p.exists() else None


# ---------------------------------------------------------------------------
CONCEPTS = {
    "fcn": "A classification CNN ends in global pooling + fully connected layers, so it outputs one vector per image "
           "and discards *where* things are. FCN replaces the fully connected layers with convolutions (a 1x1 "
           "convolutional classifier), so the network can take any input size and outputs a coarse *spatial* map of "
           "class scores; this map is then upsampled (bilinear or learned transposed convolution) to the input "
           "resolution, giving a class score for every pixel. The original FCN-16s/8s also fuse predictions from "
           "earlier, higher-resolution pooling stages (skip connections) to recover detail. The torchvision "
           "FCN-ResNet50 used here instead keeps resolution by replacing the strides of the last two ResNet stages "
           "with dilation (output stride 8) and upsamples the FCNHead output x8; it has no skip fusion.",
    "skip": "Down-sampling builds semantic context but destroys spatial precision. Skip connections carry "
            "high-resolution encoder features (edges, exact object outlines) directly to the decoder, so the decoder "
            "can combine *what* (deep features) with *where* (shallow features). Without them, boundaries are blurred "
            "and thin/small structures vanish. U-Net transfers whole feature maps; SegNet transfers only max-pooling "
            "indices; U-Net++ passes features through nested dense convolution blocks first.",
    "atrous": "Repeated striding enlarges the receptive field but lowers resolution. Atrous (dilated) convolution "
              "inserts gaps between kernel taps (rate r), so a 3x3 kernel still has 9 weights and the same cost but "
              "covers a (2r+1)x(2r+1) window. This enlarges the receptive field *without* reducing the feature-map "
              "resolution or adding parameters - unlike a dense large kernel, which would need (2r+1)^2 weights.",
    "aspp": "Atrous Spatial Pyramid Pooling applies, in parallel on the same feature map, a 1x1 convolution, three 3x3 "
            "atrous convolutions with different rates (12, 24, 36 at output stride 8 in torchvision) and an "
            "image-level global-average-pooling branch, then concatenates and fuses them with a 1x1 convolution. Each "
            "branch sees a different context size, so objects of different scales are handled by the same head.",
    "multiscale": "Objects appear at very different sizes and a pixel's label often depends on surrounding context "
                  "(a grey region is road next to a car, sky above a horizon). Multi-scale context lets the "
                  "classifier for one pixel use evidence from small, medium and image-wide windows simultaneously, "
                  "reducing confusion between locally similar classes and improving consistency inside large objects.",
    "ppm": "The pyramid pooling module average-pools the final feature map into 1x1, 2x2, 3x3 and 6x6 grids, reduces "
           "each with a 1x1 convolution, upsamples them back and concatenates them with the original local features. "
           "The 1x1 bin is a global image prior (which classes are present at all); finer bins give sub-region "
           "context. This gives each pixel access to global scene layout in a single, cheap module.",
    "roialign": "Masks are predicted on a fixed 28x28 grid per region and pasted back onto the image, so the region's "
                "features must be sampled at exactly the right place. RoI Pool quantises the box coordinates and bin "
                "edges to integer feature-map cells, causing misalignments of up to a feature stride (several pixels "
                "after mapping back), which is tolerable for classification but visibly shifts masks. RoI Align keeps "
                "floating-point coordinates and uses bilinear interpolation at regularly sampled points in each bin, "
                "preserving pixel-to-pixel alignment.",
    "maskvsfaster": "Faster R-CNN predicts only a class and a box for each region proposal. Mask R-CNN keeps the same "
                    "backbone(+FPN), RPN and box/class heads, but (1) replaces RoI Pool by RoI Align and (2) adds a "
                    "parallel small fully convolutional branch that predicts a binary 28x28 mask per class for each "
                    "RoI, trained with a per-pixel binary cross-entropy (mask loss) on the ground-truth class only. "
                    "Classification and mask prediction are therefore decoupled.",
    "rcnn": "**R-CNN** (2014): ~2k selective-search proposals, each warped and passed separately through a CNN; "
            "SVM classifiers + box regression - very slow. **Fast R-CNN** (2015): the CNN runs once per image and RoI "
            "Pooling extracts a fixed-size feature for every proposal; classification and box regression trained "
            "jointly. **Faster R-CNN** (2015): proposals are produced by a learned Region Proposal Network sharing the "
            "backbone features (anchors), making the detector end-to-end. **Mask R-CNN** (2017): adds RoI Align and a "
            "mask-prediction branch, turning the detector into an instance segmenter.",
}

EVOLUTION = [
    ("Traditional computer vision", "Hand-designed criteria: colour/intensity similarity (K-Means, thresholding), "
     "region growing (watershed, graph-based, SLIC) or edges. No notion of object classes - regions are groups of "
     "similar pixels."),
    ("FCN", "Convert a classification CNN into a fully convolutional network that outputs a dense score map, "
     "upsample it to pixels, optionally fuse earlier layers."),
    ("U-Net / SegNet", "Symmetric encoder-decoder that progressively recovers resolution; U-Net copies encoder feature "
     "maps to the decoder, SegNet reuses max-pooling indices for upsampling (memory-efficient)."),
    ("DeepLab / PSPNet", "Keep resolution with dilated convolutions and add multi-scale context (ASPP branches with "
     "different rates; pyramid pooling at several grid sizes)."),
    ("Mask R-CNN", "Two-stage, region-based: detect each object, then predict a mask inside its RoI (RoI Align), so "
     "same-class objects get separate masks."),
    ("YOLO Segmentation", "One-stage detector that predicts boxes, classes and per-instance mask coefficients in a "
     "single pass; masks = linear combination of shared prototype masks, cropped to the box (YOLACT-style)."),
    ("SegFormer", "Hierarchical Transformer encoder (overlapping patch merging, efficient self-attention, Mix-FFN, no "
     "positional encodings) producing 4 multi-scale feature maps fused by a lightweight all-MLP decoder."),
    ("Foundation segmentation", "Very large promptable models (SAM, SAM 2, MobileSAM) trained on billions of masks; "
     "segment whatever a point/box/text prompt indicates, class-agnostic, so they are not directly comparable to "
     "supervised closed-set models (not evaluated here)."),
]


# ---------------------------------------------------------------------------
def write_report(cfg, recs: dict):
    rdir = cfg.results_dir.parent / "report" if cfg.results_dir.name == "results" else cfg.results_dir / "report"
    rdir.mkdir(parents=True, exist_ok=True)
    R = cfg.results_dir
    sem = {k: r for k, r in recs.items() if r["task"] == "semantic"}
    inst = {k: r for k, r in recs.items() if r["task"] == "instance"}
    km = recs.get("kmeans")
    classes = cfg["data"]["classes"]
    D = lambda k: recs[k]["display"]  # noqa: E731
    L = []
    w = L.append
    smoke = cfg["project"].get("smoke")

    w("# Image Segmentation Benchmark - Lab Assignment 4\n")
    if cfg["project"].get("author"):
        w(f"**Author:** {cfg['project']['author']}  ")
    w(f"**Generated:** {dt.datetime.now():%Y-%m-%d %H:%M} "
      f"from run `{cfg['project']['run_id']}` (seed {cfg['project']['seed']})\n")
    if smoke:
        w("> **SMOKE RUN** - tiny dataset and 1 epoch, used only to check the pipeline. These numbers are NOT "
          "results and must not be reported.\n")
    w("All tables, figures and data-driven statements below are generated automatically by `src/report.py` from "
      "saved evaluation outputs. Fractions are reported in [0, 1].\n")

    # ------------------------------------------------------------------ 1
    w("## 1. Tasks\n")
    w("| Task | Output | Models here |\n|---|---|---|\n"
      "| Image classification | one label per image | - |\n"
      "| Object detection | class + box per object | (Faster R-CNN, discussed) |\n"
      "| Semantic segmentation | class id per pixel; same-class objects share a label | FCN, U-Net, U-Net++, SegNet, "
      "DeepLabV3, PSPNet, SegFormer, K-Means (traditional) |\n"
      "| Instance segmentation | class + score + box + separate mask per object | Mask R-CNN, YOLO-seg |\n")
    w("### R-CNN family\n")
    w(CONCEPTS["rcnn"] + "\n")

    # ------------------------------------------------------------------ 2
    w("## 2. Dataset, splits and label policy\n")
    man_p = cfg.split_dir / "split_manifest.json"
    if man_p.exists():
        man = load_json(man_p)
        w(f"* Source: COCO 2017. Classes: {', '.join(classes)} (0 = background).\n"
          f"* Split procedure: {man['procedure']}\n"
          f"* Split files: `data/splits/{{train,val,test}}.txt` (md5 in `split_manifest.json`).\n")
        w("| Split | Images | Source | Instances per class | Crowd anns |\n|---|---|---|---|---|")
        for s, v in man["splits"].items():
            w(f"| {s} | {v['images']} | {v['source']} | "
              f"{', '.join(f'{k}: {n}' for k, n in v['instances'].items())} | {v['crowd_annotations']} |")
        w("")
    w("**Semantic mask policy** (identical for all models): 0 = background, including pixels of the 75 non-selected "
      "COCO classes; 1-5 = selected classes; 255 = ignore (crowd regions of selected classes, augmentation padding "
      "and rotation fill). Overlapping instances are painted from largest to smallest area, so the smaller object "
      "wins. Ignored pixels are excluded from the loss and from every metric.\n")
    w("**Instance representation:** each non-crowd object keeps its own binary mask, class and box (boxes are "
      "recomputed from masks after every geometric transform). Crowd annotations stay in the evaluation json with "
      "`iscrowd=1` (COCOeval ignores them) and are not used as training targets.\n")

    # ------------------------------------------------------------------ 3
    st, it = cfg["semantic_training"], cfg["instance_training"]
    a = cfg["augmentation"]
    w("## 3. Experimental protocol\n")
    w(f"| Setting | Semantic models | Mask R-CNN | YOLO-seg |\n|---|---|---|---|\n"
      f"| Input | {cfg['data']['image_size']}x{cfg['data']['image_size']} resize | "
      f"internal resize min {cfg['instance_models']['maskrcnn']['min_size']} / max "
      f"{cfg['instance_models']['maskrcnn']['max_size']} | letterbox {cfg['instance_models']['yolo_seg']['imgsz']} |\n"
      f"| Epochs | {st['epochs']} | {it['epochs']} | {it['epochs']} |\n"
      f"| Batch | {st['batch_size']} | {it['batch_size']} | {cfg['instance_models']['yolo_seg']['batch']} |\n"
      f"| Optimiser / LR | AdamW / {st['lr']} (wd {st['weight_decay']}), cosine | AdamW / {it['lr']}, cosine | "
      f"AdamW / {it['lr']}, cosine (Ultralytics warm-up) |\n"
      f"| Loss | {st['loss']['ce_weight']} CE + {st['loss']['dice_weight']} Dice | RPN obj + RPN box + cls + box + "
      f"mask BCE | box (IoU) + seg (BCE) + cls + DFL |\n"
      f"| Init | ImageNet encoder | COCO Mask R-CNN, new heads | COCO {cfg['instance_models']['yolo_seg']['checkpoint']}, "
      f"new head |\n| Checkpoint selection | best val mIoU | best val mask AP | Ultralytics val fitness |\n"
      f"| Mixed precision | {'CUDA only' if st['amp'] == 'auto' else st['amp']} | same | same |\n")
    w(f"**Training augmentation** ({'enabled' if a.get('enabled', True) else 'DISABLED'}), in order: random scale "
      f"{a['scale_range']} -> random crop/pad to {cfg['data']['image_size']} (mask pad = 255) -> horizontal flip "
      f"p={a['hflip_p']} -> rotation +/-{a['rotation_deg']} deg (mask nearest, fill 255) -> colour jitter "
      f"{a['color_jitter']} on the image only -> tensor + ImageNet normalisation. Validation/test: resize + "
      "normalise only. Mask R-CNN: flip + colour jitter (resize inside the model). YOLO: Ultralytics built-in "
      "pipeline (mosaic, HSV, scale/translate, flip, rotation 10 deg) - a documented deviation, because forcing the "
      "semantic pipeline onto YOLO would remove parts of its training recipe.\n")
    w("**Deviations:** PSPNet trained without its auxiliary loss and U-Net++ without deep supervision so that all "
      "semantic models share one loss; instance models use their native losses; a shared recipe does not guarantee "
      "that every model reached its best possible performance.\n")
    w("Augmentation sanity checks: `results/plots/augmentation_check_semantic.png`, "
      "`augmentation_check_instance.png`.\n")

    # ------------------------------------------------------------------ 4
    w("## 4. Model configurations\n")
    w("| Model | Implementation | Backbone | OS | Initialisation | Changes for 6 classes | Params (total / trainable) | Frozen |")
    w("|---|---|---|---|---|---|---|---|")
    for k, r in recs.items():
        mi = r.get("model_info", {})
        w(f"| {r['display']} | {mi.get('implementation', '')} | {mi.get('backbone', '')} | {mi.get('output_stride', '')} | "
          f"{mi.get('init', '')} | {mi.get('changes', '')} | {_f(r.get('params_total'))} / "
          f"{_f(r.get('params_trainable'))} | {r.get('frozen_layers', 'N/A')} |")
    env = next(iter(recs.values())).get("environment", {})
    w("\nSoftware/hardware: " + ", ".join(f"{k}={v}" for k, v in env.items()) + "\n")

    # ------------------------------------------------------------------ 5
    w("## 5. Results\n")
    w("### 5.1 Semantic segmentation (test)\n")
    w("mIoU / Dice / precision / recall: macro mean over 6 classes **including background** from a dataset-level "
      "confusion matrix (`*_fg` = 5 foreground classes). Classes absent from both GT and prediction are excluded.\n")
    w(_csv_md(R / "semantic_segmentation_results.csv",
              ["model", "pixel_accuracy", "mIoU", "mIoU_fg", "Dice", "precision", "recall", "boundary_f1",
               "params_total", "weights_size_mb", "throughput_img_s"]))
    if km:
        w("\nK-Means uses a training-only majority-vote cluster->class mapping; it is listed for reference, not as "
          "a competitor. Qualitative per-image clusters: `results/predictions/kmeans/qualitative/`.\n")
    w("### 5.2 Per-class IoU (test)\n")
    w(_csv_md(R / "per_class_iou.csv"))
    w("\n### 5.3 Boundary quality and small objects\n")
    w(f"Boundary F1: tolerance {cfg['evaluation']['boundary_tolerance_px']} px at "
      f"{cfg['data']['image_size']}x{cfg['data']['image_size']}, macro over the 5 foreground classes. "
      "Small-object coverage: mean fraction of each GT instance's pixels predicted as its class (COCO size bins on "
      "original area); detect rate = coverage >= 0.5.\n")
    w(_csv_md(R / "boundary_small_object_results.csv",
              ["model", "boundary_precision", "boundary_recall", "boundary_f1", "so_small_coverage",
               "so_small_detect_rate", "so_medium_coverage", "so_large_coverage", "so_small_count"]))
    w("\n### 5.4 Instance segmentation (test, COCOeval)\n")
    w(f"Mask AP = AP averaged over IoU 0.50:0.05:0.95 (101-point interpolation, macro over 5 classes), "
      f"maxDets={cfg['instance_eval']['max_detections']}, score threshold {cfg['instance_eval']['score_threshold']}, "
      "masks evaluated at original image resolution. Box AP is secondary.\n")
    w(_csv_md(R / "instance_segmentation_results.csv",
              ["model", "mask_AP", "mask_AP50", "mask_AP75", "mask_AR100", "mask_AP_small", "box_AP",
               "params_total", "weights_size_mb", "latency_ms_bs1", "throughput_img_s"]))
    w("\n### 5.5 Efficiency (all models)\n")
    w(_csv_md(R / "segmentation_efficiency_results.csv",
              ["model", "task", "params_total", "params_trainable", "weights_size_mb", "total_train_time_s",
               "total_time_per_epoch_s", "epochs_completed", "best_epoch", "latency_ms_bs1", "throughput_img_s",
               "peak_train_gpu_mem_mb", "peak_infer_gpu_mem_mb", "device", "na_reasons"]))
    e0 = next(iter(recs.values())).get("efficiency", {})
    w(f"\nTiming: {e0.get('timed_images')} test images, {e0.get('warmup_iters')} warm-up calls, device "
      f"synchronised around each timed call; latency at batch 1, throughput at batch "
      f"{e0.get('throughput_batch_size')}. Scope per model is in the `timing_scope` CSV column. Size: fp32 "
      "state_dict, 1 MB = 10^6 bytes. Training time includes data loading, validation and checkpoint writing. "
      "On Apple MPS, peak memory is the maximum of sampled `torch.mps.current_allocated_memory()` (approximate); "
      "on CPU no GPU memory exists (N/A).\n")

    # ------------------------------------------------------------------ 6
    w("## 6. Figures\n")
    figs = [("miou_comparison.png", "Fig 1 - semantic mIoU"), ("dice_comparison.png", "Fig 2 - semantic Dice"),
            ("parameters.png", "Fig 3 - parameters"), ("model_size.png", "Fig 4 - saved model size"),
            ("training_time.png", "Fig 5 - training time"), ("inference_speed.png", "Fig 6 - images / s"),
            ("miou_vs_parameters.png", "Fig 7 - mIoU vs parameters"), ("miou_vs_latency.png", "Fig 8 - mIoU vs latency"),
            ("per_class_iou.png", "Fig 9 - per-class IoU"), ("instance_mask_ap.png", "Fig 10 - Mask R-CNN vs YOLO"),
            ("boundary_small_objects.png", "Boundary F1 and small-object coverage"),
            ("training_curves_semantic.png", "Semantic training curves"),
            ("training_curves_maskrcnn.png", "Mask R-CNN training"), ("training_curves_yolo_seg.png", "YOLO training"),
            ("qualitative_semantic_grid.png", "Qualitative semantic comparison"),
            ("boundary_zoom.png", "Zoomed boundary comparison"), ("instance_comparison.png", "Instance predictions")]
    for f, cap in figs:
        p = cfg.plots_dir / f
        if p.exists():
            w(f"**{cap}**\n\n![{cap}]({_rel(p, rdir)})\n")

    # ------------------------------------------------------------------ 7
    w("## 7. Architecture evolution\n")
    w("| Development | Main idea |\n|---|---|")
    for a_, b_ in EVOLUTION:
        w(f"| {a_} | {b_} |")
    w("")

    # ------------------------------------------------------------------ 8 discussion
    w("## 8. Discussion\n")
    Q = []
    q = Q.append

    def best(dct, fn, maximize=True):
        items = [(k, fn(r)) for k, r in dct.items() if fn(r) is not None and np.isfinite(fn(r))]
        if not items:
            return None, None
        return (max if maximize else min)(items, key=lambda t: t[1])

    if sem:
        k, v = best(sem, lambda r: r["metrics"]["mIoU"])
        q(f"**Q1 Highest mIoU:** {D(k)} ({_f(v)} test mIoU incl. background; "
          f"{_f(sem[k]['metrics']['mIoU_fg'])} foreground-only).")
        k, v = best(sem, lambda r: r["metrics"]["mDice"])
        q(f"**Q2 Highest Dice:** {D(k)} ({_f(v)}).")
        k, v = best(sem, lambda r: r["metrics"].get("boundary_f1"))
        q(f"**Q3 Best boundary quality:** {D(k)} (boundary F1 {_f(v)} at {cfg['evaluation']['boundary_tolerance_px']} px); "
          "see `boundary_zoom.png` for a visual check.")
        k, v = best(sem, lambda r: r["metrics"]["small_objects"].get("small_coverage"))
        q(f"**Q4 Best on small objects (semantic):** {D(k)} (mean coverage of small instances {_f(v)}). " +
          (f"Instance track: {D(best(inst, lambda r: r['metrics']['mask']['AP_small'])[0])} has the higher mask "
           f"AP_small." if inst else ""))
        fg = classes[1:]
        avg = {c: np.nanmean([np.nan if r["metrics"]["per_class"][c]["IoU"] is None else r["metrics"]["per_class"][c]["IoU"]
                               for r in sem.values()]) for c in fg}
        order = sorted(avg, key=lambda c: -avg[c])
        q(f"**Q5 Easiest classes:** {order[0]} ({_f(avg[order[0]])} mean IoU over semantic models), then "
          f"{order[1]} ({_f(avg[order[1]])}). Background IoU averages "
          f"{_f(np.nanmean([r['metrics']['per_class']['background']['IoU'] for r in sem.values()]))} and is reported "
          "separately in the per-class table; it raises the 6-class mIoU relative to the foreground mIoU.")
        q(f"**Q6 Hardest classes:** {order[-1]} ({_f(avg[order[-1]])}), then {order[-2]} ({_f(avg[order[-2]])}). "
          "Classes dominated by thin structures (e.g. bicycle frames) or by small, frequently occluded instances "
          "have many boundary pixels relative to their area, so their IoU drops quickly with small misalignments; "
          "the confusion matrices show what the hardest class is confused with.")
        kp, _ = best(sem, lambda r: r.get("params_total"))
        km_, _ = best(sem, lambda r: r["metrics"]["mIoU"])
        q(f"**Q7 Did the largest architecture win?** The largest semantic model is {D(kp)} "
          f"({_f(sem[kp]['params_total'])} parameters); the best mIoU belongs to {D(km_)}. "
          + ("Yes - they coincide." if kp == km_ else "No - size alone did not decide quality."))
        ps = [(r["params_total"], r["metrics"]["mIoU"]) for r in sem.values() if r.get("params_total")]
        if len(ps) > 2:
            from scipy.stats import spearmanr
            rho = spearmanr([p[0] for p in ps], [p[1] for p in ps]).correlation
            mono = all(b[1] >= a[1] for a, b in zip(sorted(ps), sorted(ps)[1:]))
            q(f"**Q8 Do more parameters always improve mIoU?** {'Yes' if mono else 'No'}: the Spearman rank "
              f"correlation between parameter count and mIoU is {_f(rho, 2)} across {len(ps)} semantic models "
              "(Fig. 7). Architecture (context modules, encoder quality, decoder design) and pretraining matter "
              "as much as size.")
        if "unet" in sem and "unetplusplus" in sem:
            u, p = sem["unet"], sem["unetplusplus"]
            q(f"**Q9 U-Net vs U-Net++:** same ResNet-34 encoder. mIoU {_f(u['metrics']['mIoU'])} vs "
              f"{_f(p['metrics']['mIoU'])}, boundary F1 {_f(u['metrics']['boundary_f1'])} vs "
              f"{_f(p['metrics']['boundary_f1'])}, parameters {_f(u['params_total'])} vs {_f(p['params_total'])}, "
              f"latency {_f(u['efficiency']['latency_ms_bs1'], 1)} vs {_f(p['efficiency']['latency_ms_bs1'], 1)} ms. "
              "U-Net++'s nested dense skip pathways refine encoder features before fusion (smaller semantic gap) "
              "at the cost of many extra high-resolution convolutions.")
        if "unet" in sem and "segnet" in sem:
            u, s_ = sem["unet"], sem["segnet"]
            q(f"**Q10 SegNet vs U-Net:** mIoU {_f(s_['metrics']['mIoU'])} (SegNet) vs {_f(u['metrics']['mIoU'])} "
              f"(U-Net); boundary F1 {_f(s_['metrics']['boundary_f1'])} vs {_f(u['metrics']['boundary_f1'])}. "
              "SegNet's decoder only receives max-pooling indices, i.e. where the maxima were, not the encoder "
              "features themselves, so fine appearance detail must be re-synthesised; U-Net concatenates full "
              "encoder feature maps (more memory, richer detail).")
    q(f"**Q11 FCN vs classification CNN:** {CONCEPTS['fcn']}")
    q(f"**Q12 Skip connections:** {CONCEPTS['skip']}")
    q(f"**Q13 Atrous convolution:** {CONCEPTS['atrous']}")
    q(f"**Q14 ASPP:** {CONCEPTS['aspp']}")
    q(f"**Q15 Multi-scale context in DeepLab:** {CONCEPTS['multiscale']}")
    q(f"**Q16 Pyramid pooling in PSPNet:** {CONCEPTS['ppm']}")
    q(f"**Q17 RoI Align:** {CONCEPTS['roialign']}")
    q(f"**Q18 Mask R-CNN vs Faster R-CNN:** {CONCEPTS['maskvsfaster']}")
    if len(inst) == 2:
        m, y = inst.get("maskrcnn"), inst.get("yolo_seg")
        if m and y:
            mm, ym = m["metrics"]["mask"], y["metrics"]["mask"]
            q(f"**Q19 YOLO-seg vs Mask R-CNN:** mask AP {_f(ym['AP'])} vs {_f(mm['AP'])}, AP50 {_f(ym['AP50'])} vs "
              f"{_f(mm['AP50'])}, AP75 {_f(ym['AP75'])} vs {_f(mm['AP75'])}, AP_small {_f(ym['AP_small'])} vs "
              f"{_f(mm['AP_small'])}; size {_f(y['weights_size_mb'], 1)} vs {_f(m['weights_size_mb'], 1)} MB; "
              f"parameters {_f(y.get('params_total'))} vs {_f(m.get('params_total'))}. Overlapping objects: "
              "Mask R-CNN predicts each mask inside its own RoI, so touching same-class objects keep separate "
              "masks as long as the boxes survive NMS; YOLO's prototype masks are cropped by the box, which can "
              "leak or truncate where boxes overlap (see `instance_comparison.png`).")
            fy, fm = y["efficiency"]["latency_ms_bs1"], m["efficiency"]["latency_ms_bs1"]
            fast = "YOLO-seg" if fy < fm else "Mask R-CNN"
            q(f"**Q20 Faster instance model:** {fast} ({_f(min(fy, fm), 1)} vs {_f(max(fy, fm), 1)} ms/image at "
              f"batch 1, end-to-end incl. pre/post-processing; throughput {_f(y['efficiency']['throughput_img_s'], 1)} "
              f"vs {_f(m['efficiency']['throughput_img_s'], 1)} img/s).")
            better = "YOLO-seg" if ym["AP"] > mm["AP"] else "Mask R-CNN"
            q(f"**Q21 Better masks:** {better} by mask AP (.50:.95). AP75, the stricter threshold, "
              f"{'agrees' if (ym['AP75'] > mm['AP75']) == (ym['AP'] > mm['AP']) else 'disagrees'} with this ranking.")
    if "segformer" in sem:
        sf = sem["segformer"]
        cnn = {k: r for k, r in sem.items() if k != "segformer"}
        kb, vb = best(cnn, lambda r: r["metrics"]["mIoU"])
        q(f"**Q22 SegFormer advantages:** {_f(sf['params_total'])} parameters, {_f(sf['weights_size_mb'], 1)} MB, "
          f"{_f(sf['efficiency']['throughput_img_s'], 1)} img/s, mIoU {_f(sf['metrics']['mIoU'])}. Its hierarchical "
          "encoder has a global receptive field from the first stage (efficient self-attention), produces "
          "multi-scale features without positional encodings (robust to resolution changes), and the all-MLP "
          "decoder is very light compared with ASPP/PPM heads on a dilated ResNet-50.")
        n_beat = sum(sf["metrics"]["mIoU"] > r["metrics"]["mIoU"] for r in cnn.values())
        q(f"**Q23 Did the Transformer beat the CNNs?** SegFormer-B0 outperformed {n_beat} of {len(cnn)} CNN models "
          f"in mIoU; the best CNN is {D(kb)} ({_f(vb)}) vs SegFormer {_f(sf['metrics']['mIoU'])}. "
          "B0 is the smallest variant, so the comparison is also a compute-budget comparison.")
    # ablations
    ref = "unet"
    ab = {t: _ablation(cfg, t, ref) for t in ["no_pretrain", "res256", "no_aug"]}
    base = sem.get(ref)
    cmd = "python run_benchmark.py --task semantic --model unet --tag {t} --set {s}"
    if base and ab["no_pretrain"]:
        q(f"**Q24 Pretrained initialisation:** U-Net mIoU {_f(base['metrics']['mIoU'])} (ImageNet encoder) vs "
          f"{_f(ab['no_pretrain']['metrics']['mIoU'])} (random init) with the same budget.")
    else:
        q("**Q24 Pretrained initialisation:** N/A - ablation not run. Run `" +
          cmd.format(t="no_pretrain", s="semantic_training.pretrained=false") + "`.")
    if base and ab["res256"]:
        r2 = ab["res256"]
        q(f"**Q25 Resolution vs quality:** U-Net mIoU {_f(base['metrics']['mIoU'])} at "
          f"{base['input_resolution']} vs {_f(r2['metrics']['mIoU'])} at {r2['input_resolution']}; small-object "
          f"coverage {_f(base['metrics']['small_objects']['small_coverage'])} vs "
          f"{_f(r2['metrics']['small_objects']['small_coverage'])}. (Note the evaluation resolution changes with the "
          "input resolution.)")
        q(f"**Q26 Resolution vs memory:** peak training memory {_f(base['training'].get('peak_train_gpu_mem_mb'), 0)} "
          f"MB vs {_f(r2['training'].get('peak_train_gpu_mem_mb'), 0)} MB; activations scale ~quadratically with "
          "side length.")
    else:
        q("**Q25/Q26 Resolution:** N/A - ablation not run. Run `" +
          cmd.format(t="res256", s="data.image_size=256") + "`.")
    if base and ab["no_aug"]:
        q(f"**Q27 Augmentation:** U-Net test mIoU {_f(base['metrics']['mIoU'])} with augmentation vs "
          f"{_f(ab['no_aug']['metrics']['mIoU'])} without.")
    else:
        q("**Q27 Augmentation:** N/A - ablation not run. Run `" +
          cmd.format(t="no_aug", s="augmentation.enabled=false") + "`.")
    gaps, conv = {}, {}
    for k in sem:
        h = _history(cfg, k)
        if h is None or h.empty:
            continue
        gaps[k] = float(h["train_mIoU"].iloc[-1] - h["val_mIoU"].iloc[-1])
        target = 0.95 * h["val_mIoU"].max()
        conv[k] = int(h.loc[h["val_mIoU"] >= target, "epoch"].iloc[0])
    if gaps:
        k = max(gaps, key=gaps.get)
        q(f"**Q28 Most overfitting:** {D(k)} - largest final-epoch gap between training and validation mIoU "
          f"({_f(gaps[k])}). Note that training mIoU is measured on augmented batches.")
        k = min(conv, key=conv.get)
        q(f"**Q29 Fastest convergence:** {D(k)} reached 95% of its best validation mIoU at epoch {conv[k]} "
          f"(per model: {', '.join(f'{D(m)} {e}' for m, e in conv.items())}).")
    for line in Q:
        w("- " + line)
    w("")

    # ------------------------------------------------------------------ deployment
    w("### Deployment recommendations (Q30-Q34)\n")
    w("Rules are stated explicitly; they use only the measured numbers above. No phone, UAV or robot hardware "
      "was measured - throughput is from the benchmark device.\n")
    if sem:
        def ips(r):
            return r["efficiency"].get("throughput_img_s") or 0
        small = {k: r for k, r in sem.items() if (r.get("weights_size_mb") or 1e9) <= 50}
        k_uav, _ = best(small or sem, lambda r: r["metrics"]["mIoU"])
        w(f"- **Q30 UAV** (rule: best mIoU among semantic models with weights <= 50 MB): **{D(k_uav)}** - mIoU "
          f"{_f(sem[k_uav]['metrics']['mIoU'])}, {_f(ips(sem[k_uav]), 1)} img/s, {_f(sem[k_uav]['weights_size_mb'], 1)} MB, "
          f"inference memory {_f(sem[k_uav]['efficiency'].get('peak_infer_gpu_mem_mb'), 0)} MB. Aerial viewpoints, "
          "altitude-dependent scale and tiny people/vehicles are not represented in this COCO subset.")
        if inst:
            k_rob, _ = best(inst, lambda r: r["metrics"]["mask"]["AR100"])
            w(f"- **Q31 Robot** (rule: instance model with the highest mask recall AR@100, because a missed person is "
              f"the costliest error): **{D(k_rob)}** (AR {_f(inst[k_rob]['metrics']['mask']['AR100'])}, "
              f"{_f(inst[k_rob]['efficiency']['latency_ms_bs1'], 1)} ms). Separate instances are needed to track and "
              "avoid individual people/vehicles. Obstacles, furniture, stairs, low light and motion blur are not in "
              "the evaluated classes.")
        mob = sorted(sem.items(), key=lambda t: t[1].get("params_total") or 1e12)[:3]
        k_ph = max(mob, key=lambda t: t[1]["metrics"]["mIoU"])[0]
        w(f"- **Q32 Smartphone** (rule: best mIoU among the three smallest semantic models): **{D(k_ph)}** - "
          f"{_f(sem[k_ph]['params_total'])} parameters, {_f(sem[k_ph]['weights_size_mb'], 1)} MB fp32 "
          f"(~{_f((sem[k_ph]['weights_size_mb'] or 0) / 4, 1)} MB after int8 quantisation, not measured). "
          "Further compression: fp16/int8 quantisation, pruning, Core ML / TFLite export; real phone latency and "
          "power must be measured on the device.")
        k_cl, _ = best(sem, lambda r: r["metrics"]["mIoU"])
        line = f"- **Q33 Cloud** (rule: highest quality regardless of cost): semantic **{D(k_cl)}** (mIoU {_f(sem[k_cl]['metrics']['mIoU'])})"
        if inst:
            k_ci, _ = best(inst, lambda r: r["metrics"]["mask"]["AP"])
            line += f"; instance **{D(k_ci)}** (mask AP {_f(inst[k_ci]['metrics']['mask']['AP'])})"
        w(line + ". A server GPU absorbs the extra parameters/latency; batching raises throughput further.")
        # Pareto knee: maximise normalised mIoU minus normalised log-latency
        pts = {k: (r["metrics"]["mIoU"], r["efficiency"]["latency_ms_bs1"]) for k, r in sem.items()
               if r["efficiency"].get("latency_ms_bs1")}
        if pts:
            mi = np.array([v[0] for v in pts.values()]); la = np.log(np.array([v[1] for v in pts.values()]))
            sc = (mi - mi.min()) / (np.ptp(mi) + 1e-9) - (la - la.min()) / (np.ptp(la) + 1e-9)
            kk = list(pts)[int(np.argmax(sc))]
            pareto = [k for k, (m_, l_) in pts.items()
                      if not any(m2 >= m_ and l2 <= l_ and (m2, l2) != (m_, l_) for m2, l2 in pts.values())]
            w(f"- **Q34 Best speed-quality balance** (rule: maximise normalised mIoU minus normalised log-latency; "
              f"scenario = real-time UAV/robot perception): **{D(kk)}**. Pareto-optimal semantic models: "
              f"{', '.join(D(k) for k in pareto)} (Fig. 8).")
    # common errors
    if sem:
        tot = None
        for k in sem:
            p = cfg.cm_dir / f"{k}.csv"
            if p.exists():
                cm = np.loadtxt(p, delimiter=",", skiprows=1)
                cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                tot = cmn if tot is None else tot + cmn
        if tot is not None:
            tot = tot / len(sem)
            np.fill_diagonal(tot, 0)
            idx = np.dstack(np.unravel_index(np.argsort(-tot.ravel()), tot.shape))[0][:3]
            errs = ", ".join(f"{classes[i]} -> {classes[j]} ({_f(tot[i, j])})" for i, j in idx)
            w(f"\n**Q35 Common errors:** the largest average confusions (row-normalised, mean over semantic models) "
              f"are {errs}. Use `results/predictions/<model>/panels/` (red = wrong pixel) and `boundary_zoom.png` "
              "to describe the visual pattern behind these numbers (missed thin parts, occlusion, small/distant "
              "objects, boundary bleeding).\n")

    # ------------------------------------------------------------------ outputs
    w("## 9. Reproducibility and outputs\n")
    w("* Config: `configuration.yaml`; per-run snapshot in `logs/run_config_<run_id>.json` and inside every "
      "`results/raw/<model>.json`.\n* Splits: `data/splits/`; class map + policy: `data/splits/split_manifest.json`."
      "\n* Histories: `logs/<model>/history.csv`; checkpoints: `checkpoints/best_<model>.pt`."
      "\n* Predictions: `results/predictions/<model>/`; confusion matrices: `results/confusion_matrices/`.\n")
    missing = [m for m in ["kmeans", "fcn_resnet50", "unet", "unetplusplus", "segnet", "deeplabv3", "pspnet",
                           "segformer", "maskrcnn", "yolo_seg"] if m not in recs]
    if missing:
        w(f"**Not yet evaluated (N/A):** {', '.join(missing)} - run them with `run_benchmark.py`.\n")
    (rdir / "REPORT.md").write_text("\n".join(L))
    return rdir / "REPORT.md"
