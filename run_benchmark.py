#!/usr/bin/env python
"""
run_benchmark.py - single entry point for the segmentation benchmark.

Examples
  python run_benchmark.py --task prepare                      # build COCO subset, splits, masks, YOLO export
  python run_benchmark.py --task check_data                   # augmentation sanity figures
  python run_benchmark.py --task traditional                  # K-Means baseline
  python run_benchmark.py --task semantic --model unet
  python run_benchmark.py --task semantic --model all
  python run_benchmark.py --task instance --model maskrcnn
  python run_benchmark.py --task instance --model yolo_seg
  python run_benchmark.py --task all --model all              # everything
  python run_benchmark.py --task semantic --model all --eval-only   # re-evaluate saved checkpoints
  python run_benchmark.py --task report                       # rebuild CSVs, plots, report from saved results
  python run_benchmark.py --task semantic --model unet --tag res256 --set data.image_size=256   # ablation
  python run_benchmark.py --smoke --task all --model all      # tiny end-to-end pipeline check
"""
from __future__ import annotations

import argparse
import os
import sys

# ops without an Apple-MPS kernel (e.g. some unpooling/detection ops) fall back to CPU instead of crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import traceback

import torch

from src.config import (INSTANCE_MODELS, SEMANTIC_MODELS, get_device, load_config, set_seed, use_amp)
from src.utils import get_logger


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="all",
                   choices=["prepare", "check_data", "traditional", "semantic", "instance", "all", "report"])
    p.add_argument("--model", default="all", help="model key or 'all'")
    p.add_argument("--config", default="configuration.yaml")
    p.add_argument("--eval-only", action="store_true", help="skip training, evaluate saved best checkpoints")
    p.add_argument("--resume", action="store_true", help="resume training from last_<model>_train.pt")
    p.add_argument("--force", action="store_true", help="rebuild dataset (prepare)")
    p.add_argument("--smoke", action="store_true", help="tiny settings from the 'smoke' section of the config")
    p.add_argument("--synthetic", action="store_true",
                   help="with --smoke: use a generated shapes dataset in smoke/coco_synthetic (offline test)")
    p.add_argument("--tag", default=None, help="ablation tag: results/checkpoints/logs go to */ablations/<tag>")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. data.image_size=256")
    return p.parse_args()


def _models(arg, pool):
    if arg == "all":
        return pool
    names = [m.strip() for m in arg.split(",")]
    bad = [m for m in names if m not in pool]
    if bad:
        raise SystemExit(f"Unknown model(s) {bad} for this task. Choose from {pool}")
    return names


# ---------------------------------------------------------------------------
def run_semantic(cfg, name, device, args, log):
    from src.benchmark import build_record, semantic_efficiency
    from src.evaluate import evaluate_semantic, semantic_predictor
    from src.models import get_segmentation_model
    from src.train import train_semantic
    t = cfg["semantic_training"]
    if not args.eval_only:
        train_semantic(cfg, name, device, resume=args.resume)
    w = cfg.ckpt_dir / f"best_{name}.pt"
    if not w.exists():
        raise FileNotFoundError(f"{w} not found - train the model first")
    set_seed(cfg["project"]["seed"])
    model = get_segmentation_model(name, cfg.num_classes, t["pretrained"], cfg)
    model.load_state_dict(torch.load(w, map_location="cpu"))
    model.to(device).eval()
    amp = use_amp(t["amp"], device)
    metrics = evaluate_semantic(cfg, name, semantic_predictor(model, device, amp))
    eff = semantic_efficiency(cfg, model, device, amp)
    eff["precision"] = "fp16 autocast" if amp else "fp32"
    rec = build_record(cfg, name, "semantic", metrics, eff, model, device,
                       extra={"frozen_layers": "none (all layers trained)"})
    log.info(f"{name}: test mIoU={metrics['mIoU']:.4f}, latency={eff['latency_ms_bs1']:.1f} ms")
    return rec


def run_maskrcnn(cfg, device, args, log):
    from src.benchmark import build_record, maskrcnn_efficiency
    from src.evaluate import evaluate_instance, maskrcnn_predict
    from src.models import get_segmentation_model
    from src.train import train_maskrcnn
    if not args.eval_only:
        train_maskrcnn(cfg, device, resume=args.resume)
    w = cfg.ckpt_dir / "best_maskrcnn.pt"
    model = get_segmentation_model("maskrcnn", cfg.num_classes, True, cfg)
    model.load_state_dict(torch.load(w, map_location="cpu"))
    model.to(device).eval()
    metrics = evaluate_instance(cfg, "maskrcnn", lambda paths, imgs: maskrcnn_predict(model, imgs, device))
    eff = maskrcnn_efficiency(cfg, model, device)
    tbl = cfg["instance_models"]["maskrcnn"]["trainable_backbone_layers"]
    return build_record(cfg, "maskrcnn", "instance", metrics, eff, model, device,
                        extra={"frozen_layers": f"ResNet stem + first {5 - tbl} stage(s) frozen; "
                                                "FrozenBatchNorm2d in backbone (torchvision default)"})


def run_yolo(cfg, device, args, log):
    from ultralytics import YOLO
    from src.benchmark import build_record, yolo_efficiency
    from src.evaluate import evaluate_instance, yolo_predict
    from src.train import train_yolo
    if not args.eval_only:
        train_yolo(cfg, device, resume=args.resume)
    w = cfg.ckpt_dir / "best_yolo_seg_ultralytics.pt"
    yolo = YOLO(str(w))
    bs = cfg["instance_models"]["yolo_seg"]["batch"]
    metrics = evaluate_instance(cfg, "yolo_seg", lambda paths, imgs: yolo_predict(yolo, paths, cfg, device, imgs),
                                batch_size=bs)
    eff = yolo_efficiency(cfg, yolo, device)
    tot = sum(p.numel() for p in yolo.model.parameters())
    dfl = sum(p.numel() for n, p in yolo.model.named_parameters() if ".dfl" in n)
    import ultralytics
    return build_record(cfg, "yolo_seg", "instance", metrics, eff, None, device,
                        extra={"params_total": tot, "params_trainable": tot - dfl,
                               "frozen_layers": "DFL integral layer (fixed, Ultralytics default)",
                               "yolo_variant": cfg["instance_models"]["yolo_seg"]["checkpoint"],
                               "ultralytics_version": ultralytics.__version__,
                               "inference_settings": {k: cfg["instance_eval"][k] for k in
                                                      ["score_threshold", "nms_iou", "max_detections"]},
                               "ultralytics_checkpoint_size_mb": (w.stat().st_size / 1e6)})


def run_kmeans(cfg, device, args, log):
    from src.benchmark import build_record, kmeans_efficiency
    from src.traditional import run_traditional
    seg, metrics = run_traditional(cfg, retrain=not args.eval_only)
    eff = kmeans_efficiency(cfg, seg)
    return build_record(cfg, "kmeans", "traditional", metrics, eff, None, torch.device("cpu"),
                        extra={"params_total": None, "params_trainable": None,
                               "kmeans_clusters": cfg["traditional"]["global_k"]})


def finalize(cfg, log):
    from src.benchmark import aggregate_results
    from src.report import write_report
    from src.visualize import make_all_plots
    recs = aggregate_results(cfg)
    if recs:
        make_all_plots(cfg, recs)
        write_report(cfg, recs)
        log.info(f"CSVs, plots and report updated in {cfg.results_dir} and report/")


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    sets = list(args.set)
    if args.tag:
        base = "smoke/" if args.smoke else ""
        sets += [f"paths.results_dir={base}results/ablations/{args.tag}",
                 f"paths.checkpoints_dir={base}checkpoints/ablations/{args.tag}",
                 f"paths.logs_dir={base}logs/ablations/{args.tag}"]
    if args.synthetic:
        if not args.smoke:
            raise SystemExit("--synthetic is only allowed together with --smoke")
        sets += ["paths.coco_root=smoke/coco_synthetic", "data.download_missing=false"]
    cfg = load_config(args.config, smoke=args.smoke, overrides=sets)
    if args.synthetic and not (cfg.coco_root / "annotations" / "instances_val2017.json").exists():
        from src.synthetic import make_synthetic_coco
        make_synthetic_coco(cfg.coco_root)
    if args.tag:
        cfg["project"]["ablation_tag"] = args.tag
    log = get_logger("benchmark", cfg.logs_dir / "run_benchmark.log")
    device = get_device(cfg["project"]["device"])
    set_seed(cfg["project"]["seed"])
    log.info(f"run_id={cfg['project']['run_id']} device={device} task={args.task} model={args.model}"
             f"{' [SMOKE]' if args.smoke else ''}{' tag=' + args.tag if args.tag else ''}")
    from src.utils import save_json
    save_json(dict(cfg), cfg.logs_dir / f"run_config_{cfg['project']['run_id']}.json")

    if args.task == "prepare":
        from src.prepare_data import prepare_dataset
        prepare_dataset(cfg, force=args.force)
        return
    if not (cfg.data_dir / "PREPARED.json").exists():
        raise SystemExit("Dataset not prepared. Run: python run_benchmark.py --task prepare")
    if args.task == "check_data":
        from src.visualize import augmentation_check
        augmentation_check(cfg)
        log.info(f"Saved augmentation checks to {cfg.plots_dir}")
        return
    if args.task == "report":
        finalize(cfg, log)
        return

    jobs = []
    if args.task in ("traditional", "all") and args.model in ("all", "kmeans"):
        jobs.append(("kmeans", run_kmeans))
    if args.task in ("semantic", "all"):
        pool = SEMANTIC_MODELS if args.task == "semantic" or args.model == "all" else \
            [m for m in args.model.split(",") if m in SEMANTIC_MODELS]
        for m in (_models(args.model, SEMANTIC_MODELS) if args.task == "semantic" else pool):
            jobs.append((m, lambda c, d, a, l, m=m: run_semantic(c, m, d, a, l)))
    if args.task in ("instance", "all"):
        pool = INSTANCE_MODELS if args.task == "instance" or args.model == "all" else \
            [m for m in args.model.split(",") if m in INSTANCE_MODELS]
        for m in (_models(args.model, INSTANCE_MODELS) if args.task == "instance" else pool):
            jobs.append((m, run_maskrcnn if m == "maskrcnn" else run_yolo))

    failed = []
    for name, fn in jobs:
        log.info(f"========== {name} ==========")
        try:
            fn(cfg, device, args, log)
        except Exception as e:  # keep the benchmark going; failure is reported, never hidden
            failed.append(name)
            log.error(f"{name} FAILED: {e}\n{traceback.format_exc()}")
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()
    finalize(cfg, log)
    if failed:
        log.error(f"Failed models: {failed} (see logs). Their rows are absent from the CSVs.")
        sys.exit(1)


if __name__ == "__main__":
    main()
