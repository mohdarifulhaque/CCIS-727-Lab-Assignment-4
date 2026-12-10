"""
config.py - configuration loading, path management, seeding, device selection,
and environment/version capture shared by every part of the benchmark.
"""
from __future__ import annotations

import copy
import datetime as _dt
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

SEMANTIC_MODELS = ["fcn_resnet50", "unet", "unetplusplus", "segnet",
                   "deeplabv3", "pspnet", "segformer"]
INSTANCE_MODELS = ["maskrcnn", "yolo_seg"]
TRADITIONAL_MODELS = ["kmeans"]


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _parse_override(s: str):
    """'a.b.c=value' -> nested dict, value parsed with YAML rules."""
    key, val = s.split("=", 1)
    out = cur = {}
    parts = key.split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(val)
    return out


class Config(dict):
    """dict with attribute-style helpers for paths."""

    @property
    def data_dir(self) -> Path: return ROOT / self["paths"]["data_dir"]
    @property
    def coco_root(self) -> Path: return ROOT / self["paths"]["coco_root"]
    @property
    def ckpt_dir(self) -> Path: return ROOT / self["paths"]["checkpoints_dir"]
    @property
    def results_dir(self) -> Path: return ROOT / self["paths"]["results_dir"]
    @property
    def logs_dir(self) -> Path: return ROOT / self["paths"]["logs_dir"]
    @property
    def plots_dir(self) -> Path: return self.results_dir / "plots"
    @property
    def pred_dir(self) -> Path: return self.results_dir / "predictions"
    @property
    def raw_dir(self) -> Path: return self.results_dir / "raw"
    @property
    def cm_dir(self) -> Path: return self.results_dir / "confusion_matrices"
    @property
    def split_dir(self) -> Path: return self.data_dir / "splits"
    @property
    def ann_dir(self) -> Path: return self.data_dir / "annotations"
    @property
    def mask_dir(self) -> Path: return self.data_dir / "masks"
    @property
    def yolo_dir(self) -> Path: return self.data_dir / "yolo"
    @property
    def num_classes(self) -> int: return len(self["data"]["classes"])
    @property
    def ignore_index(self) -> int: return int(self["data"]["ignore_index"])

    def ensure_dirs(self):
        for d in [self.data_dir, self.ckpt_dir, self.results_dir, self.logs_dir,
                  self.plots_dir, self.pred_dir, self.raw_dir, self.cm_dir,
                  self.split_dir, self.ann_dir, self.mask_dir]:
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path = ROOT / "configuration.yaml", smoke: bool = False,
                overrides: list[str] | None = None) -> Config:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    smoke_cfg = cfg.pop("smoke", {})
    if smoke:
        _deep_update(cfg, copy.deepcopy(smoke_cfg))
        cfg["project"]["smoke"] = True
    for o in overrides or []:
        _deep_update(cfg, _parse_override(o))
    if not cfg["project"].get("run_id"):
        cfg["project"]["run_id"] = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    c = Config(cfg)
    c.ensure_dirs()
    return c


def set_seed(seed: int = 42, deterministic: bool = False):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(pref: str = "auto"):
    import torch
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def use_amp(cfg_value, device) -> bool:
    if cfg_value == "auto":
        return device.type == "cuda"
    return bool(cfg_value) and device.type == "cuda"


def environment_info(device=None) -> dict:
    """Software/hardware versions stored with every measurement."""
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor() or platform.machine()}
    try:
        import torch, torchvision
        info.update(torch=torch.__version__, torchvision=torchvision.__version__)
        if device is not None:
            info["device"] = str(device)
            if device.type == "cuda":
                info["gpu"] = torch.cuda.get_device_name(0)
            elif device.type == "mps":
                info["gpu"] = "Apple Silicon GPU (MPS)"
            else:
                info["gpu"] = "none (CPU)"
    except ImportError:
        pass
    for mod in ["transformers", "ultralytics", "cv2", "sklearn", "pycocotools"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except Exception:
            pass
    return info
