"""
utils.py - logging, JSON helpers, device synchronisation, memory tracking,
parameter counting and checkpoint size measurement.
"""
from __future__ import annotations

import json
import logging
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
_HOME = str(Path.home())


def scrub(text: str) -> str:
    """Remove machine-specific absolute paths (they reveal user/host names) from
    anything written to logs or result files: repo root -> '.', home -> '~'."""
    if not isinstance(text, str):
        return text
    return text.replace(_ROOT, ".").replace(_HOME, "~")


class _ScrubFormatter(logging.Formatter):
    def format(self, record):
        return scrub(super().format(record))


# --------------------------------------------------------------------------
# Logging / IO
# --------------------------------------------------------------------------
def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = _ScrubFormatter("%(asctime)s | %(name)s | %(message)s", "%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
                   for h in logger.handlers):
            fh = logging.FileHandler(log_file)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return scrub(str(o))
        return super().default(o)


def _clean_nan(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, str):
        return scrub(o)
    if isinstance(o, Path):
        return scrub(str(o))
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    return o


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean_nan(obj), f, indent=2, cls=_NpEncoder)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Device helpers
# --------------------------------------------------------------------------
def device_sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class MemoryTracker:
    """Peak accelerator memory.

    CUDA: torch.cuda.max_memory_allocated (exact peak of tensors allocated by PyTorch).
    MPS : maximum of torch.mps.current_allocated_memory() sampled after every
          step (an approximation of the true peak; documented in the README).
    CPU : no GPU -> None; peak process RSS is reported separately.
    """

    def __init__(self, device):
        self.device = device
        self.peak = 0
        self.reset()

    def reset(self):
        import torch
        self.peak = 0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def sample(self):
        import torch
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.current_allocated_memory())

    def peak_mb(self):
        import torch
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 1e6
        if self.device.type == "mps":
            self.sample()
            return self.peak / 1e6
        return None


def process_peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes
    return r / 1e6 if sys.platform == "darwin" else r * 1024 / 1e6


# --------------------------------------------------------------------------
# Model size
# --------------------------------------------------------------------------
def count_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def file_size_mb(path: Path) -> float | None:
    """Size in MB using the decimal convention 1 MB = 1,000,000 bytes."""
    path = Path(path)
    return os.path.getsize(path) / 1e6 if path.exists() else None


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0
