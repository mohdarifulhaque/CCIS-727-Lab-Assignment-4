"""
traditional.py - Model 1: non-deep-learning baseline (K-Means colour segmentation).

Two uses:
 1. QUALITATIVE (per image): K-Means with k = per_image_k on CIE-Lab colours of a
    single image. Cluster ids are arbitrary and NOT class labels; they group
    pixels of similar colour (sky, road, a shirt), which rarely coincide with
    semantic objects - a person wearing two colours is split, a brown dog on
    brown grass is merged.
 2. QUANTITATIVE (valid class mapping, training data only):
    a) fit ONE global MiniBatchKMeans (global_k clusters) on pixels sampled from
       TRAINING images only;
    b) map every cluster to the semantic class that is most frequent among the
       training pixels assigned to it (majority vote, ignore pixels excluded);
    c) apply the frozen clusters + mapping to test pixels.
    No test label is ever used to build the mapping.
"""
from __future__ import annotations

import pickle
import time

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans, MiniBatchKMeans

from .dataset import SemanticSegDataset
from .mask_utils import colorize
from .transforms import denormalize
from .utils import get_logger, save_json


def pixel_features(img_rgb: np.ndarray, mode: str = "lab") -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    h, w = lab.shape[:2]
    if mode == "lab_xy":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        lab = np.concatenate([lab, (xx / w)[..., None] * 0.5, (yy / h)[..., None] * 0.5], -1)
    return lab.reshape(-1, lab.shape[-1])


class KMeansSegmenter:
    def __init__(self, k=32, mode="lab", seed=42):
        self.k, self.mode, self.seed = k, mode, seed
        self.km, self.mapping = None, None

    def fit(self, cfg, log=None):
        tc = cfg["traditional"]
        ds = SemanticSegDataset(cfg, "train")
        rng = np.random.default_rng(self.seed)
        n_img = min(len(ds), tc["max_train_images"])
        order = rng.permutation(len(ds))[:n_img]
        S = cfg["data"]["image_size"]
        feats, labels = [], []
        for i in order:
            img, mask = ds.load_raw(int(i))
            img = cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (S, S), interpolation=cv2.INTER_NEAREST).reshape(-1)
            f = pixel_features(img, self.mode)
            valid = np.where(mask != cfg.ignore_index)[0]
            sel = rng.choice(valid, min(len(valid), tc["pixels_per_image"]), replace=False)
            feats.append(f[sel]); labels.append(mask[sel])
        X, Y = np.concatenate(feats), np.concatenate(labels)
        self.km = MiniBatchKMeans(n_clusters=self.k, random_state=self.seed, batch_size=4096, n_init=3).fit(X)
        cl = self.km.predict(X)
        counts = np.zeros((self.k, cfg.num_classes), np.int64)
        np.add.at(counts, (cl, Y.astype(int)), 1)
        self.mapping = counts.argmax(1)
        if log:
            log.info(f"K-Means fit on {len(X)} training pixels from {n_img} images; "
                     f"cluster->class histogram of mapping: {np.bincount(self.mapping, minlength=cfg.num_classes).tolist()}")
        return {"train_pixels": int(len(X)), "train_images": int(n_img),
                "cluster_to_class": self.mapping.tolist(), "cluster_class_counts": counts.tolist()}

    def predict_image(self, img_rgb):
        h, w = img_rgb.shape[:2]
        cl = self.km.predict(pixel_features(img_rgb, self.mode))
        return self.mapping[cl].reshape(h, w)

    def predictor(self, cfg):
        mean, std = cfg["data"]["mean"], cfg["data"]["std"]

        def fn(x):
            preds = [self.predict_image(denormalize(xi, mean, std)) for xi in x]
            return torch.from_numpy(np.stack(preds).astype(np.int64))
        return fn

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"km": self.km, "mapping": self.mapping, "k": self.k, "mode": self.mode}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        o = cls(d["k"], d["mode"]); o.km, o.mapping = d["km"], d["mapping"]
        return o


def per_image_kmeans(img_rgb, k=4, seed=42):
    f = pixel_features(img_rgb, "lab")
    lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(f)
    return lab.reshape(img_rgb.shape[:2])


def qualitative_panels(cfg, n=None):
    """image | per-image K-Means clusters (arbitrary colours) | GT, for test images."""
    out = cfg.pred_dir / "kmeans" / "qualitative"
    out.mkdir(parents=True, exist_ok=True)
    ds = SemanticSegDataset(cfg, "test")
    n = n or cfg["evaluation"]["num_visualizations"]
    S = cfg["data"]["image_size"]
    rng = np.random.default_rng(0)
    pal = rng.integers(0, 255, (64, 3)).astype(np.uint8)
    for i in range(min(n, len(ds))):
        img, mask = ds.load_raw(i)
        img = cv2.resize(img, (S, S)); mask = cv2.resize(mask, (S, S), interpolation=cv2.INTER_NEAREST)
        cl = per_image_kmeans(img, cfg["traditional"]["per_image_k"])
        panel = np.concatenate([img, pal[cl], colorize(mask)], 1)
        cv2.imwrite(str(out / f"{ds.images[i]['id']:012d}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def run_traditional(cfg, retrain=False):
    from .evaluate import evaluate_semantic
    log = get_logger("kmeans", cfg.logs_dir / "kmeans" / "train.log")
    tc = cfg["traditional"]
    path = cfg.ckpt_dir / "best_kmeans.pkl"
    t0 = time.perf_counter()
    if path.exists() and not retrain:
        seg = KMeansSegmenter.load(path); fit_info = {"loaded": str(path)}
        train_time = None
    else:
        seg = KMeansSegmenter(tc["global_k"], tc["features"], cfg["project"]["seed"])
        fit_info = seg.fit(cfg, log)
        seg.save(path)
        train_time = time.perf_counter() - t0
        save_json({"total_train_time_s": train_time, "epochs_completed": None, "best_epoch": None,
                   "selection_metric": "none (unsupervised fit + training-only mapping)",
                   "train_time_per_epoch_s": None, "total_time_per_epoch_s": None,
                   "peak_train_gpu_mem_mb": None, "precision": "fp32 (CPU, scikit-learn)",
                   "batch_size": None, "fit_info": fit_info,
                   "time_includes": "image loading + feature extraction + K-Means fit + mapping"},
                  cfg.logs_dir / "kmeans" / "training_summary.json")
    qualitative_panels(cfg)
    metrics = evaluate_semantic(cfg, "kmeans", seg.predictor(cfg))
    return seg, metrics
