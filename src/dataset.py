"""
dataset.py - PyTorch datasets for the semantic and instance tracks.

Both read the SAME split files / annotation json produced by prepare_data.py,
so every model sees identical images.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .mask_utils import ann_to_mask
from .transforms import (InstanceTrainTransform, SemanticEvalTransform,
                         SemanticTrainTransform, masks_to_boxes_np)


def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_split_json(cfg, split):
    with open(cfg.ann_dir / f"instances_{split}.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
class SemanticSegDataset(Dataset):
    """Returns (image tensor 3xSxS normalised, mask tensor SxS int64, image_id)."""

    def __init__(self, cfg, split: str, train: bool = False, limit: int | None = None):
        self.cfg, self.split = cfg, split
        coco = load_split_json(cfg, split)
        self.images = coco["images"][:limit] if limit else coco["images"]
        use_aug = train and cfg["augmentation"].get("enabled", True)
        self.tf = SemanticTrainTransform(cfg) if use_aug else SemanticEvalTransform(cfg)

    def __len__(self):
        return len(self.images)

    def image_path(self, i):
        return self.cfg.coco_root / self.images[i]["file_name"]

    def load_raw(self, i):
        im = self.images[i]
        img = read_rgb(self.image_path(i))
        mask = cv2.imread(str(self.cfg.mask_dir / self.split / f"{im['id']:012d}.png"), cv2.IMREAD_UNCHANGED)
        return img, mask

    def __getitem__(self, i):
        img, mask = self.load_raw(i)
        x, y = self.tf(img, mask)
        return x, y, self.images[i]["id"]


# ---------------------------------------------------------------------------
class InstanceSegDataset(Dataset):
    """Mask R-CNN style samples: (image float tensor 3xHxW in [0,1], target dict).

    target = {boxes [N,4] xyxy, labels [N] in 1..5, masks [N,H,W] uint8, image_id}
    Crowd annotations are excluded from training targets (they are kept in the
    evaluation json, where COCOeval treats them as ignore regions).
    """

    def __init__(self, cfg, split: str, train: bool = False, limit: int | None = None):
        self.cfg = cfg
        coco = load_split_json(cfg, split)
        self.images = coco["images"][:limit] if limit else coco["images"]
        self.anns = {}
        for a in coco["annotations"]:
            if not a.get("iscrowd", 0):
                self.anns.setdefault(a["image_id"], []).append(a)
        self.tf = InstanceTrainTransform(cfg) if (train and cfg["augmentation"].get("enabled", True)) else None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        img = read_rgb(self.cfg.coco_root / im["file_name"])
        h, w = img.shape[:2]
        anns = self.anns.get(im["id"], [])
        masks = (np.stack([ann_to_mask(a, h, w) for a in anns]) if anns
                 else np.zeros((0, h, w), np.uint8))
        labels = np.array([a["category_id"] for a in anns], dtype=np.int64)
        if self.tf is not None:
            img, masks, boxes, labels = self.tf(img, masks, labels)
        else:
            boxes = masks_to_boxes_np(masks)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            masks, boxes, labels = masks[keep], boxes[keep], labels[keep]
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.as_tensor(labels, dtype=torch.int64),
                  "masks": torch.as_tensor(masks, dtype=torch.uint8),
                  "image_id": int(im["id"])}
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return x, target


def instance_collate(batch):
    return tuple(zip(*batch))


# ---------------------------------------------------------------------------
def _worker_init(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    import random
    random.seed(seed)


def build_semantic_loaders(cfg, batch_size=None, eval_batch_size=None):
    t = cfg["semantic_training"]
    nw = cfg["project"]["num_workers"]
    g = torch.Generator().manual_seed(cfg["project"]["seed"])
    kw = dict(num_workers=nw, pin_memory=False, worker_init_fn=_worker_init,
              persistent_workers=nw > 0)
    train = DataLoader(SemanticSegDataset(cfg, "train", train=True), batch_size=batch_size or t["batch_size"],
                       shuffle=True, drop_last=True, generator=g, **kw)
    val = DataLoader(SemanticSegDataset(cfg, "val"), batch_size=eval_batch_size or t["eval_batch_size"],
                     shuffle=False, **kw)
    return train, val


def build_instance_loaders(cfg):
    t = cfg["instance_training"]
    nw = cfg["project"]["num_workers"]
    g = torch.Generator().manual_seed(cfg["project"]["seed"])
    kw = dict(num_workers=nw, collate_fn=instance_collate, worker_init_fn=_worker_init,
              persistent_workers=nw > 0)
    train = DataLoader(InstanceSegDataset(cfg, "train", train=True), batch_size=t["batch_size"],
                       shuffle=True, drop_last=True, generator=g, **kw)
    val = DataLoader(InstanceSegDataset(cfg, "val"), batch_size=t["batch_size"], shuffle=False, **kw)
    return train, val
