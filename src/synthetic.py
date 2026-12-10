"""
synthetic.py - generates a tiny COCO-format dataset of coloured shapes so the
whole pipeline (prepare -> train -> evaluate -> report) can be tested offline
in minutes. Used only with `--smoke --synthetic`; never for reported results.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
from pycocotools import mask as mu

CATS = [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}, {"id": 3, "name": "car"},
        {"id": 17, "name": "cat"}, {"id": 18, "name": "dog"}, {"id": 62, "name": "chair"}]
COLORS = {1: (220, 60, 60), 2: (240, 170, 0), 3: (40, 40, 220), 17: (160, 40, 230), 18: (40, 190, 40), 62: (120, 120, 120)}


def _make_split(root, split, n, start_id, rng):
    (root / split).mkdir(parents=True, exist_ok=True)
    images, anns, aid = [], [], start_id * 100
    for k in range(n):
        iid = start_id + k
        h, w = int(rng.integers(140, 200)), int(rng.integers(160, 240))
        img = np.full((h, w, 3), rng.integers(170, 230), np.uint8)
        img = (img + rng.normal(0, 8, img.shape)).clip(0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            cat = int(rng.choice([1, 2, 3, 17, 18, 62]))
            cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
            r = int(rng.integers(6, 45))
            if rng.random() < 0.5:
                ang = np.sort(rng.uniform(0, 2 * np.pi, 8))
                pts = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], 1)
            else:
                pts = np.array([[cx - r, cy - r // 2], [cx + r, cy - r // 2], [cx + r, cy + r // 2], [cx - r, cy + r // 2]])
            pts = pts.clip([0, 0], [w - 1, h - 1])
            cv2.fillPoly(img, [pts.astype(np.int32)], COLORS[cat])
            poly = pts.reshape(-1).tolist()
            rle = mu.frPyObjects([poly], h, w)
            area = float(mu.area(mu.merge(rle)))
            if area < 4:
                continue
            x, y, bw, bh = mu.toBbox(mu.merge(rle)).tolist()
            aid += 1
            anns.append({"id": aid, "image_id": iid, "category_id": cat, "segmentation": [poly], "area": area,
                         "bbox": [x, y, bw, bh], "iscrowd": 0})
        if k % 7 == 0:  # a crowd region as RLE
            m = np.zeros((h, w), np.uint8); m[:15, :30] = 1
            r = mu.encode(np.asfortranarray(m)); r["counts"] = r["counts"].decode()
            aid += 1
            anns.append({"id": aid, "image_id": iid, "category_id": 1, "segmentation": r, "area": float(m.sum()),
                         "bbox": [0, 0, 30, 15], "iscrowd": 1})
        fn = f"{iid:012d}.jpg"
        cv2.imwrite(str(root / split / fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        images.append({"id": iid, "file_name": fn, "height": h, "width": w})
    return {"images": images, "annotations": anns, "categories": CATS}


def make_synthetic_coco(root, n_train=40, n_val=30, seed=42):
    rng = np.random.default_rng(seed)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    for split, n, s in [("train2017", n_train, 1000), ("val2017", n_val, 5000)]:
        with open(root / "annotations" / f"instances_{split}.json", "w") as f:
            json.dump(_make_split(root, split, n, s, rng), f)
