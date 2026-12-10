"""
mask_utils.py - conversion of COCO polygon / RLE annotations into masks, the
semantic-mask labelling policy, boundary extraction and colour utilities.

SEMANTIC LABEL POLICY (identical for every model, training and evaluation)
  0   background - every pixel not covered by a selected (non-crowd) instance,
                   INCLUDING pixels of the 75 non-selected COCO classes.
  1-5 person, car, bicycle, dog, cat.
  255 ignore     - crowd regions (iscrowd=1) of the selected classes, and
                   (after augmentation) padding / rotation fill. Ignored pixels
                   contribute to neither the loss nor any metric.
  Overlaps       - instances are painted from LARGEST to SMALLEST area, so a
                   smaller object lying on top of a larger one keeps its label
                   (e.g. a cat on a person). Non-crowd instances overwrite crowd
                   ignore regions.
"""
from __future__ import annotations

import cv2
import numpy as np

try:
    from pycocotools import mask as mask_utils_coco
except ImportError:  # pragma: no cover
    mask_utils_coco = None

IGNORE = 255

# Background black, then distinct colours for the 5 classes.
PALETTE = np.array([
    [0, 0, 0],        # background
    [220, 20, 60],    # person
    [0, 0, 230],      # car
    [255, 165, 0],    # bicycle
    [0, 200, 0],      # dog
    [160, 32, 240],   # cat
], dtype=np.uint8)
IGNORE_COLOR = np.array([255, 255, 255], dtype=np.uint8)


def ann_to_rle(ann: dict, h: int, w: int):
    seg = ann["segmentation"]
    if isinstance(seg, list):                         # polygon(s)
        rles = mask_utils_coco.frPyObjects(seg, h, w)
        return mask_utils_coco.merge(rles)
    if isinstance(seg["counts"], list):               # uncompressed RLE
        return mask_utils_coco.frPyObjects(seg, h, w)
    return seg                                        # compressed RLE


def ann_to_mask(ann: dict, h: int, w: int) -> np.ndarray:
    """COCO polygon or RLE -> binary uint8 mask (H, W)."""
    return mask_utils_coco.decode(ann_to_rle(ann, h, w)).astype(np.uint8)


def build_semantic_mask(anns: list[dict], h: int, w: int, cat_to_label: dict) -> np.ndarray:
    """Apply the documented policy to the annotations of ONE image.

    anns         : raw COCO annotations of the image (all categories)
    cat_to_label : {coco_category_id: semantic label 1..5}
    """
    sem = np.zeros((h, w), dtype=np.uint8)
    sel = [a for a in anns if a["category_id"] in cat_to_label]
    crowd = [a for a in sel if a.get("iscrowd", 0) == 1]
    normal = [a for a in sel if a.get("iscrowd", 0) == 0]
    for a in crowd:
        sem[ann_to_mask(a, h, w) > 0] = IGNORE
    for a in sorted(normal, key=lambda a: a["area"], reverse=True):
        sem[ann_to_mask(a, h, w) > 0] = cat_to_label[a["category_id"]]
    return sem


def colorize(mask: np.ndarray) -> np.ndarray:
    """Class-id mask -> RGB image."""
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask != IGNORE
    out[valid] = PALETTE[np.clip(mask[valid], 0, len(PALETTE) - 1)]
    out[~valid] = IGNORE_COLOR
    return out


def overlay(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    col = colorize(mask).astype(np.float32)
    img = image_rgb.astype(np.float32)
    fg = (mask > 0) & (mask != IGNORE)
    img[fg] = (1 - alpha) * img[fg] + alpha * col[fg]
    ign = mask == IGNORE
    img[ign] = (1 - alpha) * img[ign] + alpha * 255.0
    return img.clip(0, 255).astype(np.uint8)


def error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Green = correct foreground, red = wrong, grey = ignored, black = correct bg."""
    out = np.zeros((*gt.shape, 3), dtype=np.uint8)
    valid = gt != IGNORE
    out[valid & (pred == gt) & (gt > 0)] = (0, 180, 0)
    out[valid & (pred != gt)] = (220, 0, 0)
    out[~valid] = (128, 128, 128)
    return out


def boundary(binary: np.ndarray) -> np.ndarray:
    """One-pixel inner boundary of a binary mask (mask minus its 3x3 erosion)."""
    b = binary.astype(np.uint8)
    er = cv2.erode(b, np.ones((3, 3), np.uint8), iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (b - er) > 0


def resize_mask(mask: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """Label-preserving resize (nearest neighbour). size=int -> square."""
    wh = (size, size) if isinstance(size, int) else (size[1], size[0])
    return cv2.resize(mask, wh, interpolation=cv2.INTER_NEAREST)


def mask_to_rle(binary: np.ndarray) -> dict:
    rle = mask_utils_coco.encode(np.asfortranarray(binary.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle
