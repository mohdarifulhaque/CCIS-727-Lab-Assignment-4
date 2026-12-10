"""
transforms.py - segmentation-aware (mask-safe) paired transforms.

Rules implemented here:
  * every GEOMETRIC transform is applied identically to the image and to all
    of its masks (semantic mask, or every instance mask);
  * masks are resized / rotated with NEAREST-neighbour interpolation so class
    ids are never blended;
  * padding / rotation fill of the semantic mask uses the ignore label (255);
  * COLOUR jitter is applied to the image only;
  * instance boxes are recomputed from the transformed instance masks, so
    image, masks and boxes always stay aligned.

Training transform order (semantic):
  1 random scale resize (image_size * U(scale_range))   image: bilinear, mask: nearest
  2 random crop (or pad with ignore) back to image_size x image_size
  3 horizontal flip (p = hflip_p)
  4 rotation U(-rotation_deg, +rotation_deg) about the centre
  5 colour jitter (brightness, contrast, saturation, hue) - image only
  6 to tensor (C,H,W float in [0,1]) + ImageNet normalisation
Validation / test: deterministic resize to image_size x image_size, to tensor,
normalisation.
"""
from __future__ import annotations

import random

import cv2
import numpy as np
import torch

IGNORE = 255


# ---------------------------------------------------------------------------
def color_jitter(img: np.ndarray, b=0.2, c=0.2, s=0.2, h=0.02, rng=random) -> np.ndarray:
    """torchvision-style colour jitter on a uint8 RGB numpy image (random order)."""
    x = img.astype(np.float32)
    ops = []
    if b:
        f = rng.uniform(1 - b, 1 + b)
        ops.append(lambda x: x * f)
    if c:
        f2 = rng.uniform(1 - c, 1 + c)
        ops.append(lambda x: (x - x.mean()) * f2 + x.mean())
    if s:
        f3 = rng.uniform(1 - s, 1 + s)
        def sat(x):
            g = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
            return (x - g) * f3 + g
        ops.append(sat)
    if h:
        dh = rng.uniform(-h, h)
        def hue(x):
            hsv = cv2.cvtColor(x.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + dh * 180) % 180
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        ops.append(hue)
    rng.shuffle(ops)
    for op in ops:
        x = op(x).clip(0, 255)
    return x.astype(np.uint8)


def normalize_to_tensor(img: np.ndarray, mean, std) -> torch.Tensor:
    x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x - m) / s


def denormalize(t: torch.Tensor, mean, std) -> np.ndarray:
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    x = (t.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
    return (x * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
class SemanticTrainTransform:
    def __init__(self, cfg):
        a = cfg["augmentation"]
        self.size = cfg["data"]["image_size"]
        self.scale = a["scale_range"]
        self.crop = a["crop"]
        self.hflip_p = a["hflip_p"]
        self.rot = a["rotation_deg"]
        self.cj = a["color_jitter"]
        self.mean, self.std = cfg["data"]["mean"], cfg["data"]["std"]

    def geometric(self, img, mask):
        S = self.size
        s = random.uniform(*self.scale) if self.crop else 1.0
        n = max(8, int(round(S * s)))
        img = cv2.resize(img, (n, n), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (n, n), interpolation=cv2.INTER_NEAREST)
        if n < S:  # pad: image with 0, mask with ignore
            p = S - n
            t, l = random.randint(0, p), random.randint(0, p)
            img = cv2.copyMakeBorder(img, t, p - t, l, p - l, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            mask = cv2.copyMakeBorder(mask, t, p - t, l, p - l, cv2.BORDER_CONSTANT, value=IGNORE)
        elif n > S:
            y, x = random.randint(0, n - S), random.randint(0, n - S)
            img, mask = img[y:y + S, x:x + S], mask[y:y + S, x:x + S]
        if random.random() < self.hflip_p:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if self.rot:
            ang = random.uniform(-self.rot, self.rot)
            M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1.0)
            img = cv2.warpAffine(np.ascontiguousarray(img), M, (S, S), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (S, S), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __call__(self, img, mask):
        img, mask = self.geometric(img, mask)
        c = self.cj
        img = color_jitter(img, c["brightness"], c["contrast"], c["saturation"], c["hue"])
        return normalize_to_tensor(img, self.mean, self.std), torch.from_numpy(mask.astype(np.int64))


class SemanticEvalTransform:
    def __init__(self, cfg):
        self.size = cfg["data"]["image_size"]
        self.mean, self.std = cfg["data"]["mean"], cfg["data"]["std"]

    def __call__(self, img, mask):
        S = self.size
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (S, S), interpolation=cv2.INTER_NEAREST)
        return normalize_to_tensor(img, self.mean, self.std), torch.from_numpy(mask.astype(np.int64))


# ---------------------------------------------------------------------------
def masks_to_boxes_np(masks: np.ndarray) -> np.ndarray:
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    for i, m in enumerate(masks):
        ys, xs = np.where(m)
        if len(xs):
            boxes[i] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return boxes


class InstanceTrainTransform:
    """Mask R-CNN training augmentation: hflip (+ colour jitter on the image).

    torchvision's GeneralizedRCNNTransform performs the resize to min_size /
    max_size and the normalisation inside the model, so they are not repeated.
    Boxes are recomputed from the flipped masks.
    """

    def __init__(self, cfg):
        self.hflip_p = cfg["augmentation"]["hflip_p"]
        self.cj = cfg["augmentation"]["color_jitter"]

    def __call__(self, img, masks, labels):
        if random.random() < self.hflip_p:
            img = img[:, ::-1]
            masks = masks[:, :, ::-1]
        c = self.cj
        img = color_jitter(np.ascontiguousarray(img), c["brightness"], c["contrast"], c["saturation"], c["hue"])
        masks = np.ascontiguousarray(masks)
        boxes = masks_to_boxes_np(masks)
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return img, masks[keep], boxes[keep], labels[keep]
