"""
losses.py - semantic segmentation loss shared by all semantic models.

    Loss = ce_weight * CrossEntropy(ignore_index=255) + dice_weight * DiceLoss

Dice formulation (soft, multi-class):
    p_c = softmax probability of class c, g_c = one-hot ground truth of class c,
    sums run over all VALID (non-ignored) pixels of the whole batch:
        Dice_c = (2 * sum(p_c * g_c) + s) / (sum(p_c) + sum(g_c) + s),  s = dice_smooth
    DiceLoss = 1 - mean_c Dice_c   (macro average over ALL classes incl. background)
Ignored pixels (255) are masked out of both the probabilities and the targets.
Instance models use their own native losses (see train.py).
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.C, self.ignore, self.smooth = num_classes, ignore_index, smooth

    def forward(self, logits, target):
        valid = (target != self.ignore).unsqueeze(1).float()           # B,1,H,W
        t = target.clone()
        t[t == self.ignore] = 0
        prob = F.softmax(logits.float(), dim=1) * valid
        onehot = F.one_hot(t, self.C).permute(0, 3, 1, 2).float() * valid
        dims = (0, 2, 3)
        inter = (prob * onehot).sum(dims)
        denom = prob.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class CEDiceLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, ce_weight=0.5, dice_weight=0.5, dice_smooth=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes, ignore_index, dice_smooth)
        self.wc, self.wd = ce_weight, dice_weight

    def forward(self, logits, target):
        return self.wc * self.ce(logits.float(), target) + self.wd * self.dice(logits, target)


def build_semantic_loss(cfg):
    l = cfg["semantic_training"]["loss"]
    return CEDiceLoss(cfg.num_classes, cfg.ignore_index, l["ce_weight"], l["dice_weight"], l["dice_smooth"])
