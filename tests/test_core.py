"""Fast CPU unit tests for the core benchmark logic (no data download, no pretrained weights)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.losses import CEDiceLoss  # noqa: E402
from src.mask_utils import IGNORE, build_semantic_mask  # noqa: E402
from src.metrics import BoundaryF1, ConfusionMatrix, semantic_metrics_from_cm  # noqa: E402
from src.models import get_segmentation_model  # noqa: E402
from src.transforms import InstanceTrainTransform, SemanticTrainTransform  # noqa: E402


def test_metrics_from_confusion_matrix():
    # rows = GT, cols = prediction
    cm = np.array([[8, 2], [1, 9]])
    m = semantic_metrics_from_cm(cm, ["bg", "fg"])
    assert m["pixel_accuracy"] == pytest.approx(17 / 20)
    assert m["per_class"]["fg"]["IoU"] == pytest.approx(9 / (9 + 2 + 1))
    assert m["per_class"]["fg"]["Dice"] == pytest.approx(18 / (18 + 2 + 1))
    assert m["per_class"]["fg"]["Precision"] == pytest.approx(9 / 11)
    assert m["per_class"]["fg"]["Recall"] == pytest.approx(9 / 10)


def test_confusion_matrix_ignores_255():
    cm = ConfusionMatrix(3)
    gt = torch.tensor([[0, 1, IGNORE]])
    pred = torch.tensor([[0, 1, 2]])
    cm.update(pred, gt)
    assert cm.mat.sum() == 2 and cm.mat[2].sum() == 0 and cm.mat[:, 2].sum() == 0


def test_absent_class_is_nan_not_zero():
    cm = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 0]])
    m = semantic_metrics_from_cm(cm)
    assert np.isnan(m["per_class"]["2"]["IoU"]) and m["mIoU"] == pytest.approx(1.0)


def test_boundary_f1_perfect_and_missing():
    gt = np.zeros((32, 32), np.uint8); gt[8:24, 8:24] = 1
    b = BoundaryF1(2, tol=2); b.update(gt.copy(), gt)
    assert b.compute()["boundary_f1"] == pytest.approx(1.0)
    b = BoundaryF1(2, tol=2); b.update(np.zeros_like(gt), gt)
    assert b.compute()["boundary_f1"] == pytest.approx(0.0)


def test_semantic_mask_policy_overlap_and_crowd():
    big = {"category_id": 1, "area": 400, "iscrowd": 0, "segmentation": [[0, 0, 20, 0, 20, 20, 0, 20]]}
    small = {"category_id": 17, "area": 25, "iscrowd": 0, "segmentation": [[5, 5, 10, 5, 10, 10, 5, 10]]}
    crowd = {"category_id": 1, "area": 16, "iscrowd": 1, "segmentation": [[25, 25, 29, 25, 29, 29, 25, 29]]}
    other = {"category_id": 62, "area": 16, "iscrowd": 0, "segmentation": [[25, 0, 29, 0, 29, 4, 25, 4]]}
    m = build_semantic_mask([small, big, crowd, other], 32, 32, {1: 1, 17: 5})
    assert m[7, 7] == 5          # smaller object painted on top
    assert m[15, 15] == 1
    assert m[27, 27] == IGNORE   # crowd -> ignore
    assert m[2, 27] == 0         # non-selected class -> background


def _cfg():
    return {"data": {"image_size": 64, "mean": [0.5] * 3, "std": [0.5] * 3},
            "augmentation": {"scale_range": [0.75, 1.5], "crop": True, "hflip_p": 0.5, "rotation_deg": 10,
                             "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02}}}


def test_semantic_augmentation_keeps_alignment():
    img = np.zeros((80, 100, 3), np.uint8)
    mask = np.zeros((80, 100), np.uint8)
    img[20:50, 10:40] = 255; mask[20:50, 10:40] = 1          # identical square in image and mask
    tf = SemanticTrainTransform(_cfg())
    for _ in range(20):
        im2, m2 = tf.geometric(img.copy(), mask.copy())
        bright = im2.mean(-1) > 127
        lab = m2 == 1
        if lab.sum() > 50:
            assert (bright & lab).sum() / lab.sum() > 0.9
        assert set(np.unique(m2)) <= {0, 1, IGNORE}           # nearest-neighbour: no blended ids


def test_instance_flip_updates_boxes():
    tf = InstanceTrainTransform({"augmentation": {"hflip_p": 1.0, "color_jitter": {
        "brightness": 0, "contrast": 0, "saturation": 0, "hue": 0}}})
    img = np.zeros((20, 30, 3), np.uint8)
    masks = np.zeros((1, 20, 30), np.uint8); masks[0, 5:10, 2:8] = 1
    _, m2, boxes, _ = tf(img, masks, np.array([1]))
    assert boxes[0].tolist() == [22, 5, 28, 10]
    assert m2[0, 5:10, 22:28].all()


@pytest.mark.parametrize("name", ["unet", "unetplusplus", "segnet", "pspnet", "fcn_resnet50", "deeplabv3"])
def test_semantic_models_output_shape(name):
    model = get_segmentation_model(name, 6, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 6, 64, 64)


def test_loss_is_low_for_perfect_prediction():
    y = torch.randint(0, 3, (2, 16, 16))
    logits = torch.nn.functional.one_hot(y, 3).permute(0, 3, 1, 2).float() * 50
    assert CEDiceLoss(3)(logits, y).item() < 0.01
