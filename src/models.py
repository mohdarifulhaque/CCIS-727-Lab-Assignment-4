"""
models.py - reusable model factory for every architecture in the benchmark.

Semantic models (all return logits [B, num_classes, H, W] at INPUT resolution):
  fcn_resnet50  torchvision FCN-ResNet50 (dilated ResNet-50, OS 8, FCNHead, bilinear x8 upsampling)
  unet          U-Net implemented here (ResNet-34 encoder, 4 skip connections)
  unetplusplus  U-Net++ implemented here (same ResNet-34 encoder, nested dense skips)
  segnet        SegNet implemented here (VGG16-BN encoder, max-unpooling with saved indices)
  deeplabv3     torchvision DeepLabV3-ResNet50 (dilated ResNet-50, OS 8, ASPP rates 12/24/36)
  pspnet        PSPNet implemented here (dilated ResNet-50, OS 8, pyramid pooling bins 1/2/3/6)
  segformer     HuggingFace SegFormer-B0 (MiT-b0 hierarchical Transformer + all-MLP decoder)

Instance models:
  maskrcnn      torchvision Mask R-CNN ResNet-50-FPN (box + mask predictors replaced for 5+1 classes)
  yolo_seg      Ultralytics YOLO segmentation model (built in train.py; wrapper not needed)

Every semantic encoder is initialised from ImageNet weights when pretrained=True
(no model uses COCO-segmentation weights, so the semantic comparison is controlled).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (ResNet34_Weights, ResNet50_Weights, VGG16_BN_Weights,
                                resnet34, resnet50, vgg16_bn)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=3, d=1):
        super().__init__(nn.Conv2d(cin, cout, k, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(ConvBNReLU(cin, cout), ConvBNReLU(cout, cout))


class ResNet34Encoder(nn.Module):
    """Returns 5 feature maps at strides 2, 4, 8, 16, 32 with 64,64,128,256,512 channels."""
    channels = [64, 64, 128, 256, 512]

    def __init__(self, pretrained=True):
        super().__init__()
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4

    def forward(self, x):
        x0 = self.stem(x)                 # /2
        x1 = self.layer1(self.pool(x0))   # /4
        x2 = self.layer2(x1)              # /8
        x3 = self.layer3(x2)              # /16
        x4 = self.layer4(x3)              # /32  (bottleneck input)
        return [x0, x1, x2, x3, x4]


def _up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------
class UNet(nn.Module):
    """Encoder (ResNet-34) -> bottleneck -> decoder with encoder-to-decoder skips.

        x0 (/2) ------------------------------+
        x1 (/4) ----------------------+       |
        x2 (/8) --------------+       |       |
        x3 (/16) -----+       |       |       |
        x4 (/32) bottleneck   |       |       |
           dec3 <-----+       |       |       |   up(x4) ++ x3
           dec2 <-------------+       |       |   up(d3) ++ x2
           dec1 <---------------------+       |   up(d2) ++ x1
           dec0 <-----------------------------+   up(d1) ++ x0
           upsample x2 -> 1x1 classifier -> mask
    """

    def __init__(self, num_classes, pretrained=True, dec=(256, 128, 64, 32)):
        super().__init__()
        self.encoder = ResNet34Encoder(pretrained)
        e = self.encoder.channels
        self.bottleneck = DoubleConv(e[4], e[4])
        self.dec3 = DoubleConv(e[4] + e[3], dec[0])
        self.dec2 = DoubleConv(dec[0] + e[2], dec[1])
        self.dec1 = DoubleConv(dec[1] + e[1], dec[2])
        self.dec0 = DoubleConv(dec[2] + e[0], dec[3])
        self.final = nn.Sequential(ConvBNReLU(dec[3], 16), nn.Conv2d(16, num_classes, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        x0, x1, x2, x3, x4 = self.encoder(x)
        b = self.bottleneck(x4)
        d3 = self.dec3(torch.cat([_up(b, x3), x3], 1))
        d2 = self.dec2(torch.cat([_up(d3, x2), x2], 1))
        d1 = self.dec1(torch.cat([_up(d2, x1), x1], 1))
        d0 = self.dec0(torch.cat([_up(d1, x0), x0], 1))
        d = F.interpolate(d0, size=(H, W), mode="bilinear", align_corners=False)
        return self.final(d)


# ---------------------------------------------------------------------------
# U-Net++
# ---------------------------------------------------------------------------
class UNetPlusPlus(nn.Module):
    """Nested U-Net (Zhou et al., 2018) on the same ResNet-34 encoder as UNet.

    Node X[i][j] (level i, column j):
        X[i][0] = encoder feature at level i
        X[i][j] = Conv( concat( X[i][0], ..., X[i][j-1], Up(X[i+1][j-1]) ) )
    Dense skip pathways mean the decoder at level i receives progressively
    refined features instead of raw encoder features, reducing the semantic gap
    between encoder and decoder. Output is taken from X[0][4] (deep supervision
    off, so the same single-output loss is used as for U-Net).
    """

    def __init__(self, num_classes, pretrained=True, dec=(32, 64, 128, 256)):
        super().__init__()
        self.encoder = ResNet34Encoder(pretrained)
        e = self.encoder.channels
        self.depth = 4
        self.nodes = nn.ModuleDict()
        for j in range(1, self.depth + 1):
            for i in range(0, self.depth - j + 1):
                below = e[i + 1] if j == 1 else dec[i + 1]
                cin = e[i] + (j - 1) * dec[i] + below
                self.nodes[f"x{i}_{j}"] = DoubleConv(cin, dec[i])
        self.final = nn.Sequential(ConvBNReLU(dec[0], 16), nn.Conv2d(16, num_classes, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.encoder(x)
        X = {(i, 0): f for i, f in enumerate(feats)}
        for j in range(1, self.depth + 1):
            for i in range(0, self.depth - j + 1):
                same = [X[(i, k)] for k in range(j)]
                X[(i, j)] = self.nodes[f"x{i}_{j}"](torch.cat(same + [_up(X[(i + 1, j - 1)], X[(i, 0)])], 1))
        d = F.interpolate(X[(0, self.depth)], size=(H, W), mode="bilinear", align_corners=False)
        return self.final(d)


# ---------------------------------------------------------------------------
# SegNet
# ---------------------------------------------------------------------------
class SegNet(nn.Module):
    """SegNet (Badrinarayanan et al., 2017) with a VGG16-BN encoder.

    Encoder stage: convs -> 2x2 max-pool, storing the argmax INDICES.
    Decoder stage: MaxUnpool2d with those indices (places each value back at the
    location of the encoder maximum, a sparse map) -> convs densify it.
    Unlike U-Net, no encoder feature maps are transferred - only the pooling
    indices (a few bits per pooling window), which saves memory.
    """
    cfg_enc = [[64, 64], [128, 128], [256, 256, 256], [512, 512, 512], [512, 512, 512]]

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.enc = nn.ModuleList()
        cin = 3
        for stage in self.cfg_enc:
            layers = []
            for c in stage:
                layers.append(ConvBNReLU(cin, c))
                cin = c
            self.enc.append(nn.Sequential(*layers))
        if pretrained:
            self._load_vgg()
        self.pool = nn.MaxPool2d(2, 2, return_indices=True, ceil_mode=False)
        self.unpool = nn.MaxUnpool2d(2, 2)
        # decoder mirrors the encoder
        dec_cfg = [[512, 512, 512], [512, 512, 256], [256, 256, 128], [128, 64], [64]]
        self.dec = nn.ModuleList()
        cin = 512
        for stage in dec_cfg:
            layers = []
            for c in stage:
                layers.append(ConvBNReLU(cin, c))
                cin = c
            self.dec.append(nn.Sequential(*layers))
        self.classifier = nn.Conv2d(64, num_classes, 3, padding=1)

    def _load_vgg(self):
        vgg = vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features
        convs = [m for m in vgg if isinstance(m, nn.Conv2d)]
        bns = [m for m in vgg if isinstance(m, nn.BatchNorm2d)]
        mine = [blk for stage in self.enc for blk in stage]
        for blk, c, b in zip(mine, convs, bns):
            blk[0].weight.data.copy_(c.weight.data)
            blk[1].load_state_dict(b.state_dict())

    def forward(self, x):
        H, W = x.shape[-2:]
        # pad so H, W are divisible by 32 (5 poolings)
        ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
        x = F.pad(x, (0, pw, 0, ph))
        idx, sizes = [], []
        for stage in self.enc:
            x = stage(x)
            sizes.append(x.shape)
            x, i = self.pool(x)
            idx.append(i)
        for stage, i, s in zip(self.dec, reversed(idx), reversed(sizes)):
            x = self.unpool(x, i, output_size=s)
            x = stage(x)
        return self.classifier(x)[..., :H, :W]


# ---------------------------------------------------------------------------
# PSPNet
# ---------------------------------------------------------------------------
def adaptive_avg_pool(x, b):
    """Adaptive average pooling to b x b. Apple MPS rejects non-divisible sizes
    (e.g. 64 -> 3), so the standard PyTorch bin formula is applied explicitly there."""
    H, W = x.shape[-2:]
    if x.device.type != "mps" or (H % b == 0 and W % b == 0):
        return F.adaptive_avg_pool2d(x, b)
    rows = []
    for i in range(b):
        h0, h1 = (i * H) // b, -(-((i + 1) * H) // b)
        cols = [x[..., h0:h1, (j * W) // b: -(-((j + 1) * W) // b)].mean((-2, -1)) for j in range(b)]
        rows.append(torch.stack(cols, -1))
    return torch.stack(rows, -2)


class PyramidPoolingModule(nn.Module):
    """Pool to 1x1, 2x2, 3x3, 6x6 -> 1x1 conv -> upsample -> concat with input."""

    def __init__(self, cin, bins=(1, 2, 3, 6)):
        super().__init__()
        red = cin // len(bins)
        self.bins = bins
        self.stages = nn.ModuleList([ConvBNReLU(cin, red, k=1) for _ in bins])
        self.out_channels = cin + red * len(bins)

    def forward(self, x):
        return torch.cat([x] + [_up(s(adaptive_avg_pool(x, b)), x) for b, s in zip(self.bins, self.stages)], 1)


class PSPNet(nn.Module):
    """PSPNet (Zhao et al., 2017): dilated ResNet-50 (output stride 8) ->
    pyramid pooling (1x1, 2x2, 3x3, 6x6 average pools, 1x1 conv, upsample,
    concatenate with the local feature map) -> 3x3 conv -> classifier -> x8 upsample.
    The auxiliary loss of the paper is not used so that all semantic models share
    the same loss (documented deviation)."""

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
                     replace_stride_with_dilation=[False, True, True])
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.ppm = PyramidPoolingModule(2048)
        self.head = nn.Sequential(ConvBNReLU(self.ppm.out_channels, 512), nn.Dropout2d(0.1),
                                  nn.Conv2d(512, num_classes, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        f = self.backbone(x)
        return F.interpolate(self.head(self.ppm(f)), size=(H, W), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Wrappers for library models
# ---------------------------------------------------------------------------
class TorchvisionSegWrapper(nn.Module):
    """torchvision FCN / DeepLabV3 return {'out': ...}; return the tensor."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["out"]


class SegFormerWrapper(nn.Module):
    """HuggingFace SegFormer outputs logits at 1/4 resolution -> upsample to input."""

    def __init__(self, num_classes, pretrained=True, checkpoint="nvidia/mit-b0", id2label=None):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        id2label = id2label or {i: str(i) for i in range(num_classes)}
        kw = dict(num_labels=num_classes, id2label=id2label, label2id={v: k for k, v in id2label.items()})
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, ignore_mismatched_sizes=True, **kw)
        else:
            try:
                conf = SegformerConfig.from_pretrained(checkpoint, **kw)
            except Exception:  # offline: MiT-b0 hyper-parameters
                conf = SegformerConfig(num_channels=3, num_encoder_blocks=4, depths=[2, 2, 2, 2],
                                       sr_ratios=[8, 4, 2, 1], hidden_sizes=[32, 64, 160, 256],
                                       num_attention_heads=[1, 2, 5, 8], decoder_hidden_size=256, **kw)
            self.net = SegformerForSemanticSegmentation(conf)

    def forward(self, x):
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def get_segmentation_model(model_name: str, num_classes: int, pretrained: bool = True, cfg=None):
    name = model_name.lower()
    if name in ("fcn", "fcn_resnet50"):
        from torchvision.models.segmentation import fcn_resnet50
        net = fcn_resnet50(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
                           num_classes=num_classes, aux_loss=False)
        return TorchvisionSegWrapper(net)
    if name in ("deeplab", "deeplabv3", "deeplabv3_resnet50"):
        from torchvision.models.segmentation import deeplabv3_resnet50
        net = deeplabv3_resnet50(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
                                 num_classes=num_classes, aux_loss=False)
        return TorchvisionSegWrapper(net)
    if name == "unet":
        return UNet(num_classes, pretrained)
    if name in ("unetplusplus", "unet++", "unetpp"):
        return UNetPlusPlus(num_classes, pretrained)
    if name == "segnet":
        return SegNet(num_classes, pretrained)
    if name == "pspnet":
        return PSPNet(num_classes, pretrained)
    if name == "segformer":
        ckpt = "nvidia/mit-b0"
        id2label = None
        if cfg is not None:
            ckpt = cfg["semantic_models"]["segformer"].get("hf_checkpoint", ckpt)
            id2label = {i: n for i, n in enumerate(cfg["data"]["classes"])}
        return SegFormerWrapper(num_classes, pretrained, ckpt, id2label)
    if name == "maskrcnn":
        return get_maskrcnn(num_classes, pretrained, cfg)
    raise ValueError(f"Unknown model '{model_name}'")


def get_maskrcnn(num_classes: int, pretrained: bool = True, cfg=None):
    """Mask R-CNN R50-FPN; num_classes INCLUDES background (6)."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    mc = (cfg or {}).get("instance_models", {}).get("maskrcnn", {}) if cfg else {}
    ie = (cfg or {}).get("instance_eval", {}) if cfg else {}
    w = str(mc.get("weights", "COCO_V1")).upper() if pretrained else "NONE"
    model = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if w == "COCO_V1" else None,
        weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if w == "IMAGENET" else None,
        trainable_backbone_layers=mc.get("trainable_backbone_layers", 3),
        min_size=mc.get("min_size", 512), max_size=mc.get("max_size", 512),
        box_score_thresh=ie.get("score_threshold", 0.001),
        box_detections_per_img=ie.get("max_detections", 100))
    # replace the 91-class COCO heads by heads for background + 5 classes
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, num_classes)
    return model


MODEL_INFO = {
    "fcn_resnet50": dict(backbone="ResNet-50 (dilated, torchvision)", output_stride=8,
                         init="ImageNet-1k ResNet-50 backbone; head random",
                         changes="FCNHead final 1x1 conv -> 6 classes; aux head disabled",
                         implementation="torchvision.models.segmentation.fcn_resnet50"),
    "unet": dict(backbone="ResNet-34 encoder", output_stride=32,
                 init="ImageNet-1k ResNet-34 encoder; decoder random",
                 changes="1x1 classifier -> 6 classes", implementation="src/models.py: UNet"),
    "unetplusplus": dict(backbone="ResNet-34 encoder", output_stride=32,
                         init="ImageNet-1k ResNet-34 encoder; nested decoder random",
                         changes="1x1 classifier -> 6 classes; deep supervision off",
                         implementation="src/models.py: UNetPlusPlus"),
    "segnet": dict(backbone="VGG16-BN encoder (13 conv)", output_stride=32,
                   init="ImageNet-1k VGG16-BN conv weights; decoder random",
                   changes="final 3x3 conv -> 6 classes", implementation="src/models.py: SegNet"),
    "deeplabv3": dict(backbone="ResNet-50 (dilated, torchvision)", output_stride=8,
                      init="ImageNet-1k ResNet-50 backbone; ASPP head random",
                      changes="DeepLabHead final conv -> 6 classes; aux head disabled",
                      implementation="torchvision.models.segmentation.deeplabv3_resnet50"),
    "pspnet": dict(backbone="ResNet-50 (dilated layer3/layer4)", output_stride=8,
                   init="ImageNet-1k ResNet-50 backbone; PPM + head random",
                   changes="classifier -> 6 classes; no auxiliary loss", implementation="src/models.py: PSPNet"),
    "segformer": dict(backbone="MiT-b0 hierarchical Transformer", output_stride=4,
                      init="ImageNet-1k MiT-b0 encoder (nvidia/mit-b0); MLP decoder random",
                      changes="decode head classifier -> 6 classes",
                      implementation="transformers.SegformerForSemanticSegmentation"),
    "maskrcnn": dict(backbone="ResNet-50-FPN", output_stride="FPN P2-P6",
                     init="COCO-pretrained Mask R-CNN (torchvision COCO_V1); new box/mask predictors",
                     changes="FastRCNNPredictor and MaskRCNNPredictor -> 6 classes (bg + 5)",
                     implementation="torchvision.models.detection.maskrcnn_resnet50_fpn"),
    "yolo_seg": dict(backbone="YOLO CSP backbone + PAN neck", output_stride="8/16/32",
                     init="Ultralytics COCO-pretrained segmentation checkpoint",
                     changes="Detect/Segment head re-initialised for 5 classes",
                     implementation="ultralytics.YOLO"),
    "kmeans": dict(backbone="none (colour clustering)", output_stride=1, init="K-Means fit on training pixels",
                   changes="training-only majority-vote cluster->class mapping", implementation="src/traditional.py"),
}
