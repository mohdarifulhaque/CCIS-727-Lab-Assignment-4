# Model Card – Segmentation Benchmark Models

## Models
| Model | Task | Initialisation | Implementation |
|---|---|---|---|
| K-Means (Lab colour, 32 clusters) | traditional | fit on training pixels; training-only majority-vote mapping from cluster to class | scikit-learn |
| FCN-ResNet50 | semantic | ImageNet backbone | torchvision |
| U-Net (ResNet-34 encoder) | semantic | ImageNet encoder | `src/models.py` |
| U-Net++ (ResNet-34 encoder) | semantic | ImageNet encoder | `src/models.py` |
| SegNet (VGG16-BN) | semantic | ImageNet encoder | `src/models.py` |
| DeepLabV3-ResNet50 | semantic | ImageNet backbone | torchvision |
| PSPNet (dilated ResNet-50) | semantic | ImageNet backbone | `src/models.py` |
| SegFormer-B0 | semantic | ImageNet MiT-b0 encoder | HuggingFace transformers |
| Mask R-CNN R50-FPN | instance | COCO weights, new 6-class heads | torchvision |
| YOLO11n-seg | instance | COCO weights, new 5-class head | Ultralytics |

Each model's exact configuration and software versions are stored in `results/raw/<model>.json`. Training
histories are in `logs/<model>/history.csv`.

## Intended use
This is a coursework benchmark comparing segmentation architectures under one controlled protocol:
quality, boundary and small-object behaviour, and efficiency. The models are **not** intended for deployment,
surveillance, or safety-critical decisions such as autonomous driving or robot collision avoidance.

## Training data and protocol
See `DATASET_CARD.md` and `configuration.yaml`. The protocol:
* Input 512×512. AdamW, learning rate 1e-4, cosine schedule, 25 epochs, seed 42.
* Loss 0.5 CE + 0.5 Dice for the semantic models; native losses for the instance models.
* Checkpoints chosen on the validation split only.

## Evaluation
* **Semantic:** pixel accuracy, mIoU, Dice, precision and recall (macro, including background, plus foreground-only
  variants), per-class IoU, boundary F1 (2 px tolerance), and small-object coverage.
* **Instance:** COCOeval mask AP@[.50:.95], AP50, AP75, AR@100, and box AP.
* **Efficiency:** parameters, weight size, training time, latency at batch 1, throughput, and peak memory.

All numbers are in `results/*.csv` and `report/REPORT.md`. They are generated from saved outputs, never typed in.

## Limitations
* One shared recipe does not tune every architecture to its best possible result.
* Results come from a single run (seed 42); no variance across seeds is reported.
* Latency and memory were measured on the benchmark machine (Apple MPS). They are not phone, UAV or embedded
  measurements.
* The documented deviations are:
  * PSPNet has no auxiliary loss.
  * U-Net++ has no deep supervision.
  * YOLO uses its built-in augmentation pipeline.

## Ethical considerations
Person segmentation can enable tracking or surveillance. Failure modes such as missed small or occluded people
matter in any safety context. Dataset coverage limits are listed in `DATASET_CARD.md`.

## Weights
Checkpoints are not committed because of their size. Retrain with `python run_benchmark.py`; the commands are
in the README. If weights are shared, add the link here: **Weights:** _link to be added_.
