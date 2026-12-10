# Segmentation Benchmark (Lab Assignment 4)

A single, reusable framework that trains and evaluates **10 segmentation methods** on one shared COCO 2017 subset
(person, car, bicycle, dog, cat + background). It uses one data pipeline, one config file and one set of
metrics and plots, so all models share the same splits, metrics and outputs.

| # | Method | Track | Implementation |
|---|---|---|---|
| 1 | K-Means colour segmentation | traditional | `src/traditional.py` (scikit-learn) |
| 2 | FCN-ResNet50 | semantic | torchvision |
| 3 | U-Net (ResNet-34 encoder) | semantic | **written here** – `src/models.py:UNet` |
| 4 | U-Net++ (same encoder) | semantic | **written here** – `UNetPlusPlus` |
| 5 | SegNet (VGG16-BN, pooling indices) | semantic | **written here** – `SegNet` |
| 6 | DeepLabV3-ResNet50 (ASPP) | semantic | torchvision |
| 7 | PSPNet (dilated ResNet-50, PPM 1/2/3/6) | semantic | **written here** – `PSPNet` |
| 8 | Mask R-CNN R50-FPN | instance | torchvision (new 6-class heads) |
| 9 | YOLO11n-seg | instance | Ultralytics |
| 10 | SegFormer-B0 (MiT-b0) | semantic | HuggingFace transformers |

When you rename the repository for submission, use `FirstName_LastName_Segmentation_Benchmark`.

---

## 1. Setup

```bash
cd Assignment4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The device is picked automatically in this order: CUDA, then Apple **MPS** (your Mac Studio), then CPU. You can
force one with `--set project.device=mps`.
Mixed precision is on only for CUDA. On MPS and CPU the models train in fp32.

`project.author` in `configuration.yaml` is left empty on purpose, so no personal data is committed. Logs and result
files store paths relative to the repository; local absolute paths are scrubbed automatically.

## 2. Workflow

```bash
# 0) (optional) offline smoke test of the whole pipeline on generated shapes, about 3 min on CPU
python run_benchmark.py --smoke --synthetic --task all --model all

# 1) build the shared dataset: downloads COCO annotations (~241 MB) + only the ~7,000 selected images
python run_benchmark.py --task prepare

# 2) look at augmented image/mask pairs BEFORE training (results/plots/augmentation_check_*.png)
python run_benchmark.py --task check_data

# 3) run the benchmark
python run_benchmark.py --task traditional                 # K-Means baseline
python run_benchmark.py --task semantic --model unet       # one model
python run_benchmark.py --task semantic --model deeplabv3
python run_benchmark.py --task semantic --model all        # all 7 semantic models
python run_benchmark.py --task instance --model maskrcnn
python run_benchmark.py --task instance --model yolo_seg
python run_benchmark.py --task all --model all             # everything (long)
```

| Command | What it does |
|---|---|
| `--task prepare` | Builds the splits (SEED 42), downloads the missing images, writes the per-split COCO json with ids remapped to 1..5, the semantic mask PNGs and the YOLO-format export. Running it again does nothing; add `--force` to rebuild. |
| `--task check_data` | Saves figures of augmented image + mask (+ instance boxes) pairs. |
| `--task traditional` | Fits global K-Means on training pixels, maps clusters to classes using training labels only, evaluates on test, and saves per-image K-Means panels. |
| `--task semantic --model X` | Trains X (keeping the best checkpoint by **validation** mIoU), evaluates it on **test**, measures efficiency, then refreshes the CSVs, plots and report. `X` can be a comma list or `all`. |
| `--task instance --model X` | Same for `maskrcnn` (checkpoint chosen by validation mask AP) or `yolo_seg` (checkpoint chosen by Ultralytics validation fitness). |
| `--eval-only` | Skips training and re-evaluates the saved `checkpoints/best_<model>.pt`. Use it to repeat the evaluation without retraining. |
| `--resume` | Continues an interrupted training run from `checkpoints/last_<model>_train.pt`. |
| `--task report` | Rebuilds every CSV, plot and `report/REPORT.md` from `results/raw/*.json`. Nothing is retrained. |
| `--set key=value ...` | Overrides any config value for this run, e.g. `--set data.image_size=256 semantic_training.batch_size=4`. |
| `--tag NAME` | Sends results, checkpoints and logs to `*/ablations/NAME/` so an ablation never overwrites the main run. |

### Ablations used in the discussion (Q24–Q27)

```bash
python run_benchmark.py --task semantic --model unet --tag no_pretrain --set semantic_training.pretrained=false
python run_benchmark.py --task semantic --model unet --tag res256      --set data.image_size=256
python run_benchmark.py --task semantic --model unet --tag no_aug      --set augmentation.enabled=false
python run_benchmark.py --task report      # the report picks the ablations up automatically
```

### Compute budget

The default protocol is 5,000 train / 1,000 val / 1,000 test images, 512×512, 25 epochs and batch 8. That is
roughly 1.8 M training images per model. If it is too slow on MPS, keep the protocol the same for every model
and change only `data.image_size: 256` and/or the split sizes (`data.train_size` …), then state the change in
the report. Use `--resume` after any interruption.

## 3. Outputs

```
data/
  splits/{train,val,test}.txt, split_manifest.json   exact image ids + generation procedure + class map + label policy
  annotations/instances_{split}.json                  COCO format, categories 1..5 (crowd kept with iscrowd=1)
  masks/{split}/<id>.png                              semantic masks (0..5, 255 = ignore), original resolution
  yolo/                                               same splits in Ultralytics format + data.yaml
checkpoints/
  best_<model>.pt            inference weights (fp32 state_dict) – used for the model-size comparison
  last_<model>_train.pt      full training checkpoint (+ optimiser) for --resume
  best_kmeans.pkl, best_yolo_seg_ultralytics.pt, yolo_seg_runs/
results/
  semantic_segmentation_results.csv     instance_segmentation_results.csv
  segmentation_efficiency_results.csv   per_class_iou.csv   boundary_small_object_results.csv
  raw/<model>.json            all metrics + efficiency + training summary + config snapshot + versions
  plots/                      the 10 required figures + training curves, qualitative grid, boundary zoom,
                              instance comparison, augmentation checks
  predictions/<model>/        masks/ (all test predictions), panels/ (image | GT | pred | error),
                              test_detections.json + coco_eval_summary.txt (instance models)
  confusion_matrices/<model>.csv/.png
logs/<model>/                 train.log, eval.log, history.csv/json (loss, mIoU/Dice or AP, lr, epoch time, memory),
                              training_summary.json;  logs/run_config_<run_id>.json
report/REPORT.md              auto-generated report: tables, figures, Q1–Q35, deployment scenarios
```

Every table and figure is generated from the saved evaluation outputs. None of the numbers are typed in by hand.
Anything that could not be measured is written as `N/A`, and the `na_reasons` column says why.

## 4. Design decisions (documented policies)

**Splits.** Train is sampled from COCO *train2017*. Val and test are disjoint samples from COCO *val2017*. A
candidate image must contain at least one non-crowd instance of a selected class. Because the test images come
from val2017, the COCO-pretrained Mask R-CNN and YOLO checkpoints were never trained on them. The md5 of each
split file is stored in the manifest. If the instructor provides id lists, set `data.instructor_split_dir`.

**Semantic labels.** The policy is the same for every model, in training and in evaluation:

- 0 = background. This includes all pixels of the 75 non-selected classes.
- 1–5 = person, car, bicycle, dog, cat.
- 255 = ignore. This covers crowd regions and augmentation padding/rotation fill. These pixels are excluded from the loss and from every metric.
- Overlaps are painted from the largest object to the smallest, so the smaller object keeps its label.

**Instances.** Each object keeps its own mask, class and box. After every geometric transform the boxes are
recomputed from the masks. Crowd annotations are used only as COCOeval ignore regions.

**Augmentation** (training only, in this order):

1. Random scale [0.75, 1.5]
2. Crop/pad back to 512 (the mask is padded with 255)
3. Horizontal flip (p = 0.5)
4. Rotation ±10° (mask uses nearest neighbour, fill 255)
5. Colour jitter, applied to the image only
6. ImageNet normalisation

Validation and test use resize + normalise only. YOLO uses its own Ultralytics pipeline; this deviation is
documented in the report.

**Loss.** Every semantic model uses 0.5·CE(ignore=255) + 0.5·soft Dice. Dice is computed over all valid pixels
in the batch and macro-averaged over all 6 classes (`src/losses.py`). The instance models use their native
losses:

- Mask R-CNN: RPN objectness/box + classification + box regression + mask BCE.
- YOLO: box/seg/cls/DFL.

**Initialisation.** Every semantic encoder starts from **ImageNet** weights. No COCO segmentation weights are
used, so the semantic comparison is controlled. Mask R-CNN and YOLO start from COCO detection/segmentation
checkpoints with new heads for 5 classes; this is the same pretraining level for both instance models.

**Metrics.** All metrics are documented in `src/metrics.py`.

- *Semantic*:
  - The metrics come from one confusion matrix for the whole dataset, at 512×512.
  - mIoU, Dice, precision and recall are macro means over 6 classes *including* background. The `_fg`
    columns give the same numbers without background.
  - Classes that are absent from both GT and prediction are excluded.
- *Boundary F1*: 2 px tolerance.
- *Small objects*: per-instance pixel coverage in COCO size bins.
- *Instance*: pycocotools COCOeval for mask AP@[.50:.95], AP50, AP75, AR@100 and box AP. Settings: score
  threshold 0.001, maxDets 100, masks at original resolution.
- Semantic mIoU and instance AP are never compared with each other.

**Efficiency.**

- Parameters: total and trainable.
- Size: fp32 state_dict, 1 MB = 10⁶ bytes. The training checkpoint is reported separately.
- Training time: wall clock including validation and checkpointing, plus the train-only time per epoch.
- Latency: batch 1, after warm-up, with device synchronisation, on the same 100 test images.
- Throughput: batch 8.
- Peak memory: CUDA exact peak, MPS sampled.

The timing scope of each model is stored in the CSV.

**Known deviations.**

- PSPNet has no auxiliary loss and U-Net++ has no deep supervision, so all semantic models share one loss.
- Mask R-CNN resizes internally (min/max 512) and YOLO letterboxes to 512, instead of a forced square 512 resize.

## 5. Code map

```
run_benchmark.py      CLI / orchestration
configuration.yaml    every setting (+ 'smoke' overrides)
src/config.py         config, seeding, device, environment/version capture
src/prepare_data.py   COCO subset, splits, masks, YOLO export
src/mask_utils.py     polygon/RLE -> masks, label policy, colours, boundaries
src/transforms.py     mask-safe paired augmentation
src/dataset.py        semantic + instance datasets / loaders
src/models.py         model factory get_segmentation_model() + U-Net, U-Net++, SegNet, PSPNet
src/losses.py         CE + Dice
src/train.py          train_model() (semantic), train_maskrcnn(), train_yolo()
src/evaluate.py       test evaluation, prediction saving, COCO-format detections
src/metrics.py        confusion-matrix metrics, boundary F1, small objects, COCOeval wrapper
src/benchmark.py      timing protocol, raw records, CSV aggregation
src/traditional.py    K-Means baseline
src/visualize.py      all figures
src/report.py         report/REPORT.md generator
src/synthetic.py      offline synthetic dataset for --smoke --synthetic
```

Factory usage:

```python
from src.models import get_segmentation_model
model = get_segmentation_model("unet", 6)
model = get_segmentation_model("deeplabv3", 6)
model = get_segmentation_model("segformer", 6)
```

## 6. Tests and repository documents

```bash
pytest -q tests        # metric definitions, label policy, mask-safe augmentation, model output shapes
```

GitHub Actions (`.github/workflows/ci.yml`) runs a syntax check, the unit tests and an offline data-pipeline smoke
test on every push.

| File | Purpose |
|---|---|
| `DATASET_CARD.md` | data provenance, licence, splits, label policy, limitations |
| `MODEL_CARD.md` | models, intended use, evaluation, limitations, weights access |
| `AI_USE.md` | AI-assistance disclosure |
| `DEMO_VIDEO.md` | video link, release tag, commit hash, outline |
| `data/README.md` | how to rebuild the dataset from the committed split files |

## 7. Checkpoints and GitHub

`checkpoints/`, `data/coco/`, `data/annotations/`, `data/masks/`, `data/yolo/` and the full-size
`results/predictions/*/masks/` are git-ignored. Commit the code, the config,
`data/splits/`, `results/`, `logs/` and `report/`. Share the large checkpoints through a cloud link and put
that link here.
