# Dataset Card – COCO 2017 Segmentation Subset

## Source and licence
* **Source:** Microsoft COCO 2017 (`instances_train2017.json`, `instances_val2017.json`), <https://cocodataset.org>.
* **Licence:** COCO annotations are CC BY 4.0. Images belong to their Flickr owners under the licences listed in the
  COCO metadata. The images are **not redistributed** in this repository; `run_benchmark.py --task prepare`
  downloads them from the official server.
* **Citation:** Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.

## Composition
* **Classes:** 0 background, 1 person, 2 car, 3 bicycle, 4 dog, 5 cat (COCO ids 1, 3, 2, 18, 17).
* **Splits (seed 42):** about 5,000 train images sampled from train2017; about 1,000 val and 1,000 test images,
  disjoint, sampled from val2017. Exact ids are in `data/splits/*.txt` and counts are in `split_manifest.json`.
* **Candidate rule:** an image is eligible if it has at least one non-crowd instance of a selected class.
* **No leakage:** every model uses the same three splits. Checkpoints and settings are chosen on val only, and test
  is used once for the final evaluation. Test comes from val2017, so the COCO-pretrained Mask R-CNN/YOLO weights
  never saw a test image.

## Annotation processing
* **Semantic masks** use one policy for all models, in training and in evaluation:
  * 0 = background, including pixels of the 75 non-selected classes.
  * 1–5 = the selected classes.
  * 255 = ignore: crowd regions of the selected classes, plus augmentation padding and rotation fill.
  * Overlaps are painted from largest to smallest area, so the smaller object wins.
* **Instance masks:** one binary mask per non-crowd object, with class and box. Boxes are recomputed from the mask
  after every geometric transform. Crowd annotations stay in the evaluation json with `iscrowd=1`, which COCOeval
  ignores.
* **YOLO export:** polygon labels. Multi-part polygons are merged with Ultralytics' `merge_multi_segment`; RLE
  masks are converted to their largest contour.

## Known limitations and biases
* **Class imbalance:** person dominates. Bicycle and car contain many small, thin or occluded objects.
* **Coverage:** COCO is everyday, ground-level photography. It does not represent aerial/UAV viewpoints, night,
  adverse weather, industrial scenes or other robot-relevant classes such as furniture, obstacles or stairs.
* **Annotation quality:** COCO polygons are approximate at boundaries, which caps boundary-F1. Crowd regions
  hide individual instances.
* **Background:** non-selected objects are labelled background, so a "person on a horse" counts the horse as
  background.

## Privacy and responsible use
COCO contains identifiable people photographed in public. Use this subset for **educational benchmarking only**,
not to identify individuals or for surveillance. No new personal data was collected for this repository.
