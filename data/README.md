# Data

Nothing from COCO is committed. Only the split manifests live here:

| File | Content |
|---|---|
| `splits/train.txt`, `splits/val.txt`, `splits/test.txt` | exact COCO 2017 image ids of each split (one per line) |
| `splits/split_manifest.json` | seed, generation procedure, class mapping, label policy, per-split counts, md5 of the split files |

Re-create the full dataset (annotations, semantic masks, YOLO export) with:

```bash
python run_benchmark.py --task prepare
```

This downloads the official COCO 2017 annotation archive and only the selected images from
`images.cocodataset.org` into `data/coco/`. Then it rebuilds `data/annotations/`, `data/masks/` and `data/yolo/`
(all git-ignored). See `DATASET_CARD.md` for provenance, licensing and limitations.
