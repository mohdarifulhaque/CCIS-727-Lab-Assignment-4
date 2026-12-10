# Demo Video

| Field | Value |
|---|---|
| Video URL | _to be added (unlisted YouTube or similar)_ |
| Release tag | `v1.0` |
| Commit hash | _output of `git rev-parse v1.0`_ |
| Duration | _mm:ss_ |
| Recording date | _YYYY-MM-DD_ |

## Timestamped outline
| Time | Content |
|---|---|
| 00:00 | Title, repository URL, release tag and commit hash |
| 00:30 | Problem: semantic vs instance segmentation; dataset, splits and label policy (`data/splits/split_manifest.json`) |
| 01:15 | Framework tour: `run_benchmark.py`, `configuration.yaml`, `src/` modules, model factory |
| 02:00 | Live run: `python run_benchmark.py --task semantic --model unet --eval-only` (and the augmentation check figure) |
| 03:00 | Results: semantic table, per-class IoU, Mask R-CNN vs YOLO mask AP, efficiency plots, with interpretation |
| 04:15 | Success case and failure case (prediction panels, `boundary_zoom.png`, small objects) |
| 05:00 | Deployment recommendation, limitations, reproduction steps |
