# DRONE_IR — Model Training (HIT-UAV only)

## Objective
Train an object detection model (RT-DETR v2, PyTorch) on the HIT-UAV infrared dataset.

## Dataset policy
We keep other datasets in `data/raw/` but **ignore them** for now. Only HIT-UAV is used.

## Project structure
- `configs/`: training + data config files
- `data/raw/`: original datasets (immutable)
- `data/processed/`: converted datasets (COCO standard)
- `scripts/`: data conversion and validation utilities
- `src/`: Python modules (dataset, training, models)
- `experiments/`: logs and results for each run

## Current dataset source
- Raw HIT-UAV: `data/raw/HIT-UAV-Infrared-Thermal-Dataset/`
- Target (processed COCO): `data/processed/HIT-UAV-coco/`

## Next steps
1. Convert HIT-UAV annotations (`normal_json`) to COCO standard (with `annotations`).
2. Exclude `DontCare` category from training.
3. Train RT-DETR v2 with PyTorch.

## Notes
- RT-DETR uses **axis-aligned** boxes, so we use `normal_json`.
- Oriented boxes (`rotate_json`) are not used.
