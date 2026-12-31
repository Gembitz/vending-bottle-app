---
name: rvm-model-training
description: >-
  Use when adding new bottle, can, or reject images to dataset/, retraining
  the MobileNetV3-Small model with train.py, or inspecting validation metrics.
---

# RVM Model Training

Retrains and validates the MobileNetV3-Small classifier on `dataset/`.

## Steps

1. Organize training photos under `dataset/<ClassName>/` (`Bottle_25cl`, `Bottle_33cl`, `Bottle_50cl`, `Bottle_100cl`, `Bottle_150cl`, `Bottle_200cl`, `Can`, `Reject`). Keep at least 15–20 images per class for reliable stratified splits.
2. Keep `TORCH_HOME` pointed inside `.cache/torch` and `TORCH_COMPILE_DISABLE=1` / `TORCHDYNAMO_DISABLE=1` set (already configured in `train.py` and `core.py`) to avoid low-RAM import errors and C: drive exhaustion.
3. Run training unbuffered:
   `python -u train.py`
4. Verify outputs:
   - `models/model.pt` updated with best `val_acc` checkpoint
   - `models/metrics.json` updated with `classification_report` and `confusion_matrix`
5. Smoke-test inference on sample images:
   `python -m unittest discover -s tests -v`

