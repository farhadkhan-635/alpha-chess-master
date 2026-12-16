# Dataset Collection & CNN Training Pipeline (`vision/training/`)

This folder contains all scripts used to capture physical chessboard square images from the **Alpha Mini** camera, audit dataset quality, and train the **ResNet-18** 13-class piece recognition models stored in [`vision/models/`](../models/README.md).

> **Why Datasets Are Excluded from Git**: Raw square-crop image folders (`alpha_mini_dataset/` and `alpha_mini_dataset_session_split/`, ~60 MB of `120×120` JPEGs) are ignored via `vision/.gitignore` to keep the collaboration repository lightweight while preserving the trained `.pth` weights and metadata JSONs.

---

## Scripts Overview

| Script | Purpose |
| :--- | :--- |
| [`collect_data.py`](./collect_data.py) | Connects to `AlphaMiniCamera` and `BoardWarper`, waits for 4 ArUco markers + 15 stable frames, slices the warped board into 64 `120×120` square crops, and automatically labels each crop into `train/` or `val/` subfolders (`b_pawn`..`w_king`, `empty`) using the active `python-chess` board position. |
| [`check_dataset.py`](./check_dataset.py) | Audits `train/` and `val/` splits: verifies all 13 expected piece folders exist, checks every JPEG for file corruption, enforces `120×120` dimensions, and flags exact SHA-256 duplicate images across splits. |
| [`train_alpha_mini_cnn.py`](./train_alpha_mini_cnn.py) | Fine-tunes `torchvision.models.resnet18` on `alpha_mini_dataset` (`128×128` resize, `ColorJitter`, `RandomRotation(5°)`, `WeightedRandomSampler` for class balance between `empty` and rare pieces) and saves the best macro-F1 checkpoint to `vision/models/chess_cnn_alpha_mini_best.pth`. |
| [`train_alpha_mini_cnn_session.py`](./train_alpha_mini_cnn_session.py) | Identical ResNet-18 training pipeline evaluated on session-separated captures (`alpha_mini_dataset_session_split`) to measure generalization across independent lighting/camera sessions without frame leakage (`vision/models/chess_cnn_alpha_mini_session_best.pth`). |
| [`apply_alpha_move_safety_fix.py`](./apply_alpha_move_safety_fix.py) | Recorded engineering patch utility that upgraded `move_detector.py` from a soft `-0.65` penalty (`new_p < 0.16`) to a hard per-square pre-move and post-move probability gate (`old_p >= 0.35` and `new_p >= 0.35`). *(Already applied in `vision/move_detector.py`.)* |

---

## Expected Dataset Folder Layout (Local Only)

When collecting or retraining locally, place `alpha_mini_dataset/` in the repository root (or point `ALPHA_MINI_DATASET_DIR` to its location):

```text
alpha_mini_dataset/
├── train/
│   ├── b_bishop/   b_king/   b_knight/   b_pawn/   b_queen/   b_rook/
│   ├── empty/
│   └── w_bishop/   w_king/   w_knight/   w_pawn/   w_queen/   w_rook/
└── val/
    ├── b_bishop/   b_king/   b_knight/   b_pawn/   b_queen/   b_rook/
    ├── empty/
    └── w_bishop/   w_king/   w_knight/   w_pawn/   w_queen/   w_rook/
```

---

## Common Commands

Run from the repository root:

```bash
# 1. Collect labeled square crops from live Alpha Mini camera
python -m vision.training.collect_data

# 2. Audit dataset integrity, class balance, image sizes, and SHA-256 duplicates
ALPHA_MINI_DATASET_DIR=/path/to/alpha_mini_dataset python -m vision.training.check_dataset

# 3. Retrain production ResNet-18 (explicit opt-in required to overwrite protected checkpoint)
ALLOW_ALPHA_MINI_RETRAIN=1 ALPHA_MINI_DATASET_DIR=/path/to/alpha_mini_dataset \
    python -m vision.training.train_alpha_mini_cnn
```
