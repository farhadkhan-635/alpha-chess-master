# Chessboard Computer Vision & Move Detection (`vision/`)

Real-time physical chessboard localization, ResNet-18 piece classification, MediaPipe hand-safety gating, and python-chess legal move inference.

## Structure
- `board_warp.py` — 4-corner ArUco (`DICT_4X4_50`, IDs `0..3`) perspective rectification (`BoardWarper`).
- `move_detector.py` — Illumination-normalized Sobel + ResNet-18 CNN legal move transition detector (`HybridLiveDetector`) and `HandDetectorBridge`.
- `hand_detector_worker.py` — Isolated MediaPipe `HandLandmarker` worker process preventing camera-occlusion false positives while a human hand is over the board.
- `models/` — Trained ResNet-18 checkpoints (`chess_cnn_alpha_mini_best.pth`, `chess_cnn_alpha_mini_session_best.pth`), class metadata JSONs, MediaPipe `hand_landmarker.task`, and board/camera calibration JSON configs.
- `training/` — Board dataset collection (`collect_data.py`), dataset integrity & duplicate checker (`check_dataset.py`), and ResNet-18 training scripts (`train_alpha_mini_cnn.py`, `train_alpha_mini_cnn_session.py`). *(Raw image datasets are excluded from Git.)*
- `docs/alpha_mini_technical_report.txt` — Complete technical development report covering system architecture, calibration, CNN training, and move-detection algorithms.

## Running Live Vision
From the repository root:
```bash
python -m vision.move_detector
```
*(If using a separate Python environment for MediaPipe, place it at `.hand_venv/` in the repo root or set `HAND_VENV_PYTHON=/path/to/python`.)*
