# Vision Model Checkpoints & Calibration Configs (`vision/models/`)

This directory stores the trained **ResNet-18** chess-piece recognition checkpoints, MediaPipe hand-tracking task bundle, and board calibration JSON files used by `vision/` and `robot/`.

---

## Model Checkpoints

| File | Role | Architecture | Input Size | Classes | Validation Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `chess_cnn_alpha_mini_best.pth` | **Production checkpoint** loaded by `HybridLiveDetector` | `ResNet-18` | `128 × 128` RGB | 13 (`b_*`, `w_*`, `empty`) | `0.9986` (Epoch 4) |
| `chess_cnn_alpha_mini_meta.json` | Class index mapping (`class_to_idx`) and metadata for the production checkpoint | JSON | — | 13 | — |
| `chess_cnn_alpha_mini_session_best.pth` | **Experimental checkpoint** trained on strict cross-session splits (`alpha_mini_dataset_session_split`) to study cross-lighting generalization | `ResNet-18` | `128 × 128` RGB | 13 | `0.4456` (Epoch 9) |
| `chess_cnn_alpha_mini_session_meta.json` | Class index mapping and training metadata for the session-split checkpoint | JSON | — | 13 | — |
| `hand_landmarker.task` | Google MediaPipe `HandLandmarker` model bundle used by `vision/hand_detector_worker.py` | MediaPipe Task | `≤640px` width | 21 hand landmarks (up to 2 hands) | — |

### 13-Class Output Mapping (`class_to_idx`)

```text
0: b_bishop    1: b_king      2: b_knight    3: b_pawn      4: b_queen     5: b_rook
6: empty
7: w_bishop    8: w_king      9: w_knight   10: w_pawn     11: w_queen    12: w_rook
```

> **Checkpoint Protection**: Both training scripts in `vision/training/` refuse to overwrite an existing `.pth` checkpoint unless `ALLOW_ALPHA_MINI_RETRAIN=1` is explicitly exported in the shell.

---

## Calibration & Orientation JSON Files

| File | Used By | Purpose |
| :--- | :--- | :--- |
| `board_config.json` | `vision/board_warp.py` (`BoardWarper`) | Stores `inset_px` (pixel inset inside the inner corners of the 4 ArUco markers so board borders are trimmed cleanly). |
| `board_orientation.json` | `vision/move_detector.py` (`HybridLiveDetector`) | Stores canonical board viewing orientation (`{"orientation": "bottom"}` where `a8` is top-left and `h1` is bottom-right after ArUco rectification). |
| `camera_config.json` | Camera calibration reference | Stores camera stream/calibration parameters for the Alpha Mini optical setup. |
