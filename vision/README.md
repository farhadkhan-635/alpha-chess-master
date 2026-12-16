# Physical Chessboard Computer Vision & Move Detection (`vision/`)

This package translates live camera frames from the **UBTECH Alpha Mini** robot into **rule-validated digital chess moves (UCI)** and **FEN board positions** ready for the chess engine.

> Read the full technical report in [`vision/docs/ALPHA_MINI_PERCEPTION_GUIDE.md`](./docs/ALPHA_MINI_PERCEPTION_GUIDE.md).

---

## End-to-End Perception Pipeline

```mermaid
flowchart TD
    Frame["Live RTSP Frame<br/>(robot/robot_hardware.py)"] --> ArUco["ArUco 4-Corner Detection<br/>(IDs: a8=0, h8=1, h1=2, a1=3)"]
    ArUco --> Warp["Perspective Homography Warp<br/>(800×800 canonical grid in board_warp.py)"]
    Frame --> Hand["Isolated MediaPipe HandLandmarker<br/>(hand_detector_worker.py)"]
    Warp --> Diff["Illumination-Normalized Sobel + Intensity Diff"]
    Warp --> CNN["ResNet-18 13-Class Piece Classifier<br/>(models/chess_cnn_alpha_mini_best.pth)"]
    Hand -->|"Gate: block commits while hand over board"| Gate["Temporal Stability & Hard Pre/Post-Move Gate"]
    Diff --> Gate
    CNN --> Gate
    Gate --> Chess["python-chess Legal Transition Scorer<br/>(quiet moves, captures, promotions, castling)"]
    Chess --> Out["Confirmed UCI Move + Updated FEN"]
```

---

## Directory Layout

| Path | Description |
| :--- | :--- |
| [`board_warp.py`](./board_warp.py) | `BoardWarper` — Detects 4 `DICT_4X4_50` ArUco markers around the physical board, smooths corner coordinates, and rectifies perspective distortion into an `800×800` top-down grid (`100×100` per square with configurable `inset_px`). |
| [`move_detector.py`](./move_detector.py) | `HybridLiveDetector` & `HandDetectorBridge` — Combines exposure-normalized structural diffs, ResNet-18 square probabilities, MediaPipe hand-obstruction gating, and `python-chess` legal-move transition scoring, plus a live OpenCV diagnostic HUD. |
| [`hand_detector_worker.py`](./hand_detector_worker.py) | Persistent subprocess worker running MediaPipe `HandLandmarker` over JSON/stdin-stdout pipes so protobuf/MediaPipe dependencies stay isolated in `.hand_venv`. |
| [`models/`](./models/README.md) | Preserved ResNet-18 checkpoints (`.pth`), class mapping metadata (`.json`), MediaPipe `hand_landmarker.task`, and board/camera calibration JSONs. |
| [`training/`](./training/README.md) | Live square dataset collection, SHA-256 duplicate/integrity auditing, ResNet-18 training scripts, and move-safety patch history. |
| [`docs/`](./docs/ALPHA_MINI_PERCEPTION_GUIDE.md) | Full formatted technical report explaining architecture, design trade-offs, troubleshooting history, and evaluation protocol. |

---

## Key Engineering Safeguards

1. **ArUco Corner Mapping (`DICT_4X4_50`)**:
   - Marker `0` → `a8` (top-left)
   - Marker `1` → `h8` (top-right)
   - Marker `2` → `h1` (bottom-right)
   - Marker `3` → `a1` (bottom-left)
2. **Hand-Obstruction Lockout (`HandDetectorBridge`)**:
   - When a human reaches across the board, hidden pieces can briefly look `"empty"` to a CNN. MediaPipe tracks up to 2 hands in real time and freezes move commits until the hand clears the board ROI and frames re-stabilize.
3. **Hard Pre-Move & Post-Move CNN Gate**:
   - Every affected square of a candidate legal move must independently show strong pre-move baseline probability (`old_p >= 0.35`) **and** post-move probability (`new_p >= 0.35`), preventing noisy squares from triggering false legal moves.
4. **Rule-Driven State Machine (`python-chess`)**:
   - Raw CNN outputs are treated as *visual evidence*, never blindly converted into arbitrary illegal boards. Only verified legal transitions from the previous accepted `chess.Board` state are committed to produce the new FEN.

---

## Running Live Vision & Tests

From the repository root:

```bash
# Run the live Alpha Mini chessboard vision HUD + voice announcer
python -m vision.move_detector

# Run unit tests for quiet moves, captures, and capture-promotions (no hardware required)
python tests/test_chess_capture_logic.py
```

> **Note on MediaPipe Python Environment**: `HandDetectorBridge` automatically looks for `.hand_venv/bin/python` in the repo root (or `HAND_VENV_PYTHON` if set), falling back cleanly to `.venv` / `sys.executable` if MediaPipe is installed in your primary environment.
