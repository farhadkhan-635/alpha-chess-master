# Alpha Mini Chess Robot — Complete Perception & Hardware Technical Guide

- **Project**: AI-Powered Chessboard Perception and Robotic Chess Assistant (`alpha-chess-master`)
- **Author (Perception & Robot Hardware Pipeline)**: Md Abdullah Hill Kafi (`md-kafi-646`)
- **Hardware Platform**: UBTECH Alpha Mini
- **Primary Stack**: Python, PyTorch / Torchvision (`ResNet-18`), OpenCV (`ArUco`), MediaPipe (`HandLandmarker`), `python-chess`, `edge-tts`, ADB & Alpha Mini SDK

---

## 1. Executive Summary & Architectural Separation

Traditional chess engines operate purely on digital positions (such as FEN strings) and have no awareness of physical pieces moving on a real board. Conversely, raw frame-by-frame computer vision classifiers are vulnerable to perspective tilt, lighting shifts, and human hands temporarily occluding squares mid-move.

This module bridges the physical world and the digital chess engine by enforcing a strict **separation between physical perception and chess decision-making**:

```mermaid
flowchart LR
    subgraph Physical["1. Physical Hardware Layer (robot/)"]
        Robot["UBTECH Alpha Mini"]
        Camera["RTSP Camera Stream<br/>(180° Rotated, ~15 FPS)"]
        Speaker["Edge-TTS + ADB MP3<br/>Custom Audio Playback"]
    end

    subgraph Vision["2. Perception & Safety Layer (vision/)"]
        Warp["ArUco BoardWarper<br/>(4 Corner Markers -> 800×800)"]
        Hand["MediaPipe HandLandmarker<br/>(Subprocess Occlusion Gate)"]
        CNN["ResNet-18 Piece Classifier<br/>(13 Classes, 64 Squares)"]
        Judge["HybridLiveDetector + python-chess<br/>(Hard Pre/Post Gate & Legal Scorer)"]
    end

    subgraph Engine["3. Decision Layer (chess_engine/ & neural_model/)"]
        CE["Classical + Neural Chess Engine"]
    end

    Robot --> Camera --> Warp
    Camera --> Hand
    Warp --> CNN --> Judge
    Hand -->|"Freeze commits while hand present"| Judge
    Judge -->|"Confirmed UCI Move + FEN"| CE
    CE -->|"Best Reply Move (UCI)"| Speaker --> Robot
```

### Division of Responsibilities

| Component | Responsibility | Package |
| :--- | :--- | :--- |
| **Alpha Mini Hardware & Camera** | ADB connection, low-latency RTSP frame capture, `180°` optical orientation correction | [`robot/robot_hardware.py`](../../robot/robot_hardware.py) |
| **Voice & Gesture Feedback** | `edge-tts` MP3 generation, ADB transfer, and Alpha Mini SDK custom audio + animations | [`robot/robot_hardware.py`](../../robot/robot_hardware.py) |
| **Board Localization** | 4-corner ArUco detection (`DICT_4X4_50`) and perspective homography rectification | [`vision/board_warp.py`](../board_warp.py) |
| **Piece Classification** | 13-class ResNet-18 inference (`w_*`, `b_*`, `empty`) across all 64 warped squares | [`vision/move_detector.py`](../move_detector.py) |
| **Hand-Safety Gating** | Isolated MediaPipe `HandLandmarker` subprocess blocking false detections during human reach | [`vision/hand_detector_worker.py`](../hand_detector_worker.py) |
| **Legal Move & Capture Inference** | Exposure-normalized Sobel/intensity diffs + hard pre/post CNN probability gates + `python-chess` validation | [`vision/move_detector.py`](../move_detector.py) |
| **Async Engine Facade** | High-level `wait_for_board_move()` returning `(move_uci, confirmed_fen)` | [`robot/perception_api.py`](../../robot/perception_api.py) |

---

## 2. Alpha Mini Hardware, Camera & Voice Integration (`robot/`)

### 2.1 ADB & SDK Communication
- **Android Debug Bridge (ADB)** connects to the robot (recorded device serial `010058YUD18120510476`), sets up port forwarding, launches the onboard RTSP camera activity (`video.surveillance.rtsp.camera/.ui.MainActivity`), and transfers synthesized voice files.
- **SDK Naming Nuance**: The Python distribution is installed via pip as **`alphamini`**, whereas its runtime module is imported in Python as **`import mini`**.

### 2.2 Low-Latency RTSP Video Acquisition & `180°` Rotation
- Frames are streamed over RTSP (`rtsp://admin:admin@<host>:1935`) with low-delay FFmpeg capture options (`rtsp_transport;tcp`, `fflags;nobuffer`, `flags;low_delay`, `max_delay;0`) achieving **~14.4–15.9 FPS** in live sessions.
- Because of the robot's physical camera mounting angle relative to the board, incoming frames undergo a mandatory **`cv2.rotate(frame, cv2.ROTATE_180)`** transformation so visual coordinates match the chessboard's coordinate system.

### 2.3 Solving Native TTS Failure with Edge-TTS + Custom Audio
- **Problem**: Alpha Mini's built-in `StartPlayTTS` SDK endpoint failed during live testing with `resultCode -2`.
- **Engineering Solution**:
  1. Generate natural speech locally as an MP3 via **`edge-tts`**.
  2. Push the MP3 over ADB to `/sdcard/customize/music/alpha_reply.mp3`.
  3. Query `FetchAudioList` (`AudioSearchType.CUSTOM`) and play via `PlayAudio` (`AudioStorageType.CUSTOMIZE_LOCAL`, `volume=1.0`) synchronized with facial/body expressions.

---

## 3. ArUco Chessboard Localization & Perspective Warping (`vision/board_warp.py`)

A robot camera views the chessboard at an angle, causing perspective distortion where uniform grid slicing would misalign squares. `BoardWarper` solves this using four `cv2.aruco.DICT_4X4_50` markers placed at the outer corners of the board:

| Chessboard Corner | ArUco Marker ID | Canonical Warped Image Corner |
| :---: | :---: | :--- |
| **`a8`** | **`0`** | Top-Left |
| **`h8`** | **`1`** | Top-Right |
| **`h1`** | **`2`** | Bottom-Right |
| **`a1`** | **`3`** | Bottom-Left |

1. When all four IDs `{0, 1, 2, 3}` are visible, `BoardWarper` computes the centroid of all 16 marker vertices and selects the **innermost vertex** of each marker (closest to the board center).
2. Corner coordinates are temporally smoothed (`matrix_smoothing = 0.12`) rather than averaging raw homography matrices directly, preventing jitter.
3. `cv2.getPerspectiveTransform` warps the board into a canonical **`800 × 800`** top-down image (`100 × 100` pixels per square), trimmed by `inset_px` stored in [`vision/models/board_config.json`](../models/board_config.json).
4. Canonical orientation (`"bottom"`) is persisted in [`vision/models/board_orientation.json`](../models/board_orientation.json).

---

## 4. Dataset Collection & ResNet-18 Piece Recognition (`vision/training/` & `vision/models/`)

### 4.1 13-Class Piece Taxonomy
Every square is classified into one of 13 classes:
- **Black pieces (6)**: `b_bishop`, `b_king`, `b_knight`, `b_pawn`, `b_queen`, `b_rook`
- **Empty square (1)**: `empty`
- **White pieces (6)**: `w_bishop`, `w_king`, `w_knight`, `w_pawn`, `w_queen`, `w_rook`

### 4.2 Collection & Auditing Workflow
- [`collect_data.py`](../training/collect_data.py) captures `120 × 120` square crops once 4 ArUco markers are locked for 15 consecutive stable frames, labeling each square automatically from the active `chess.Board` state (`5,824` train images and `1,408` validation images recorded in `alpha_mini_dataset`).
- [`check_dataset.py`](../training/check_dataset.py) verifies all 13 class folders, checks image dimensions (`120 × 120`), detects corrupt JPEGs, and hashes every file with **SHA-256** to catch duplicate crops across `train/` and `val/`.

### 4.3 Preserved Checkpoints
- **Production Model (`chess_cnn_alpha_mini_best.pth`)**: ResNet-18 trained on `128 × 128` normalized inputs with `ColorJitter`, `RandomRotation(5°)`, and `WeightedRandomSampler` (to counter the natural ~50% `empty`-square class imbalance). Achieved **`0.9986` validation macro-F1** (Epoch 4).
- **Session-Split Experimental Model (`chess_cnn_alpha_mini_session_best.pth`)**: Trained on strict cross-session splits (`alpha_mini_dataset_session_split`) to evaluate generalization across different lighting setups without temporal frame similarity, preserved separately so experiments never overwrite the production checkpoint.

> **Core Principle**: Neural network outputs are treated strictly as **probabilistic visual evidence**, never directly accepted as a new board position without temporal stability and chess-rule verification.

---

## 5. Human Move Detection, Captures & Hand-Obstruction Safety (`vision/move_detector.py`)

### 5.1 Why Physical Move Detection Is Hard
A human move is not an instantaneous state jump:
1. A hand enters the camera frame and occludes multiple squares.
2. A piece is lifted, passes across intermediate squares, and lands (or replaces a captured piece).
3. Shadows and auto-exposure shift across stationary squares.

### 5.2 Multi-Layer Safety & Scoring Pipeline (`HybridLiveDetector`)
1. **Isolated MediaPipe Hand Gate (`HandDetectorBridge` -> `hand_detector_worker.py`)**:
   - Runs MediaPipe `HandLandmarker` (`vision/models/hand_landmarker.task`) in a dedicated subprocess (`.hand_venv` if present, or active Python).
   - While a hand overlaps the board region of interest (ROI), candidate move commits are suspended and require consecutive hand-clear + settled frames afterward.
2. **Illumination-Normalized Structural Difference**:
   - Combines normalized grayscale intensity deltas and **Sobel gradient edge diffs** against the locked pre-move baseline (`stable_gray`, `stable_grad`) so global camera exposure drift keeps stationary squares near `0.0`.
3. **Hard Pre-Move & Post-Move Probability Gate**:
   - Upgraded from an earlier soft penalty (`-0.65`) to a **hard rejection gate**: for every square affected by a candidate legal move (`from_square`, `to_square`, castling rook squares, or en-passant capture square), the pre-move baseline must confirm the old piece (`old_p >= 0.35`) **and** the current frame must confirm the new piece/empty state (`new_p >= 0.35`).
4. **Capture & Promotion Verification**:
   - Quiet moves, captures, and capture-promotions are scored across all `board.legal_moves` in `python-chess`, requiring visual change energy to concentrate on the move's affected squares rather than unrelated background squares. Verified offline in [`tests/test_chess_capture_logic.py`](../../tests/test_chess_capture_logic.py).

---

## 6. FEN & UCI Boundary with the Chess Engine

Once a candidate move passes stability, hand-clear, and legal transition checks:
1. `board.push(move)` updates the authoritative `python-chess` state.
2. `board.fen()` generates the complete 6-field **Forsyth–Edwards Notation (FEN)** string (piece placement, side to move, castling rights, en-passant target, halfmove clock, fullmove number).
3. `PerceptionRobotModule.wait_for_board_move()` returns `(move.uci(), board.fen())` so `chess_engine` / `dashboard` can compute the best response in **UCI notation** (e.g., `e7e5`, `e1g1`, `a7a8q`) and verify legality (`engine_move in board.legal_moves`) before announcing it via `AlphaMiniVoice`.

---

## 7. Troubleshooting & Engineering Summary

| # | Challenge Encountered | Engineering Solution Implemented |
| :-: | :--- | :--- |
| 1 | Alpha Mini camera mounted upside-down relative to board view | Applied `cv2.rotate(frame, cv2.ROTATE_180)` inside `AlphaMiniCamera` |
| 2 | RTSP video latency & H.264 stream buffering | Configured TCP transport + `nobuffer` / `low_delay` FFmpeg capture flags (~15 FPS live) |
| 3 | Perspective tilt misaligning 8×8 square crops | Added 4-corner `DICT_4X4_50` ArUco detection + smoothed homography warp (`BoardWarper`) |
| 4 | Hand occlusion causing disappearing-piece false moves | Built isolated MediaPipe `HandLandmarker` subprocess (`HandDetectorBridge`) + clear-frame cooldown |
| 5 | Noisy square probabilities triggering wrong legal moves | Enforced hard pre-move & post-move CNN probability gate (`old_p >= 0.35` and `new_p >= 0.35`) |
| 6 | Native robot `StartPlayTTS` returning `resultCode -2` | Built `edge-tts` MP3 synthesis + `adb push` + SDK `CUSTOMIZE_LOCAL` audio playback |
| 7 | MediaPipe / Protobuf dependency conflicts with PyTorch environment | Isolated MediaPipe worker in `.hand_venv` communicating over JSON stdin/stdout pipes |

---

## 8. Project Status & Next Integration Milestones

- **Completed & Verified in Repository**:
  - `robot/` hardware interface (`AlphaMiniCamera`, `AlphaMiniVoice`, `PerceptionRobotModule`).
  - `vision/` ArUco perspective warping, ResNet-18 13-class inference, MediaPipe hand-safety subprocess, hard transition gating, and `python-chess` FEN state machine.
  - Preserved production & session-split `.pth` checkpoints + offline validation (`robot/validate_alpha_mini_setup.py`) and unit tests (`tests/test_chess_capture_logic.py`).
- **Next End-to-End Integration Steps**:
  - Connect `PerceptionRobotModule` directly into `dashboard/` / `chess_engine/` live game loop (`engine_bridge`) for full physical human-vs-engine matches and formal confusion-matrix / special-move (castling, en-passant, under-promotion) physical benchmarking.
