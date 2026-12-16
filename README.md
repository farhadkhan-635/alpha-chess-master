# Alpha Chess Master

**AI-Powered Robotic Chess Teacher, Physical Chessboard Perception System, and Explainable Classical + Neural Chess Engine for UBTECH Alpha Mini**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18%20%2B%20ChessMoveNet-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-ArUco%20%2B%20Homography-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Safety%20Gate-0097A7)](https://developers.google.com/mediapipe)
[![Robot](https://img.shields.io/badge/Hardware-UBTECH%20Alpha%20Mini-FF6F00)](#4-robot-hardware--physical-board-perception-robot--vision)

---

## Overview

**Alpha Chess Master** connects a real physical chessboard and a **UBTECH Alpha Mini** humanoid robot to an explainable digital chess brain and interactive web dashboard.

Instead of coupling raw camera frames directly to move search, the project enforces a clean **perception-vs-decision architecture**:

1. **Physical Perception & Robotics (`robot/`, `vision/`)** — Streams live video from Alpha Mini over ADB/RTSP, rectifies perspective tilt using 4-corner ArUco homography, classifies all 64 squares with a trained **ResNet-18** CNN, blocks hand-occlusion false positives using an isolated **MediaPipe** hand tracker, validates physical transitions with `python-chess`, and delivers spoken feedback via **Edge-TTS** + Alpha Mini SDK animations.
2. **Digital Chess Intelligence & Explainable Dashboard (`chess_engine/`, `neural_model/`, `dashboard/`)** — Evaluates positions and computes responses using both a **Classical Iterative-Deepening Alpha-Beta Engine** (with tapered middlegame/endgame centipawn term breakdowns, transposition tables, quiescence search, and interactive search-tree tracing) and **`ChessMoveNet`**, a residual neural candidate-move ranking network trained with pairwise ranking loss.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Physical["Physical World & Alpha Mini Robot"]
        Board["Physical Chessboard<br/>+ 4 ArUco Corner Markers"]
        Mini["UBTECH Alpha Mini<br/>(RTSP Camera + Custom Audio SDK)"]
    end

    subgraph Perception["Perception & Hardware Layer (robot/ & vision/)"]
        Cam["AlphaMiniCamera<br/>(ADB/RTSP, 180° Optical Fix)"]
        Warp["BoardWarper<br/>(800×800 Homography Grid)"]
        Hand["MediaPipe HandLandmarker<br/>(Subprocess Occlusion Gate)"]
        CNN["ResNet-18 Piece CNN<br/>(13 Classes, 0.9986 Val F1)"]
        Detector["HybridLiveDetector<br/>(Hard Pre/Post Gate + python-chess)"]
        Voice["AlphaMiniVoice<br/>(Edge-TTS MP3 + Gestures)"]
    end

    subgraph Intelligence["Chess Intelligence & UI Layer (chess_engine/, neural_model/, dashboard/)"]
        Engine["Classical Alpha-Beta Engine<br/>(Tapered Eval + TT + Search Trace)"]
        Neural["ChessMoveNet<br/>(19×8×8 Residual Move Ranker)"]
        Dash["Interactive Web Dashboard<br/>(HTTP API + Analysis & Tree Explorer)"]
    end

    Board --> Mini --> Cam
    Cam --> Warp --> CNN --> Detector
    Cam --> Hand -->|"Freeze commits while hand over board"| Detector
    Detector -->|"Confirmed UCI Move + FEN"| Engine
    Detector -->|"Confirmed FEN"| Neural
    Engine <--> Dash
    Neural <--> Dash
    Engine -->|"Best Reply Move (UCI / Spoken)"| Voice --> Mini
```

---

## Repository Structure

```text
alpha-chess-master/
├── chess_engine/                 # Classical iterative-deepening negamax alpha-beta engine
│   ├── engine.py                 # Asynchronous & synchronous analysis jobs, iterative deepening
│   ├── game.py                   # Authoritative game history, PGN/FEN, FIDE draw claims
│   ├── trace.py                  # Interactive search-tree node recorder (PV + quiescence)
│   ├── config.py                 # SearchConfig & EngineConfig (depth, time/node limits, TT)
│   ├── eval/                     # Tapered MG/EG centipawn evaluator with per-term breakdown
│   └── search/                   # Negamax core, quiescence, transposition table, move ordering, draws
│
├── neural_model/                 # Deep learning legal-move ranking subsystem
│   ├── src/
│   │   ├── networks/             # ChessMoveNet (19-ch residual board encoder + 135-dim move scorer)
│   │   ├── data/                 # Board/move tensor encoders, dataset builders & integrity audits
│   │   ├── training/             # Pairwise ranking + regression training loops
│   │   ├── evaluation/           # Top-k accuracy, pairwise accuracy & regret evaluators
│   │   └── inference/            # Standalone neural gameplay & candidate scoring
│   ├── models/                   # Trained checkpoints (including rank_v3_full_best.pth)
│   ├── logs/                     # Training metric CSV logs
│   └── results/                  # Holdout & test evaluation JSONs and simulated game transcripts
│
├── dashboard/                    # Zero-dependency threaded HTTP server & single-page chess UI
│   ├── api.py                    # REST handlers for game state, engine search, eval & neural suggestions
│   ├── server.py                 # ThreadingHTTPServer (http://127.0.0.1:8765)
│   └── static/                   # Interactive chessboard UI, eval breakdown bars & search-tree viewer
│
├── robot/                        # UBTECH Alpha Mini hardware interface & perception facade
│   ├── README.md                 # Detailed hardware, RTSP & Edge-TTS audio documentation
│   ├── robot_hardware.py         # AlphaMiniCamera (ADB/RTSP) & AlphaMiniVoice (Edge-TTS + SDK)
│   ├── perception_api.py         # Async PerceptionRobotModule facade (wait_for_board_move, speak_response)
│   └── validate_alpha_mini_setup.py
│
├── vision/                       # Physical chessboard computer vision & legal move detection
│   ├── README.md                 # Vision pipeline overview, ArUco mapping & runtime guide
│   ├── board_warp.py             # 4-corner ArUco (DICT_4X4_50) perspective rectification
│   ├── move_detector.py          # HybridLiveDetector (Sobel/intensity diff + ResNet-18 + hand gate)
│   ├── hand_detector_worker.py   # Isolated MediaPipe HandLandmarker subprocess worker
│   ├── models/                   # ResNet-18 checkpoints (.pth), metadata JSONs & hand_landmarker.task
│   ├── training/                 # Live camera dataset collector, SHA-256 auditor & CNN trainers
│   └── docs/                     # Complete Alpha Mini Perception & Hardware Technical Guide
│
├── tools/                        # Developer CLI utilities
│   ├── analyze.py                # CLI position analyzer (depth / time limits, live PV output)
│   ├── benchmark.py              # Reproducible nodes-per-second search benchmark suite
│   └── perft.py                  # Move-generation node-count verifier
│
└── tests/                        # Automated test suite
    ├── test_perft.py             # Move generation & board restore correctness
    ├── test_search.py            # Alpha-beta, mate distance, limits & transposition table tests
    ├── test_eval.py              # Color symmetry & tapered centipawn evaluation tests
    ├── test_draws.py             # Threefold repetition & 50-move FIDE draw claim tests
    ├── test_trace.py             # Search-tree tracing verification
    ├── test_dashboard.py         # Dashboard HTTP API & state concurrency tests
    └── test_chess_capture_logic.py # Physical vision quiet-move, capture & promotion transition tests
```

---

## Core Subsystems in Detail

### 1. Classical Chess Engine (`chess_engine/`)
- **Search**: Iterative-deepening Negamax with Alpha-Beta pruning, Quiescence search (preventing horizon-effect tactical blunders), Zobrist/FEN Transposition Table (`300,000` entries), Killer heuristic, and History heuristic move ordering.
- **Explainable Tapered Evaluation**: Computes exact integer centipawn evaluations blended smoothly between Middlegame (`MG`) and Endgame (`EG`) across game phase `0..24`:
  $$\text{Score} = \left\lfloor \frac{\text{MG} \cdot \text{phase} + \text{EG} \cdot (24 - \text{phase})}{24} \right\rfloor$$
  Every position exposes a transparent `EvalBreakdown` per positional term (material, piece-square tables, mobility, pawn structure, king safety) for teaching and inspection.
- **Exact FIDE Draw Semantics & Search Tracing**: Distinguishes automatic terminations from claimable draws (`threefold_repetition`, `fifty_move_rule`) and optionally records an inspectable ply-by-ply search trace (`trace=True`).

### 2. Neural Candidate-Move Ranker (`neural_model/`)
- **Architecture (`ChessMoveNet`)**: Encodes the board as a `19 × 8 × 8` spatial tensor passed through convolutional + residual blocks (`64` → `96` channels → `256`-d embedding) and scores every legal candidate move (`135`-d feature vector → `128`-d move embedding) via a joint MLP scorer — **pure neural intuition with zero tree search**.
- **Training & Evaluation (`rank_v3_full_best.pth`)**: Trained with combined pairwise move-ranking and regression losses, achieving **`74.8%` non-mate pairwise ranking accuracy** and cutting blunder rate more than in half compared to uniform legal selection across `20,992` official test positions (`neural_model/results/eval_rank_v3_full.json`).

### 3. Interactive Web Dashboard (`dashboard/`)
- Built solely on Python's standard-library `ThreadingHTTPServer` + vanilla HTML/CSS/JS — no Node build step or external web framework required.
- Supports playing against the engine, loading/exporting FEN & PGN, inspecting live iterative-deepening PVs, viewing side-by-side **Classical Term Breakdowns**, requesting **Neural Move Suggestions** (`/api/neural-suggest`), and expanding nodes interactively in the **Search Tree Trace Explorer**.

### 4. Robot Hardware & Physical Board Perception (`robot/` & `vision/`)
- **ArUco Perspective Rectification**: Uses 4 corner `DICT_4X4_50` markers (`a8=0, h8=1, h1=2, a1=3`) with smoothed inner-vertex tracking to warp angled robot camera views into a canonical `800 × 800` grid.
- **ResNet-18 Piece Classifier**: Classifies 64 squares across 13 classes (`b_bishop`..`b_rook`, `empty`, `w_bishop`..`w_rook`) with **`0.9986` validation macro-F1** (`vision/models/chess_cnn_alpha_mini_best.pth`).
- **Multi-Stage Move Safety**:
  - **MediaPipe Hand Gate**: Runs `HandLandmarker` in an isolated worker process (`vision/hand_detector_worker.py`) to lock out move commits whenever a player's hand enters the board ROI.
  - **Illumination-Normalized Diff + Hard Probability Gate**: Combines exposure-compensated grayscale & Sobel edge deltas with a hard pre-move and post-move CNN threshold (`old_p >= 0.35` and `new_p >= 0.35` on every affected square) scored strictly over `python-chess` legal moves.
- **Edge-TTS + ADB Voice Pipeline**: Synthesizes natural spoken feedback with `edge-tts`, pushes audio over ADB, and plays it through Alpha Mini's `CUSTOMIZE_LOCAL` SDK audio player with synchronized robot expressions.

> Deep-dive docs for the robotics & vision stack:
> - [`robot/README.md`](./robot/README.md) — Hardware, ADB/RTSP camera, Edge-TTS audio & `PerceptionRobotModule` API
> - [`vision/README.md`](./vision/README.md) — ArUco warping, ResNet-18 inference & MediaPipe hand-safety pipeline
> - [`vision/models/README.md`](./vision/models/README.md) — Preserved CNN checkpoints, metadata & calibration configs
> - [`vision/training/README.md`](./vision/training/README.md) — Square dataset collection, SHA-256 auditing & retraining
> - [`vision/docs/ALPHA_MINI_PERCEPTION_GUIDE.md`](./vision/docs/ALPHA_MINI_PERCEPTION_GUIDE.md) — Complete technical development report

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/farhadkhan-635/alpha-chess-master.git
cd alpha-chess-master

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Core dependencies for engine, dashboard, neural model, and vision
pip install python-chess numpy torch torchvision opencv-contrib-python pillow edge-tts scikit-learn pytest
```

*(Optional — for physical Alpha Mini hardware & isolated MediaPipe hand tracking)*:
```bash
# Install Alpha Mini SDK in main environment
pip install alphamini

# Optional separate MediaPipe environment if protobuf versions conflict
python3 -m venv .hand_venv
.hand_venv/bin/pip install mediapipe opencv-contrib-python numpy
```

### 2. Launch the Interactive Web Dashboard

```bash
python -m dashboard
```
Opens automatically at **`http://127.0.0.1:8765/`** (pass `--no-browser` or `--port 9000` to customize).

### 3. Run Classical Engine CLI Tools

```bash
# Analyze a specific FEN position to depth 5
python -m tools.analyze --depth 5

# Run the reproducible search benchmark across 6 tactical/endgame positions
python -m tools.benchmark --depth 4

# Verify move-generation node counts (Perft)
python -m tools.perft 4
```

### 4. Run Alpha Mini Live Chessboard Vision

```bash
# Validate ResNet-18 checkpoint & class metadata offline (no hardware needed)
python robot/validate_alpha_mini_setup.py

# Launch live physical chessboard perception + Alpha Mini voice announcements
python -m vision.move_detector
```

### 5. Run the Test Suite

```bash
# Run full engine, dashboard, evaluation, draw, trace, and vision capture tests
pytest -q

# Or run the physical capture / promotion transition unit tests standalone
python tests/test_chess_capture_logic.py
```

---

## Contributors

| Contributor | GitHub | Core Focus Areas |
| :--- | :--- | :--- |
| **Farhad Khan** | [`@farhadkhan-635`](https://github.com/farhadkhan-635) | Classical Alpha-Beta Chess Engine (`chess_engine/`), Explainable Tapered Evaluation, `ChessMoveNet` Neural Move Ranker (`neural_model/`), Web Dashboard (`dashboard/`), Engine Benchmarks & Test Suite |
| **Md Abdullah Hill Kafi** | [`@md-kafi-646`](https://github.com/md-kafi-646) | UBTECH Alpha Mini Hardware & Voice Integration (`robot/`), ArUco Board Rectification, ResNet-18 Piece Recognition, MediaPipe Hand-Safety Gating, Physical Legal-Move & Capture Detection (`vision/`) |
