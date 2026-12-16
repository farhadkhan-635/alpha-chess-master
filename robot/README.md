# Alpha Mini Robot Interface (`robot/`)

Hardware communication and perception facade for the UBTECH Alpha Mini robot.

## Modules
- `robot_hardware.py` — `AlphaMiniCamera` (ADB port-forwarded RTSP low-latency video stream) and `AlphaMiniVoice` (Edge-TTS voice synthesis + Alpha Mini SDK playback & gestures).
- `perception_api.py` — `PerceptionRobotModule`, an async high-level facade wrapping camera streaming, `HybridLiveDetector` board move recognition, and voice feedback (`wait_for_board_move()`, `speak_response()`, `reset_fen()`).
- `validate_alpha_mini_setup.py` — Offline checkpoint + metadata + dataset mapping validator (set `ALPHA_MINI_DATASET_DIR` if your dataset lives outside the repository root).
