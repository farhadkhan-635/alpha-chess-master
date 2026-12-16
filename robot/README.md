# Alpha Mini Robot Hardware & Perception Facade (`robot/`)

This package implements the physical hardware communication, low-latency camera streaming, voice synthesis/playback, and async perception facade for the **UBTECH Alpha Mini** robot.

> For the complete end-to-end architecture and engineering history, see [`vision/docs/ALPHA_MINI_PERCEPTION_GUIDE.md`](../vision/docs/ALPHA_MINI_PERCEPTION_GUIDE.md).

---

## Architecture Flow

```mermaid
flowchart LR
    Mini["UBTECH Alpha Mini Robot"]
    ADB["ADB + TCP/RTSP Bridge"]
    Cam["AlphaMiniCamera<br/>(180° rotated OpenCV stream)"]
    Voice["AlphaMiniVoice<br/>(Edge-TTS MP3 + SDK Custom Audio)"]
    Facade["PerceptionRobotModule<br/>(Async Engine Facade)"]
    Detector["HybridLiveDetector<br/>(vision/move_detector.py)"]

    Mini <-->|"USB / Wi-Fi ADB + Port 1935"| ADB
    ADB --> Cam
    Voice -->|"ADB push /sdcard/customize/music/"| ADB
    Cam --> Facade
    Detector --> Facade
    Facade --> Voice
```

---

## Files in This Folder

| File | Primary Class / Function | Responsibility |
| :--- | :--- | :--- |
| [`robot_hardware.py`](./robot_hardware.py) | `AlphaMiniCamera`, `AlphaMiniVoice` | Manages ADB connection, RTSP camera capture (`180°` frame orientation alignment, low-delay FFmpeg flags), and speech output via `edge-tts` MP3 synthesis + `alphamini` (`import mini`) SDK playback & facial/body gestures. |
| [`perception_api.py`](./perception_api.py) | `PerceptionRobotModule` | High-level `asyncio` facade combining `AlphaMiniCamera`, `AlphaMiniVoice`, and `HybridLiveDetector`. Exposes `wait_for_board_move()`, `speak_response()`, `show_thinking()`, `reset_fen()`, and `stop()`. |
| [`validate_alpha_mini_setup.py`](./validate_alpha_mini_setup.py) | `main()` | Offline verification tool that loads `vision/models/chess_cnn_alpha_mini_best.pth` and its metadata, checks all 13 piece classes, and runs a sample inference check without needing the physical robot connected. |

---

## Why Edge-TTS + ADB Audio Transfer Is Used

During hardware integration, Alpha Mini's native `StartPlayTTS` SDK call returned `resultCode -2`. To guarantee reliable spoken move announcements:
1. **`edge-tts`** synthesizes the robot's speech locally into an MP3 file.
2. **`adb push`** transfers the MP3 to `/sdcard/customize/music/alpha_reply.mp3` on the robot.
3. The Alpha Mini Python SDK (`import mini`, installed from `alphamini`) queries `FetchAudioList` (`AudioSearchType.CUSTOM`) and plays the clip via `PlayAudio` (`AudioStorageType.CUSTOMIZE_LOCAL`, `volume=1.0`) alongside expressive face/action animations.

---

## Quick Usage

### 1. Offline Checkpoint & Environment Check
From the repository root:
```bash
python robot/validate_alpha_mini_setup.py
```
*(If your raw image dataset is stored outside the repo root, pass `ALPHA_MINI_DATASET_DIR=/path/to/alpha_mini_dataset`.)*

### 2. Using the Async Perception Facade with the Chess Engine
```python
import asyncio
from robot.perception_api import PerceptionRobotModule

async def run_turn():
    robot = PerceptionRobotModule()
    await robot.start()
    try:
        # Blocks until a human completes a verified legal move on the physical board
        move_uci, confirmed_fen = await robot.wait_for_board_move(show_window=True)
        print(f"Confirmed human move: {move_uci} | New FEN: {confirmed_fen}")

        await robot.show_thinking()
        # Pass confirmed_fen to chess_engine, receive best reply, and announce it:
        await robot.speak_response("I play pawn to e5.")
    finally:
        await robot.stop()

asyncio.run(run_turn())
```
