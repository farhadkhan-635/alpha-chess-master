import sys
import json
import base64
import cv2
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

from pathlib import Path

MODEL = str(Path(__file__).resolve().parent / "models" / "hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.55,
    min_hand_presence_confidence=0.55,
    min_tracking_confidence=0.55,
)

detector = vision.HandLandmarker.create_from_options(options)
last_timestamp_ms = 0

try:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            encoded = base64.b64decode(request["image"])
            image = cv2.imdecode(
                np.frombuffer(encoded, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                raise ValueError("Invalid camera frame")

            # Reduce inference cost while preserving normalized landmarks.
            height, width = image.shape[:2]
            if width > 640:
                new_height = max(1, int(height * 640 / width))
                image = cv2.resize(
                    image, (640, new_height),
                    interpolation=cv2.INTER_AREA
                )

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            last_timestamp_ms = max(
                last_timestamp_ms + 1,
                time.monotonic_ns() // 1_000_000
            )
            result = detector.detect_for_video(
                mp_image, last_timestamp_ms
            )

            hands = [
                [[float(p.x), float(p.y)] for p in hand]
                for hand in result.hand_landmarks
            ]

            print(json.dumps({"hands": hands}), flush=True)

        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)

finally:
    detector.close()
