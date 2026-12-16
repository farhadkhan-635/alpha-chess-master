"""Compatibility facade for the Alpha Mini chessboard perception pipeline.

This module wraps the current camera, legal-move detector and voice output.
It does not implement physical chess-piece movement.
"""
import asyncio
from pathlib import Path
import sys
import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot.robot_hardware import AlphaMiniCamera, AlphaMiniVoice
from vision.move_detector import HybridLiveDetector


class PerceptionRobotModule:
    def __init__(self):
        self.cam = AlphaMiniCamera()
        self.voice = AlphaMiniVoice()
        self.detector = HybridLiveDetector()
        self._started = False

    async def start(self):
        if self._started:
            return
        self.voice.start()
        try:
            self.cam.start()
        except Exception:
            self.voice.stop()
            self.detector.close()
            raise
        self._started = True

    async def wait_for_board_move(self, show_window=True):
        """Wait for a confirmed legal move; return (move_uci, new_fen)."""
        if not self._started:
            await self.start()
        while True:
            frame = self.cam.get_frame()
            if frame is not None:
                if show_window:
                    cv2.imshow("Alpha Mini Vision", frame)
                    cv2.waitKey(1)
                result, fen = self.detector.update(frame)
                if result is not None:
                    move_uci = result[0]
                    return move_uci, fen
            await asyncio.sleep(0.03)

    async def show_thinking(self):
        self.voice.say("I'm thinking.")

    async def speak_response(self, spoken_text, expression=None, gesture="none"):
        # Keep the former expression argument accepted for compatibility.
        self.voice.say(spoken_text, gesture=gesture)

    def sync_move(self, uci_move):
        """Physical move execution is not implemented in this perception-only system."""
        raise NotImplementedError(
            "Physical robot move execution is not implemented. "
            "This module currently observes and records human board moves only."
        )

    def reset_fen(self, fen):
        self.detector.reset_board(fen)

    async def stop(self):
        try:
            self.cam.stop()
        finally:
            try:
                self.detector.close()
            finally:
                self.voice.stop()
                self._started = False
                cv2.destroyAllWindows()
