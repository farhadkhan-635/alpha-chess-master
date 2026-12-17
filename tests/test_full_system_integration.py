"""End-to-end integration tests connecting Alpha Mini perception, Classical Engine, ChessMoveNet, and Dashboard."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chess
import numpy as np

from robot.alpha_chess_live import (
    AlphaChessCoordinator,
    DashboardBridge,
    append_engine_hud_strip,
    create_live_dashboard_server,
    describe_move_for_speech,
)
from vision.move_detector import HybridLiveDetector, build_dashboard_frame


class DummyVoice:
    """Captures spoken Alpha Mini messages without requiring a connected USB robot."""

    def __init__(self):
        self.messages: list[tuple[str, str]] = []
        self.connected = False
        self.status_label = "SIMULATED"
        self.mic_enabled = False

    def say(self, text: str, gesture: str = "none") -> None:
        self.messages.append((text, gesture))


def wait_until(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise TimeoutError("Timed out waiting for background engine/neural worker")


def test_full_perception_to_engine_neural_dashboard_loop():
    server, app = create_live_dashboard_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    detector = object.__new__(HybridLiveDetector)
    detector._state_lock = threading.RLock()
    detector.board = chess.Board()
    detector.orientation = "bottom"
    detector.last_overlay = None
    detector.last_status = "Ready"
    detector.last_confirmed_move = None
    detector.move_logs = []

    try:
        web_url = f"http://127.0.0.1:{port}"
        bridge = DashboardBridge(web_url)
        voice = DummyVoice()

        # Verify live auto-sync script is served at / without modifying static index.html
        import urllib.request
        html = urllib.request.urlopen(f"{web_url}/", timeout=5).read().decode("utf-8")
        assert "syncPhysicalBoard" in html

        coordinator = AlphaChessCoordinator(
            bridge=bridge,
            voice=voice,
            human_color="white",
            mode="vs_robot",
            brain="engine",
            depth=2,
        )

        # 1. Simulate Human physical move: White Pawn e2 -> e4
        detector.board.push_uci("e2e4")
        detector.last_confirmed_move = chess.Move.from_uci("e2e4")
        detector.move_logs.append(
            {"move_number": 1, "turn": "White", "piece": "Pawn", "uci": "e2e4", "captured_piece": None}
        )
        coordinator.on_physical_move(("e2e4", "White", "Pawn", None, None), detector.board.fen())

        # Wait for Classical Engine + ChessMoveNet worker to choose Alpha Mini's Black reply
        wait_until(lambda: not coordinator.thinking and coordinator.pending_robot_move is not None)

        pending = coordinator.pending_robot_move
        assert pending is not None
        reply_move = chess.Move.from_uci(pending["uci"])
        assert reply_move in detector.board.legal_moves
        assert "Neural Top-3:" in coordinator.last_neural_summary
        assert any("My move is Black" in msg for msg, _ in voice.messages)

        # Verify HUD compositing renders cleanly (640 + 96 = 736 x 1180)
        base_hud = build_dashboard_frame(None, detector, 15.0, "USB ADB", "RTSP LIVE", False)
        full_hud = append_engine_hud_strip(base_hud, coordinator, web_url)
        assert full_hud.shape == (736, 1180, 3)

        # 2. Simulate Human moving Alpha Mini's chosen piece on the physical board
        mover = detector.board.piece_at(reply_move.from_square)
        piece_label = "Pawn" if mover and mover.piece_type == chess.PAWN else "Piece"
        detector.board.push(reply_move)
        detector.last_confirmed_move = reply_move
        coordinator.on_physical_move(
            (reply_move.uci(), "Black", piece_label, None, None),
            detector.board.fen(),
        )

        # Verify physical detector board and DashboardApp game state match 100%
        assert coordinator.pending_robot_move is None
        assert bridge.state()["fen"] == detector.board.fen()
        assert any("Your turn as White" in msg for msg, _ in voice.messages)

        # 3. Switch brain to ChessMoveNet neural ranker and test coaching hint
        assert coordinator.toggle_brain() == "neural"
        before_count = len(voice.messages)
        coordinator.request_spoken_hint(detector.board.copy())
        wait_until(lambda: not coordinator.thinking and len(voice.messages) > before_count)
        assert any("Coach hint:" in msg for msg, _ in voice.messages[before_count:])
        # Ensure robot never receives physical movement gestures at startup or while speaking
        assert all(gesture == "none" for _, gesture in voice.messages)
    finally:
        server.shutdown()
        server.server_close()


def test_describe_move_for_speech_special_moves():
    board = chess.Board("r3k2r/P6p/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1")
    assert "castles kingside" in describe_move_for_speech(board, chess.Move.from_uci("e1g1"))
    assert "en passant" in describe_move_for_speech(board, chess.Move.from_uci("e5d6"))
    assert "promoting to Queen" in describe_move_for_speech(board, chess.Move.from_uci("a7a8q"))
