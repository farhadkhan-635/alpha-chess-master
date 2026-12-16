"""Unit tests for HybridLiveDetector quiet moves, captures, and capture-promotions."""
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chess

try:
    import numpy as np
    from vision import move_detector as md
    HAS_VISION_DEPS = True
except ImportError:
    HAS_VISION_DEPS = False

META_PATH = Path(__file__).resolve().parents[1] / "vision" / "models" / "chess_cnn_alpha_mini_meta.json"
with open(META_PATH, encoding="utf-8") as f:
    META = json.load(f)["class_to_idx"]

CASES = [
    ("white quiet move", chess.STARTING_FEN, "e2e4"),
    ("black quiet move", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5"),
    ("white capture", "4k3/8/8/4p3/3P4/8/8/4K3 w - - 0 1", "d4e5"),
    ("black capture", "4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1", "d5e4"),
    ("white capture-promotion", "r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8q"),
]


def make_detector(board: chess.Board):
    detector = object.__new__(md.HybridLiveDetector)
    detector.board = board
    detector.class_to_idx = META
    detector.stable_probs = np.full((64, 13), 0.001, dtype=np.float32)
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        cls = META[md.PIECE_TO_FOLDER[piece.symbol() if piece else None]]
        detector.stable_probs[sq, cls] = 0.98
    return detector


def make_after_probs(board: chess.Board, move: chess.Move):
    after = board.copy(stack=False)
    after.push(move)
    probs = np.full((64, 13), 0.001, dtype=np.float32)
    for sq in chess.SQUARES:
        piece = after.piece_at(sq)
        cls = META[md.PIECE_TO_FOLDER[piece.symbol() if piece else None]]
        probs[sq, cls] = 0.98
    return after, probs


def test_alpha_mini_metadata_classes():
    assert len(META) == 13 and "empty" in META


@unittest.skipUnless(HAS_VISION_DEPS, "Requires numpy, torch, and opencv")
class TestChessCaptureLogic(unittest.TestCase):
    def test_metadata_classes(self):
        test_alpha_mini_metadata_classes()

    def test_move_and_capture_transitions(self):
        for label, fen, uci in CASES:
            with self.subTest(label=label, uci=uci):
                board = chess.Board(fen)
                move = chess.Move.from_uci(uci)
                self.assertIn(move, board.legal_moves)
                detector = make_detector(board)
                _, probs = make_after_probs(board, move)
                diffs = np.zeros(64, dtype=np.float32)
                for sq in detector._affected_squares(board, move):
                    diffs[sq] = 8.0
                if board.is_capture(move):
                    ok, reason = detector._capture_transition_supported(board, move, probs, diffs)
                    self.assertTrue(ok, f"{label}: {reason}")
                found, _, score, changed = detector._search_move(probs, diffs)
                self.assertEqual(found, move, f"{label}: got {found}, score={score}, changed={changed}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
