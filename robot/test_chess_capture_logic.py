import numpy as np
import chess
import move_detector as md

import json
from pathlib import Path

with open(Path("models") / "chess_cnn_alpha_mini_meta.json") as f:
    META = json.load(f)["class_to_idx"]
assert len(META) == 13 and "empty" in META

def make_detector(board):
    detector = object.__new__(md.HybridLiveDetector)
    detector.board = board
    detector.class_to_idx = META
    detector.stable_probs = np.full((64, 13), 0.001, dtype=np.float32)
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        cls = META[md.PIECE_TO_FOLDER[piece.symbol() if piece else None]]
        detector.stable_probs[sq, cls] = 0.98
    return detector

def make_after_probs(board, move):
    after = board.copy(stack=False)
    after.push(move)
    probs = np.full((64, 13), 0.001, dtype=np.float32)
    for sq in chess.SQUARES:
        piece = after.piece_at(sq)
        cls = META[md.PIECE_TO_FOLDER[piece.symbol() if piece else None]]
        probs[sq, cls] = 0.98
    return after, probs

cases = [
    ("white quiet move", chess.STARTING_FEN, "e2e4"),
    ("black quiet move", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5"),
    ("white capture", "4k3/8/8/4p3/3P4/8/8/4K3 w - - 0 1", "d4e5"),
    ("black capture", "4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1", "d5e4"),
    ("white capture-promotion", "r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8q"),
]

for label, fen, uci in cases:
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves, (label, "test move must be legal")
    detector = make_detector(board)
    after, probs = make_after_probs(board, move)
    diffs = np.zeros(64, dtype=np.float32)
    for sq in detector._affected_squares(board, move):
        diffs[sq] = 8.0
    if board.is_capture(move):
        ok, reason = detector._capture_transition_supported(board, move, probs, diffs)
        assert ok, (label, reason)
    found, matched, score, changed = detector._search_move(probs, diffs)
    assert found == move, (label, found, score, changed)
    print(f"PASS {label}: {found.uci()} score={score:.2f}")

print("ALL CAPTURE TESTS PASSED")
