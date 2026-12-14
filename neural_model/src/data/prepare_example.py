
import chess
import numpy as np

from src.data.encode_board import encode_board
from src.data.encode_move import encode_move


def prepare_example(row):
    """Prepare a board using only legal moves with known candidate scores."""

    board = chess.Board(row["fen"])
    board_data = encode_board(row["fen"])

    legal_moves = list(board.legal_moves)

    if not legal_moves:
        raise ValueError("Position has no legal moves.")

    # Collect Stockfish candidate evaluations.
    candidate_scores = {
        item["move"]: float(item["cp"])
        for item in row["cands"]
    }

    # Keep only legal moves for which we have an actual evaluation.
    candidate_moves = [
        move for move in legal_moves
        if move.uci() in candidate_scores
    ]

    candidate_uci = [move.uci() for move in candidate_moves]

    if not candidate_moves:
        raise ValueError("No legal moves have candidate scores.")

    # The teacher's move must be available for supervised training.
    teacher_move = row["move"]

    if teacher_move not in candidate_uci:
        raise ValueError(
            f"Teacher move {teacher_move} has no candidate score."
        )

    move_data = np.stack([
        encode_move(board, move)
        for move in candidate_moves
    ]).astype(np.float32)

    scores = np.array([
        candidate_scores[uci]
        for uci in candidate_uci
    ], dtype=np.float32)

    # Preserve accepted alternatives when they are among scored candidates.
    alternatives = set(row["alts"] or [])
    alternatives.add(teacher_move)

    alternative_mask = np.array([
        uci in alternatives
        for uci in candidate_uci
    ], dtype=np.bool_)

    target_index = candidate_uci.index(teacher_move)

    return {
        "board": board_data,
        "moves": move_data,
        "scores": scores,
        "alternative_mask": alternative_mask,
        "target": target_index,
    }
