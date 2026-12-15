"""Move ordering: TT move, captures (MVV-LVA), promotions, killers, history."""
from __future__ import annotations

import chess

_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

TT_SCORE = 10_000_000
CAPTURE_BASE = 1_000_000
PROMO_BASE = 900_000
KILLER_SCORE = 800_000


def order_moves(board: chess.Board, moves: list[chess.Move], tt_move: chess.Move | None,
                killers: list | None, history: dict | None) -> list[chess.Move]:
    """Return ``moves`` sorted best-first. Stable for equal scores (generation order)."""
    scored = []
    for m in moves:
        if tt_move is not None and m == tt_move:
            s = TT_SCORE
        elif board.is_capture(m):
            victim = board.piece_type_at(m.to_square) or chess.PAWN   # en passant
            attacker = board.piece_type_at(m.from_square)
            s = CAPTURE_BASE + 10 * _VALUE[victim] - _VALUE[attacker]
            if m.promotion:
                s += _VALUE[m.promotion]
        elif m.promotion:
            s = PROMO_BASE + _VALUE[m.promotion]
        elif killers and m in killers:
            s = KILLER_SCORE
        elif history:
            s = history.get((m.from_square, m.to_square), 0)
        else:
            s = 0
        scored.append((s, m))
    scored.sort(key=lambda x: -x[0])      # sort() is stable
    return [m for _, m in scored]
