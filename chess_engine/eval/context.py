"""EvalContext: per-position cache shared by all evaluation terms."""
from __future__ import annotations

import chess

from . import params as P

WHITE, BLACK = chess.WHITE, chess.BLACK
_FILE_A, _FILE_H = chess.BB_FILE_A, chess.BB_FILE_H


def _build_masks():
    adj = []          # files adjacent to file f
    for f in range(8):
        m = 0
        if f > 0:
            m |= chess.BB_FILES[f - 1]
        if f < 7:
            m |= chess.BB_FILES[f + 1]
        adj.append(m)
    passed = {WHITE: [0] * 64, BLACK: [0] * 64}   # squares that must hold no enemy pawn
    ahead = {WHITE: [0] * 64, BLACK: [0] * 64}    # same-file squares in front of a pawn
    for sq in range(64):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        files = chess.BB_FILES[f] | adj[f]
        for rr in range(r + 1, 8):
            passed[WHITE][sq] |= files & chess.BB_RANKS[rr]
            ahead[WHITE][sq] |= chess.BB_FILES[f] & chess.BB_RANKS[rr]
        for rr in range(0, r):
            passed[BLACK][sq] |= files & chess.BB_RANKS[rr]
            ahead[BLACK][sq] |= chess.BB_FILES[f] & chess.BB_RANKS[rr]
    return adj, passed, ahead


ADJ_FILES, PASSED_MASK, AHEAD_MASK = _build_masks()


class EvalContext:
    """Bitboards, attack maps, king squares and phase for one position."""

    __slots__ = ("board", "turn", "pawns", "pieces", "occ", "king_sq", "pawn_attacks",
                 "phase", "counts", "pawn_count")

    def __init__(self, board: chess.Board):
        self.board = board
        self.turn = board.turn
        self.occ = board.occupied
        self.pawns = (board.pawns & board.occupied_co[WHITE], board.pawns & board.occupied_co[BLACK])
        self.pieces = {}
        self.counts = {}
        for color in (WHITE, BLACK):
            for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                bb = board.pieces_mask(pt, color)
                self.pieces[(color, pt)] = bb
                self.counts[(color, pt)] = chess.popcount(bb)
        self.pawn_count = (chess.popcount(self.pawns[0]), chess.popcount(self.pawns[1]))
        self.king_sq = (board.king(WHITE), board.king(BLACK))   # index with int(color)
        wp, bp = self.pawns[0], self.pawns[1]
        self.pawn_attacks = (
            ((wp & ~_FILE_A) << 7 | (wp & ~_FILE_H) << 9) & chess.BB_ALL,
            ((bp & ~_FILE_H) >> 7 | (bp & ~_FILE_A) >> 9) & chess.BB_ALL,
        )
        phase = 0
        for color in (WHITE, BLACK):
            for pt, w in P.PHASE_WEIGHT.items():
                phase += w * self.counts[(color, pt)]
        self.phase = max(0, min(P.MAX_PHASE, phase))

    def has_non_pawn(self, color: bool) -> bool:
        return any(self.counts[(color, pt)] for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
