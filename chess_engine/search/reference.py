"""Plain Minimax reference implementation (no pruning, no TT, no ordering).

Uses the SAME evaluation, terminal rules (draws.classify_child), mate scoring and
quiescence *semantics* as the alpha-beta search, so scores must agree at equal
fixed depths. Only used for correctness testing - it is slow by design.
"""
from __future__ import annotations

import chess

from ..config import INF, MATE_SCORE, MAX_PLY
from ..eval.evaluator import Evaluator
from ..game import GameSnapshot
from . import draws
from .tt import position_key


class ReferenceMinimax:
    def __init__(self, snapshot: GameSnapshot, evaluator: Evaluator | None = None,
                 twofold_heuristic: bool = False, pure_quiescence: bool = True):
        # pure_quiescence=True : quiescence is unpruned minimax (exponential; small positions only).
        # pure_quiescence=False: quiescence uses fail-soft alpha-beta with a full window at its root;
        #                        a full-window alpha-beta returns exactly the minimax value, so the
        #                        comparison stays valid for tactical middlegame positions.
        self.pure = pure_quiescence
        self.board = snapshot.board()
        hist, root_key = draws.history_counts(snapshot.root_fen, snapshot.moves)
        self.reps = draws.RepetitionState(hist, root_key, twofold_heuristic)
        self.evaluator = evaluator or Evaluator()
        self.nodes = 0

    def search(self, depth: int) -> tuple[int, dict[str, int]]:
        """Return (best score, {root move uci: score}) at a fixed depth."""
        scores = {}
        best = -INF
        for move in list(self.board.legal_moves):
            s = self._move(move, depth, 0, False, -INF, INF)
            scores[move.uci()] = s
            best = max(best, s)
        return best, scores

    def _move(self, move, depth, ply, qs, alpha=-INF, beta=INF):
        board = self.board
        board.push(move)
        try:
            key = position_key(board)
            kind = draws.classify_child(board, key, self.reps)
            self.reps.push(key)
            try:
                if kind == draws.CHECKMATE:
                    return MATE_SCORE - (ply + 1)
                if kind is not None:
                    return 0
                if qs or depth == 1:
                    return -self._q(ply + 1, -beta, -alpha)
                return -self._minimax(depth - 1, ply + 1)
            finally:
                self.reps.pop(key)
        finally:
            board.pop()

    def _minimax(self, depth, ply):
        self.nodes += 1
        board = self.board
        moves = list(board.legal_moves)
        if not moves:
            return -(MATE_SCORE - ply) if board.is_check() else 0
        return max(self._move(m, depth, ply, False) for m in moves)

    def _q(self, ply, alpha, beta):
        self.nodes += 1
        board = self.board
        prune = not self.pure
        if ply >= MAX_PLY:
            return self.evaluator.evaluate_stm(board)
        if board.is_check():
            moves = list(board.legal_moves)
            if not moves:
                return -(MATE_SCORE - ply)
            best = -INF                                   # no stand-pat in check
        else:
            best = self.evaluator.evaluate_stm(board)     # stand-pat option
            if prune:
                if best >= beta:
                    return best
                alpha = max(alpha, best)
            moves = list(board.generate_legal_captures())
            promo_pawns = board.pawns & board.occupied_co[board.turn] & (
                chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2)
            if promo_pawns:
                moves += [m for m in board.generate_legal_moves(from_mask=promo_pawns)
                          if m.promotion and not board.is_capture(m)]
        for m in moves:
            best = max(best, self._move(m, 0, ply, True, alpha if prune else -INF, beta if prune else INF))
            if prune:
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        return best
