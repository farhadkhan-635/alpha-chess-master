"""Tapered evaluator with an explainable per-term breakdown.

final = (MG * phase + EG * (24 - phase)) / 24      (integer, truncated toward zero)

Scores are integer centipawns. ``evaluate_white`` is from White's point of view,
``evaluate_stm`` from the side to move's point of view (used by the search).
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

from . import params as P
from .context import EvalContext
from .terms import TERMS


def taper(mg: int, eg: int, phase: int) -> int:
    """Integer tapered score; truncation toward zero keeps colour symmetry exact."""
    n = mg * phase + eg * (P.MAX_PHASE - phase)
    return n // P.MAX_PHASE if n >= 0 else -((-n) // P.MAX_PHASE)


@dataclass(frozen=True)
class TermBreakdown:
    name: str
    description: str
    white_mg: int
    white_eg: int
    black_mg: int
    black_eg: int

    @property
    def net_mg(self) -> int:
        return self.white_mg - self.black_mg

    @property
    def net_eg(self) -> int:
        return self.white_eg - self.black_eg

    def to_dict(self, phase: int) -> dict:
        w = (self.white_mg * phase + self.white_eg * (P.MAX_PHASE - phase)) / P.MAX_PHASE
        b = (self.black_mg * phase + self.black_eg * (P.MAX_PHASE - phase)) / P.MAX_PHASE
        return {
            "name": self.name, "description": self.description,
            "white_mg": self.white_mg, "white_eg": self.white_eg,
            "black_mg": self.black_mg, "black_eg": self.black_eg,
            "net_mg": self.net_mg, "net_eg": self.net_eg,
            "white_tapered": round(w, 2), "black_tapered": round(b, 2),
            "net_tapered": round(w - b, 2),
        }


@dataclass(frozen=True)
class EvalBreakdown:
    fen: str
    phase: int
    terms: tuple[TermBreakdown, ...]
    mg_total: int            # White perspective
    eg_total: int
    final_white: int         # tapered, integer, White perspective
    side_to_move_white: bool

    @property
    def final_stm(self) -> int:
        return self.final_white if self.side_to_move_white else -self.final_white

    @property
    def residual(self) -> float:
        """final_white minus the exact (fractional) sum of tapered term contributions."""
        exact = sum(t.net_mg * self.phase + t.net_eg * (P.MAX_PHASE - self.phase) for t in self.terms) / P.MAX_PHASE
        return self.final_white - exact

    def to_dict(self) -> dict:
        return {
            "fen": self.fen, "phase": self.phase, "max_phase": P.MAX_PHASE,
            "mg_total": self.mg_total, "eg_total": self.eg_total,
            "final_white": self.final_white, "final_stm": self.final_stm,
            "side_to_move": "white" if self.side_to_move_white else "black",
            "residual": round(self.residual, 4),
            "terms": [t.to_dict(self.phase) for t in self.terms],
            "weights_note": "All positional weights are initial, untested hypotheses.",
        }


class Evaluator:
    """Stateless evaluator. Both the search and the dashboard use this one class."""

    def breakdown(self, board: chess.Board) -> EvalBreakdown:
        ctx = EvalContext(board)
        terms = []
        mg = eg = 0
        for name, desc, fn in TERMS:
            wmg, weg, bmg, beg = fn(ctx)
            terms.append(TermBreakdown(name, desc, wmg, weg, bmg, beg))
            mg += wmg - bmg
            eg += weg - beg
        return EvalBreakdown(board.fen(en_passant="legal"), ctx.phase, tuple(terms), mg, eg,
                             taper(mg, eg, ctx.phase), board.turn == chess.WHITE)

    def evaluate_white(self, board: chess.Board) -> int:
        """Fast path used by the search (same term functions, no dataclasses)."""
        ctx = EvalContext(board)
        mg = eg = 0
        for _name, _desc, fn in TERMS:
            wmg, weg, bmg, beg = fn(ctx)
            mg += wmg - bmg
            eg += weg - beg
        return taper(mg, eg, ctx.phase)

    def evaluate_stm(self, board: chess.Board) -> int:
        s = self.evaluate_white(board)
        return s if board.turn == chess.WHITE else -s
