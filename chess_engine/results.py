"""Frozen, serialisable result objects."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import chess

from .config import MATE_BOUND, MATE_SCORE
from .trace import TraceBundle

# analysis status
COMPLETED = "completed"          # every requested iteration finished
CANCELLED = "cancelled"          # stopped by the user
LIMIT = "limit_reached"          # stopped by a time/node limit
TERMINAL = "terminal"            # the position is already game over (nothing to search)


def mate_distance(score: int) -> int | None:
    """Signed mate distance in FULL MOVES (+ = side to move mates), or None."""
    if score > MATE_BOUND:
        return (MATE_SCORE - score + 1) // 2
    if score < -MATE_BOUND:
        return -((MATE_SCORE + score + 1) // 2)
    return None


def format_score(score: int) -> str:
    m = mate_distance(score)
    if m is not None:
        return f"#{m}" if m > 0 else f"#-{abs(m)}"
    return f"{score / 100:+.2f}"


@dataclass(frozen=True)
class RootMove:
    move: str                  # UCI
    san: str
    score: int                 # side-to-move perspective
    bound: str                 # "exact" or "upper" (fail-low bound)
    pv: tuple[str, ...]
    claim: str | None = None   # CLAIM_* if this move is a draw-claim edge

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pv"] = list(self.pv)
        d["score_text"] = format_score(self.score)
        return d


@dataclass(frozen=True)
class IterationResult:
    depth: int
    seldepth: int
    score: int
    best_move: str | None
    pv: tuple[str, ...]
    nodes: int
    qnodes: int
    cutoffs: int
    first_move_cutoffs: int
    tt_probes: int
    tt_hits: int
    tt_cutoffs: int
    time_ms: float
    root_moves: tuple[RootMove, ...] = ()

    @property
    def total_nodes(self) -> int:
        return self.nodes + self.qnodes

    def to_dict(self) -> dict:
        tn = self.total_nodes
        t = max(self.time_ms, 1e-9)
        interior = max(self.nodes, 1)
        return {
            "depth": self.depth, "seldepth": self.seldepth, "score": self.score,
            "score_text": format_score(self.score), "best_move": self.best_move,
            "pv": list(self.pv), "nodes": self.nodes, "qnodes": self.qnodes,
            "total_nodes": tn, "cutoffs": self.cutoffs,
            "first_move_cutoffs": self.first_move_cutoffs,
            "cutoff_rate": self.cutoffs / interior,
            "qnode_share": self.qnodes / tn if tn else 0.0,
            "tt_probes": self.tt_probes, "tt_hits": self.tt_hits, "tt_cutoffs": self.tt_cutoffs,
            "tt_hit_rate": self.tt_hits / self.tt_probes if self.tt_probes else 0.0,
            "time_ms": round(self.time_ms, 2), "nps": int(tn / (t / 1000.0)),
            "root_moves": [r.to_dict() for r in self.root_moves],
        }


@dataclass(frozen=True)
class AnalysisResult:
    status: str                              # COMPLETED / CANCELLED / LIMIT / TERMINAL
    stop_reason: str | None
    fen: str                                 # analysed (current) position
    game_uid: str | None                     # identifies the Game it came from
    revision: int | None                     # Game revision it was generated for
    position_key: bytes
    side_to_move: str                        # "white" / "black"
    requested_depth: int
    completed_depth: int                     # last fully completed iteration (0 = none)
    best_move: str | None                    # UCI; from the last COMPLETED iteration
    best_move_san: str | None
    best_move_is_fallback: bool              # True if no iteration completed
    score: int | None                        # centipawns, side-to-move perspective
    score_text: str | None
    mate_in: int | None
    pv: tuple[str, ...]
    pv_san: tuple[str, ...]
    pv_ends_with_claim: str | None
    recommended_action: dict | None          # {"type": "move"|"claim_draw", ...}
    claim_options: tuple[dict, ...]
    searched_score: int | None               # score before any claim floor
    nodes: int
    qnodes: int
    cutoffs: int
    first_move_cutoffs: int
    seldepth: int
    tt_stats: dict
    time_ms: float
    nps: int
    iterations: tuple[IterationResult, ...]
    root_moves: tuple[RootMove, ...]
    eval_breakdown: dict | None
    terminal: dict | None                    # e.g. {"kind": "checkmate", "winner": "white"}
    history_complete: bool
    config: dict
    trace: TraceBundle | None = None

    @property
    def completed(self) -> bool:
        return self.status in (COMPLETED, TERMINAL)

    def to_dict(self, include_trace_meta: bool = True) -> dict[str, Any]:
        d = {
            "status": self.status, "stop_reason": self.stop_reason, "completed": self.completed,
            "fen": self.fen, "game_uid": self.game_uid, "revision": self.revision,
            "side_to_move": self.side_to_move, "requested_depth": self.requested_depth,
            "completed_depth": self.completed_depth, "best_move": self.best_move,
            "best_move_san": self.best_move_san, "best_move_is_fallback": self.best_move_is_fallback,
            "score": self.score, "score_text": self.score_text, "mate_in": self.mate_in,
            "score_white": (None if self.score is None else
                            (self.score if self.side_to_move == "white" else -self.score)),
            "pv": list(self.pv), "pv_san": list(self.pv_san),
            "pv_ends_with_claim": self.pv_ends_with_claim,
            "recommended_action": self.recommended_action,
            "claim_options": list(self.claim_options), "searched_score": self.searched_score,
            "nodes": self.nodes, "qnodes": self.qnodes, "total_nodes": self.nodes + self.qnodes,
            "cutoffs": self.cutoffs, "first_move_cutoffs": self.first_move_cutoffs,
            "seldepth": self.seldepth, "tt": self.tt_stats, "time_ms": round(self.time_ms, 2),
            "nps": self.nps, "iterations": [i.to_dict() for i in self.iterations],
            "root_moves": [r.to_dict() for r in self.root_moves],
            "eval_breakdown": self.eval_breakdown, "terminal": self.terminal,
            "history_complete": self.history_complete, "config": self.config,
        }
        if include_trace_meta:
            tb = self.trace
            d["trace"] = None if tb is None else {
                "completed": tb.completed.meta() if tb.completed else None,
                "aborted": tb.aborted.meta() if tb.aborted else None,
            }
        return d
