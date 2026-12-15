"""Central configuration. Every tunable search/engine option lives here."""
from __future__ import annotations

from dataclasses import dataclass, replace

# ---- score constants (centipawns) -------------------------------------------
MATE_SCORE = 30000          # score of "mated at ply 0"; mate at ply p is MATE_SCORE - p
MAX_PLY = 128               # hard recursion safety limit (see README, known limitations)
MATE_BOUND = MATE_SCORE - MAX_PLY - 1   # |score| above this is a mate score
INF = MATE_SCORE + 1000

# Names of the halfmove / repetition rules (used in results and traces)
CLAIM_THREEFOLD = "threefold_repetition"
CLAIM_FIFTY = "fifty_move_rule"
HEURISTIC_TWOFOLD = "twofold_heuristic"


@dataclass(frozen=True)
class SearchConfig:
    """Options for one analysis request. Immutable; use ``with_(...)`` to derive."""

    # --- limits ---
    max_depth: int = 4                  # target iterative-deepening depth
    time_limit_ms: int | None = None    # soft limit; applies from iteration 2 on
    node_limit: int | None = None       # nodes + qnodes; applies from iteration 2 on

    # --- search features ---
    use_tt: bool = True                 # store/probe best moves for ordering
    tt_score_reuse: bool = False        # EXPERIMENTAL: reuse stored scores (exact-depth only)
    tt_cutoff_at_pv: bool = False       # allow TT score cutoffs on PV (wide-window) nodes
    use_killers: bool = True
    use_history: bool = True
    exact_root_scores: bool = False     # search every root move with a full window (slower)

    # --- draw policy ---
    # Default FIDE_EXACT-style handling. The twofold heuristic is NOT a FIDE rule.
    twofold_heuristic: bool = False

    # --- trace ---
    trace: bool = False
    trace_max_ply: int = 4              # deepest ply recorded (root = 0)
    trace_max_events: int = 5000        # hard cap on recorded nodes per iteration
    trace_quiescence: bool = True       # record quiescence nodes

    def with_(self, **kw) -> "SearchConfig":
        return replace(self, **kw)

    def validate(self) -> None:
        if not 1 <= self.max_depth <= 64:
            raise ValueError("max_depth must be between 1 and 64")
        if self.time_limit_ms is not None and self.time_limit_ms <= 0:
            raise ValueError("time_limit_ms must be positive")
        if self.node_limit is not None and self.node_limit <= 0:
            raise ValueError("node_limit must be positive")
        if self.trace_max_events < 1 or self.trace_max_ply < 0:
            raise ValueError("invalid trace limits")


@dataclass(frozen=True)
class EngineConfig:
    """Options owned by the Engine itself (not per request)."""

    tt_max_entries: int = 300_000
    default_search: SearchConfig = SearchConfig()
