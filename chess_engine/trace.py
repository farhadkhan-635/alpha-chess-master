"""Structured search-trace recording.

The search calls these methods only when tracing is enabled. Recording never
changes search behaviour. What is (and is not) recorded is explicit:

* a recorded node  = a node the search really visited and that fits within the
  trace limits.
* ``pruned``       = moves of a recorded node that were never searched because an
  alpha-beta cutoff happened (listed as names only, no scores, no descendants).
* ``unsearched``   = moves never searched because the search was stopped
  (cancelled / time / node limit).
* ``omitted``      = moves that WERE searched but are not recorded because of a
  trace limit (depth, node cap or quiescence disabled). Their subtree is unknown.
* status ``open`` nodes at the end of an interrupted iteration become ``aborted``.

Scores are stored from the point of view of the side to move AT THAT NODE
(negamax convention); ``stm`` says who that is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# node statuses
S_OPEN, S_SEARCHED, S_CUTOFF, S_TERMINAL, S_DRAW, S_TT_CUTOFF, S_QS, S_ABORTED = (
    "open", "searched", "cutoff", "terminal", "draw", "tt_cutoff", "qs", "aborted")

# omission reasons
R_DEPTH, R_CAP, R_QS = "trace_depth_limit", "trace_event_cap", "quiescence_not_traced"


class SearchTrace:
    def __init__(self, root_fen: str, iteration_depth: int, max_events: int,
                 max_ply: int, include_qs: bool):
        self.root_fen = root_fen
        self.iteration_depth = iteration_depth
        self.max_events = max_events
        self.max_ply = max_ply
        self.include_qs = include_qs
        self.nodes: list[dict] = []
        self.omitted_total = 0
        self.truncated = False       # True if the event cap was hit
        self.finalized = False
        self.iteration_completed = False

    # ---- recording API used by the search ---------------------------------
    def begin_root(self, stm: bool, alpha: int, beta: int, depth: int) -> int:
        return self._new(None, None, 0, depth, False, stm, alpha, beta)

    def begin(self, parent: int, move: str, ply: int, depth: int, qs: bool,
              stm: bool, alpha: int, beta: int) -> int | None:
        reason = None
        if ply > self.max_ply:
            reason = R_DEPTH
        elif qs and not self.include_qs:
            reason = R_QS
        elif len(self.nodes) >= self.max_events:
            reason = R_CAP
            self.truncated = True
        if reason:
            self.nodes[parent]["omitted"].append({"move": move, "reason": reason})
            self.omitted_total += 1
            return None
        return self._new(parent, move, ply, depth, qs, stm, alpha, beta)

    def _new(self, parent, move, ply, depth, qs, stm, alpha, beta) -> int:
        nid = len(self.nodes)
        self.nodes.append({
            "id": nid, "parent": parent, "move": move, "ply": ply, "depth": depth, "qs": qs,
            "stm": "w" if stm else "b", "alpha": alpha, "beta": beta,
            "score": None, "bound": None, "status": S_OPEN,
            "ordered": [], "n_searched": 0, "cutoff_index": None, "cutoff_move": None,
            "pruned": [], "unsearched": [], "omitted": [], "children": [],
            "tt": None, "draw_kind": None, "stand_pat": None, "in_check": None,
        })
        if parent is not None:
            self.nodes[parent]["children"].append(nid)
        return nid

    def finish(self, nid: int, score: int, status: str, **extra) -> None:
        n = self.nodes[nid]
        n["score"] = score
        n["status"] = status
        if status in (S_TERMINAL, S_DRAW, S_TT_CUTOFF):
            n["bound"] = "exact" if status != S_TT_CUTOFF else extra.get("bound", "exact")
        else:
            a, b = n["alpha"], n["beta"]
            n["bound"] = "lower" if score >= b else ("upper" if score <= a else "exact")
        for k, v in extra.items():
            if k != "bound":
                n[k] = v

    def set_moves(self, nid: int, ordered: list[str]) -> None:
        self.nodes[nid]["ordered"] = ordered

    def mark_unsearched(self, nid: int, ordered: list[str], first_unsearched: int) -> None:
        """Called when the search is stopped inside this node."""
        self.nodes[nid]["unsearched"] = ordered[first_unsearched:]

    def finalize(self, iteration_completed: bool) -> None:
        self.iteration_completed = iteration_completed
        for n in self.nodes:
            if n["status"] == S_OPEN:
                n["status"] = S_ABORTED
        self.finalized = True

    # ---- read API used by the dashboard -----------------------------------
    def meta(self) -> dict:
        return {
            "iteration_depth": self.iteration_depth, "root_fen": self.root_fen,
            "recorded_nodes": len(self.nodes), "max_events": self.max_events,
            "max_ply": self.max_ply, "include_quiescence": self.include_qs,
            "truncated_by_event_cap": self.truncated, "omitted_children": self.omitted_total,
            "iteration_completed": self.iteration_completed,
            "complete": (not self.truncated and self.omitted_total == 0 and self.iteration_completed),
        }

    def path_to(self, nid: int) -> list[str]:
        """UCI moves from the root position to node ``nid``."""
        moves = []
        n = self.nodes[nid]
        while n["parent"] is not None:
            moves.append(n["move"])
            n = self.nodes[n["parent"]]
        moves.reverse()
        return moves


@dataclass(frozen=True)
class TraceBundle:
    """Trace of the last COMPLETED iteration and (if any) of the interrupted one."""
    completed: SearchTrace | None = None
    aborted: SearchTrace | None = None
