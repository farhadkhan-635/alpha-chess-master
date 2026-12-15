"""DashboardApp: all dashboard logic, independent of HTTP.

It calls the same ``chess_engine`` package the tests and tools use; there is no
chess logic in the browser (the board only displays what the API returns).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import chess

from chess_engine import (ChessEngineError, Engine, EngineBusyError, Game, IllegalMoveError,
                          SearchConfig, StaleResultError)
from chess_engine.config import INF, MATE_BOUND
from chess_engine.results import format_score
from chess_engine.search import draws

TRACE_WHICH = ("completed", "aborted")


def _int(params: dict, key: str, default, lo: int, hi: int, allow_none: bool = False):
    v = params.get(key, default)
    if v in (None, "", 0) and allow_none:
        return None
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ChessEngineError(f"'{key}' must be a whole number.")
    if not lo <= v <= hi:
        raise ChessEngineError(f"'{key}' must be between {lo} and {hi}.")
    return v


class DashboardApp:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or Engine()
        self.game = Game.new()
        self.player_color = "white"
        self._lock = threading.RLock()
        self._job = None
        self._job_meta: dict = {}
        self.last_result = None          # newest AnalysisResult (any status)
        self.last_result_dict: dict | None = None
        self._neural_model = None
        self._neural_checkpoint = (
            Path(__file__).resolve().parents[1]
            / "neural_model"
            / "models"
            / "rank_v3_full_best.pth"
        )

    # ------------------------------------------------------------------ game state
    def state(self) -> dict:
        g = self.game
        board = g.board
        legal = []
        for m in board.legal_moves:
            legal.append({"uci": m.uci(), "san": board.san(m), "from": chess.square_name(m.from_square),
                          "to": chess.square_name(m.to_square),
                          "promotion": chess.piece_symbol(m.promotion) if m.promotion else None})
        outcome = g.outcome
        last = board.peek().uci() if board.move_stack else None
        check_sq = None
        if board.is_check():
            check_sq = chess.square_name(board.king(board.turn))
        snap = g.snapshot()
        hist, key = draws.history_counts(snap.root_fen, snap.moves)
        return {
            "fen": g.fen, "turn": "white" if board.turn else "black", "legal_moves": legal if outcome is None else [],
            "last_move": last, "in_check": board.is_check(), "check_square": check_sq,
            "outcome": outcome, "claims": [c.to_dict() for c in g.claim_options()],
            "san_history": g.san_history(), "ply": g.ply, "can_undo": g.ply > 0, "can_redo": g.can_redo,
            "history": g.history_info, "revision": g.revision, "player_color": self.player_color,
            "engine_busy": self.is_busy(),
            "details": {"halfmove_clock": board.halfmove_clock, "fullmove": board.fullmove_number,
                        "castling": board.castling_xfen(), "en_passant_legal":
                            chess.square_name(board.ep_square) if board.has_legal_en_passant() else None,
                        "repetition_count": hist.get(key, 1), "legal_move_count": len(legal)},
            "pieces": {chess.square_name(sq): p.symbol() for sq, p in board.piece_map().items()},
        }

    def new_game(self, params: dict) -> dict:
        self._stop_job()
        color = params.get("color", "white")
        if color not in ("white", "black"):
            raise ChessEngineError("Side must be 'white' or 'black'.")
        fen = params.get("fen")
        self.game = Game.from_fen(fen) if fen else Game.new()
        self.player_color = color
        self.engine.new_game()
        self._clear_result()
        return self.state()

    def load_fen(self, params: dict) -> dict:
        self._stop_job()
        self.game = Game.from_fen(params.get("fen", ""))
        self._clear_result()
        return self.state()

    def load_pgn(self, params: dict) -> dict:
        self._stop_job()
        self.game = Game.from_pgn(params.get("pgn", ""))
        self._clear_result()
        return self.state()

    def export_pgn(self) -> dict:
        return {"pgn": self.game.to_pgn(white="Human" if self.player_color == "white" else "Alpha Chess Master",
                                        black="Human" if self.player_color == "black" else "Alpha Chess Master")}

    def move(self, params: dict) -> dict:
        self.game.push(params.get("uci", ""))
        return self.state()

    def undo(self, params=None) -> dict:
        self.game.pop()
        return self.state()

    def redo(self, params=None) -> dict:
        self.game.redo()
        return self.state()

    def claim_draw(self, params: dict) -> dict:
        self.game.claim_draw(params.get("kind", ""))
        return self.state()

    def _clear_result(self) -> None:
        self.last_result = None
        self.last_result_dict = None

    # ------------------------------------------------------------------ analysis
    def is_busy(self) -> bool:
        return self._job is not None and not self._job.done

    def _stop_job(self) -> None:
        job = self._job
        if job is not None and not job.done:
            job.cancel()
            try:
                job.result(timeout=30)
            except Exception:
                pass

    def _config_from(self, p: dict) -> SearchConfig:
        t = _int(p, "time_ms", None, 1, 3_600_000, allow_none=True)
        n = _int(p, "node_limit", None, 1, 1_000_000_000, allow_none=True)
        trace = bool(p.get("trace", False))
        return SearchConfig(
            max_depth=_int(p, "depth", 4, 1, 30), time_limit_ms=t, node_limit=n,
            exact_root_scores=bool(p.get("exact_root_scores", False)),
            tt_score_reuse=bool(p.get("tt_score_reuse", False)),
            trace=trace,
            trace_max_ply=_int(p, "trace_max_ply", 4, 0, 30),
            trace_max_events=_int(p, "trace_max_events", 3000, 10, 100_000),
            trace_quiescence=bool(p.get("trace_quiescence", True)))

    def analyze(self, params: dict) -> dict:
        """Start a background analysis of the CURRENT game position."""
        with self._lock:
            if self.game.outcome is not None:
                raise ChessEngineError("The game is over; there is nothing to analyse.")
            cfg = self._config_from(params)
            job = self.engine.start(self.game, cfg)       # snapshot is taken atomically in start()
            self._job = job
            self._job_meta = {"started": time.time(), "requested_depth": cfg.max_depth,
                              "revision": job.snapshot.revision, "play": bool(params.get("play", False)),
                              "trace": cfg.trace}
            return {"started": True, "revision": job.snapshot.revision}

    def cancel(self, params=None) -> dict:
        if self._job is not None and not self._job.done:
            self._job.cancel()
        return {"cancelled": True}

    def analysis(self) -> dict:
        """Live progress while running; the finished result afterwards."""
        job = self._job
        if job is None and self.last_result_dict is None:
            return {"state": "none"}
        if job is not None and not job.done:
            its = [i.to_dict() for i in job.progress()]
            return {"state": "running", "requested_depth": self._job_meta["requested_depth"],
                    "elapsed_s": round(time.time() - self._job_meta["started"], 2), "iterations": its}
        if job is not None:
            if job.error is not None:
                self._job = None
                err = job.error
                raise ChessEngineError(f"The search failed: {err}")
            res = job.result()
            if self.last_result is not res:
                self.last_result = res
                self.last_result_dict = res.to_dict()
        d = dict(self.last_result_dict)
        d["state"] = "done"
        d["stale"] = (d.get("revision") is not None and d["revision"] != self.game.revision)
        d["play_requested"] = bool(self._job_meta.get("play"))
        return d

    def apply_best(self, params=None) -> dict:
        """Play the engine's recommended action, refusing stale results."""
        res = self.last_result
        if res is None:
            raise ChessEngineError("There is no analysis result to apply.")
        action = res.recommended_action or {}
        if res.game_uid != self.game.uid or res.revision != self.game.revision:
            raise StaleResultError("The position changed after this analysis; run it again.")
        if action.get("type") == "claim_draw":
            self.game.claim_draw(action["kind"])
        else:
            self.game.apply_analysis(res)
        return self.state()

        # ------------------------------------------------------------------ neural recommendation
    def neural_suggest(self, params=None) -> dict:
        """Rank legal moves using the trained CNN model."""
        import sys

        model_root = str(Path(__file__).resolve().parents[1] / "neural_model")
        if model_root not in sys.path:
            sys.path.insert(0, model_root)

        from src.inference.play import load_model, rank_moves

        if self._neural_model is None:
            if not self._neural_checkpoint.is_file():
                raise ChessEngineError("Neural model checkpoint was not found.")
            self._neural_model = load_model(str(self._neural_checkpoint), "cpu")

        board = self.game.board.copy()
        ranked = rank_moves(self._neural_model, board, "cpu")

        return {
            "fen": board.fen(),
            "turn": "white" if board.turn else "black",
            "recommendations": [
                {
                    "rank": i + 1,
                    "uci": move.uci(),
                    "san": board.san(move),
                    "score": round(score, 4),
                }
                for i, (move, score) in enumerate(ranked[:5])
            ],
        }
    # ------------------------------------------------------------------ evaluation
    def evaluation(self) -> dict:
        return self.engine.evaluate(self.game).to_dict()

    # ------------------------------------------------------------------ trace browsing
    def _trace(self, which: str):
        if which not in TRACE_WHICH:
            raise ChessEngineError("Unknown trace; use 'completed' or 'aborted'.")
        res = self.last_result
        if res is None or res.trace is None:
            raise ChessEngineError("No trace is available. Run a search with 'Record trace' enabled.")
        tr = getattr(res.trace, which)
        if tr is None:
            raise ChessEngineError(f"This search has no '{which}' iteration trace.")
        return tr

    @staticmethod
    def _bound_text(v: int) -> str:
        if v >= INF:
            return "+inf"
        if v <= -INF:
            return "-inf"
        return format_score(v)

    def _board_at(self, tr, nid: int, parent: bool = False) -> chess.Board:
        b = chess.Board(tr.root_fen)
        path = tr.path_to(nid)
        if parent and path:
            path = path[:-1]
        for u in path:
            b.push_uci(u)
        return b

    def trace_summary(self, params: dict) -> dict:
        tr = self._trace(params.get("which", "completed"))
        d = tr.meta()
        d["root"] = self.trace_node({"which": params.get("which", "completed"), "id": 0})
        return d

    def _node_brief(self, tr, n: dict, parent_board: chess.Board | None) -> dict:
        san = None
        if n["move"] is not None and parent_board is not None:
            san = parent_board.san(chess.Move.from_uci(n["move"]))
        white = None
        if n["score"] is not None:
            white = n["score"] if n["stm"] == "w" else -n["score"]
        return {"id": n["id"], "move": n["move"], "san": san, "ply": n["ply"], "depth": n["depth"],
                "qs": n["qs"], "stm": n["stm"], "status": n["status"], "score": n["score"],
                "score_text": None if n["score"] is None else format_score(n["score"]),
                "score_white": white, "score_white_text": None if white is None else format_score(white),
                "bound": n["bound"], "draw_kind": n["draw_kind"], "n_children": len(n["children"]),
                "n_pruned": len(n["pruned"]), "n_omitted": len(n["omitted"]),
                "n_unsearched": len(n["unsearched"]),
                "expandable": bool(n["children"] or n["pruned"] or n["omitted"] or n["unsearched"])}

    def trace_children(self, params: dict) -> dict:
        which = params.get("which", "completed")
        tr = self._trace(which)
        nid = _int(params, "id", 0, 0, len(tr.nodes) - 1)
        n = tr.nodes[nid]
        board = self._board_at(tr, nid)
        kids = [self._node_brief(tr, tr.nodes[c], board) for c in n["children"]]
        san = lambda moves: [board.san(chess.Move.from_uci(u)) for u in moves]
        return {
            "id": nid, "children": kids,
            "pruned": {"moves": san(n["pruned"]), "reason": "alpha-beta cutoff: never searched"} if n["pruned"] else None,
            "unsearched": {"moves": san(n["unsearched"]), "reason": "search stopped before these moves"} if n["unsearched"] else None,
            "omitted": [{"move": board.san(chess.Move.from_uci(o["move"])), "reason": o["reason"]} for o in n["omitted"]],
        }

    def trace_node(self, params: dict) -> dict:
        tr = self._trace(params.get("which", "completed"))
        nid = _int(params, "id", 0, 0, len(tr.nodes) - 1)
        n = tr.nodes[nid]
        parent_board = self._board_at(tr, nid, parent=True) if n["parent"] is not None else None
        board = self._board_at(tr, nid)
        d = self._node_brief(tr, n, parent_board)
        path_san, b = [], chess.Board(tr.root_fen)
        for u in tr.path_to(nid):
            mv = chess.Move.from_uci(u)
            path_san.append(b.san(mv))
            b.push(mv)
        ordered_san = []
        pb = board
        for u in n["ordered"]:
            mv = chess.Move.from_uci(u)
            ordered_san.append({"uci": u, "san": pb.san(mv)})
        searched_idx = n["n_searched"]
        d.update({
            "fen": board.fen(en_passant="legal"), "path_san": path_san, "path_uci": tr.path_to(nid),
            "alpha": self._bound_text(n["alpha"]), "beta": self._bound_text(n["beta"]),
            "ordered": ordered_san, "n_searched": searched_idx, "cutoff_index": n["cutoff_index"],
            "cutoff_move": None if n["cutoff_move"] is None else board.san(chess.Move.from_uci(n["cutoff_move"])),
            "tt": n["tt"], "stand_pat": n["stand_pat"], "in_check": n["in_check"],
            "explanation": self._explain(n, board),
            "last_move_uci": n["move"],
        })
        return d

    def _explain(self, n: dict, board: chess.Board) -> str:
        who = "White" if n["stm"] == "w" else "Black"
        st = n["status"]
        sc = "?" if n["score"] is None else format_score(n["score"])
        win = f"window [{self._bound_text(n['alpha'])}, {self._bound_text(n['beta'])}]"
        kind = "quiescence node" if n["qs"] else "search node"
        if st == "cutoff":
            tot = len(n["ordered"])
            return (f"{who} to move ({kind}, {win}). Move {n['cutoff_index'] + 1} of {tot} "
                    f"({board.san(chess.Move.from_uci(n['cutoff_move']))}) scored {sc}, at or above beta: "
                    f"a fail-high alpha-beta cutoff. The remaining {len(n['pruned'])} move(s) were pruned "
                    f"and never searched; {sc} is a LOWER bound.")
        if st == "searched":
            return f"{who} to move ({kind}, {win}). All {n['n_searched']} move(s) were searched. Score {sc} ({n['bound']})."
        if st == "qs":
            sp = n["stand_pat"]
            if n["in_check"]:
                return f"{who} is in check (quiescence, {win}); stand-pat is not allowed, so all evasions were searched. Score {sc}."
            if n["n_searched"] == 0 and n["ordered"] == []:
                return f"{who} to move (quiescence, {win}). Stand-pat evaluation {sc}; no captures/promotions to search."
            return f"{who} to move (quiescence, {win}). Stand-pat {'' if sp is None else format_score(sp)}; {n['n_searched']} capture/promotion(s) searched. Score {sc} ({n['bound']})."
        if st == "terminal":
            return f"Terminal position: {n['draw_kind']}. Score {sc} for {who}."
        if st == "draw":
            labels = {"threefold_repetition": "claimable threefold repetition (claim edge, valued 0)",
                      "fifty_move_rule": "claimable fifty-move draw (claim edge, valued 0)",
                      "twofold_heuristic": "twofold-repetition HEURISTIC (not a FIDE rule)",
                      "dead_position": "dead position (insufficient mating material)"}
            return f"Draw result: {labels.get(n['draw_kind'], n['draw_kind'])}."
        if st == "tt_cutoff":
            return f"Transposition-table score reused ({n['bound']} bound); this subtree was not searched again."
        if st == "aborted":
            return "The search was stopped while this node was open: its value is NOT final."
        return st
