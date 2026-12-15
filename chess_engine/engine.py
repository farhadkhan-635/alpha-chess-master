"""Engine: the public analysis API. Owns config and the transposition table.

``Engine.analyze`` never mutates the caller's game or board: it works on a board
rebuilt from an immutable GameSnapshot.
"""
from __future__ import annotations

import threading
import time

import chess

from .config import EngineConfig, SearchConfig
from .errors import EngineBusyError
from .eval.evaluator import EvalBreakdown, Evaluator
from .game import Game, GameSnapshot, parse_fen
from .results import (CANCELLED, COMPLETED, LIMIT, TERMINAL, AnalysisResult, IterationResult,
                      format_score, mate_distance)
from .search import draws
from .search.core import CancelToken, Searcher
from .search.tt import TranspositionTable, position_key
from .trace import TraceBundle


def to_snapshot(source) -> GameSnapshot:
    """Accept a Game, GameSnapshot, chess.Board (copied) or FEN string."""
    if isinstance(source, GameSnapshot):
        return source
    if isinstance(source, Game):
        return source.snapshot()
    if isinstance(source, chess.Board):
        return GameSnapshot.from_board(source)
    if isinstance(source, str):
        return GameSnapshot.from_fen(source)
    raise TypeError(f"Cannot analyse an object of type {type(source).__name__}")


class SearchJob:
    """A search running in a background thread."""

    def __init__(self, engine: "Engine", snapshot: GameSnapshot, config: SearchConfig):
        self.cancel_token = CancelToken()
        self._iterations: list[IterationResult] = []
        self._lock = threading.Lock()
        self._result: AnalysisResult | None = None
        self._error: BaseException | None = None
        self.started = time.time()
        self.config = config
        self.snapshot = snapshot
        self._thread = threading.Thread(target=self._run, args=(engine,), daemon=True)
        self._thread.start()

    def _on_iteration(self, it: IterationResult) -> None:
        with self._lock:
            self._iterations.append(it)

    def _run(self, engine: "Engine") -> None:
        try:
            self._result = engine._analyze_locked(self.snapshot, self.config, self.cancel_token,
                                                   self._on_iteration)
        except BaseException as exc:      # surfaced through result()/error
            self._error = exc
        finally:
            engine._release()

    def cancel(self) -> None:
        self.cancel_token.cancel()

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    @property
    def error(self) -> BaseException | None:
        return self._error

    def progress(self) -> list[IterationResult]:
        with self._lock:
            return list(self._iterations)

    def result(self, timeout: float | None = None) -> AnalysisResult:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("search still running")
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


class Engine:
    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self.evaluator = Evaluator()
        self.tt = TranspositionTable(self.config.tt_max_entries)
        self._busy = threading.Lock()

    # ---- evaluation only ----
    def evaluate(self, source) -> EvalBreakdown:
        return self.evaluator.breakdown(to_snapshot(source).board())

    def new_game(self) -> None:
        """Forget transposition-table contents (call between unrelated games)."""
        self.tt.clear()

    # ---- analysis ----
    def analyze(self, source, config: SearchConfig | None = None, cancel: CancelToken | None = None,
                on_iteration=None, **overrides) -> AnalysisResult:
        cfg = (config or self.config.default_search).with_(**overrides) if overrides else (
            config or self.config.default_search)
        cfg.validate()
        snap = to_snapshot(source)
        if not self._busy.acquire(blocking=False):
            raise EngineBusyError("The engine is already analysing a position.")
        try:
            return self._analyze_locked(snap, cfg, cancel, on_iteration)
        finally:
            self._busy.release()

    def start(self, source, config: SearchConfig | None = None, **overrides) -> SearchJob:
        """Start a background search. Raises EngineBusyError if one is running."""
        cfg = (config or self.config.default_search).with_(**overrides) if overrides else (
            config or self.config.default_search)
        cfg.validate()
        snap = to_snapshot(source)
        if not self._busy.acquire(blocking=False):
            raise EngineBusyError("The engine is already analysing a position.")
        return SearchJob(self, snap, cfg)

    def _release(self) -> None:
        try:
            self._busy.release()
        except RuntimeError:
            pass

    # ---- implementation ----
    def _analyze_locked(self, snap: GameSnapshot, cfg: SearchConfig, cancel, on_iteration) -> AnalysisResult:
        board = snap.board()
        fen = board.fen(en_passant="legal")
        hist, key = draws.history_counts(snap.root_fen, snap.moves)
        side = "white" if board.turn == chess.WHITE else "black"
        cfg_dict = {k: v for k, v in cfg.__dict__.items()}
        breakdown = self.evaluator.breakdown(board).to_dict()
        base = dict(fen=fen, game_uid=snap.game_uid, revision=snap.revision, position_key=key,
                    side_to_move=side, requested_depth=cfg.max_depth, eval_breakdown=breakdown,
                    history_complete=snap.history_complete, config=cfg_dict)
        status = draws.position_status(board, hist.get(key, 1))
        if status is not None:
            winner = None if status != draws.CHECKMATE else ("black" if board.turn else "white")
            return AnalysisResult(
                status=TERMINAL, stop_reason=None, completed_depth=0, best_move=None, best_move_san=None,
                best_move_is_fallback=False, score=None, score_text=None, mate_in=None, pv=(), pv_san=(),
                pv_ends_with_claim=None, recommended_action=None, claim_options=(), searched_score=None,
                nodes=0, qnodes=0, cutoffs=0, first_move_cutoffs=0, seldepth=0, tt_stats=self.tt.stats(),
                time_ms=0.0, nps=0, iterations=(), root_moves=(),
                terminal={"kind": status, "winner": winner}, trace=None, **base)

        self.tt.reset_stats()
        searcher = Searcher(snap, cfg, self.evaluator, self.tt, cancel, on_iteration)
        out = searcher.run()
        its = out.iterations
        last = its[-1] if its else None
        if out.stop_reason is None:
            st = COMPLETED
        elif out.stop_reason == "cancelled":
            st = CANCELLED
        else:
            st = LIMIT
        fallback = last is None
        best = last.best_move if last else out.fallback_move
        score = last.score if last else None
        pv = last.pv if last else ()
        san_board = board.copy(stack=False)
        best_san = san_board.san(chess.Move.from_uci(best)) if best else None
        pv_san = []
        tmp = board.copy(stack=False)
        for u in pv:
            mv = chess.Move.from_uci(u)
            pv_san.append(tmp.san(mv))
            tmp.push(mv)
        # --- draw-claim handling at the root ---
        claim_opts = tuple(c.to_dict() for c in out.root_claims)
        action = {"type": "move", "move": best} if best else None
        pv_claim = None
        searched = score
        if last is not None:
            best_rm = next((r for r in last.root_moves if r.move == best), None)
            if best_rm is not None and best_rm.claim:
                action = {"type": "claim_draw", "kind": best_rm.claim, "intended_move": best}
                pv_claim = best_rm.claim
            else:
                now = [c for c in out.root_claims if c.intended_move is None]
                if now and score < 0:
                    action = {"type": "claim_draw", "kind": now[0].kind, "intended_move": None}
                    score = 0                      # value of the claim option floors the score at 0
                    pv_claim = now[0].kind
        tn = out.stats.nodes + out.stats.qnodes
        elapsed = out.elapsed_ms
        tt_stats = self.tt.stats()
        tt_stats.update({"move_used": out.stats.tt_move_used, "cutoffs": out.stats.tt_cutoffs,
                         "score_reuse_enabled": cfg.tt_score_reuse,
                         "hit_rate": (self.tt.hits / self.tt.probes) if self.tt.probes else 0.0})
        trace = None
        if cfg.trace:
            trace = TraceBundle(out.trace_completed, out.trace_aborted)
        return AnalysisResult(
            status=st, stop_reason=out.stop_reason, completed_depth=last.depth if last else 0,
            best_move=best, best_move_san=best_san, best_move_is_fallback=fallback,
            score=score, score_text=format_score(score) if score is not None else None,
            mate_in=mate_distance(score) if score is not None else None,
            pv=tuple(pv), pv_san=tuple(pv_san), pv_ends_with_claim=pv_claim,
            recommended_action=action, claim_options=claim_opts, searched_score=searched,
            nodes=out.stats.nodes, qnodes=out.stats.qnodes, cutoffs=out.stats.cutoffs,
            first_move_cutoffs=out.stats.first_move_cutoffs, seldepth=out.stats.seldepth,
            tt_stats=tt_stats, time_ms=elapsed, nps=int(tn / (elapsed / 1000.0)) if elapsed > 0 else 0,
            iterations=tuple(its), root_moves=last.root_moves if last else (),
            terminal=None, trace=trace, **base)
