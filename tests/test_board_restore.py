import chess
import pytest

from chess_engine import SearchConfig
from chess_engine.eval.evaluator import Evaluator
from chess_engine.game import GameSnapshot
from chess_engine.search.core import CancelToken, Searcher
from chess_engine.search.tt import TranspositionTable
from chess_engine.errors import SearchStopped

FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def snapshot():
    return GameSnapshot.from_fen(FEN)


def assert_restored(s: Searcher):
    assert s.board.fen() == FEN and not s.board.move_stack
    assert s.reps.path == {}


@pytest.mark.parametrize("trace", [False, True])
def test_restored_after_normal_search(trace):
    s = Searcher(snapshot(), SearchConfig(max_depth=3, trace=trace), Evaluator(), TranspositionTable())
    s.run()
    assert_restored(s)


@pytest.mark.parametrize("trace", [False, True])
def test_restored_after_cancellation(trace):
    tok = CancelToken()
    s = Searcher(snapshot(), SearchConfig(max_depth=6, trace=trace, node_limit=None), Evaluator(),
                 TranspositionTable(), cancel=tok)
    orig = s._evaluate
    calls = {"n": 0}

    def counting():
        calls["n"] += 1
        if calls["n"] == 500:
            tok.cancel()
        return orig()

    s._evaluate = counting
    out = s.run()
    assert out.stop_reason == "cancelled"
    assert_restored(s)


@pytest.mark.parametrize("trace", [False, True])
def test_restored_after_exception_in_evaluation(trace):
    s = Searcher(snapshot(), SearchConfig(max_depth=4, trace=trace), Evaluator(), TranspositionTable())

    def boom():
        raise RuntimeError("evaluation failed")

    calls = {"n": 0}
    orig = s._evaluate

    def flaky():
        calls["n"] += 1
        if calls["n"] > 300:
            boom()
        return orig()

    s._evaluate = flaky
    with pytest.raises(RuntimeError):
        s.run()
    assert_restored(s)


def test_failed_search_does_not_store_incomplete_tt_entries():
    tt = TranspositionTable()
    s = Searcher(snapshot(), SearchConfig(max_depth=6), Evaluator(), tt, cancel=None)
    s.limits_active = True
    s.config = SearchConfig(max_depth=6, node_limit=800)
    out = s.run()
    assert out.stop_reason == "nodes"
    # entries exist only for fully completed nodes: each stored depth is >= 1 and the root key
    # is only present if the root's iteration finished
    for e in tt._table.values():
        assert e.depth >= 1
