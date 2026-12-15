import chess
import pytest

from chess_engine import Engine, SearchConfig
from chess_engine.results import CANCELLED
from chess_engine.search.core import CancelToken

FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def run(**kw):
    return Engine().analyze(FEN, max_depth=3, **kw)


def test_trace_on_off_equivalent():
    off = run(trace=False)
    on = run(trace=True, trace_max_ply=6)
    assert off.best_move == on.best_move and off.score == on.score and off.pv == on.pv
    assert (off.nodes, off.qnodes, off.cutoffs) == (on.nodes, on.qnodes, on.cutoffs)
    assert [i.score for i in off.iterations] == [i.score for i in on.iterations]
    assert off.trace is None and on.trace.completed is not None


def test_parent_child_relationships_and_legal_replay():
    tr = run(trace=True, trace_max_ply=5).trace.completed
    assert tr.nodes[0]["parent"] is None
    for n in tr.nodes[1:]:
        parent = tr.nodes[n["parent"]]
        assert n["id"] in parent["children"] and n["ply"] == parent["ply"] + 1
        assert n["move"] in parent["ordered"]
    # every recorded path is a legal move sequence from the root (nothing fabricated)
    for n in tr.nodes[::7]:
        b = chess.Board(tr.root_fen)
        for u in tr.path_to(n["id"]):
            mv = chess.Move.from_uci(u)
            assert mv in b.legal_moves
            b.push(mv)


def test_children_are_in_search_order_and_pruned_moves_have_no_nodes():
    tr = run(trace=True, trace_max_ply=5).trace.completed
    cutoffs = 0
    for n in tr.nodes:
        child_moves = [tr.nodes[c]["move"] for c in n["children"]]
        omitted = [o["move"] for o in n["omitted"]]
        ordered = n["ordered"]
        # recorded + omitted children are exactly the searched prefix, in order
        searched = [m for m in ordered[: n["n_searched"]]]
        assert sorted(child_moves + omitted) == sorted(searched), n["id"]
        assert child_moves == [m for m in searched if m in child_moves]
        if n["status"] == "cutoff":
            cutoffs += 1
            assert n["pruned"] == ordered[n["cutoff_index"] + 1:]
            assert n["n_searched"] == n["cutoff_index"] + 1
            assert not set(n["pruned"]) & set(child_moves + omitted)      # pruned = never searched
        else:
            assert n["pruned"] == []
    assert cutoffs > 0


def test_bound_labels_match_window():
    tr = run(trace=True, trace_max_ply=5).trace.completed
    for n in tr.nodes:
        if n["status"] in ("searched", "cutoff", "qs") and n["score"] is not None:
            a, b, s = n["alpha"], n["beta"], n["score"]
            expected = "lower" if s >= b else ("upper" if s <= a else "exact")
            assert n["bound"] == expected
            if n["status"] == "cutoff":
                assert n["bound"] == "lower"
        if n["status"] in ("terminal", "draw"):
            assert n["bound"] == "exact"


def test_trace_event_cap_is_reported_not_hidden():
    r = run(trace=True, trace_max_ply=8, trace_max_events=60)
    tr = r.trace.completed
    assert len(tr.nodes) <= 60 and tr.truncated
    m = tr.meta()
    assert m["complete"] is False and m["truncated_by_event_cap"] and m["omitted_children"] > 0
    reasons = {o["reason"] for n in tr.nodes for o in n["omitted"]}
    assert "trace_event_cap" in reasons
    assert r.nodes == run(trace=False).nodes          # the search itself was not affected


def test_depth_limit_and_qs_toggle_use_distinct_reasons():
    tr = run(trace=True, trace_max_ply=1, trace_quiescence=False).trace.completed
    assert all(n["ply"] <= 1 for n in tr.nodes)
    reasons = {o["reason"] for n in tr.nodes for o in n["omitted"]}
    assert "trace_depth_limit" in reasons
    tr2 = run(trace=True, trace_max_ply=6, trace_quiescence=False).trace.completed
    assert not any(n["qs"] for n in tr2.nodes)
    assert "quiescence_not_traced" in {o["reason"] for n in tr2.nodes for o in n["omitted"]}


def test_quiescence_nodes_are_flagged():
    tr = run(trace=True, trace_max_ply=7).trace.completed
    qs = [n for n in tr.nodes if n["qs"]]
    assert qs and all(n["depth"] == 0 for n in qs)
    assert any(n["stand_pat"] is not None for n in qs)


def test_cancelled_search_has_aborted_nodes_and_unsearched_moves():
    tok = CancelToken()
    e = Engine()
    seen = []

    def cb(it):
        seen.append(it.depth)
        if it.depth == 2:
            # cancel from within the next iteration after some work is done
            import threading
            threading.Timer(0.05, tok.cancel).start()

    r = e.analyze(FEN, max_depth=8, trace=True, trace_max_ply=3, cancel=tok, on_iteration=cb)
    assert r.status == CANCELLED
    assert r.trace.completed is not None and r.trace.completed.iteration_completed
    ab = r.trace.aborted
    assert ab is not None and not ab.iteration_completed and ab.meta()["complete"] is False
    assert ab.iteration_depth == r.completed_depth + 1
    assert any(n["status"] == "aborted" for n in ab.nodes)
    # every aborted node's unsearched moves were never recorded as children
    for n in ab.nodes:
        if n["unsearched"]:
            recorded = {ab.nodes[c]["move"] for c in n["children"]}
            assert not (set(n["unsearched"]) & recorded)
    # the completed trace never contains an aborted node
    assert all(n["status"] != "aborted" for n in r.trace.completed.nodes)


def test_terminal_and_draw_nodes_recorded():
    r = Engine().analyze("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", max_depth=2, trace=True)
    tr = r.trace.completed
    assert any(n["status"] == "terminal" and n["draw_kind"] == "checkmate" for n in tr.nodes)
    r = Engine().analyze("4k3/8/8/8/8/8/8/4K2R w - - 99 80", max_depth=1, trace=True)
    assert any(n["status"] == "draw" and n["draw_kind"] == "fifty_move_rule" for n in r.trace.completed.nodes)


def test_tt_cutoff_nodes_when_reuse_enabled():
    r = Engine().analyze("8/5pk1/6p1/3P4/8/6P1/5PK1/8 w - - 0 1", max_depth=5, trace=True,
                         trace_max_ply=10, trace_max_events=100000, tt_score_reuse=True)
    tr = r.trace.completed
    statuses = {n["status"] for n in tr.nodes}
    if r.tt_stats["cutoffs"] > 0:
        assert "tt_cutoff" in statuses
    for n in tr.nodes:
        if n["status"] == "tt_cutoff":
            assert n["tt"] and n["tt"].get("cutoff") is True and not n["children"]
