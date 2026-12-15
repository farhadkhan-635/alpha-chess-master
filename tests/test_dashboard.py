"""Dashboard integration tests: the API layer and the real HTTP server, using the real engine."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from chess_engine import ChessEngineError, StaleResultError
from dashboard.api import DashboardApp
from dashboard.server import create_server


def wait(app, timeout=60):
    t = time.time()
    while app.is_busy():
        assert time.time() - t < timeout
        time.sleep(0.02)
    return app.analysis()


def test_new_game_and_state():
    a = DashboardApp()
    st = a.new_game({"color": "black"})
    assert st["turn"] == "white" and len(st["legal_moves"]) == 20 and st["player_color"] == "black"
    assert st["outcome"] is None and st["history"]["history_complete"]
    with pytest.raises(ChessEngineError):
        a.new_game({"color": "green"})


def test_manual_moves_update_engine_position_and_errors_are_clear():
    a = DashboardApp()
    st = a.move({"uci": "e2e4"})
    assert st["fen"].startswith("rnbqkbnr/pppppppp/8/8/4P3") and st["last_move"] == "e2e4" and st["turn"] == "black"
    with pytest.raises(ChessEngineError, match="not a legal move"):
        a.move({"uci": "e2e4"})
    assert a.undo()["ply"] == 0 and a.redo()["ply"] == 1
    assert a.game.fen == st["fen"]                         # the board IS the engine's game


def test_fen_and_pgn_loading_and_validation():
    a = DashboardApp()
    st = a.load_fen({"fen": "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"})
    assert st["history"]["history_complete"] is False and len(st["pieces"]) == 3
    with pytest.raises(ChessEngineError, match="Invalid FEN"):
        a.load_fen({"fen": "nonsense"})
    a.new_game({})
    for m in ("e2e4", "e7e5", "g1f3"):
        a.move({"uci": m})
    pgn = a.export_pgn()["pgn"]
    b = DashboardApp()
    assert b.load_pgn({"pgn": pgn})["fen"] == a.state()["fen"]
    with pytest.raises(ChessEngineError, match="illegal or unreadable"):
        b.load_pgn({"pgn": "1. e4 e5 2. Qh8 *"})


def test_analysis_returns_real_engine_data_everywhere():
    a = DashboardApp()
    a.move({"uci": "e2e4"})
    a.analyze({"depth": 3, "trace": True, "trace_max_ply": 3})
    r = wait(a)
    assert r["state"] == "done" and r["status"] == "completed" and r["completed_depth"] == 3
    assert [i["depth"] for i in r["iterations"]] == [1, 2, 3]
    assert r["pv"][0] == r["best_move"] and r["nodes"] > 0 and r["qnodes"] > 0 and r["nps"] > 0
    # evaluation breakdown is populated from the evaluator, and is consistent
    eb = r["eval_breakdown"]
    assert len(eb["terms"]) >= 10 and abs(sum(t["net_tapered"] for t in eb["terms"]) + eb["residual"] - eb["final_white"]) < 0.05
    assert eb == a.evaluation() or eb["fen"] == a.evaluation()["fen"]
    # graphs data: root moves with scores and iteration stats
    assert r["root_moves"] and all("score" in m and "bound" in m for m in r["root_moves"])
    assert all(i["total_nodes"] == i["nodes"] + i["qnodes"] for i in r["iterations"])
    # trace is real and browsable
    assert r["trace"]["completed"]["recorded_nodes"] > 20
    ch = a.trace_children({"which": "completed", "id": 0})
    assert len(ch["children"]) == len(a.state()["legal_moves"])
    node = a.trace_node({"which": "completed", "id": ch["children"][0]["id"]})
    assert node["fen"] and node["explanation"] and node["path_san"]
    assert node["alpha"] and node["beta"]
    with pytest.raises(ChessEngineError, match="aborted"):
        a.trace_node({"which": "aborted", "id": 0})


def test_trace_requires_trace_enabled_and_pruned_stubs_are_labelled():
    a = DashboardApp()
    a.analyze({"depth": 2})
    wait(a)
    with pytest.raises(ChessEngineError, match="No trace"):
        a.trace_summary({})
    a.analyze({"depth": 3, "trace": True, "trace_max_ply": 4})
    wait(a)
    saw_pruned = False
    for nid in range(0, 60):
        try:
            c = a.trace_children({"which": "completed", "id": nid})
        except ChessEngineError:
            break
        if c["pruned"]:
            saw_pruned = True
            assert "never searched" in c["pruned"]["reason"] and "cutoff" in a.trace_node({"id": nid})["explanation"]
    assert saw_pruned


def test_cancel_marks_result_partial():
    a = DashboardApp()
    a.analyze({"depth": 20})
    time.sleep(0.4)
    a.cancel()
    r = wait(a)
    assert r["status"] == "cancelled" and r["completed"] is False and r["completed_depth"] < 20


def test_apply_best_and_stale_rejection():
    a = DashboardApp()
    a.analyze({"depth": 2})
    r = wait(a)
    st = a.apply_best()
    assert st["ply"] == 1 and st["last_move"] == r["best_move"]
    with pytest.raises(StaleResultError):
        a.apply_best()                                      # position already changed
    a.analyze({"depth": 2})
    wait(a)
    a.undo()
    assert a.analysis()["stale"] is True
    with pytest.raises(StaleResultError):
        a.apply_best()


def test_invalid_analysis_parameters_and_busy_engine():
    a = DashboardApp()
    with pytest.raises(ChessEngineError, match="depth"):
        a.analyze({"depth": 0})
    with pytest.raises(ChessEngineError, match="whole number"):
        a.analyze({"depth": "abc"})
    a.analyze({"depth": 20})
    with pytest.raises(ChessEngineError, match="already analysing"):
        a.analyze({"depth": 2})
    a.cancel()
    wait(a)


def test_game_over_position_cannot_be_analysed():
    a = DashboardApp()
    a.load_fen({"fen": "R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1"})
    assert a.state()["outcome"]["status"] == "checkmate"
    with pytest.raises(ChessEngineError, match="game is over"):
        a.analyze({"depth": 2})


def test_draw_claim_exposed_through_dashboard():
    a = DashboardApp()
    for m in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        a.move({"uci": m})
    st = a.state()
    assert st["outcome"] is None and any(c["kind"] == "threefold_repetition" for c in st["claims"])
    st = a.claim_draw({"kind": "threefold_repetition"})
    assert st["outcome"]["status"] == "draw_by_claim"


# ---- real HTTP server -------------------------------------------------------------------
@pytest.fixture()
def server():
    srv, app = create_server("127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_server_serves_app_and_api(server):
    base, app = server
    code, body = call(base, "/")
    assert code == 200 and b"Alpha Chess Master" in body
    assert call(base, "/static/app.js")[0] == 200 and call(base, "/static/style.css")[0] == 200
    code, body = call(base, "/api/state")
    assert code == 200 and json.loads(body)["turn"] == "white"
    code, body = call(base, "/api/move", {"uci": "e2e4"})
    assert code == 200 and json.loads(body)["last_move"] == "e2e4"
    assert app.game.ply == 1                                  # HTTP moves hit the real Game
    code, body = call(base, "/api/move", {"uci": "e2e5"})
    assert code == 400 and "not a legal move" in json.loads(body)["error"]
    code, body = call(base, "/api/fen", {"fen": "bad"})
    assert code == 400 and json.loads(body)["type"] == "InvalidFenError"
    assert call(base, "/api/nope")[0] == 404
    assert call(base, "/static/../../README.md")[0] in (404,)
    code, body = call(base, "/api/analyze", {"depth": 2})
    assert code == 200
    for _ in range(100):
        d = json.loads(call(base, "/api/analysis")[1])
        if d["state"] == "done":
            break
        time.sleep(0.1)
    assert d["state"] == "done" and d["best_move"]
    assert json.loads(call(base, "/api/eval")[1])["terms"]
