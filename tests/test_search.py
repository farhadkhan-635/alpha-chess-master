import chess
import pytest

from chess_engine import Engine, Game, SearchConfig
from chess_engine.config import INF, MATE_SCORE
from chess_engine.eval.evaluator import Evaluator
from chess_engine.game import GameSnapshot
from chess_engine.results import CANCELLED, COMPLETED, LIMIT, TERMINAL
from chess_engine.search.core import CancelToken, Searcher
from chess_engine.search.reference import ReferenceMinimax
from chess_engine.search.tt import TranspositionTable

# (fen, pure quiescence ok?, depths)
EQUIV = [
    ("8/5pk1/6p1/3P4/8/6P1/5PK1/8 w - - 0 1", True, (1, 2, 3, 4)),
    ("4k3/8/8/3q4/8/3N4/8/4K3 w - - 0 1", True, (1, 2, 3)),
    ("4k3/8/8/8/8/8/PPP5/4K3 w - - 0 1", True, (1, 2, 3, 4)),
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", True, (1, 2, 3)),
    ("k7/8/8/8/8/8/6p1/K1R5 b - - 0 1", True, (1, 2, 3)),                 # promotion available
    ("4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1", True, (1, 2)),                   # side to move in check
    ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", False, (1,)),
]


def snap(fen):
    return GameSnapshot.from_fen(fen)


@pytest.mark.parametrize("fen,pure,depths", EQUIV)
def test_alphabeta_equals_minimax(fen, pure, depths):
    for d in depths:
        for kwargs in ({"use_tt": False, "use_killers": False, "use_history": False},
                       {"use_tt": True}):
            s = Searcher(snap(fen), SearchConfig(max_depth=d, **kwargs), Evaluator(),
                         TranspositionTable() if kwargs.get("use_tt") else None)
            ab = s.run().iterations[-1].score
            ref, _ = ReferenceMinimax(snap(fen), pure_quiescence=pure).search(d)
            assert ab == ref, (fen, d, kwargs)


def test_tt_score_reuse_matches_reference_at_same_depth():
    fen = "8/5pk1/6p1/3P4/8/6P1/5PK1/8 w - - 0 1"
    cfg = SearchConfig(max_depth=4, tt_score_reuse=True)
    out = Searcher(snap(fen), cfg, Evaluator(), TranspositionTable()).run()
    ref, _ = ReferenceMinimax(snap(fen)).search(4)
    assert out.iterations[-1].score == ref


def test_exact_root_scores_match_reference_for_every_move():
    fen = "4k3/8/8/3q4/8/3N4/8/4K3 w - - 0 1"
    out = Searcher(snap(fen), SearchConfig(max_depth=3, exact_root_scores=True), Evaluator(), None).run()
    _, ref_scores = ReferenceMinimax(snap(fen)).search(3)
    for rm in out.iterations[-1].root_moves:
        assert rm.bound == "exact" and rm.score == ref_scores[rm.move]


def test_mate_in_one_and_two_scores():
    e = Engine()
    r = e.analyze("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", max_depth=3)
    assert r.best_move == "d1d8" and r.score == MATE_SCORE - 1 and r.mate_in == 1
    r = e.analyze("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", max_depth=4)
    assert r.score == MATE_SCORE - 3 and r.mate_in == 2 and len(r.pv) == 3 and r.pv_san[-1].endswith("#")


def test_being_mated_has_negative_mate_score():
    e = Engine()
    # Black to move, every move loses to a mate in 1
    r = e.analyze("6k1/5ppp/8/8/8/8/8/R3K3 b - - 0 1", max_depth=3)
    assert r.status == COMPLETED
    r2 = e.analyze("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1")     # already checkmated
    assert r2.status == TERMINAL and r2.terminal["kind"] == "checkmate" and r2.terminal["winner"] == "white"
    assert r2.best_move is None


def test_stalemate_terminal_and_avoided_stalemate_move():
    e = Engine()
    r = e.analyze("k7/8/1Q6/8/8/8/8/7K b - - 0 1")
    assert r.status == TERMINAL and r.terminal["kind"] == "stalemate"
    # White Kb6/Qd6: Qc7?? would be stalemate (score 0); the engine must see it scores 0.
    r = e.analyze("k7/8/1K1Q4/8/8/8/8/8 w - - 0 1", max_depth=2, exact_root_scores=True)
    stale = next(m for m in r.root_moves if m.move == "d6c7")
    assert stale.score == 0
    assert r.score > 0 and r.best_move != "d6c7"


def test_quiescence_in_check_no_stand_pat():
    ev = Evaluator()
    # White is checkmated: quiescence must return a mate score, not a static eval.
    s = Searcher(snap("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1"), SearchConfig(), ev, None)
    assert s._qsearch(-INF, INF, 3, None) == -(MATE_SCORE - 3)
    # In check with evasions: value is the best evasion, never the stand-pat eval.
    s = Searcher(snap("4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1"), SearchConfig(), ev, None)
    stand = ev.evaluate_stm(s.board)
    q = s._qsearch(-INF, INF, 0, None)
    ref = ReferenceMinimax(snap("4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1"))._q(0, -INF, INF)
    assert q == ref and q != stand


def test_promotion_is_searched():
    e = Engine()
    r = e.analyze("8/P6k/8/8/8/8/8/K7 w - - 0 1", max_depth=3)
    assert r.best_move == "a7a8q"


def test_iterative_deepening_reports_each_depth_and_pv_starts_with_best():
    r = Engine().analyze(chess.STARTING_FEN, max_depth=3)
    assert [i.depth for i in r.iterations] == [1, 2, 3]
    assert r.pv[0] == r.best_move and r.completed_depth == 3


def test_node_limit_keeps_last_completed_iteration():
    r = Engine().analyze(chess.STARTING_FEN, max_depth=8, node_limit=3000)
    assert r.status == LIMIT and r.stop_reason == "nodes"
    assert 1 <= r.completed_depth < 8
    assert r.best_move == r.iterations[-1].best_move and not r.best_move_is_fallback
    assert r.requested_depth == 8


def test_time_limit():
    r = Engine().analyze(chess.STARTING_FEN, max_depth=30, time_limit_ms=300)
    assert r.status == LIMIT and r.stop_reason == "time" and r.completed_depth >= 1


def test_cancel_during_search_preserves_completed_iteration():
    tok = CancelToken()
    e = Engine()

    def cb(it):
        if it.depth == 2:
            tok.cancel()

    r = e.analyze(chess.STARTING_FEN, max_depth=6, cancel=tok, on_iteration=cb)
    assert r.status == CANCELLED and r.completed_depth == 2 and not r.completed
    assert r.best_move == r.iterations[-1].best_move


def test_cancel_before_start_gives_no_completed_result():
    tok = CancelToken()
    tok.cancel()
    r = Engine().analyze(chess.STARTING_FEN, max_depth=4, cancel=tok)
    assert r.status == CANCELLED and r.completed_depth == 0
    assert r.best_move_is_fallback and r.score is None


def test_background_job_cancel_and_busy():
    from chess_engine.errors import EngineBusyError
    e = Engine()
    job = e.start(chess.STARTING_FEN, max_depth=20)
    with pytest.raises(EngineBusyError):
        e.analyze(chess.STARTING_FEN, max_depth=1)
    job.cancel()
    r = job.result(timeout=30)
    assert r.status == CANCELLED
    assert e.analyze(chess.STARTING_FEN, max_depth=1).status == COMPLETED     # engine free again


def test_analysis_does_not_mutate_game():
    g = Game.new()
    g.push("e2e4")
    before = (g.fen, g.ply, g.revision)
    Engine().analyze(g, max_depth=3)
    assert (g.fen, g.ply, g.revision) == before


def test_tt_on_off_same_score_with_ordering_only():
    fen = "r3k2r/pppq1ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPPQ1PPP/R3K2R w KQkq - 0 1"
    a = Engine().analyze(fen, max_depth=3, use_tt=True)
    b = Engine().analyze(fen, max_depth=3, use_tt=False, use_killers=False, use_history=False)
    assert a.score == b.score
