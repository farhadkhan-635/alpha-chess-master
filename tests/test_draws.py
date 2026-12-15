import chess

from chess_engine import Engine, Game
from chess_engine.config import CLAIM_FIFTY, CLAIM_THREEFOLD, MATE_SCORE
from chess_engine.results import COMPLETED, TERMINAL
from chess_engine.search import draws

KNIGHTS = "g1f3 g8f6 f3g1 f6g8".split()


def play(g, moves):
    for m in moves:
        g.push(m)


def test_threefold_is_claimable_not_automatic():
    g = Game.new()
    play(g, KNIGHTS * 2)                       # 8 plies: start position occurs 3 times
    assert g.outcome is None                   # NOT automatic
    kinds = [(c.kind, c.intended_move) for c in g.claim_options()]
    assert (CLAIM_THREEFOLD, None) in kinds
    g.claim_draw(CLAIM_THREEFOLD)
    assert g.outcome["status"] == draws.DRAW_BY_CLAIM


def test_claim_by_intended_move():
    g = Game.new()
    play(g, KNIGHTS + KNIGHTS[:3])             # 7 plies
    opts = [(c.kind, c.intended_move) for c in g.claim_options()]
    assert (CLAIM_THREEFOLD, "f6g8") in opts and (CLAIM_THREEFOLD, None) not in opts


def test_no_claim_after_only_two_occurrences():
    g = Game.new()
    play(g, KNIGHTS)
    assert g.claim_options() == []


def test_fivefold_is_automatic():
    g = Game.new()
    play(g, KNIGHTS * 4)
    assert g.outcome["status"] == draws.FIVEFOLD


def test_fifty_move_claim_at_100_and_at_99_by_intended_move():
    b = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 100 80")
    g = Game.from_board(b)
    assert g.outcome is None and any(c.kind == CLAIM_FIFTY and c.intended_move is None for c in g.claim_options())
    g99 = Game.from_fen("4k3/8/8/8/8/8/8/4K2R w - - 99 80")
    opts = g99.claim_options()
    assert any(c.kind == CLAIM_FIFTY and c.intended_move for c in opts)
    b99 = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 99 80")
    for c in opts:
        mv = chess.Move.from_uci(c.intended_move)
        assert mv in b99.legal_moves and not b99.is_zeroing(mv)


def test_capture_or_pawn_move_at_99_does_not_enable_claim():
    # only legal moves are pawn moves / king moves; king moves are non-zeroing so claim exists,
    # but the pawn push itself must never be the claim vehicle
    g = Game.from_fen("4k3/8/8/8/8/8/P7/4K3 w - - 99 80")
    for c in g.claim_options():
        if c.kind == CLAIM_FIFTY:
            assert c.intended_move not in ("a2a3", "a2a4")


def test_seventyfive_move_rule_automatic_and_checkmate_precedence():
    g = Game.from_fen("4k3/8/8/8/8/8/8/4K2R w - - 150 100")
    assert g.outcome["status"] == draws.SEVENTYFIVE
    # mate delivered with the clock at 150: checkmate wins
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 149 120")
    b.push_uci("f7g7")
    g2 = Game.from_board(b)
    assert g2.outcome["status"] == draws.CHECKMATE and g2.outcome["winner"] == "white"


def test_insufficient_material():
    for fen, dead in [("8/8/8/8/8/8/8/K1k5 w - - 0 1", True), ("8/8/8/8/8/8/8/KBk5 w - - 0 1", True),
                      ("8/8/8/8/8/8/8/KNk5 w - - 0 1", True), ("8/8/8/8/8/8/8/KNNk4 w - - 0 1", False),
                      ("8/8/8/8/8/8/8/KB1kb3 w - - 0 1", False),        # opposite-coloured bishops
                      ("8/8/8/8/8/8/8/K1k1B1b1 w - - 0 1", True)]:       # same-coloured bishops
        out = Game.from_fen(fen).outcome
        assert (out is not None and out["status"] == draws.DEAD_POSITION) == dead, fen


def test_fen_only_marks_history_incomplete():
    g = Game.from_fen("4k3/8/8/8/8/8/8/4K2R w - - 0 1")
    assert g.history_info["history_complete"] is False
    assert "unknown" in g.history_info["note"]
    assert Game.new().history_info["history_complete"] is True
    assert Engine().analyze(g, max_depth=1).history_complete is False


# ---- search semantics -------------------------------------------------------------
def losing_shuffle_game(plies):
    """White (bare king) is lost against a queen but can shuffle; positions repeat."""
    g = Game.from_fen("k7/8/8/8/8/8/5q2/K7 w - - 0 1")
    play(g, ["a1b1", "f2f3", "b1a1", "f3f2"] * 2)
    return g


def test_root_claim_available_now_and_search_recommends_claim_when_losing():
    g = losing_shuffle_game(8)
    assert g.outcome is None and any(c.intended_move is None for c in g.claim_options())
    r = Engine().analyze(g, max_depth=3)
    assert r.score == 0 and r.recommended_action["type"] == "claim_draw"
    assert r.recommended_action["kind"] == CLAIM_THREEFOLD


def test_root_floor_when_claim_only_available_in_current_position():
    # Position claimable now (3rd occurrence); a single legal move that is NOT itself a claim edge
    # would leave the side to move losing, so the floor must apply: score == 0, action == claim now.
    g = Game.from_fen("k7/8/8/8/8/8/5q2/K7 w - - 0 1")
    play(g, ["a1b1", "f2f3", "b1a1", "f3f2"] * 2)
    from chess_engine.search.core import Searcher
    r = Engine().analyze(g, max_depth=2, exact_root_scores=True)
    assert r.score == 0 and all(m.score <= 0 for m in r.root_moves)


def test_intended_move_claim_is_a_zero_valued_edge_chosen_when_losing():
    g = Game.from_fen("k7/8/8/8/8/8/5q2/K7 b - - 0 1")
    play(g, ["f2f3", "a1b1", "f3f2", "b1a1", "f2f3", "a1b1", "f3f2"])     # white to move, 7 plies
    assert g.claim_options() and g.claim_options()[0].intended_move == "b1a1"
    r = Engine().analyze(g, max_depth=3, exact_root_scores=True)
    edge = next(m for m in r.root_moves if m.move == "b1a1")
    assert edge.claim == CLAIM_THREEFOLD and edge.score == 0
    assert r.score == 0 and r.recommended_action == {"type": "claim_draw", "kind": CLAIM_THREEFOLD,
                                                     "intended_move": "b1a1"}


def test_winning_side_does_not_claim():
    # White has a queen against a bare king: whatever repeats, the winner keeps playing.
    g = Game.from_fen("k7/8/8/8/8/8/5Q2/K7 w - - 0 1")
    r = Engine().analyze(g, max_depth=3)
    assert r.score > 0 and r.recommended_action["type"] == "move"


def test_fifty_move_edge_zero_unless_mate():
    e = Engine()
    # K+R vs K at clock 99: every non-zeroing move allows the claim -> value 0, claim recommended
    r = e.analyze("4k3/8/8/8/8/8/8/4K2R w - - 99 80", max_depth=2)
    assert r.score == 0 and r.recommended_action["type"] == "claim_draw"
    assert r.recommended_action["kind"] == CLAIM_FIFTY
    # mate in one at clock 99: checkmate takes precedence over the claim
    r = e.analyze("7k/8/6K1/8/8/8/8/R7 w - - 99 80", max_depth=2)
    assert r.best_move == "a1a8" and r.score == MATE_SCORE - 1
    assert r.recommended_action == {"type": "move", "move": "a1a8"}


def test_twofold_heuristic_is_optional_and_off_by_default():
    from chess_engine.config import SearchConfig
    assert SearchConfig().twofold_heuristic is False
