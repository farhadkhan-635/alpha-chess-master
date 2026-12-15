import chess
import pytest

from chess_engine import (Engine, Game, GameSnapshot, IllegalMoveError, InvalidFenError,
                          InvalidPgnError, StaleResultError)


def test_new_push_pop_redo():
    g = Game.new()
    assert g.ply == 0 and g.fen.startswith("rnbqkbnr/pppppppp")
    g.push("e2e4")
    g.push("e5")                       # SAN accepted too
    assert g.ply == 2 and g.san_history() == ["e4", "e5"]
    g.pop()
    assert g.ply == 1 and g.can_redo
    assert g.redo().uci() == "e7e5"
    g.pop(); g.push("c7c5")
    assert not g.can_redo              # new move clears redo


def test_illegal_moves_have_clear_messages():
    g = Game.new()
    with pytest.raises(IllegalMoveError, match="not a legal move"):
        g.push("e2e5")
    with pytest.raises(IllegalMoveError):
        g.push("zzzz")
    with pytest.raises(IllegalMoveError, match="no move to undo"):
        g.pop()
    with pytest.raises(IllegalMoveError, match="no move to redo"):
        g.redo()


def test_board_property_is_a_copy():
    g = Game.new()
    b = g.board
    b.push_uci("e2e4")
    assert g.ply == 0


def test_invalid_fen_messages():
    for bad in ["", "not a fen", "8/8/8/8/8/8/8/8 w - - 0 1", "4k3/8/8/8/8/8/8/4K2R w - - 0 1 extra junk here"]:
        with pytest.raises(InvalidFenError):
            Game.from_fen(bad)
    with pytest.raises(InvalidFenError, match="Illegal position"):
        Game.from_fen("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1")     # side NOT to move is in check


def test_fen_roundtrip():
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    assert Game.from_fen(fen).fen == fen


def test_pgn_roundtrip_and_errors():
    g = Game.new()
    for m in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]:
        g.push(m)
    g2 = Game.from_pgn(g.to_pgn())
    assert g2.fen == g.fen and g2.ply == 6 and g2.history_info["history_complete"]
    with pytest.raises(InvalidPgnError):
        Game.from_pgn("")
    with pytest.raises(InvalidPgnError, match="illegal or unreadable"):
        Game.from_pgn("1. e4 e5 2. Ke4 *")
    with pytest.raises(InvalidPgnError):
        Game.from_pgn("   \n  ")


def test_pgn_with_fen_header_has_incomplete_history():
    pgn = '[FEN "4k3/8/8/8/8/8/8/4K2R w - - 0 1"]\n[SetUp "1"]\n\n1. Rh8+ Kd7 *'
    g = Game.from_pgn(pgn)
    assert g.ply == 2 and g.history_info["history_complete"] is False


def test_snapshot_is_immutable_and_rebuilds_board():
    g = Game.new()
    g.push("e2e4")
    s = g.snapshot()
    g.push("e7e5")
    assert s.moves == ("e2e4",) and s.board().fen() == chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").fen()
    with pytest.raises(Exception):
        s.moves = ()


def test_stale_result_rejected():
    g = Game.new()
    r = Engine().analyze(g, max_depth=2)
    g.push("e2e4")
    with pytest.raises(StaleResultError):
        g.apply_analysis(r)
    g.pop()
    with pytest.raises(StaleResultError):        # even returning to the same position: revision changed
        g.apply_analysis(r)
    r2 = Engine().analyze(g, max_depth=2)
    mv = g.apply_analysis(r2)
    assert mv.uci() == r2.best_move


def test_game_over_blocks_moves_and_checkmate_outcome():
    g = Game.new()
    for m in ["f3", "e5", "g4", "Qh4#"]:
        g.push(m)
    assert g.outcome["status"] == "checkmate" and g.outcome["winner"] == "black"
    with pytest.raises(IllegalMoveError, match="game is over"):
        g.push("a3")


def test_result_is_frozen_and_serialisable():
    import json
    r = Engine().analyze(chess.STARTING_FEN, max_depth=2)
    with pytest.raises(Exception):
        r.best_move = "a2a3"
    json.dumps(r.to_dict())


def test_analysis_accepts_all_source_types_without_mutating_board():
    b = chess.Board()
    b.push_uci("e2e4")
    before = (b.fen(), list(b.move_stack))
    e = Engine()
    for src in (b, b.fen(), GameSnapshot.from_board(b), Game.from_board(b)):
        assert e.analyze(src, max_depth=2).fen == b.fen(en_passant="legal")
    assert (b.fen(), list(b.move_stack)) == before
