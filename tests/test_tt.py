import chess

from chess_engine.config import MATE_SCORE
from chess_engine.search.tt import (EXACT, TranspositionTable, TTEntry, from_tt_score, position_key,
                                    to_tt_score)

PIN_H = "8/8/8/8/k2pP2R/8/8/4K3 b - e3 0 1"        # ep capture would expose the king on rank 4
PIN_D = "8/8/5k2/8/3pP3/2B5/8/4K3 b - e3 0 1"      # pawn pinned on a diagonal
LEGAL = "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"


def noep(fen):
    return fen.replace(" e3 ", " - ")


def test_legal_en_passant_changes_identity():
    assert chess.Board(LEGAL).has_legal_en_passant()
    assert position_key(chess.Board(LEGAL)) != position_key(chess.Board(noep(LEGAL)))


def test_pinned_en_passant_does_not_change_identity():
    for fen in (PIN_H, PIN_D):
        b = chess.Board(fen)
        assert b.ep_square is not None and not b.has_legal_en_passant()
        assert position_key(b) == position_key(chess.Board(noep(fen)))


def test_no_capturing_pawn_means_no_identity_difference():
    b = chess.Board()
    b.push_uci("e2e4")
    assert b.ep_square is not None             # python-chess records the square ...
    assert position_key(b) == position_key(chess.Board(b.fen(en_passant="legal")))   # ... but identity ignores it


def test_castling_rights_matter_but_only_real_ones():
    a = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1")
    assert position_key(a) != position_key(b)
    c = chess.Board("r3k2r/8/8/8/8/8/8/4K2R w KQkq - 0 1")       # rook missing: rights are cleaned
    d = chess.Board("r3k2r/8/8/8/8/8/8/4K2R w Kkq - 0 1")
    assert position_key(c) == position_key(d)


def test_side_to_move_matters_and_clocks_do_not():
    a = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 0 1")
    assert position_key(a) != position_key(chess.Board("4k3/8/8/8/8/8/8/4K2R b - - 0 1"))
    assert position_key(a) == position_key(chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 40 50"))


def test_transposition_gives_same_key():
    a, b = chess.Board(), chess.Board()
    for m in "g1f3 g8f6 b1c3 b8c6".split():
        a.push_uci(m)
    for m in "b1c3 b8c6 g1f3 g8f6".split():
        b.push_uci(m)
    assert position_key(a) == position_key(b)


def test_key_matches_python_chess_private_key_equivalence_classes():
    """Differential test: our key partitions positions exactly like python-chess's own key."""
    import random
    random.seed(7)
    seen = {}
    for _ in range(60):
        b = chess.Board()
        for _ply in range(random.randint(10, 70)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(random.choice(ms))
            ours, theirs = position_key(b), b._transposition_key()
            if ours in seen:
                assert seen[ours] == theirs
            seen[ours] = theirs
    assert len({v for v in seen.values()}) == len(seen)


def test_mate_score_normalization_roundtrip():
    for ply_store, ply_probe in [(3, 3), (3, 7), (10, 2)]:
        s = MATE_SCORE - 9
        stored = to_tt_score(s, ply_store)
        assert from_tt_score(stored, ply_probe) == s + ply_store - ply_probe
        s = -(MATE_SCORE - 9)
        assert from_tt_score(to_tt_score(s, ply_store), ply_probe) == s - ply_store + ply_probe
    assert from_tt_score(to_tt_score(123, 5), 9) == 123


def test_tt_move_validated_for_legality_in_search():
    """A stale/illegal stored move must be ignored, not played."""
    from chess_engine.config import SearchConfig
    from chess_engine.eval.evaluator import Evaluator
    from chess_engine.game import GameSnapshot
    from chess_engine.search.core import Searcher
    fen = "4k3/8/8/8/8/8/8/4K2R w - - 0 1"
    tt = TranspositionTable()
    snap = GameSnapshot.from_fen(fen)
    s = Searcher(snap, SearchConfig(max_depth=2), Evaluator(), tt)
    tt.store(s.root_key, TTEntry(5, chess.Move.from_uci("a1a8"), 0, EXACT, False, True))   # illegal here
    # also poison the child position keys' moves
    out = s.run()
    assert out.iterations[-1].best_move != "a1a8"


def test_table_is_bounded():
    tt = TranspositionTable(max_entries=10)
    for i in range(50):
        tt.store(bytes([i]), TTEntry(1, None, 0, EXACT, False, True))
    assert len(tt) <= 10
