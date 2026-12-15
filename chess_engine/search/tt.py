"""Position identity and the transposition table.

``position_key`` is the engine's own key, built ONLY from public python-chess
attributes. It follows FIDE Article 9.2.3: same piece placement, same side to
move, same castling *rights*, and an en-passant square only if a *legal*
en-passant capture exists. (Polyglot/Zobrist hashes include an en-passant square
for pinned pawns that cannot really capture, so they are NOT used for identity.)

The table stores best moves for move ordering. Score reuse is available but is
gated behind ``SearchConfig.tt_score_reuse`` (experimental, exact-depth only).
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import chess

from ..config import MATE_BOUND

_KEY = struct.Struct("<8QBQb")

EXACT, LOWER, UPPER = "exact", "lower", "upper"


def position_key(board: chess.Board) -> bytes:
    """Exact (collision-free) 74-byte repetition/TT identity of a position."""
    ep = board.ep_square if (board.ep_square is not None and board.has_legal_en_passant()) else -1
    return _KEY.pack(
        board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
        board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
        1 if board.turn else 0, board.clean_castling_rights(), ep,
    )


def to_tt_score(score: int, ply: int) -> int:
    """Make a mate score independent of the ply where it was found."""
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def from_tt_score(score: int, ply: int) -> int:
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


class TTEntry(NamedTuple):
    depth: int
    move: chess.Move | None
    score: int            # normalized (ply-independent) score
    bound: str            # EXACT / LOWER / UPPER
    path_dependent: bool  # result depended on repetition/claim edges -> never reused as a score
    clock_safe: bool      # halfmove clock far from 100 at store time


class TranspositionTable:
    def __init__(self, max_entries: int = 300_000):
        self.max_entries = max(1, max_entries)
        self._table: dict[bytes, TTEntry] = {}
        self.probes = self.hits = self.stores = self.replaced = 0

    def clear(self) -> None:
        self._table.clear()
        self.reset_stats()

    def reset_stats(self) -> None:
        self.probes = self.hits = self.stores = self.replaced = 0

    def __len__(self) -> int:
        return len(self._table)

    def probe(self, key: bytes) -> TTEntry | None:
        self.probes += 1
        e = self._table.get(key)
        if e is not None:
            self.hits += 1
        return e

    def store(self, key: bytes, entry: TTEntry) -> None:
        old = self._table.get(key)
        if old is not None:
            # depth-preferred replacement of the same position
            if old.depth > entry.depth and old.bound == EXACT:
                return
        elif len(self._table) >= self.max_entries:
            # bounded memory: drop the oldest inserted entry (FIFO)
            self._table.pop(next(iter(self._table)))
            self.replaced += 1
        self._table[key] = entry
        self.stores += 1

    def stats(self) -> dict:
        return {"entries": len(self._table), "capacity": self.max_entries,
                "probes": self.probes, "hits": self.hits, "stores": self.stores,
                "replaced": self.replaced}
