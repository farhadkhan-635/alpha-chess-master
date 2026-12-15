"""Draw / terminal rules (FIDE Article 9) and the search's repetition model.

Rules implemented (verified against FIDE Laws, Article 9, and python-chess 1.11.2):

* Checkmate and stalemate end the game.
* Dead position: ``Board.is_insufficient_material()`` (a conservative
  approximation of FIDE 5.2.2 - it does not detect blocked-pawn dead positions).
* Threefold repetition and the fifty-move rule are CLAIMS by the player who has
  the move, either in the current position or by declaring an intended legal move.
* Fivefold repetition and the 75-move rule are AUTOMATIC; checkmate takes
  precedence over the 75-move rule.

Search model ("claim edges"):
  A claimant who can reach a third occurrence (or clock >= 100) with a move gets
  exactly 0 for that move: claiming yields 0, and if the mover does not claim the
  opponent may. So any such move is scored 0 and not searched further. Mate
  delivered on the move takes precedence. At the ROOT, a claim that is available in
  the *current* position additionally floors the value at 0 (see engine/core).
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

from ..config import CLAIM_FIFTY, CLAIM_THREEFOLD, HEURISTIC_TWOFOLD
from .tt import position_key

CHECKMATE = "checkmate"
STALEMATE = "stalemate"
DEAD_POSITION = "dead_position"
FIVEFOLD = "fivefold_repetition"
SEVENTYFIVE = "seventyfive_move_rule"
DRAW_BY_CLAIM = "draw_by_claim"


@dataclass(frozen=True)
class ClaimOption:
    """A currently available draw claim."""
    kind: str                       # CLAIM_THREEFOLD or CLAIM_FIFTY
    intended_move: str | None       # UCI of the declared move, or None if claimable right now

    def to_dict(self) -> dict:
        return {"kind": self.kind, "intended_move": self.intended_move}


class RepetitionState:
    """Occurrence counts of positions: game history (fixed) + current search path."""

    def __init__(self, history_counts: dict[bytes, int], root_key: bytes, twofold_heuristic: bool = False):
        self.hist = history_counts
        self.root_key = root_key
        self.path: dict[bytes, int] = {}
        self.twofold = twofold_heuristic

    def count(self, key: bytes) -> int:
        return self.hist.get(key, 0) + self.path.get(key, 0)

    def push(self, key: bytes) -> None:
        self.path[key] = self.path.get(key, 0) + 1

    def pop(self, key: bytes) -> None:
        n = self.path[key] - 1
        if n:
            self.path[key] = n
        else:
            del self.path[key]

    def edge_kind(self, key: bytes) -> str | None:
        """Would moving INTO the position with this key be a repetition draw?"""
        if self.count(key) >= 2:                       # this would be the 3rd occurrence
            return CLAIM_THREEFOLD
        if self.twofold and (self.path.get(key, 0) >= 1 or key == self.root_key):
            return HEURISTIC_TWOFOLD                   # NOT a FIDE rule; opt-in heuristic
        return None


def classify_child(board: chess.Board, key: bytes, reps: RepetitionState) -> str | None:
    """Classify the position reached by the move just pushed on ``board``.

    Returns CHECKMATE, CLAIM_FIFTY, CLAIM_THREEFOLD, HEURISTIC_TWOFOLD, DEAD_POSITION or None.
    Checkmate takes precedence over the clock rules. Stalemate / mate with a low clock are
    detected by the child's own move generation.
    """
    if board.halfmove_clock >= 100:
        return CHECKMATE if board.is_checkmate() else CLAIM_FIFTY
    kind = reps.edge_kind(key)
    if kind:
        return kind
    if board.is_insufficient_material():
        return DEAD_POSITION
    return None


def history_counts(root_fen: str, moves: tuple[str, ...]) -> tuple[dict[bytes, int], bytes]:
    """Occurrence counts of every position in a known move history (incl. current)."""
    b = chess.Board(root_fen)
    counts: dict[bytes, int] = {}
    key = position_key(b)
    counts[key] = 1
    for uci in moves:
        b.push_uci(uci)
        key = position_key(b)
        counts[key] = counts.get(key, 0) + 1
    return counts, key


def position_status(board: chess.Board, current_count: int) -> str | None:
    """Terminal state of the CURRENT position (automatic results only)."""
    if board.is_checkmate():
        return CHECKMATE
    if board.is_stalemate():
        return STALEMATE
    if board.is_insufficient_material():
        return DEAD_POSITION
    if current_count >= 5:
        return FIVEFOLD
    if board.halfmove_clock >= 150:
        return SEVENTYFIVE      # legal moves exist here (mate/stalemate handled above)
    return None


def claim_options(board: chess.Board, hist: dict[bytes, int], key: bytes) -> list[ClaimOption]:
    """All draw claims available to the side to move (current position and intended moves)."""
    out: list[ClaimOption] = []
    if board.is_checkmate() or board.is_stalemate():
        return out
    if hist.get(key, 0) >= 3:
        out.append(ClaimOption(CLAIM_THREEFOLD, None))
    if board.halfmove_clock >= 100:
        out.append(ClaimOption(CLAIM_FIFTY, None))
    seen_rep = seen_fifty = False
    for move in list(board.legal_moves):
        zeroing = board.is_zeroing(move)
        board.push(move)
        try:
            if not seen_rep and hist.get(position_key(board), 0) >= 2:
                out.append(ClaimOption(CLAIM_THREEFOLD, move.uci()))
                seen_rep = True
            if (not seen_fifty and not zeroing and board.halfmove_clock == 100
                    and not board.is_checkmate()):
                out.append(ClaimOption(CLAIM_FIFTY, move.uci()))
                seen_fifty = True
        finally:
            board.pop()
    return out
