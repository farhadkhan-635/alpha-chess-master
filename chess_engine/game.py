"""Game (mutable, owns history) and GameSnapshot (immutable analysis input)."""
from __future__ import annotations

import io
import threading
import uuid
from dataclasses import dataclass

import chess
import chess.pgn

from .errors import IllegalMoveError, InvalidFenError, InvalidPgnError, StaleResultError
from .search import draws
from .search.tt import position_key

STANDARD_START_FEN = chess.STARTING_FEN


def parse_fen(fen: str) -> chess.Board:
    """Parse and validate a FEN with understandable errors."""
    if not isinstance(fen, str) or not fen.strip():
        raise InvalidFenError("The FEN is empty.")
    try:
        board = chess.Board(fen.strip())
    except ValueError as exc:
        raise InvalidFenError(f"Invalid FEN: {exc}") from exc
    status = board.status()
    if status != chess.STATUS_VALID:
        problems = [s.name.lower().replace("_", " ") for s in chess.Status if status & s]
        raise InvalidFenError("Illegal position: " + ", ".join(problems) + ".")
    return board


@dataclass(frozen=True)
class GameSnapshot:
    """Immutable description of a position plus its known move history."""
    root_fen: str
    moves: tuple[str, ...]           # UCI moves from root_fen to the current position
    history_complete: bool           # False if only a FEN is known (earlier positions unknown)
    game_uid: str | None = None
    revision: int | None = None

    def board(self) -> chess.Board:
        """A fresh board at the current position (with a move stack)."""
        b = chess.Board(self.root_fen)
        for uci in self.moves:
            b.push_uci(uci)
        return b

    @property
    def fen(self) -> str:
        return self.board().fen(en_passant="legal")

    @staticmethod
    def from_fen(fen: str) -> "GameSnapshot":
        board = parse_fen(fen)
        return GameSnapshot(board.fen(), (), history_complete=(board.fen() == STANDARD_START_FEN))

    @staticmethod
    def from_board(board: chess.Board) -> "GameSnapshot":
        """Snapshot from a board, using its move stack as history (copy; board is not changed)."""
        root = board.root()
        moves = tuple(m.uci() for m in board.move_stack)
        return GameSnapshot(root.fen(), moves, history_complete=(root.fen() == STANDARD_START_FEN))


class Game:
    """Owns the mutable game: current board, move history, redo stack."""

    def __init__(self, board: chess.Board | None = None, history_complete: bool | None = None):
        self._lock = threading.RLock()
        self._board = board.copy() if board is not None else chess.Board()
        self._redo: list[chess.Move] = []
        root = self._board.root()
        self._history_complete = (root.fen() == STANDARD_START_FEN) if history_complete is None else history_complete
        self._claimed: draws.ClaimOption | None = None
        self.uid = uuid.uuid4().hex
        self._revision = 0

    # ---- constructors ----
    @classmethod
    def new(cls) -> "Game":
        return cls()

    @classmethod
    def from_fen(cls, fen: str) -> "Game":
        board = parse_fen(fen)
        return cls(board, history_complete=(board.fen() == STANDARD_START_FEN))

    @classmethod
    def from_board(cls, board: chess.Board) -> "Game":
        return cls(board)

    @classmethod
    def from_pgn(cls, text: str) -> "Game":
        if not isinstance(text, str) or not text.strip():
            raise InvalidPgnError("The PGN is empty.")
        try:
            pgn = chess.pgn.read_game(io.StringIO(text))
        except Exception as exc:       # python-chess may raise on malformed input
            raise InvalidPgnError(f"Could not read the PGN: {exc}") from exc
        if pgn is None:
            raise InvalidPgnError("No game found in the PGN text.")
        if pgn.errors:
            raise InvalidPgnError(f"The PGN contains an illegal or unreadable move: {pgn.errors[0]}")
        try:
            board = pgn.board()
        except ValueError as exc:
            raise InvalidPgnError(f"The PGN has an invalid starting position: {exc}") from exc
        root_fen = board.fen()
        for move in pgn.mainline_moves():
            board.push(move)
        return cls(board, history_complete=(root_fen == STANDARD_START_FEN))

    # ---- state ----
    def _bump(self) -> None:
        self._revision += 1
        self._claimed = None

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def board(self) -> chess.Board:
        """A COPY of the current board (callers cannot mutate game state through it)."""
        with self._lock:
            return self._board.copy()

    @property
    def fen(self) -> str:
        with self._lock:
            return self._board.fen(en_passant="legal")

    @property
    def moves(self) -> tuple[chess.Move, ...]:
        with self._lock:
            return tuple(self._board.move_stack)

    @property
    def ply(self) -> int:
        with self._lock:
            return len(self._board.move_stack)

    @property
    def turn(self) -> bool:
        return self._board.turn

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # ---- mutation ----
    def push(self, move: chess.Move | str) -> chess.Move:
        """Play a legal move given as Move, UCI or SAN. Clears the redo stack."""
        with self._lock:
            if self.outcome_locked() is not None:
                raise IllegalMoveError("The game is over; no more moves can be played.")
            mv = self._coerce(move)
            self._board.push(mv)
            self._redo.clear()
            self._bump()
            return mv

    def _coerce(self, move) -> chess.Move:
        b = self._board
        if isinstance(move, chess.Move):
            mv = move
        else:
            text = str(move).strip()
            try:
                mv = b.parse_uci(text)
            except ValueError:
                try:
                    mv = b.parse_san(text)
                except ValueError as exc:
                    raise IllegalMoveError(f"'{text}' is not a legal move in this position.") from exc
        if mv not in b.legal_moves:
            raise IllegalMoveError(f"{mv.uci()} is not a legal move in this position.")
        return mv

    def pop(self) -> chess.Move:
        with self._lock:
            if not self._board.move_stack:
                raise IllegalMoveError("There is no move to undo.")
            mv = self._board.pop()
            self._redo.append(mv)
            self._bump()
            return mv

    def redo(self) -> chess.Move:
        with self._lock:
            if not self._redo:
                raise IllegalMoveError("There is no move to redo.")
            mv = self._redo.pop()
            self._board.push(mv)
            self._bump()
            return mv

    # ---- analysis helpers ----
    def snapshot(self) -> GameSnapshot:
        """Atomic immutable snapshot (taken under the game lock)."""
        with self._lock:
            root = self._board.root()
            return GameSnapshot(root.fen(), tuple(m.uci() for m in self._board.move_stack),
                                self._history_complete, self.uid, self._revision)

    def apply_analysis(self, result) -> chess.Move:
        """Play the engine's best move, but only if the result is for the CURRENT position."""
        with self._lock:
            if result.game_uid != self.uid or result.revision != self._revision:
                raise StaleResultError("The position changed after this analysis was produced; "
                                       "its move was not played.")
            if not result.best_move or result.best_move_is_fallback:
                raise StaleResultError("The analysis contains no completed best move.")
            return self.push(result.best_move)

    # ---- rules ----
    def _counts(self):
        snap = GameSnapshot(self._board.root().fen(), tuple(m.uci() for m in self._board.move_stack),
                            self._history_complete)
        return draws.history_counts(snap.root_fen, snap.moves)

    def outcome_locked(self) -> dict | None:
        if self._claimed is not None:
            return {"status": draws.DRAW_BY_CLAIM, "winner": None, "claim": self._claimed.to_dict(),
                    "reason": f"Draw by claim ({self._claimed.kind.replace('_', ' ')})."}
        counts, key = self._counts()
        st = draws.position_status(self._board, counts.get(key, 1))
        if st is None:
            return None
        winner = None
        if st == draws.CHECKMATE:
            winner = "black" if self._board.turn == chess.WHITE else "white"
        reasons = {draws.CHECKMATE: "Checkmate.", draws.STALEMATE: "Stalemate - draw.",
                   draws.DEAD_POSITION: "Draw: insufficient mating material (dead position).",
                   draws.FIVEFOLD: "Draw: fivefold repetition (automatic).",
                   draws.SEVENTYFIVE: "Draw: seventy-five-move rule (automatic)."}
        return {"status": st, "winner": winner, "claim": None, "reason": reasons[st]}

    @property
    def outcome(self) -> dict | None:
        with self._lock:
            return self.outcome_locked()

    def claim_options(self) -> list[draws.ClaimOption]:
        """Draw claims the side to move could make now (never automatic draws)."""
        with self._lock:
            if self.outcome_locked() is not None:
                return []
            counts, key = self._counts()
            return draws.claim_options(self._board.copy(stack=False), counts, key)

    def claim_draw(self, kind: str) -> None:
        with self._lock:
            for opt in self.claim_options():
                if opt.kind == kind:
                    self._claimed = opt
                    self._revision += 1
                    return
            raise IllegalMoveError("No such draw claim is available in this position.")

    @property
    def history_info(self) -> dict:
        with self._lock:
            root = self._board.root().fen()
            known = len(self._board.move_stack)
            complete = self._history_complete
            return {
                "history_complete": complete, "root_fen": root, "known_plies": known,
                "note": ("Full history known from the standard starting position." if complete else
                         "Only a position (FEN) was provided: moves before it are unknown, so "
                         "repetition counts and claims are based on the known history only."),
            }

    def to_pgn(self, white: str = "?", black: str = "?", event: str = "Alpha Chess Master game") -> str:
        with self._lock:
            pgn = chess.pgn.Game.from_board(self._board)
            pgn.headers["Event"] = event
            pgn.headers["White"] = white
            pgn.headers["Black"] = black
            out = self.outcome_locked()
            if out:
                if out["status"] == draws.CHECKMATE:
                    pgn.headers["Result"] = "1-0" if out["winner"] == "white" else "0-1"
                else:
                    pgn.headers["Result"] = "1/2-1/2"
            exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
            return pgn.accept(exporter)

    def san_history(self) -> list[str]:
        with self._lock:
            b = self._board.root()
            out = []
            for m in self._board.move_stack:
                out.append(b.san(m))
                b.push(m)
            return out
