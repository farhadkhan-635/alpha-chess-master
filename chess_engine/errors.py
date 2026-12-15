"""Exception types used by the engine, kept in one place."""
from __future__ import annotations


class ChessEngineError(Exception):
    """Base class for all user-facing engine errors."""


class IllegalMoveError(ChessEngineError):
    """A move is not legal in the current position."""


class InvalidFenError(ChessEngineError):
    """A FEN string could not be parsed or describes an illegal position."""


class InvalidPgnError(ChessEngineError):
    """A PGN text could not be parsed or contains illegal moves."""


class StaleResultError(ChessEngineError):
    """An analysis result was generated for a position that is no longer current."""


class EngineBusyError(ChessEngineError):
    """The engine is already running a search."""


class SearchStopped(Exception):
    """Internal control flow: raised inside the search to unwind it.

    ``reason`` is one of ``"cancelled"``, ``"time"`` or ``"nodes"``.
    It is deliberately NOT a ChessEngineError so it is never swallowed by
    user-facing error handling.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
