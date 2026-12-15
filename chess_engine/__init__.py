"""Alpha Chess Master - a classical chess engine (negamax alpha-beta + explainable evaluation)."""
from .config import EngineConfig, SearchConfig
from .engine import Engine, SearchJob
from .errors import (ChessEngineError, EngineBusyError, IllegalMoveError, InvalidFenError,
                     InvalidPgnError, StaleResultError)
from .game import Game, GameSnapshot
from .results import AnalysisResult

__all__ = ["Engine", "SearchJob", "Game", "GameSnapshot", "AnalysisResult", "SearchConfig",
           "EngineConfig", "ChessEngineError", "IllegalMoveError", "InvalidFenError",
           "InvalidPgnError", "StaleResultError", "EngineBusyError"]
__version__ = "1.0.0"
