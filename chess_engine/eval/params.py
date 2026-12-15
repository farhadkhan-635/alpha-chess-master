"""Evaluation parameters (centipawns).

IMPORTANT: every positional weight below is an INITIAL, UNTESTED HYPOTHESIS.
None of them has been tuned or validated by games or datasets. They are
collected here so they can be changed in one place and ablated later.
"""
from __future__ import annotations

import chess

# Material (starting hypotheses, not tuned)
PIECE_VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}

# Game phase: non-pawn material, total 24 at the start position, clamped to [0, 24]
PHASE_WEIGHT = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
MAX_PHASE = 24

BISHOP_PAIR = (30, 50)            # (mg, eg)

# Mobility: weight per square relative to a baseline count   (mg, eg), baseline
MOBILITY_WEIGHT = {chess.KNIGHT: (4, 4), chess.BISHOP: (5, 5), chess.ROOK: (2, 4), chess.QUEEN: (1, 2)}
MOBILITY_BASELINE = {chess.KNIGHT: 4, chess.BISHOP: 6, chess.ROOK: 6, chess.QUEEN: 10}

ISOLATED_PAWN = (-10, -16)        # per pawn
DOUBLED_PAWN = (-8, -20)          # per extra pawn on a file
# passed pawn bonus by relative rank 0..7 (rank 0 = own back rank)
PASSED_PAWN_MG = (0, 2, 5, 10, 20, 35, 60, 0)
PASSED_PAWN_EG = (0, 5, 10, 20, 40, 70, 120, 0)
# blocked passed pawn: subtract this fraction (numerator/denominator) of the bonus
BLOCKED_PASSER_FRACTION = (1, 3)

ROOK_OPEN_FILE = (22, 10)
ROOK_SEMI_OPEN_FILE = (10, 6)

# King safety (middlegame only)
SHIELD_BONUS = {1: 12, 2: 6}      # nearest own pawn ahead of king on this file: distance -> bonus
KING_FILE_NO_PAWN = -10           # no own pawn ahead on a king-adjacent file, enemy pawn present
KING_FILE_OPEN = -18              # no pawns of either side on that file
KING_SAFETY_NO_QUEEN_DIVISOR = 3  # divide the king-safety score when the enemy has no queen

KING_CENTER_EG = 8                # per step closer to the centre (endgame king activity)
TEMPO = (12, 4)                   # bonus for the side to move

MOPUP_EG = {"edge": 10, "king_distance": 4, "kbn_corner": 14}
