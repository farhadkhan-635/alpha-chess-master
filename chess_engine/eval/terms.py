"""Individual evaluation terms.

Each term takes an EvalContext and returns (w_mg, w_eg, b_mg, b_eg): the
non-negative-or-negative contribution of each side, in centipawns, from that
side's own point of view (positive = good for that side). The evaluator reports
net = white - black. All weights come from params.py and are UNTESTED hypotheses.
"""
from __future__ import annotations

import chess

from . import params as P
from .context import ADJ_FILES, PASSED_MASK, EvalContext

WHITE, BLACK = chess.WHITE, chess.BLACK
Result = tuple  # (w_mg, w_eg, b_mg, b_eg)
PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def _rel_rank(color: bool, sq: int) -> int:
    r = chess.square_rank(sq)
    return r if color == WHITE else 7 - r


def material(ctx: EvalContext) -> Result:
    out = []
    for color in (WHITE, BLACK):
        v = ctx.pawn_count[0 if color else 1] * P.PIECE_VALUE[chess.PAWN]
        for pt in PIECES:
            v += ctx.counts[(color, pt)] * P.PIECE_VALUE[pt]
        out.append(v)
    return out[0], out[0], out[1], out[1]


def bishop_pair(ctx: EvalContext) -> Result:
    w = ctx.counts[(WHITE, chess.BISHOP)] >= 2
    b = ctx.counts[(BLACK, chess.BISHOP)] >= 2
    return (P.BISHOP_PAIR[0] if w else 0, P.BISHOP_PAIR[1] if w else 0,
            P.BISHOP_PAIR[0] if b else 0, P.BISHOP_PAIR[1] if b else 0)


def mobility(ctx: EvalContext) -> Result:
    """Useful pseudo-legal destinations in a mobility area, relative to a baseline.

    Area excludes own-occupied squares (so the own king square and blocked destinations)
    and squares attacked by enemy pawns. A pinned piece is restricted to its pin ray.
    Attack influence (king safety etc.) is deliberately NOT part of this term.
    """
    board = ctx.board
    res = [0, 0, 0, 0]
    for color in (WHITE, BLACK):
        idx = 0 if color else 1
        own = board.occupied_co[color]
        enemy_pawn_att = ctx.pawn_attacks[1 - idx]
        area = ~own & ~enemy_pawn_att
        mg = eg = 0
        for pt in PIECES:
            wmg, weg = P.MOBILITY_WEIGHT[pt]
            base = P.MOBILITY_BASELINE[pt]
            for sq in chess.scan_forward(ctx.pieces[(color, pt)]):
                moves = board.attacks_mask(sq) & area
                pin = board.pin_mask(color, sq)
                if pin != chess.BB_ALL:
                    moves &= pin
                n = chess.popcount(moves) - base
                mg += wmg * n
                eg += weg * n
        res[idx * 2] = mg
        res[idx * 2 + 1] = eg
    return res[0], res[1], res[2], res[3]


def isolated_pawns(ctx: EvalContext) -> Result:
    out = []
    for i, color in enumerate((WHITE, BLACK)):
        pawns = ctx.pawns[i]
        n = 0
        for sq in chess.scan_forward(pawns):
            if not (ADJ_FILES[chess.square_file(sq)] & pawns):
                n += 1
        out += [n * P.ISOLATED_PAWN[0], n * P.ISOLATED_PAWN[1]]
    return tuple(out)


def doubled_pawns(ctx: EvalContext) -> Result:
    out = []
    for i in (0, 1):
        pawns = ctx.pawns[i]
        extra = 0
        for f in range(8):
            c = chess.popcount(pawns & chess.BB_FILES[f])
            if c > 1:
                extra += c - 1
        out += [extra * P.DOUBLED_PAWN[0], extra * P.DOUBLED_PAWN[1]]
    return tuple(out)


def _passed_pawns(ctx: EvalContext):
    """Yield (color, square, relative_rank) of every passed pawn."""
    for i, color in enumerate((WHITE, BLACK)):
        enemy = ctx.pawns[1 - i]
        for sq in chess.scan_forward(ctx.pawns[i]):
            if not (PASSED_MASK[color][sq] & enemy):
                yield color, sq, _rel_rank(color, sq)


def passed_pawns(ctx: EvalContext) -> Result:
    out = [0, 0, 0, 0]
    for color, sq, r in _passed_pawns(ctx):
        i = 0 if color else 1
        out[i * 2] += P.PASSED_PAWN_MG[r]
        out[i * 2 + 1] += P.PASSED_PAWN_EG[r]
    return out[0], out[1], out[2], out[3]


def blocked_passed_pawns(ctx: EvalContext) -> Result:
    """Reduce the passed-pawn bonus when an enemy piece stands directly in front."""
    num, den = P.BLOCKED_PASSER_FRACTION
    out = [0, 0, 0, 0]
    board = ctx.board
    for color, sq, r in _passed_pawns(ctx):
        front = sq + 8 if color == WHITE else sq - 8
        if 0 <= front < 64:
            blocker = board.piece_at(front)
            if blocker is not None and blocker.color != color:
                i = 0 if color else 1
                out[i * 2] -= P.PASSED_PAWN_MG[r] * num // den
                out[i * 2 + 1] -= P.PASSED_PAWN_EG[r] * num // den
    return out[0], out[1], out[2], out[3]


def rook_files(ctx: EvalContext) -> Result:
    out = [0, 0, 0, 0]
    for i, color in enumerate((WHITE, BLACK)):
        own, enemy = ctx.pawns[i], ctx.pawns[1 - i]
        for sq in chess.scan_forward(ctx.pieces[(color, chess.ROOK)]):
            fmask = chess.BB_FILES[chess.square_file(sq)]
            if not (own & fmask):
                if not (enemy & fmask):
                    out[i * 2] += P.ROOK_OPEN_FILE[0]
                    out[i * 2 + 1] += P.ROOK_OPEN_FILE[1]
                else:
                    out[i * 2] += P.ROOK_SEMI_OPEN_FILE[0]
                    out[i * 2 + 1] += P.ROOK_SEMI_OPEN_FILE[1]
    return out[0], out[1], out[2], out[3]


def king_safety(ctx: EvalContext) -> Result:
    """Pawn shield + file exposure on the king's file and its neighbours (middlegame only)."""
    out = [0, 0, 0, 0]
    for i, color in enumerate((WHITE, BLACK)):
        ksq = ctx.king_sq[i]
        if ksq is None:
            continue
        kf = chess.square_file(ksq)
        own, enemy = ctx.pawns[i], ctx.pawns[1 - i]
        in_front = _ahead_ranks(color, ksq)
        score = 0
        for f in range(max(0, kf - 1), min(7, kf + 1) + 1):
            fmask = chess.BB_FILES[f]
            mine = own & fmask & in_front
            if mine:
                # nearest own pawn in front of the king on this file
                sq = chess.lsb(mine) if color == WHITE else chess.msb(mine)
                dist = abs(chess.square_rank(sq) - chess.square_rank(ksq))
                score += P.SHIELD_BONUS.get(dist, 0)
            else:
                score += P.KING_FILE_NO_PAWN if (enemy & fmask) else P.KING_FILE_OPEN
        if ctx.counts[(not color, chess.QUEEN)] == 0:
            score = int(score / P.KING_SAFETY_NO_QUEEN_DIVISOR)   # truncates toward zero
        out[i * 2] = score
    return out[0], 0, out[2], 0


def _ahead_ranks(color: bool, sq: int) -> int:
    r = chess.square_rank(sq)
    m = 0
    for rr in (range(r + 1, 8) if color == WHITE else range(0, r)):
        m |= chess.BB_RANKS[rr]
    return m


def king_activity(ctx: EvalContext) -> Result:
    """Endgame reward for a centralised king (0 in the middlegame column)."""
    out = [0, 0, 0, 0]
    for i in (0, 1):
        ksq = ctx.king_sq[i]
        if ksq is None:
            continue
        f, r = chess.square_file(ksq), chess.square_rank(ksq)
        centre_dist = max(abs(2 * f - 7), abs(2 * r - 7)) // 2   # 0 (centre) .. 3 (edge)
        out[i * 2 + 1] = P.KING_CENTER_EG * (3 - centre_dist)
    return out[0], out[1], out[2], out[3]


def tempo(ctx: EvalContext) -> Result:
    if ctx.turn == WHITE:
        return P.TEMPO[0], P.TEMPO[1], 0, 0
    return 0, 0, P.TEMPO[0], P.TEMPO[1]


def _has_mating_material(ctx: EvalContext, color: bool) -> bool:
    """Genuine mating material against a bare king (KNN, KB, KN do NOT count)."""
    if ctx.counts[(color, chess.QUEEN)] or ctx.counts[(color, chess.ROOK)]:
        return True
    if ctx.pawn_count[0 if color else 1]:
        return True
    n, b = ctx.counts[(color, chess.KNIGHT)], ctx.counts[(color, chess.BISHOP)]
    if n >= 1 and b >= 1:
        return True
    if b >= 2:
        bishops = ctx.pieces[(color, chess.BISHOP)]
        return bool(bishops & chess.BB_DARK_SQUARES) and bool(bishops & chess.BB_LIGHT_SQUARES)
    return False


def mop_up(ctx: EvalContext) -> Result:
    """Drive a bare enemy king to the edge (or the right corner for KBN) and approach with the king."""
    out = [0, 0, 0, 0]
    for i, color in enumerate((WHITE, BLACK)):
        j = 1 - i
        if ctx.has_non_pawn(not color) or ctx.pawn_count[j]:
            continue                         # enemy is not a bare king
        if not _has_mating_material(ctx, color):
            continue
        sk, ek = ctx.king_sq[i], ctx.king_sq[j]
        if sk is None or ek is None:
            continue
        ef, er = chess.square_file(ek), chess.square_rank(ek)
        only_kbn = (ctx.counts[(color, chess.KNIGHT)] == 1 and ctx.counts[(color, chess.BISHOP)] == 1
                    and not ctx.counts[(color, chess.ROOK)] and not ctx.counts[(color, chess.QUEEN)]
                    and not ctx.pawn_count[i])
        if only_kbn:
            bishop_sq = chess.lsb(ctx.pieces[(color, chess.BISHOP)])
            dark = bool(chess.BB_SQUARES[bishop_sq] & chess.BB_DARK_SQUARES)
            corners = (chess.A1, chess.H8) if dark else (chess.A8, chess.H1)
            d = min(chess.square_distance(ek, c) for c in corners)
            bonus = P.MOPUP_EG["kbn_corner"] * (7 - d)
        else:
            edge_dist = min(ef, 7 - ef, er, 7 - er)
            bonus = P.MOPUP_EG["edge"] * (3 - edge_dist)
        bonus += P.MOPUP_EG["king_distance"] * (7 - chess.square_distance(sk, ek))
        out[i * 2 + 1] = max(0, bonus)
    return out[0], out[1], out[2], out[3]


# Ordered (name, description, function) registry used by the evaluator and dashboard.
TERMS = [
    ("Material", "Piece values (initial hypotheses)", material),
    ("Bishop pair", "Bonus for owning both bishops", bishop_pair),
    ("Mobility", "Useful destinations in the mobility area vs. a baseline; pinned pieces restricted to the pin ray", mobility),
    ("Isolated pawns", "Pawns with no friendly pawn on an adjacent file", isolated_pawns),
    ("Doubled pawns", "Extra pawns stacked on one file", doubled_pawns),
    ("Passed pawns", "Bonus by relative rank for pawns with no enemy pawn ahead on its or adjacent files", passed_pawns),
    ("Blocked passers", "Passed-pawn bonus reduced when an enemy piece blocks the pawn", blocked_passed_pawns),
    ("Rook files", "Rooks on open and semi-open files", rook_files),
    ("King safety", "Pawn shield and file exposure (middlegame; reduced if enemy has no queen)", king_safety),
    ("King activity", "Centralised king (endgame)", king_activity),
    ("Mop-up", "Bare-king mating help; KBN uses the bishop-colour corners", mop_up),
    ("Tempo", "Small bonus for the side to move", tempo),
]
