"""
Read-only audit of the PROCESSED .npz files (Stage C).

Run from the project root:
    python -m src.data.audit_processed

It decodes every stored board and move back into python-chess and checks them.
It writes nothing.
"""
import sys
from pathlib import Path

import chess
import numpy as np

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed")
NAMES = ["train", "validation", "holdout", "official_test"]
PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
PROMO = {128: None, 129: chess.KNIGHT, 130: chess.BISHOP, 131: chess.ROOK, 132: chess.QUEEN}


def decode_board(enc):
    board = chess.Board(None)
    for ch in range(12):
        color = chess.WHITE if ch < 6 else chess.BLACK
        for rank, file in np.argwhere(enc[ch] > 0.5):
            board.set_piece_at(chess.square(int(file), int(rank)), chess.Piece(PIECES[ch % 6], color))
    board.turn = bool(enc[12, 0, 0] > 0)
    rights = 0
    if enc[13, 0, 0] > 0.5: rights |= chess.BB_H1
    if enc[14, 0, 0] > 0.5: rights |= chess.BB_A1
    if enc[15, 0, 0] > 0.5: rights |= chess.BB_H8
    if enc[16, 0, 0] > 0.5: rights |= chess.BB_A8
    board.castling_rights = rights
    ep = np.argwhere(enc[17] > 0.5)
    if len(ep) == 1:
        board.ep_square = chess.square(int(ep[0][1]), int(ep[0][0]))
    board.halfmove_clock = int(round(float(enc[18, 0, 0]) * 100))
    return board


def decode_move(vec):
    if vec[:64].sum() != 1 or vec[64:128].sum() != 1 or vec[128:133].sum() != 1:
        return None
    return chess.Move(int(vec[:64].argmax()), int(64 + vec[64:128].argmax()) - 64,
                      PROMO[128 + int(vec[128:133].argmax())])


def key(board):
    return board.board_fen() + ("w" if board.turn else "b") + board.castling_xfen()


def main():
    keys = {}
    boards_by_split = {}
    for name in NAMES:
        d = np.load(FOLDER / f"{name}.npz")
        boards, moves, offsets = d["boards"], d["moves"], d["offsets"]
        targets, scores, alts = d["targets"], d["candidate_scores"], d["alternative_masks"]
        n = len(boards)
        bad = dict(offsets=0, no_candidate=0, target_range=0, target_not_alt=0, bad_board=0,
                   bad_move_vector=0, illegal_move=0, duplicate_move=0, nan_inf=0, count_mismatch=0)
        if offsets[0] != 0 or offsets[-1] != len(moves) or (np.diff(offsets) < 0).any():
            bad["offsets"] += 1
        if not (np.isfinite(scores).all() and np.isfinite(boards).all() and np.isfinite(moves).all()):
            bad["nan_inf"] += 1
        covered = legal_total = 0
        decoded = []
        for i in range(n):
            s, e = int(offsets[i]), int(offsets[i + 1])
            if e <= s:
                bad["no_candidate"] += 1
                decoded.append(None)
                continue
            if not (0 <= targets[i] < e - s):
                bad["target_range"] += 1
            elif not alts[s + targets[i]]:
                bad["target_not_alt"] += 1
            board = decode_board(boards[i])
            decoded.append(board)
            if not board.is_valid():
                bad["bad_board"] += 1
                continue
            legal = set(board.legal_moves)
            seen = set()
            for j in range(s, e):
                mv = decode_move(moves[j])
                if mv is None:
                    bad["bad_move_vector"] += 1
                elif mv not in legal:
                    bad["illegal_move"] += 1
                else:
                    if mv in seen:
                        bad["duplicate_move"] += 1
                    seen.add(mv)
            covered += len(seen)
            legal_total += len(legal)
            if len(seen) != e - s:
                bad["count_mismatch"] += 1
            if (i + 1) % 20000 == 0:
                print(f"  {name}: checked {i + 1}/{n}")
        extreme = int((np.abs(scores) >= 9000).sum())
        print(f"\n===== {name.upper()} =====")
        print("Positions:", n, "| candidates:", len(moves), "| avg per position:", round(len(moves) / n, 2))
        print("Candidates cover", f"{100 * covered / max(legal_total, 1):.2f}% of legal moves")
        print("Score range:", float(scores.min()), "to", float(scores.max()),
              "| mate-tier scores:", extreme, f"({100 * extreme / len(scores):.2f}%)")
        for k, v in bad.items():
            print(f"  {k}: {v}")
        keys[name] = {key(b) for b in decoded if b is not None}
        boards_by_split[name] = decoded

    print("\n===== OVERLAP BETWEEN SPLITS (same piece layout, side to move, castling) =====")
    for other in NAMES[1:]:
        exact = len(keys[other] & keys["train"])
        succ = 0
        for b in boards_by_split[other]:
            if b is None:
                continue
            hit = False
            for mv in list(b.legal_moves):
                b.push(mv)
                if key(b) in keys["train"]:
                    hit = True
                b.pop()
                if hit:
                    break
            succ += hit
        n = len(boards_by_split[other])
        print(f"{other}: identical to a train position: {exact} ({100 * exact / n:.2f}%) | "
              f"one move before a train position: {succ} ({100 * succ / n:.2f}%)")


if __name__ == "__main__":
    main()