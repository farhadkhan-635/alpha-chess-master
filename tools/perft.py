"""Perft (move-generation node counts).  Usage: python -m tools.perft [depth] [fen]"""
from __future__ import annotations

import sys
import time

import chess


def perft(board: chess.Board, depth: int) -> int:
    if depth == 0:
        return 1
    if depth == 1:
        return board.legal_moves.count()
    total = 0
    for move in list(board.legal_moves):
        board.push(move)
        try:
            total += perft(board, depth - 1)
        finally:
            board.pop()
    return total


def main(argv: list[str]) -> None:
    depth = int(argv[0]) if argv else 4
    fen = argv[1] if len(argv) > 1 else chess.STARTING_FEN
    board = chess.Board(fen)
    for d in range(1, depth + 1):
        t = time.perf_counter()
        n = perft(board, d)
        print(f"perft({d}) = {n}   ({time.perf_counter() - t:.2f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
