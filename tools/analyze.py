"""Command-line analysis using the same engine as the dashboard.

Usage:  python -m tools.analyze [--fen "<FEN>"] [--depth 5] [--time 5]
"""
from __future__ import annotations

import argparse
import sys

import chess

from chess_engine import Engine, SearchConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--time", type=float, default=None, help="time limit in seconds")
    args = ap.parse_args(argv)
    cfg = SearchConfig(max_depth=args.depth, time_limit_ms=int(args.time * 1000) if args.time else None)

    def show(it):
        print(f"depth {it.depth:2} sel {it.seldepth:2} score {it.score:>6} nodes {it.total_nodes:>9,} "
              f"time {it.time_ms / 1000:6.2f}s pv {' '.join(it.pv)}")

    r = Engine().analyze(args.fen, cfg, on_iteration=show)
    print(f"\nstatus: {r.status}   best: {r.best_move_san}   score: {r.score_text}   PV: {' '.join(r.pv_san)}")
    if r.recommended_action and r.recommended_action["type"] == "claim_draw":
        print("recommended action: claim a draw (" + r.recommended_action["kind"] + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
