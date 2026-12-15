"""Reproducible search benchmark.

Usage:  python -m tools.benchmark [--depth 4] [--json results.json] [--no-tt]

Runs the fixed positions below with a fresh engine per position and prints depth,
nodes, quiescence nodes, time and nodes/second plus the configuration used.
Numbers depend on your machine; nothing here measures playing strength.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time

from chess_engine import Engine, SearchConfig

POSITIONS = [
    ("start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("Italian middlegame", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("Kiwipete (tactical)", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("rook endgame", "8/5pk1/6p1/3P4/8/6P1/5PK1/3R4 w - - 0 1"),
    ("pawn endgame", "8/5pk1/6p1/3P4/8/6P1/5PK1/8 w - - 0 1"),
    ("mate in 2", "7k/8/8/8/8/8/R7/1R4K1 w - - 0 1"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--json", help="write results to this JSON file")
    ap.add_argument("--no-tt", action="store_true", help="disable the transposition table")
    ap.add_argument("--trace", action="store_true", help="record a search trace (measures tracing overhead)")
    args = ap.parse_args(argv)
    cfg = SearchConfig(max_depth=args.depth, use_tt=not args.no_tt, trace=args.trace)
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print(f"Config: {cfg}\n")
    print(f"{'position':22} {'depth':>5} {'nodes':>10} {'q-nodes':>10} {'time s':>8} {'nodes/s':>9}  best  score")
    rows, tot_n, tot_t = [], 0, 0.0
    for name, fen in POSITIONS:
        engine = Engine()
        t = time.perf_counter()
        r = engine.analyze(fen, cfg)
        dt = time.perf_counter() - t
        n = r.nodes + r.qnodes
        tot_n += n
        tot_t += dt
        print(f"{name:22} {r.completed_depth:>5} {r.nodes:>10,} {r.qnodes:>10,} {dt:>8.2f} {n / dt:>9,.0f}  {r.best_move_san}  {r.score_text}")
        rows.append({"position": name, "fen": fen, "depth": r.completed_depth, "nodes": r.nodes, "qnodes": r.qnodes,
                     "time_s": round(dt, 3), "nps": int(n / dt), "best": r.best_move_san, "score": r.score_text})
    print(f"\nTotal: {tot_n:,} nodes in {tot_t:.2f}s = {tot_n / tot_t:,.0f} nodes/s")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"python": platform.python_version(), "config": cfg.__dict__, "results": rows}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
