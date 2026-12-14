"""
Build a NEW processed dataset (data/processed_v2) with a game-safe split.

Why: in the old build, positions were assigned to train/validation/holdout by
hashing the FEN. The dataset is ordered by game, so neighbouring positions of
the same game landed in different splits (about 69% of validation positions
were one move before a training position).

New rule: split by contiguous blocks of rows, with a gap between blocks.
Nothing in data/processed is touched.

Run from the project root:
    python -m src.data.build_dataset_v2
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.data.prepare_example import prepare_example

OUTPUT = Path("data/processed_v2")
TRAIN_ROWS = 100_000          # same first 100,000 rows as before
TEST_ROWS = 10_000            # first 2,000 are identical to the old official test
TRAIN_FRACTION = 0.70
VALIDATION_END_FRACTION = 0.85
GAP = 500                     # rows dropped between blocks (keeps games apart)


def block_name(i, n, gap=None):
    gap = GAP if gap is None else gap
    train_end = int(n * TRAIN_FRACTION)
    val_end = int(n * VALIDATION_END_FRACTION)
    if i < train_end:
        return "train"
    if i < train_end + gap:
        return None
    if i < val_end:
        return "validation"
    if i < val_end + gap:
        return None
    return "holdout"


def save_partition(records, name, out):
    boards = np.stack([r["board"] for r in records])
    moves = np.concatenate([r["moves"] for r in records])
    scores = np.concatenate([r["scores"] for r in records])
    alts = np.concatenate([r["alternative_mask"] for r in records])
    offsets = [0]
    for r in records:
        offsets.append(offsets[-1] + len(r["moves"]))
    np.savez_compressed(
        out / f"{name}.npz",
        boards=boards,
        moves=moves,
        offsets=np.array(offsets, dtype=np.int64),
        targets=np.array([r["target"] for r in records], dtype=np.int64),
        candidate_scores=scores,
        alternative_masks=alts,
        fens=np.array([r["fen"] for r in records]),
        row_index=np.array([r["row"] for r in records], dtype=np.int64),
        teacher_cp=np.array([r["cp"] for r in records], dtype=np.float32),
    )
    print(f"{name}: {len(records)} positions | {len(moves)} candidate moves")
    return len(records), len(moves)


def prepare_rows(rows, limit, namer, skipped):
    parts = {}
    for i, row in enumerate(rows):
        if i >= limit:
            break
        name = namer(i)
        if name is None:
            skipped["gap_rows"] += 1
            continue
        try:
            ex = prepare_example(row)
        except ValueError:
            skipped["unusable_rows"] += 1
            continue
        ex.update(fen=row["fen"], row=i, cp=float(row["cp"]))
        parts.setdefault(name, []).append(ex)
        if (i + 1) % 5000 == 0:
            print(f"  processed {i + 1} rows")
    return parts


def build(train_rows, test_rows, out, limit_train=TRAIN_ROWS, limit_test=TEST_ROWS):
    out.mkdir(parents=True, exist_ok=True)
    skipped = {"gap_rows": 0, "unusable_rows": 0}
    counts = {}
    parts = prepare_rows(train_rows, limit_train, lambda i: block_name(i, limit_train), skipped)
    for name, recs in parts.items():
        counts[name] = save_partition(recs, name, out)
    test_skipped = {"gap_rows": 0, "unusable_rows": 0}
    parts = prepare_rows(test_rows, limit_test, lambda i: "official_test", test_skipped)
    for name, recs in parts.items():
        counts[name] = save_partition(recs, name, out)
    meta = {
        "built": time.strftime("%Y-%m-%d %H:%M"),
        "dataset": "neuralcrystal/chess-positions, config teacher",
        "train_rows_read": limit_train,
        "test_rows_read": limit_test,
        "split_rule": "contiguous row blocks 70/15/15 with a gap of "
                      f"{GAP} rows dropped between blocks",
        "skipped_train_stream": skipped,
        "skipped_test_stream": test_skipped,
        "counts_positions_candidates": counts,
        "score_convention": "raw cp, side-to-move point of view; mate = +-(10000 - N), N = moves to mate; "
                            "stored unchanged in candidate_scores",
        "candidate_filter": "only legal moves that have a candidate score; teacher move must be present",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("\nSaved", out / "meta.json")


def main():
    from datasets import load_dataset
    train = load_dataset("neuralcrystal/chess-positions", "teacher", split="train", streaming=True)
    test = load_dataset("neuralcrystal/chess-positions", "teacher", split="test", streaming=True)
    build(train, test, OUTPUT)
    print("\nDone. Old data in data/processed was not changed.")


if __name__ == "__main__":
    main()