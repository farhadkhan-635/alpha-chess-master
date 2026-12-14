"""
Build data/processed_v3: the SAME rules as v2 (70/15/15 contiguous row blocks,
gap of 500 rows) but on ALL rows of the teacher config. Written in shard files
(20,000 positions each) so the build never holds everything in memory.

Boards and moves are stored as float16 (half the size). Every shard is checked:
if float16 changes any value by more than 0.01 the build stops.

Nothing in data/processed or data/processed_v2 is touched.

Run from the project root:
    python -m src.data.build_dataset_v3
If it cannot find the row count by itself, give it:
    python -m src.data.build_dataset_v3 700000
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.data.build_dataset_v2 import block_name
from src.data.prepare_example import prepare_example

DATASET = "neuralcrystal/chess-positions"
OUTPUT = Path("data/processed_v3")
SHARD_POSITIONS = 20_000
MAX_FP16_ERROR = 0.01


class ShardWriter:
    def __init__(self, out, name):
        self.out = out
        self.name = name
        self.records = []
        self.shards = 0
        self.positions = 0
        self.candidates = 0
        self.max_error = 0.0

    def add(self, rec):
        self.records.append(rec)
        if len(self.records) >= SHARD_POSITIONS:
            self.flush()

    def flush(self):
        if not self.records:
            return
        r = self.records
        boards = np.stack([x["board"] for x in r]).astype(np.float32)
        moves = np.concatenate([x["moves"] for x in r]).astype(np.float32)
        boards16 = boards.astype(np.float16)
        moves16 = moves.astype(np.float16)
        error = max(
            float(np.abs(boards16.astype(np.float32) - boards).max()),
            float(np.abs(moves16.astype(np.float32) - moves).max()),
        )
        self.max_error = max(self.max_error, error)
        if error > MAX_FP16_ERROR:
            sys.exit(f"STOP: float16 changes values by {error:.4f} (limit {MAX_FP16_ERROR}). "
                     "Send me this message.")
        offsets = [0]
        for x in r:
            offsets.append(offsets[-1] + len(x["moves"]))
        path = self.out / f"{self.name}_{self.shards:03d}.npz"
        np.savez(
            path,
            boards=boards16,
            moves=moves16,
            offsets=np.array(offsets, dtype=np.int64),
            targets=np.array([x["target"] for x in r], dtype=np.int64),
            candidate_scores=np.concatenate([x["scores"] for x in r]).astype(np.float32),
            alternative_masks=np.concatenate([x["alternative_mask"] for x in r]),
            fens=np.array([x["fen"] for x in r]),
            row_index=np.array([x["row"] for x in r], dtype=np.int64),
            teacher_cp=np.array([x["cp"] for x in r], dtype=np.float32),
        )
        self.positions += len(r)
        self.candidates += offsets[-1]
        print(f"saved {path.name}: {len(r)} positions | {offsets[-1]} candidates "
              f"| fp16 error {error:.5f}", flush=True)
        self.shards += 1
        self.records = []


def run_stream(rows, limit, namer, out, writers, skipped):
    rows_read = 0
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        rows_read += 1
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
        if name not in writers:
            writers[name] = ShardWriter(out, name)
        writers[name].add(ex)
        if (i + 1) % 10000 == 0:
            print(f"  processed {i + 1} rows", flush=True)
    return rows_read


def main():
    from datasets import load_dataset, load_dataset_builder

    if OUTPUT.exists() and any(OUTPUT.glob("*.npz")):
        sys.exit(f"{OUTPUT} already has files. Delete the folder or use another name.")

    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if n_train is None:
        try:
            info = load_dataset_builder(DATASET, "teacher").info
            n_train = info.splits["train"].num_examples
        except Exception:
            n_train = None
    if not n_train:
        sys.exit("Could not find the number of train rows. Run again with the number, "
                 "for example: python -m src.data.build_dataset_v3 700000")
    print("Train rows expected:", n_train, flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    writers = {}
    skipped_train = {"gap_rows": 0, "unusable_rows": 0}
    skipped_test = {"gap_rows": 0, "unusable_rows": 0}

    train = load_dataset(DATASET, "teacher", split="train", streaming=True)
    train_read = run_stream(train, n_train, lambda i: block_name(i, n_train),
                            OUTPUT, writers, skipped_train)
    for name in ("train", "validation", "holdout"):
        if name in writers:
            writers[name].flush()

    test = load_dataset(DATASET, "teacher", split="test", streaming=True)
    test_read = run_stream(test, None, lambda i: "official_test",
                           OUTPUT, writers, skipped_test)
    if "official_test" in writers:
        writers["official_test"].flush()

    counts = {n: {"positions": w.positions, "candidates": w.candidates, "shards": w.shards}
              for n, w in writers.items()}
    meta = {
        "built": time.strftime("%Y-%m-%d %H:%M"),
        "minutes": round((time.time() - start) / 60, 1),
        "dataset": DATASET + ", config teacher",
        "train_rows_expected": n_train,
        "train_rows_read": train_read,
        "test_rows_read": test_read,
        "split_rule": "same as v2: contiguous row blocks 70/15/15, gap dropped between blocks",
        "storage": "boards and moves float16 (max error checked <= 0.01); "
                   "candidate_scores raw float32; files are shards <name>_000.npz ...",
        "max_fp16_error": max(w.max_error for w in writers.values()),
        "skipped_train_stream": skipped_train,
        "skipped_test_stream": skipped_test,
        "counts": counts,
    }
    (OUTPUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("\nDone. data/processed and data/processed_v2 were not changed.")


if __name__ == "__main__":
    main()