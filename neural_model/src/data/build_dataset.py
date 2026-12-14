
import hashlib
import numpy as np
from pathlib import Path
from datasets import load_dataset

from src.data.prepare_example import prepare_example


OUTPUT = Path("data/processed")
TRAIN_LIMIT = 100_000
TEST_LIMIT = 2_000


def get_split(row):
    group = row.get("group")
    key = str(group) if group is not None else row["fen"]

    value = int(
        hashlib.sha256(key.encode()).hexdigest()[:8], 16
    ) % 100

    if value < 70:
        return "train"
    elif value < 85:
        return "validation"
    return "holdout"


def save_partition(records, name):
    if not records:
        print(f"{name}: no records")
        return

    boards = np.stack([r["board"] for r in records])
    moves = np.concatenate([r["moves"] for r in records])
    candidate_scores = np.concatenate(
        [r["scores"] for r in records]
    )
    alternative_masks = np.concatenate(
        [r["alternative_mask"] for r in records]
    )

    offsets = [0]

    for r in records:
        offsets.append(offsets[-1] + len(r["moves"]))

    targets = np.array(
        [r["target"] for r in records],
        dtype=np.int64
    )

    np.savez_compressed(
        OUTPUT / f"{name}.npz",
        boards=boards,
        moves=moves,
        offsets=np.array(offsets, dtype=np.int64),
        targets=targets,
        candidate_scores=candidate_scores,
        alternative_masks=alternative_masks
    )

    print(
        f"{name}: {len(records)} positions | "
        f"{len(moves)} candidate moves"
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    partitions = {
        "train": [],
        "validation": [],
        "holdout": []
    }

    print("Processing training data...")

    dataset = load_dataset(
        "neuralcrystal/chess-positions",
        "teacher",
        split="train",
        streaming=True
    )

    for i, row in enumerate(dataset):
        if i >= TRAIN_LIMIT:
            break

        example = prepare_example(row)
        split = get_split(row)
        partitions[split].append(example)

        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1} positions")

    for name, records in partitions.items():
        save_partition(records, name)

    print("\nProcessing official test data...")

    test_data = load_dataset(
        "neuralcrystal/chess-positions",
        "teacher",
        split="test",
        streaming=True
    )

    test_records = []

    for i, row in enumerate(test_data):
        if i >= TEST_LIMIT:
            break

        test_records.append(prepare_example(row))

    save_partition(test_records, "official_test")

    print("\nDataset preparation complete!")


if __name__ == "__main__":
    main()
