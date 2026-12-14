
import statistics
from collections import Counter

import chess
from datasets import load_dataset


SAMPLE_SIZE = 100_000


def audit(name, dataset):

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    cp_values = []
    depths = []
    legal_counts = []
    candidate_counts = []
    alternative_counts = []

    teachers = Counter()
    sources = Counter()

    missing_groups = 0
    unique_groups = set()
    invalid_boards = 0
    illegal_labels = 0

    first_candidate_example = None
    count = 0

    for row in dataset:

        count += 1

        board = chess.Board(row["fen"])

        if not board.is_valid():
            invalid_boards += 1
            continue

        legal_moves = list(board.legal_moves)
        legal_counts.append(len(legal_moves))

        try:
            move = chess.Move.from_uci(row["move"])
            if move not in legal_moves:
                illegal_labels += 1
        except ValueError:
            illegal_labels += 1

        if isinstance(row.get("cp"), (int, float)):
            cp_values.append(row["cp"])

        if isinstance(row.get("depth"), (int, float)):
            depths.append(row["depth"])

        candidates = row.get("cands")
        alternatives = row.get("alts")

        if isinstance(candidates, list):
            candidate_counts.append(len(candidates))
            if first_candidate_example is None and candidates:
                first_candidate_example = candidates[0]

        if isinstance(alternatives, list):
            alternative_counts.append(len(alternatives))

        group = row.get("group")

        if group is None or str(group).strip() in ("", "nan"):
            missing_groups += 1
        else:
            unique_groups.add(str(group))

        teachers[str(row.get("teacher"))] += 1
        sources[str(row.get("source"))] += 1

        if count >= SAMPLE_SIZE:
            break

    print("Positions:", count)
    print("Invalid boards:", invalid_boards)
    print("Illegal teacher moves:", illegal_labels)
    print("Missing groups:", missing_groups)
    print("Unique groups:", len(unique_groups))

    if legal_counts:
        print("Average legal moves:", round(statistics.mean(legal_counts), 2))

    if candidate_counts:
        print("Average dataset candidates:", round(statistics.mean(candidate_counts), 2))

    if alternative_counts:
        print("Average alternatives:", round(statistics.mean(alternative_counts), 2))

    if cp_values:
        print("Average CP:", round(statistics.mean(cp_values), 2))
        print("CP range:", min(cp_values), "to", max(cp_values))

    if depths:
        print("Average depth:", round(statistics.mean(depths), 2))

    print("Teachers:", teachers.most_common(10))
    print("Sources:", sources.most_common(10))
    print("Example candidate:", first_candidate_example)


def main():

    print("Loading chess dataset...")

    dataset = load_dataset(
        "neuralcrystal/chess-positions",
        "teacher",
        split="train",
        streaming=True
    )

    # Compare original dataset order with a shuffled sample.
    audit("FIRST 100,000 POSITIONS", dataset)

    shuffled = load_dataset(
        "neuralcrystal/chess-positions",
        "teacher",
        split="train",
        streaming=True
    ).shuffle(seed=42, buffer_size=50_000)

    audit("SHUFFLED 100,000 POSITIONS", shuffled)


if __name__ == "__main__":
    main()
