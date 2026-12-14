
import numpy as np
from collections import defaultdict


def main():
    data = np.load("data/processed/train.npz")

    boards = data["boards"]
    moves = data["moves"]
    offsets = data["offsets"]
    targets = data["targets"]

    # Group identical board positions together.
    positions = defaultdict(list)

    for i, board in enumerate(boards):
        start = offsets[i]
        target_index = int(targets[i])
        target_move = moves[start + target_index]

        board_key = board.tobytes()
        move_key = target_move.tobytes()

        positions[board_key].append(move_key)

    duplicate_groups = [
        labels for labels in positions.values()
        if len(labels) > 1
    ]

    conflicting_groups = [
        labels for labels in duplicate_groups
        if len(set(labels)) > 1
    ]

    duplicate_positions = sum(
        len(group) for group in duplicate_groups
    )

    print("\nDATASET LABEL CONSISTENCY")
    print("-------------------------")
    print("Total positions:", len(boards))
    print("Unique board positions:", len(positions))
    print("Positions in duplicate groups:", duplicate_positions)
    print("Duplicate groups:", len(duplicate_groups))
    print("Groups with conflicting teacher moves:", len(conflicting_groups))

    if conflicting_groups:
        print("\nExamples of conflicting groups:")
        for group in conflicting_groups[:5]:
            print("Different target moves:", len(set(group)),
                  "| Occurrences:", len(group))

    # Check target indices are within their candidate lists.
    invalid = 0

    for i in range(len(boards)):
        candidate_count = offsets[i + 1] - offsets[i]
        if targets[i] < 0 or targets[i] >= candidate_count:
            invalid += 1

    print("\nInvalid target indices:", invalid)


if __name__ == "__main__":
    main()
