
import numpy as np


def main():
    data = np.load("data/processed/train.npz")

    moves = data["moves"]
    offsets = data["offsets"]
    targets = data["targets"]

    duplicate_positions = 0
    total_duplicate_moves = 0
    target_collisions = 0
    examples = []

    for i in range(len(targets)):
        start = int(offsets[i])
        end = int(offsets[i + 1])

        candidates = moves[start:end]
        target = int(targets[i])

        # Check whether different candidate moves have identical encodings.
        unique, counts = np.unique(
            candidates,
            axis=0,
            return_counts=True
        )

        duplicates = int(np.sum(counts - 1))

        if duplicates:
            duplicate_positions += 1
            total_duplicate_moves += duplicates

            if len(examples) < 5:
                examples.append((i, len(candidates), duplicates))

        # Check whether the teacher's target encoding is duplicated.
        target_vector = candidates[target]

        if np.sum(np.all(candidates == target_vector, axis=1)) > 1:
            target_collisions += 1

    print("\nMOVE ENCODING AUDIT")
    print("-------------------")
    print("Total positions:", len(targets))
    print("Positions with duplicate move encodings:", duplicate_positions)
    print("Total duplicate candidate encodings:", total_duplicate_moves)
    print("Positions where target encoding collides:", target_collisions)

    if examples:
        print("\nExample affected positions:")
        for example in examples:
            print(
                "Position:", example[0],
                "| Candidates:", example[1],
                "| Duplicates:", example[2]
            )
    else:
        print("\nEvery position has unique candidate move encodings.")


if __name__ == "__main__":
    main()
