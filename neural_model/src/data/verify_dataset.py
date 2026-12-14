
import numpy as np
from pathlib import Path

folder = Path("data/processed")

for name in ["train", "validation", "holdout", "official_test"]:
    data = np.load(folder / f"{name}.npz")

    boards = data["boards"]
    moves = data["moves"]
    offsets = data["offsets"]
    targets = data["targets"]

    assert boards.shape[1:] == (19, 8, 8)
    assert moves.shape[1:] == (135,)
    assert len(offsets) == len(boards) + 1
    assert len(targets) == len(boards)
    assert offsets[-1] == len(moves)

    for i, target in enumerate(targets):
        assert 0 <= target < offsets[i + 1] - offsets[i]

    print(f"\n{name.upper()}:")
    print("Positions:", len(boards))
    print("Moves:", len(moves))
    print("Shapes:", boards.shape, moves.shape)
    print("Labels: valid")

print("\nAll dataset checks passed!")
