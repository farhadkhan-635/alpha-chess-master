
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.networks.move_model import ChessMoveNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
CHECKPOINT_PATH = "models/ranking_best_model.pth"

EVALUATION_FILES = [
    ("HOLDOUT", "data/processed/holdout.npz"),
    ("OFFICIAL TEST", "data/processed/official_test.npz"),
]


class ChessDataset(Dataset):
    def __init__(self, filename):
        data = np.load(filename)

        required = [
            "boards",
            "moves",
            "offsets",
            "candidate_scores",
            "alternative_masks",
        ]

        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(
                f"{filename} is missing required arrays: {missing}. "
                f"Available arrays: {data.files}"
            )

        self.boards = data["boards"]
        self.moves = data["moves"]
        self.offsets = data["offsets"]
        self.scores = data["candidate_scores"]
        self.alternatives = data["alternative_masks"]

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, index):
        start = self.offsets[index]
        end = self.offsets[index + 1]

        return (
            torch.from_numpy(self.boards[index]),
            torch.from_numpy(self.moves[start:end]),
            torch.from_numpy(self.scores[start:end]),
            torch.from_numpy(self.alternatives[start:end]),
        )


def collate_batch(batch):
    boards, moves, scores, alternatives = zip(*batch)

    batch_size = len(batch)
    max_moves = max(len(m) for m in moves)

    padded_moves = torch.zeros(batch_size, max_moves, 135)
    padded_scores = torch.zeros(batch_size, max_moves)
    padded_alternatives = torch.zeros(
        batch_size, max_moves, dtype=torch.bool
    )
    mask = torch.zeros(batch_size, max_moves, dtype=torch.bool)

    for i in range(batch_size):
        count = len(moves[i])

        padded_moves[i, :count] = moves[i]
        padded_scores[i, :count] = scores[i]
        padded_alternatives[i, :count] = alternatives[i]
        mask[i, :count] = True

    return (
        torch.stack(boards),
        padded_moves,
        padded_scores,
        padded_alternatives,
        mask,
    )


def evaluate(model, filename, label):
    dataset = ChessDataset(filename)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    total_positions = 0
    correct_pairs = 0
    total_pairs = 0
    alternative_hits = 0
    total_regret = 0.0
    exact_best_score_hits = 0

    model.eval()

    with torch.no_grad():
        for boards, moves, target_scores, alternatives, mask in loader:
            boards = boards.to(DEVICE)
            moves = moves.to(DEVICE)
            mask = mask.to(DEVICE)

            predictions = model(boards, moves, mask)

            for i in range(len(boards)):
                count = int(mask[i].sum().item())

                predicted = predictions[i, :count].cpu()
                actual = target_scores[i, :count].float()
                accepted = alternatives[i, :count]

                # The model selects the candidate with the highest score.
                best_index = torch.argmax(predicted).item()

                # Alternative hit rate.
                if accepted[best_index].item():
                    alternative_hits += 1

                # Score regret: difference between the best candidate
                # score and the score of the model's selected candidate.
                best_actual_score = actual.max().item()
                selected_actual_score = actual[best_index].item()

                regret = best_actual_score - selected_actual_score
                total_regret += max(0.0, regret)

                if regret <= 0:
                    exact_best_score_hits += 1

                # Pairwise accuracy, considering only meaningful
                # Stockfish score differences (at least 25 centipawns).
                actual_diff = actual.unsqueeze(1) - actual.unsqueeze(0)
                predicted_diff = (
                    predicted.unsqueeze(1) - predicted.unsqueeze(0)
                )

                valid_pairs = actual_diff.abs() >= 25

                # Ignore diagonal and count each pair only once.
                valid_pairs = torch.triu(valid_pairs, diagonal=1)

                pair_count = valid_pairs.sum().item()

                if pair_count:
                    correct = (
                        (actual_diff * predicted_diff > 0) & valid_pairs
                    ).sum().item()

                    correct_pairs += correct
                    total_pairs += pair_count

                total_positions += 1

    print(f"\n========== {label} RESULTS ==========")
    print(f"Positions:                  {total_positions}")

    if total_pairs:
        print(
            f"Pairwise accuracy:           "
            f"{correct_pairs / total_pairs:.2%}"
        )
        print(f"Meaningful pairs evaluated:  {total_pairs}")
    else:
        print("Pairwise accuracy:           N/A")

    print(
        f"Alternative hit rate:        "
        f"{alternative_hits / total_positions:.2%}"
    )
    print(
        f"Average score regret:        "
        f"{total_regret / total_positions:.2f} cp"
    )
    print(
        f"Best-score candidate rate:   "
        f"{exact_best_score_hits / total_positions:.2%}"
    )
    print("======================================")


def main():
    print("Evaluation device:", DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = ChessMoveNet().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    print("Loaded ranking checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Saved validation pairwise accuracy:",
        f'{checkpoint["validation_pair_accuracy"]:.2%}',
    )
    print(
        "Saved validation alternative hit:",
        f'{checkpoint["validation_alternative_hit"]:.2%}',
    )

    for label, filename in EVALUATION_FILES:
        evaluate(model, filename, label)


if __name__ == "__main__":
    main()
