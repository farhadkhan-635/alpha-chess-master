
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from src.networks.move_model import ChessMoveNet


# ---------------- Configuration ----------------

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003

# Ignore tiny evaluation differences in pairwise comparisons.
MIN_SCORE_DIFFERENCE = 25

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- Dataset ----------------

class ChessDataset(Dataset):

    def __init__(self, filename):
        data = np.load(filename)

        self.boards = data["boards"]
        self.moves = data["moves"]
        self.offsets = data["offsets"]

        self.candidate_scores = data["candidate_scores"]
        self.alternative_masks = data["alternative_masks"]

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, index):
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])

        return (
            torch.from_numpy(self.boards[index]),
            torch.from_numpy(self.moves[start:end]),
            torch.from_numpy(self.candidate_scores[start:end]),
            torch.from_numpy(self.alternative_masks[start:end])
        )


# ---------------- Batch preparation ----------------

def collate_batch(batch):

    boards, moves, scores, alternatives = zip(*batch)

    batch_size = len(batch)
    max_moves = max(len(m) for m in moves)

    padded_moves = torch.zeros(
        batch_size, max_moves, 135
    )

    padded_scores = torch.zeros(
        batch_size, max_moves
    )

    padded_alternatives = torch.zeros(
        batch_size, max_moves, dtype=torch.bool
    )

    mask = torch.zeros(
        batch_size, max_moves, dtype=torch.bool
    )

    for i in range(batch_size):
        count = len(moves[i])

        padded_moves[i, :count] = moves[i]
        padded_scores[i, :count] = scores[i]
        padded_alternatives[i, :count] = alternatives[i]
        mask[i, :count] = True

    return (
        torch.stack(boards),
        padded_moves,
        mask,
        padded_scores,
        padded_alternatives
    )


# ---------------- Ranking objective ----------------

def ranking_loss(predictions, target_scores, mask):

    # Normalize evaluations and limit extreme mate-like values.
    targets = target_scores.clamp(-1000, 1000) / 1000.0

    # Regression: learn the actual evaluation scale.
    regression = F.smooth_l1_loss(
        predictions[mask],
        targets[mask]
    )

    # Pairwise comparison between candidate moves.
    score_difference = (
        target_scores.unsqueeze(2)
        - target_scores.unsqueeze(1)
    )

    prediction_difference = (
        predictions.unsqueeze(2)
        - predictions.unsqueeze(1)
    )

    valid_pairs = (
        mask.unsqueeze(2)
        & mask.unsqueeze(1)
        & (score_difference.abs() >= MIN_SCORE_DIFFERENCE)
    )

    # Only count each pair once.
    upper_triangle = torch.triu(
        torch.ones_like(valid_pairs),
        diagonal=1
    ).bool()

    valid_pairs = valid_pairs & upper_triangle

    if valid_pairs.any():

        direction = torch.sign(score_difference)

        pair_losses = F.softplus(
            -direction * prediction_difference * 5.0
        )

        pairwise = pair_losses[valid_pairs].mean()

    else:
        pairwise = regression.new_tensor(0.0)

    return regression + pairwise, regression, pairwise


# ---------------- Training and validation ----------------

def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    total_regression = 0.0
    total_pairwise = 0.0

    total_positions = 0
    alternative_hits = 0
    pair_correct = 0
    pair_total = 0

    for boards, moves, mask, target_scores, alternatives in loader:

        boards = boards.to(DEVICE)
        moves = moves.to(DEVICE)
        mask = mask.to(DEVICE)
        target_scores = target_scores.to(DEVICE)
        alternatives = alternatives.to(DEVICE)

        with torch.set_grad_enabled(training):

            predictions = model(boards, moves, mask)

            loss, regression, pairwise = ranking_loss(
                predictions,
                target_scores,
                mask
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()

        batch_size = len(boards)

        total_loss += loss.item() * batch_size
        total_regression += regression.item() * batch_size
        total_pairwise += pairwise.item() * batch_size

        # Does the model select an accepted alternative?
        best_indices = predictions.argmax(dim=1)

        hits = alternatives.gather(
            1, best_indices.unsqueeze(1)
        ).squeeze(1)

        alternative_hits += hits.sum().item()
        total_positions += batch_size

        # Pairwise ranking accuracy.
        with torch.no_grad():

            score_difference = (
                target_scores.unsqueeze(2)
                - target_scores.unsqueeze(1)
            )

            prediction_difference = (
                predictions.unsqueeze(2)
                - predictions.unsqueeze(1)
            )

            valid_pairs = (
                mask.unsqueeze(2)
                & mask.unsqueeze(1)
                & (score_difference.abs() >= MIN_SCORE_DIFFERENCE)
            )

            upper_triangle = torch.triu(
                torch.ones_like(valid_pairs),
                diagonal=1
            ).bool()

            valid_pairs = valid_pairs & upper_triangle

            correct_pairs = (
                torch.sign(prediction_difference)
                == torch.sign(score_difference)
            ) & valid_pairs

            pair_correct += correct_pairs.sum().item()
            pair_total += valid_pairs.sum().item()

    return {
        "loss": total_loss / total_positions,
        "regression": total_regression / total_positions,
        "pairwise": total_pairwise / total_positions,
        "alternative_hit": alternative_hits / total_positions,
        "pair_accuracy": (
            pair_correct / pair_total if pair_total else 0.0
        )
    }


# ---------------- Main ----------------

def main():

    print("Training device:", DEVICE)

    train_data = ChessDataset("data/processed/train.npz")
    val_data = ChessDataset("data/processed/validation.npz")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    model = ChessMoveNet().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_pair_accuracy = 0.0

    for epoch in range(EPOCHS):

        train_metrics = run_epoch(
            model, train_loader, optimizer
        )

        val_metrics = run_epoch(
            model, val_loader
        )

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}\n"
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Pair Accuracy: {train_metrics['pair_accuracy']:.2%} | "
            f"Alt Hit: {train_metrics['alternative_hit']:.2%}\n"
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Pair Accuracy: {val_metrics['pair_accuracy']:.2%} | "
            f"Alt Hit: {val_metrics['alternative_hit']:.2%}"
        )

        if val_metrics["pair_accuracy"] > best_pair_accuracy:

            best_pair_accuracy = val_metrics["pair_accuracy"]

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_pair_accuracy": best_pair_accuracy,
                "validation_alternative_hit": val_metrics["alternative_hit"]
            }, "models/ranking_best_model.pth")

            print("  Best ranking model saved!")

    print("\nTraining complete.")
    print(
        f"Best validation pairwise accuracy: "
        f"{best_pair_accuracy:.2%}"
    )


if __name__ == "__main__":
    main()
