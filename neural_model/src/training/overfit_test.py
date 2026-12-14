
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.training.train_model import ChessDataset, collate_batch
from src.networks.move_model import ChessMoveNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAMPLE_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 100


def main():

    torch.manual_seed(42)
    np.random.seed(42)

    dataset = ChessDataset("data/processed/train.npz")

    indices = np.random.choice(
        len(dataset),
        SAMPLE_SIZE,
        replace=False
    )

    small_dataset = Subset(dataset, indices)

    loader = DataLoader(
        small_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0
    )

    model = ChessMoveNet().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0
    )

    criterion = nn.CrossEntropyLoss()

    print("Device:", DEVICE)
    print("Training on only", SAMPLE_SIZE, "positions")
    print("Testing whether the model can memorize them.\n")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        for boards, moves, mask, targets in loader:

            boards = boards.to(DEVICE)
            moves = moves.to(DEVICE)
            mask = mask.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            scores = model(boards, moves, mask)
            loss = criterion(scores, targets)

            loss.backward()
            optimizer.step()

        if epoch in [1, 5, 10, 20, 40, 60, 80, 100]:

            model.eval()

            correct = 0
            total = 0
            total_loss = 0

            with torch.no_grad():

                for boards, moves, mask, targets in loader:

                    boards = boards.to(DEVICE)
                    moves = moves.to(DEVICE)
                    mask = mask.to(DEVICE)
                    targets = targets.to(DEVICE)

                    scores = model(boards, moves, mask)

                    total_loss += criterion(
                        scores, targets
                    ).item() * len(targets)

                    correct += (
                        scores.argmax(dim=1) == targets
                    ).sum().item()

                    total += len(targets)

            print(
                f"Epoch {epoch:3d} | "
                f"Loss: {total_loss / total:.4f} | "
                f"Accuracy: {correct / total:.2%}"
            )


if __name__ == "__main__":
    main()
