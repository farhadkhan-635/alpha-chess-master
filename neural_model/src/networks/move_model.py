
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Preserves and improves spatial features from the chessboard."""

    def __init__(self, channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels)
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.layers(x))


class ChessMoveNet(nn.Module):
    """
    Scores legal candidate moves using:
    1. Current board position.
    2. Individual candidate move information.

    No minimax, MCTS, or search.
    """

    def __init__(self):
        super().__init__()

        # Extract spatial features from the 19-channel board.
        self.board_encoder = nn.Sequential(
            nn.Conv2d(19, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            ResidualBlock(64),

            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),

            ResidualBlock(96),

            nn.Flatten(),

            nn.Linear(96 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )

        # Understand the features of each candidate move.
        self.move_encoder = nn.Sequential(
            nn.Linear(135, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True)
        )

        # Combine board knowledge and candidate move knowledge.
        self.scorer = nn.Sequential(
            nn.Linear(256 + 128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(inplace=True),

            nn.Linear(64, 1)
        )

    def forward(self, boards, moves, candidate_mask=None):
        """
        boards: [batch, 19, 8, 8]
        moves:  [batch, candidates, 135]
        mask:   [batch, candidates], True for valid candidates

        Returns one score per candidate move.
        """

        batch_size, num_candidates, _ = moves.shape

        # Encode the board once per position.
        board_features = self.board_encoder(boards)

        # Encode every candidate independently.
        move_features = self.move_encoder(moves)

        # Give every candidate access to the same board features.
        board_features = board_features.unsqueeze(1).expand(
            -1, num_candidates, -1
        )

        # Combine both representations.
        combined = torch.cat(
            [board_features, move_features], dim=2
        )

        scores = self.scorer(combined).squeeze(-1)

        # Ignore padded candidates during batch training.
        if candidate_mask is not None:
            scores = scores.masked_fill(~candidate_mask, -1e9)

        return scores


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ChessMoveNet().to(device)

    # Simulate one position with 30 legal candidate moves.
    boards = torch.randn(1, 19, 8, 8).to(device)
    moves = torch.randn(1, 30, 135).to(device)

    scores = model(boards, moves)

    best_index = scores.argmax(dim=1).item()

    print("Device:", device)
    print("Model parameters:", sum(
        p.numel() for p in model.parameters()
    ))
    print("Output shape:", scores.shape)
    print("Best candidate index:", best_index)
    print("Forward pass successful!")
