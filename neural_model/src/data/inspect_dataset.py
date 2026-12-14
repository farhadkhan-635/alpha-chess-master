
import chess
from datasets import load_dataset

# Stream the teacher dataset; don't download everything.
dataset = load_dataset(
    "neuralcrystal/chess-positions",
    "teacher",
    split="train",
    streaming=True
)

sample = next(iter(dataset))

# 1. Inspect the dataset's actual structure.
print("\n========== DATASET STRUCTURE ==========")
print("Columns:", list(sample.keys()))

# 2. Decode the chess position.
board = chess.Board(sample["fen"])

print("\n========== BOARD ==========")
print(board)
print("\nSide to move:", "White" if board.turn else "Black")
print("Legal moves:", board.legal_moves.count())

# 3. Validate Stockfish's recommended move.
best_move = chess.Move.from_uci(sample["move"])

print("\n========== RECOMMENDED MOVE ==========")
print("UCI:", sample["move"])
print("Legal:", board.is_legal(best_move))

if board.is_legal(best_move):
    print("Human-readable:", board.san(best_move))

# 4. Inspect alternative moves.
print("\n========== CANDIDATE MOVES ==========")

for candidate in sample["cands"][:10]:
    move = chess.Move.from_uci(candidate["move"])

    print(
        candidate["move"],
        "| Legal:", board.is_legal(move),
        "| Evaluation:", candidate["cp"]
    )

# 5. Inspect the labels.
print("\n========== LABELS ==========")
for key in ["cp", "teacher", "depth", "cands_depth", "alts"]:
    if key in sample:
        print(f"{key}: {sample[key]}")
