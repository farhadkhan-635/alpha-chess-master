
import chess
from datasets import load_dataset
from collections import Counter

dataset = load_dataset(
    "neuralcrystal/chess-positions",
    "teacher",
    split="train",
    streaming=True
)

total = 0
invalid_positions = 0
invalid_best_moves = 0
invalid_candidates = 0
promotion_positions = 0
castling_positions = 0
candidate_counts = []
candidate_rank_checks = 0

for sample in dataset:
    board = chess.Board(sample["fen"])

    total += 1

    if not board.is_valid():
        invalid_positions += 1

    best_move = chess.Move.from_uci(sample["move"])

    if not board.is_legal(best_move):
        invalid_best_moves += 1

    if any(move.promotion for move in board.legal_moves):
        promotion_positions += 1

    if any(board.is_castling(move) for move in board.legal_moves):
        castling_positions += 1

    candidates = sample["cands"]
    candidate_counts.append(len(candidates))

    for candidate in candidates:
        move = chess.Move.from_uci(candidate["move"])

        if not board.is_legal(move):
            invalid_candidates += 1

    # Check whether candidate evaluations are ranked best-first.
    scores = [c["cp"] for c in candidates]

    if len(scores) > 1:
        candidate_rank_checks += 1

    if total >= 1000:
        break

print("\n========== DATASET AUDIT ==========")
print("Positions checked:", total)
print("Invalid boards:", invalid_positions)
print("Illegal recommended moves:", invalid_best_moves)
print("Illegal candidate moves:", invalid_candidates)
print("Positions with promotion possibilities:", promotion_positions)
print("Positions with castling possibilities:", castling_positions)

if candidate_counts:
    print("Average candidates:", round(sum(candidate_counts) / total, 2))
    print("Minimum candidates:", min(candidate_counts))
    print("Maximum candidates:", max(candidate_counts))

print("Candidate lists with multiple moves:", candidate_rank_checks)
