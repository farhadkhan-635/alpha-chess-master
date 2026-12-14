
from datasets import load_dataset
import chess
import random


def main():
    dataset = load_dataset(
        "neuralcrystal/chess-positions",
        "teacher",
        split="train",
        streaming=True
    )

    print("\nINSPECTING TEACHER LABELS")
    print("=========================")

    for i, row in enumerate(dataset):
        if i >= 8:
            break

        board = chess.Board(row["fen"])

        print(f"\nPOSITION {i + 1}")
        print("FEN:", row["fen"])
        print("Side to move:", "White" if board.turn else "Black")
        print("Teacher move:", row["move"])
        print("Teacher move SAN:", board.variation_san([
            chess.Move.from_uci(row["move"])
        ]))
        print("Main CP:", row["cp"])
        print("Alternatives:", row["alts"])
        print("Candidates:", row["cands"])
        print("Bad moves:", row["bad"])
        print("Depth:", row["depth"])
        print("Candidate depth:", row["cands_depth"])


if __name__ == "__main__":
    main()
