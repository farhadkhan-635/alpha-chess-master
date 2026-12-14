"""
Read-only check: are consecutive rows of the dataset consecutive positions of the same game?

Run from the project root:
    python -m src.data.check_row_order 20000
"""
import sys
import chess


def key(board):
    return board.board_fen() + ("w" if board.turn else "b") + board.castling_xfen()


def analyse(rows, limit):
    prev = None
    adjacent = breaks = total = 0
    chain = 0
    chains = []
    for i, row in enumerate(rows):
        if i >= limit:
            break
        board = chess.Board(row["fen"])
        if prev is not None:
            successors = set()
            for move in list(prev.legal_moves):
                prev.push(move)
                successors.add(key(prev))
                prev.pop()
            total += 1
            if key(board) in successors:
                adjacent += 1
                chain += 1
            else:
                breaks += 1
                chains.append(chain + 1)
                chain = 0
        prev = board
    chains.append(chain + 1)
    chains.sort()
    print("\n========== ROW ORDER CHECK ==========")
    print("Row pairs checked:", total)
    print("Next row is one move after this row:", adjacent, f"({100 * adjacent / max(total, 1):.1f}%)")
    print("Chain breaks (roughly = number of separate games):", breaks)
    print("Chain length median:", chains[len(chains) // 2], "| longest:", chains[-1])


def main():
    from datasets import load_dataset
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    split = sys.argv[2] if len(sys.argv) > 2 else "train"
    ds = load_dataset("neuralcrystal/chess-positions", "teacher", split=split, streaming=True)
    analyse(ds, limit)


if __name__ == "__main__":
    main()