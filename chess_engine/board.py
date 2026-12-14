import chess

def create_board():
    board = chess.Board()
    return board


def display_board(board):
    print(board)


if __name__ == "__main__":
    board = create_board()

    print("Starting position:")
    display_board(board)

    print("\nWhite's legal moves:")
    print(list(board.legal_moves))

    board.push_uci("e2e4")

    print("\nPosition after White plays e2e4:")
    display_board(board)

    print("\nBlack's legal moves:")
    print(list(board.legal_moves))
