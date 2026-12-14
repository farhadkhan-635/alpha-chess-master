
import chess
import chess.pgn

# Open a PGN chess game file
with open("data/raw/sample.pgn", "r") as pgn_file:
    game = chess.pgn.read_game(pgn_file)

# Check whether a game was found
if game is None:
    print("No game found!")
else:
    print("Game loaded successfully!")
    print("White:", game.headers["White"])
    print("Black:", game.headers["Black"])

    # Create a board from the starting position
    board = game.board()

    print("\nStarting position:")
    print(board)

    # Replay the first 5 moves
    print("\nAfter each move:")

    for move in list(game.mainline_moves())[:5]:
        board.push(move)
        print("\nMove:", board.peek())
        print(board)
