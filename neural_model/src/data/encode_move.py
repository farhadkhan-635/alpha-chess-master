
import chess
import numpy as np


def encode_move(board, move):
    """
    Convert one legal chess move into a 135-number vector.
    """

    if move not in board.legal_moves:
        raise ValueError(f"Illegal move: {move}")

    encoded = np.zeros(135, dtype=np.float32)

    # Starting square: indices 0–63
    encoded[move.from_square] = 1.0

    # Destination square: indices 64–127
    encoded[64 + move.to_square] = 1.0

    # Promotion: indices 128–132
    promotion_map = {
        None: 128,
        chess.KNIGHT: 129,
        chess.BISHOP: 130,
        chess.ROOK: 131,
        chess.QUEEN: 132,
    }

    encoded[promotion_map[move.promotion]] = 1.0

    # Special move indicators
    encoded[133] = float(board.is_castling(move))
    encoded[134] = float(board.is_en_passant(move))

    return encoded


if __name__ == "__main__":

    board = chess.Board()

    test_move = chess.Move.from_uci("e2e4")

    result = encode_move(board, test_move)

    print("Move:", test_move)
    print("Encoded shape:", result.shape)
    print("Total values:", len(result))
    print("Active values:", np.count_nonzero(result))
