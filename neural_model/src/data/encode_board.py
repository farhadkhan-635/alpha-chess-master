
import chess
import numpy as np


# Each piece type gets its own channel.
PIECE_CHANNELS = {
    (chess.WHITE, chess.PAWN): 0,
    (chess.WHITE, chess.KNIGHT): 1,
    (chess.WHITE, chess.BISHOP): 2,
    (chess.WHITE, chess.ROOK): 3,
    (chess.WHITE, chess.QUEEN): 4,
    (chess.WHITE, chess.KING): 5,

    (chess.BLACK, chess.PAWN): 6,
    (chess.BLACK, chess.KNIGHT): 7,
    (chess.BLACK, chess.BISHOP): 8,
    (chess.BLACK, chess.ROOK): 9,
    (chess.BLACK, chess.QUEEN): 10,
    (chess.BLACK, chess.KING): 11,
}


def encode_board(fen):
    """
    Convert a FEN position into a numerical tensor.

    Output shape: (19, 8, 8)
    """

    board = chess.Board(fen)

    if not board.is_valid():
        raise ValueError(f"Invalid chess position: {fen}")

    # Create 19 empty 8x8 channels.
    encoded = np.zeros((19, 8, 8), dtype=np.float32)

    # Channels 0-11: piece locations.
    for square, piece in board.piece_map().items():

        channel = PIECE_CHANNELS[
            (piece.color, piece.piece_type)
        ]

        rank = chess.square_rank(square)
        file = chess.square_file(square)

        encoded[channel, rank, file] = 1.0

    # Channel 12: whose turn is it?
    # White = 1, Black = -1.
    encoded[12, :, :] = 1.0 if board.turn else -1.0

    # Channels 13-16: castling rights.
    castling_rights = [
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ]

    for i, has_right in enumerate(castling_rights):
        if has_right:
            encoded[13 + i, :, :] = 1.0

    # Channel 17: en passant target square.
    if board.ep_square is not None:
        rank = chess.square_rank(board.ep_square)
        file = chess.square_file(board.ep_square)

        encoded[17, rank, file] = 1.0

    # Channel 18: halfmove clock, normalized.
    encoded[18, :, :] = min(board.halfmove_clock, 100) / 100.0

    return encoded



if __name__ == "__main__":

    test_positions = {
        "Opening": chess.STARTING_FEN,

        "Middlegame": (
            "r1bq1rk1/pp3ppp/2n1pn2/2pp4/"
            "3P4/2P1PN2/PP1NBPPP/R1BQ1RK1 w - - 0 9"
        ),

        "Endgame": (
            "8/8/8/3k4/8/4K3/4P3/8 w - - 0 1"
        ),
    }

    for name, fen in test_positions.items():

        encoded = encode_board(fen)
        board = chess.Board(fen)

        print(f"\n{name}")
        print("Pieces:", len(board.piece_map()))
        print("Encoded shape:", encoded.shape)
        print("Total values:", encoded.size)

