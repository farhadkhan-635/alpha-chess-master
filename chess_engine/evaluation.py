
import chess


PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def knight_position_bonus(board, color):
    bonus = 0

    knights = board.pieces(chess.KNIGHT, color)

    for square in knights:
        file = chess.square_file(square) # square_file give column of piece // start from zero
        rank = chess.square_rank(square) # square_rank give row number // start from zero

        distance = abs(file - 3.5) + abs(rank - 3.5)    # measure how far is the piece from center

        bonus += 7 - distance

    return bonus


def isolated_pawn_penalty(board, color):
    penalty = 0

    # Find all pawns belonging to this player.
    pawns = board.pieces(chess.PAWN, color)

    # Get the file (column) occupied by each pawn.
    # A set avoids checking the same file multiple times.
    pawn_files = {chess.square_file(square) for square in pawns}

    # Check every file containing one or more friendly pawns.
    for file in pawn_files:

        # Check whether friendly pawns exist on neighboring files.
        left_has_pawn = (file - 1) in pawn_files
        right_has_pawn = (file + 1) in pawn_files

        # If neither neighboring file has a friendly pawn,
        # this pawn file is isolated.
        if not left_has_pawn and not right_has_pawn:
            penalty += 0.5

    return penalty


def pawn_protection_bonus(board, color):
    bonus = 0

    # Find all friendly pawns.
    pawns = board.pieces(chess.PAWN, color)

    # Check every pawn's square.
    for square in pawns:

        # Find squares attacked by friendly pawns.
        pawn_attackers = board.attackers(color, square)

        # Check whether at least one of those attackers is a pawn.
        for attacker_square in pawn_attackers:
            attacker = board.piece_at(attacker_square)

            if attacker.piece_type == chess.PAWN:
                bonus += 0.3
                break

    return bonus

def evaluate_board(board):
    score = 0

    for piece_type, value in PIECE_VALUES.items():

        white_pieces = board.pieces(piece_type, chess.WHITE)
        black_pieces = board.pieces(piece_type, chess.BLACK)

        score += len(white_pieces) * value
        score -= len(black_pieces) * value

    score += knight_position_bonus(board, chess.WHITE)
    score -= knight_position_bonus(board, chess.BLACK)

    # PART 3: Penalize isolated pawns.
    score -= isolated_pawn_penalty(board, chess.WHITE)
    score += isolated_pawn_penalty(board, chess.BLACK)

    # PART 4: Reward pawns protected by other friendly pawns.
    score += pawn_protection_bonus(board, chess.WHITE)
    score -= pawn_protection_bonus(board, chess.BLACK)

    return score

if __name__ == "__main__":
    board = chess.Board()

    print("Starting position:", evaluate_board(board))

    board.push_uci("b1c3")
    board.push_uci("a7a6")
    board.push_uci("c3d5")

    print("After developing White's knight:", evaluate_board(board))

    # Create a position with just two kings and one White pawn.
    test_board = chess.Board("8/8/8/8/3P4/8/8/4k2K w - - 0 1")

    print("Isolated pawn test:", evaluate_board(test_board))