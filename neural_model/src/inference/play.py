"""
Play with the trained ranking model. No search: every legal move is scored
by the network and the highest score is played.

Score one position:
    python -m src.inference.play --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

Play games against a random-move opponent (model plays both colours in turn):
    python -m src.inference.play --games 20
"""
import argparse
import random
import time
from pathlib import Path

import chess
import numpy as np
import torch

from src.data.encode_board import encode_board
from src.data.encode_move import encode_move
from src.networks.move_model import ChessMoveNet

MAX_PLIES = 300  # a game longer than this is counted as unfinished


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = ChessMoveNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def rank_moves(model, board, device):
    """Return [(move, score), ...] for ALL legal moves, best first.
    Returns an empty list if there are no legal moves (checkmate/stalemate)."""
    legal = list(board.legal_moves)
    if not legal:
        return []
    board_tensor = torch.from_numpy(encode_board(board.fen())).unsqueeze(0).to(device)
    move_tensor = torch.from_numpy(
        np.stack([encode_move(board, m) for m in legal])
    ).unsqueeze(0).to(device)
    scores = model(board_tensor, move_tensor).squeeze(0).cpu().numpy()
    return sorted(zip(legal, scores.tolist()), key=lambda pair: -pair[1])


def best_move(model, board, device):
    ranked = rank_moves(model, board, device)
    if not ranked:
        return None
    move = ranked[0][0]
    if move not in board.legal_moves:  # should never happen
        raise RuntimeError(f"Model chose an illegal move: {move}")
    return move


def describe_end(board):
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    return "game over"


def show_position(model, fen, device, top):
    try:
        board = chess.Board(fen)
        ranked = rank_moves(model, board, device)
    except ValueError as error:
        print("Invalid position:", error)
        return
    print(board)
    print("FEN:", board.fen())
    if not ranked:
        print("\nNo legal moves:", describe_end(board))
        return
    print(f"\n{len(ranked)} legal moves. Best move: {board.san(ranked[0][0])} ({ranked[0][0].uci()})")
    print(f"\nTop {min(top, len(ranked))} moves (higher score = better, roughly -1 to +1):")
    for move, score in ranked[:top]:
        print(f"  {board.san(move):8s} {move.uci():6s} {score:+.3f}")


def play_game(model, device, model_is_white, rng):
    board = chess.Board()
    san_moves = []
    model_seconds = 0.0
    model_moves = 0
    while not board.is_game_over() and board.ply() < MAX_PLIES:
        model_turn = (board.turn == chess.WHITE) == model_is_white
        if model_turn:
            start = time.time()
            move = best_move(model, board, device)
            model_seconds += time.time() - start
            model_moves += 1
        else:
            move = rng.choice(list(board.legal_moves))
        san_moves.append(board.san(move))
        board.push(move)

    outcome = board.outcome()
    if outcome is None:
        result = "unfinished"
    elif outcome.winner is None:
        result = "draw"
    else:
        result = "win" if outcome.winner == (chess.WHITE if model_is_white else chess.BLACK) else "loss"
    return result, san_moves, board.ply(), model_seconds, model_moves


def play_games(model, device, games, seed):
    rng = random.Random(seed)
    counts = {"win": 0, "draw": 0, "loss": 0, "unfinished": 0}
    total_model_seconds = 0.0
    total_model_moves = 0
    lines = []
    for g in range(1, games + 1):
        model_is_white = (g % 2 == 1)
        start = time.time()
        result, moves, plies, m_sec, m_moves = play_game(model, device, model_is_white, rng)
        counts[result] += 1
        total_model_seconds += m_sec
        total_model_moves += m_moves
        colour = "White" if model_is_white else "Black"
        print(f"Game {g:3d} | model {colour} | {result:10s} | {plies:3d} plies | {time.time() - start:5.1f}s",
              flush=True)
        text = " ".join(
            (f"{i // 2 + 1}. " if i % 2 == 0 else "") + san for i, san in enumerate(moves)
        )
        lines.append(f"Game {g} | model {colour} | {result}\n{text}\n")

    print(f"\nModel vs random mover, {games} games:")
    print(f"  wins {counts['win']} | draws {counts['draw']} | losses {counts['loss']} | "
          f"unfinished (>{MAX_PLIES} plies) {counts['unfinished']}")
    print(f"  average time per model move: {1000 * total_model_seconds / max(total_model_moves, 1):.1f} ms")
    print("  illegal moves by the model: 0 (the script stops with an error if one ever happens)")
    Path("results").mkdir(exist_ok=True)
    path = Path("results") / f"games_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    path.write_text("\n".join(lines))
    print("  all games saved to", path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/rank_v3_full_best.pth")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fen", default=None, help="score one position")
    p.add_argument("--top", type=int, default=10, help="how many moves to list for --fen")
    p.add_argument("--games", type=int, default=0, help="play this many games vs a random mover")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    if not args.fen and args.games <= 0:
        raise SystemExit("Give --fen \"...\" or --games N")
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    print("Loaded", args.checkpoint, "on", device, "\n")
    if args.fen:
        show_position(model, args.fen, device, args.top)
    if args.games > 0:
        play_games(model, device, args.games, args.seed)


if __name__ == "__main__":
    main()