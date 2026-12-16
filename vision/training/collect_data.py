
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import re
import time
import cv2
import chess
import queue
import threading
import numpy as np
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot.robot_hardware import AlphaMiniCamera
from vision.board_warp import BoardWarper


# ---------------- SETTINGS ----------------

DATASET_DIR = Path(os.environ.get("ALPHA_MINI_DATASET_DIR", REPO_ROOT / "alpha_mini_dataset"))
CROP_SIZE = 120
REQUIRED_MARKERS = {0, 1, 2, 3}
STABLE_FRAMES_REQUIRED = 15

PIECE_TO_FOLDER = {
    None: "empty",
    "P": "w_pawn", "N": "w_knight", "B": "w_bishop",
    "R": "w_rook", "Q": "w_queen", "K": "w_king",
    "p": "b_pawn", "n": "b_knight", "b": "b_bishop",
    "r": "b_rook", "q": "b_queen", "k": "b_king",
}


# ---------------- DATASET ----------------

def create_folders():
    for split in ("train", "val"):
        for folder in set(PIECE_TO_FOLDER.values()):
            (DATASET_DIR / split / folder).mkdir(
                parents=True, exist_ok=True
            )


def existing_board_count():
    timestamps = set()

    if not DATASET_DIR.exists():
        return 0

    for path in DATASET_DIR.rglob("alpha_mini_*_sq*.jpg"):
        match = re.match(
            r"alpha_mini_(\d+)_sq\d+\.jpg",
            path.name
        )
        if match:
            timestamps.add(match.group(1))

    return len(timestamps)


def is_acceptable_position(board):
    """Accept valid chess positions and a completely empty board."""

    empty_board = (
        board.board_fen() == "8/8/8/8/8/8/8/8"
        and board.turn == chess.WHITE
        and board.castling_rights == 0
        and board.ep_square is None
        and board.halfmove_clock == 0
        and board.fullmove_number == 1
    )

    return board.is_valid() or empty_board


def save_board(board, warped, board_number, warper):
    squares = warper.slice_squares(warped)

    if len(squares) != 64:
        raise ValueError(
            f"Expected 64 squares, got {len(squares)}"
        )

    split_name = (
        "val" if board_number % 5 == 4 else "train"
    )

    timestamp = str(time.time_ns())
    saved_paths = []

    try:
        for sq in range(64):
            square_img = squares[sq]

            if (
                square_img is None
                or square_img.shape[0] < 130
                or square_img.shape[1] < 130
            ):
                raise ValueError(
                    f"Square {sq} is too small: "
                    f"{None if square_img is None else square_img.shape}"
                )

            crop = square_img[10:130, 10:130]

            if crop.shape[:2] != (CROP_SIZE, CROP_SIZE):
                raise ValueError(
                    f"Wrong crop size at square {sq}: {crop.shape}"
                )

            piece = board.piece_at(sq)

            label = PIECE_TO_FOLDER[
                piece.symbol() if piece else None
            ]

            filename = (
                f"alpha_mini_{timestamp}_sq{sq:02d}.jpg"
            )

            filepath = (
                DATASET_DIR / split_name / label / filename
            )

            if not cv2.imwrite(str(filepath), crop):
                raise RuntimeError(
                    f"Could not save {filepath}"
                )

            saved_paths.append(filepath)

        if len(saved_paths) != 64:
            raise RuntimeError(
                f"Only saved {len(saved_paths)}/64"
            )

    except Exception:
        # Remove incomplete board if saving fails.
        for path in saved_paths:
            try:
                path.unlink()
            except OSError:
                pass
        raise

    return split_name, len(saved_paths)


# ---------------- TERMINAL INPUT ----------------

commands = queue.Queue()


def terminal_input():
    while True:
        try:
            value = input().strip()
            commands.put(value)

            if value.lower() == "quit":
                return

        except EOFError:
            commands.put("quit")
            return


# ---------------- MAIN COLLECTOR ----------------

def main():
    create_folders()

    cam = AlphaMiniCamera()
    warper = BoardWarper()

    board_count = existing_board_count()
    stable_count = 0

    latest_warped = None
    started = False
    pending_board = None
    quit_requested = False

    print("\n=== ALPHA MINI DATA COLLECTOR ===")
    print(f"Existing boards found: {board_count}")
    print("Opening camera. No images will be captured automatically.")
    print("\nAdjust the camera until all four markers are visible.")
    print("Wait for READY, then type: start")
    print("Type quit to exit.\n")

    threading.Thread(
        target=terminal_input,
        daemon=True
    ).start()

    try:
        cam.start()

        while not quit_requested:
            frame = cam.get_frame()

            if frame is not None:
                display = frame.copy()

                corners, ids, _ = (
                    warper.detector.detectMarkers(frame)
                )

                detected_ids = set()

                if ids is not None:
                    for mid_raw, corner in zip(ids, corners):
                        mid = int(
                            np.asarray(mid_raw).item()
                        )

                        pts = np.asarray(
                            corner, dtype=np.int32
                        ).reshape(4, 2)

                        if mid in REQUIRED_MARKERS:
                            detected_ids.add(mid)
                            color = (0, 255, 0)
                        else:
                            color = (180, 180, 180)

                        cv2.polylines(
                            display, [pts], True, color, 3
                        )

                        cv2.putText(
                            display,
                            f"ID {mid}",
                            tuple(pts[0]),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2
                        )

                missing = sorted(
                    REQUIRED_MARKERS - detected_ids
                )

                latest_warped = None

                if not missing:
                    try:
                        latest_warped = warper.warp_board(frame)
                    except Exception:
                        latest_warped = None

                if latest_warped is not None:
                    stable_count += 1
                else:
                    stable_count = 0

                ready = (
                    stable_count >= STABLE_FRAMES_REQUIRED
                )

                if ready:
                    message = "READY - ALL 4 MARKERS STABLE"
                    color = (0, 255, 0)
                else:
                    message = (
                        f"WAITING - MARKERS {sorted(detected_ids)} "
                        f"| STABLE {stable_count}/{STABLE_FRAMES_REQUIRED}"
                    )
                    color = (0, 0, 255)

                cv2.putText(
                    display,
                    message,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.imshow(
                    "Alpha Mini - Camera Setup",
                    display
                )

                if latest_warped is not None:
                    grid = latest_warped.copy()

                    for i in range(1, 8):
                        cv2.line(
                            grid,
                            (i * 100, 0),
                            (i * 100, 800),
                            (0, 255, 0),
                            1
                        )

                        cv2.line(
                            grid,
                            (0, i * 100),
                            (800, i * 100),
                            (0, 255, 0),
                            1
                        )

                    cv2.imshow(
                        "Flattened Board Preview",
                        grid
                    )

                # Save only when a FEN is waiting and markers are stable.
                if pending_board is not None and ready:
                    try:
                        split, saved = save_board(
                            pending_board,
                            latest_warped,
                            board_count,
                            warper
                        )

                        board_count += 1
                        pending_board = None

                        print(
                            f"\nSUCCESS! Board #{board_count}: "
                            f"{saved}/64 images saved -> {split}"
                        )

                        print(
                            "Enter the next FEN when the physical board is ready:"
                        )

                    except Exception as error:
                        pending_board = None

                        print(
                            f"\nCAPTURE FAILED: {error}"
                        )
                        print(
                            "Enter the FEN again when ready:"
                        )

            else:
                latest_warped = None
                stable_count = 0

            cv2.waitKey(1)

            # Process terminal commands.
            while not commands.empty():
                command = commands.get().strip()

                if command.lower() == "quit":
                    quit_requested = True
                    break

                if not started:
                    if command.lower() != "start":
                        print(
                            "Type start when all four markers show READY."
                        )
                        continue

                    if stable_count < STABLE_FRAMES_REQUIRED:
                        print(
                            "Markers are not stable yet. "
                            "Wait for READY and type start again."
                        )
                        continue

                    started = True

                    print("\nCollector started.")
                    print(
                        "Enter the FEN matching your physical board:"
                    )
                    continue

                if pending_board is not None:
                    print(
                        "A FEN is already waiting for stable markers."
                    )
                    continue

                try:
                    board = chess.Board(command)

                    if not is_acceptable_position(board):
                        print(
                            "Invalid chess position. Check the FEN."
                        )
                        print(
                            "No images saved. Enter the FEN again."
                        )
                        continue

                    pending_board = board

                    if stable_count >= STABLE_FRAMES_REQUIRED:
                        print(
                            "FEN accepted. Preparing capture..."
                        )
                    else:
                        print(
                            "FEN accepted. Waiting for all four "
                            "markers to become stable."
                        )

                except ValueError:
                    print("Invalid FEN. Enter a valid FEN.")
                    continue

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print("\nCollector stopped.")


if __name__ == "__main__":
    main()
