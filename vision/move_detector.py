import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys
import json
import time
import threading
import subprocess
import base64
from pathlib import Path
import cv2
import numpy as np
import chess
import torch
from torchvision import transforms, models
VISION_DIR = Path(__file__).resolve().parent
REPO_ROOT = VISION_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision.board_warp import BoardWarper
from robot.robot_hardware import AlphaMiniCamera, AlphaMiniVoice

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

torch.set_num_threads(4)

PIECE_TO_FOLDER = {
    None: "empty",
    "P": "w_pawn", "N": "w_knight", "B": "w_bishop",
    "R": "w_rook", "Q": "w_queen",  "K": "w_king",
    "p": "b_pawn", "n": "b_knight", "b": "b_bishop",
    "r": "b_rook", "q": "b_queen",  "k": "b_king",
}

PIECE_FULL_NAMES = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}

SHORT_LABELS = {
    "empty": ".",
    "w_pawn": "wP", "w_knight": "wN", "w_bishop": "wB",
    "w_rook": "wR", "w_queen": "wQ",  "w_king": "wK",
    "b_pawn": "bP", "b_knight": "bN", "b_bishop": "bB",
    "b_rook": "bR", "b_queen": "bQ",  "b_king": "bK",
}

FEN_GLYPHS = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
}

# BoardWarper always rectifies the four ArUco corners into a canonical
# chess view: a8 is image top-left and h1 is image bottom-right.
# The functions below map python-chess (rank, file) to IMAGE (row, column).
# In particular, the normal "bottom" view has a1 at the bottom-left,
# not the top-left. CNN output remains in python-chess square order.
ORIENTATIONS = {
    "bottom":        lambda r, f: (7 - r, f),
    "top":           lambda r, f: (r, 7 - f),
    "left":          lambda r, f: (f, r),
    "right":         lambda r, f: (7 - f, 7 - r),
    "bottom_mirror": lambda r, f: (7 - r, 7 - f),
    "top_mirror":    lambda r, f: (r, f),
    "left_mirror":  lambda r, f: (f, 7 - r),
    "right_mirror": lambda r, f: (7 - f, r),
}
ORIENT_KEYS = list(ORIENTATIONS.keys())
ORIENT_CONFIG_PATH = str(VISION_DIR / "models" / "board_orientation.json")


# --- UI Styling Helpers (Dark Slate / Cyan / Gold Aesthetic) ---
BG_DARK = (24, 18, 15)
CARD_BG = (38, 28, 24)
CARD_BORDER = (68, 52, 44)
ACCENT_CYAN = (235, 200, 60)
ACCENT_GOLD = (75, 205, 250)
ACCENT_GREEN = (125, 215, 85)
ACCENT_AMBER = (70, 165, 255)
TEXT_PRIMARY = (242, 244, 248)
TEXT_MUTED = (155, 162, 176)


def draw_badge(img, text, org, font_scale=0.45, fg=(255, 255, 255), bg=(18, 18, 24), pad_x=5, pad_y=3, thickness=1):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = org
    x1 = max(0, x - pad_x)
    y1 = max(0, y - th - pad_y)
    x2 = min(img.shape[1] - 1, x + tw + pad_x)
    y2 = min(img.shape[0] - 1, y + baseline + pad_y - 2)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg, thickness, cv2.LINE_AA)
    return x2, y2


def render_digital_board(board: chess.Board, last_move=None, size=224):
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    sq = size // 8
    light_sq = (182, 198, 214)
    dark_sq = (98, 114, 132)
    hl_sq = (95, 185, 145)

    hl_set = {last_move.from_square, last_move.to_square} if last_move else set()

    for r in range(8):
        for c in range(8):
            rank = 7 - r
            file = c
            sq_idx = chess.square(file, rank)
            color = hl_sq if sq_idx in hl_set else (light_sq if (rank + file) % 2 == 1 else dark_sq)
            x1, y1 = c * sq, r * sq
            cv2.rectangle(canvas, (x1, y1), (x1 + sq, y1 + sq), color, -1)

            piece = board.piece_at(sq_idx)
            if piece is not None:
                sym = piece.symbol()
                label = FEN_GLYPHS[sym]
                cx, cy = x1 + sq // 2, y1 + sq // 2
                is_white = sym.isupper()
                circle_fill = (245, 247, 250) if is_white else (32, 36, 46)
                circle_edge = (50, 55, 68) if is_white else (210, 215, 225)
                txt_col = (24, 28, 38) if is_white else (240, 242, 248)
                cv2.circle(canvas, (cx, cy), int(sq * 0.38), circle_fill, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), int(sq * 0.38), circle_edge, 1, cv2.LINE_AA)
                cv2.putText(canvas, label[1], (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, txt_col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (size - 1, size - 1), CARD_BORDER, 1)
    return canvas



class HandDetectorBridge:
    """Persistent isolated MediaPipe process with serialized pipe access."""

    def __init__(self):
        root = VISION_DIR
        candidates = [
            Path(os.environ["HAND_VENV_PYTHON"]) if os.environ.get("HAND_VENV_PYTHON") else None,
            REPO_ROOT / ".hand_venv" / "bin" / "python",
            VISION_DIR / ".hand_venv" / "bin" / "python",
            REPO_ROOT / ".venv" / "bin" / "python",
            Path(sys.executable),
        ]
        python = next((p for p in candidates if p is not None and p.is_file()), None)
        worker = root / "hand_detector_worker.py"
        if python is None:
            raise FileNotFoundError(f"Missing hand Python in {REPO_ROOT / '.hand_venv'}")
        if not worker.is_file():
            raise FileNotFoundError(f"Missing worker: {worker}")
        self.process = subprocess.Popen(
            [str(python), "-u", str(worker)], cwd=str(root),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, bufsize=1
        )
        self.root = root
        self._io_lock = threading.Lock()

    def detect(self, frame):
        with self._io_lock:
            if self.process.poll() is not None:
                raise RuntimeError("MediaPipe worker stopped")
            ok, encoded = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            if not ok:
                raise RuntimeError("Could not encode camera frame")
            payload = base64.b64encode(encoded.tobytes()).decode("ascii")
            self.process.stdin.write(json.dumps({"image": payload}) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("No response from MediaPipe worker")
            response = json.loads(line)
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["hands"]

    def close(self):
        with self._io_lock:
            if self.process.poll() is None:
                try:
                    self.process.stdin.close()
                    self.process.wait(timeout=2)
                except Exception:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except Exception:
                        self.process.kill()


class HybridLiveDetector:
    """
    Illumination-Normalized Structural + CNN Legal Transition Detector:
    - Compensates for exposure drift so stationary squares stay at 0.0.
    - Uses Sobel edge + normalized intensity diffs to isolate changed squares.
    - Matches legal moves by structural concentration + CNN probability deltas.
    """
    def __init__(self):
        # Protect detector state shared by the vision worker and UI hotkeys.
        self._state_lock = threading.RLock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.warper = BoardWarper()

        # Load class mapping from the new training metadata.
        meta_path = str(VISION_DIR / "models" / "chess_cnn_alpha_mini_meta.json")
        alpha_checkpoint = str(VISION_DIR / "models" / "chess_cnn_alpha_mini_best.pth")

        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"Missing model metadata: {meta_path}")
        if not os.path.isfile(alpha_checkpoint):
            raise FileNotFoundError(f"Missing trained model: {alpha_checkpoint}")

        with open(meta_path) as f:
            metadata = json.load(f)

        self.class_to_idx = metadata["class_to_idx"]
        self.idx_to_class = {int(v): k for k, v in self.class_to_idx.items()}
        self.empty_idx = self.class_to_idx["empty"]

        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(
            self.model.fc.in_features, len(self.class_to_idx)
        )

        checkpoint = torch.load(
            alpha_checkpoint,
            map_location=self.device,
            weights_only=True
        )
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device).eval()

        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.hand_detector = HandDetectorBridge()
        self.board_roi = None
        self.hand_active = False
        self.hand_clear_frames = 0
        self.hand_enter_frames = 0
        self.hand_detector_failed = False

        self.board = chess.Board()
        self.position_ready = True
        self.orientation = None
        self.perm = None
        self.orientation_verified = False

        self.prev_gray = None
        self.stable_since = None
        self.stable_frame_count = 0
        self.candidate_since = None
        self.last_stability_score = None
        self.stable_gray = None
        self.stable_grad = None
        self.stable_probs = None
        self.last_cnn_time = 0.0
        self.candidate_move = None
        self.candidate_streak = 0
        self.unmatched_since = None
        self.settle_frames = 0

        self.last_status = "Starting position loaded - White to move"
        self.last_warped = None
        self.last_overlay = None
        self.last_confirmed_move = None
        self.move_logs = []
        self.last_setup_warnings = []

        # ArUco calibration provides a canonical a8-to-h1 image.
        # Keep CNN, visual differences and overlays in the same orientation.
        self._set_orientation("bottom", save=True)
        self.orientation_verified = True

    def _set_orientation(self, orient_name, save=True):
        self.orientation = orient_name
        fn = ORIENTATIONS[orient_name]
        perm = np.empty(64, dtype=np.int64)
        for sq in range(64):
            r = chess.square_rank(sq)
            f = chess.square_file(sq)
            r_vis, f_vis = fn(r, f)
            perm[sq] = r_vis * 8 + f_vis
        self.perm = perm
        self.prev_gray = None
        self.stable_since = None
        self.stable_frame_count = 0
        self.candidate_since = None
        self.stable_gray = None
        self.stable_grad = None
        self.stable_probs = None
        self.candidate_move = None
        self.candidate_streak = 0
        self.settle_frames = 0
        if save:
            os.makedirs(VISION_DIR / "models", exist_ok=True)
            with open(ORIENT_CONFIG_PATH, "w") as f:
                json.dump({"orientation": orient_name}, f)

    def _cycle_orientation_unlocked(self):
        self._set_orientation("bottom", save=True)
        self.orientation_verified = True
        print("[Board Alignment]: Canonical orientation (BOTTOM)")

    def _reset_board_unlocked(self, fen=chess.STARTING_FEN):
        self.board = chess.Board(fen)
        self.position_ready = True
        self.prev_gray = None
        self.stable_since = None
        self.stable_frame_count = 0
        self.candidate_since = None
        self.stable_gray = None
        self.stable_grad = None
        self.stable_probs = None
        self.candidate_move = None
        self.candidate_streak = 0
        self.settle_frames = 0
        self.last_confirmed_move = None
        self.orientation_verified = False
        self.last_status = "Board reset to start."

    def cycle_orientation(self):
        with self._state_lock:
            return self._cycle_orientation_unlocked()

    def reset_board(self, fen=chess.STARTING_FEN):
        with self._state_lock:
            return self._reset_board_unlocked(fen)

    def estimate_position_from_camera(self, turn, castling_fen="-", warped_frames=None):
        """Classify the current 64 squares and build a candidate mid-game board.

        Returns (board, uncertain_squares, probabilities). Uncertain entries
        include square, predicted class, confidence and top-two probability gap.
        The caller must review the estimate before committing the position.
        """
        with self._state_lock:
            if self.last_warped is None:
                raise RuntimeError(
                    "No calibrated board image yet. Wait until all four ArUco markers are detected."
                )
            if self.hand_active:
                raise RuntimeError(
                    "A hand is currently detected over the board. Remove it and try setup again."
                )
            # Do not block manual position setup on the live stability
            # counter. That counter is optimized for move detection and can
            # remain unset under camera flicker/hand-tracking interruptions.
            # Setup is explicitly user-triggered; hand detection and the
            # printed-board confirmation remain the safety gates.

            if turn not in (chess.WHITE, chess.BLACK):
                raise ValueError("Turn must be chess.WHITE or chess.BLACK")

            # Average independent camera observations for setup. This reduces
            # one-frame glare/blur errors without changing the trained model.
            frames = [
                frame for frame in (warped_frames or [])
                if frame is not None and getattr(frame, "shape", None) == self.last_warped.shape
            ]
            if not frames:
                frames = [self.last_warped]
            self.last_warped = frames[-1]
            frame_probs = [self._run_cnn(frame) for frame in frames]
            probs = np.mean(np.stack(frame_probs, axis=0), axis=0)
            candidate = chess.Board(None)
            candidate.turn = turn
            candidate.ep_square = None
            candidate.halfmove_clock = 0
            candidate.fullmove_number = 1

            folder_to_symbol = {
                folder: symbol
                for symbol, folder in PIECE_TO_FOLDER.items()
                if symbol is not None
            }
            uncertain = []
            self.last_setup_warnings = []

            for square in chess.SQUARES:
                class_idx = int(np.argmax(probs[square]))
                confidence = float(probs[square, class_idx])
                class_name = self.idx_to_class[class_idx]
                top_two = np.partition(probs[square], -2)[-2:]
                margin = float(np.max(top_two) - np.min(top_two))

                # Low confidence OR a close second choice is ambiguous, even
                # when softmax confidence alone looks deceptively high.
                if confidence < 0.70 or margin < 0.20:
                    uncertain.append((
                        chess.square_name(square), class_name,
                        confidence, margin
                    ))

                if class_name == "empty":
                    continue

                symbol = folder_to_symbol.get(class_name)
                if symbol is None:
                    uncertain.append((chess.square_name(square), class_name, confidence, margin))
                    continue

                candidate.set_piece_at(
                    square, chess.Piece.from_symbol(symbol)
                )

            # Never force a square to its second-best class to satisfy
            # material counts. Preserve the raw visual estimate and report
            # inconsistencies for explicit human review.

            try:
                candidate.set_castling_fen(castling_fen or "-")
            except ValueError as exc:
                raise ValueError(f"Invalid castling rights: {exc}") from exc

            # A legal position can contain promoted pieces, so do not
            # hard-limit queens/rooks/bishops/knights to their starting counts.
            # But every extra promoted piece must be backed by a missing pawn.
            for color, color_name in (
                (chess.WHITE, "White"), (chess.BLACK, "Black")
            ):
                pawns = len(candidate.pieces(chess.PAWN, color))
                pieces = [
                    piece for piece in candidate.piece_map().values()
                    if piece.color == color
                ]
                counts = {
                    piece_type: len(candidate.pieces(piece_type, color))
                    for piece_type in (
                        chess.QUEEN, chess.ROOK,
                        chess.BISHOP, chess.KNIGHT
                    )
                }
                extras = (
                    max(0, counts[chess.QUEEN] - 1)
                    + max(0, counts[chess.ROOK] - 2)
                    + max(0, counts[chess.BISHOP] - 2)
                    + max(0, counts[chess.KNIGHT] - 2)
                )
                promotions_available = max(0, 8 - pawns)
                if len(pieces) > 16:
                    self.last_setup_warnings.append(
                        f"{color_name} has {len(pieces)} pieces (maximum 16)."
                    )
                if extras > promotions_available:
                    self.last_setup_warnings.append(
                        f"{color_name} has {extras} extra promoted-piece "
                        f"count(s), but only {promotions_available} pawn(s) "
                        "are missing. Recheck the highlighted piece predictions."
                    )

            status = candidate.status()
            if not candidate.is_valid():
                self.last_setup_warnings.append(
                    "CNN estimate is not a valid chess position "
                    f"(python-chess status={status}). Review the printed board "
                    "and correct the FEN manually before loading."
                )

            return candidate, uncertain, probs

    def apply_loaded_position(self, board, probs=None):
        """Commit a reviewed initial position and seed the visual baseline."""
        with self._state_lock:
            if not isinstance(board, chess.Board) or not board.is_valid():
                raise ValueError("Cannot load an invalid chess position")

            self.board = board.copy(stack=True)
            self.position_ready = True
            self.move_logs = []
            self.last_confirmed_move = None
            self.candidate_move = None
            self.candidate_streak = 0
            self.candidate_since = None
            self.prev_gray = None
            self.stable_since = None
            self.stable_frame_count = 0
            self.settle_frames = 0

            if self.last_warped is not None:
                gray, grad = self._extract_gray_and_grad(self.last_warped)
                self.stable_gray = gray.copy()
                self.stable_grad = grad.copy()
                self.stable_probs = (
                    probs.copy() if probs is not None else self._run_cnn(self.last_warped)
                )
                self.last_overlay = self._render_board_overlay(
                    self.last_warped, self.stable_probs
                )
            else:
                self.stable_gray = None
                self.stable_grad = None
                self.stable_probs = None

            self.last_status = (
                f"Loaded current position | {'White' if self.board.turn else 'Black'} to move"
            )
            print("[POSITION LOADED]", self.board.fen())
            return self.board.fen()

    def load_fen(self, fen):
        """Load a manually supplied complete FEN position."""
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError(f"Invalid FEN chess position: status={board.status()}")
        return self.apply_loaded_position(board)

    def _undo_last_move_unlocked(self):
        if self.board.move_stack:
            undone = self.board.pop().uci()
            if self.move_logs:
                self.move_logs.pop()
            self.stable_gray = None
            self.stable_grad = None
            self.stable_probs = None
            self.prev_gray = None
            self.stable_since = None
            self.stable_frame_count = 0
            self.candidate_since = None
            self.candidate_move = None
            self.candidate_streak = 0
            self.settle_frames = 0
            self.last_confirmed_move = self.board.peek() if self.board.move_stack else None
            self.last_status = f"Undid {undone}"
            return undone
        return None

    def undo_last_move(self):
        with self._state_lock:
            return self._undo_last_move_unlocked()

    def _sq_class_idx(self, board, sq):
        piece = board.piece_at(sq)
        return self.class_to_idx[PIECE_TO_FOLDER[piece.symbol() if piece else None]]

    def _remap_probs(self, raw_probs, orientation=None):
        """CNN crops are already emitted in python-chess square order.

        Orientation is only for mapping chess squares to pixels in the warped
        image. Reordering CNN rows here was the source of the previous bug.
        """
        return raw_probs

    def _affected_squares(self, board, move):
        squares = {move.from_square, move.to_square}
        if board.is_en_passant(move):
            ep_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            squares.add(ep_sq)
        elif board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) == 6:
                squares.update({chess.square(7, rank), chess.square(5, rank)})
            else:
                squares.update({chess.square(0, rank), chess.square(3, rank)})
        return squares


    def _capture_square_and_piece(self, board, move):
        """Return the actual captured square and piece, including en passant."""
        if not board.is_capture(move):
            return None, None
        if board.is_en_passant(move):
            square = chess.square(
                chess.square_file(move.to_square),
                chess.square_rank(move.from_square),
            )
        else:
            square = move.to_square
        return square, board.piece_at(square)

    def _capture_transition_supported(self, board, move, probs, sq_diffs):
        """Validate capture transition without over-trusting the old CNN label.

        The committed chess position is authoritative for the victim identity.
        The current frame must support the mover on the destination, an empty
        source, and a visible change at the capture square. En-passant also
        requires its separate victim square to become empty.
        """
        capture_sq, victim = self._capture_square_and_piece(board, move)
        if capture_sq is None or victim is None:
            return True, None

        mover = board.piece_at(move.from_square)
        if mover is None or victim.color == mover.color:
            return False, "capture target is not an opposing piece"

        empty_idx = self.class_to_idx[PIECE_TO_FOLDER[None]]
        mover_idx = self._sq_class_idx(board, move.from_square)
        if move.promotion is not None:
            promoted_symbol = chess.Piece(move.promotion, mover.color).symbol()
            mover_idx = self.class_to_idx[PIECE_TO_FOLDER[promoted_symbol]]
        mover_after = float(probs[move.to_square, mover_idx])
        source_empty_after = float(probs[move.from_square, empty_idx])

        if mover_after < 0.16:
            return False, "capturing piece is not supported on destination"
        if source_empty_after < 0.16:
            return False, "source square is not supported as empty"

        if board.is_en_passant(move):
            if float(sq_diffs[capture_sq]) < 1.0:
                return False, "en-passant victim square did not visibly change"
            if float(probs[capture_sq, empty_idx]) < 0.16:
                return False, "en-passant victim square is not supported as empty"
        elif float(sq_diffs[move.to_square]) < 3.0:
            return False, "capture destination did not visibly change enough"

        return True, None

    def _refresh_board_roi(self, frame):
        corners, marker_ids, _ = self.warper.detector.detectMarkers(frame)

        if marker_ids is None:
            return

        ids = set(int(value) for value in marker_ids.flatten())
        if not {0, 1, 2, 3}.issubset(ids):
            return

        # Build the ROI only from the four board-corner markers.
        # Other ArUco markers in the camera scene must not enlarge the hand zone.
        board_corners = [
            corner.reshape(-1, 2)
            for marker_id, corner in zip(marker_ids.flatten(), corners)
            if int(marker_id) in {0, 1, 2, 3}
        ]
        if len(board_corners) != 4:
            return

        points = np.concatenate(board_corners, axis=0)
        self.board_roi = cv2.convexHull(
            points.astype(np.float32)
        )

    def _hand_is_on_board(self, hands, frame_shape):
        if self.board_roi is None:
            return False

        height, width = frame_shape[:2]

        # Palm landmarks: wrist and four MCP joints.
        palm_indices = (0, 5, 9, 13, 17)

        for hand in hands:
            inside = 0
            palm_inside = 0

            for index, (x, y) in enumerate(hand):
                point = (float(x * width), float(y * height))

                if cv2.pointPolygonTest(
                    self.board_roi, point, False
                ) >= 0:
                    inside += 1
                    if index in palm_indices:
                        palm_inside += 1

            # Ignore isolated fingertips, shadows and weak detections.
            if inside >= 4 and palm_inside >= 1:
                return True

        return False

    def close(self):
        self.hand_detector.close()

    def _extract_gray_and_grad(self, warped):
        gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        return gray, grad

    def _square_visual_diffs(self, gray_after, grad_after):
        lum_shift = float(np.median(gray_after.astype(np.float32) - self.stable_gray.astype(np.float32)))
        gray_norm = np.clip(gray_after.astype(np.float32) - lum_shift, 0, 255).astype(np.uint8)

        diff_int = cv2.absdiff(self.stable_gray, gray_norm).astype(np.float32)
        diff_edge = np.abs(grad_after - self.stable_grad)

        h, w = diff_int.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        my, mx = int(sq_h * 0.17), int(sq_w * 0.17)

        raw_diffs = np.zeros(64, dtype=np.float32)
        idx = 0
        for r in range(8):
            for c in range(8):
                p_int = diff_int[r * sq_h + my:(r + 1) * sq_h - my, c * sq_w + mx:(c + 1) * sq_w - mx]
                p_edg = diff_edge[r * sq_h + my:(r + 1) * sq_h - my, c * sq_w + mx:(c + 1) * sq_w - mx]
                raw_diffs[idx] = 0.55 * float(np.mean(p_int)) + 0.45 * (float(np.mean(p_edg)) * 0.42)
                idx += 1

        # Robustly estimate noise. A fixed 70th percentile can erase genuine
        # move evidence when reflections affect a large part of the board.
        median = float(np.median(raw_diffs))
        mad = float(np.median(np.abs(raw_diffs - median)))
        noise_floor = median + max(0.35, 2.5 * 1.4826 * mad)
        clean_diffs = np.maximum(0.0, raw_diffs - noise_floor)
        return clean_diffs[self.perm]

    def _measure_frame_stability(self, gray):
        """Measure motion between processed frames after removing global exposure shift.

        A piece movement affects a small number of squares; exposure flicker
        is mostly global and is removed using the median signed brightness shift.
        A robust percentile avoids letting isolated reflections dominate.
        """
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray.copy()
            self.stable_since = None
            self.stable_frame_count = 0
            self.last_stability_score = None
            return False, float("inf")

        previous = self.prev_gray.astype(np.float32)
        current = gray.astype(np.float32)
        shift = float(np.median(current - previous))
        normalized = np.clip(current - shift, 0, 255)
        delta = np.abs(normalized - previous)

        h, w = delta.shape
        square_h, square_w = h // 8, w // 8
        square_scores = []

        for row in range(8):
            for col in range(8):
                y1 = row * square_h + int(square_h * 0.12)
                y2 = (row + 1) * square_h - int(square_h * 0.12)
                x1 = col * square_w + int(square_w * 0.12)
                x2 = (col + 1) * square_w - int(square_w * 0.12)
                square_scores.append(float(np.mean(delta[y1:y2, x1:x2])))

        # Ignore isolated specular highlights: use a robust board-wide
        # percentile rather than the four noisiest squares.
        motion_score = float(np.percentile(square_scores, 75))

        self.prev_gray = gray.copy()
        self.last_stability_score = motion_score

        # Conservative threshold: require low local motion after global
        # brightness compensation, not merely a fixed number of frames.
        stable = motion_score <= 3.0
        now = time.monotonic()

        if stable:
            if self.stable_since is None:
                self.stable_since = now
            self.stable_frame_count += 1
        else:
            self.stable_since = None
            self.stable_frame_count = 0
            self.candidate_move = None
            self.candidate_streak = 0
            self.candidate_since = None

        return stable, motion_score

    def _run_cnn(self, warped):
        squares = self.warper.slice_squares(warped)

        # IMPORTANT: collect_data.py trains on square_img[10:130, 10:130]
        # (120x120), while slice_squares() returns 140x140 when pad=20.
        # Use the identical central crop at inference; otherwise adjacent-square
        # borders enter the model and can cause piece identity confusion.
        crop_margin = self.warper.pad // 2
        target_size = self.warper.sq_size + 2 * (self.warper.pad - crop_margin)
        model_squares = []
        for square_img in squares:
            y2 = crop_margin + target_size
            x2 = crop_margin + target_size
            crop = square_img[crop_margin:y2, crop_margin:x2]
            if crop.shape[:2] != (target_size, target_size):
                raise ValueError(
                    f"Unexpected CNN crop shape {crop.shape[:2]}; "
                    f"expected {(target_size, target_size)}"
                )
            model_squares.append(crop)

        batch = torch.stack([
            self.tf(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))
            for sq in model_squares
        ]).to(self.device)
        with torch.inference_mode():
            logits = self.model(batch)
            self.last_cnn_time = time.time()
            return torch.softmax(logits, dim=1).cpu().numpy()

    def _matches_committed_board(self, probs, squares, min_confidence=0.58):
        """Return True only when current CNN evidence still supports the
        committed piece identities on every visually changed square.
        This is used to absorb lighting/reflection changes safely; it must
        never absorb a plausible chess move whose source/destination changed.
        """
        if not squares:
            return False
        expected = [
            float(probs[sq, self._sq_class_idx(self.board, sq)])
            for sq in squares
        ]
        return (
            min(expected) >= min_confidence
            and float(np.mean(expected)) >= 0.68
        )

    def _search_move(self, probs, sq_diffs):
        """Match a stable visual change against legal moves for the side to move.

        A candidate must explain both the square-level visual changes and the
        CNN's post-move probabilities. We deliberately do not flip the turn to
        search illegal moves: the board turn is the source of truth.
        """
        visually_changed = [sq for sq in range(64) if float(sq_diffs[sq]) >= 3.0]
        if len(visually_changed) < 1 or len(visually_changed) > 12:
            return None, None, -1.0, visually_changed

        total_diff = float(np.sum(sq_diffs)) + 1e-6
        scored = []
        eps = 1e-6

        for move in list(self.board.legal_moves):
            affected = self._affected_squares(self.board, move)
            from_diff = float(sq_diffs[move.from_square])
            to_diff = float(sq_diffs[move.to_square])
            if from_diff < 1.5 or to_diff < 1.5:
                continue

            signal = sum(float(sq_diffs[sq]) for sq in affected)
            concentration = signal / total_diff
            outside_strong = sum(
                1 for sq in visually_changed
                if sq not in affected and float(sq_diffs[sq]) >= 9.0
            )
            after = self.board.copy(stack=False)
            after.push(move)

            # Captures need stronger proof than ordinary moves: verify the
            # victim on the previous stable board, the capturing piece on the
            # destination, an empty source, and (for en passant) an empty
            # captured-pawn square before considering the move.
            if self.board.is_capture(move):
                capture_ok, _capture_reason = self._capture_transition_supported(
                    self.board, move, probs, sq_diffs
                )
                if not capture_ok:
                    continue

            # Score the complete before/after probability transition.
            # Individual square confidence can be imperfect, so do not reject
            # a legal move solely because one expected class is below 0.35.
            # Positive log-gain means the current frame supports the new
            # identity more than the stable baseline supported the old one.
            class_gain = 0.0
            baseline = (
                self.stable_probs
                if self.stable_probs is not None
                else probs
            )

            for sq in affected:
                expected_idx = self._sq_class_idx(after, sq)
                old_idx = self._sq_class_idx(self.board, sq)

                new_p = float(probs[sq, expected_idx])
                old_p = float(baseline[sq, old_idx])

                class_gain += (
                    np.log(new_p + eps) - np.log(old_p + eps)
                )

            # The visual evidence must be concentrated on squares changed by
            # this legal move; CNN evidence breaks ties between legal candidates.
            score = (
                3.0 * min(1.0, concentration)
                + 0.55 * min(4.0, (from_diff + to_diff) / 8.0)
                + 0.85 * float(class_gain)
                - 0.40 * min(outside_strong, 4)
            )
            scored.append((score, move, after))

        if not scored:
            return None, None, -1.0, visually_changed

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_move, best_board = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else -10.0
        # Require a stronger absolute score and a clearer lead over the next
        # legal explanation. This reduces false commits when lighting/noise
        # makes several legal moves look similarly plausible.
        if best_score < 2.05 or (best_score - second_score) < 0.25:
            print(
                f"[MOVE DEBUG] SCORE REJECT best={best_move.uci()} "
                f"score={best_score:.3f}, second={second_score:.3f}, "
                f"gap={best_score - second_score:.3f}",
                flush=True
            )
            return None, None, best_score, visually_changed
        return best_move, best_board, best_score, visually_changed

    def _render_board_overlay(
        self, warped, probs, sq_diffs=None, perm_override=None,
        highlight_squares=None
    ):
        vis = warped.copy()
        h, w = vis.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        preds = probs.argmax(axis=1)
        perm = perm_override if perm_override is not None else self.perm

        for sq in range(64):
            raw_idx = int(perm[sq])
            row = raw_idx // 8
            col = raw_idx % 8
            x1, y1 = col * sq_w, row * sq_h
            x2, y2 = x1 + sq_w, y1 + sq_h

            pred_idx = int(preds[sq])
            conf = float(probs[sq, pred_idx]) * 100.0
            cls_name = self.idx_to_class[pred_idx]
            short = SHORT_LABELS[cls_name]

            if highlight_squares is not None:
                is_changed = sq in highlight_squares
            else:
                is_changed = (sq_diffs is not None and sq_diffs[sq] >= 5.0)
            border_color = ACCENT_AMBER if is_changed else (75, 165, 75)
            cv2.rectangle(vis, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), border_color, 3 if is_changed else 1)

            sq_name = chess.square_name(sq)
            draw_badge(vis, sq_name, (x1 + 5, y1 + 16), font_scale=0.38, fg=(210, 218, 230), bg=(20, 22, 30), pad_x=3, pad_y=2)

            if short != ".":
                txt_color = ACCENT_CYAN if short.startswith("w") else ACCENT_GOLD
                draw_badge(
                    vis, f"{short} {conf:.0f}%",
                    (x1 + 6, y2 - 8),
                    font_scale=0.40,
                    fg=txt_color,
                    bg=(18, 20, 28),
                    pad_x=4,
                    pad_y=3,
                    thickness=1,
                )

        if self.last_confirmed_move is not None:
            pts = []
            for sq in (self.last_confirmed_move.from_square, self.last_confirmed_move.to_square):
                raw_idx = int(perm[sq])
                row = raw_idx // 8
                col = raw_idx % 8
                pts.append((col * sq_w + sq_w // 2, row * sq_h + sq_h // 2))
            arrow_color = ACCENT_GREEN
            cv2.arrowedLine(vis, pts[0], pts[1], (15, 18, 25), 8, tipLength=0.26, line_type=cv2.LINE_AA)
            cv2.arrowedLine(vis, pts[0], pts[1], arrow_color, 4, tipLength=0.26, line_type=cv2.LINE_AA)

        return vis

    def update(self, frame):
        # A reset/undo/orientation hotkey must never clear baselines midway
        # through an OpenCV frame update running on the worker thread.
        with self._state_lock:
            return self._update_unlocked(frame)

    def _update_unlocked(self, frame):
        t0 = time.perf_counter()

        # Preview the calibrated board and CNN predictions before setup,
        # but NEVER detect or commit moves until a position is verified.
        if not self.position_ready:
            try:
                warped = self.warper.warp_board(frame)
                if warped is None:
                    self.last_status = "Searching for 4 ArUco markers..."
                else:
                    self.last_warped = warped
                    preview_probs = self._run_cnn(warped)
                    self.last_overlay = self._render_board_overlay(
                        warped, preview_probs
                    )
                    self.last_status = (
                        "PREVIEW ONLY - press S, F, or R to load position"
                    )
            except Exception as exc:
                self.last_status = "BOARD PREVIEW ERROR"
                print(f"[PREVIEW ERROR]: {exc}")

            return None, self.board.fen()

        # Detect hands on the ORIGINAL camera frame, not the warped board.
        if self.hand_detector_failed:
            self.last_status = "HAND DETECTOR ERROR - move detection paused"
            return None, self.board.fen()

        try:
            self._refresh_board_roi(frame)
            hands = self.hand_detector.detect(frame)
        except Exception as exc:
            self.hand_detector_failed = True
            self.last_status = "HAND DETECTOR ERROR - move detection paused"
            print(f"[HAND ERROR]: {exc}")
            return None, self.board.fen()

        hand_present = self._hand_is_on_board(hands, frame.shape)

        if hand_present:
            self.hand_enter_frames += 1
            self.hand_clear_frames = 0

            # Ignore one- or two-frame false positives. Do not pause the
            # detector unless a hand is consistently present on the board.
            if self.hand_enter_frames >= 3:
                if not self.hand_active:
                    self.prev_gray = None
                    self.stable_since = None
                    self.stable_frame_count = 0
                    self.candidate_since = None
                    self.candidate_move = None
                    self.candidate_streak = 0
                    self.unmatched_since = None

                self.hand_active = True
                self.last_status = "HAND ON BOARD - move detection paused"

                if self.last_warped is not None and self.stable_probs is not None:
                    self.last_overlay = self._render_board_overlay(
                        self.last_warped, self.stable_probs
                    )

                return None, self.board.fen()
            # Before three detections, continue through visual stability checks.
        else:
            self.hand_enter_frames = 0

        if self.hand_active and hand_present:
            return None, self.board.fen()

        if self.hand_active and not hand_present:
            self.hand_clear_frames += 1

            if self.hand_clear_frames < 3:
                self.last_status = (
                    f"Confirming hand cleared... {self.hand_clear_frames}/3"
                )
                return None, self.board.fen()

            self.hand_active = False
            self.hand_clear_frames = 0
            self.settle_frames = 0
            self.candidate_move = None
            self.candidate_streak = 0
            self.prev_gray = None
            self.stable_since = None
            self.stable_frame_count = 0
            self.candidate_since = None
            self.last_status = "Hand cleared - checking board"
            print("[HAND]: Cleared; checking stable board.")
            return None, self.board.fen()

        warped = self.warper.warp_board(frame)
        if warped is None:
            self.prev_gray = None
            self.settle_frames = 0
            self.candidate_move = None
            self.candidate_streak = 0
            self.last_status = "Searching for 4 ArUco markers..."
            return None, self.board.fen()

        self.last_warped = warped
        gray, grad = self._extract_gray_and_grad(warped)
        # Camera/warper dimensions can change after reconnect or recalibration.
        # Never compare incompatible buffers; re-seed the temporal baseline.
        if self.stable_gray is not None and self.stable_gray.shape != gray.shape:
            self.stable_gray = None
            self.stable_grad = None
            self.stable_probs = None
            self.prev_gray = None
            self.candidate_move = None
            self.candidate_streak = 0
            self.last_status = "Recalibrating camera frame size..."
        if self.stable_grad is not None and self.stable_grad.shape != grad.shape:
            self.stable_gray = None
            self.stable_grad = None
            self.stable_probs = None
            self.candidate_move = None
            self.candidate_streak = 0
            self.last_status = "Recalibrating camera frame size..."

        frame_stable, motion_score = self._measure_frame_stability(gray)

        # BoardWarper's ArUco homography already normalizes the image to the
        # standard chess orientation. Do not infer orientation by permuting
        # CNN outputs: each CNN batch row corresponds to chess.square(0..63).
        if self.orientation is None:
            self._set_orientation("bottom", save=True)
        self.orientation_verified = True

        if self.stable_gray is None or self.stable_probs is None:
            raw_probs = self._run_cnn(warped)
            probs = raw_probs
            self.stable_gray = gray.copy()
            self.stable_grad = grad.copy()
            self.stable_probs = probs.copy()
            self.last_overlay = self._render_board_overlay(warped, probs)
            turn_label = "White" if self.board.turn else "Black"
            self.last_status = f"{turn_label} [{self.orientation}] | Ready"
            return None, self.board.fen()

        sq_diffs = self._square_visual_diffs(gray, grad)
        max_diff = float(np.max(sq_diffs))

        need_refresh = (
            max_diff >= 4.0
            or (time.time() - self.last_cnn_time) > 0.25
        )

        if max_diff >= 4.0 or need_refresh:
            raw_probs = self._run_cnn(warped)
            probs = raw_probs
            self.last_overlay = self._render_board_overlay(warped, probs)
        else:
            probs = self.stable_probs

        # Do not evaluate or commit a move until the warped board has remained
        # visually stable. This lets a player pick up a piece, reconsider,
        # return it, and complete a different move before any move is recorded.
        if (not frame_stable or self.stable_since is None
                or self.stable_frame_count < 2
                or (time.monotonic() - self.stable_since) < 1.5):
            self.last_status = (
                f"Waiting for stable board... motion={motion_score:.1f}"
            )
            self.last_overlay = self._render_board_overlay(warped, probs)
            return None, self.board.fen()

        # Keep this gate consistent with _search_move's 4.0 square-change
        # threshold; the former 5.0 gate discarded valid two-square moves in
        # the 4.0..5.0 range before legal-move matching could run.
        if max_diff < 4.0:
            # A low-level illumination/reflection shift may alter pixels while
            # leaving the chess pieces unchanged. Re-seed only when the CNN
            # still supports the committed identities on every changed square.
            self.candidate_move = None
            self.candidate_streak = 0
            self.candidate_since = None
            changed = [sq for sq in range(64) if float(sq_diffs[sq]) >= 1.5]
            if changed and self._matches_committed_board(probs, changed):
                self.stable_gray = gray.copy()
                self.stable_grad = grad.copy()
                self.stable_probs = probs.copy()
                self.unmatched_since = None
            elif max_diff < 2.2:
                self.stable_gray = cv2.addWeighted(
                    self.stable_gray, 0.92, gray, 0.08, 0
                )
                self.stable_grad = 0.92 * self.stable_grad + 0.08 * grad
            turn_label = "White" if self.board.turn else "Black"
            self.last_status = f"{turn_label} [{self.orientation}] | Ready"
            return None, self.board.fen()

        found_move, matched_board, score, changed_sqs = self._search_move(probs, sq_diffs)
        if found_move is None:
            self.candidate_move = None
            self.candidate_streak = 0
            self.candidate_since = None
            if self.unmatched_since is None:
                self.unmatched_since = time.monotonic()

            # If the CNN still sees the exact committed pieces on all changed
            # squares for a sustained interval, this is a lighting/reflection
            # artifact rather than a chess move. Rebase the visual reference.
            if (time.monotonic() - self.unmatched_since >= 1.2
                    and self._matches_committed_board(probs, changed_sqs)):
                self.stable_gray = gray.copy()
                self.stable_grad = grad.copy()
                self.stable_probs = probs.copy()
                self.unmatched_since = None
                self.last_overlay = self._render_board_overlay(warped, probs)
                self.last_status = "Lighting/reflection normalized | Ready"
                return None, self.board.fen()

            names = [
                chess.square_name(s)
                for s in sorted(
                    changed_sqs,
                    key=lambda sq: float(sq_diffs[sq]),
                    reverse=True
                )[:4]
            ]
            self.last_overlay = self._render_board_overlay(warped, probs)
            self.last_status = (
                f"UNMATCHED CHANGE: {', '.join(names) if names else 'checking'}"
            )
            return None, self.board.fen()

        if found_move == self.candidate_move:
            self.candidate_streak += 1
        else:
            self.candidate_move = found_move
            self.candidate_streak = 1
            self.candidate_since = time.monotonic()

        affected_now = self._affected_squares(self.board, found_move)
        self.last_overlay = self._render_board_overlay(
            warped, probs, highlight_squares=affected_now
        )

        candidate_age = (
            time.monotonic() - self.candidate_since
            if self.candidate_since is not None else 0.0
        )
        if self.candidate_streak < 3 or candidate_age < 1.5:
            self.last_status = (
                f"Confirming {found_move.uci()[:2]} -> "
                f"{found_move.uci()[2:4]} ({candidate_age:.1f}s)..."
            )
            return None, self.board.fen()

        moving_piece = self.board.piece_at(found_move.from_square)
        piece_name = PIECE_FULL_NAMES.get(moving_piece.piece_type, "Piece") if moving_piece else "Piece"
        turn_label = "White" if self.board.turn else "Black"
        uci = found_move.uci()
        san = self.board.san(found_move)

        captured_square, captured_piece = self._capture_square_and_piece(
            self.board, found_move
        )
        captured_name = (
            PIECE_FULL_NAMES.get(captured_piece.piece_type, "Piece")
            if captured_piece else None
        )
        captured_color = (
            "White" if captured_piece.color == chess.WHITE else "Black"
        ) if captured_piece else None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self.board.push(found_move)
        self.stable_gray = gray.copy()
        self.stable_grad = grad.copy()
        self.stable_probs = probs.copy()
        self.last_confirmed_move = found_move
        self.candidate_move = None
        self.candidate_streak = 0
        self.candidate_since = None
        self.unmatched_since = None
        self.settle_frames = 0
        self.stable_since = time.monotonic()
        self.stable_frame_count = 0
        if captured_piece is not None:
            capture_suffix = (
                f" CAPTURE: {turn_label} {piece_name} captured "
                f"{captured_color} {captured_name} on "
                f"{chess.square_name(captured_square)}"
            )
            self.last_status = (
                f"CAPTURE: {turn_label} {piece_name} took "
                f"{captured_color} {captured_name} on "
                f"{chess.square_name(captured_square)}"
            )
        else:
            capture_suffix = ""
            self.last_status = (
                f"MOVED: {turn_label} {piece_name} "
                f"{uci[:2]}->{uci[2:4]}"
            )

        print(
            f"[LIVE MOVE #{len(self.move_logs) + 1}]: {turn_label} {piece_name} "
            f"{uci[:2]} -> {uci[2:4]}{capture_suffix} "
            f"(SAN={san}, score={score:.2f}, {latency_ms:.0f}ms)"
        )
        self.move_logs.append({
            "move_number": len(self.move_logs) + 1,
            "turn": turn_label,
            "piece": piece_name,
            "uci": uci,
            "san": san,
            "captured_piece": captured_name,
            "captured_color": captured_color,
            "captured_square": (
                chess.square_name(captured_square)
                if captured_square is not None else None
            ),
            "captured_by": turn_label if captured_piece is not None else None,
            "is_capture": captured_piece is not None,
            "gain": round(score, 3),
            "score": round(score, 3),
            "latency_ms": round(latency_ms, 1),
            "fen_after": self.board.fen(),
        })
        return (uci, turn_label, piece_name, captured_name, captured_color), self.board.fen()

def build_dashboard_frame(
    raw_frame,
    detector: HybridLiveDetector,
    cam_fps: float,
    robot_status: str,
    vision_status: str,
    mic_on: bool,
):
    W, H = 1180, 640
    canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)

    # --- Top Bar ---
    cv2.rectangle(canvas, (0, 0), (W, 50), (30, 22, 18), -1)
    cv2.line(canvas, (0, 50), (W, 50), CARD_BORDER, 1)
    cv2.putText(canvas, "ALPHA MINI // CHESSBOARD PERCEPTION", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT_PRIMARY, 2, cv2.LINE_AA)

    mic_text = "MIC ON" if mic_on else "MIC OFF"
    mic_col = ACCENT_GREEN if mic_on else TEXT_MUTED
    draw_badge(canvas, mic_text, (655, 31), font_scale=0.44, fg=mic_col, bg=(42, 32, 28), pad_x=8, pad_y=5, thickness=1)

    fps_col = ACCENT_GREEN if cam_fps >= 5.0 else ACCENT_AMBER
    draw_badge(canvas, f"RTSP {cam_fps:.0f} FPS", (770, 31), font_scale=0.44, fg=fps_col, bg=(42, 32, 28), pad_x=8, pad_y=5, thickness=1)
    rob_col = ACCENT_GREEN if robot_status.startswith("USB ADB") else ACCENT_GOLD
    draw_badge(canvas, robot_status, (925, 31), font_scale=0.44, fg=rob_col, bg=(42, 32, 28), pad_x=8, pad_y=5, thickness=1)

    # --- Card 1: Left Alpha Mini Eye Camera Feed (320 x 526) ---
    c1_x, c1_y, c1_w, c1_h = 16, 64, 320, 526
    cv2.rectangle(canvas, (c1_x, c1_y), (c1_x + c1_w, c1_y + c1_h), CARD_BG, -1)
    cv2.rectangle(canvas, (c1_x, c1_y), (c1_x + c1_w, c1_y + c1_h), CARD_BORDER, 1)
    cv2.putText(canvas, "ALPHA MINI RTSP CAMERA", (c1_x + 12, c1_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_MUTED, 1, cv2.LINE_AA)

    if raw_frame is not None:
        dh, dw = raw_frame.shape[:2]
        box_w, box_h = c1_w - 20, c1_h - 44
        sc = min(box_w / dw, box_h / dh)
        nw, nh = int(dw * sc), int(dh * sc)
        resized = cv2.resize(raw_frame, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = c1_x + 10 + (box_w - nw) // 2
        oy = c1_y + 34 + (box_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
    else:
        cv2.putText(canvas, vision_status[:34], (c1_x + 22, c1_y + 265), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ACCENT_GOLD, 1, cv2.LINE_AA)

    # --- Card 2: Center Warped Board & Vision Overlay (510 x 526) ---
    c2_x, c2_y, c2_w, c2_h = 350, 64, 510, 526
    cv2.rectangle(canvas, (c2_x, c2_y), (c2_x + c2_w, c2_y + c2_h), CARD_BG, -1)
    cv2.rectangle(canvas, (c2_x, c2_y), (c2_x + c2_w, c2_y + c2_h), CARD_BORDER, 1)
    orient_tag = (detector.orientation or "AUTO").upper()
    cv2.putText(canvas, f"LIVE CNN PREDICTIONS (NOT COMMITTED)  [{orient_tag}]", (c2_x + 14, c2_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_MUTED, 1, cv2.LINE_AA)

    if detector.last_overlay is not None:
        board_vis = cv2.resize(detector.last_overlay, (482, 482), interpolation=cv2.INTER_AREA)
        canvas[c2_y + 34:c2_y + 516, c2_x + 14:c2_x + 496] = board_vis
    else:
        cv2.putText(canvas, "Aim Alpha Mini at the 4 ArUco markers...", (c2_x + 82, c2_y + 265), cv2.FONT_HERSHEY_SIMPLEX, 0.50, ACCENT_GOLD, 1, cv2.LINE_AA)

    # --- Card 3: Right Match Engine & Move History (290 x 526) ---
    c3_x, c3_y, c3_w, c3_h = 874, 64, 290, 526
    cv2.rectangle(canvas, (c3_x, c3_y), (c3_x + c3_w, c3_y + c3_h), CARD_BG, -1)
    cv2.rectangle(canvas, (c3_x, c3_y), (c3_x + c3_w, c3_y + c3_h), CARD_BORDER, 1)
    cv2.putText(canvas, "BOARD STATE & MOVE HISTORY", (c3_x + 14, c3_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_MUTED, 1, cv2.LINE_AA)

    status_str = detector.last_status[:34]
    st_col = (
        ACCENT_AMBER if "UNMATCHED" in status_str or "HAND" in status_str
        or "Waiting" in status_str
        else (ACCENT_GREEN if "MOVED" in status_str or "Ready" in status_str
              or "CAPTURE" in status_str else ACCENT_CYAN)
    )
    cv2.rectangle(canvas, (c3_x + 14, c3_y + 34), (c3_x + c3_w - 14, c3_y + 66), (26, 20, 18), -1)
    cv2.putText(canvas, status_str, (c3_x + 22, c3_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.43, st_col, 1, cv2.LINE_AA)

    mini_board = render_digital_board(detector.board, detector.last_confirmed_move, size=224)
    bx = c3_x + (c3_w - 224) // 2
    by = c3_y + 78
    canvas[by:by + 224, bx:bx + 224] = mini_board

    hy = by + 246
    cv2.putText(canvas, "RECENT MOVES", (c3_x + 14, hy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.line(canvas, (c3_x + 14, hy + 6), (c3_x + c3_w - 14, hy + 6), CARD_BORDER, 1)

    recent = detector.move_logs[-7:]
    if not recent:
        cv2.putText(canvas, "No moves recorded yet.", (c3_x + 14, hy + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
    else:
        for idx, m in enumerate(recent):
            row_y = hy + 26 + idx * 24
            who = "W" if m["turn"].startswith("White") else "B"
            col = ACCENT_CYAN if who == "W" else ACCENT_GOLD
            capture_tag = f" x{m['captured_piece']}" if m.get("captured_piece") else ""
            line = f"#{m['move_number']} [{who}] {m['piece']} {m['uci'][:2]}->{m['uci'][2:4]}{capture_tag}"
            cv2.putText(canvas, line, (c3_x + 14, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

    # --- Bottom Hotkey Bar ---
    cv2.rectangle(canvas, (0, H - 36), (W, H), (28, 20, 17), -1)
    cv2.line(canvas, (0, H - 36), (W, H - 36), CARD_BORDER, 1)
    hotkeys = [
        ("[V]", "Mic Cmds"),
        ("[T]", "Test Speaker"),
        ("[O]", "Rotate"),
        ("[S]", "Scan Setup"),
        ("[F]", "Load FEN"),
        ("[U]", "Undo"),
        ("[R]", "Reset"),
        ("[Q]", "Quit"),
    ]
    kx = 20
    for key_lbl, desc in hotkeys:
        x2, _ = draw_badge(canvas, key_lbl, (kx, H - 12), font_scale=0.40, fg=ACCENT_CYAN, bg=(45, 35, 30), pad_x=5, pad_y=3, thickness=1)
        cv2.putText(canvas, desc, (x2 + 6, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MUTED, 1, cv2.LINE_AA)
        kx = x2 + 83

    return canvas

def fit_dashboard_to_window(frame, target_w=1360, target_h=740):
    """Resize the complete dashboard to fill the popup window."""
    return cv2.resize(
        frame,
        (target_w, target_h),
        interpolation=cv2.INTER_LINEAR
    )

def run_live_vision():
    voice = AlphaMiniVoice()
    cam = AlphaMiniCamera()
    detector = None
    announced_ready = False

    win_name = "Alpha Mini Robot Chess Studio"

    # Floating popup sized exactly to the dashboard image.
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(win_name, 100, 80)

    worker_busy = threading.Event()
    result_lock = threading.Lock()
    pending_result = [None]
    last_processed_id = -1
    worker_thread = None

    def _run_step(frame_copy):
        try:
            res, _ = detector.update(frame_copy)
            if res is not None:
                with result_lock:
                    pending_result[0] = res
        finally:
            worker_busy.clear()

    try:
        # Initialize inside the protected lifecycle so startup failures
        # still reach cleanup.
        detector = HybridLiveDetector()
        voice.start()
        cam.start()

        while True:
            frame = cam.get_frame()
            frame_id, cam_fps = cam.get_stats()

            if voice.connected and not announced_ready:
                announced_ready = True
                voice.say("Alpha Mini camera and chessboard detection are ready.")

            # Handle optional voice commands from Alpha Mini's microphone
            spoken_cmd = voice.poll_voice_command()
            if spoken_cmd:
                low = spoken_cmd.lower()
                if "undo" in low:
                    undone = detector.undo_last_move()
                    if undone:
                        voice.say(f"Undid move {undone}.")
                elif "reset" in low or "new game" in low:
                    detector.reset_board()
                    voice.say("Board reset to starting position.")
                elif "rotate" in low:
                    detector.cycle_orientation()
                    voice.say("Rotated board orientation.")
            # Detect markers for the camera preview only.
            camera_display = frame.copy() if frame is not None else None
            detected_marker_ids = set()

            if camera_display is not None:
                marker_corners, marker_ids, _ = (
                    detector.warper.detector.detectMarkers(camera_display)
                )

                if marker_ids is not None:
                    detected_marker_ids = {
                        int(mid) for mid in marker_ids.flatten()
                    }
                    cv2.aruco.drawDetectedMarkers(
                        camera_display, marker_corners, marker_ids
                    )

            dashboard = build_dashboard_frame(
                camera_display,
                detector,
                cam_fps,
                voice.status_label,
                cam.status_text,
                voice.mic_enabled
            )

            # Four live ArUco indicators inside the camera panel.
            panel_y = 555
            cv2.rectangle(
                dashboard, (24, panel_y), (328, 584), (18, 18, 18), -1
            )
            cv2.putText(
                dashboard, "ARUCO:",
                (30, panel_y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.40, (230, 230, 230), 1, cv2.LINE_AA
            )

            for i, marker_id in enumerate((0, 1, 2, 3)):
                found = marker_id in detected_marker_ids
                color = (50, 220, 50) if found else (40, 40, 240)
                label = f"{marker_id} OK" if found else f"{marker_id} --"
                cv2.putText(
                    dashboard, label,
                    (90 + i * 57, panel_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    color, 2, cv2.LINE_AA
                )

            # No resize, no letterboxing, no fullscreen.
            cv2.imshow(win_name, dashboard)

            if frame is not None:
                if not worker_busy.is_set() and (frame_id != last_processed_id or detector.candidate_streak > 0):
                    last_processed_id = frame_id
                    worker_busy.set()
                    worker_thread = threading.Thread(
                        target=_run_step, args=(frame.copy(),), daemon=True
                    )
                    worker_thread.start()

                res = None
                with result_lock:
                    if pending_result[0] is not None:
                        res = pending_result[0]
                        pending_result[0] = None

                if res is not None:
                    move_uci, turn_label, piece_name, captured_name, captured_color = res
                    announcement = (
                        f"{turn_label} {piece_name} moved from {move_uci[:2]} to {move_uci[2:4]}"
                    )
                    if captured_name:
                        announcement += f", capturing the {captured_color} {captured_name}"
                    voice.say(announcement + ".")


            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("v"):
                state = voice.toggle_mic()
                print(f"[Mic]: {'ON' if state else 'OFF'}")
            elif key == ord("t"):
                voice.say("Alpha Mini speaker check complete. Ready Boss.")
            elif key == ord("o"):
                detector.cycle_orientation()
            elif key == ord("s"):
                print("\n[SETUP] Keep hands away and wait until the board is fully visible.")
                side = input("Side to move [w/b]: ").strip().lower()
                if side not in ("w", "b", "white", "black"):
                    print("[SETUP] Cancelled: enter w or b.")
                else:
                    turn = chess.WHITE if side in ("w", "white") else chess.BLACK
                    rights = input("Castling rights [KQkq or -; default -]: ").strip() or "-"
                    try:
                        setup_frames = []
                        previous_setup_id = -1
                        # Use up to five distinct fresh camera frames; skip duplicate
                        # frame IDs and retain the latest calibrated warp as fallback.
                        for _ in range(10):
                            setup_frame = cam.get_frame()
                            setup_id, _setup_fps = cam.get_stats()
                            if setup_frame is not None and setup_id != previous_setup_id:
                                warped_setup = detector.warper.warp_board(setup_frame)
                                if warped_setup is not None:
                                    setup_frames.append(warped_setup.copy())
                                    previous_setup_id = setup_id
                            if len(setup_frames) >= 5:
                                break
                            time.sleep(0.10)

                        candidate, uncertain, setup_probs = detector.estimate_position_from_camera(
                            turn, rights, setup_frames
                        )
                        print("\n[SETUP] CNN-estimated board:")
                        print(candidate)
                        if uncertain:
                            print("[SETUP] Low-confidence squares:")
                            for square_name, label, confidence, margin in uncertain:
                                print(
                                    f"  {square_name}: {label} "
                                    f"(confidence={confidence:.0%}, "
                                    f"top-2 gap={margin:.0%})"
                                )
                        if detector.last_setup_warnings:
                            print("[SETUP WARNING] Position material check:")
                            for warning in detector.last_setup_warnings:
                                print(f"  - {warning}")
                        accept = input(
                            "Compare the printed board with the physical board. Load it? [y/N]: "
                        ).strip().lower()
                        if accept == "y" and detector.last_setup_warnings:
                            print(
                                "[SETUP BLOCKED] Material is inconsistent. "
                                "Correct the highlighted piece(s) or load a verified FEN with [F]. "
                                "The current game state was not changed."
                            )
                        elif accept == "y":
                            detector.apply_loaded_position(candidate, setup_probs)
                            print("[SETUP] Position loaded. Detection will continue from this board.")
                        else:
                            print("[SETUP] Cancelled; current game state unchanged.")
                    except Exception as exc:
                        print(f"[SETUP ERROR] {exc}")
            elif key == ord("f"):
                print("\n[LOAD FEN] Paste all six FEN fields from your chess position.")
                fen = input("FEN: ").strip()
                try:
                    detector.load_fen(fen)
                    print("[LOAD FEN] Position loaded.")
                except Exception as exc:
                    print(f"[LOAD FEN ERROR] {exc}")
            elif key == ord("r"):
                detector.reset_board()
                print("Board reset to starting position.")
            elif key == ord("u"):
                undone = detector.undo_last_move()
                if undone:
                    print(f"Undid move: {undone}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        # Do not close the hand-worker pipe while the frame worker is reading it.
        if worker_thread is not None and worker_thread.is_alive():
            worker_thread.join()
        if detector is not None:
            try:
                detector.close()
            except Exception as exc:
                print(f"[CLEANUP] Detector: {exc}")

        try:
            cam.stop()
        except Exception as exc:
            print(f"[CLEANUP] Camera: {exc}")

        try:
            voice.stop()
        except Exception as exc:
            print(f"[CLEANUP] Voice: {exc}")

        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_live_vision()
