
import json
import os
import time
import cv2
import chess
from pathlib import Path
import sys
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
REPO_ROOT = VISION_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot.robot_hardware import AlphaMiniCamera

CONFIG_PATH = str(VISION_DIR / "models" / "board_config.json")


class BoardWarper:
    def __init__(self, board_size=800, pad=20):
        self.board_size = board_size
        self.sq_size = board_size // 8
        self.pad = pad
        self.inset_px = self._load_inset()
        self.last_matrix = None
        self.last_src_pts = None
        self.matrix_smoothing = 0.12

        aruco_dict = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_50
        )

        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 35
        params.adaptiveThreshWinSizeStep = 4
        params.polygonalApproxAccuracyRate = 0.05
        params.minMarkerPerimeterRate = 0.02
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.detector = cv2.aruco.ArucoDetector(
            aruco_dict, params
        )

    def _load_inset(self):
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r") as f:
                return int(json.load(f).get("inset_px", 20))
        return 20

    def save_inset(self):
        os.makedirs(VISION_DIR / "models", exist_ok=True)

        with open(CONFIG_PATH, "w") as f:
            json.dump({"inset_px": self.inset_px}, f, indent=2)

        print(f"Saved inset_px = {self.inset_px}")

    def warp_board(self, frame, draw_markers=False):
        corners, ids, _ = self.detector.detectMarkers(frame)

        required = {0, 1, 2, 3}
        id_map = {}

        if ids is not None:
            for marker_id, corner in zip(ids.flatten(), corners):
                marker_id = int(marker_id)
                if marker_id in required:
                    id_map[marker_id] = np.asarray(
                        corner, dtype=np.float32
                    ).reshape(4, 2)

        # Update perspective only when all four markers are visible.
        # Smooth marker coordinates rather than averaging homography matrices.
        if required.issubset(id_map):
            if draw_markers:
                selected_corners = [
                    corners[i]
                    for i, marker_id in enumerate(ids.flatten())
                    if int(marker_id) in required
                ]
                selected_ids = np.array(
                    [[int(marker_id)] for marker_id in ids.flatten()
                     if int(marker_id) in required],
                    dtype=np.int32
                )
                cv2.aruco.drawDetectedMarkers(
                    frame, selected_corners, selected_ids
                )

            all_points = np.vstack([id_map[i] for i in range(4)])
            center = np.mean(all_points, axis=0)

            marker_inner_corners = {}
            for marker_id in range(4):
                points = id_map[marker_id]
                distances = np.linalg.norm(points - center, axis=1)
                marker_inner_corners[marker_id] = points[
                    np.argmin(distances)
                ]

            new_src_pts = np.array([
                marker_inner_corners[0],
                marker_inner_corners[1],
                marker_inner_corners[2],
                marker_inner_corners[3]
            ], dtype=np.float32)

            # Calibrate once. Do not update the homography every frame:
            # marker jitter causes the entire warped board to shift.
            if self.last_matrix is None:
                self.last_src_pts = new_src_pts.copy()

                full_size = self.board_size + 2 * self.inset_px
                dst_pts = np.array([
                    [0, 0],
                    [full_size - 1, 0],
                    [full_size - 1, full_size - 1],
                    [0, full_size - 1]
                ], dtype=np.float32)

                self.last_matrix = cv2.getPerspectiveTransform(
                    self.last_src_pts, dst_pts
                )

        # Keep the last valid perspective while a hand hides markers.
        # Do not discard calibration just because markers are temporarily occluded.
        if self.last_matrix is None:
            return None

        full_size = self.board_size + 2 * self.inset_px
        warped_full = cv2.warpPerspective(
            frame,
            self.last_matrix,
            (full_size, full_size)
        )

        i = self.inset_px
        return warped_full[
            i:i + self.board_size,
            i:i + self.board_size
        ]

    def slice_squares(self, warped_board):
        padded = cv2.copyMakeBorder(
            warped_board,
            self.pad, self.pad,
            self.pad, self.pad,
            cv2.BORDER_REPLICATE
        )

        squares = []
        crop_size = self.sq_size + 2 * self.pad

        for sq in range(64):
            rank = chess.square_rank(sq)
            file = chess.square_file(sq)

            y1 = (7 - rank) * self.sq_size
            x1 = file * self.sq_size

            square_img = padded[
                y1:y1 + crop_size,
                x1:x1 + crop_size
            ]

            squares.append(square_img)

        return squares


if __name__ == "__main__":

    if os.environ.get("ALPHA_CHESS_ENABLE_WARP_DEBUG") != "1":
        print(
            "Set ALPHA_CHESS_ENABLE_WARP_DEBUG=1 "
            "to enable board calibration."
        )
        raise SystemExit(0)

    os.environ["QT_QPA_PLATFORM"] = "xcb"

    cam = AlphaMiniCamera()
    cam.start()

    warper = BoardWarper()

    print("Controls: [+] increase inset | [-] decrease inset")
    print("[s] save | [q] quit")

    try:
        while True:
            frame = cam.get_frame()

            if frame is None:
                continue

            display = frame.copy()

            warped = warper.warp_board(
                display, draw_markers=True
            )

            cv2.imshow("1. Alpha Mini Raw Camera", display)

            if warped is not None:
                grid = warped.copy()

                for i in range(1, 8):
                    cv2.line(
                        grid, (i * 100, 0),
                        (i * 100, 800), (0, 255, 0), 1
                    )

                    cv2.line(
                        grid, (0, i * 100),
                        (800, i * 100), (0, 255, 0), 1
                    )

                cv2.putText(
                    grid, "a8",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

                cv2.putText(
                    grid, "h1",
                    (750, 785),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

                cv2.imshow(
                    "2. Calibrated 8x8 Grid", grid
                )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("+"), ord("=")):
                warper.inset_px += 2
                print("Inset:", warper.inset_px)

            elif key == ord("-"):
                warper.inset_px = max(
                    0, warper.inset_px - 2
                )
                print("Inset:", warper.inset_px)

            elif key == ord("s"):
                warper.save_inset()

            elif key == ord("q"):
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()
