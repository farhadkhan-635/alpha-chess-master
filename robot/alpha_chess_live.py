"""Unified live runtime connecting Alpha Mini physical perception with the chess engine & web dashboard.

This module bridges:
  1. ``robot.robot_hardware`` (AlphaMiniCamera RTSP stream + AlphaMiniVoice Edge-TTS/ADB SDK)
  2. ``vision.move_detector`` (HybridLiveDetector: ArUco warp + ResNet-18 CNN + MediaPipe hand gate)
  3. ``chess_engine`` & ``neural_model`` via ``dashboard`` (ThreadingHTTPServer + DashboardApp)

None of the underlying engine, neural, dashboard, hardware, or vision modules are modified;
this coordinator orchestrates them together while keeping ``detector.board`` and ``DashboardApp.game``
strictly synchronized with the physical wooden chessboard at every ply.

Usage (from repository root):
    ./.venv/bin/python -m robot.alpha_chess_live
    ./.venv/bin/python -m robot.alpha_chess_live --human white --brain engine --depth 4 --port 8765
    ./.venv/bin/python -m robot.alpha_chess_live --mode coach
    ./.venv/bin/python -m robot.alpha_chess_live --check
"""
from __future__ import annotations

import argparse
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import robot_hardware FIRST so PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
# and low-latency OPENCV_FFMPEG_CAPTURE_OPTIONS are set before protobuf/cv2 load.
from robot.robot_hardware import ADB_SERIAL, AlphaMiniCamera, AlphaMiniVoice  # noqa: E402

import chess  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dashboard.api import DashboardApp  # noqa: E402
from dashboard.server import STATIC, make_handler  # noqa: E402
from vision.move_detector import (  # noqa: E402
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GOLD,
    ACCENT_GREEN,
    BG_DARK,
    CARD_BG,
    CARD_BORDER,
    PIECE_FULL_NAMES,
    TEXT_MUTED,
    TEXT_PRIMARY,
    HybridLiveDetector,
    build_dashboard_frame,
    draw_badge,
)


LIVE_SYNC_SCRIPT = b"""
<script>
/* Live physical-board auto-sync injected by robot.alpha_chess_live */
(() => {
  let lastRev = null, lastFen = null, lastAnalysisDone = null;
  async function syncPhysicalBoard() {
    if (!window.__ACM || window.__ACM.S.running) return;
    try {
      const S = window.__ACM.S;
      const st = await window.__ACM.api('/api/state');
      const A = await window.__ACM.api('/api/analysis');
      const aKey = A ? (A.state + ':' + (A.revision ?? '') + ':' + (A.completed_depth ?? '')) : '';
      if (st.revision !== lastRev || st.fen !== lastFen || aKey !== lastAnalysisDone) {
        lastRev = st.revision;
        lastFen = st.fen;
        lastAnalysisDone = aKey;
        S.st = st;
        if (A && A.state !== 'none') S.A = A;
        try {
          S.evalData = await window.__ACM.api('/api/eval');
          const fill = document.querySelector('#evalbar-fill');
          if (fill && S.evalData) {
            const frac = 1 / (1 + Math.exp(-S.evalData.final_white / 250));
            fill.style.height = (100 * frac).toFixed(1) + '%';
          }
        } catch (_) {}
        const hintBox = document.querySelector('#p-hint');
        if (hintBox) hintBox.dispatchEvent(new Event('change'));
      }
    } catch (_) {}
  }
  setInterval(syncPhysicalBoard, 750);
})();
</script>
"""


def create_live_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    app: DashboardApp | None = None,
) -> tuple[ThreadingHTTPServer, DashboardApp]:
    """Start the standard Dashboard HTTP server with non-invasive live browser board polling."""
    app = app or DashboardApp()
    base_handler = make_handler(app)
    index_bytes = (STATIC / "index.html").read_bytes()
    if b"</body>" in index_bytes:
        patched_index = index_bytes.replace(b"</body>", LIVE_SYNC_SCRIPT + b"\n</body>", 1)
    else:
        patched_index = index_bytes + LIVE_SYNC_SCRIPT

    class LiveDashboardHandler(base_handler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, patched_index, "text/html; charset=utf-8")
                return
            super().do_GET()

    return ThreadingHTTPServer((host, port), LiveDashboardHandler), app


class DashboardBridge:
    """Thread-safe HTTP client talking to the local DashboardApp server."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def get(self, path: str) -> dict:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def post(self, path: str, payload: dict | None = None) -> dict:
        raw = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def state(self) -> dict:
        return self.get("/api/state")

    def new_game(self, color: str = "white", fen: str | None = None) -> dict:
        body: dict = {"color": color}
        if fen:
            body["fen"] = fen
        return self.post("/api/new", body)

    def load_fen(self, fen: str) -> dict:
        return self.post("/api/fen", {"fen": fen})

    def move(self, uci: str) -> dict:
        return self.post("/api/move", {"uci": uci})

    def undo(self) -> dict:
        return self.post("/api/undo", {})

    def cancel(self) -> dict:
        return self.post("/api/cancel", {})

    def evaluation(self) -> dict:
        return self.get("/api/eval")

    def neural_suggest(self) -> dict:
        return self.post("/api/neural-suggest", {})

    def run_engine_analysis(self, depth: int = 4, time_ms: int | None = None, trace: bool = True) -> dict:
        body: dict = {"depth": depth, "trace": trace, "trace_max_ply": min(depth, 4)}
        if time_ms:
            body["time_ms"] = time_ms
        self.post("/api/analyze", body)
        while True:
            res = self.get("/api/analysis")
            if res.get("state") != "running":
                return res
            time.sleep(0.08)


def describe_move_for_speech(board_before: chess.Board, move: chess.Move) -> str:
    """Build a natural, unambiguous spoken description of a chess move."""
    turn_label = "White" if board_before.turn == chess.WHITE else "Black"
    if board_before.is_kingside_castling(move):
        return f"{turn_label} castles kingside, King {chess.square_name(move.from_square)} to {chess.square_name(move.to_square)}"
    if board_before.is_queenside_castling(move):
        return f"{turn_label} castles queenside, King {chess.square_name(move.from_square)} to {chess.square_name(move.to_square)}"

    mover = board_before.piece_at(move.from_square)
    piece_name = PIECE_FULL_NAMES.get(mover.piece_type, "Piece") if mover else "Piece"
    src = chess.square_name(move.from_square)
    dst = chess.square_name(move.to_square)
    phrase = f"{turn_label} {piece_name} from {src} to {dst}"

    if board_before.is_en_passant(move):
        opp = "Black" if board_before.turn == chess.WHITE else "White"
        phrase += f", capturing {opp} Pawn en passant"
    elif board_before.is_capture(move):
        victim = board_before.piece_at(move.to_square)
        if victim is not None:
            v_color = "White" if victim.color == chess.WHITE else "Black"
            v_name = PIECE_FULL_NAMES.get(victim.piece_type, "Piece")
            phrase += f", capturing the {v_color} {v_name}"

    if move.promotion:
        promo_name = PIECE_FULL_NAMES.get(move.promotion, "Queen")
        phrase += f", promoting to {promo_name}"

    return phrase


class AlphaChessCoordinator:
    """Synchronizes physical board perception, classical engine, neural ranker, and Alpha Mini voice."""

    def __init__(
        self,
        bridge: DashboardBridge,
        voice: AlphaMiniVoice,
        human_color: str = "white",
        mode: str = "vs_robot",
        brain: str = "engine",
        depth: int = 4,
        time_ms: int | None = None,
    ):
        self.bridge = bridge
        self.voice = voice
        self.human_color = human_color if human_color in ("white", "black") else "white"
        self.mode = mode if mode in ("vs_robot", "coach") else "vs_robot"
        self.brain = brain if brain in ("engine", "neural") else "engine"
        self.depth = max(1, min(int(depth), 12))
        self.time_ms = time_ms

        self._lock = threading.RLock()
        self.thinking = False
        self.pending_robot_move: dict | None = None
        self.last_engine_summary: str = "Ready - waiting for physical board move."
        self.last_neural_summary: str = "ChessMoveNet ready."
        self.last_eval_cp: int | None = 0
        self._generation = 0

        self.bridge.new_game(color=self.human_color)

    @property
    def robot_turn_bool(self) -> bool:
        """chess.WHITE (True) if Alpha Mini plays White, chess.BLACK (False) if Alpha Mini plays Black."""
        return chess.BLACK if self.human_color == "white" else chess.WHITE

    def is_robot_turn(self, board: chess.Board) -> bool:
        return self.mode == "vs_robot" and board.turn == self.robot_turn_bool and not board.is_game_over()

    def reset_game(self, detector: HybridLiveDetector, fen: str | None = None) -> None:
        with self._lock:
            self._generation += 1
            self.thinking = False
            self.pending_robot_move = None
            try:
                self.bridge.cancel()
            except Exception:
                pass
            if fen:
                detector.load_fen(fen)
                self.bridge.new_game(color=self.human_color, fen=fen)
                self.last_engine_summary = "Custom FEN position loaded."
            else:
                detector.reset_board()
                self.bridge.new_game(color=self.human_color)
                self.last_engine_summary = "New game started."
            self.last_neural_summary = "ChessMoveNet ready."

        self.maybe_start_robot_turn(detector.board.copy())

    def sync_loaded_board(self, board: chess.Board) -> None:
        with self._lock:
            self._generation += 1
            self.thinking = False
            self.pending_robot_move = None
            try:
                self.bridge.cancel()
            except Exception:
                pass
            self.bridge.new_game(color=self.human_color, fen=board.fen())
            self.last_engine_summary = "Camera-scanned board synced to engine & dashboard."
        self.maybe_start_robot_turn(board.copy())

    def undo_move(self, detector: HybridLiveDetector) -> str | None:
        with self._lock:
            self._generation += 1
            self.thinking = False
            self.pending_robot_move = None
            try:
                self.bridge.cancel()
            except Exception:
                pass
            undone = detector.undo_last_move()
            if undone:
                try:
                    self.bridge.undo()
                except Exception:
                    self.bridge.load_fen(detector.board.fen())
                self.last_engine_summary = f"Undid move {undone}."
            return undone

    def toggle_brain(self) -> str:
        with self._lock:
            self.brain = "neural" if self.brain == "engine" else "engine"
            label = "Classical Alpha-Beta Engine" if self.brain == "engine" else "ChessMoveNet Neural Ranker"
            self.last_engine_summary = f"Switched AI move brain to {label}."
            return self.brain

    def toggle_mode(self, current_board: chess.Board) -> str:
        with self._lock:
            self._generation += 1
            self.pending_robot_move = None
            self.thinking = False
            self.mode = "coach" if self.mode == "vs_robot" else "vs_robot"
            self.last_engine_summary = (
                "Mode: 2-Player Coach (evaluates every move)."
                if self.mode == "coach"
                else f"Mode: Human ({self.human_color.title()}) vs Alpha Mini."
            )
            mode = self.mode
        if mode == "vs_robot":
            self.maybe_start_robot_turn(current_board.copy())
        return mode

    def swap_human_color(self, current_board: chess.Board) -> str:
        with self._lock:
            self._generation += 1
            self.pending_robot_move = None
            self.thinking = False
            self.human_color = "black" if self.human_color == "white" else "white"
            self.last_engine_summary = (
                f"Human plays {self.human_color.title()} | Alpha Mini plays "
                f"{'Black' if self.human_color == 'white' else 'White'}."
            )
            color = self.human_color
        self.maybe_start_robot_turn(current_board.copy())
        return color

    def request_spoken_hint(self, current_board: chess.Board) -> None:
        with self._lock:
            if self.thinking:
                return
            if current_board.is_game_over():
                self.voice.say("The game is already over.")
                return
            gen = self._generation
            self.thinking = True
            self.last_engine_summary = "Computing coaching hint (Classical + Neural)..."
        threading.Thread(
            target=self._hint_worker,
            args=(current_board.copy(), gen),
            daemon=True,
        ).start()

    def maybe_start_robot_turn(self, current_board: chess.Board, human_prefix: str = "") -> None:
        with self._lock:
            if not self.is_robot_turn(current_board):
                return
            if self.thinking or self.pending_robot_move is not None:
                return
            gen = self._generation
            self.thinking = True
            self.last_engine_summary = "Alpha Mini is thinking..."
        threading.Thread(
            target=self._robot_turn_worker,
            args=(current_board.copy(), gen, human_prefix),
            daemon=True,
        ).start()

    def on_physical_move(
        self,
        res_tuple: tuple,
        board_after_fen: str,
    ) -> None:
        """Handle a confirmed legal move from HybridLiveDetector."""
        move_uci, turn_label, piece_name, captured_name, captured_color = res_tuple
        human_announcement = f"{turn_label} {piece_name} moved from {move_uci[:2]} to {move_uci[2:4]}"
        if captured_name:
            human_announcement += f", capturing the {captured_color} {captured_name}"

        with self._lock:
            self._generation += 1
            gen = self._generation
            expected = self.pending_robot_move
            self.pending_robot_move = None
            self.thinking = False

        # Sync the confirmed physical move into DashboardApp so engine, browser, and vision share 1 FEN.
        try:
            self.bridge.move(move_uci)
        except Exception:
            self.bridge.load_fen(board_after_fen)

        try:
            ev = self.bridge.evaluation()
            with self._lock:
                self.last_eval_cp = ev.get("final_white")
        except Exception:
            pass

        board_after = chess.Board(board_after_fen)

        # 1. Check terminal outcomes (checkmate / stalemate / draw)
        if board_after.is_game_over():
            outcome = board_after.outcome()
            if board_after.is_checkmate():
                winner = "White" if outcome and outcome.winner == chess.WHITE else "Black"
                msg = f"{human_announcement}. Checkmate! {winner} wins the game!"
                self.voice.say(msg)
            elif board_after.is_stalemate():
                msg = f"{human_announcement}. Stalemate! The game is a draw."
                self.voice.say(msg)
            else:
                msg = f"{human_announcement}. Game drawn."
                self.voice.say(msg)
            with self._lock:
                self.last_engine_summary = f"GAME OVER: {msg}"
            return

        # 2. Was this physical move executing Alpha Mini's announced move on the board?
        if expected is not None:
            if move_uci == expected["uci"]:
                your_color = self.human_color.title()
                if board_after.is_check():
                    reply = f"Check! Your turn as {your_color}."
                else:
                    reply = f"Board updated. Your turn as {your_color}."
                with self._lock:
                    self.last_engine_summary = (
                        f"Robot move {expected['san']} ({move_uci}) confirmed on board. Your turn ({your_color})!"
                    )
                self.voice.say(reply)
                return
            else:
                # Human moved a different legal move during robot's turn; stay synced and warn clearly.
                warn = (
                    f"Note: {move_uci[:2]} to {move_uci[2:4]} was played instead of my move "
                    f"{expected['uci'][:2]} to {expected['uci'][2:4]}. Your turn, or press U to undo."
                )
                with self._lock:
                    self.last_engine_summary = (
                        f"Played {move_uci} (instead of {expected['uci']}). Synced; press [U] to undo if unintended."
                    )
                self.voice.say(warn)
                # If after this move it's somehow still robot's turn, fall through; otherwise return.
                if not self.is_robot_turn(board_after):
                    return

        # 3. Coach mode: evaluate every move and announce commentary
        if self.mode == "coach":
            with self._lock:
                self.thinking = True
                self.last_engine_summary = f"Coach analyzing after {move_uci}..."
            threading.Thread(
                target=self._coach_commentary_worker,
                args=(board_after.copy(), gen, human_announcement),
                daemon=True,
            ).start()
            return

        # 4. Human vs Robot mode: if it is now Alpha Mini's turn, compute and announce reply!
        if self.is_robot_turn(board_after):
            self.maybe_start_robot_turn(board_after, human_prefix=human_announcement)
        else:
            self.voice.say(human_announcement + ".")

    def _query_brains(self, board: chess.Board) -> tuple[dict | None, dict | None]:
        neural_res = None
        engine_res = None
        try:
            neural_res = self.bridge.neural_suggest()
        except Exception as exc:
            print(f"[Neural Suggest Warning]: {exc}")
        try:
            engine_res = self.bridge.run_engine_analysis(
                depth=self.depth,
                time_ms=self.time_ms,
                trace=True,
            )
        except Exception as exc:
            print(f"[Classical Engine Warning]: {exc}")
        return engine_res, neural_res

    def _format_neural_summary(self, neural_res: dict | None) -> str:
        if not neural_res or not neural_res.get("recommendations"):
            return "ChessMoveNet: no legal moves"
        top = neural_res["recommendations"][:3]
        parts = [f"{r['rank']}.{r['san']}({r['score']:+.2f})" for r in top]
        return "Neural Top-3: " + "  ".join(parts)

    def _robot_turn_worker(self, board: chess.Board, gen: int, human_prefix: str) -> None:
        engine_res, neural_res = self._query_brains(board)

        with self._lock:
            if gen != self._generation:
                return
            self.thinking = False
            self.last_neural_summary = self._format_neural_summary(neural_res)

            chosen_uci = None
            score_text = ""
            source_label = "Classical Engine"

            if self.brain == "neural" and neural_res and neural_res.get("recommendations"):
                top1 = neural_res["recommendations"][0]
                chosen_uci = top1["uci"]
                score_text = f"neural {top1['score']:+.2f}"
                source_label = "ChessMoveNet"
            elif engine_res and engine_res.get("best_move"):
                chosen_uci = engine_res["best_move"]
                score_text = engine_res.get("score_text") or ""
                source_label = f"Engine d{engine_res.get('completed_depth', self.depth)}"
            elif neural_res and neural_res.get("recommendations"):
                top1 = neural_res["recommendations"][0]
                chosen_uci = top1["uci"]
                score_text = f"neural {top1['score']:+.2f}"
                source_label = "ChessMoveNet"

            if not chosen_uci:
                self.last_engine_summary = "No legal move available."
                return

            move = chess.Move.from_uci(chosen_uci)
            if move not in board.legal_moves:
                self.last_engine_summary = f"Rejected illegal suggestion {chosen_uci}."
                return

            san = board.san(move)
            spoken_move = describe_move_for_speech(board, move)
            board_after = board.copy()
            board_after.push(move)
            gives_check = board_after.is_check()
            gives_mate = board_after.is_checkmate()

            self.pending_robot_move = {
                "uci": chosen_uci,
                "san": san,
                "spoken": spoken_move,
                "score_text": score_text,
                "source": source_label,
                "gives_check": gives_check,
                "gives_mate": gives_mate,
            }
            self.last_engine_summary = (
                f"ALPHA MINI PLAYS: {san} ({chosen_uci[:2]}->{chosen_uci[2:4]}) [{source_label} {score_text}] "
                f">> MOVE ON PHYSICAL BOARD <<"
            )

        prefix = f"{human_prefix}. " if human_prefix else ""
        check_tail = " Check!" if gives_check and not gives_mate else (" Checkmate!" if gives_mate else "")
        speech = f"{prefix}My move is {spoken_move}.{check_tail} Please move my piece on the board."
        print(f"[ALPHA MINI ENGINE]: {san} ({chosen_uci}) | {source_label} {score_text}")
        self.voice.say(speech)

    def _coach_commentary_worker(self, board: chess.Board, gen: int, human_prefix: str) -> None:
        engine_res, neural_res = self._query_brains(board)
        with self._lock:
            if gen != self._generation:
                return
            self.thinking = False
            self.last_neural_summary = self._format_neural_summary(neural_res)

            best_uci = engine_res.get("best_move") if engine_res else None
            score_text = (engine_res.get("score_text") or "0.00") if engine_res else "0.00"
            if best_uci:
                mv = chess.Move.from_uci(best_uci)
                best_san = board.san(mv) if mv in board.legal_moves else best_uci
                best_spoken = describe_move_for_speech(board, mv) if mv in board.legal_moves else best_uci
                self.last_engine_summary = (
                    f"Coach Eval: {score_text} | Best next: {best_san} ({best_uci[:2]}->{best_uci[2:4]})"
                )
                speech = f"{human_prefix}. Best reply is {best_spoken}."
            else:
                self.last_engine_summary = f"Coach Eval: {score_text}"
                speech = f"{human_prefix}."
        self.voice.say(speech)

    def _hint_worker(self, board: chess.Board, gen: int) -> None:
        engine_res, neural_res = self._query_brains(board)
        with self._lock:
            if gen != self._generation:
                return
            self.thinking = False
            self.last_neural_summary = self._format_neural_summary(neural_res)

            parts = []
            if engine_res and engine_res.get("best_move"):
                mv = chess.Move.from_uci(engine_res["best_move"])
                san = board.san(mv)
                spoken = describe_move_for_speech(board, mv)
                sc = engine_res.get("score_text") or ""
                self.last_engine_summary = f"Hint: {san} ({mv.uci()[:2]}->{mv.uci()[2:4]}) | Score {sc}"
                parts.append(f"Classical engine recommends {spoken}")
            if neural_res and neural_res.get("recommendations"):
                top1 = neural_res["recommendations"][0]
                if not engine_res or top1["uci"] != engine_res.get("best_move"):
                    nmv = chess.Move.from_uci(top1["uci"])
                    parts.append(f"Neural model also likes {describe_move_for_speech(board, nmv)}")
        if parts:
            self.voice.say("Coach hint: " + ", and ".join(parts) + ".")


def append_engine_hud_strip(
    base_dashboard: np.ndarray,
    coordinator: AlphaChessCoordinator,
    web_url: str,
) -> np.ndarray:
    """Extend the 1180x640 perception HUD with a 96px live Engine + Neural + Dashboard status footer."""
    h, w = base_dashboard.shape[:2]
    strip_h = 96
    out = np.full((h + strip_h, w, 3), BG_DARK, dtype=np.uint8)
    out[:h, :] = base_dashboard

    y0 = h
    cv2.rectangle(out, (16, y0 + 4), (w - 16, y0 + strip_h - 8), CARD_BG, -1)
    border_col = ACCENT_GOLD if coordinator.pending_robot_move else CARD_BORDER
    border_th = 2 if coordinator.pending_robot_move else 1
    cv2.rectangle(out, (16, y0 + 4), (w - 16, y0 + strip_h - 8), border_col, border_th)

    with coordinator._lock:
        mode_tag = (
            f"VS ROBOT (YOU: {coordinator.human_color.upper()})"
            if coordinator.mode == "vs_robot"
            else "2P COACH MODE"
        )
        brain_tag = (
            f"CLASSICAL ENGINE (d={coordinator.depth})"
            if coordinator.brain == "engine"
            else "CHESSMOVENET NEURAL"
        )
        thinking = coordinator.thinking
        pending = dict(coordinator.pending_robot_move) if coordinator.pending_robot_move else None
        eng_line = coordinator.last_engine_summary
        neu_line = coordinator.last_neural_summary

    x_end, _ = draw_badge(
        out, mode_tag, (28, y0 + 27), font_scale=0.42, fg=ACCENT_CYAN, bg=(26, 20, 18), pad_x=7, pad_y=4
    )
    x_end, _ = draw_badge(
        out, f"BRAIN: {brain_tag}", (x_end + 12, y0 + 27), font_scale=0.42, fg=ACCENT_GREEN, bg=(26, 20, 18), pad_x=7, pad_y=4
    )
    draw_badge(
        out, f"WEB UI: {web_url}", (w - 310, y0 + 27), font_scale=0.41, fg=TEXT_PRIMARY, bg=(26, 20, 18), pad_x=7, pad_y=4
    )

    msg_col = ACCENT_GOLD if pending else (ACCENT_AMBER if thinking else ACCENT_GREEN)
    cv2.putText(
        out,
        eng_line[:112],
        (28, y0 + 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        msg_col,
        1 if not pending else 2,
        cv2.LINE_AA,
    )

    cv2.putText(
        out,
        f"{neu_line}   |   Extra Keys: [H] Hint   [B] Switch Brain   [M] Mode   [C] Swap Side",
        (28, y0 + 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    return out


def run_preflight_check(adb_serial: str = ADB_SERIAL) -> int:
    """Verify models, MediaPipe bridge, classical engine, neural ranker, HTTP dashboard, and ADB status."""
    print("=" * 68)
    print("ALPHA CHESS MASTER - FULL SYSTEM PRE-FLIGHT CHECK")
    print("=" * 68)

    # 1. Vision + MediaPipe Hand Worker
    det = HybridLiveDetector()
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    hands = det.hand_detector.detect(dummy)
    det.close()
    print(f"[PASS] Vision ResNet-18 (13 classes) & MediaPipe HandLandmarker subprocess (hands={len(hands)})")

    # 2. Dashboard HTTP Server + Classical Engine + ChessMoveNet
    server, _ = create_live_dashboard_server("127.0.0.1", 0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        bridge = DashboardBridge(f"http://127.0.0.1:{port}")
        bridge.new_game("white")
        bridge.move("e2e4")
        eng = bridge.run_engine_analysis(depth=3, trace=True)
        neu = bridge.neural_suggest()
        ev = bridge.evaluation()
        print(
            f"[PASS] Classical Engine (depth={eng['completed_depth']}, best={eng['best_move_san']}, "
            f"score={eng['score_text']}, nodes={eng['nodes'] + eng['qnodes']})"
        )
        top1 = neu["recommendations"][0]
        print(f"[PASS] Neural ChessMoveNet (top1={top1['san']} [{top1['uci']}], score={top1['score']:+.4f})")
        print(f"[PASS] Live Web Dashboard HTTP API & Tapered Evaluator (cp={ev['final_white']:+d})")
    finally:
        server.shutdown()
        server.server_close()

    # 3. ADB / Alpha Mini Hardware check (informational so offline check exits 0)
    try:
        res = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=3)
        devices = [
            line.split()[0]
            for line in res.stdout.splitlines()
            if len(line.split()) >= 2 and line.split()[1] == "device"
        ]
        if adb_serial in devices:
            print(f"[READY] Alpha Mini robot detected over USB ADB ({adb_serial})!")
        else:
            print(
                f"[INFO] Alpha Mini USB ADB ({adb_serial}) not plugged in yet "
                f"(connected ADB devices: {devices or 'none'}). Plug in robot before starting live camera."
            )
    except Exception as exc:
        print(f"[WARN] Could not query adb devices: {exc}")

    print("=" * 68)
    print("ALL SOFTWARE SUBSYSTEMS VERIFIED & CONNECTED!")
    print("=" * 68)
    return 0


def run_integrated_system(args) -> int:
    if args.check:
        return run_preflight_check(args.adb_serial)

    server, app = create_live_dashboard_server(args.host, args.port)
    actual_port = server.server_address[1]
    web_url = f"http://{args.host}:{actual_port}"
    server_thread = threading.Thread(target=server.serve_forever, name="DashboardHTTP", daemon=True)
    server_thread.start()
    print(f"[Web Dashboard] Live at {web_url}/")

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"{web_url}/")).start()

    bridge = DashboardBridge(web_url)
    voice = AlphaMiniVoice(adb_serial=args.adb_serial)
    cam = AlphaMiniCamera(adb_serial=args.adb_serial)
    detector: HybridLiveDetector | None = None
    announced_ready = False

    win_name = "Alpha Chess Master // Live Robot Studio"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(win_name, 80, 50)

    worker_busy = threading.Event()
    result_lock = threading.Lock()
    pending_detection: list = [None]
    last_processed_id = -1
    worker_thread: threading.Thread | None = None

    def _run_step(frame_copy):
        try:
            res, fen_after = detector.update(frame_copy)
            if res is not None:
                with result_lock:
                    pending_detection[0] = (res, fen_after)
        finally:
            worker_busy.clear()

    try:
        detector = HybridLiveDetector()
        coordinator = AlphaChessCoordinator(
            bridge=bridge,
            voice=voice,
            human_color=args.human,
            mode=args.mode,
            brain=args.brain,
            depth=args.depth,
            time_ms=int(args.time * 1000) if args.time else None,
        )

        voice.start()
        cam.start()

        # If Human chose Black, Alpha Mini plays White on move 1 automatically.
        coordinator.maybe_start_robot_turn(detector.board.copy())

        while True:
            frame = cam.get_frame()
            frame_id, cam_fps = cam.get_stats()

            if voice.connected and not announced_ready:
                announced_ready = True
                if coordinator.mode == "vs_robot":
                    voice.say(f"Alpha Chess Master ready. You play {coordinator.human_color}.")
                else:
                    voice.say("Alpha Chess Master coach mode is ready.")

            # Handle optional voice commands from Alpha Mini's microphone
            spoken_cmd = voice.poll_voice_command()
            if spoken_cmd:
                low = spoken_cmd.lower()
                if "undo" in low:
                    undone = coordinator.undo_move(detector)
                    if undone:
                        voice.say(f"Undid move {undone}.")
                elif "reset" in low or "new game" in low:
                    coordinator.reset_game(detector)
                    voice.say("Board reset to starting position.")
                elif "rotate" in low:
                    detector.cycle_orientation()
                    voice.say("Rotated board orientation.")
                elif "hint" in low or "help" in low or "suggest" in low:
                    coordinator.request_spoken_hint(detector.board.copy())

            camera_display = frame.copy() if frame is not None else None
            detected_marker_ids = set()
            if camera_display is not None:
                marker_corners, marker_ids, _ = detector.warper.detector.detectMarkers(camera_display)
                if marker_ids is not None:
                    detected_marker_ids = {int(mid) for mid in marker_ids.flatten()}
                    cv2.aruco.drawDetectedMarkers(camera_display, marker_corners, marker_ids)

            dashboard = build_dashboard_frame(
                camera_display,
                detector,
                cam_fps,
                voice.status_label,
                cam.status_text,
                voice.mic_enabled,
            )

            panel_y = 555
            cv2.rectangle(dashboard, (24, panel_y), (328, 584), (18, 18, 18), -1)
            cv2.putText(
                dashboard,
                "ARUCO:",
                (30, panel_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            for i, marker_id in enumerate((0, 1, 2, 3)):
                found = marker_id in detected_marker_ids
                color = (50, 220, 50) if found else (40, 40, 240)
                label = f"{marker_id} OK" if found else f"{marker_id} --"
                cv2.putText(
                    dashboard,
                    label,
                    (90 + i * 57, panel_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            full_hud = append_engine_hud_strip(dashboard, coordinator, web_url)
            cv2.imshow(win_name, full_hud)

            if frame is not None:
                if not worker_busy.is_set() and (
                    frame_id != last_processed_id or detector.candidate_streak > 0
                ):
                    last_processed_id = frame_id
                    worker_busy.set()
                    worker_thread = threading.Thread(
                        target=_run_step,
                        args=(frame.copy(),),
                        daemon=True,
                    )
                    worker_thread.start()

                detected_event = None
                with result_lock:
                    if pending_detection[0] is not None:
                        detected_event = pending_detection[0]
                        pending_detection[0] = None

                if detected_event is not None:
                    res_tuple, fen_after = detected_event
                    coordinator.on_physical_move(res_tuple, fen_after)

            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("v"):
                state = voice.toggle_mic()
                print(f"[Mic]: {'ON' if state else 'OFF'}")
            elif key == ord("t"):
                voice.say("Alpha Chess Master speaker check complete. Ready to play!")
            elif key == ord("o"):
                detector.cycle_orientation()
            elif key == ord("h"):
                coordinator.request_spoken_hint(detector.board.copy())
            elif key == ord("b"):
                new_brain = coordinator.toggle_brain()
                print(f"[AI Brain]: {new_brain}")
            elif key == ord("m"):
                new_mode = coordinator.toggle_mode(detector.board.copy())
                print(f"[Mode]: {new_mode}")
            elif key == ord("c"):
                new_side = coordinator.swap_human_color(detector.board.copy())
                print(f"[Human Side]: {new_side}")
            elif key == ord("r"):
                coordinator.reset_game(detector)
                print("Board and engine reset to starting position.")
            elif key == ord("u"):
                undone = coordinator.undo_move(detector)
                if undone:
                    print(f"Undid move on board and engine: {undone}")
            elif key == ord("f"):
                print("\n[LOAD FEN] Paste all six FEN fields from your chess position.")
                fen = input("FEN: ").strip()
                try:
                    coordinator.reset_game(detector, fen=fen)
                    print("[LOAD FEN] Position loaded into Vision + Engine + Dashboard.")
                except Exception as exc:
                    print(f"[LOAD FEN ERROR] {exc}")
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
                        for _ in range(10):
                            setup_frame = cam.get_frame()
                            setup_id, _ = cam.get_stats()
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
                                    f"(confidence={confidence:.0%}, top-2 gap={margin:.0%})"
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
                                "Correct the highlighted piece(s) or load a verified FEN with [F]."
                            )
                        elif accept == "y":
                            detector.apply_loaded_position(candidate, setup_probs)
                            coordinator.sync_loaded_board(detector.board.copy())
                            print("[SETUP] Position loaded into Vision + Engine + Dashboard.")
                        else:
                            print("[SETUP] Cancelled; current game state unchanged.")
                    except Exception as exc:
                        print(f"[SETUP ERROR] {exc}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if worker_thread is not None and worker_thread.is_alive():
            worker_thread.join()
        if detector is not None:
            try:
                detector.close()
            except Exception as exc:
                print(f"[CLEANUP] Detector: {exc}")
        try:
            cam.stop()
        except Exception:
            pass
        try:
            voice.stop()
        except Exception:
            pass
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Alpha Chess Master: Live Alpha Mini Robot + Vision + Engine + Web Dashboard"
    )
    p.add_argument(
        "--human",
        choices=("white", "black"),
        default="white",
        help="Color played by the human on the physical board (default: white)",
    )
    p.add_argument(
        "--mode",
        choices=("vs_robot", "coach"),
        default="vs_robot",
        help="'vs_robot' (play against Alpha Mini) or 'coach' (2-player commentary)",
    )
    p.add_argument(
        "--brain",
        choices=("engine", "neural"),
        default="engine",
        help="AI move selector: 'engine' (Classical Alpha-Beta) or 'neural' (ChessMoveNet)",
    )
    p.add_argument("--depth", type=int, default=4, help="Classical engine search depth (default: 4)")
    p.add_argument("--time", type=float, default=None, help="Optional engine time limit in seconds")
    p.add_argument("--host", default="127.0.0.1", help="Web dashboard host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Web dashboard port (default: 8765)")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser tab")
    p.add_argument("--adb-serial", default=ADB_SERIAL, help=f"Alpha Mini ADB serial (default: {ADB_SERIAL})")
    p.add_argument(
        "--check",
        action="store_true",
        help="Run offline/ADB pre-flight verification of all subsystems and exit",
    )
    return p


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run_integrated_system(args)


if __name__ == "__main__":
    sys.exit(main())
