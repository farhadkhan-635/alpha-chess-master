import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|"
    "fflags;nobuffer|"
    "flags;low_delay|"
    "max_delay;0|"
    "reorder_queue_size;0"
)

import re
import sys
import time
import queue
import random
import socket
import asyncio
import threading
import subprocess
from collections import deque
import cv2

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

ROBOT_NAME = "AlphaMini"
FALLBACK_IP = "10.85.28.35"
ROBOT_PORT = 8800
CAMERA_PORT = 1935
BRIDGE_PORT = 1936
USERNAME = "admin"
PASSWORD = "admin"

ADB_SERIAL = "010058YUD18120510476"
CAMERA_ACTIVITY = "video.surveillance.rtsp.camera/.ui.MainActivity"
REMOTE_AUDIO = "/sdcard/customize/music/alpha_reply.mp3"
AUDIO_NAME = "alpha_reply"

FACE_ACTIONS = [
    "face_001b", "face_003b", "face_005", "face_007",
    "face_008", "face_010", "face_011", "face_014",
    "face_015", "face_018a", "face_018b", "face_019b",
]
_face_cycle = deque(random.sample(FACE_ACTIONS, len(FACE_ACTIONS)))

GESTURE_ACTIONS = {
    "greet": ["Surveillance_001", "015", "say_hello_avatar"],
    "wave": ["random_short3", "random_short4"],
    "nod": ["011"],
    "celebrate": ["017"],
    "cute": ["Surveillance_006", "act_cute_avatar"],
}


def get_adb_serial(preferred=ADB_SERIAL):
    res = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=3)
    devices = [
        line.split()[0]
        for line in res.stdout.splitlines()
        if len(line.split()) >= 2 and line.split()[1] == "device"
    ]
    if preferred not in devices:
        raise RuntimeError(
            f"Expected Alpha Mini ADB serial {preferred!r} was not found. "
            f"Connected authorized devices: {devices or 'none'}. "
            "The application will not silently connect to another phone/device."
        )
    return preferred


def get_robot_wlan_ip(serial):
    try:
        out = subprocess.check_output(
            ["adb", "-s", serial, "shell", "ip", "-4", "-o", "addr", "show", "wlan0"],
            text=True, stderr=subprocess.DEVNULL, timeout=2
        )
        m = re.search(r"\binet ([\d.]+)/", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return FALLBACK_IP


def setup_sdk_usb_tunnel(serial):
    # Replace a stale forwarding rule before creating the SDK tunnel.
    subprocess.run(
        ["adb", "-s", serial, "forward", "--remove", f"tcp:{ROBOT_PORT}"],
        capture_output=True, text=True, timeout=3
    )
    subprocess.run(
        ["adb", "-s", serial, "forward", f"tcp:{ROBOT_PORT}", f"tcp:{ROBOT_PORT}"],
        capture_output=True, text=True, timeout=5, check=True
    )


class AlphaMiniCamera:
    """
    Exact implementation from alpha_camera_connect_2.py:
    - Launches video.surveillance.rtsp.camera/.ui.MainActivity via ADB
    - Resolves live robot IP via ADB wlan0 (or USB ADB relay if Wi-Fi isolated)
    - Streams rtsp://admin:admin@<host>:1935 with LatestFrame + cv2.ROTATE_180
    """
    def __init__(self, adb_serial=ADB_SERIAL):
        self.adb_serial = adb_serial
        self.url = None
        self.frame = None
        self.frame_id = 0
        self.fps = 0.0
        self.status_text = "Connecting to Alpha Mini camera..."
        self.lock = threading.Lock()
        self.running = False
        self.connected = False
        self.thread = None
        self._bridge_active = False

    def _start_android_camera(self, serial):
        print("Starting Alpha Mini camera app...")
        subprocess.run(
            ["adb", "-s", serial, "shell", "input", "keyevent", "KEYCODE_WAKEUP"],
            capture_output=True, text=True, timeout=3
        )
        result = subprocess.run(
            ["adb", "-s", serial, "shell", "am", "start", "-n", CAMERA_ACTIVITY],
            capture_output=True, text=True, timeout=4
        )
        if result.returncode != 0:
            raise RuntimeError("Could not start Android camera app. Check USB ADB connection.")
        print("Camera app started.")

    def _can_connect_tcp(self, host, port, timeout=0.8):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def _start_usb_rtsp_relay(self, serial, wlan_ip):
        """Forwards 127.0.0.1:1935 over USB ADB to <wlan_ip>:1935 when direct Wi-Fi is isolated."""
        print(f"Starting USB ADB RTSP bridge (127.0.0.1:{CAMERA_PORT} -> {wlan_ip}:{CAMERA_PORT})...")
        subprocess.run(
            ["adb", "-s", serial, "shell", f"pkill -f 'rtsp_f' 2>/dev/null; pkill -f '{BRIDGE_PORT}' 2>/dev/null; rm -f /data/local/tmp/rtsp_f"],
            capture_output=True, text=True, timeout=3
        )
        relay_cmd = (
            f"nohup sh -c 'rm -f /data/local/tmp/rtsp_f && mkfifo /data/local/tmp/rtsp_f && "
            f"while true; do /system/bin/nc -l -p {BRIDGE_PORT} < /data/local/tmp/rtsp_f | "
            f"/system/bin/nc {wlan_ip} {CAMERA_PORT} > /data/local/tmp/rtsp_f; done' >/dev/null 2>&1 &"
        )
        subprocess.run(
            ["adb", "-s", serial, "shell", relay_cmd],
            capture_output=True, text=True, timeout=3
        )
        subprocess.run(
            ["adb", "-s", serial, "forward", f"tcp:{CAMERA_PORT}", f"tcp:{BRIDGE_PORT}"],
            capture_output=True, text=True, timeout=3, check=True
        )
        self._bridge_active = True
        time.sleep(0.35)

    def _wait_for_rtsp(self, serial, wlan_ip):
        print(f"Waiting for camera server on {wlan_ip}:{CAMERA_PORT}...")
        deadline = time.monotonic() + 20.0
        relay_started = False

        while time.monotonic() < deadline:
            # 1. Direct connection (exact alpha_camera_connect_2.py path)
            if self._can_connect_tcp(wlan_ip, CAMERA_PORT, timeout=0.8):
                print(f"RTSP server ready at {wlan_ip}:{CAMERA_PORT}.")
                return wlan_ip

            # 2. If direct Wi-Fi is unreachable after 2.5s, activate USB ADB relay
            if not relay_started and (20.0 - (deadline - time.monotonic())) > 2.5:
                self._start_usb_rtsp_relay(serial, wlan_ip)
                relay_started = True
                relay_deadline = time.monotonic() + 5.0
                while time.monotonic() < relay_deadline:
                    if self._can_connect_tcp("127.0.0.1", CAMERA_PORT, timeout=0.4):
                        print("USB RTSP relay is accepting connections.")
                        return "127.0.0.1"
                    time.sleep(0.2)

            time.sleep(0.25)

        raise RuntimeError(
            "Alpha Mini RTSP stream is unreachable directly and the USB relay "
            "did not open localhost:1935. Check robot Wi-Fi and the camera app."
        )

    def start(self):
        serial = get_adb_serial(self.adb_serial)
        self.adb_serial = serial
        wlan_ip = get_robot_wlan_ip(serial)

        self._start_android_camera(serial)
        target_host = self._wait_for_rtsp(serial, wlan_ip)

        self.url = f"rtsp://{USERNAME}:{PASSWORD}@{target_host}:{CAMERA_PORT}"
        print(f"Opening low-latency camera stream: {self.url}")

        self.running = True
        self.thread = threading.Thread(target=self.capture, name="AlphaMini-LatestFrame", daemon=True)
        self.thread.start()

    def capture(self):
        fps_t0 = time.perf_counter()
        fps_count = 0

        while self.running:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                cap.release()
                self.connected = False
                with self.lock:
                    self.frame = None
                self.status_text = "Connecting to Alpha Mini camera..."
                time.sleep(0.5)
                continue

            self.connected = True
            self.status_text = "RTSP LIVE"
            print("Alpha Mini camera stream connected!")

            while self.running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                # Rotate 180 degrees to correct orientation (exact alpha_camera_connect_2.py)
                frame = cv2.rotate(frame, cv2.ROTATE_180)
                h, w = frame.shape[:2]
                if max(h, w) > 960:
                    scale = 960.0 / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

                fps_count += 1
                now = time.perf_counter()
                dt = now - fps_t0

                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
                    if dt >= 0.5:
                        self.fps = fps_count / dt
                        fps_count = 0
                        fps_t0 = now

            cap.release()
            self.connected = False
            with self.lock:
                self.frame = None
            if self.running:
                self.status_text = "Reconnecting camera..."
                time.sleep(0.2)

    def get_frame(self):
        with self.lock:
            if not self.connected or self.frame is None:
                return None
            return self.frame.copy()

    def get_stats(self):
        with self.lock:
            return self.frame_id, self.fps

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=7.0)
        if self._bridge_active:
            try:
                subprocess.run(
                    ["adb", "-s", self.adb_serial, "shell", f"pkill -f 'rtsp_f' 2>/dev/null; pkill -f '{BRIDGE_PORT}' 2>/dev/null; rm -f /data/local/tmp/rtsp_f"],
                    capture_output=True, text=True, timeout=2
                )
            except Exception:
                pass


class AlphaMiniVoice:
    """
    USB ADB Speaker, Gesture & Microphone Controller:
    - Connects MiniSdk over USB ADB forward (127.0.0.1:8800)
    - Pushes TTS MP3 via ADB to /sdcard/customize/music/alpha_reply.mp3 and plays on robot
    - Supports Alpha Mini microphone recognition via ObserveSpeechRecognise
    """
    def __init__(self, adb_serial=ADB_SERIAL, enable_gestures=False):
        self.adb_serial = adb_serial
        self.enable_gestures = enable_gestures
        self.connected = False
        self.status_label = "CONNECTING USB..."
        self.mic_enabled = False
        self.last_heard = ""

        self._speech_q = queue.Queue()
        self._cmd_q = queue.Queue()
        self._thread = None
        self._started = False

    def _extract_speech_text(self, value, depth=0):
        if value is None or depth > 5:
            return None
        if isinstance(value, str):
            s = value.strip()
            return s if len(s) > 1 else None
        if isinstance(value, dict):
            for k in ("text", "recognizedText", "speechText", "sentence", "content", "result"):
                if k in value:
                    found = self._extract_speech_text(value[k], depth + 1)
                    if found:
                        return found
            for v in value.values():
                found = self._extract_speech_text(v, depth + 1)
                if found:
                    return found
        if isinstance(value, (list, tuple)):
            for item in value:
                found = self._extract_speech_text(item, depth + 1)
                if found:
                    return found
        for k in ("text", "recognizedText", "speechText", "sentence", "content", "result"):
            try:
                found = self._extract_speech_text(getattr(value, k, None), depth + 1)
                if found:
                    return found
            except Exception:
                pass
        try:
            for _, item in value.ListFields():
                found = self._extract_speech_text(item, depth + 1)
                if found:
                    return found
        except Exception:
            pass
        return None

    async def _speak_once(self, text: str, gesture: str = "none"):
        """Generate speech and play it through the Alpha Mini custom audio player."""
        import edge_tts
        import tempfile
        import subprocess
        from pathlib import Path

        from mini.apis.api_sound import (
            FetchAudioList,
            PlayAudio,
            AudioSearchType,
            AudioStorageType,
        )
        from mini.apis.api_action import PlayAction

        remote_dir = "/sdcard/customize/music"
        remote_file = f"{remote_dir}/alpha_reply.mp3"

        with tempfile.TemporaryDirectory(prefix="alpha_voice_") as temp_dir:
            local_file = str(Path(temp_dir) / "alpha_reply.mp3")

            # Generate the spoken response.
            communicate = edge_tts.Communicate(
                text,
                voice="en-US-GuyNeural",
            )
            await communicate.save(local_file)

            if not Path(local_file).is_file() or Path(local_file).stat().st_size < 1000:
                raise RuntimeError("TTS generated an empty or invalid audio file.")

            # Copy the generated MP3 to the robot.
            adb = ["adb", "-s", self.adb_serial]

            for command in (
                adb + ["shell", "mkdir", "-p", remote_dir],
                adb + ["push", local_file, remote_file],
            ):
                result = await asyncio.to_thread(
                    subprocess.run,
                    command,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if result.returncode != 0:
                    raise RuntimeError(
                        f"ADB audio transfer failed: {result.stderr.strip()}"
                    )

            # Refresh the robot's custom audio catalogue.
            fetch_result = await FetchAudioList(
                search_type=AudioSearchType.CUSTOM
            ).execute()
            print(f"[Speaker] Custom audio catalogue: {fetch_result}")

            await asyncio.sleep(0.8)

            # Play the uploaded custom audio file.
            play_result = await PlayAudio(
                url="alpha_reply.mp3",
                storage_type=AudioStorageType.CUSTOMIZE_LOCAL,
                volume=1.0,
            ).execute()

            result_type, response = play_result
            print(
                f"[Speaker] Playback response: "
                f"transport={result_type}, response={response}"
            )

            if response is None or not getattr(response, "isSuccess", False):
                raise RuntimeError(
                    f"Alpha Mini custom audio playback failed: {play_result}"
                )

        # Keep robot completely stationary during chessboard camera tracking
        # unless physical gestures are explicitly enabled.
        if self.enable_gestures and gesture in GESTURE_ACTIONS:
            action = random.choice(GESTURE_ACTIONS[gesture])
            try:
                await asyncio.wait_for(
                    PlayAction(True, action).execute(),
                    timeout=3.0,
                )
            except Exception as exc:
                print(f"[Gesture warning]: {exc}")

    async def _async_worker(self):
        mini_sdk = None
        listener = None
        listening_active = False

        try:
            serial = get_adb_serial(self.adb_serial)
            self.adb_serial = serial
            setup_sdk_usb_tunnel(serial)
            import mini.mini_sdk as mini_sdk
            from mini.dns.dns_browser import WiFiDevice

            # This is the overseas AlphaMini SDK profile. The vendor documents
            # RobotType.EDU for overseas education-version robots.
            mini_sdk.set_robot_type(mini_sdk.RobotType.EDU)

            device = WiFiDevice(
                name=ROBOT_NAME,
                address="127.0.0.1",
                port=ROBOT_PORT
            )
            self.connected = await mini_sdk.connect(device)
            if self.connected:
                self.status_label = f"USB ADB ({serial[-6:]})"
                print(f"[USB ADB SDK] Speaker & Voice SDK connected ({serial})!")
            else:
                self.status_label = "USB SDK OFFLINE"
                print("[USB ADB SDK] Could not connect on 127.0.0.1:8800.")
        except Exception as e:
            self.status_label = "USB SDK OFFLINE"
            print(f"[USB ADB SDK Error]: {e}")

        def _on_speech(*args):
            for item in reversed(args):
                txt = self._extract_speech_text(item)
                if txt:
                    self.last_heard = txt
                    print(f"[Alpha Mini Mic Heard]: {txt}")
                    self._cmd_q.put(txt)
                    return

        while self._started:
            if self.connected and self.mic_enabled and not listening_active:
                try:
                    from mini.apis.api_observe import ObserveSpeechRecognise
                    listener = ObserveSpeechRecognise()
                    listener.set_handler(_on_speech)
                    listener.start()
                    listening_active = True
                    print("[USB ADB Mic] Listening ON.")
                except Exception as e:
                    print(f"[Mic Warning]: {e}")
                    self.mic_enabled = False
            elif (not self.mic_enabled or not self._started) and listening_active:
                try:
                    from mini.apis.api_observe import _StopSpeechRecognise
                    from mini.apis.base_api import BaseEventApi
                    BaseEventApi.stop(listener)
                    await _StopSpeechRecognise().execute()
                except Exception:
                    pass
                listening_active = False
                listener = None
                print("[USB ADB Mic] Listening OFF.")

            try:
                item = self._speech_q.get(timeout=0.1)
            except queue.Empty:
                await asyncio.sleep(0.02)
                continue

            if item is None:
                break

            text, gesture = item
            print(f"[Alpha Mini Says]: {text}")
            if self.connected:
                try:
                    await self._speak_once(text, gesture=gesture)
                except Exception as e:
                    print(f"[Speaker Warning]: {e}")

        if listening_active and listener is not None:
            try:
                from mini.apis.api_observe import _StopSpeechRecognise
                from mini.apis.base_api import BaseEventApi
                BaseEventApi.stop(listener)
                await _StopSpeechRecognise().execute()
            except Exception:
                pass

        if self.connected and mini_sdk is not None:
            self.connected = False
            try:
                await mini_sdk.stop_audio()
            except Exception:
                pass
            try:
                await mini_sdk.release()
            except Exception:
                pass

    def _thread_entry(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.set_exception_handler(lambda _l, _c: None)
        try:
            loop.run_until_complete(self._async_worker())
        except RuntimeError:
            pass
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending and not loop.is_closed():
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                if not loop.is_closed():
                    loop.close()
            except Exception:
                pass

    def start(self):
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(target=self._thread_entry, daemon=True)
        self._thread.start()

    def say(self, text: str, gesture: str = "none"):
        if not self._started:
            self.start()
        self._speech_q.put((text, gesture))

    def toggle_mic(self):
        self.mic_enabled = not self.mic_enabled
        return self.mic_enabled

    def poll_voice_command(self):
        try:
            return self._cmd_q.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        if not self._started:
            return
        self.mic_enabled = False
        self._started = False
        self._speech_q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    async def connect(self):
        self.start()
        await asyncio.sleep(0.2)

    async def speak(self, text: str):
        self.say(text)

    async def disconnect(self):
        await asyncio.to_thread(self.stop)
