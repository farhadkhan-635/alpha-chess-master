"""Minimal threaded HTTP server (standard library only) for the dashboard."""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from chess_engine import ChessEngineError

from .api import DashboardApp

STATIC = Path(__file__).parent / "static"


def make_handler(app: DashboardApp):
    gets = {
        "/api/state": lambda q: app.state(),
        "/api/analysis": lambda q: app.analysis(),
        "/api/eval": lambda q: app.evaluation(),
        "/api/pgn": lambda q: app.export_pgn(),
        "/api/trace/summary": app.trace_summary,
        "/api/trace/children": app.trace_children,
        "/api/trace/node": app.trace_node,
    }
    posts = {
        "/api/new": app.new_game, "/api/fen": app.load_fen, "/api/pgn": app.load_pgn,
        "/api/move": app.move, "/api/undo": app.undo, "/api/redo": app.redo,
        "/api/claim": app.claim_draw, "/api/analyze": app.analyze, "/api/cancel": app.cancel,
        "/api/apply": app.apply_best,
        "/api/neural-suggest": app.neural_suggest,
    }
    lock = threading.RLock()     # serialise API calls: the app object is not otherwise thread-safe

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):       # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _dispatch(self, fn, arg):
            try:
                with lock:
                    out = fn(arg)
                self._json(200, out)
            except ChessEngineError as exc:
                self._json(400, {"error": str(exc), "type": type(exc).__name__})
            except Exception as exc:        # unexpected: report, do not crash the server
                self._json(500, {"error": f"Internal error: {exc}", "type": type(exc).__name__})

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in gets:
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                return self._dispatch(gets[url.path], q)
            rel = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            if rel.startswith("static/"):
                rel = rel[len("static/"):]
            f = (STATIC / rel).resolve()
            if STATIC.resolve() in f.parents and f.is_file():
                ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                if f.suffix in (".js", ".css", ".html"):
                    ctype += "; charset=utf-8"
                return self._send(200, f.read_bytes(), ctype)
            self._json(404, {"error": "Not found"})

        def do_POST(self):
            url = urlparse(self.path)
            n = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "Request body is not valid JSON."})
            print("DEBUG POST:", repr(url.path), "REGISTERED:", url.path in posts, flush=True)
            if url.path in posts:
                return self._dispatch(posts[url.path], body)
            self._json(404, {"error": "Not found"})

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 8765, app: DashboardApp | None = None):
    app = app or DashboardApp()
    return ThreadingHTTPServer((host, port), make_handler(app)), app


def main(argv=None):
    ap = argparse.ArgumentParser(description="Alpha Chess Master dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = ap.parse_args(argv)
    server, _ = create_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"Alpha Chess Master dashboard running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
