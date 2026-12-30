#!/usr/bin/env python3
"""Serve web/ dashboard locally, optionally accepting P1 display receipts.

Usage:
  .venv/bin/python -B lab/serve_dashboard.py 8765 --no-open
  .venv/bin/python -B lab/serve_dashboard.py 8765 --no-open \
      --display-log results/p1/<run>/display_log.jsonl --run-id <run>

Legacy: positional port and --no-open keep working; without --display-log the
receipt endpoint returns 503 and the page silently ignores it.
"""
import argparse
import csv
import datetime
import http.server
import json
import os
import socketserver
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "web"
TZ_CN = datetime.timezone(datetime.timedelta(hours=8))


def now_iso(ts=None):
    return datetime.datetime.fromtimestamp(time.time() if ts is None else ts, TZ_CN).isoformat(timespec="milliseconds")


class Handler(http.server.SimpleHTTPRequestHandler):
    display_log: Path | None = None
    run_id: str | None = None
    receipt_lock = threading.Lock()
    receipt_keys = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        # The live page polls state JSON every 2 s; never let the browser cache it.
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, *args):
        pass

    def _json(self, status, obj):
        body = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.split("?", 1)[0] not in ("/api/display_receipt", "/api/display"):
            self._json(404, {"ok": False, "error": "not found"})
            return
        if Handler.display_log is None:
            self._json(503, {"ok": False, "error": "display logging disabled"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if n <= 0 or n > 65536:
            self._json(400, {"ok": False, "error": "invalid content length"})
            return
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("payload must be object")
        except Exception as exc:
            self._json(400, {"ok": False, "error": f"invalid json: {exc}"})
            return
        recv_wall = time.time()
        recv_mono = time.monotonic()
        recv_ms = int(round(recv_wall * 1000))
        try:
            width = int(data.get("width_s"))
            start = int(data.get("start_at"))
            displayed_ms = int(data.get("displayed_epoch_ms"))
            sent_ms = int(data.get("sent_epoch_ms") or data.get("browser_epoch_ms") or displayed_ms)
        except Exception:
            self._json(400, {"ok": False, "error": "missing width_s/start_at/displayed_epoch_ms"})
            return
        end = start + width
        offset_ms = recv_ms - sent_ms
        corrected_display_ms = displayed_ms + offset_ms
        rec = {
            "record_type": "display",
            "server_received_at": now_iso(recv_wall),
            "server_received_epoch_ms": recv_ms,
            "server_monotonic": recv_mono,
            "server_run_id": Handler.run_id,
            "run_id": data.get("run_id"),
            "instance_id": data.get("instance_id"),
            "session_id": data.get("session_id"),
            "width_s": width,
            "start_at": start,
            "end_at": end,
            "window_iso": data.get("window_iso"),
            "displayed_at": data.get("displayed_at"),
            "displayed_at_asia": datetime.datetime.fromtimestamp(displayed_ms / 1000, TZ_CN).isoformat(timespec="milliseconds"),
            "displayed_epoch_ms": displayed_ms,
            "sent_at": data.get("sent_at"),
            "sent_epoch_ms": sent_ms,
            "browser_epoch_ms": int(data.get("browser_epoch_ms") or sent_ms),
            "browser_clock_offset_ms": offset_ms,
            "browser_clock_offset_note": "server_received_epoch_ms - sent_epoch_ms; includes client->server transport delay",
            "displayed_epoch_corrected_ms": corrected_display_ms,
            "end_to_display_ms": corrected_display_ms - end * 1000,
            "write_to_display_ms": (corrected_display_ms - int(data["written_epoch_ms"])) if data.get("written_epoch_ms") else None,
            "page_visible": bool(data.get("page_visible")),
            "page_focused": bool(data.get("page_focused")),
            "page_foreground": bool(data.get("page_foreground")),
            "visibility_state": data.get("visibility_state"),
            "page_url": data.get("page_url"),
            "page_title": data.get("page_title"),
            "receipt_source": data.get("receipt_source", "browser"),
            "client_id": data.get("client_id"),
            "run_id_matches_server": (Handler.run_id is None or data.get("run_id") == Handler.run_id),
        }
        try:
            Handler.display_log.parent.mkdir(parents=True, exist_ok=True)
            with Handler.receipt_lock, open(Handler.display_log, "a", encoding="utf-8") as f:
                key = tuple(str(rec.get(k)) for k in ("run_id","instance_id","session_id","width_s","start_at","client_id"))
                if key in Handler.receipt_keys:
                    self._json(200, {"ok": True, "duplicate": True})
                    return
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
                Handler.receipt_keys[key] = True
                if len(Handler.receipt_keys) > 8192:
                    Handler.receipt_keys.pop(next(iter(Handler.receipt_keys)))
        except Exception as exc:
            self._json(500, {"ok": False, "error": f"write failed: {exc}"})
            return
        self._json(200, {"ok": True, "browser_clock_offset_ms": offset_ms, "end_to_display_ms": rec["end_to_display_ms"]})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("port", nargs="?", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--display-log", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    Handler.display_log = Path(args.display_log).resolve() if args.display_log else None
    Handler.run_id = args.run_id
    if Handler.display_log is not None:
        Handler.display_log.parent.mkdir(parents=True, exist_ok=True)
        Handler.display_log.touch(exist_ok=True)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), Handler) as httpd:
        httpd.daemon_threads = True
        url = f"http://127.0.0.1:{args.port}/"
        print("Serving", ROOT, "at", url, "display_log", Handler.display_log, flush=True)
        if not args.no_open:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        httpd.serve_forever()


if __name__ == "__main__":
    main()
