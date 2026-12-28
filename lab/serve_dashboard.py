#!/usr/bin/env python3
"""Serve web/ dashboard locally. Usage: python lab/serve_dashboard.py [port] [--no-open]"""
import http.server, socketserver, sys, webbrowser
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] / "web"


class Handler(http.server.SimpleHTTPRequestHandler):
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


port = 8765
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if args:
    port = int(args[0])
socketserver.ThreadingTCPServer.allow_reuse_address = True
with socketserver.ThreadingTCPServer(("127.0.0.1", port), Handler) as httpd:
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{port}/"
    print("Serving", ROOT, "at", url, flush=True)
    if "--no-open" not in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    httpd.serve_forever()
