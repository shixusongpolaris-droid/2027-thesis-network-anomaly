#!/usr/bin/env python3
"""Serve web/ dashboard locally. Usage: python lab/serve_dashboard.py [port] [--no-open]"""
import http.server, socketserver, os, sys, webbrowser
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] / "web"
class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)
    def log_message(self, *args):
        pass
port = 8765
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if args:
    port = int(args[0])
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
