"""Isolated 5-minute real-clock dashboard rendering test, synthetic windows only."""
import json, tempfile, subprocess, time, http.server, threading, sys
from pathlib import Path
from serve_dashboard import Handler

speed = 10 if "--accelerated" in sys.argv else 1
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)
Handler.display_log = out / "display.jsonl"
Handler.run_id = "isolated"
class Test(Handler):
    failed = False
    def do_POST(self):
        if not Test.failed:
            Test.failed = True
            return self._json(503, {"ok":False})
        super().do_POST()

    def do_GET(self):
        if self.path == "/":
            page = b'<div id="shadowStatus"></div><div id="shadowCards"></div><div id="shadowInfo"></div><script src="/live-source.js"></script><script src="/shadow15.js"></script>'
            self.send_response(200)
            self.send_header("Content-Type","text/html")
            self.end_headers()
            self.wfile.write(page)
        elif self.path == "/data/live15.json":
            elapsed = time.monotonic()-begin
            def rows(w):
                n = min(int(elapsed*speed//w),300//w)
                return [dict(width_s=w,start=t0+i*w,published=t0+(i+1)*w/speed,time=str(i),types=[],n_flows=1,
                             pred_type="Normal",delay=0,packets=2,infer_ms=1,late=0) for i in range(n)]
            self._json(200, dict(status="running",run_id="isolated",windows=rows(15),baseline=rows(60)))
        else:
            super().do_GET()

with tempfile.TemporaryDirectory() as tmp, http.server.ThreadingHTTPServer(("127.0.0.1",0), Test) as server:
    t0, begin = int(time.time()), time.monotonic()
    threading.Thread(target=server.serve_forever,daemon=True).start()
    def launch():
        return subprocess.Popen(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome","--headless","--no-default-browser-check","--disable-search-engine-choice-screen","--enable-automation","--disable-gpu","--disable-component-update",
        "--disable-background-networking","--no-first-run","--disable-sync","--user-data-dir="+tmp,
        f"http://127.0.0.1:{server.server_port}/"],stderr=(out/"chrome.log").open("w"))
    proc = launch()
    restarts = 0
    try:
        for i in range(300//speed+5):
            time.sleep(1)
            if proc.poll() is not None:
                if proc.returncode != 0 or restarts >= 12:
                    raise RuntimeError(f"browser stopped {proc.returncode}")
                restarts += 1
                proc = launch()
            if i==24 and not Handler.display_log.exists():raise RuntimeError("no receipts")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        server.shutdown()
    data=[json.loads(x) for x in Handler.display_log.read_text().splitlines()]
    for w in (15,60):
        assert sorted({x["start_at"] for x in data if x["width_s"]==w and x["page_foreground"]})==list(range(t0,t0+300,w))
    report=dict(browser_restarts=restarts,ok=True,wall_seconds=time.monotonic()-begin,speed=speed,received=len(data),synthetic=True)
    (out/"summary.json").write_text(json.dumps(report))
    print(report)
