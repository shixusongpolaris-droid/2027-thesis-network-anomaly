#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic fake live15 source for isolated P1-2 fault tests.

Controlled only by env P1_FAKE_PLAN (JSON). Each invocation emits one session's
messages and exits, emulating a source disconnect; session index persists in the
plan's state_file so a second service process can test restart/dedup.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path


def load_rows(path: str, start: int = 0, limit: int | None = None):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    if limit is None:
        return rows[start:]
    return rows[start:start + int(limit)]


def main():
    plan_path = os.environ.get("P1_FAKE_PLAN")
    if not plan_path:
        raise SystemExit("P1_FAKE_PLAN not set")
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    state_file = Path(plan.get("state_file", str(plan_path.parent / "fake_source_state.json")))
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        state = {"session": 0}
    state["session"] = int(state.get("session", 0)) + 1
    state_file.write_text(json.dumps(state), encoding="utf-8")
    session = str(state["session"])
    messages = plan.get("sessions", {}).get(session, [])
    for m in messages:
        msg = dict(width=int(m["width"]), start=int(m["start"]), packets=int(m.get("packets", 0)),
                   late=int(m.get("late", 0)), flows=[], dropped_total=0,
                   source_queue=0, source_pid=os.getpid(), source_mono=round(time.monotonic(), 3),
                   source_epoch=round(time.time(), 3))
        if "flows_file" in m:
            f = m["flows_file"]
            if not os.path.isabs(f):
                f = str((plan_path.parent / f).resolve())
            msg["flows"] = load_rows(f, int(m.get("row_start", 0)), m.get("row_limit"))
        elif "flows" in m:
            msg["flows"] = m["flows"]
        msg["packets"] = int(m.get("packets", len(msg["flows"])))
        print(json.dumps(msg, ensure_ascii=False), flush=True)
        time.sleep(0.01)
    # Typical live15_source exits nonzero when SSH/tcpdump ends; emulate a clean EOF.
    return 0


if __name__ == "__main__":
    sys.exit(main())
