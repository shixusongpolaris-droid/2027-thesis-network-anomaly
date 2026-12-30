"""Window coverage and online application of the frozen victim7 event rules."""
from pathlib import Path
import hashlib
import json

import numpy as np

CONFIG = Path(__file__).parent / "fixtures/p1_thresholds_15s.json"
RULES = json.loads(CONFIG.read_text())
RULE_HASH = hashlib.sha256(CONFIG.read_bytes()).hexdigest()


def scores(probs):
    return {name: {"mass": float(probs[:, c["class_id"]].sum(dtype=np.float64)),
                   "support": int((probs[:, c["class_id"]] >= RULES["flow_support_floor"]).sum())}
            for name, c in RULES["classes"].items()}


class Coverage:
    """History before the current window. Empty slots are observed but have no flows."""
    def __init__(self, width, limit):
        self.width, self.limit = width, limit
        self.seen = {}
        self.first = None

    def observe(self, start, status):
        if self.first is None:
            self.first = start
        self.seen = {k: v for k,v in self.seen.items() if start-self.limit*self.width <= k < start}
        expected = min(self.limit, (start-self.first)//self.width)
        valid = [k for k,v in self.seen.items() if v in ("ok", "empty")]
        out = dict(history_available_steps=len(valid),
                   history_nonempty_steps=sum(self.seen[k]=="ok" for k in valid),
                   history_span_s=start-min(valid) if valid else 0,
                   history_missing_steps=max(0,expected-len(valid)),
                   history_gap=len(valid)<expected, warmup=len(valid)<self.limit)
        self.seen[start] = status
        return out


class Episodes:
    def __init__(self, run_id, window_path=None):
        self.run_id = run_id or "standalone"
        self.active = {}
        self.last = None
        if window_path and window_path.exists():
            with window_path.open() as stream:
                for line in stream:
                    rec = json.loads(line)
                    if rec["width_s"] == 15 and rec["run_id"] == self.run_id:
                        self.last = rec["start_at"]
                        self.active = rec.get("active_events", {}) if rec.get("rules_sha256")==RULE_HASH else {}

    def apply(self, row):
        start = row["start"]
        if self.last is not None and start <= self.last:
            raise ValueError("duplicate or out-of-order event input")
        broken = self.last is not None and start != self.last + RULES["width_s"]
        self.last = start
        interrupted = []
        if broken or row["status"] not in ("ok","empty"):
            interrupted = list(self.active.values())
            self.active = {}
        hits, opened, recovered = [], [], []
        for name, cfg in RULES["classes"].items():
            value = row.get("class_scores", {}).get(name)
            if (row["status"]=="ok" and value and not cfg["blocked"]
                    and value["mass"] >= cfg["theta"] and value["support"] >= cfg["min_support"]):
                hits.append(name)
                prev = self.active.get(name)
                if not prev:
                    opened.append(name)
                self.active[name] = dict(
                    event_id=prev["event_id"] if prev else f"{self.run_id}:victim8:15:{start}:{name}",
                    start_at=prev["start_at"] if prev else start, end_at=start+15,
                    count=prev["count"]+1 if prev else 1, type=name)
            elif name in self.active:
                last = self.active[name]["end_at"]-15
                if start-last >= RULES["event_rules"]["cross_window_merge_gap_s"]:
                    recovered.append(self.active.pop(name))
        row.update(legacy_alert=row["alert"], trigger_classes=hits, new_events=opened,
                   active_events=self.active.copy(), recovered_events=recovered,
                   interrupted_events=interrupted, rules_sha256=RULE_HASH, alert=bool(hits))
