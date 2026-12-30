#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single read-only audit entry for the P1 deliverables.

Usage (all paths optional; latest dirs auto-discovered):
  .venv/bin/python -B scripts/_p1_audit.py \
      --p1-2-run results/p1/live15_30m_... \
      --p1-2-acceptance results/p1/p1_2_acceptance_30m_... \
      --p1-1-dir results/p1/p1_1_continuous_... \
      --p1-3-dir results/p1/p1_3_events_... \
      --p1-4-dir results/p1/p1_4_paired_... \
      --out results/p1/p1_audit_<run>.json

It never modifies experiment logs/datasets/weights. P1-2 is recomputed by
running lab/p1_check_run.py into a temporary directory and comparing with the
stored acceptance outputs. P1-1 is recomputed directly from the live window log.
P1-3/P1-4 invoke the sub-experiments' own --check/recompute entry when present.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from p1_runtime import baseline_integrity, now_iso, sha256_file  # noqa: E402


def latest(pattern: str):
    dirs = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_jsonl(p):
    rows = []
    if Path(p).is_file():
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check(name, ok, detail=None):
    return {"check": name, "ok": bool(ok), "detail": detail}


def audit_p1_2(run_dir: Path, acceptance_dir: Path, fault_tests: Path | None):
    out = {"run_dir": str(run_dir), "acceptance_dir": str(acceptance_dir)}
    checks = []
    if not run_dir.is_dir() or not acceptance_dir.is_dir():
        return {"ok": False, "checks": [check("p1_2_dirs_exist", False, {"run_dir": str(run_dir), "acceptance_dir": str(acceptance_dir)})], **out}
    stored = load(acceptance_dir / "stability.json")
    stored_manifest = load(acceptance_dir / "manifest.json")
    # verify stored files hashes
    bad_files = []
    for name, meta in stored_manifest.get("files", {}).items():
        p = acceptance_dir / name
        if not p.is_file() or sha256_file(p) != meta.get("sha256"):
            bad_files.append(name)
    checks.append(check("p1_2_stored_manifest_hashes", not bad_files, bad_files))
    ft = fault_tests or (acceptance_dir / "fault_tests.json")
    with tempfile.TemporaryDirectory(prefix="p1_audit_") as td:
        cmd = [sys.executable, "-B", str(ROOT / "lab/p1_check_run.py"),
               "--run-dir", str(run_dir), "--out-dir", str(Path(td) / "out"),
               "--block-seconds", str(stored.get("target_block_seconds", 1800)),
               "--expected-15", str(stored.get("expected_windows", {}).get("15", 120)),
               "--expected-60", str(stored.get("expected_windows", {}).get("60", 30))]
        if ft and Path(ft).is_file():
            cmd += ["--fault-tests", str(ft)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
        recomputed = load(Path(td) / "out/stability.json") if (Path(td) / "out/stability.json").is_file() else None
        checks.append(check("p1_2_recompute_exit", r.returncode == 0, {"returncode": r.returncode, "stderr_tail": r.stderr[-800:]}))
        if recomputed:
            same_block = (recomputed.get("block_start"), recomputed.get("block_end")) == (stored.get("block_start"), stored.get("block_end"))
            checks.append(check("p1_2_recompute_block_identity", same_block, {"stored": [stored.get("block_start"), stored.get("block_end")], "recomputed": [recomputed.get("block_start"), recomputed.get("block_end")]}))
            bs_stored = stored.get("block_summary", {})
            bs_new = recomputed.get("block_summary", {})
            key_fields = ["expected", "observed", "missing", "duplicates", "status_counts", "windows_with_flows", "display_missing"]
            bs_ok = True
            diffs = {}
            for w in ("15", "60"):
                a = bs_stored.get(w, {}); b = bs_new.get(w, {})
                for k in key_fields:
                    if a.get(k) != b.get(k):
                        bs_ok = False; diffs[f"{w}.{k}"] = [a.get(k), b.get(k)]
            checks.append(check("p1_2_recompute_block_metrics", bs_ok, diffs))
            checks.append(check("p1_2_recompute_packet_balance", stored.get("packet_balance") == recomputed.get("packet_balance"), {"stored": stored.get("packet_balance"), "recomputed": recomputed.get("packet_balance")}))
            checks.append(check("p1_2_recompute_all_checks_ok", bool(stored.get("all_checks_ok")) and bool(recomputed.get("all_checks_ok")), {"stored": stored.get("all_checks_ok"), "recomputed": recomputed.get("all_checks_ok")}))
        else:
            checks.append(check("p1_2_recomputed_output_present", False, "no stability.json from recompute"))
    checks.append(check("p1_2_baseline", baseline_integrity()["ok"], baseline_integrity()))
    # fault tests
    ft_path = acceptance_dir / "fault_tests.json"
    if not ft_path.is_file() and fault_tests and Path(fault_tests).is_file():
        ft_path = Path(fault_tests)
    if ft_path.is_file():
        f = load(ft_path)
        checks.append(check("p1_2_fault_tests", bool(f.get("all_checks_ok")), {"path": str(ft_path), "n": len(f.get("checks", []))}))
    else:
        checks.append(check("p1_2_fault_tests", False, "fault_tests.json missing"))
    out.update({"ok": all(c["ok"] for c in checks), "checks": checks})
    return out


def audit_p1_1(live_run: Path, p1_1_dir: Path):
    out = {"live_run": str(live_run), "p1_1_dir": str(p1_1_dir)}
    checks = []
    if not p1_1_dir.is_dir():
        return {"ok": False, "checks": [check("p1_1_dir_exists", False, str(p1_1_dir))], **out}
    vm_metrics = load(p1_1_dir / "vm_four_class/continuous_metrics.json")
    protocol = load(p1_1_dir / "protocol.json")
    windows = [w for w in read_jsonl(live_run / "window_log.jsonl") if w.get("run_id") == vm_metrics.get("run_id")]
    by_key = {(int(w["width_s"]), int(w["start_at"])): w for w in windows}
    bs, be = vm_metrics["block_start"], vm_metrics["block_end"]
    for w in (15, 60):
        expected = list(range(bs, be, w))
        rows = []
        for start in expected:
            obs = by_key.get((w, start))
            if obs is None:
                rows.append({"state": "capture_interruption", "nd": False, "fa": False})
                continue
            status = obs.get("status"); flows = int(obs.get("flow_count", 0) or 0); packets = int(obs.get("packet_count", 0) or 0)
            pred = obs.get("pred_type"); alert = bool(obs.get("alert"))
            fa = bool(flows > 0 and status == "ok" and (alert or (pred and pred not in ("Normal", "无流量", "处理失败"))))
            if flows > 15000: state = "oversized_excluded"; nd = False
            elif status == "error": state = "feature_failure"; nd = False
            elif status == "empty" and packets == 0 and flows == 0: state = "confirmed_empty"; nd = False
            elif status in ("empty", "no_flows") and flows == 0: state = "partial_or_no_complete_flows"; nd = False
            elif status == "ok" and flows > 0: state = "flow_normal"; nd = True
            else: state = "unknown"; nd = False
            rows.append({"state": state, "nd": nd, "fa": fa})
        states = {}
        for r in rows: states[r["state"]] = states.get(r["state"], 0) + 1
        nd = sum(1 for r in rows if r["nd"]); fa = sum(1 for r in rows if r["fa"])
        m = vm_metrics["widths"][str(w)]
        ok = (m["expected_windows"] == len(expected) and m["observed_windows"] == sum(1 for r in rows if r["state"] != "capture_interruption")
              and m["normal_denominator_windows"] == nd and m["false_alarm_windows"] == fa and m["state_counts"] == states
              and m["state_count_sum"] == len(expected))
        checks.append(check(f"p1_1_vm_recompute_{w}s", ok, {"expected": len(expected), "normal_denominator": nd, "false_alarm_windows": fa, "state_counts": states, "stored": {k: m[k] for k in ("expected_windows", "observed_windows", "normal_denominator_windows", "false_alarm_windows", "state_counts")}}))
    pub = load(p1_1_dir / "public_five_class/blocked.json")
    pub_rows = list(csv.DictReader(open(p1_1_dir / "public_five_class/coverage.csv", encoding="utf-8")))
    checks.append(check("p1_1_public_blocked_honest", pub.get("status") == "blocked" and pub.get("normal_denominator_windows") == 0 and pub.get("false_alarms_per_effective_normal_hour") is None and len(pub_rows) == pub.get("audit", {}).get("frozen_test_windows_in_split_manifest"), {"status": pub.get("status"), "rows": len(pub_rows), "normal_denominator": pub.get("normal_denominator_windows"), "rate": pub.get("false_alarms_per_effective_normal_hour")}))
    checks.append(check("p1_1_all_state_totals_match_grid", bool(vm_metrics.get("all_state_totals_match_grid")), None))
    checks.append(check("p1_1_baseline", baseline_integrity()["ok"], baseline_integrity()))
    out.update({"ok": all(c["ok"] for c in checks), "checks": checks})
    return out


def audit_p1_3(p1_3_dir: Path):
    checks = []
    out = {"dir": str(p1_3_dir)}
    if not p1_3_dir.is_dir():
        return {"ok": False, "checks": [check("p1_3_dir_exists", False, str(p1_3_dir))], **out}
    required = ["protocol.json", "thresholds.json", "ground_truth_manifest.csv", "event_matches.csv", "event_metrics.json", "boundary_tests.json", "manifest.json"]
    missing = [f for f in required if not (p1_3_dir / f).is_file()]
    checks.append(check("p1_3_required_files", not missing, missing))
    if missing:
        return {"ok": False, "checks": checks, **out}
    metrics = load(p1_3_dir / "event_metrics.json")
    thresholds = load(p1_3_dir / "thresholds.json")
    boundary = load(p1_3_dir / "boundary_tests.json")
    checks.append(check("p1_3_thresholds_protocol_hash", metrics.get("thresholds_sha256") == sha256_file(p1_3_dir / "thresholds.json") and thresholds.get("protocol_sha256") == sha256_file(p1_3_dir / "protocol.json"),
                        {"metrics_thresholds_sha": metrics.get("thresholds_sha256"), "actual": sha256_file(p1_3_dir / "thresholds.json"), "thresholds_protocol_sha": thresholds.get("protocol_sha256")}))
    checks.append(check("p1_3_thresholds_frozen_before_test", bool(thresholds.get("frozen_before_test_inference")) and not bool(thresholds.get("test_touched_before_freeze")),
                        {"frozen_at": thresholds.get("frozen_at"), "frozen_before_test_inference": thresholds.get("frozen_before_test_inference"), "test_touched_before_freeze": thresholds.get("test_touched_before_freeze")}))
    n = metrics["new_default"]["test_natural"]["overall"]
    lr = metrics["legacy_raw"]["test_natural"]["overall"]
    n7 = metrics["new_default"]["test_phase7"]["overall"]
    lr7 = metrics["legacy_raw"]["test_phase7"]["overall"]
    checks.append(check("p1_3_test_natural_new_vs_legacy", (n["tp"], n["fp"], n["fn"], n["duplicate_alerts"]) == (3, 0, 0, 0) and (lr["tp"], lr["fp"], lr["fn"], lr["duplicate_alerts"]) == (3, 3, 0, 3),
                        {"new": {k: n[k] for k in ("tp", "fp", "fn", "duplicate_alerts", "precision", "recall")}, "legacy_raw": {k: lr[k] for k in ("tp", "fp", "fn", "duplicate_alerts", "precision", "recall")}}))
    checks.append(check("p1_3_test_phase7_new_vs_legacy", (n7["tp"], n7["fp"], n7["fn"], n7["duplicate_alerts"]) == (3, 0, 0, 0) and (lr7["tp"], lr7["fp"], lr7["fn"], lr7["duplicate_alerts"]) == (3, 4, 0, 4),
                        {"new": {k: n7[k] for k in ("tp", "fp", "fn", "duplicate_alerts", "precision", "recall")}, "legacy_raw": {k: lr7[k] for k in ("tp", "fp", "fn", "duplicate_alerts", "precision", "recall")}}))
    nat_pv = metrics["new_default"]["test_natural"].get("page_visible", {})
    checks.append(check("p1_3_page_visible_not_fabricated", metrics.get("page_visible", {}).get("status") == "NA" and nat_pv.get("status") == "NA" and nat_pv.get("page_visible_latency_p50_s") is None and nat_pv.get("page_visible_latency_p95_s") is None,
                        {"top": metrics.get("page_visible", {}).get("status"), "natural": nat_pv}))
    checks.append(check("p1_3_boundary_tests", bool(boundary.get("all_passed")) and boundary.get("n_tests") == boundary.get("n_passed"), {"n": boundary.get("n_tests"), "passed": boundary.get("n_passed")}))
    # Independent recompute entry (writes only recompute_check.json).
    r = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/_p1_3_events.py"), "--phase", "check", "--run-dir", str(p1_3_dir)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    parsed = None
    for line in reversed((r.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line); break
            except Exception:
                pass
    checks.append(check("p1_3_recompute_33_checks", r.returncode == 0 and bool(parsed and parsed.get("passed") and parsed.get("n_checks") == 33 and parsed.get("n_passed") == 33),
                        {"returncode": r.returncode, "parsed": parsed, "stderr_tail": r.stderr[-500:]}))
    out.update({"ok": all(c["ok"] for c in checks), "checks": checks})
    return out


def audit_p1_4(p1_4_dir: Path):
    checks = []
    out = {"dir": str(p1_4_dir)}
    if not p1_4_dir.is_dir():
        return {"ok": False, "checks": [check("p1_4_dir_exists", False, str(p1_4_dir))], **out}
    required = ["protocol.json", "manifest.json", "summary.json", "per_seed.csv", "paired_events.csv",
                "paired_summary.csv", "window_comparison.csv", "event_truth.csv", "matching_rules.json",
                "raw/val_flow_predictions.csv", "raw/test_flow_predictions.csv", "AUDIT.md"]
    missing = [f for f in required if not (p1_4_dir / f).is_file()]
    checks.append(check("p1_4_required_files", not missing, missing))
    if missing:
        return {"ok": False, "checks": checks, **out}
    summary = load(p1_4_dir / "summary.json")
    decision = summary.get("decision", {})
    strata = {(x.get("history_rule"), x.get("alignment")): x for x in decision.get("by_stratum", [])}
    checks.append(check("p1_4_decision_and_strata", decision.get("overall") == "mixed_or_no_clear_advantage"
                        and strata.get(("fixed_seconds_900", "natural"), {}).get("label") == "15s_advantage"
                        and strata.get(("fixed_seconds_900", "phase7"), {}).get("label") == "mixed_or_no_clear_advantage"
                        and strata.get(("fixed_steps_60", "natural"), {}).get("label") == "15s_advantage"
                        and strata.get(("fixed_steps_60", "phase7"), {}).get("label") == "mixed_or_no_clear_advantage",
                        {"overall": decision.get("overall"), "strata": decision.get("by_stratum")}))
    checks.append(check("p1_4_offline_not_end_to_end", "no browser" in str(summary.get("scope", "")).lower() or "no browser" in str(summary.get("scope", "")),
                        {"scope": summary.get("scope")}))
    checks.append(check("p1_4_event_truth_3", len(summary.get("events", [])) == 3, {"events": [e.get("event_id") for e in summary.get("events", [])]}))
    r = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/_p1_4_paired.py"), "--check", "--run-dir", str(p1_4_dir)],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    checks.append(check("p1_4_recompute_check", r.returncode == 0 and "CHECK PASSED" in txt and "derived tables recomputed and matched: 11" in txt,
                        {"returncode": r.returncode, "stdout_tail": (r.stdout or "")[-1000:], "stderr_tail": (r.stderr or "")[-500:]}))
    out.update({"ok": all(c["ok"] for c in checks), "checks": checks})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1-2-run", default=None)
    ap.add_argument("--p1-2-acceptance", default=None)
    ap.add_argument("--p1-1-dir", default=None)
    ap.add_argument("--p1-3-dir", default=None)
    ap.add_argument("--p1-4-dir", default=None)
    ap.add_argument("--fault-tests", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.p1_2_run) if args.p1_2_run else (latest("results/p1/live15_30m_*") or Path(""))
    acc = Path(args.p1_2_acceptance) if args.p1_2_acceptance else (latest("results/p1/p1_2_acceptance_30m_*") or Path(""))
    p11 = Path(args.p1_1_dir) if args.p1_1_dir else (latest("results/p1/p1_1_continuous_*") or Path(""))
    p13 = Path(args.p1_3_dir) if args.p1_3_dir else (latest("results/p1/p1_3_events_*") or Path(""))
    p14 = Path(args.p1_4_dir) if args.p1_4_dir else (latest("results/p1/p1_4_paired_*") or Path(""))
    out = {
        "audit": "p1_read_only_audit",
        "checked_at": now_iso(),
        "baseline": baseline_integrity(),
        "p1_2": audit_p1_2(run, acc, Path(args.fault_tests) if args.fault_tests else None),
        "p1_1": audit_p1_1(run, p11),
        "p1_3": audit_p1_3(p13),
        "p1_4": audit_p1_4(p14),
    }
    out["all_ok"] = bool(out["baseline"]["ok"] and out["p1_2"]["ok"] and out["p1_1"]["ok"] and out["p1_3"]["ok"] and out["p1_4"]["ok"])
    txt = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
