"""Read-only verification of P1 short-run evidence, including per-window browser coverage."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/audit_106"


def verify(ok, name):
    if not ok:
        raise ValueError(name)


def load(path):
    return json.loads((AUDIT / path).read_text())


def verify_hashes(items):
    for name, target in items.items():
        with (ROOT / name).open("rb") as stream:
            verify(hashlib.file_digest(stream, "sha256").hexdigest() == target, name)
    return len(items)


def browser_report(path):
    data = [json.loads(line) for line in (path / "display.jsonl").read_text().splitlines()]
    verify(data, "missing receipts")
    verify(all(d["run_id"]=="isolated" and d["width_s"] in (15,60) for d in data), "run or width")
    keys = Counter((d["client_id"], d["width_s"], d["start_at"]) for d in data)
    verify(max(keys.values())==1, "same client sent duplicate receipts")
    first = min(d["start_at"] for d in data)
    summary = json.loads((path / "summary.json").read_text())
    verify(summary["speed"] == 1 and summary["synthetic"] and summary["wall_seconds"] >= 300,
           "requires a complete real-clock synthetic test")
    verify(len(data)==summary["received"], "receipt count")
    for width in (15,60):
        observed = {d["start_at"] for d in data if d["width_s"]==width and
                    d["page_visible"] and d["page_focused"] and d["page_foreground"]}
        verify(observed == set(range(first,first+300,width)), f"coverage {width}")
        summary[f"foreground_windows_{width}"] = len(observed)
    summary["clients_with_receipts"] = len({d["client_id"] for d in data})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--display-dir",type=Path,default=AUDIT/"display_verified")
    parser.add_argument("--skip-display", action="store_true", help="verify offline results only")
    args = parser.parse_args()
    report = {"code_files":verify_hashes(load("code_sha256.json"))}
    baseline = ROOT/"results/activity_clock/baseline_sha256.json"
    verify(hashlib.sha256(baseline.read_bytes()).hexdigest() ==
           "74597791a11c7d60dd9c63352974b09a44967b3d69f73079c14a06298daf9e8e", "baseline changed")
    report["baseline_files"]=verify_hashes(json.loads(baseline.read_text()))
    online=load("online.json")
    verify(online["boundaries"] and online["cpu_busy"]>online["cpu_idle"],"CPU or boundaries")
    verify(load("final_faults/fault_tests.json")["all_checks_ok"],"faults")
    verify(load("p1_recheck.json")["all_ok"],"previous P1 regression")
    history=load("history/summary.json")
    verify(history["batch_cases_passed"]==12 and all(history[k] for k in
           ("offline_online_15s_all_match","offline_online_60s_real_match","restart_segment_match")),
           "history regression")
    for phase, name in [("0","natural"),("7","phase7")]:
        result=load("parity.json")[phase]
        verify(result["match"] and result["events"]==result["recovered"]==3 and
               result["triggers"]==sum(map(len,online[name].values())),name)
    check=load("visibility.json")
    verify(all(check[k] for k in ("retry","dedup","hidden","focus_restored","superseded_skipped")),
           "browser callbacks")
    report["offline_checks"]="pass"
    report["browser"]=None if args.skip_display else browser_report(args.display_dir)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
