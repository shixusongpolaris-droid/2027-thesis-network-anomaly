#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""122A P1 negative tests for the revised review.

Each case copies the revision run to a temp dir, mutates the 63-row derived
tables, and runs the project review entry.  Every fault must be rejected
(non-zero exit, all_passed=false) with the independent recomputation naming
the first differing field.  The frozen original RUN is never touched.
"""
from __future__ import annotations

import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/polaris/项目/2027-thesis-network-anomaly")
REV = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
OUT = Path(__file__).resolve().parent
VERIFY = ROOT / "scripts/p2/m4b_no_service_verify.py"


def mutate_subitem_plus_one(root: Path):
    p = root / "m4b_no_service_error_decomposition.csv"
    df = pd.read_csv(p)
    m = (df.scope == "per_seed_oof") & (df.seed == 42) & (df.true_class == "Scan")
    assert m.sum() == 1
    i = df.index[m][0]
    before = int(df.loc[i, "both_miss"])
    df.loc[i, "both_miss"] = before + 1
    df.to_csv(p, index=False)
    return {"row": "per_seed_oof|42|Scan", "field": "both_miss", "before": before, "after": before + 1}


def mutate_equal_transfer(root: Path):
    p = root / "m4b_no_service_error_decomposition.csv"
    df = pd.read_csv(p)
    m = (df.scope == "per_seed_oof") & (df.seed == 2027) & (df.true_class == "DoS/DDoS")
    assert m.sum() == 1
    i = df.index[m][0]
    bm = int(df.loc[i, "both_miss"]); g1 = int(df.loc[i, "only_g1_miss"])
    assert bm > 0 and g1 > 0
    df.loc[i, "both_miss"] = bm - 1
    df.loc[i, "only_g1_miss"] = g1 + 1
    df.to_csv(p, index=False)
    return {"row": "per_seed_oof|2027|DoS/DDoS",
            "before": {"both_miss": bm, "only_g1_miss": g1},
            "after": {"both_miss": bm - 1, "only_g1_miss": g1 + 1},
            "note": "parent both_wrong and subitem sum unchanged; equal transfer between subitems"}


def mutate_empty_label(root: Path):
    p = root / "m4b_no_service_error_decomposition.csv"
    df = pd.read_csv(p)
    m = (df.scope == "per_seed_oof") & (df.seed == 42) & (df.true_class == "ALL_CLASSES")
    i = df.index[m][0]
    df.loc[i, "true_class"] = ""
    df.to_csv(p, index=False)
    return {"row": "per_seed_oof|42|ALL_CLASSES", "field": "true_class", "after": "empty string"}


def mutate_missing_row(root: Path):
    p = root / "m4b_no_service_error_decomposition.csv"
    df = pd.read_csv(p)
    m = (df.scope == "per_seed_oof") & (df.seed == 2027) & (df.true_class == "ALL_CLASSES")
    assert m.sum() == 1
    df = df.drop(df.index[m])
    df.to_csv(p, index=False)
    return {"dropped": "per_seed_oof|2027|ALL_CLASSES", "remaining_rows": int(len(df))}


def mutate_duplicate_row(root: Path):
    p = root / "m4b_no_service_error_decomposition.csv"
    df = pd.read_csv(p)
    m = (df.scope == "per_seed_oof") & (df.seed == 3407) & (df.true_class == "ALL_ATTACK")
    i = df.index[m][0]
    df = pd.concat([df, df.loc[[i]]], ignore_index=True)
    df.to_csv(p, index=False)
    return {"duplicated": "per_seed_oof|3407|ALL_ATTACK", "rows": int(len(df))}


def mutate_convention_tamper(root: Path):
    p = root / "m4b_no_service_error_decomposition_120b_convention.csv"
    df = pd.read_csv(p)
    m = (df.scope == "per_seed_oof") & (df.seed == 42) & (df.true_class == "Scan")
    i = df.index[m][0]
    before = int(df.loc[i, "both_wrong_both_normal"])
    df.loc[i, "both_wrong_both_normal"] = before + 1
    df.to_csv(p, index=False)
    return {"row": "per_seed_oof|42|Scan", "field": "both_wrong_both_normal", "before": before, "after": before + 1}


CASES = [
    ("clean_positive", None),
    ("subitem_plus_one", mutate_subitem_plus_one),
    ("equal_transfer", mutate_equal_transfer),
    ("empty_label", mutate_empty_label),
    ("missing_row", mutate_missing_row),
    ("duplicate_row", mutate_duplicate_row),
    ("convention_tamper", mutate_convention_tamper),
]


def main() -> int:
    rows = []
    log_lines = []
    for name, fn in CASES:
        with tempfile.TemporaryDirectory(prefix=f"neg122b_{name}_") as tmp:
            root = Path(tmp)
            dest = root / "run"
            shutil.copytree(REV, dest)
            detail = {}
            if fn is not None:
                detail = fn(dest)
            log_dir = root / "logs"
            r = subprocess.run([sys.executable, "-B", str(VERIFY), "--mode", "review",
                                "--run-dir", str(dest), "--log-dir", str(log_dir)],
                               cwd=str(ROOT), capture_output=True, text=True)
            ir = {}
            p = dest / "independent_review.json"
            if p.exists():
                try:
                    ir = json.loads(p.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    ir = {}
            decomp = ir.get("error_decomposition_full_check", {})
            first = None
            for k in ("ed", "same_key", "convention_120b"):
                sub = decomp.get(k, {})
                if sub.get("mismatches"):
                    first = {"table": k, "first": sub["mismatches"][0], "n": sub.get("n_mismatches")}
                    break
                if sub.get("structure"):
                    first = {"table": k, "first": sub["structure"][0], "n": len(sub["structure"])}
                    break
            expect_reject = fn is not None
            rejected = (r.returncode != 0) and (ir.get("all_passed") is False)
            ok = (not expect_reject and r.returncode == 0 and ir.get("all_passed") is True) or \
                 (expect_reject and rejected and bool(first))
            rec = {"case": name, "expected": "reject" if expect_reject else "pass",
                   "returncode": r.returncode, "all_passed": ir.get("all_passed"),
                   "ok": bool(ok), "mutation": detail, "first_diff": first,
                   "stdout_tail": r.stdout.strip().splitlines()[-3:],
                   "stderr_tail": r.stderr.strip().splitlines()[-2:]}
            rows.append(rec)
            log_lines.append(json.dumps(rec, ensure_ascii=False))
            print(f"[{name}] expected={rec['expected']} rc={r.returncode} passed={ir.get('all_passed')} ok={ok} first={first}")
    summary = {"generated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
               "run_dir": "results/p2/m4b_no_service_122b_20261231_1500",
               "review_script": "scripts/p2/m4b_no_service_verify.py",
               "cases": rows,
               "all_ok": bool(all(r["ok"] for r in rows)),
               "n_cases": len(rows)}
    (OUT / "negative_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "negative_review_122b.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("ALL_OK", summary["all_ok"], "cases", len(rows))
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
