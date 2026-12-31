#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""122A P2 evidence: real temp training writes per-epoch actual order evidence;
verify recomputes it; tamper/truncation/digest faults are rejected; old 121
legacy traces still pass the old checks without retroactive writing.
Only temp dirs and this evidence directory are written; no formal training."""
from __future__ import annotations
import hashlib, json, shutil, subprocess, sys, tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path("/Users/polaris/项目/2027-thesis-network-anomaly")
REV = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
ORIG = ROOT / "results/p2/m4b_no_service_20261231_1250"
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / "scripts/p2/m4b_no_service_train.py"
VERIFY = ROOT / "scripts/p2/m4b_no_service_verify.py"
CFG = ROOT / "configs/p2/m4b_no_service_protocol.yaml"
sys.path.insert(0, str(ROOT))
from scripts.p2 import m4b_no_service_verify as nv  # noqa: E402
from scripts.p2 import m4b_no_service_common as nsc  # noqa: E402
from scripts.p2 import m4b_train_adapter as adapter  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_verify_task(run_dir: Path):
    return subprocess.run([sys.executable, "-B", str(VERIFY), "--mode", "task", "--fold", "fold_a",
                           "--seed", "42", "--run-dir", str(run_dir)],
                          cwd=str(ROOT), capture_output=True, text=True)


def parse_verify_out(txt: str):
    lines = [l for l in txt.strip().splitlines() if l.strip().startswith("{")]
    if not lines:
        return {}
    try:
        return json.loads(lines[-1])
    except Exception:  # noqa: BLE001
        return {}


def main():
    ev = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
          "no_formal_training": True, "cases": {}}
    with tempfile.TemporaryDirectory(prefix="order122b_") as td:
        tmp = Path(td); run = tmp / "run"
        tr_cmd = [sys.executable, "-B", str(TRAIN), "--config", str(CFG), "--no-snapshots",
                  "--run-dir", str(run), "--seeds", "42", "--folds", "fold_a", "--phase", "all",
                  "--test-budget", "1"]
        tr = subprocess.run(tr_cmd, cwd=str(ROOT), capture_output=True, text=True)
        trace_path = run / "arch/order_traces/G1_no_service/fold_a_seed_42.json"
        audit_path = run / "arch/audits/G1_no_service/fold_a_seed_42.json"
        trace = json.loads(trace_path.read_text()) if trace_path.exists() else {}
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
        actual = trace.get("actual_epochs", [])
        n_train = int(trace.get("n_train", -1))
        ev["cases"]["new_run_per_epoch_trace"] = {
            "train_rc": tr.returncode, "train_stdout_tail": tr.stdout.strip().splitlines()[-3:],
            "trace_exists": trace_path.exists(), "order_evidence_version": trace.get("order_evidence_version"),
            "epochs_run": trace.get("epochs_run"), "n_train": n_train,
            "actual_epochs_len": len(actual),
            "all_sequences_fixed_order": bool(actual and all(e.get("window_index_sequence") == list(range(n_train)) for e in actual)),
            "all_matches_plan": bool(actual and all(e.get("matches_plan") is True for e in actual)),
            "actual_epochs_sha256_binds": bool(actual and trace.get("actual_epochs_sha256") == adapter.epochs_evidence_digest(actual)),
            "audit_version": audit.get("order_evidence_version"),
            "audit_digest_matches_trace": audit.get("actual_epochs_sha256") == trace.get("actual_epochs_sha256"),
            "epoch_evidence_schema": trace.get("epoch_evidence_schema"),
            "epoch0_window_index_sequence_first_last": (actual[0]["window_index_sequence"][:3] + ["..."] + actual[0]["window_index_sequence"][-3:]) if actual else None,
        }
        # clean verify
        v0 = run_verify_task(run)
        o0 = parse_verify_out(v0.stdout)
        ev["cases"]["clean_v2_verify"] = {
            "rc": v0.returncode, "passed": o0.get("passed"),
            "order_epoch_evidence": o0.get("summary", {}).get("order_epoch_evidence"),
        }
        # tamper cases on copies of the tiny temp run
        tamper_specs = {}
        def add_case(name, fn):
            dst = tmp / f"tamper_{name}"; shutil.copytree(run, dst)
            tp = dst / "arch/order_traces/G1_no_service/fold_a_seed_42.json"
            t = json.loads(tp.read_text()); fn(t); tp.write_text(json.dumps(t, ensure_ascii=False, indent=2) + "\n")
            r = run_verify_task(dst); o = parse_verify_out(r.stdout)
            ev["cases"][f"tamper_{name}"] = {"rc": r.returncode, "passed": o.get("passed"),
                "failed_checks": o.get("failed"), "order_epoch_evidence": o.get("summary", {}).get("order_epoch_evidence")}
        def perm(t):
            seq = t["actual_epochs"][0]["window_index_sequence"]
            seq[0], seq[1] = seq[1], seq[0]
        def trunc(t):
            t["actual_epochs"] = t["actual_epochs"][:0]
        def dg(t):
            t["actual_epochs"][0]["fingerprint_digest"] = "0" * 64
        def seqdg(t):
            t["actual_epochs"][0]["window_sequence_digest"] = "0" * 64
        for nm, fn in (("permutation", perm), ("truncation", trunc), ("fingerprint_digest", dg), ("sequence_digest", seqdg)):
            add_case(nm, fn)
        # legacy 121 trace: direct verify_task on revision dir (read-only; no CLI write)
        try:
            import scripts.p2.m4b_no_service_train as train_mod
            cfg, protocol_sha = nsc.load_run_config(REV)
            data, man = nsc.load_manifest_and_data(cfg)
            run_id = str(cfg["output"]["run_id"])
            bound = train_mod.load_bound(REV, nsc.ns) if hasattr(nsc, "ns") else None
            if bound is None:
                from scripts.p2 import m4b_no_service_arch as ns_arch
                bound = train_mod.load_bound(REV, ns_arch)
            lr = nv.verify_task("fold_a", 42, REV, data, cfg, man, protocol_sha, run_id, bound=bound)
            ev["cases"]["legacy_121_trace"] = {
                "passed": lr.get("passed"), "failed": lr.get("failed"),
                "order_epoch_evidence": lr.get("summary", {}).get("order_epoch_evidence"),
                "trace_version": json.loads((REV / "arch/order_traces/G1_no_service/fold_a_seed_42.json").read_text()).get("order_evidence_version"),
            }
        except Exception as exc:  # noqa: BLE001
            ev["cases"]["legacy_121_trace"] = {"error": f"{type(exc).__name__}: {exc}"}
    # legacy traces byte-identical origin vs revision
    legs = [f"arch/order_traces/G1_no_service/{fold}_seed_{seed}.json" for seed in (42, 2027, 3407) for fold in ("fold_a", "fold_b")]
    ev["legacy_order_traces_unchanged_origin_vs_revision"] = all(sha(ORIG / p) == sha(REV / p) for p in legs)
    ev["legacy_trace_sha256"] = {p: sha(REV / p) for p in legs}
    c = ev["cases"]
    ev["all_ok"] = bool(
        c["new_run_per_epoch_trace"]["train_rc"] == 0 and
        c["new_run_per_epoch_trace"]["trace_exists"] and
        c["new_run_per_epoch_trace"]["order_evidence_version"] == 2 and
        c["new_run_per_epoch_trace"]["actual_epochs_len"] == c["new_run_per_epoch_trace"]["epochs_run"] and
        c["new_run_per_epoch_trace"]["all_sequences_fixed_order"] and
        c["new_run_per_epoch_trace"]["all_matches_plan"] and
        c["new_run_per_epoch_trace"]["actual_epochs_sha256_binds"] and
        c["new_run_per_epoch_trace"]["audit_version"] == 2 and
        c["new_run_per_epoch_trace"]["audit_digest_matches_trace"] and
        c["clean_v2_verify"]["rc"] == 0 and c["clean_v2_verify"]["passed"] is True and
        c["clean_v2_verify"]["order_epoch_evidence"]["passed"] is True and
        all(c[f"tamper_{n}"]["rc"] != 0 and c[f"tamper_{n}"]["passed"] is False and
            "order_epoch_evidence" in (c[f"tamper_{n}"]["failed_checks"] or [])
            for n in ("permutation", "truncation", "fingerprint_digest", "sequence_digest")) and
        c["legacy_121_trace"].get("passed") is True and
        c["legacy_121_trace"].get("order_epoch_evidence", {}).get("legacy") is True and
        ev["legacy_order_traces_unchanged_origin_vs_revision"])
    (OUT / "order_evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": ev["all_ok"],
                      "new": {k: c["new_run_per_epoch_trace"][k] for k in ["train_rc", "order_evidence_version", "epochs_run", "n_train", "actual_epochs_len", "all_matches_plan", "actual_epochs_sha256_binds", "audit_digest_matches_trace"]},
                      "clean": c["clean_v2_verify"],
                      "tampers": {k: (c[k]["rc"], c[k]["passed"], c[k]["failed_checks"]) for k in c if k.startswith("tamper_")},
                      "legacy": c["legacy_121_trace"]}, ensure_ascii=False, indent=2))
    return 0 if ev["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
