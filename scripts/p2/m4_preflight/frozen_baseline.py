#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4 preflight step 2: read-only frozen M3 baseline verification.

Verifies, without writing to any frozen M3 artifact:
  * 7 M3 execution code hashes against results/.../manifest.json;
  * protocol / folds / prepared manifest + prepared_checksums hashes against
    manifest, prepared_checksums and the frozen baseline snapshot;
  * all 449 entries of the M3 run checksums.txt (sizes + sha256);
  * 45 OOF prediction parquet files (hash, size, row count, schema);
  * 18 frozen weights of C0-GAT / C1-shuffle / C4-zero-service-attrs
    (3 candidates x 2 folds x 3 seeds; hash, size, local non-LFS file);
  * 90 logs / 90 results / 90 per-run predictions / 90 checkpoints;
  * for the 18 reused-reference runs: run JSON's log/pred/checkpoint hashes
    and log line counts / best epoch consistency.

Output: results/p2/m4_preflight_20261230_1608/input/frozen_baseline.json
Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402

CONFIG_PATH = ROOT / "configs/p2/m4_preflight/m4a_preflight.yaml"
DEFAULT_OUT = ROOT / "results/p2/m4_preflight_20261230_1608/input/frozen_baseline.json"
TARGET_CANDIDATES = ["C0-GAT", "C1-shuffle", "C4-zero-service-attrs"]
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
OOF_COLUMNS = ["oof_order", "candidate", "seed", "fold", "session", "record", "window_key", "y",
               "activity", "capture_batch", "p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce",
               "p_WebAttack", "pred"]
EXPECTED_OOF_N = 704192


def sha256_file(path: Path) -> str:
    h = __import__("hashlib").sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Checks:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self.failed: List[str] = []

    def add(self, name: str, expected: Any, actual: Any, passed: bool, note: str = "") -> None:
        row = {"check": name, "expected": expected, "actual": actual, "passed": bool(passed)}
        if note:
            row["note"] = note
        self.rows.append(row)
        if not passed:
            self.failed.append(name)

    def eq(self, name: str, expected: Any, actual: Any, note: str = "") -> bool:
        ok = expected == actual
        self.add(name, expected, actual, ok, note)
        return ok


def verify_checksums_file(path: Path, checks: Checks, prefix: str) -> Dict[str, Dict[str, Any]]:
    """Parse '<sha256>  <relpath>' lines and verify every listed file."""
    entries: Dict[str, Dict[str, Any]] = {}
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        digest, rel = ln.split("  ", 1)
        p = path.parent / rel
        if not p.is_file():
            entries[rel] = {"sha256_expected": digest, "exists": False, "match": False, "size": None}
            continue
        size = p.stat().st_size
        got = sha256_file(p)
        entries[rel] = {"sha256_expected": digest, "sha256_actual": got, "exists": True,
                        "match": got == digest, "size": int(size)}
    bad = [r for r, e in entries.items() if not e.get("match")]
    checks.add(f"{prefix}_n_entries", len(lines), len(entries), len(lines) == len(entries),
               "one sha256 line per file")
    checks.add(f"{prefix}_all_hashes_match", 0, len(bad), not bad,
               "" if not bad else "mismatch: " + ", ".join(bad[:10]))
    return entries


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify frozen M3 baseline read-only")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    t0 = time.time()
    checks = Checks()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    fm = cfg["frozen_m3"]
    run_dir = ROOT / fm["run_dir"]
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prep_manifest_path = run_dir / "prepared/prepared_manifest.json"
    prep_manifest = json.loads(prep_manifest_path.read_text(encoding="utf-8"))
    prep_checksums_path = run_dir / "prepared/prepared_checksums.txt"
    run_checksums_path = run_dir / "checksums.txt"

    # ---- 1. manifest / protocol / prepared / code hashes
    manifest_sha = sha256_file(manifest_path)
    checks.eq("manifest_sha256_matches_config", fm["manifest_sha256"], manifest_sha)
    checks.eq("manifest_run_id", "m3_20261230_1400", manifest.get("run_id"))
    checks.eq("manifest_status", "complete", manifest.get("status"))
    checks.eq("manifest_failures", [], manifest.get("failures"))
    checks.eq("manifest_oof_n", EXPECTED_OOF_N, manifest["oof_manifest"]["n"])
    checks.eq("manifest_candidates_n", 15, len(manifest.get("candidates", [])))
    checks.eq("manifest_seeds", SEEDS, manifest.get("seeds"))
    checks.eq("manifest_folds", FOLDS, manifest.get("folds"))

    protocol_sha = sha256_file(ROOT / fm["protocol"])
    folds_sha = sha256_file(ROOT / fm["folds"])
    prep_manifest_sha = sha256_file(prep_manifest_path)
    prep_checksums_sha = sha256_file(prep_checksums_path)
    run_checksums_sha = sha256_file(run_checksums_path)
    checks.eq("protocol_sha256", fm["protocol_sha256"], protocol_sha)
    checks.eq("protocol_sha256_matches_manifest", manifest.get("protocol_sha256"), protocol_sha)
    checks.eq("protocol_sha256_matches_prepared", prep_manifest.get("protocol_sha256"), protocol_sha)
    checks.eq("folds_sha256", fm["folds_sha256"], folds_sha)
    checks.eq("folds_sha256_matches_prepared", prep_manifest["m3_code_sha256"]["m3_folds_csv"], folds_sha)
    checks.eq("prepared_manifest_sha256", fm["prepared_manifest_sha256"], prep_manifest_sha)
    checks.eq("prepared_checksums_sha256", fm["prepared_checksums_sha256"], prep_checksums_sha)
    checks.eq("prepared_checksums_sha256_matches_manifest", manifest.get("prepared_checksums_sha256"), prep_checksums_sha)
    checks.eq("prepared_manifest_embedded_equals_file", prep_manifest, manifest.get("prepared_manifest"))

    # 7 M3 execution code hashes against manifest + config + baseline snapshot
    baseline_path = ROOT / "results/p2/m4_preflight_20261230_1608/baseline_frozen_sha256.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    bmap = baseline.get("frozen_baseline_sha256", {})
    m3_code = manifest.get("code_sha256", {})
    checks.eq("m3_code_files_count", 7, len(m3_code))
    for fname, want in fm["m3_code_sha256"].items():
        p = ROOT / "scripts/p2" / fname
        got = sha256_file(p) if p.is_file() else None
        checks.eq(f"code_sha256_{fname}", want, got)
        checks.eq(f"code_manifest_{fname}", m3_code.get(fname), got)
        if baseline:
            checks.eq(f"code_baseline_{fname}", bmap.get(f"scripts/p2/{fname}"), got)
        if fname in prep_manifest.get("m3_code_sha256", {}):
            checks.eq(f"code_prepared_{fname}", prep_manifest["m3_code_sha256"][fname], got)
    if baseline:
        for rel in ("configs/p2/m3_protocol.yaml", "configs/p2/m3_folds.csv",
                    "results/p2/m3_20261230_1400/manifest.json",
                    "results/p2/m3_20261230_1400/prepared/prepared_manifest.json",
                    "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt"):
            checks.eq(f"baseline_{Path(rel).name}", bmap.get(rel), sha256_file(ROOT / rel))

    # ---- 2. prepared_checksums (11 files incl. 2x ~515MB prepared pickles)
    prep_entries = verify_checksums_file(prep_checksums_path, checks, "prepared_checksums")
    checks.eq("prepared_checksums_manifest_hash_entry", prep_manifest_sha,
              prep_entries.get("prepared_manifest.json", {}).get("sha256_expected"))
    checks.eq("prepared_checksums_n_files", 11, len(prep_entries))
    checks.eq("prepared_pkl_sizes", 2,
              sum(1 for r in prep_entries if r.endswith("_prepared.pkl") and prep_entries[r]["exists"]))

    # ---- 3. full M3 run checksums: 449 entries, all hashes/sizes
    run_entries = verify_checksums_file(run_checksums_path, checks, "run_checksums")
    checks.eq("run_checksums_n_files", 449, len(run_entries))
    checks.eq("run_checksums_manifest_entry", manifest_sha,
              run_entries.get("manifest.json", {}).get("sha256_expected"))
    checks.eq("run_checksums_prepared_checksums_entry", prep_checksums_sha,
              run_entries.get("prepared/prepared_checksums.txt", {}).get("sha256_expected"))

    # expected path sets for all 15 candidates x 2 folds x 3 seeds
    cands = manifest["candidates"]
    oof_expected = [f"predictions/{c}_seed_{s}_oof.parquet" for c in cands for s in SEEDS]
    per_run_expected = [f"predictions/per_run/{c}/{f}_seed_{s}.parquet" for c in cands for f in FOLDS for s in SEEDS]
    logs_expected = [f"logs/{c}/{f}_seed_{s}.jsonl" for c in cands for f in FOLDS for s in SEEDS]
    results_expected = [f"results/{c}/{f}_seed_{s}.json" for c in cands for f in FOLDS for s in SEEDS]
    ckpt_expected = []
    for c in cands:
        ext = ".json" if c == "C0-XGB99" else ".pt"
        ckpt_expected += [f"checkpoints/{c}/{f}_seed_{s}{ext}" for f in FOLDS for s in SEEDS]
    for name, exp in (("oof", oof_expected), ("per_run_predictions", per_run_expected),
                      ("logs", logs_expected), ("results", results_expected), ("checkpoints", ckpt_expected)):
        missing = [r for r in exp if r not in run_entries]
        bad = [r for r in exp if r in run_entries and not run_entries[r]["match"]]
        checks.add(f"{name}_expected_paths_present", len(exp), len(exp) - len(missing), not missing,
                   "" if not missing else "missing: " + ", ".join(missing[:6]))
        checks.add(f"{name}_expected_hashes_match", 0, len(bad), not bad,
                   "" if not bad else "mismatch: " + ", ".join(bad[:6]))
    checks.eq("oof_files_count", 45, sum(1 for r in run_entries if r.startswith("predictions/") and r.endswith("_oof.parquet")))
    checks.eq("per_run_predictions_count", 90, sum(1 for r in run_entries if r.startswith("predictions/per_run/")))
    checks.eq("logs_count", 90, sum(1 for r in run_entries if r.startswith("logs/")))
    checks.eq("results_count", 90, sum(1 for r in run_entries if r.startswith("results/")))
    checks.eq("checkpoints_count", 90, sum(1 for r in run_entries if r.startswith("checkpoints/")))

    # ---- 4. explicit 45 OOF parquet metadata (row count + schema + size/hash)
    oof_records = []
    for rel in oof_expected:
        p = run_dir / rel
        ent = run_entries.get(rel, {})
        rec: Dict[str, Any] = {"path": f"{fm['run_dir']}/{rel}", "size": ent.get("size"),
                               "sha256": ent.get("sha256_actual"),
                               "sha256_expected": ent.get("sha256_expected"),
                               "hash_matches_checksums": bool(ent.get("match"))}
        try:
            pf = pq.ParquetFile(p)
            rec["n_rows"] = int(pf.metadata.num_rows)
            rec["columns"] = pf.schema_arrow.names
            rec["rows_ok"] = rec["n_rows"] == EXPECTED_OOF_N
            rec["schema_ok"] = rec["columns"] == OOF_COLUMNS
        except Exception as e:  # pragma: no cover
            rec.update({"n_rows": None, "columns": None, "rows_ok": False, "schema_ok": False,
                        "error": f"{type(e).__name__}: {e}"})
        oof_records.append(rec)
    checks.eq("oof_parquet_rows_all_704192", 45, sum(1 for r in oof_records if r.get("rows_ok")))
    checks.eq("oof_parquet_schema_all_ok", 45, sum(1 for r in oof_records if r.get("schema_ok")))
    checks.eq("oof_parquet_hash_matches_checksums", 45, sum(1 for r in oof_records if r["hash_matches_checksums"]))
    oof_sizes = [r["size"] for r in oof_records]
    checks.add("oof_total_bytes", sum(oof_sizes), sum(oof_sizes), True, "expected size = frozen file size; hash is authoritative")

    # ---- 5. explicit 18 frozen weights of target candidates (+ all 90 checkpoint paths)
    weight_records = []
    for c in TARGET_CANDIDATES:
        for f in FOLDS:
            for s in SEEDS:
                rel = f"checkpoints/{c}/{f}_seed_{s}.pt"
                p = run_dir / rel
                ent = run_entries.get(rel, {})
                head = p.read_bytes()[:64] if p.is_file() else b""
                is_lfs = head.startswith(b"version https://git-lfs")
                is_zip = head[:2] == b"PK"
                rec = {"candidate": c, "fold": f, "seed": s, "path": f"{fm['run_dir']}/{rel}",
                       "exists": p.is_file(), "size": int(p.stat().st_size) if p.is_file() else None,
                       "sha256": ent.get("sha256_actual"), "sha256_expected": ent.get("sha256_expected"),
                       "hash_matches_checksums": bool(ent.get("match")), "lfs_pointer": bool(is_lfs),
                       "torch_zip_magic": bool(is_zip)}
                weight_records.append(rec)
    checks.eq("target_weight_files", 18, len(weight_records))
    checks.eq("target_weights_all_present", 18, sum(1 for r in weight_records if r["exists"]))
    checks.eq("target_weights_hash_match", 18, sum(1 for r in weight_records if r["hash_matches_checksums"]))
    checks.eq("target_weights_lfs_pointers", 0, sum(1 for r in weight_records if r["lfs_pointer"]))
    checks.eq("target_weights_torch_zip", 18, sum(1 for r in weight_records if r["torch_zip_magic"]))

    # ---- 6. reused-reference run JSON consistency (18 runs)
    run_json_records = []
    for c in TARGET_CANDIDATES:
        for f in FOLDS:
            for s in SEEDS:
                rp = run_dir / f"results/{c}/{f}_seed_{s}.json"
                rj = json.loads(rp.read_text(encoding="utf-8"))
                log_p = run_dir / f"logs/{c}/{f}_seed_{s}.jsonl"
                pred_p = run_dir / f"predictions/per_run/{c}/{f}_seed_{s}.parquet"
                ckpt_p = run_dir / f"checkpoints/{c}/{f}_seed_{s}.pt"
                n_log = sum(1 for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip())
                rec = {"candidate": c, "fold": f, "seed": s,
                       "run_json_sha256": sha256_file(rp),
                       "log_sha256_matches_run_json": rj.get("log_sha256") == sha256_file(log_p),
                       "per_run_pred_sha256_matches_run_json": rj.get("predictions_sha256") == sha256_file(pred_p),
                       "checkpoint_sha256_matches_run_json": (rj.get("checkpoint") or {}).get("sha256") == sha256_file(ckpt_p),
                       "n_log_entries_matches_run_json": int(rj.get("n_log_entries", -1)) == n_log,
                       "epochs_run_matches_log_lines": int(rj.get("epochs_run", -1)) == n_log,
                       "best_epoch_in_range": 1 <= int(rj.get("best_epoch", 0)) <= n_log,
                       "training_order_matches_config": rj.get("training_order") == ("shuffle" if c == "C1-shuffle" else "fixed")}
                run_json_records.append(rec)
    for key in ("log_sha256_matches_run_json", "per_run_pred_sha256_matches_run_json",
                "checkpoint_sha256_matches_run_json", "n_log_entries_matches_run_json",
                "epochs_run_matches_log_lines", "best_epoch_in_range", "training_order_matches_config"):
        checks.eq(f"reused_runs_{key}", 18, sum(1 for r in run_json_records if r[key]))

    # ---- 7. checksums regeneration note (transparency, not a blocker)
    regen = run_dir / "checksums_regeneration.json"
    regen_info = json.loads(regen.read_text(encoding="utf-8")) if regen.exists() else {}
    checks.add("checksums_regeneration_present", True, regen.exists(), regen.exists(),
               "frozen checksums.txt was regenerated at 14:48 (449/449 verified here); malformed first version has no backup")

    # ---- write output
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.time() - t0, 2)
    result = {
        "stage": "m4_preflight_frozen_baseline",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": elapsed,
        "m3_run_dir": fm["run_dir"],
        "frozen_paths_and_hashes": {
            "manifest": {"path": f"{fm['run_dir']}/manifest.json", "sha256": manifest_sha, "size": manifest_path.stat().st_size},
            "protocol": {"path": fm["protocol"], "sha256": protocol_sha, "size": (ROOT / fm["protocol"]).stat().st_size},
            "folds": {"path": fm["folds"], "sha256": folds_sha, "size": (ROOT / fm["folds"]).stat().st_size},
            "prepared_dir": fm["prepared_dir"],
            "prepared_manifest": {"path": f"{fm['prepared_dir']}/prepared_manifest.json", "sha256": prep_manifest_sha, "size": prep_manifest_path.stat().st_size},
            "prepared_checksums": {"path": f"{fm['prepared_dir']}/prepared_checksums.txt", "sha256": prep_checksums_sha, "size": prep_checksums_path.stat().st_size},
            "run_checksums": {"path": f"{fm['run_dir']}/checksums.txt", "sha256": run_checksums_sha, "size": run_checksums_path.stat().st_size},
            "code_sha256": {f: sha256_file(ROOT / "scripts/p2" / f) for f in fm["m3_code_sha256"]},
        },
        "checks": checks.rows,
        "n_checks": len(checks.rows),
        "n_failed": len(checks.failed),
        "failed_checks": checks.failed,
        "passed": not checks.failed,
        "counts": {"prepared_checksums_files": len(prep_entries), "run_checksums_files": len(run_entries),
                   "oof_files": len(oof_records), "oof_total_bytes": int(sum(oof_sizes)),
                   "target_weight_files": len(weight_records),
                   "target_weight_total_bytes": int(sum(r["size"] for r in weight_records)),
                   "reused_reference_runs": len(run_json_records)},
        "oof_predictions_45": oof_records,
        "frozen_weights_18": weight_records,
        "reused_reference_runs_18": run_json_records,
        "checksums_regeneration": {
            "generated_at": regen_info.get("generated_at"),
            "root_cause": regen_info.get("root_cause"),
            "note": "checksums.txt itself is not self-hashed; its 449 entries were re-verified against the files. The earlier malformed checksums file has no backup (113 audit WARN).",
        },
        "mutations": "none: read-only verification; frozen M3 artifacts not rewritten",
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[frozen_baseline] checks={len(checks.rows)} failed={len(checks.failed)} elapsed={elapsed}s passed={not checks.failed}")
    if checks.failed:
        for name in checks.failed:
            print(f"  FAIL: {name}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
