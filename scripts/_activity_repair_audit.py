# -*- coding: utf-8 -*-
"""Read-only integrity / data / baseline replay audits for the P0-2 repair run.

Usage (from repo root):
    .venv/bin/python -B scripts/_activity_repair_audit.py --run results/activity_repair/20261229_2325
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _activity_repair_lib as lib

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
args = ap.parse_args()
RUN = Path(args.run)
assert RUN.is_dir(), RUN
assert (RUN / "protocol.json").is_file(), "protocol.json missing"

torch.set_num_threads(4)
scope = json.loads((lib.DATA / "fit_scope.json").read_text())
plan = pd.read_csv(lib.DATA / "split_manifest.csv")
plan["window_1min"] = plan.window_1min.astype(str)
rows = pd.read_csv(lib.DATA / "rows.csv.gz")
rows["window_1min"] = rows.window_1min.astype(str)
baseline_metrics = json.loads((lib.DATA / "activity_holdout_metrics.json").read_text())
graphs = torch.load(lib.DATA / "graphs.pt", map_location="cpu", weights_only=False)

# ------------------------------------------------------------------ baseline manifest + artifacts
base_manifest = lib.BASELINE / "baseline_sha256.json"
manifest_sha = lib.sha(base_manifest)
items = json.loads(base_manifest.read_text())
bad_manifest = [n for n, e in items.items() if not Path(n).is_file() or lib.sha(Path(n)) != e]
audit = {
    "run": str(RUN),
    "baseline_manifest_sha256": manifest_sha,
    "baseline_manifest_expected": "74597791a11c7d60dd9c63352974b09a44967b3d69f73079c14a06298daf9e8e",
    "baseline_manifest_files": len(items),
    "baseline_manifest_bad": bad_manifest,
    "protocol_sha256": lib.sha(RUN / "protocol.json"),
    "data_sha256": {name: lib.sha(lib.DATA / name) for name in
                    ["graphs.pt", "rows.csv.gz", "split_manifest.csv", "fit_scope.json", "isolation_test.json"]},
}
if bad_manifest or manifest_sha != audit["baseline_manifest_expected"]:
    lib.save_json(RUN / "audit_integrity.json", audit)
    raise SystemExit("BASELINE INTEGRITY FAILED: " + str(bad_manifest[:5]))

# ------------------------------------------------------------------ row / label audit
assert [g.window for g in graphs] == plan.window_1min.tolist(), "graph/plan order mismatch"
row_audit = []
dup_ids = 0
bad_label_rows = 0
bad_index_rows = 0
for _, m in plan.iterrows():
    w = m.window_1min
    r = rows[rows.window_1min == w]
    g = next(g for g in graphs if g.window == w)
    gy = g["flow"].y.cpu().numpy()
    idx = np.argsort(r.flow_index.to_numpy())
    y = r.y.to_numpy()[idx]
    dup = int(r.duplicated(["file", "record"]).sum())
    contig = bool(np.array_equal(np.sort(r.flow_index.to_numpy()), np.arange(len(r))))
    label_ok = bool(np.array_equal(y, gy))
    split_ok = bool((r.split == m.split).all() and g.split == m.split)
    dup_ids += dup
    bad_label_rows += int(not label_ok)
    bad_index_rows += int(not contig)
    row_audit.append({
        "window": w, "split": m.split, "dominant_6": m.dominant_6, "n_rows": len(r), "n_graph": len(gy),
        "duplicate_file_record": dup, "flow_index_contiguous": contig, "label_order_match": label_ok,
        "split_match": split_ok, "normal": int((y == 0).sum()), "scan": int((y == 1).sum()),
        "dos_ddos": int((y == 2).sum()), "brute": int((y == 3).sum()), "web": int((y == 4).sum()),
    })
row_df = pd.DataFrame(row_audit)
row_df.to_csv(RUN / "row_audit.csv", index=False)
row_summary = {
    "windows": int(len(row_df)), "rows": int(row_df.n_rows.sum()), "duplicate_file_record": int(dup_ids),
    "label_mismatch_windows": int(bad_label_rows), "non_contiguous_flow_index_windows": int(bad_index_rows),
    "split_mismatch_windows": int((~row_df.split_match).sum()),
    "bf_windows_by_split": row_df[row_df.dominant_6 == "BruteForce"].groupby("split").size().to_dict(),
    "bf_flows_by_split": row_df[row_df.dominant_6 == "BruteForce"].groupby("split")[["brute"]].sum().to_dict(),
    "dos_windows_by_split": row_df[row_df.dominant_6 == "DoS/DDoS"].groupby("split").size().to_dict(),
    "raw_rows": int(len(rows)), "all_checks_zero_except_expected_shift": bool(dup_ids == 0 and bad_label_rows == 0 and bad_index_rows == 0),
}
lib.save_json(RUN / "row_audit_summary.json", row_summary)

# ------------------------------------------------------------------ feature / input audit
tcols = scope["columns"]["temporal"]
log_cols = [c for c in tcols if any(s in c for s in ("count", "windows", "extra_sum", "streak"))]
seg_map = rows.groupby("window_1min").segment.first().to_dict()
first_per_seg = set()
seen = set()
for g in graphs:
    s = seg_map[g.window]
    if s not in seen:
        first_per_seg.add(g.window)
        seen.add(s)
first_temporal_nonzero = []
finite = True
clip_vals = {nt: 0 for nt in ("flow", "host", "service", "temporal")}
total_vals = {nt: 0 for nt in ("flow", "host", "service", "temporal")}
stats = np.load(lib.DATA / "preprocess_stats.npz")
temporal_mean = stats["temporal_mean"]
temporal_scale = stats["temporal_scale"]
for g in graphs:
    for nt in ("flow", "host", "service", "temporal"):
        x = g[nt].x.detach().cpu().numpy() if nt != "temporal" else g["flow"].temporal.detach().cpu().numpy()
        finite &= bool(np.isfinite(x).all())
        total_vals[nt] += x.size
        if nt == "temporal":
            clip_vals[nt] += int((np.abs(x) >= 20).sum())
            if g.window in first_per_seg:
                i = [tcols.index(c) for c in log_cols]
                # g["flow"].temporal is standardized; invert z-score before checking raw history.
                raw_log = x[:, i] * temporal_scale[i] + temporal_mean[i]
                if (np.abs(raw_log) > 1e-5).any():
                    first_temporal_nonzero.append(g.window)
# fit stats check
stat_check = {}
for key in ("flow", "host", "service", "temporal"):
    arr = np.concatenate([
        (g[key].x if key != "temporal" else g["flow"].temporal).detach().cpu().numpy()
        for g in graphs if g.split == "train"
    ], axis=0)
    stat_check[key] = {
        "rows": int(arr.shape[0]),
        "mean_abs_max": float(np.abs(arr.mean(0)).max()),
        "std_min": float(arr.std(0).min()),
        "std_max": float(arr.std(0).max()),
    }
feature_audit = {
    "flow_dim": int(graphs[0]["flow"].x.shape[1]), "temporal_dim": int(graphs[0]["flow"].temporal.shape[1]),
    "host_dim": int(graphs[0]["host"].x.shape[1]), "service_dim": int(graphs[0]["service"].x.shape[1]),
    "finite": bool(finite), "first_windows_per_segment": int(len(first_per_seg)),
    "first_window_nonzero_history": first_temporal_nonzero,
    "first_window_check": "raw = standardized * scale + mean for log1p count/windows/extra_sum/streak columns",
    "temporal_clip_abs_ge_20": int(clip_vals["temporal"]), "temporal_values": int(total_vals["temporal"]),
    "train_standardization": stat_check,
    "flow_columns": scope["columns"]["flow"], "temporal_columns": tcols,
    "service_columns": scope["columns"]["service"],
    "log1p_columns": scope["log1p_temporal"],
}
lib.save_json(RUN / "feature_audit.json", feature_audit)

# ------------------------------------------------------------------ baseline replay + canonical metrics
def load_model(variant, seed):
    gs = lib.load_graphs(variant=variant, service_mode="baseline")
    model = lib.HeteroGAT(gs[0].edge_types)
    state = torch.load(lib.DATA / f"{variant}_{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return gs, model

replay = {"variants": {}, "legacy_metric_comparison": []}
window_rows = []
for variant in ("static", "temporal"):
    replay["variants"][variant] = {}
    for seed in lib.SEEDS:
        gs, model = load_model(variant, seed)
        rec = {}
        for split in ("val", "test"):
            y, p = lib.collect(model, [g for g in gs if g.split == split])
            m = lib.read_metric(y, p)
            rec[split] = m
            if split == "test":
                ws = lib.window_snapshot(model, gs, split)
                for w in ws:
                    w.update({"variant": variant, "seed": seed})
                    window_rows.append(w)
            stored = next(r for r in baseline_metrics["variants"][variant] if r["seed"] == seed)
            old = stored["per_class"]
            diffs = {}
            for c in lib.CLASSES:
                diffs[c] = {
                    "recall_diff": None if m["per_class"][c]["recall"] is None else round(m["per_class"][c]["recall"] - old[c]["recall"], 8),
                    "precision_diff": round(m["per_class"][c]["precision"] - old[c]["precision"], 8),
                    "f1_diff": round(m["per_class"][c]["f1"] - old[c]["f1"], 8),
                }
            rec[split]["stored_baseline"] = {"accuracy": stored["accuracy"], "macro_f1": stored["macro_f1"], "best_epoch": stored.get("best_epoch"), "best_val_macro_f1": stored.get("best_val_macro_f1")}
            rec[split]["diffs_vs_stored"] = diffs
            rec[split]["confusion_matches_stored"] = bool(np.array_equal(np.array(m["confusion"]), np.array(stored["confusion"])))
        replay["variants"][variant][seed] = rec
        replay["legacy_metric_comparison"].append({
            "variant": variant, "seed": seed,
            "test_macro_fixed5": rec["test"]["macro_f1_fixed5"],
            "test_macro_present": rec["test"]["macro_f1_present"],
            "test_legacy_union": rec["test"]["legacy_macro_union"],
            "test_all_classes_present": len(rec["test"]["missing_true_classes"]) == 0,
        })
pd.DataFrame(window_rows).to_csv(RUN / "window_errors.csv", index=False)
lib.save_json(RUN / "baseline_replay.json", replay)

# ------------------------------------------------------------------ protocol / data diagnosis (BF protocols & DoS subtypes)
bf_service = {}
for sp in ("train", "val", "test"):
    c = collections.Counter()
    n = 0
    for g in graphs:
        if g.split != sp:
            continue
        dom = plan.loc[plan.window_1min == g.window, "dominant_6"].iloc[0]
        if dom != "BruteForce":
            continue
        y = g["flow"].y.cpu().numpy()
        mask = y == 3
        ei = g["flow", "to", "service"].edge_index.cpu().numpy()
        sel = ei[:, np.isin(ei[0], np.flatnonzero(mask))]
        for s in sel[1]:
            c[g.service_keys[int(s)]] += 1
        n += int(mask.sum())
    bf_service[sp] = {"bf_flows": n, "service_edges": int(sum(c.values())), "top_services": c.most_common(8)}
diag = {"bf_service_by_split": bf_service, "seed_3407_baseline_val_test": replay["variants"]["temporal"][3407]}
lib.save_json(RUN / "protocol_diagnosis.json", diag)

lib.save_json(RUN / "audit_integrity.json", audit)
print(json.dumps({"integrity": audit["baseline_manifest_files"], "bad": len(bad_manifest), "row_summary": row_summary, "feature_ok": finite, "bf_service": bf_service}, ensure_ascii=False, indent=1))
print("saved", RUN)
