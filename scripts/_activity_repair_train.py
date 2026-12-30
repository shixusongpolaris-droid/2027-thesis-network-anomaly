# -*- coding: utf-8 -*-
"""Run one protocol-frozen P0-2 repair experiment into its own output directory.

Usage:
  .venv/bin/python -B scripts/_activity_repair_train.py --run results/activity_repair/20261229_2325 --experiment E2-baseline
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _activity_repair_lib as lib

EXPERIMENTS = {
    "E2-baseline": dict(variant="temporal", training_order="fixed"),
    "E2-shuffle": dict(variant="temporal", training_order="shuffle"),
    "E3-service-zero": dict(variant="temporal", service_mode="service_zero"),
    "E3-no-service-edge": dict(variant="temporal", service_mode="no_service_edge"),
    "E3-flow-mlp": dict(variant="temporal", flow_mlp=True, mlp_in_dim=99),
}

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
args = ap.parse_args()
RUN = Path(args.run)
protocol = json.loads((RUN / "protocol.json").read_text())
exp_cfg = EXPERIMENTS[args.experiment]
# sanity: candidate must be declared in protocol
declared = {e["id"]: e for e in protocol["experiments"]}
if args.experiment not in declared:
    raise SystemExit(f"{args.experiment} not in protocol")
OUT = RUN / args.experiment
if OUT.exists():
    raise SystemExit(f"refusing to overwrite existing run: {OUT}")
OUT.mkdir(parents=True)
(OUT / "logs").mkdir()
(OUT / "weights").mkdir()

# verify input integrity before training
base_manifest = lib.BASELINE / "baseline_sha256.json"
items = json.loads(base_manifest.read_text())
bad = [n for n, e in items.items() if not Path(n).is_file() or lib.sha(Path(n)) != e]
if bad or lib.sha(base_manifest) != protocol["baseline_manifest_sha256"]:
    raise SystemExit("baseline manifest mismatch before training")
graph_sha_before = lib.sha(lib.DATA / "graphs.pt")

torch.set_num_threads(4)
t_start = time.time()
summary = {
    "experiment": args.experiment,
    "config": exp_cfg,
    "protocol_sha256": protocol["protocol_sha256"] if "protocol_sha256" in protocol else lib.sha(RUN / "protocol.json"),
    "graph_sha256": graph_sha_before,
    "graph_sha256_after": None,
    "seeds": {},
}
for seed in lib.SEEDS:
    t0 = time.time()
    graphs = lib.load_graphs(
        variant=exp_cfg.get("variant", "temporal"),
        service_mode=exp_cfg.get("service_mode", "baseline"),
    )
    flow_mlp = bool(exp_cfg.get("flow_mlp", False))
    mlp_in_dim = int(exp_cfg.get("mlp_in_dim", 99))
    res = lib.train_one(
        graphs,
        seed=seed,
        variant=exp_cfg.get("variant", "temporal"),
        service_mode=exp_cfg.get("service_mode", "baseline"),
        training_order=exp_cfg.get("training_order", "fixed"),
        flow_mlp=flow_mlp,
        mlp_in_dim=mlp_in_dim,
    )
    model = res["model"]
    # Save weight and per-epoch logs.
    wpath = OUT / "weights" / f"temporal_{seed}.pt"
    torch.save(res["best_state"], wpath)
    pd.DataFrame(res["logs"]).to_json(OUT / "logs" / f"seed_{seed}_epochs.json", orient="records", force_ascii=False, indent=1)
    # Window-level test details for traceability.
    ws = lib.window_snapshot(model, graphs, "test", flow_mlp=flow_mlp, mlp_in_dim=mlp_in_dim)
    pd.DataFrame(ws).assign(seed=seed).to_json(OUT / "logs" / f"seed_{seed}_test_windows.json", orient="records", force_ascii=False, indent=1)
    summary["seeds"][str(seed)] = {
        "best_epoch": res["best_epoch"],
        "best_val": res["best_val"],
        "epochs_run": res["epochs_run"],
        "stop_reason": res["stop_reason"],
        "seconds": round(time.time() - t0, 2),
        "weight": str(wpath),
        "weight_sha256": lib.sha(wpath),
        "metrics": res["metrics"],
    }
    print(f"{args.experiment} seed={seed} best_epoch={res['best_epoch']} "
          f"val_fixed={res['metrics']['val']['macro_f1_fixed5']:.4f} "
          f"test_fixed={res['metrics']['test']['macro_f1_fixed5']:.4f} "
          f"test_acc={res['metrics']['test']['accuracy']:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

summary["graph_sha256_after"] = lib.sha(lib.DATA / "graphs.pt")
summary["elapsed_s"] = round(time.time() - t_start, 2)
# seed aggregate (sample std, ddof=1) for the key metrics
agg = {}
for split in ("val", "test"):
    for key in ("accuracy", "macro_f1_fixed5", "macro_f1_present", "macro_recall_present", "worst_class_recall"):
        vals = []
        for s in lib.SEEDS:
            m = summary["seeds"][str(s)]["metrics"][split]
            v = m.get(key)
            if v is not None:
                vals.append(float(v))
        agg[f"{split}_{key}_mean"] = float(np.mean(vals)) if vals else None
        agg[f"{split}_{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        agg[f"{split}_{key}_worst"] = float(np.min(vals)) if vals else None
    for cls in lib.CLASSES:
        vals = []
        for s in lib.SEEDS:
            m = summary["seeds"][str(s)]["metrics"][split]
            r = m["per_class"][cls]["recall"]
            if r is not None:
                vals.append(float(r))
        agg[f"{split}_{cls}_recall_mean"] = float(np.mean(vals)) if vals else None
        agg[f"{split}_{cls}_recall_worst"] = float(np.min(vals)) if vals else None
        agg[f"{split}_{cls}_support"] = summary["seeds"][str(lib.SEEDS[0])]["metrics"][split]["support"][cls]
summary["aggregate"] = agg
lib.save_json(OUT / "metrics.json", summary)

# One row per seed x split x class for easy inspection.
rows = []
for seed in lib.SEEDS:
    for split in ("val", "test"):
        m = summary["seeds"][str(seed)]["metrics"][split]
        for cls in lib.CLASSES:
            pc = m["per_class"][cls]
            rows.append({
                "experiment": args.experiment, "seed": seed, "split": split, "class": cls,
                "support": pc["support"], "precision": pc["precision"], "recall": pc["recall"],
                "f1": pc["f1"], "macro_f1_fixed5": m["macro_f1_fixed5"],
                "macro_f1_present": m["macro_f1_present"], "accuracy": m["accuracy"],
                "legacy_macro_union": m["legacy_macro_union"],
                "confusion": json.dumps(m["confusion"], ensure_ascii=False),
            })
pd.DataFrame(rows).to_csv(OUT / "per_class_metrics.csv", index=False)
lib.save_json(OUT / "summary.json", {"experiment": args.experiment, "aggregate": agg, "seeds": {k: {kk: vv for kk, vv in v.items() if kk != "metrics"} for k, v in summary["seeds"].items()}})
print("saved", OUT, flush=True)
