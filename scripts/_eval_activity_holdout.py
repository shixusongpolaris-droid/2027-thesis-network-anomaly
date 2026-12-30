# -*- coding: utf-8 -*-
"""Five-class activity holdout on verified, train-only v2 graphs."""
import argparse
import copy
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv

from _build_activity_v2 import CLASSES, OUT, SPLIT, check, sha, save_json

torch.set_num_threads(4)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--smoke-test", action="store_true",
                    help="one training epoch per variant, seed 42, no test scoring or metrics writes")
parser.add_argument("--protocol", choices=["original", "activity", "global", "paired", "common"], default="activity", help="default: corrected within-class activity holdout")
args = parser.parse_args()
clock = OUT.parent / "activity_clock"
if args.protocol in ("activity", "global"):
    OUT = clock / args.protocol
if args.protocol in ("paired","common") and args.smoke_test:
    parser.error("comparison requires trained checkpoints")
SEEDS = [42] if args.smoke_test else [42, 2027, 3407]
if not (OUT / "fit_scope.json").exists():
    parser.error(f"Missing preprocessing in {OUT}")
scope = json.loads((OUT / "fit_scope.json").read_text())
check(scope["fit"] == "train" and scope["classes"] == CLASSES, "unexpected preprocessing")
check(scope["split_sha256"] == sha(SPLIT), "changed activity split")
for name, expected in scope["artifacts"].items():
    check(sha(OUT / name) == expected, f"changed v2 artifact: {name}")
check(json.loads((OUT / "isolation_test.json").read_text())["passed"], "isolation failed")
plan = pd.read_csv(OUT / "split_manifest.csv").sort_values("window_1min")
check(scope.get("protocol","original") == ("original" if args.protocol in ("paired","common") else args.protocol),
      "protocol mismatch")
check(plan.split.value_counts().to_dict() == scope["windows"], "unexpected split sizes")


def read_metric(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
    return {"macro_f1_fixed5": float(f1_score(y, pred, labels=list(range(5)), average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(5)},
            "confusion": confusion_matrix(y, pred, labels=list(range(5))).tolist()}


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=5):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1, -1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1, -1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}
        x = {k: F.dropout(v, self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}
        return self.lin(x["flow"])


def collect(model, gs):
    model.eval(); ys = []; ps = []
    with torch.no_grad():
        for g in gs:
            lt = model(g.x_dict, g.edge_index_dict)
            if lt.shape[1] != 5:
                raise ValueError(lt.shape)
            ps.append(F.softmax(lt, dim=1).cpu().numpy()); ys.append(g["flow"].y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def common():
    """Evaluate independently trained checkpoints on identical held-out records."""
    other = clock / "activity"
    audit = json.loads((other / "fit_scope.json").read_text())
    for name, expected in audit["artifacts"].items():
        check(sha(other / name) == expected, "activity artifact changed")
    pairs = pd.read_csv(other / "split_manifest.csv")
    pairs = pairs[(pairs.original_split == "test") & (pairs.split == "test")]
    groups = []
    for root, keys in [(OUT,pairs.raw_window), (other,pairs.window_1min)]:
        selected = {g.window:g for g in torch.load(root / "graphs.pt", weights_only=False)
                    if g.split == "test" and g.window in set(keys)}
        groups.append([selected[k] for k in keys])
        ids = pd.read_csv(root / "rows.csv.gz")
        ids = ids.loc[ids.window_1min.isin(keys), ["file","record","flow_index","y"]].reset_index(drop=True)
        if root == OUT:
            original = ids
        else:
            check(ids.equals(original), "row alignment")
    rows = []
    for variant in ("static","temporal"):
        if variant == "temporal":
            for g in groups[0]+groups[1]:
                g["flow"].x = torch.cat([g["flow"].x, g["flow"].temporal], dim=1)
        for seed in SEEDS:
            scores = []
            for root, gs in zip((OUT,other),groups):
                model = HeteroGAT(gs[0].edge_types)
                model.load_state_dict(torch.load(root / f"{variant}_{seed}.pt",weights_only=True))
                y, probs = collect(model,gs)
                check(np.array_equal(y, original.y.values), "labels")
                scores.append(probs)
            a,b = scores
            diff = a.argmax(1)!=b.argmax(1)
            rows.append(dict(variant=variant,seed=seed,n=len(y),windows=len(pairs),
                flips=int(diff.sum()), before=read_metric(y,a), after=read_metric(y,b)))
            print(variant,seed,rows[-1]["flips"],flush=True)
    save_json(clock, "common.json", rows)


def paired():
    info = json.loads((clock / "fixed.json").read_text())
    check(info["fixed_sha256"] == sha(clock / "fixed.pt") and info["split_sha256"] == sha(SPLIT), "fixed inputs")
    old = torch.load(OUT / "graphs.pt", map_location="cpu", weights_only=False)
    new = torch.load(clock / "fixed.pt", map_location="cpu", weights_only=False)
    mapping = pd.read_csv(clock / "time_map.csv")
    check([g.window for g in old] == mapping.raw_window.tolist(), "raw order")
    check([g.window for g in new] == mapping.window_1min.tolist(), "corrected order")
    check([g.split for g in old] == [g.split for g in new], "partition")
    rows = []
    for variant in ("static","temporal"):
        if variant == "temporal":
            for g in old + new:
                g["flow"].x = torch.cat([g["flow"].x, g["flow"].temporal], dim=1)
        for seed in SEEDS:
            model = HeteroGAT(old[0].edge_types)
            path = OUT / f"{variant}_{seed}.pt"
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            y, a = collect(model, [g for g in old if g.split=="test"])
            z, b = collect(model, [g for g in new if g.split=="test"])
            check(np.array_equal(y,z), "labels")
            rows.append(dict(variant=variant,seed=seed,n=len(y),weights=sha(path),
                max_prob_diff=float(np.abs(a-b).max()), flips=int((a.argmax(1)!=b.argmax(1)).sum()),
                before=read_metric(y,a), after=read_metric(z,b)))
            print(variant,seed,rows[-1]["max_prob_diff"],rows[-1]["flips"],flush=True)
    save_json(clock, "paired.json", rows)


if args.protocol in ("paired","common"):
    (paired if args.protocol == "paired" else common)()
    raise SystemExit(0)


all_res = {"classes": CLASSES, "seeds": SEEDS, "variants": {}}
for variant in ["static", "temporal"]:
    graphs = torch.load(OUT / "graphs.pt", map_location="cpu", weights_only=False)
    check([(g.window, g.split) for g in graphs] == list(zip(plan.window_1min, plan.split)),
          "graph order or partition mismatch")
    for g in graphs:
        if variant == "temporal":
            g["flow"].x = torch.cat([g["flow"].x, g["flow"].temporal], dim=1)
    train_g, val_g, test_g = ([g for g in graphs if g.split == part] for part in ("train", "val", "test"))
    edge_types = graphs[0].edge_types
    print("VARIANT", variant, "dims", graphs[0]["flow"].x.shape[1], "n", len(train_g), len(val_g), len(test_g), flush=True)
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = HeteroGAT(edge_types)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 2 if args.smoke_test else 61):
            model.train(); total = 0.0; n = 0
            for g in train_g:
                opt.zero_grad(); logits = model(g.x_dict, g.edge_index_dict); loss = loss_fn(logits, g["flow"].y)
                loss.backward(); opt.step(); total += float(loss.detach()) * g["flow"].num_nodes; n += g["flow"].num_nodes
            yv, pv = collect(model, val_g)
            vf1 = float(f1_score(yv, pv.argmax(1), average="macro", zero_division=0))
            if vf1 > best_val + 1e-5:
                best_val, best_ep, bad = vf1, ep, 0; best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                print(variant, seed, "ep", ep, "loss", round(total / n, 4), "val", round(vf1, 4), "best", round(best_val, 4), flush=True)
            if bad >= 6:
                break
        if args.smoke_test:
            check(best_state is not None and np.isfinite(total), "invalid smoke run")
            continue
        model.load_state_dict(best_state)
        torch.save(best_state, OUT / f"{variant}_{seed}.pt")
        yt, pt = collect(model, test_g)
        m = read_metric(yt, pt); m["seed"] = seed; m["best_epoch"] = best_ep; m["best_val_macro_f1"] = best_val
        runs.append(m)
        print("RESULT", variant, seed, round(m["accuracy"], 4), round(m["macro_f1"], 4), flush=True)
    all_res["variants"][variant] = runs

if args.smoke_test:
    print("Smoke test passed. Test set unscored.")
    raise SystemExit(0)

with open(OUT / "activity_holdout_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
rows = []
for variant, runs in all_res["variants"].items():
    for r in runs:
        rows.append({"variant": variant, "seed": r["seed"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     **{f"{c}_f1": r["per_class"][c]["f1"] for c in CLASSES}})
df = pd.DataFrame(rows); df.to_csv(OUT / "activity_holdout_runs.csv", index=False)
print(df.groupby("variant")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string(), flush=True)
print("saved", OUT, flush=True)
