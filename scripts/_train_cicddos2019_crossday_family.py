# -*- coding: utf-8 -*-
"""Cross-day DDoS family classification + new-family open-set test (GAT).

Source 03-11: Normal + 7 DDoS families (8 classes).
Target 01-12: 4 known families are mapped back to source names; 6 new families
are treated as unknown for open-set rejection.

Source validation split is stratified by dominant family at window level. The
target day is never used for training, early stopping, thresholding or scaling.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from scipy.special import logsumexp
from torch_geometric.nn import HeteroConv, GATConv

from _paths import EXPERIMENTS

torch.set_num_threads(4)
WORK = Path(EXPERIMENTS) / "cicddos2019_crossday"
OUT = WORK / "family_results"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 2027, 3407]

FAMILIES = ["Normal", "UDP", "MSSQL", "Syn", "UDPLag", "Portmap", "LDAP", "NetBIOS"]
SRC_MAP = {"BENIGN": 0, "UDP": 1, "MSSQL": 2, "Syn": 3, "UDPLag": 4, "Portmap": 5, "LDAP": 6, "NetBIOS": 7}
TGT_MAP = {"BENIGN": 0, "DrDoS_UDP": 1, "DrDoS_MSSQL": 2, "UDP-lag": 4, "DrDoS_NetBIOS": 7}
KNOWN_LABELS = [0, 1, 2, 4, 7]
KNOWN_NAMES = ["Normal", "UDP", "MSSQL", "UDPLag", "NetBIOS"]

graphs = torch.load(WORK / "crossday_window_graphs.pt", weights_only=False)
tf = pd.read_pickle(WORK / "temporal_features.pkl")
TCOLS = [c for c in tf.columns if c not in ("window", "day")]
raw = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if (("count" in c) or ("windows" in c) or ("extra_sum" in c) or ("streak" in c))]
raw[:, log_cols] = np.log1p(np.maximum(raw[:, log_cols], 0))

# ---- source window split: stratified by dominant attack family ----
src_windows = []
for g in graphs:
    if g.day != "0311":
        continue
    s = pd.Series(g["flow"].subtype)
    att = s[s != "BENIGN"].value_counts()
    assert len(att) == 1, (g.window, att.to_dict())
    fam = SRC_MAP[att.index[0]]
    src_windows.append((str(g.window), fam, int(att.iloc[0])))
src_windows = sorted(src_windows)
wdf = pd.DataFrame(src_windows, columns=["window", "family", "attack_flows"])
rng = np.random.RandomState(42)
win_split = {}
for fam, grp in wdf.groupby("family"):
    wins = list(grp.window)
    rng.shuffle(wins)
    nval = max(1, int(round(0.2 * len(wins))))
    # Keep the very large UDP window in training: cap held-out flows per family.
    fam_total = int(grp.attack_flows.sum())
    flow_cap = 0.30 * fam_total
    val_wins, val_flow = [], 0
    for w in wins:
        wf = int(grp.loc[grp.window == w, "attack_flows"].iloc[0])
        if len(val_wins) < nval and val_flow + wf <= flow_cap:
            val_wins.append(w); val_flow += wf
    if len(val_wins) < nval:
        for w in wins:
            if w not in val_wins and len(val_wins) < nval:
                val_wins.append(w)
    for w in val_wins:
        win_split[w] = "val"
    for w in wins:
        win_split.setdefault(w, "train")
wdf["split"] = wdf.window.map(win_split)
wdf.to_csv(OUT / "family_source_windows.csv", index=False)
print("source family split:\n", pd.crosstab(wdf.family, wdf.split).to_string(), flush=True)
assert set(wdf[wdf.split == "val"].family) == set(range(1, 8))

def get_source_label(g):
    return torch.tensor([SRC_MAP[s] for s in g["flow"].subtype], dtype=torch.long)

def target_known_labels(g):
    a = g["flow"].subtype
    return np.array([TGT_MAP.get(s, -1) for s in a], dtype=np.int64)

# temporal standardization using only the new source train rows
train_row_mask = np.concatenate([
    np.full(int(g["flow"].num_nodes), g.day == "0311" and win_split.get(str(g.window)) == "train")
    for g in graphs
])
mu = raw[train_row_mask].mean(0); sd = raw[train_row_mask].std(0); sd[sd < 1e-6] = 1.0
Tall = np.clip((raw - mu) / sd, -20, 20).astype(np.float32)
print("train rows", int(train_row_mask.sum()), "temporal", Tall.shape, flush=True)

all_src_y = np.concatenate([get_source_label(g).numpy() for g in graphs if g.day == "0311" and win_split[str(g.window)] == "train"])
cnt = np.bincount(all_src_y, minlength=8).astype(np.float64)
weights = 1.0 / np.sqrt(np.maximum(cnt, 1.0)); weights = weights / weights.mean()
print("source train class counts", cnt.astype(int).tolist(), "sqrt weights", np.round(weights, 3).tolist(), flush=True)


class HeteroGAT(torch.nn.Module):
    def __init__(self, edge_types, hidden=32, heads=4, dropout=0.3, out=8):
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
    model.eval(); logits, probs, ys = [], [], []
    with torch.no_grad():
        for g in gs:
            lt = model(g.x_dict, g.edge_index_dict)
            logits.append(lt.cpu().numpy()); probs.append(F.softmax(lt, dim=1).cpu().numpy())
            ys.append(g["flow"].family_id.cpu().numpy() if hasattr(g["flow"], "family_id") else None)
    return np.concatenate(logits), np.concatenate(probs), (np.concatenate(ys) if ys[0] is not None else None)


def metrics_known(y, p, labels, names):
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "per_class": {names[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i in range(len(labels))},
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}


def open_metrics(y_unknown, score):
    auc = float(roc_auc_score(y_unknown, score))
    ap = float(average_precision_score(y_unknown, score))
    fpr, tpr, _ = roc_curve(y_unknown, score)
    ok = np.flatnonzero(fpr <= 0.05)
    return {"auroc": auc, "average_precision": ap,
            "unknown_recall_at_known_fpr5": float(tpr[ok[-1]]) if len(ok) else None}


all_res = {"classes": FAMILIES, "target_known_map": TGT_MAP, "seeds": SEEDS,
           "protocol": "train 03-11 with stratified window val; test 01-12 unseen day; target labels never used in training or threshold; sqrt-balanced CE for GAT",
           "variants": {}}

for variant in ["static", "temporal"]:
    gs = torch.load(WORK / "crossday_window_graphs.pt", weights_only=False)
    off = 0
    for g in gs:
        n = int(g["flow"].num_nodes)
        if g.day == "0311":
            g["flow"].family_id = get_source_label(g)
        if variant == "temporal":
            g["flow"].x = torch.cat([g["flow"].x, torch.tensor(Tall[off:off + n])], dim=1)
        off += n
    assert off == len(Tall)
    train_g = [g for g in gs if g.day == "0311" and win_split[str(g.window)] == "train"]
    val_g = [g for g in gs if g.day == "0311" and win_split[str(g.window)] == "val"]
    tgt_g = [g for g in gs if g.day == "0112"]
    edge_types = gs[0].edge_types
    tgt_known = np.concatenate([target_known_labels(g) for g in tgt_g])
    known_mask = tgt_known >= 0
    known_attack_mask = known_mask & (tgt_known > 0)
    unknown_mask = ~known_mask
    sub_all = np.concatenate([np.asarray(g["flow"].subtype) for g in tgt_g])
    print("VARIANT", variant, "dims", gs[0]["flow"].x.shape[1], "n", len(train_g), len(val_g), len(tgt_g),
          "known", int(known_mask.sum()), "unknown", int(unknown_mask.sum()), flush=True)
    runs, probs_tgt = [], []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = HeteroGAT(edge_types)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        best_state, best_val, best_ep, bad = None, -1.0, -1, 0
        for ep in range(1, 61):
            model.train(); total = 0.0; nn = 0
            for g in train_g:
                opt.zero_grad(); logits = model(g.x_dict, g.edge_index_dict); y = g["flow"].family_id
                loss = loss_fn(logits, y); loss.backward(); opt.step()
                total += float(loss.detach()) * y.numel(); nn += y.numel()
            model.eval(); val_pred, val_y = [], []
            with torch.no_grad():
                for g in val_g:
                    val_pred.append(model(g.x_dict, g.edge_index_dict).argmax(1).cpu().numpy()); val_y.append(g["flow"].family_id.cpu().numpy())
            val_pred = np.concatenate(val_pred); val_y = np.concatenate(val_y)
            vf1 = float(f1_score(val_y, val_pred, labels=list(range(8)), average="macro", zero_division=0))
            if vf1 > best_val + 1e-5:
                best_val, best_ep, bad = vf1, ep, 0; best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                print(variant, seed, "ep", ep, "loss", round(total / nn, 4), "val_macro_f1", round(vf1, 4), "best", round(best_val, 4), flush=True)
            if bad >= 7:
                break
        model.load_state_dict(best_state)
        lt, pt, _ = collect(model, tgt_g)
        lv, pv, _ = collect(model, val_g)
        yv = np.concatenate([g["flow"].family_id.cpu().numpy() for g in val_g])
        val_m = metrics_known(yv, pv, list(range(8)), FAMILIES)
        known_m = metrics_known(tgt_known[known_mask], pt[known_mask], KNOWN_LABELS, KNOWN_NAMES)
        known_attack_m = metrics_known(tgt_known[known_attack_mask], pt[known_attack_mask], [1, 2, 4, 7], ["UDP", "MSSQL", "UDPLag", "NetBIOS"])
        maxp = pt.max(1); score = 1.0 - maxp
        open_all = open_metrics(unknown_mask, score)
        keep = known_attack_mask | unknown_mask
        open_attack = open_metrics(unknown_mask[keep], score[keep])
        unk_scores = {}
        for lab in sorted(set(sub_all[unknown_mask])):
            mm = unknown_mask & (sub_all == lab)
            unk_scores[lab] = {"flows": int(mm.sum()), "mean_unknown_score": float(score[mm].mean()),
                               "mean_max_prob": float(maxp[mm].mean())}
        run = {"seed": seed, "best_epoch": best_ep, "best_val_macro_f1": best_val,
               "val": val_m, "target_known": known_m, "target_known_attack_only": known_attack_m,
               "target_open_all": open_all, "target_open_attack_only": open_attack,
               "target_unknown_by_family": unk_scores}
        runs.append(run); probs_tgt.append(pt)
        print("RESULT", variant, seed, "val_f1", round(best_val, 4),
              "known_acc", round(known_m["accuracy"], 4), "known_macroF1", round(known_m["macro_f1"], 4),
              "known_attack_macroF1", round(known_attack_m["macro_f1"], 4),
              "openAUC", round(open_all["auroc"], 4), "openAupr", round(open_all["average_precision"], 4), flush=True)
        np.savez_compressed(OUT / f"preds_{variant}_seed{seed}.npz", logits_tgt=lt, probs_tgt=pt, tgt_known=tgt_known, y_val=yv, probs_val=pv)
        torch.save(model.state_dict(), OUT / f"gat_{variant}_seed{seed}.pt")
    lt_mean = np.mean([np.load(OUT / f"preds_{variant}_seed{s}.npz")["logits_tgt"] for s in SEEDS], axis=0)
    pt_mean = np.mean(probs_tgt, axis=0)
    ens_known = metrics_known(tgt_known[known_mask], pt_mean[known_mask], KNOWN_LABELS, KNOWN_NAMES)
    ens_known_attack = metrics_known(tgt_known[known_attack_mask], pt_mean[known_attack_mask], [1, 2, 4, 7], ["UDP", "MSSQL", "UDPLag", "NetBIOS"])
    ens_open_all = open_metrics(unknown_mask, 1 - pt_mean.max(1))
    keep = known_attack_mask | unknown_mask
    ens_open_attack = open_metrics(unknown_mask[keep], (1 - pt_mean.max(1))[keep])
    all_res["variants"][variant] = {"runs": runs, "ensemble": {"target_known": ens_known, "target_known_attack_only": ens_known_attack,
                                                                    "target_open_all": ens_open_all, "target_open_attack_only": ens_open_attack}}

with open(OUT / "family_metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
