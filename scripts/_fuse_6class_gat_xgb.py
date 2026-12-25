# -*- coding: utf-8 -*-
"""Late fusion of 5-seed temporal GAT + 3-seed temporal+structural XGBoost.

Alpha is selected on validation macro-F1 only; test is evaluated once at that alpha.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
from torch_geometric.nn import HeteroConv, GATConv
from _paths import EXPERIMENTS

torch.set_num_threads(4)
WD = Path(EXPERIMENTS) / "window_graphs_6class"; FEAT = Path(EXPERIMENTS) / "window_graphs_7class"
GAT_DIR = Path(EXPERIMENTS) / "six_class_temporal_only_gat"
OUT = Path(EXPERIMENTS) / "six_class_gat_xgb_fusion"; OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
SEEDS_GAT = [42, 2027, 3407, 2024, 2025]; SEEDS_XGB = [42, 2027, 3407]

graphs = torch.load(WD / "six_window_graphs.pt", weights_only=False)
split = pd.read_csv(WD / "window_split_6class.csv"); split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
# --- temporal features exactly as training scripts ---
tf = pd.read_pickle(FEAT / "temporal_features.pkl"); TCOLS = [c for c in tf.columns if c != "window"]
T = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ["count", "windows", "extra_sum", "streak"])]
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0))
train_row_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in graphs])
mu = T[train_row_mask].mean(0); sd = T[train_row_mask].std(0); sd[sd < 1e-6] = 1.0
T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
assert len(T) == sum(int(g["flow"].num_nodes) for g in graphs)
# GAT inputs: 76 flow + 23 temporal
off = 0
for g in graphs:
    n = int(g["flow"].num_nodes); g["flow"].x = torch.cat([g["flow"].x, torch.tensor(T[off:off + n])], 1); off += n
train_g = [g for g in graphs if split_map[str(g.window)] == "train"]
val_g = [g for g in graphs if split_map[str(g.window)] == "val"]
test_g = [g for g in graphs if split_map[str(g.window)] == "test"]
edge_types = graphs[0].edge_types
print("graphs", len(graphs), "flows", train_g[0]["flow"].x.shape[1], "split", len(train_g), len(val_g), len(test_g), flush=True)

class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__()
        self.conv1 = HeteroConv({et: GATConv((-1,-1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: GATConv((-1,-1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum")
        self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}; x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}; return self.lin(x["flow"])

def collect(model, gs):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for g in gs:
            p = F.softmax(model(g.x_dict, g.edge_index_dict), dim=1).cpu().numpy(); ys.append(g["flow"].y.numpy()); ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)
# --- GAT 5-seed ensemble ---
gval=[]; gtest=[]; yval=None; ytest=None
for seed in SEEDS_GAT:
    model = HeteroGAT(); model.load_state_dict(torch.load(GAT_DIR / f"gat_seed{seed}.pt", map_location="cpu", weights_only=True)); model.eval()
    yv, pv = collect(model, val_g); yt, pt = collect(model, test_g)
    if yval is None: yval, ytest = yv, yt
    else: assert (yv==yval).all() and (yt==ytest).all()
    gval.append(pv); gtest.append(pt); print("GAT seed", seed, "val_f1", round(f1_score(yv, pv.argmax(1), average="macro"), 4), "test_f1", round(f1_score(yt, pt.argmax(1), average="macro"), 4), flush=True)
gval = np.mean(gval, 0); gtest = np.mean(gtest, 0)
print("GAT ensemble val", round(f1_score(yval, gval.argmax(1), average="macro"), 4), "test", round(f1_score(ytest, gtest.argmax(1), average="macro"), 4), flush=True)

# --- XGB inputs: 76 flow + 16 structure + 23 temporal ---
sf = pd.read_pickle(FEAT / "graph_structure_features.pkl")
S = sf[list(range(16))].to_numpy(dtype=np.float32)
S = np.clip((S - S[train_row_mask].mean(0)) / np.maximum(S[train_row_mask].std(0), 1e-6), -20, 20).astype(np.float32)
# flow values before temporal append: take first 76 columns of original graphs; use current graphs x[:76]
flow76 = np.concatenate([g["flow"].x[:, :76].numpy() for g in graphs]) if False else None
# graphs now have T appended; strip last 23 columns
flow76 = np.concatenate([g["flow"].x[:, :-23].numpy() for g in graphs])
Xxg = np.hstack([flow76, S, T]).astype(np.float32)
idx = {}
o = 0
for g in graphs:
    n = int(g["flow"].num_nodes); idx[str(g.window)] = (o, o+n); o += n
def rows(gs):
    inds = []; yy=[]
    for g in gs:
        a,b = idx[str(g.window)]; inds.append(np.arange(a,b)); yy.append(g["flow"].y.numpy())
    return np.concatenate(inds), np.concatenate(yy)
itr, ytr = rows(train_g); iva, yvx = rows(val_g); ite, ytx = rows(test_g)
assert (yval==yvx).all() and (ytest==ytx).all()
xval=[]; xtest=[]
for seed in SEEDS_XGB:
    par = {"objective":"multi:softprob","num_class":6,"eval_metric":"mlogloss","max_depth":6,"eta":.1,"subsample":.8,"colsample_bytree":.8,"min_child_weight":1,"lambda":1.,"tree_method":"hist","nthread":4,"seed":seed}
    b = xgb.train(par, xgb.DMatrix(Xxg[itr], label=ytr, nthread=4), num_boost_round=200)
    pv = b.predict(xgb.DMatrix(Xxg[iva], nthread=4)); pt = b.predict(xgb.DMatrix(Xxg[ite], nthread=4))
    xval.append(pv); xtest.append(pt); print("XGB seed", seed, "val_f1", round(f1_score(yvx, pv.argmax(1), average="macro"), 4), "test_f1", round(f1_score(ytx, pt.argmax(1), average="macro"), 4), flush=True)
xval = np.mean(xval, 0); xtest = np.mean(xtest, 0)
print("XGB ensemble val", round(f1_score(yvx, xval.argmax(1), average="macro"), 4), "test", round(f1_score(ytx, xtest.argmax(1), average="macro"), 4), flush=True)

# --- choose global alpha on val only ---
alphas = np.round(np.arange(0, 1.0001, 0.05), 2); vals = []
for a in alphas:
    p = a*gval + (1-a)*xval; vals.append(f1_score(yval, p.argmax(1), average="macro"))
best_i = int(np.argmax(vals)); best_a = float(alphas[best_i])
print("alpha grid", [(float(a), round(float(v),4)) for a,v in zip(alphas,vals)], flush=True)
print("best alpha (val)", best_a, "val_f1", round(float(vals[best_i]),4), flush=True)
# test once at alpha chosen by val; also report alpha=.5 fixed
def met(y,p):
    pred=p.argmax(1); pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=list(range(6)),zero_division=0)
    return {"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),"per_class":{CLASSES[i]:{"precision":float(pr[i]),"recall":float(rc[i]),"f1":float(f1[i])} for i in range(6)},"confusion":confusion_matrix(y,pred,labels=list(range(6))).tolist()}
res={"alphas":alphas.tolist(),"val_scores":[float(v) for v in vals],"best_alpha":best_a,"seeds_gat":SEEDS_GAT,"seeds_xgb":SEEDS_XGB,
     "gat":met(ytest,gtest),"xgb":met(ytest,xtest),"fusion_best_alpha":met(ytest,best_a*gtest+(1-best_a)*xtest),"fusion_alpha_0.5":met(ytest,.5*gtest+.5*xtest)}
for k in ["gat","xgb","fusion_best_alpha","fusion_alpha_0.5"]: print(k,round(res[k]["accuracy"],4),round(res[k]["macro_f1"],4),{c:round(res[k]["per_class"][c]["f1"],3) for c in CLASSES},flush=True)
with open(OUT/"fusion_metrics.json","w",encoding="utf-8") as f: json.dump(res,f,ensure_ascii=False,indent=1)
np.savez_compressed(OUT/"fusion_probs.npz",y_val=yval,y_test=ytest,gat_val=gval,gat_test=gtest,xgb_val=xval,xgb_test=xtest)
# summary csv
rows=[]
for k in ["gat","xgb","fusion_best_alpha","fusion_alpha_0.5"]: rows.append({"model":k,"accuracy":res[k]["accuracy"],"macro_f1":res[k]["macro_f1"],**{f"{c}_f1":res[k]["per_class"][c]["f1"] for c in CLASSES}})
pd.DataFrame(rows).to_csv(OUT/"fusion_summary.csv",index=False)
print("saved",OUT,flush=True)
