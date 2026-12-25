# -*- coding: utf-8 -*-
"""End-to-end analysis of the VM lab campaign.

pcap -> cicflowmeter -> 76 CICIDS2017 features -> 1-min hetero graphs
     -> static GAT (3-seed ensemble) and temporal-feature GAT (5-seed ensemble)
     -> per-flow / per-window metrics against the attack schedule.
"""
import json, subprocess, sys, os, math
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from torch_geometric.nn import HeteroConv, GATConv
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "scripts"))
from _lab_flow_columns import MODEL_FEATURES, MAP
from _paths import EXPERIMENTS

LAB = Path(EXPERIMENTS) / "vm_lab"
TAG = os.environ.get("LAB_TAG", "lab_campaign")
PCAP = LAB / f"{TAG}.pcap"; RAW = LAB / f"{TAG}_flows_raw.csv"; SCHED = LAB / f"{TAG}_schedule.json"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
C2I = {c: i for i, c in enumerate(CLASSES)}
VICTIM, ATTACKER, NORMAL = "192.168.64.2", "192.168.64.3", "192.168.64.4"
torch.set_num_threads(4)

def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print("CMD FAILED", cmd[:3], r.stdout[-1000:], r.stderr[-1000:]); r.check_returncode()
    return r

# 1) pcap -> raw flows
if not RAW.exists():
    run([str(REPO / ".venv-lab/bin/cicflowmeter"), "-f", str(PCAP), "-c", str(RAW)])
raw = pd.read_csv(RAW)
print("raw cicflowmeter flows", len(raw), flush=True)
flow = raw[list(MAP.keys())].rename(columns=MAP)[MODEL_FEATURES].copy()
meta = raw[["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]].copy()
meta["timestamp"] = pd.to_datetime(meta["timestamp"], errors="coerce")
meta["window_1min"] = meta["timestamp"].dt.floor("1min")
df = pd.concat([meta, flow], axis=1)
df = df[df["timestamp"].notna()].copy()
# only lab hosts; victim must be an endpoint; no multicast/mDNS
keep = df["src_ip"].isin([VICTIM, ATTACKER, NORMAL]) & df["dst_ip"].isin([VICTIM, ATTACKER, NORMAL]) & ((df["src_ip"] == VICTIM) | (df["dst_ip"] == VICTIM))
df = df[keep].copy()
# numeric cleaning: inf -> nan -> 0 (no training medians available here; report count)
X = df[MODEL_FEATURES].to_numpy(dtype=np.float32, copy=True)
n_inf = int(np.isinf(X).sum()); n_nan = int(np.isnan(X).sum()); X[~np.isfinite(X)] = 0.0
df[MODEL_FEATURES] = X.astype(np.float32)
print("lab flows", len(df), "windows", sorted(map(str, df["window_1min"].unique())), "inf", n_inf, "nan", n_nan, flush=True)

# 2) labels from schedule: attacker .3 in attack segments -> class; all other flows Normal
sch = json.loads(SCHED.read_text()); t0 = sch["t0"]; segs = sch["segments"]
# The local-wall-clock timestamps parsed from pcap and the Unix epoch t0 differ by the
# host timezone offset (time.time() vs pandas naive wall-clock); align the schedule to
# the flow timestamp clock using the recorded t0_iso string.
_shift = pd.Timestamp(sch["t0_iso"]).timestamp() - t0
def label_flow(row):
    if row.src_ip == ATTACKER:
        t = row.timestamp.timestamp()
        for s in segs:
            if s["kind"] and math.floor(s["start"] + _shift) <= t < math.floor(s["end"] + _shift):
                return s["label"]
    return "Normal"
df["label"] = df.apply(label_flow, axis=1)
df["y"] = df["label"].map(C2I).astype(int)
print("label counts", df["label"].value_counts().to_dict(), flush=True)
print("flow count by window and label:\n", pd.crosstab(df["window_1min"].dt.strftime("%H:%M"), df["label"]), flush=True)

# 3) live 23 causal temporal features, same definitions/order as _build_temporal_features.py
def group_ids(df, keys):
    changed = df[keys].ne(df[keys].shift()).any(axis=1).to_numpy()
    return np.flatnonzero(changed), np.r_[np.flatnonzero(changed)[1:], len(df)]

def history_features(df, keys, prefix, extra_sum_col=None, with_cv=False):
    df = df.sort_values(keys + ["window_1min"]).reset_index(drop=True)
    n = len(df); t = (df["window_1min"].astype("datetime64[ns]").astype("int64") // 60_000_000_000).to_numpy()
    cnt = df["n"].to_numpy(dtype=np.float32); extra = df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts, ends = group_ids(df, keys)
    out = {f"{prefix}_prev15_count": np.zeros(n, np.float32), f"{prefix}_prev15_windows": np.zeros(n, np.float32),
           f"{prefix}_prev60_count": np.zeros(n, np.float32), f"{prefix}_prev60_windows": np.zeros(n, np.float32),
           f"{prefix}_last_gap": np.full(n, 61.0, np.float32), f"{prefix}_streak": np.zeros(n, np.float32)}
    if extra is not None: out[f"{prefix}_prev15_extra_sum"] = np.zeros(n, np.float32)
    if with_cv: out[f"{prefix}_gap_cv"] = np.zeros(n, np.float32)
    for a, b in zip(starts, ends):
        tt = t[a:b]; cc = cnt[a:b]; pref = np.r_[0.0, np.cumsum(cc, dtype=np.float64)]; ex_pref = np.r_[0.0, np.cumsum(extra[a:b], dtype=np.float64)] if extra is not None else None
        l15 = l60 = 0; streak_run = 0
        for i in range(b - a):
            ti = tt[i]
            while l15 < i and ti - tt[l15] > 15: l15 += 1
            while l60 < i and ti - tt[l60] > 60: l60 += 1
            gi = a + i
            out[f"{prefix}_prev15_count"][gi] = pref[i] - pref[l15]; out[f"{prefix}_prev15_windows"][gi] = i - l15
            out[f"{prefix}_prev60_count"][gi] = pref[i] - pref[l60]; out[f"{prefix}_prev60_windows"][gi] = i - l60
            if ex_pref is not None: out[f"{prefix}_prev15_extra_sum"][gi] = ex_pref[i] - ex_pref[l15]
            if i > 0:
                gap = int(tt[i] - tt[i - 1]); out[f"{prefix}_last_gap"][gi] = min(gap, 61)
                streak_run = streak_run + 1 if gap == 1 else 0
            out[f"{prefix}_streak"][gi] = streak_run
            if with_cv and i >= 2:
                gaps = np.diff(tt[max(0, i - 5):i + 1]).astype(np.float32); mean = float(gaps.mean())
                if mean > 0: out[f"{prefix}_gap_cv"][gi] = float(gaps.std() / mean)
    df = df.copy()
    for k, v in out.items(): df[k] = v
    return df[["window_1min"] + keys + list(out)]

tf = pd.read_pickle(Path(EXPERIMENTS) / "window_graphs_7class" / "temporal_features.pkl"); TCOLS = [c for c in tf.columns if c != "window"]
T0 = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ["count", "windows", "extra_sum", "streak"])]
T0[:, log_cols] = np.log1p(np.maximum(T0[:, log_cols], 0))
# training rows only
orig = torch.load(Path(EXPERIMENTS) / "window_graphs_6class" / "six_window_graphs.pt", weights_only=False)
sp = pd.read_csv(Path(EXPERIMENTS) / "window_graphs_6class" / "window_split_6class.csv"); sp["window_1min"] = pd.to_datetime(sp["window_1min"])
split_map = {str(r.window_1min): r.split for r in sp.itertuples()}
train_mask = np.concatenate([np.full(int(g["flow"].num_nodes), split_map[str(g.window)] == "train") for g in orig])
mu = T0[train_mask].mean(0); sd = T0[train_mask].std(0); sd[sd < 1e-6] = 1.0

f = df.copy()
f["Source IP"] = f["src_ip"]; f["Destination IP"] = f["dst_ip"]; f["service"] = f["dst_port"].astype("int64").astype(str) + "|" + f["protocol"].astype(str)
ss = f.groupby(["window_1min", "Source IP", "service"], observed=True).size().rename("n").reset_index()
ds = f.groupby(["window_1min", "Destination IP", "service"], observed=True).agg(n=("Source IP", "size"), src_unique=("Source IP", "nunique")).reset_index()
sdg = f.groupby(["window_1min", "Source IP", "Destination IP"], observed=True).size().rename("n").reset_index()
sh = f.groupby(["window_1min", "Source IP"], observed=True).size().rename("n").reset_index()
ssf = history_features(ss, ["Source IP", "service"], "ss", with_cv=True)
dsf = history_features(ds, ["Destination IP", "service"], "ds", extra_sum_col="src_unique", with_cv=True)
sdf = history_features(sdg, ["Source IP", "Destination IP"], "sd")
shf = history_features(sh, ["Source IP"], "sh")[["Source IP", "window_1min", "sh_prev15_windows", "sh_prev60_windows"]]
Tdf = ssf.merge(dsf, on=["window_1min", "Destination IP", "service"], how="inner") if False else None
# merge each feature family back to flows via the same keys
fl = f.copy()
fl = fl.merge(ssf, on=["window_1min", "Source IP", "service"], how="left").merge(dsf, on=["window_1min", "Destination IP", "service"], how="left")
fl = fl.merge(sdf, on=["window_1min", "Source IP", "Destination IP"], how="left").merge(shf, on=["window_1min", "Source IP"], how="left")
T = fl[TCOLS].to_numpy(dtype=np.float32, copy=True)
T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0)); T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
if os.environ.get("TARGET_T_NORM","0")=="1":
    T = np.clip((T - T.mean(0)) / np.maximum(T.std(0),1e-6), -20, 20).astype(np.float32)
df[TCOLS] = T
print("live temporal feature dim", T.shape, "range", round(float(T.min()), 3), round(float(T.max()), 3), flush=True)

# 4) build graph per 1-min window using training scalers
sc = np.load(Path(EXPERIMENTS) / "window_graphs_6class" / "scaler_6class.npz"); F_MU, F_SD = sc["flow_mu"], sc["flow_sd"]; H_MU, H_SD = sc["host_mu"], sc["host_sd"]; S_MU, S_SD = sc["svc_mu"], sc["svc_sd"]
FLOW_CONST = np.abs(sc["flow_mu"][0]) < 1e-12
if os.environ.get("TARGET_FLOW_NORM","0")=="1":
    _X = df[MODEL_FEATURES].to_numpy(np.float32); _X[:,FLOW_CONST]=0.0; F_MU = _X.mean(0, keepdims=True); F_SD = _X.std(0, keepdims=True); F_SD[F_SD<1e-6]=1.0
graphs = []
for win, sub in df.groupby("window_1min", sort=True):
    sub = sub.reset_index(drop=True); N = len(sub)
    if N == 0: continue
    Xraw = sub[MODEL_FEATURES].to_numpy(np.float32).copy()
    # CICIDS2017 training data has these columns constant zero; cicflowmeter emits
    # nonzero bulk stats or rare flags on live traffic. Keep the model's feature
    # semantics consistent by setting the training-constant columns to zero before scaling.
    Xraw[:, FLOW_CONST] = 0.0
    X = (Xraw - F_MU) / F_SD
    X = np.clip(X, -20, 20)
    src = sub["src_ip"].astype(str).to_numpy(); dst = sub["dst_ip"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src, dst])); hmap = {h: i for i, h in enumerate(hosts)}; H = len(hosts)
    si = np.array([hmap[x] for x in src], np.int64); di = np.array([hmap[x] for x in dst], np.int64)
    svc = (sub["dst_port"].astype("int64").astype(str) + "|" + sub["protocol"].astype(str)).to_numpy(); services = pd.unique(svc); smap = {s: i for i, s in enumerate(services)}; S = len(services); svi = np.array([smap[x] for x in svc], np.int64)
    hdeg = (np.bincount(si, minlength=H) + np.bincount(di, minlength=H)).astype(np.float32)
    hf = np.stack([np.log1p(hdeg), hdeg], 1).astype(np.float32); hf = (hf - H_MU) / H_SD
    ports = sub["dst_port"].to_numpy(np.float32); protos = sub["protocol"].to_numpy(np.float32); sdeg = np.bincount(svi, minlength=S).astype(np.float32)
    p0 = np.zeros(S, np.float32); pr0 = np.zeros(S, np.float32)
    for i in range(S):
        m = svi == i; p0[i] = ports[m][0]; pr0[i] = protos[m][0]
    sf = np.stack([np.log1p(np.maximum(p0, 0)), pr0, np.log1p(sdeg)], 1).astype(np.float32); sf = (sf - S_MU) / S_SD
    fid = torch.arange(N)
    d = HeteroData(); d["flow"].x = torch.tensor(X, dtype=torch.float32); d["flow"].y = torch.tensor(sub["y"].to_numpy(np.int64)); d["host"].x = torch.tensor(hf, dtype=torch.float32); d["service"].x = torch.tensor(sf, dtype=torch.float32)
    d["flow", "to", "host"].edge_index = torch.stack([torch.cat([fid, fid]), torch.cat([torch.tensor(si), torch.tensor(di)])], 0)
    d["flow", "to", "service"].edge_index = torch.stack([fid, torch.tensor(svi)], 0)
    d = ToUndirected()(d); d.window = str(win); d.flows = sub
    graphs.append(d)
print("live graphs", len(graphs), "flows", sum(g["flow"].num_nodes for g in graphs), flush=True)

# 5) load GAT ensembles and predict
edge_types = graphs[0].edge_types
class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=4, dropout=0.3, out=6):
        super().__init__(); self.conv1 = HeteroConv({et: GATConv((-1,-1), hidden, heads=heads, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum"); self.conv2 = HeteroConv({et: GATConv((-1,-1), hidden, heads=1, add_self_loops=False, dropout=0.2) for et in edge_types}, aggr="sum"); self.lin = torch.nn.Linear(hidden, out); self.dropout = dropout
    def forward(self, xd, ed):
        x = self.conv1(xd, ed); x = {k: F.elu(v) for k, v in x.items()}; x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}; x = self.conv2(x, ed); x = {k: F.elu(v) for k, v in x.items()}; return self.lin(x["flow"])

def collect(model, gs, temporal=False):
    model.eval(); probs=[]
    with torch.no_grad():
        for g in gs:
            xd = {k: v for k, v in g.x_dict.items()}
            if temporal: xd["flow"] = torch.cat([xd["flow"], torch.tensor(g.flows[TCOLS].to_numpy(np.float32))], 1)
            probs.append(F.softmax(model(xd, g.edge_index_dict), dim=1).numpy())
    return np.concatenate(probs, 0)

def ens(seed_dir, prefix, seeds, temporal):
    ps=[]
    for s in seeds:
        m = HeteroGAT(); sd = torch.load(Path(EXPERIMENTS) / seed_dir / f"{prefix}{s}.pt", map_location="cpu", weights_only=True); m.load_state_dict(sd); ps.append(collect(m, graphs, temporal))
    return np.mean(ps, 0)

static_seeds = [42, 2027, 3407]; temporal_seeds = [42, 2027, 3407, 2024, 2025]
p_static = ens("six_class_seeds", "gat_plain_seed", static_seeds, False)
p_temporal = ens("six_class_temporal_only_gat", "gat_seed", temporal_seeds, True)
y = np.concatenate([g["flow"].y.numpy() for g in graphs]); yt = y
wins = np.concatenate([[g.window] * int(g["flow"].num_nodes) for g in graphs])

def met(y, p, labels):
    pred=p.argmax(1); pr,rc,f1,sup=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    present=sorted(set(y.tolist())); pres=present
    d={"accuracy":float(accuracy_score(y,pred)),"macro_f1_present":float(f1_score(y,pred,labels=pres,average="macro",zero_division=0)),
       "macro_f1_all6":float(f1_score(y,pred,labels=list(range(6)),average="macro",zero_division=0)),
       "per_class":{CLASSES[i]:{"precision":float(pr[j]),"recall":float(rc[j]),"f1":float(f1[j]),"support":int(sup[j])} for j,i in enumerate(labels)}}
    try: d["auroc_binary"]=float(roc_auc_score((y!=0).astype(int),1-p[:,0]))
    except Exception: pass
    return d

res={"label_counts":df["label"].value_counts().to_dict(), "n_flows":int(len(df)), "n_windows":len(graphs),
     "static":met(y,p_static,[0,1,2,3]), "temporal":met(y,p_temporal,[0,1,2,3])}
# per-window attack stats
rows=[]
for g in graphs:
    sub=g.flows; n=len(sub); ps=p_static[sum(len(gg.flows) for gg in graphs[:graphs.index(g)]):][:n] if False else None
# simpler: indices by window
idx=0; wrows=[]
for g in graphs:
    sub=g.flows; n=len(sub); ya=sub["y"].to_numpy(); sl=slice(idx,idx+n); idx+=n
    for name,p in [("static",p_static),("temporal",p_temporal)]:
        pr=p[sl].argmax(1); a=ya!=0
        wrows.append({"window":str(g.window)[:16],"model":name,"flows":n,"attack_flows":int(a.sum()),
                      "attack_recall":float((pr[a]==ya[a]).mean()) if a.any() else None,
                      "normal_fpr":float((pr[~a]!=0).mean()) if (~a).any() else None,
                      "attack_pred_counts":{CLASSES[i]:int(((pr==i)&a).sum()) for i in range(6)}})
pd.DataFrame(wrows).to_csv(LAB / f"{TAG}_tn_window_metrics.csv", index=False)
res["window_rows"]=wrows
# save predictions
pred_df=df.copy(); pred_df["pred_static"]=[CLASSES[i] for i in p_static.argmax(1)]; pred_df["pred_temporal"]=[CLASSES[i] for i in p_temporal.argmax(1)]; pred_df["conf_static"]=p_static.max(1); pred_df["conf_temporal"]=p_temporal.max(1)
pred_df.to_csv(LAB / f"{TAG}_tn_predictions.csv", index=False)
(LAB / f"{TAG}_tn_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("STATIC", json.dumps({k:v for k,v in res["static"].items() if k!="per_class"}, ensure_ascii=False), flush=True)
print("TEMPORAL", json.dumps({k:v for k,v in res["temporal"].items() if k!="per_class"}, ensure_ascii=False), flush=True)
print("per-class static", {k:round(v["f1"],3) for k,v in res["static"]["per_class"].items()}, flush=True)
print("per-class temporal", {k:round(v["f1"],3) for k,v in res["temporal"]["per_class"].items()}, flush=True)
print("window rows:", pd.DataFrame(wrows).to_string(index=False), flush=True)
