# -*- coding: utf-8 -*-
import os, sys, json, glob
sys.path.insert(0, r"D:\工作区\_pylibs")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

CIC = r"D:\工作区\datasets\CICIDS2017_clean"
UNSW = r"D:\工作区\datasets\UNSW-NB15\UNSW_Flow.parquet"
OUT = r"D:\工作区\datasets\experiments\cross_dataset"
os.makedirs(OUT, exist_ok=True)

CIC_COLS = [
    "Timestamp", "Source Port", "Destination Port", "Protocol",
    "Flow Duration", "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Total Fwd Packets", "Total Backward Packets", "label7", "is_attack",
]

print("loading CICIDS ...", flush=True)
parts = []
for p in sorted(glob.glob(os.path.join(CIC, "*.csv.gz"))):
    df = pd.read_csv(p, usecols=lambda c: c in CIC_COLS, low_memory=False)
    parts.append(df)
    print(os.path.basename(p), len(df), flush=True)
cic = pd.concat(parts, ignore_index=True)
print("CICIDS", len(cic), flush=True)

def common_features(df, source):
    if source == "cic":
        dur = pd.to_numeric(df["Flow Duration"], errors="coerce").fillna(0) / 1e6
        sport = pd.to_numeric(df["Source Port"], errors="coerce").fillna(0)
        dport = pd.to_numeric(df["Destination Port"], errors="coerce").fillna(0)
        proto = pd.to_numeric(df["Protocol"], errors="coerce").fillna(0).astype(int)
        sbytes = pd.to_numeric(df["Total Length of Fwd Packets"], errors="coerce").fillna(0)
        dbytes = pd.to_numeric(df["Total Length of Bwd Packets"], errors="coerce").fillna(0)
        spkts = pd.to_numeric(df["Total Fwd Packets"], errors="coerce").fillna(0)
        dpkts = pd.to_numeric(df["Total Backward Packets"], errors="coerce").fillna(0)
    else:
        dur = pd.to_numeric(df["dur"], errors="coerce").fillna(0)
        sport = pd.to_numeric(df["source_port"], errors="coerce").fillna(0)
        dport = pd.to_numeric(df["destination_port"], errors="coerce").fillna(0)
        pmap = {"tcp": 6, "udp": 17, "icmp": 1, "arp": 0, "ospf": 0, "sctp": 0}
        proto = df["protocol"].astype(str).str.lower().map(pmap).fillna(0).astype(int)
        sbytes = pd.to_numeric(df["sbytes"], errors="coerce").fillna(0)
        dbytes = pd.to_numeric(df["dbytes"], errors="coerce").fillna(0)
        spkts = pd.to_numeric(df["spkts"], errors="coerce").fillna(0)
        dpkts = pd.to_numeric(df["dpkts"], errors="coerce").fillna(0)

    dur = np.maximum(dur.astype(float), 0)
    sbytes = np.maximum(sbytes.astype(float), 0); dbytes = np.maximum(dbytes.astype(float), 0)
    spkts = np.maximum(spkts.astype(float), 0); dpkts = np.maximum(dpkts.astype(float), 0)
    total_bytes = sbytes + dbytes
    total_pkts = spkts + dpkts
    out = pd.DataFrame({
        "duration": dur,
        "src_port": sport.astype(float),
        "dst_port": dport.astype(float),
        "protocol": proto.astype(float),
        "src_bytes": sbytes,
        "dst_bytes": dbytes,
        "src_pkts": spkts,
        "dst_pkts": dpkts,
        "total_bytes": total_bytes,
        "total_pkts": total_pkts,
        "bytes_per_pkt": total_bytes / (total_pkts + 1),
        "bytes_per_sec": total_bytes / (dur + 1e-6),
        "pkts_per_sec": total_pkts / (dur + 1e-6),
        "src_bytes_per_pkt": sbytes / (spkts + 1),
        "dst_bytes_per_pkt": dbytes / (dpkts + 1),
    })
    return out

FEATS = ["duration", "src_port", "dst_port", "protocol", "src_bytes", "dst_bytes",
         "src_pkts", "dst_pkts", "total_bytes", "total_pkts", "bytes_per_pkt",
         "bytes_per_sec", "pkts_per_sec", "src_bytes_per_pkt", "dst_bytes_per_pkt"]

print("features CICIDS ...", flush=True)
Xc = common_features(cic, "cic")
yc = cic["is_attack"].to_numpy(np.int64)
ts = pd.to_datetime(cic["Timestamp"])
print("CICIDS features", Xc.shape, "attacks", int(yc.sum()), flush=True)

# time-aware split within CICIDS for in-domain reference
tr, te = [], []
for lab, sub in cic.groupby("label7", observed=True):
    idx = sub.index.to_numpy()
    order = np.argsort(ts.loc[idx].to_numpy())
    idx = idx[order]
    cut = min(max(int(len(idx) * 0.7), 1), len(idx) - 1)
    tr.extend(idx[:cut].tolist()); te.extend(idx[cut:].tolist())
tr = np.array(tr); te = np.array(te)

print("loading UNSW ...", flush=True)
unsw_cols = ["source_port", "destination_port", "protocol", "dur", "sbytes", "dbytes",
             "spkts", "dpkts", "binary_label", "attack_label"]
un = pd.read_parquet(UNSW, columns=unsw_cols)
print("UNSW", len(un), "binary", un["binary_label"].value_counts().to_dict(), flush=True)
Xu = common_features(un, "unsw")
yu = un["binary_label"].to_numpy(np.int64)

# clip extreme rates to avoid float overflow (tree splits are monotonic)
for X in (Xc, Xu):
    for c in ["bytes_per_sec", "pkts_per_sec", "bytes_per_pkt", "src_bytes_per_pkt", "dst_bytes_per_pkt"]:
        X[c] = X[c].replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0, upper=1e12)

# clean NaNs
Xc = Xc[FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)
Xu = Xu[FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)

def fit_eval(Xtr, ytr, Xte, yte, name, scale_pos_weight=None):
    dtr = xgb.DMatrix(Xtr, label=ytr, nthread=4)
    dte = xgb.DMatrix(Xte, label=yte, nthread=4)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 6,
              "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": 42}
    if scale_pos_weight:
        params["scale_pos_weight"] = scale_pos_weight
    bst = xgb.train(params, dtr, num_boost_round=200)
    p = bst.predict(dte)
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    m = {"name": name, "auc": float(roc_auc_score(yte, p)),
         "accuracy": float(accuracy_score(yte, pred)),
         "precision": float(pr), "recall": float(rc), "f1": float(f1),
         "confusion": confusion_matrix(yte, pred).tolist(),
         "train_rows": int(len(ytr)), "test_rows": int(len(yte))}
    bst.save_model(os.path.join(OUT, f"xgb_{name}.json"))
    pd.DataFrame({"y": yte, "p": p}).head(200000).to_csv(os.path.join(OUT, f"pred_{name}.csv"), index=False)
    return m

res = {"features": FEATS}
# in-domain CICIDS
res["cicids_time"] = fit_eval(Xc.iloc[tr].to_numpy(np.float32), yc[tr],
                              Xc.iloc[te].to_numpy(np.float32), yc[te], "cicids_time")
# cross CICIDS -> UNSW (all CICIDS)
res["cicids_to_unsw"] = fit_eval(Xc.to_numpy(np.float32), yc, Xu.to_numpy(np.float32), yu, "cicids_to_unsw")
# cross with class weight
pos = int(yc.sum()); neg = len(yc) - pos
res["cicids_to_unsw_weighted"] = fit_eval(Xc.to_numpy(np.float32), yc, Xu.to_numpy(np.float32), yu,
                                          "cicids_to_unsw_weighted", scale_pos_weight=neg / max(pos, 1))

json.dump(res, open(os.path.join(OUT, "cross_dataset_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
rows = [{k: v for k, v in res[k].items() if k != "confusion"} for k in ["cicids_time", "cicids_to_unsw", "cicids_to_unsw_weighted"]]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "cross_dataset_comparison.csv"), index=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
print("saved", OUT)
