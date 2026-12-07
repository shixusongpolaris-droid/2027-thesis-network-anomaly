# -*- coding: utf-8 -*-
import os, sys, json, math, time
sys.path.insert(0, r"D:\工作区\_pylibs")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_recall_fscore_support, confusion_matrix,
)

BASE = r"D:\工作区\datasets\CICIDS2017_clean"
OUT = r"D:\工作区\datasets\experiments"
os.makedirs(OUT, exist_ok=True)

FILES = [
    "Friday-Afternoon-PortScan.csv.gz",
    "Friday-Afternoon-DDos.csv.gz",
    "Friday-Morning.csv.gz",
]

meta = json.load(open(os.path.join(BASE, "clean_summary.json"), encoding="utf-8"))
base_features = [c for c in meta["features"] if c not in ("hour",)]

print("loading Friday ...", flush=True)
parts = []
for fn in FILES:
    df = pd.read_csv(os.path.join(BASE, fn), low_memory=False)
    parts.append(df)
    print(fn, len(df), flush=True)
df = pd.concat(parts, ignore_index=True)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
for c in ["window_1min", "window_5min"]:
    if c in df.columns:
        df[c] = pd.to_datetime(df[c])
df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
print("total", len(df), "labels", df["label7"].value_counts().to_dict(), flush=True)

# ---------- graph features (1-minute windows) ----------
print("computing graph features ...", flush=True)
df["service_key"] = df["Destination Port"].astype("int64").astype(str) + "|" + df["Protocol"].astype(str)

df["window_flow_count"] = df.groupby("window_1min", observed=True)["row_id"].transform("size").astype("int32")
df["src_window_degree"] = df.groupby(["window_1min", "Source IP"], observed=True)["row_id"].transform("size").astype("int32")
df["dst_window_degree"] = df.groupby(["window_1min", "Destination IP"], observed=True)["row_id"].transform("size").astype("int32")
df["service_window_degree"] = df.groupby(["window_1min", "service_key"], observed=True)["row_id"].transform("size").astype("int32")

df["src_window_unique_dst"] = df.groupby(["window_1min", "Source IP"], observed=True)["Destination IP"].transform("nunique").astype("int32")
df["src_window_unique_dport"] = df.groupby(["window_1min", "Source IP"], observed=True)["Destination Port"].transform("nunique").astype("int32")
df["dst_window_unique_src"] = df.groupby(["window_1min", "Destination IP"], observed=True)["Source IP"].transform("nunique").astype("int32")
df["dst_window_unique_sport"] = df.groupby(["window_1min", "Destination IP"], observed=True)["Source Port"].transform("nunique").astype("int32")
df["service_window_unique_src"] = df.groupby(["window_1min", "service_key"], observed=True)["Source IP"].transform("nunique").astype("int32")

graph_features = [
    "window_flow_count", "src_window_degree", "dst_window_degree", "service_window_degree",
    "src_window_unique_dst", "src_window_unique_dport",
    "dst_window_unique_src", "dst_window_unique_sport",
    "service_window_unique_src",
]

# window stats
def window_stats(g):
    flows = len(g)
    attack_flows = int(g["is_attack"].sum())
    return pd.Series({
        "flows": flows,
        "attack_flows": attack_flows,
        "normal_flows": flows - attack_flows,
        "src_hosts": int(g["Source IP"].nunique()),
        "dst_hosts": int(g["Destination IP"].nunique()),
        "services": int(g["service_key"].nunique()),
        "edges": flows * 3,
        "attack_ratio": attack_flows / flows,
    })

w = df.groupby("window_1min", observed=True).apply(window_stats, include_groups=False).reset_index()
w.to_csv(os.path.join(OUT, "friday_windows_1min.csv"), index=False)
print("windows", len(w), flush=True)

# save features for reuse
cols = ["row_id", "Timestamp", "window_1min", "label7", "is_attack", "Source IP", "Destination IP",
        "Source Port", "Destination Port", "Protocol", "service_key"] + base_features + graph_features
cols = list(dict.fromkeys([c for c in cols if c in df.columns]))
df[cols].to_csv(os.path.join(OUT, "friday_features.csv.gz"), index=False, compression="gzip")

# ---------- graph samples ----------
def build_graph(window):
    sub = df[df["window_1min"] == pd.Timestamp(window)].reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError("empty window")
    # flow features
    X = sub[base_features].to_numpy(dtype=np.float32, copy=True)
    # host mapping
    src_ips = sub["Source IP"].astype(str).to_numpy()
    dst_ips = sub["Destination IP"].astype(str).to_numpy()
    hosts = pd.unique(np.concatenate([src_ips, dst_ips]))
    host_map = {h: i for i, h in enumerate(hosts)}
    H = len(hosts)
    N = len(sub)
    src_idx = np.array([host_map[x] for x in src_ips], dtype=np.int64)
    dst_idx = np.array([host_map[x] for x in dst_ips], dtype=np.int64)
    # service mapping
    svc = sub["service_key"].astype(str).to_numpy()
    services = pd.unique(svc)
    svc_map = {s: i for i, s in enumerate(services)}
    S = len(services)
    svc_idx = np.array([svc_map[x] for x in svc], dtype=np.int64)
    # host features: degree in this window + unique flow count (same)
    hdeg = np.bincount(src_idx, minlength=H) + np.bincount(dst_idx, minlength=H)
    host_features = np.stack([hdeg.astype(np.float32), hdeg.astype(np.float32)], axis=1)
    # service features: port, protocol, degree
    ports = sub["Destination Port"].to_numpy(dtype=np.float32)
    protos = sub["Protocol"].to_numpy(dtype=np.float32)
    sdeg = np.bincount(svc_idx, minlength=S).astype(np.float32)
    service_features = np.stack([
        np.array([ports[svc_idx == i][0] if (svc_idx == i).any() else 0 for i in range(S)], dtype=np.float32),
        np.array([protos[svc_idx == i][0] if (svc_idx == i).any() else 0 for i in range(S)], dtype=np.float32),
        sdeg,
    ], axis=1)
    labels = sub["label7"].astype(str).to_numpy()
    y = sub["is_attack"].to_numpy(dtype=np.int64)
    return {
        "flow_features": X,
        "flow_labels": labels,
        "flow_y": y,
        "src_host_idx": src_idx,
        "dst_host_idx": dst_idx,
        "service_idx": svc_idx,
        "host_features": host_features,
        "service_features": service_features,
        "host_ips": hosts,
        "services": services,
        "window": str(pd.Timestamp(window)),
        "N": N, "H": H, "S": S, "E": 3 * N,
    }

sample_windows = [
    "2017-07-07 03:56:00",  # DDoS + normal
    "2017-07-07 02:00:00",  # PortScan + normal
    "2017-07-07 08:59:00",  # normal
]
for win in sample_windows:
    g = build_graph(win)
    safe = win.replace(":", "").replace(" ", "_")
    np.savez_compressed(
        os.path.join(OUT, f"graph_{safe}.npz"),
        flow_features=g["flow_features"],
        flow_y=g["flow_y"],
        src_host_idx=g["src_host_idx"],
        dst_host_idx=g["dst_host_idx"],
        service_idx=g["service_idx"],
        host_features=g["host_features"],
        service_features=g["service_features"],
    )
    pd.Series(g["flow_labels"]).value_counts().to_csv(os.path.join(OUT, f"graph_{safe}_labels.csv"))
    meta_g = {k: v for k, v in g.items() if k not in ("flow_features", "flow_labels", "flow_y",
                                                       "src_host_idx", "dst_host_idx", "service_idx",
                                                       "host_features", "service_features", "host_ips", "services")}
    with open(os.path.join(OUT, f"graph_{safe}.json"), "w", encoding="utf-8") as f:
        json.dump(meta_g, f, ensure_ascii=False, indent=1)
    print("graph", win, "N", g["N"], "H", g["H"], "S", g["S"], "labels", pd.Series(g["flow_labels"]).value_counts().to_dict(), flush=True)

# ---------- time-aware split ----------
def split_by_class(frame):
    train_idx, test_idx = [], []
    for lab, sub in frame.groupby("label7", observed=True):
        sub = sub.sort_values("Timestamp", kind="mergesort")
        n = len(sub)
        cut = int(n * 0.7)
        cut = min(max(cut, 1), n - 1) if n > 1 else n
        train_idx.extend(sub.index[:cut].tolist())
        test_idx.extend(sub.index[cut:].tolist())
    return np.array(train_idx), np.array(test_idx)

train_idx, test_idx = split_by_class(df)
print("split", len(train_idx), len(test_idx), flush=True)
print("train labels", df.loc[train_idx, "label7"].value_counts().to_dict(), flush=True)
print("test labels", df.loc[test_idx, "label7"].value_counts().to_dict(), flush=True)

# ---------- metrics ----------
def binary_metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision": float(precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[0]),
        "recall": float(precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[1]),
        "confusion": confusion_matrix(y, pred).tolist(),
    }

def multi_metrics(y, p, labels):
    pred = p.argmax(axis=1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class": {
            str(lab): {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])}
            for i, lab in enumerate(labels)
        },
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }

def train_binary(Xtr, ytr, Xte, yte, tag):
    print("train binary", tag, flush=True)
    t0 = time.time()
    dtrain = xgb.DMatrix(Xtr, label=ytr, nthread=4)
    dtest = xgb.DMatrix(Xte, nthread=4)
    params = {
        "objective": "binary:logistic", "eval_metric": "auc",
        "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
        "nthread": 4, "seed": 42,
    }
    booster = xgb.train(params, dtrain, num_boost_round=160)
    p = booster.predict(dtest)
    m = binary_metrics(yte, p)
    m["train_seconds"] = round(time.time() - t0, 1)
    m["rounds"] = 160
    booster.save_model(os.path.join(OUT, f"xgb_binary_{tag}.json"))
    return m, booster, p

def train_multi(Xtr, ytr, Xte, yte, classes, tag):
    print("train multi", tag, flush=True)
    t0 = time.time()
    dtrain = xgb.DMatrix(Xtr, label=ytr, nthread=4)
    dtest = xgb.DMatrix(Xte, nthread=4)
    params = {
        "objective": "multi:softprob", "num_class": len(classes),
        "eval_metric": "mlogloss", "max_depth": 6, "eta": 0.1,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
        "nthread": 4, "seed": 42,
    }
    booster = xgb.train(params, dtrain, num_boost_round=160)
    p = booster.predict(dtest)
    m = multi_metrics(yte, p, list(range(len(classes))))
    m["train_seconds"] = round(time.time() - t0, 1)
    m["rounds"] = 160
    booster.save_model(os.path.join(OUT, f"xgb_multi_{tag}.json"))
    return m, booster, p

y_bin = df["is_attack"].to_numpy(dtype=np.int64)
classes = ["Normal", "Scan", "DDoS", "Botnet"]
class_to_id = {c: i for i, c in enumerate(classes)}
y_multi = df["label7"].map(class_to_id).to_numpy(dtype=np.int64)

# flow-only
X_flow = df[base_features].to_numpy(dtype=np.float32)
# graph-aware
X_graph = df[base_features + graph_features].to_numpy(dtype=np.float32)

results = {"data": {"rows": len(df), "train": len(train_idx), "test": len(test_idx),
                    "labels": df["label7"].value_counts().to_dict(),
                    "windows": int(len(w))}, "models": {}}

m, b, p = train_binary(X_flow[train_idx], y_bin[train_idx], X_flow[test_idx], y_bin[test_idx], "flow")
results["models"]["binary_flow"] = m
m, b, p = train_binary(X_graph[train_idx], y_bin[train_idx], X_graph[test_idx], y_bin[test_idx], "graph")
results["models"]["binary_graph"] = m
if b is not None:
    imp = b.get_score(importance_type="gain")
    pd.DataFrame([{"feature": k, "gain": v} for k, v in imp.items()]).sort_values("gain", ascending=False).to_csv(
        os.path.join(OUT, "xgb_binary_graph_importance.csv"), index=False)

m, b, p = train_multi(X_flow[train_idx], y_multi[train_idx], X_flow[test_idx], y_multi[test_idx], classes, "flow")
results["models"]["multi_flow"] = m
m, b, p = train_multi(X_graph[train_idx], y_multi[train_idx], X_graph[test_idx], y_multi[test_idx], classes, "graph")
results["models"]["multi_graph"] = m
if b is not None:
    imp = b.get_score(importance_type="gain")
    pd.DataFrame([{"feature": k, "gain": v} for k, v in imp.items()]).sort_values("gain", ascending=False).to_csv(
        os.path.join(OUT, "xgb_multi_graph_importance.csv"), index=False)

with open(os.path.join(OUT, "friday_baseline_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)

print(json.dumps(results, ensure_ascii=False, indent=1))
print("saved", OUT)
