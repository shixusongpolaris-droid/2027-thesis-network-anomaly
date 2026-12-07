# -*- coding: utf-8 -*-
import os, sys, json
sys.path.insert(0, r"D:\工作区\_pylibs")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

OUT = r"D:\工作区\datasets\experiments\external_validation"
os.makedirs(OUT, exist_ok=True)

COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

def load(path):
    df = pd.read_csv(path, header=None, names=COLS)
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    return df

train = load(r"D:\工作区\datasets\NSL-KDD\KDDTrain+.txt")
test = load(r"D:\工作区\datasets\NSL-KDD\KDDTest+.txt")
print("train", train.shape, "test", test.shape)
print("train labels", train["label"].value_counts().to_dict())

DOS = {"back", "land", "neptune", "pod", "smurf", "teardrop", "mailbomb", "processtable",
       "udpstorm", "apache2", "worm"}
PROBE = {"satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"}
R2L = {"guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster", "warezclient",
       "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack", "httptunnel", "sendmail", "named"}
U2R = {"buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack", "xterm"}

def coarse(x):
    if x == "normal":
        return "Normal"
    if x in DOS:
        return "DoS"
    if x in PROBE:
        return "Probe"
    if x in R2L:
        return "R2L"
    if x in U2R:
        return "U2R"
    return "Other"

for df in (train, test):
    df["binary"] = (df["label"] != "normal").astype(int)
    df["coarse"] = df["label"].map(coarse)

# one-hot categorical features, aligned across train/test
cat = ["protocol_type", "service", "flag"]
all_df = pd.concat([train[cat], test[cat]], axis=0)
dummies = pd.get_dummies(all_df, columns=cat, dtype=np.int8)
ntr = len(train)
Xtr_cat = dummies.iloc[:ntr].reset_index(drop=True)
Xte_cat = dummies.iloc[ntr:].reset_index(drop=True)
num_cols = [c for c in COLS if c not in cat + ["label", "difficulty"]]
Xtr = pd.concat([train[num_cols].reset_index(drop=True), Xtr_cat], axis=1)
Xte = pd.concat([test[num_cols].reset_index(drop=True), Xte_cat], axis=1)
print("features", Xtr.shape, Xte.shape)

def run_binary():
    dtr = xgb.DMatrix(Xtr.to_numpy(np.float32), label=train["binary"].to_numpy(np.int64), nthread=4)
    dte = xgb.DMatrix(Xte.to_numpy(np.float32), label=test["binary"].to_numpy(np.int64), nthread=4)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 6,
              "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": 42}
    bst = xgb.train(params, dtr, num_boost_round=200)
    p = bst.predict(dte)
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(test["binary"], pred, average="binary", zero_division=0)
    m = {"auc": float(roc_auc_score(test["binary"], p)), "accuracy": float(accuracy_score(test["binary"], pred)),
         "precision": float(pr), "recall": float(rc), "f1": float(f1),
         "confusion": confusion_matrix(test["binary"], pred).tolist(),
         "train_rows": int(len(train)), "test_rows": int(len(test))}
    bst.save_model(os.path.join(OUT, "xgb_nsl_binary.json"))
    return m

def run_multi():
    classes = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    c2i = {c: i for i, c in enumerate(classes)}
    ytr = train["coarse"].map(c2i).to_numpy(np.int64)
    yte = test["coarse"].map(c2i).to_numpy(np.int64)
    # test may contain Other; drop those rows for evaluation only
    mask = test["coarse"].isin(classes).to_numpy()
    dtr = xgb.DMatrix(Xtr.to_numpy(np.float32), label=ytr, nthread=4)
    dte = xgb.DMatrix(Xte[mask].to_numpy(np.float32), label=yte[mask], nthread=4)
    params = {"objective": "multi:softprob", "num_class": len(classes), "eval_metric": "mlogloss",
              "max_depth": 6, "eta": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist",
              "nthread": 4, "seed": 42}
    bst = xgb.train(params, dtr, num_boost_round=200)
    p = bst.predict(dte)
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(yte[mask], pred, labels=list(range(5)), zero_division=0)
    return {"accuracy": float(accuracy_score(yte[mask], pred)),
            "macro_f1": float(f1_score(yte[mask], pred, average="macro", zero_division=0)),
            "per_class": {classes[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in range(5)},
            "confusion": confusion_matrix(yte[mask], pred, labels=list(range(5))).tolist(),
            "test_rows": int(mask.sum())}

res = {"dataset": "NSL-KDD", "binary": run_binary(), "multi": run_multi(), "features": int(Xtr.shape[1])}
json.dump(res, open(os.path.join(OUT, "nsl_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
