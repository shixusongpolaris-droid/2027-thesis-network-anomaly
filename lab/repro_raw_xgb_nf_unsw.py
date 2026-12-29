#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XGBoost raw-feature baseline on the same NF-UNSW-NB15-v2 10% split as
the E-GraphSAGE/Anomal-E reproductions.

Uses exactly the same sample/split/preprocessing as
``lab/repro_egraphsage_nf_unsw.py``; no graph structure and no IPs/ports.
This gives the strong tabular reference for deciding whether the edge-level
GNN adds anything on this benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, recall_score
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lab"))
import repro_egraphsage_nf_unsw as R  # noqa: E402


def _fit_xgb(Xtr, ytr, Xte, task):
    import xgboost as xgb

    clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=8,
        eval_metric="mlogloss" if task == "multiclass" else "logloss",
        random_state=42,
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return pred


def _metrics(y, pred, task, classes):
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    if task == "binary":
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
        out.update({
            "attack_precision": float(p[1]),
            "attack_recall": float(r[1]),
            "attack_f1": float(f[1]),
            "far": float(((pred == 1) & (y == 0)).sum() / max(1, (y == 0).sum())),
        })
    else:
        out["per_class_recall"] = {
            c: float(recall_score(y == i, pred == i)) for i, c in enumerate(classes)
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(R.DEFAULT_CSV))
    ap.add_argument("--sample-frac", type=float, default=0.1)
    ap.add_argument("--sample-seed", type=int, default=13)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--out", default=str(REPO / "results/repro_raw_xgb_nf_unsw.json"))
    args = ap.parse_args()

    t0 = time.time()
    df = pd.read_csv(args.csv)
    sample = df.groupby("Attack").sample(frac=args.sample_frac, random_state=args.sample_seed).reset_index(drop=True)
    del df
    sample = R._randomize_source_ips(sample, seed=args.sample_seed)
    train, test = train_test_split(sample, test_size=0.3, random_state=args.split_seed, stratify=sample["Attack"])
    out = {
        "config": vars(args),
        "data": {
            "sample_rows": int(len(sample)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_attack_counts": train["Attack"].value_counts().to_dict(),
            "test_attack_counts": test["Attack"].value_counts().to_dict(),
        },
        "tasks": {},
    }
    for task in ["binary", "multiclass"]:
        Xtr, Xte, ytr, yte, classes = R._prepare_features(train, test, task)
        pred = _fit_xgb(Xtr, ytr, Xte, task)
        out["tasks"][task] = {
            "classes": classes,
            "metrics": _metrics(np.asarray(yte), np.asarray(pred), task, classes),
        }
        print(task, json.dumps(out["tasks"][task]["metrics"], ensure_ascii=False))
    out["runtime_seconds"] = float(time.time() - t0)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
