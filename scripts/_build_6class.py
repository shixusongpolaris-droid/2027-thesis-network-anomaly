# -*- coding: utf-8 -*-
"""Derive the merged six-class graph set from the existing seven-class graphs.

The only change is the label taxonomy:
Normal, Scan, DoS/DDoS, BruteForce, WebAttack, Botnet.
Nodes, edges, features, scalers, windows and train/val/test split stay the same.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _paths import EXPERIMENTS

SRC = Path(EXPERIMENTS) / "window_graphs_7class"
OUT = Path(EXPERIMENTS) / "window_graphs_6class"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
MAP = torch.tensor([0, 1, 2, 2, 3, 4, 5], dtype=torch.long)

graphs = torch.load(SRC / "seven_window_graphs.pt", weights_only=False)
counts = {"train": {c: 0 for c in CLASSES}, "val": {c: 0 for c in CLASSES}, "test": {c: 0 for c in CLASSES}}
split = pd.read_csv(SRC / "window_split_7class.csv")
split["window_1min"] = pd.to_datetime(split["window_1min"])
split_map = {str(r.window_1min): r.split for r in split.itertuples()}
for g in graphs:
    old_y = g["flow"].y.long().clone()
    g["flow"].y7 = old_y
    g["flow"].y = MAP[old_y]
    c = counts[split_map[str(g.window)]]
    for i, cls in enumerate(CLASSES):
        c[cls] += int((g["flow"].y == i).sum())

split["dominant_6"] = split["dominant"].replace({"DoS": "DoS/DDoS", "DDoS": "DoS/DDoS"})
split.to_csv(OUT / "window_split_6class.csv", index=False)
torch.save(graphs, OUT / "six_window_graphs.pt")
shutil.copyfile(SRC / "scaler_7class.npz", OUT / "scaler_6class.npz")

summary = {
    "classes": CLASSES,
    "source": str(SRC / "seven_window_graphs.pt"),
    "mapping_from_7class": {str(i): CLASSES[int(MAP[i])] for i in range(7)},
    "graphs": {k: int((split["split"] == k).sum()) for k in ["train", "val", "test"]},
    "flows": {k: int(sum(counts[k].values())) for k in ["train", "val", "test"]},
    "class_counts": counts,
}
with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("saved", OUT)
