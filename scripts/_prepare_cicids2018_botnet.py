# -*- coding: utf-8 -*-
"""Extract the 317 selected Botnet+Normal windows from improved CICIDS2018."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import EXPERIMENTS

SRC = Path("datasets/raw/CICIDS2018_improved/extracted/Friday-02-03-2018.csv")
OUT = Path(EXPERIMENTS) / "cicids2018_improved_botnet"
OUT.mkdir(parents=True, exist_ok=True)
W = pd.read_csv("results/cicids2018_improved_botnet_windows.csv")
W["minute"] = pd.to_datetime(W["minute"])
minute_set = set(W["minute"].astype(str).str.slice(0, 16))
print("selected windows", len(minute_set), "expected flows", int(W.flows.sum()), flush=True)

mp = pd.read_csv("results/cicids2018_improved_feature_mapping.csv")
F17 = mp["cicids2017_feature"].tolist()
F18 = mp["cicids2018_improved_feature"].tolist()
needed = {"Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Label", "Attempted Category"} | set(F18)
parts = []
for ci, chunk in enumerate(pd.read_csv(SRC, usecols=lambda c: c.strip() in needed, chunksize=250_000,
                                       low_memory=False, skipinitialspace=True)):
    chunk.columns = [str(c).strip() for c in chunk.columns]
    ts = chunk["Timestamp"].astype(str).str.strip()
    m = ts.str.slice(0, 16)
    chunk = chunk[m.isin(minute_set)].copy()
    if len(chunk) == 0:
        continue
    chunk["minute"] = chunk["Timestamp"].astype(str).str.slice(0, 16)
    parts.append(chunk)
    if ci % 10 == 0:
        print("chunk", ci, "kept cumulative", sum(len(x) for x in parts), flush=True)
df = pd.concat(parts, ignore_index=True)
print("raw selected flows", len(df), flush=True)
# Select and rename the shared 76 features.
X = df[F18].copy()
X.columns = F17
meta = df[["minute", "Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Label", "Attempted Category"]].copy()
meta.columns = ["minute", "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "label_raw", "attempted"]
out = pd.concat([meta, X], axis=1)
out["label_raw"] = out["label_raw"].astype(str).str.strip()
out["y"] = out["label_raw"].ne("BENIGN").astype(np.int8)
out["minute"] = pd.to_datetime(out["minute"])
out["timestamp"] = pd.to_datetime(out["timestamp"])
print("labels", out["label_raw"].value_counts().to_dict(), flush=True)
# de-dup check on metadata+features (column subset; full-row check is expensive but possible)
dup = int(out.duplicated().sum())
print("exact duplicate rows", dup, flush=True)
if dup:
    out = out.drop_duplicates().reset_index(drop=True)
# verify count per window
ct = out.groupby("minute").agg(flows=("y", "size"), botnet=("y", "sum")).reset_index()
chk = W.merge(ct, on="minute", suffixes=("_want", "_got"))
print("per-window count mismatches", int((chk.flows_want != chk.flows_got).sum()) + int((chk.botnet_want != chk.botnet_got).sum()), flush=True)
if (chk.flows_want != chk.flows_got).any() or (chk.botnet_want != chk.botnet_got).any():
    raise SystemExit("window counts mismatch")
out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
out.to_parquet(OUT / "selected_flows.parquet", index=False)
summary = {"rows": int(len(out)), "ntrain_windows_expected": 0, "labels": out.label_raw.value_counts().to_dict(),
           "duplicate_rows": dup, "minute_set": len(minute_set),
           "window_flow_sum": int(W.flows.sum())}
with open(OUT / "prepare_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("saved", OUT / "selected_flows.parquet", out.shape, flush=True)
