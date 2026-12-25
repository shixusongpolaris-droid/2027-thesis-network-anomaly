# -*- coding: utf-8 -*-
"""Select CTU-13 cross-family windows and extract selected flows (pilot)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from _paths import EXPERIMENTS

SRC = Path("datasets/raw/CTU13_kaggle/CSV-originals")
WORK = Path(EXPERIMENTS) / "CTU13_pilot"; WORK.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)
m = pd.read_csv("datasets/experiments/CTU13/minute_label_counts.csv")
p = m.pivot_table(index=["scenario", "minute"], columns="typ", values="n", aggfunc="sum", fill_value=0).reset_index()
p["benign"] = p["Background"] + p["Normal"]; p["total"] = p.benign + p.Botnet
sel = p[(p.Botnet >= 10) & (p.benign >= 20) & (p.total <= 15000)].copy()
train_sc = ["1-Neris-20110810.binetflow.csv", "9-Neris-20110817.binetflow.csv", "3-Rbot-20110812.binetflow.csv", "4-Rbot-20110815.binetflow.csv", "13-Virut-20110815-3.binetflow.csv"]
val_sc = ["2-Neris-20110811.binetflow.csv", "10-Rbot-20110818.binetflow.csv", "11-Rbot-20110818-2.binetflow.csv", "5-Virut-20110815-2.binetflow.csv"]
test_sc = ["6-Menti-20110816.binetflow.csv", "8-Murlo-20110816-3.binetflow.csv", "12-NsisAy-20110819.binetflow.csv", "7-Sogou-20110816-2.binetflow.csv"]
parts = []
for sc in train_sc:
    q = sel[sel.scenario.eq(sc)].copy()
    if len(q) > 60: q = q.iloc[rng.choice(len(q), 60, replace=False)].copy()
    q["split"] = "train"; parts.append(q)
for sc in val_sc:
    q = sel[sel.scenario.eq(sc)].copy()
    if len(q) > 60: q = q.iloc[rng.choice(len(q), 60, replace=False)].copy()
    q["split"] = "val"; parts.append(q)
for sc in test_sc:
    q = sel[sel.scenario.eq(sc)].copy(); q["split"] = "test"; parts.append(q)
w = pd.concat(parts).sort_values(["scenario", "minute"]).reset_index(drop=True)
w["family"] = w.scenario.str.extract(r"^\d+-([^-]+)-")[0]
w.to_csv(WORK / "window_split.csv", index=False)
pairs = set(zip(w.scenario, w.minute))
print(w.groupby("split").agg(windows=("total","size"), flows=("total","sum"), botnet=("Botnet","sum"), families=("family","nunique")).to_string(), flush=True)
print(w.groupby(["split","family"]).size().to_string(), flush=True)

allparts = []
for path in sorted(SRC.glob("*.csv")):
    sc = path.name
    if sc not in set(w.scenario): continue
    mins = set(w.loc[w.scenario.eq(sc), "minute"])
    for ch in pd.read_csv(path, chunksize=500_000, low_memory=False):
        ts = ch["StartTime"].astype(str).str.strip(); mn = ts.str.slice(0, 16)
        ch = ch[mn.isin(mins)].copy()
        if len(ch) == 0: continue
        ch["minute"] = ch["StartTime"].astype(str).str.slice(0, 16)
        ch["scenario"] = sc
        allparts.append(ch)
    print("read", sc, flush=True)
df = pd.concat(allparts, ignore_index=True)
df["scenario"] = df["scenario"].astype(str)
# expected counts per window
exp = w.set_index(["scenario","minute"])["total"]
ct = df.groupby(["scenario","minute"]).size()
chk = exp.to_frame("want").join(ct.rename("got"), how="left").fillna(0)
print("missing/extra", int((chk.want != chk.got).sum()), "flow sum", len(df), "expected", int(exp.sum()), flush=True)
if (chk.want != chk.got).any(): print(chk[chk.want!=chk.got].head(10).to_string()); raise SystemExit(1)
df["y"] = df["Label"].astype(str).str.contains("Botnet", case=False).astype(np.int8)
df["label_type"] = np.where(df["y"].eq(1), "Botnet", np.where(df["Label"].astype(str).str.contains("Normal"), "Normal", "Background"))
df = df.sort_values(["scenario","StartTime"], kind="mergesort").reset_index(drop=True)
df.to_parquet(WORK / "selected_flows.parquet", index=False)
print("saved", df.shape, df.y.value_counts().to_dict(), flush=True)
