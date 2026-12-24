# -*- coding: utf-8 -*-
"""Extract selected 01-12 CIC-DDoS2019 flows for cross-day evaluation."""
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import EXPERIMENTS, CICIDS2017_CLEAN, DATA_ROOT

WORK = Path(EXPERIMENTS) / "cicddos2019_0112"
OUT = WORK
Z = Path(DATA_ROOT) / "raw" / "CIC-DDoS2019" / "CSV-01-12.zip"
MIN_BENIGN, MIN_ATTACK, MAX_FLOWS = 20, 20, 15000

with open(CICIDS2017_CLEAN / "clean_summary.json", encoding="utf-8") as f:
    meta = json.load(f)
FEATURES = [c for c in meta["features"] if c != "hour"]
IDENTIFIERS = ["Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol"]
NEEDED = set(FEATURES) | set(IDENTIFIERS) | {"Timestamp", "Label"}

selraw = pd.read_csv(WORK / "selected_windows_raw.csv")
minute_set = set(selraw["minute"].astype(str))
z = zipfile.ZipFile(Z)
names = sorted(n for n in z.namelist() if n.endswith(".csv"))
parts = []
for name in names:
    t0 = time.time()
    kept = 0
    with z.open(name) as fh:
        reader = pd.read_csv(fh, usecols=lambda c: c.strip() in NEEDED, chunksize=200_000,
                             low_memory=False, skipinitialspace=True, engine="c")
        for chunk in reader:
            chunk.columns = [str(c).strip() for c in chunk.columns]
            m = chunk["Timestamp"].astype(str).str.slice(0, 16)
            chunk = chunk[m.isin(minute_set)].copy()
            if len(chunk):
                chunk["minute"] = chunk["Timestamp"].astype(str).str.slice(0, 16)
                parts.append(chunk); kept += len(chunk)
    print(name, "kept", kept, "sec", round(time.time() - t0, 1), flush=True)

df = pd.concat(parts, ignore_index=True)
print("raw selected flows", len(df), flush=True)
# exact duplicates inside selected windows
dup = int(df.duplicated().sum())
if dup:
    df = df.drop_duplicates().copy()
print("dropped exact duplicates", dup, "remaining", len(df), flush=True)

df["label_raw"] = df["Label"].astype(str).str.strip()
df["label_binary"] = df["label_raw"].ne("BENIGN").astype("int8")
df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
df = df.drop(columns=["Label"])

# Re-evaluate selection after dedup; window selection is based on dedup counts.
ct = df.groupby(["minute", "label_binary"], observed=True).size().unstack(fill_value=0).reindex(selraw["minute"].astype(str)).fillna(0).astype(int)
ct = ct.rename(columns={0: "benign", 1: "attack"})
ct["flows"] = ct["benign"] + ct["attack"]
before = len(ct)
keep_minutes = ct[(ct["benign"] >= MIN_BENIGN) & (ct["attack"] >= MIN_ATTACK) & (ct["flows"] <= MAX_FLOWS)].index
print("windows before dedup check", before, "kept after check", len(keep_minutes), "dropped", before - len(keep_minutes), flush=True)
if len(keep_minutes) < before:
    miss = sorted(set(selraw["minute"].astype(str)) - set(keep_minutes))
    print("dropped examples", miss[:10], flush=True)
    df = df[df["minute"].isin(keep_minutes)].reset_index(drop=True)
ct = ct.loc[keep_minutes].sort_index().reset_index()
ct.to_csv(OUT / "window_split.csv", index=False)
df.to_csv(OUT / "selected_flows.csv.gz", index=False, compression="gzip")

summary = {
    "source_zip": str(Z),
    "raw_selected_candidate_windows": int(len(selraw)),
    "selected_windows": int(len(ct)),
    "flows": int(len(df)),
    "benign": int(df["label_binary"].eq(0).sum()),
    "attack": int(df["label_binary"].sum()),
    "duplicate_rows_removed_in_selected": int(dup),
    "label_counts": df["label_raw"].value_counts().to_dict(),
    "features": FEATURES,
}
with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1)[:2000], flush=True)
print("saved", OUT, flush=True)
