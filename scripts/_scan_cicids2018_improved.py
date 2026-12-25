# -*- coding: utf-8 -*-
"""Scan extracted improved CICIDS2018 daily CSVs: labels, minutes, time ranges."""
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import EXPERIMENTS

SRC = Path("datasets/raw/CICIDS2018_improved/extracted")
OUT = Path(EXPERIMENTS) / "cicids2018_improved"
OUT.mkdir(parents=True, exist_ok=True)

day_rows = []
label_counts = {}
minute_parts = []
for path in sorted(SRC.glob("*.csv")):
    t0 = time.time()
    fname = path.name
    chunks = []
    nrows = 0
    labels = {}
    mn, mx = None, None
    for chunk in pd.read_csv(path, usecols=lambda c: c.strip() in {"Timestamp", "Label", "Attempted Category"},
                             chunksize=300_000, low_memory=False, skipinitialspace=True):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        nrows += len(chunk)
        ts = chunk["Timestamp"].astype(str).str.strip()
        # format: 2018-03-02 18:58:42.051908; minute prefix is first 16 chars
        minute = ts.str.slice(0, 16)
        lab = chunk["Label"].astype(str).str.strip();
        ac = chunk["Attempted Category"] if "Attempted Category" in chunk.columns else pd.Series(-1, index=chunk.index)
        vc = lab.value_counts().to_dict()
        for k, v in vc.items():
            labels[k] = labels.get(k, 0) + int(v)
        chunks.append(pd.DataFrame({"minute": minute, "label": lab, "attempted": ac}))
        if mn is None or ts.min() < mn: mn = ts.min()
        if mx is None or ts.max() > mx: mx = ts.max()
    df = pd.concat(chunks, ignore_index=True)
    # aggregate minute x label x attempted
    agg = df.groupby(["minute", "label", "attempted"], observed=True).size().rename("n").reset_index()
    agg["file"] = fname
    minute_parts.append(agg)
    day_rows.append({"file": fname, "rows": int(nrows), "time_min": mn, "time_max": mx,
                     "minutes": int(df.minute.nunique()), "labels": labels})
    label_counts[fname] = labels
    print(fname, "rows", nrows, "minutes", df.minute.nunique(), "labels", len(labels), "sec", round(time.time()-t0, 1), flush=True)
    del df, chunks

allm = pd.concat(minute_parts, ignore_index=True)
allm.to_csv(OUT / "minute_label_counts.csv", index=False)
daydf = pd.DataFrame(day_rows); daydf.to_csv(OUT / "day_label_summary.csv", index=False)
labels = sorted({l for v in label_counts.values() for l in v})
print("\nall labels:", labels, flush=True)
print("\nrows by label across days:")
all_lab = pd.concat([pd.Series(v).rename(k) for k, v in label_counts.items()], axis=1).fillna(0).astype(int)
print(all_lab.to_string(), flush=True)
print("\nday rows/time:", flush=True)
print(daydf[["file", "rows", "minutes", "time_min", "time_max"]].to_string(index=False), flush=True)
with open(OUT / "scan_summary.json", "w", encoding="utf-8") as f:
    json.dump({"labels": labels, "day_rows": day_rows}, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)
