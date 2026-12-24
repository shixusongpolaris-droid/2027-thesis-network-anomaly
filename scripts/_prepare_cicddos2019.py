# -*- coding: utf-8 -*-
"""Prepare a reproducible CIC-DDoS2019 test-day subset for external validation.

The subset uses exactly the same 76 flow features as the CICIDS2017 pipeline
and collapses every attack family to one positive class (Normal vs DDoS).
Windows follow the thesis rule: >=20 normal flows, >=20 attack flows, and
<=15,000 flows per one-minute window.
"""
import collections
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xxhash
from _paths import DATA_ROOT, EXPERIMENTS, CICIDS2017_CLEAN

RAW_DIR = Path(
    os.environ.get(
        "CICDDOS2019_RAW",
        DATA_ROOT / "raw" / "CIC-DDoS2019" / "extracted" / "03-11",
    )
)
OUT = Path(EXPERIMENTS) / "cicddos2019"
OUT.mkdir(parents=True, exist_ok=True)

MIN_BENIGN = 20
MIN_ATTACK = 20
MAX_FLOWS = 15000

with open(CICIDS2017_CLEAN / "clean_summary.json", encoding="utf-8") as f:
    meta = json.load(f)
FEATURES = [c for c in meta["features"] if c != "hour"]
IDENTIFIERS = [
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
]
NEEDED = set(FEATURES) | set(IDENTIFIERS) | {"Timestamp", "Label"}


def strip_columns(df):
    df.columns = [str(c).strip() for c in df.columns]
    return df


print("scanning timestamps and labels with global row de-duplication ...", flush=True)
files = sorted(glob.glob(str(RAW_DIR / "*.csv")))
if not files:
    raise FileNotFoundError(f"no CSV files under {RAW_DIR}")

# CIC-DDoS2019's Syn.csv repeats 482,799 rows. Hash the complete CSV line so
# de-duplication uses all columns without keeping 20 million wide rows in RAM.
seen = set()
counts_dict = collections.defaultdict(lambda: [0, 0, 0])  # flows, attack, benign
raw_rows = 0
duplicate_rows = 0
for path in files:
    raw_file = duplicates_file = 0
    with open(path, "rb") as fh:
        next(fh)  # header
        for line in fh:
            raw_rows += 1
            raw_file += 1
            key = xxhash.xxh3_64_intdigest(line.rstrip(b"\r\n"))
            if key in seen:
                duplicate_rows += 1
                duplicates_file += 1
                continue
            seen.add(key)
            parts = line.split(b",", 8)
            ts = parts[7].strip()
            label = line.rsplit(b",", 1)[-1].strip()
            minute = ts[:16].decode("ascii") + ":00"
            c = counts_dict[minute]
            c[0] += 1
            if label.upper() == b"BENIGN":
                c[2] += 1
            else:
                c[1] += 1
    print(
        Path(path).name,
        "rows",
        raw_file,
        "duplicates",
        duplicates_file,
        "unique",
        raw_file - duplicates_file,
        flush=True,
    )

counts = pd.DataFrame(
    [{"minute": m, "flows": v[0], "attack": v[1], "benign": v[2]} for m, v in counts_dict.items()]
).sort_values("minute").reset_index(drop=True)
counts.to_csv(OUT / "minute_counts_all.csv", index=False)

selected = counts[
    (counts["attack"] >= MIN_ATTACK)
    & (counts["benign"] >= MIN_BENIGN)
    & (counts["flows"] <= MAX_FLOWS)
].sort_values("minute").reset_index(drop=True)
if len(selected) < 10:
    raise ValueError("too few mixed windows for a split")

n = len(selected)
n_train = int(n * 0.70)
n_val = int(n * 0.15)
selected["split"] = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
selected["minute"] = pd.to_datetime(selected["minute"])
selected.to_csv(OUT / "window_split.csv", index=False)
minute_set = set(selected["minute"])
print(
    "selected windows",
    n,
    "train/val/test",
    [int((selected["split"] == s).sum()) for s in ["train", "val", "test"]],
    "flows",
    int(selected["flows"].sum()),
    flush=True,
)

print("loading selected rows with all 76 features ...", flush=True)
parts = []
for path in files:
    reader = pd.read_csv(
        path,
        usecols=lambda c: c.strip() in NEEDED,
        chunksize=250_000,
        low_memory=False,
    )
    kept = 0
    for chunk in reader:
        strip_columns(chunk)
        chunk["Timestamp"] = pd.to_datetime(chunk["Timestamp"], format="mixed", errors="coerce")
        chunk["minute"] = chunk["Timestamp"].dt.floor("1min")
        chunk = chunk[chunk["minute"].isin(minute_set)].copy()
        kept += len(chunk)
        if len(chunk):
            parts.append(chunk)
    print(Path(path).name, "kept", kept, flush=True)

df = pd.concat(parts, ignore_index=True)
selected_dups = int(df.duplicated().sum())
if selected_dups:
    df = df.drop_duplicates().copy()
df["label_raw"] = df["Label"].astype(str).str.strip()
df["label_binary"] = df["label_raw"].ne("BENIGN").astype("int8")
df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
df = df.drop(columns=["Label"])

df.to_csv(OUT / "selected_flows.csv.gz", index=False, compression="gzip")

check = (
    df.groupby(["minute", "label_binary"], observed=True)
    .size()
    .unstack(fill_value=0)
    .reindex(selected["minute"])
    .fillna(0)
    .astype(int)
)
mismatches = 0
for _, row in selected.iterrows():
    m = row["minute"]
    got = (int(check.loc[m].get(0, 0)), int(check.loc[m].get(1, 0)))
    want = (int(row["benign"]), int(row["attack"]))
    if got != want:
        mismatches += 1
        if mismatches <= 10:
            print("WARN count mismatch", m, "want", want, "got", got, flush=True)
if mismatches:
    raise ValueError(f"{mismatches} windows do not match the deduplicated counts")

summary = {
    "source": str(RAW_DIR),
    "features": FEATURES,
    "selection": {
        "min_benign_per_window": MIN_BENIGN,
        "min_attack_per_window": MIN_ATTACK,
        "max_flows_per_window": MAX_FLOWS,
        "raw_rows": int(raw_rows),
        "duplicates_removed_full": int(duplicate_rows),
        "unique_rows": int(len(seen)),
        "all_minutes": int(len(counts)),
        "all_flows": int(counts["flows"].sum()),
        "all_attack": int(counts["attack"].sum()),
        "all_benign": int(counts["benign"].sum()),
    },
    "selected": {
        "windows": int(len(selected)),
        "flows": int(len(df)),
        "attack": int(df["label_binary"].sum()),
        "benign": int((df["label_binary"] == 0).sum()),
        "subset_duplicate_rows_removed": int(selected_dups),
        "splits": selected.groupby("split").size().to_dict(),
    },
    "files": [str(Path(p)) for p in files],
}
with open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("saved", OUT, "subset duplicate rows removed", selected_dups, flush=True)
