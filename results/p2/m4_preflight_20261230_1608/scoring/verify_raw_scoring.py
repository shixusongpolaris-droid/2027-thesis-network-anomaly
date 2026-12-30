"""Independent reconstruction of the M3/M4 scoring denominators from raw CSV rows.

Does NOT import 114B scripts and does NOT use prepared graph pickles.
Conditional on:
  * configs/p2/m3_folds.csv (frozen fold/window table),
  * the documented minutes-start clock interpretation (12h correction for
    timestamps earlier than a session's first target window; flow
    availability = start + max(0, floor((duration-1)/60s)) minutes, floored
    to the minute), and
  * datasets/CICIDS2017_clean/label_mapping.csv.
Reads raw TrafficLabelling CSVs, the OOF manifest and duplicate-group table.

Outputs (in this directory):
  raw_old_rows.parquet          raw-derived OOF row keys/metadata (704,192)
  extended_verification.json    all counts / checks for the extended denominator
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RAW = PROJECT / "datasets/raw/CICIDS2017/extracted/TrafficLabelling"
FOLDS = PROJECT / "configs/p2/m3_folds.csv"
LABELMAP = PROJECT / "datasets/CICIDS2017_clean/label_mapping.csv"
OOF_MANIFEST = PROJECT / "results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz"
DUPS = PROJECT / "results/p2/raw_labels_20261230_1058/duplicate_groups.csv"
SPLIT_EPOCHS = PROJECT / "results/p2/m2_strict_v2_20261230_1337/strict_split_epochs.csv"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
USECOLS = lambda c: c.strip() in {
    "Source IP", "Destination IP", "Destination Port", "Protocol",
    "Timestamp", "Flow Duration", "Label",
}

folds = pd.read_csv(FOLDS, parse_dates=["window_start"])
session_file = (
    pd.read_csv(SPLIT_EPOCHS, usecols=["session", "file"])
    .drop_duplicates("session")
    .set_index("session")["file"]
    .to_dict()
)
labelmap = (
    pd.read_csv(LABELMAP)
    .set_index("raw_label")["label7"]
    .replace({"DDoS": "DoS/DDoS", "DoS": "DoS/DDoS"})
)
dups = pd.read_csv(DUPS)
noncanon = dups.loc[~dups.canonical, ["session", "record"]]
manifest = pd.read_csv(
    OOF_MANIFEST,
    usecols=["session", "record", "fold", "y", "activity", "capture_batch",
             "avail_window", "window_key", "oof_order"],
)
manifest["avail_window"] = pd.to_datetime(manifest["avail_window"])

old_keys = set(zip(manifest.session, manifest.record))
noncanon_keys = set(zip(noncanon.session, noncanon.record))

rows = []
out_of_scope = []
dup_hits = []
old_frames = []
old_join = []


def norm_label(s: pd.Series) -> pd.Series:
    return s.str.strip().str.replace("\x96", "-", regex=False)


for ses in folds.session.unique():
    file = session_file[ses]
    z = folds[folds.session == ses].sort_values("window_start").set_index("window_start")
    assert z.index.is_monotonic_increasing and z.index.is_unique
    raw = pd.read_csv(RAW / file, encoding="latin1", low_memory=False, usecols=USECOLS)
    raw.columns = raw.columns.str.strip()
    raw["rec"] = raw.index + 2  # 1-based CSV line number incl. header
    n_raw = len(raw)
    raw = raw[raw.Timestamp.notna()].copy()
    t = pd.to_datetime(raw.Timestamp, format="%d/%m/%Y %H:%M")
    # documented minutes-start clock assumption (session-local 12h correction)
    b = t.where(t >= z.index.min(), t + pd.Timedelta(hours=12))
    dur = pd.to_numeric(raw["Flow Duration"], errors="coerce").fillna(0).clip(lower=0)
    end = b + pd.to_timedelta(((dur - 1) // 60_000_000).clip(lower=0), unit="min")
    seg = z.fold.ne(z.fold.shift()).cumsum()
    valid = b.map(seg).eq(end.map(seg))  # NaN never equals NaN -> outside fold grid
    lab = norm_label(raw["Label"])
    y = lab.map(labelmap).map({k: i for i, k in enumerate(CLASSES)}).fillna(-1).astype(int)
    fold_end = end.map(z.fold)

    key = list(zip([ses] * len(raw), raw.rec.to_numpy()))
    is_old = np.fromiter((k in old_keys for k in key), bool, len(key))
    is_noncanon = np.fromiter((k in noncanon_keys for k in key), bool, len(key))

    v = valid.to_numpy()
    yy = y.to_numpy()
    oos = v & (yy < 0)
    dup_in_valid = v & is_noncanon
    avail = v & (yy >= 0) & ~is_noncanon
    old_in_avail = avail & is_old
    extra = avail & ~is_old

    # out-of-scope label detail
    if oos.any():
        g = raw.loc[oos, ["rec", "Label"]].copy()
        g["session"] = ses
        g["fold"] = fold_end[oos].to_numpy()
        g["raw_label"] = norm_label(g["Label"])
        out_of_scope.append(g[["session", "fold", "rec", "raw_label"]].rename(columns={"rec": "record"}))
    if dup_in_valid.any():
        g = raw.loc[dup_in_valid, ["rec"]].assign(
            session=ses, y=yy[dup_in_valid], fold=fold_end[dup_in_valid].to_numpy())
        dup_hits.append(g)

    # old rows: raw-derived keys, then join to manifest for consistency checks
    frame = pd.DataFrame({
        "session": ses,
        "record": raw.rec.to_numpy()[old_in_avail],
        "fold_raw": fold_end.to_numpy()[old_in_avail],
        "y_raw": yy[old_in_avail],
        "raw_label": lab.to_numpy()[old_in_avail],
        "avail_window_raw": end.to_numpy()[old_in_avail],
        "src": raw["Source IP"].str.strip().to_numpy()[old_in_avail],
        "dst": raw["Destination IP"].str.strip().to_numpy()[old_in_avail],
        "port": pd.to_numeric(raw["Destination Port"], errors="coerce").to_numpy()[old_in_avail],
        "proto": pd.to_numeric(raw["Protocol"], errors="coerce").to_numpy()[old_in_avail],
    })
    old_frames.append(frame)

    rows.append(dict(
        session=ses, file=file, raw_rows=n_raw, rows_with_timestamp=int(len(raw)),
        valid_context=int(v.sum()),
        out_of_scope_label=int(oos.sum()),
        duplicate_copies_in_valid=int(dup_in_valid.sum()),
        available_five_class_flows=int(avail.sum()),
        original_oof=int(old_in_avail.sum()),
        additional_flows=int(extra.sum()),
        old_rows_not_available=int((is_old & ~avail).sum()),
        noncanonical_total=int(is_noncanon.sum()),
        noncanonical_rows_total=int((is_noncanon & raw.Timestamp.notna().to_numpy()).sum()),
        valid_by_fold={"fold_a": int((v & (fold_end == "fold_a").to_numpy()).sum()),
                       "fold_b": int((v & (fold_end == "fold_b").to_numpy()).sum())},
        available_by_fold={"fold_a": int((avail & (fold_end == "fold_a").to_numpy()).sum()),
                           "fold_b": int((avail & (fold_end == "fold_b").to_numpy()).sum())},
        original_by_fold={"fold_a": int((old_in_avail & (fold_end == "fold_a").to_numpy()).sum()),
                          "fold_b": int((old_in_avail & (fold_end == "fold_b").to_numpy()).sum())},
        additional_by_fold={"fold_a": int((extra & (fold_end == "fold_a").to_numpy()).sum()),
                            "fold_b": int((extra & (fold_end == "fold_b").to_numpy()).sum())},
        available_by_class={CLASSES[i]: int((avail & (yy == i)).sum()) for i in range(5)},
        original_by_class={CLASSES[i]: int((old_in_avail & (yy == i)).sum()) for i in range(5)},
        additional_by_class={CLASSES[i]: int((extra & (yy == i)).sum()) for i in range(5)},
        available_by_fold_class={f: {CLASSES[i]: int((avail & (fold_end == f).to_numpy() & (yy == i)).sum()) for i in range(5)} for f in ["fold_a", "fold_b"]},
        original_by_fold_class={f: {CLASSES[i]: int((old_in_avail & (fold_end == f).to_numpy() & (yy == i)).sum()) for i in range(5)} for f in ["fold_a", "fold_b"]},
        additional_by_fold_class={f: {CLASSES[i]: int((extra & (fold_end == f).to_numpy() & (yy == i)).sum()) for i in range(5)} for f in ["fold_a", "fold_b"]},
    ))
    print(ses, len(raw), int(v.sum()), int(avail.sum()), int(old_in_avail.sum()),
          int(extra.sum()), flush=True)

old = pd.concat(old_frames, ignore_index=True)
# join manifest for consistency checks (1:1 on session+record)
j = old.merge(
    manifest[["session", "record", "fold", "y", "activity", "capture_batch", "avail_window"]],
    on=["session", "record"], how="outer", validate="1:1", indicator=True,
)
fold_mismatch = int((j.fold != j.fold_raw).sum())
y_mismatch = int((j.y != j.y_raw).sum())
aw_mismatch = int((j.avail_window != j.avail_window_raw).sum())
activity_mismatch = int((j.activity.astype(str) != j.raw_label.astype(str)).sum())
old_not_manifest = int((j._merge == "left_only").sum())
manifest_not_old = int((j._merge == "right_only").sum())

raw_old = old.copy()
raw_old["avail_window"] = old.avail_window_raw
raw_old = raw_old.drop(columns=["avail_window_raw"])
# bring manifest columns (activity/capture_batch/window_key/oof_order) for downstream
raw_old = raw_old.merge(
    manifest[["session", "record", "activity", "capture_batch", "window_key", "oof_order"]],
    on=["session", "record"], how="left", validate="1:1",
)
raw_old.to_parquet(OUT / "raw_old_rows.parquet", index=False)

ext = pd.DataFrame(rows)
summary = {
    "definition": (
        "Available five-class flows = raw CSV rows from the five files in "
        "configs/p2/m3_folds.csv that (a) have a non-null Timestamp, (b) fall in "
        "a target window of the frozen 1,481-minute grid and their floored "
        "availability minute (start + floor(max(0,duration-1)/60s)) stays in "
        "the same contiguous fold segment (context rows), (c) map to one of the "
        "five classes Normal/Scan/DoS-DDoS/BruteForce/WebAttack, and (d) are not "
        "non-canonical duplicate copies per "
        "results/p2/raw_labels_20261230_1058/duplicate_groups.csv. "
        "The original 704,192 OOF rows are the subset in prepared/oof_manifest.csv.gz."
    ),
    "totals": {
        "valid_context_records": int(ext.valid_context.sum()),
        "out_of_scope_labels": int(ext.out_of_scope_label.sum()),
        "duplicate_copies_in_valid": int(ext.duplicate_copies_in_valid.sum()),
        "available_five_class_flows": int(ext.available_five_class_flows.sum()),
        "original_oof": int(ext.original_oof.sum()),
        "additional_flows": int(ext.additional_flows.sum()),
        "old_rows_not_available": int(ext.old_rows_not_available.sum()),
    },
    "classes": {
        "original": {c: int(ext[f"original_by_class"].apply(lambda x: x[c]).sum()) for c in CLASSES},
        "additional": {c: int(ext[f"additional_by_class"].apply(lambda x: x[c]).sum()) for c in CLASSES},
        "available": {c: int(ext[f"available_by_class"].apply(lambda x: x[c]).sum()) for c in CLASSES},
    },
    "folds": {
        "original": {f: int(ext[f"original_by_fold"].apply(lambda x: x[f]).sum()) for f in ["fold_a", "fold_b"]},
        "additional": {f: int(ext[f"additional_by_fold"].apply(lambda x: x[f]).sum()) for f in ["fold_a", "fold_b"]},
        "available": {f: int(ext[f"available_by_fold"].apply(lambda x: x[f]).sum()) for f in ["fold_a", "fold_b"]},
    },
    "fold_x_class": {
        "original": {f: {c: int(ext[f"original_by_fold_class"].apply(lambda x: x[f][c]).sum()) for c in CLASSES} for f in ["fold_a", "fold_b"]},
        "additional": {f: {c: int(ext[f"additional_by_fold_class"].apply(lambda x: x[f][c]).sum()) for c in CLASSES} for f in ["fold_a", "fold_b"]},
        "available": {f: {c: int(ext[f"available_by_fold_class"].apply(lambda x: x[f][c]).sum()) for c in CLASSES} for f in ["fold_a", "fold_b"]},
    },
    "per_session": rows,
    "out_of_scope_detail": (
        pd.concat(out_of_scope, ignore_index=True).groupby(["session", "fold", "raw_label"])
        .size().reset_index(name="n").to_dict(orient="records") if out_of_scope else []
    ),
    "duplicate_detail": (
        pd.concat(dup_hits, ignore_index=True).groupby(["session", "fold", "y"])
        .size().reset_index(name="n").to_dict(orient="records") if dup_hits else []
    ),
    "duplicate_table": {
        "rows": int(len(dups)),
        "groups": int(dups.exact_dup_group.nunique()),
        "noncanonical": int((~dups.canonical).sum()),
        "label_conflicts": int(dups.label_conflict.sum()),
    },
    "manifest_consistency": {
        "manifest_rows": int(len(manifest)),
        "manifest_unique_keys": int(len(manifest.drop_duplicates(["session", "record"]))),
        "raw_old_rows": int(len(old)),
        "joined_rows": int(len(j)),
        "old_not_in_manifest": old_not_manifest,
        "manifest_not_in_raw_old": manifest_not_old,
        "fold_mismatch": fold_mismatch,
        "y_mismatch": y_mismatch,
        "avail_window_mismatch": aw_mismatch,
        "activity_mismatch": activity_mismatch,
        "manifest_by_fold": manifest.fold.value_counts().to_dict(),
        "manifest_by_class": {CLASSES[i]: int((manifest.y == i).sum()) for i in range(5)},
    },
    "bf_activity_in_oof": (
        manifest[manifest.y == 3].groupby(["fold", "activity"]).size().reset_index(name="n")
        .to_dict(orient="records")
    ),
    "checks_against_114B": {},
}
# compare to 114B full.txt / report figures (typed here, verified against files separately)
exp_classes = {
    "original": {"Normal": 347698, "Scan": 36269, "DoS/DDoS": 304275, "BruteForce": 13833, "WebAttack": 2117},
    "additional": {"Normal": 917125, "Scan": 122661, "DoS/DDoS": 76412, "BruteForce": 2, "WebAttack": 63},
    "available": {"Normal": 1264823, "Scan": 158930, "DoS/DDoS": 380687, "BruteForce": 13835, "WebAttack": 2180},
}
checks = {
    "available_1_820_455": summary["totals"]["available_five_class_flows"] == 1820455,
    "original_704_192": summary["totals"]["original_oof"] == 704192,
    "additional_1_116_263": summary["totals"]["additional_flows"] == 1116263,
    "valid_context_1_820_491": summary["totals"]["valid_context_records"] == 1820491,
    "duplicate_copies_25": summary["totals"]["duplicate_copies_in_valid"] == 25,
    "out_of_scope_11": summary["totals"]["out_of_scope_labels"] == 11,
    "classes_match_114B": summary["classes"] == exp_classes,
    "folds_original_match_manifest": summary["folds"]["original"] == {"fold_a": 227699, "fold_b": 476493},
    "key_identity_no_old_lost": summary["totals"]["old_rows_not_available"] == 0,
    "raw_matches_manifest_fold_y_avail_activity": (
        fold_mismatch == 0 and y_mismatch == 0 and aw_mismatch == 0
        and activity_mismatch == 0 and old_not_manifest == 0 and manifest_not_old == 0),
}
summary["checks_against_114B"] = checks
summary["all_passed"] = all(checks.values())
with open(OUT / "extended_verification.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps({k: summary[k] for k in ["totals", "classes", "folds", "checks_against_114B", "all_passed"]}, indent=2))
print("manifest_consistency:", json.dumps(summary["manifest_consistency"], default=str))
