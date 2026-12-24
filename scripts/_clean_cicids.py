# -*- coding: utf-8 -*-
import os, glob, json
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get(
    "CICIDS2017_RAW",
    os.path.join(REPO_ROOT, "datasets", "raw", "CICIDS2017", "extracted", "TrafficLabelling"),
)
OUT = os.environ.get(
    "CICIDS2017_CLEAN",
    os.path.join(REPO_ROOT, "datasets", "CICIDS2017_clean"),
)
os.makedirs(OUT, exist_ok=True)

LABEL_MAP = {
    "BENIGN": "Normal",
    "PortScan": "Scan",
    "DDoS": "DDoS",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Bot": "Botnet",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Infiltration": "Other",
    "Heartbleed": "Other",
}

summary = []
window1_parts = []
window5_parts = []
all_features = None

for p in sorted(glob.glob(os.path.join(SRC, "*.csv"))):
    name = os.path.basename(p)
    short = name.replace(".pcap_ISCX.csv", "").replace("-WorkingHours", "").replace("-workingHours", "")
    df = pd.read_csv(p, low_memory=False, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]

    # drop the duplicated Fwd Header Length column (identical in checked files)
    if "Fwd Header Length.1" in df.columns:
        df = df.drop(columns=["Fwd Header Length.1"])

    raw_rows = len(df)
    df = df.dropna(subset=["Flow ID", "Label"]).copy()
    valid_rows = len(df)
    dup_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # normalize labels
    df["label_raw"] = (
        df["Label"].astype(str).str.strip()
        .str.replace("\x96", "-", regex=False)
        .str.replace("–", "-", regex=False)
    )
    df["label7"] = df["label_raw"].map(LABEL_MAP)
    unknown = sorted(set(df.loc[df["label7"].isna(), "label_raw"].astype(str)))
    if unknown:
        raise ValueError(f"unmapped labels: {unknown}")
    df["is_attack"] = (df["label7"] != "Normal").astype("int8")
    df["label_binary"] = df["is_attack"]

    # timestamp: parse per file to avoid mixed-format NaT
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True, errors="coerce")
    bad_ts = int(df["Timestamp"].isna().sum())
    if bad_ts:
        raise ValueError(f"{name}: {bad_ts} bad timestamps")
    df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

    # protocol as integer
    df["Protocol"] = pd.to_numeric(df["Protocol"], errors="coerce").fillna(0).astype("int16")

    # inf -> nan; fill only the two known columns with median (then 0)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ("is_attack", "label_binary")]
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    for c in ["Flow Bytes/s", "Flow Packets/s"]:
        if c in df.columns:
            med = df[c].median()
            if pd.isna(med):
                med = 0
            df[c] = df[c].fillna(med)

    # remaining numeric NaNs -> median
    for c in num_cols:
        if df[c].isna().any():
            med = df[c].median()
            df[c] = df[c].fillna(0 if pd.isna(med) else med)

    # time / id columns
    df["date"] = df["Timestamp"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["Timestamp"].dt.hour.astype("int8")
    df["window_1min"] = df["Timestamp"].dt.floor("1min")
    df["window_5min"] = df["Timestamp"].dt.floor("5min")
    df["source_file"] = short
    df["row_id"] = [f"{short}:{i}" for i in range(len(df))]

    # column order: identifiers/labels first
    front = ["row_id", "source_file", "Flow ID", "Source IP", "Source Port", "Destination IP",
             "Destination Port", "Protocol", "Timestamp", "date", "hour",
             "window_1min", "window_5min", "label_raw", "label7", "label_binary", "is_attack"]
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in ("is_attack", "label_binary", "hour")]
    feature_cols = [c for c in feature_cols if c not in front]
    keep = [c for c in front if c in df.columns] + feature_cols
    df = df[keep]
    if all_features is None:
        all_features = feature_cols

    out_path = os.path.join(OUT, f"{short}.csv.gz")
    df.to_csv(out_path, index=False, compression="gzip")

    # window stats
    for freq, bucket, parts in [("1min", "window_1min", window1_parts), ("5min", "window_5min", window5_parts)]:
        g = df.groupby(bucket, observed=True).agg(
            flows=("row_id", "size"),
            attack_flows=("is_attack", "sum"),
            benign_flows=("is_attack", lambda s: int((s == 0).sum())),
            src_hosts=("Source IP", "nunique"),
            dst_hosts=("Destination IP", "nunique"),
            services=("Destination Port", "nunique"),
        ).reset_index()
        g["attack_ratio"] = g["attack_flows"] / g["flows"]
        g["freq"] = freq
        parts.append(g)

    labels = df["label7"].value_counts().to_dict()
    summary.append({
        "file": name,
        "short": short,
        "raw_rows": raw_rows,
        "valid_rows": valid_rows,
        "dropped_dup": dup_rows,
        "clean_rows": len(df),
        "bad_ts": bad_ts,
        "start": str(df["Timestamp"].min()),
        "end": str(df["Timestamp"].max()),
        "labels": labels,
        "features": len(feature_cols),
        "output": out_path,
    })
    print(short, "raw", raw_rows, "valid", valid_rows, "dup", dup_rows, "clean", len(df), "labels", labels)

w1 = pd.concat(window1_parts, ignore_index=True).sort_values("window_1min")
w5 = pd.concat(window5_parts, ignore_index=True).sort_values("window_5min")
w1.to_csv(os.path.join(OUT, "windows_1min.csv"), index=False)
w5.to_csv(os.path.join(OUT, "windows_5min.csv"), index=False)

# label mapping document
pd.DataFrame(
    [{"raw_label": k, "label7": v} for k, v in LABEL_MAP.items()]
).to_csv(os.path.join(OUT, "label_mapping.csv"), index=False)

meta = {
    "source": SRC,
    "output": OUT,
    "total_raw": sum(x["raw_rows"] for x in summary),
    "total_valid": sum(x["valid_rows"] for x in summary),
    "total_dup": sum(x["dropped_dup"] for x in summary),
    "total_clean": sum(x["clean_rows"] for x in summary),
    "files": summary,
    "features": all_features,
    "label_map": LABEL_MAP,
    "window_counts": {"1min": int(len(w1)), "5min": int(len(w5))},
}
with open(os.path.join(OUT, "clean_summary.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)

with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
    f.write("# CICIDS2017 清洗版\n\n")
    f.write("由 `GeneratedLabelledFlows` 8 个 CSV 清洗生成。\n\n")
    f.write("## 文件\n\n")
    f.write("- `*_clean.csv.gz`：逐文件清洗后的 flow（按 Timestamp 排序）\n")
    f.write("- `windows_1min.csv` / `windows_5min.csv`：窗口统计\n")
    f.write("- `label_mapping.csv`：原始标签到 7 类的映射\n")
    f.write("- `clean_summary.json`：行数、标签、特征列表\n\n")
    f.write("## 清洗规则\n\n")
    f.write("1. 删除 `Flow ID`/`Label` 空行（WebAttacks 的 288,602 行）。\n")
    f.write("2. 删除完全重复行。\n")
    f.write("3. 标签 `\\x96`/`–` 统一为 `-`，映射为 Normal/Scan/DoS/DDoS/BruteForce/WebAttack/Botnet/Other。\n")
    f.write("4. `Timestamp` 逐文件 `format=\"mixed\"` 解析，断言无 NaT。\n")
    f.write("5. `Flow Bytes/s`、`Flow Packets/s` 的 inf/NaN 用中位数填充。\n")
    f.write("6. 删除重复的 `Fwd Header Length.1`。\n")
    f.write("7. `Protocol` 转 int16。\n")
    f.write("8. 按 Timestamp 排序。\n\n")
    f.write("## 注意\n\n")
    f.write("- `Flow ID` 是双向五元组，不唯一；不要用它当主键或去重键。\n")
    f.write("- 标签落点是 flow，不是 host。\n")

print("saved", OUT)
print("total clean", sum(x["clean_rows"] for x in summary))
print("window counts", len(w1), len(w5))
