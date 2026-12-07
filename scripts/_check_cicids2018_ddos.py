# -*- coding: utf-8 -*-
import os, json
import numpy as np
import pandas as pd

P = r"D:\工作区\datasets\CICIDS2018\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
OUT = r"D:\工作区\datasets\experiments\cicids2018_validation"
os.makedirs(OUT, exist_ok=True)

COLS = ["Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Timestamp", "Label",
        "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "TotLen Fwd Pkts", "TotLen Bwd Pkts"]

print("reading ...", flush=True)
df = pd.read_csv(P, usecols=COLS, low_memory=False)
print("rows", len(df), flush=True)
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
df["Label"] = df["Label"].astype(str).str.strip()
print("bad ts", int(df["Timestamp"].isna().sum()), flush=True)
print(df["Label"].value_counts().to_string(), flush=True)

atk = df[df["Label"].str.contains("DDoS", case=False, na=False)].copy()
print("DDoS rows", len(atk), "src", atk["Src IP"].nunique(), "dst", atk["Dst IP"].nunique(), flush=True)

res = {"file": P, "rows": int(len(df)), "labels": df["Label"].value_counts().to_dict(),
       "ddos_rows": int(len(atk)), "ddos_src_unique": int(atk["Src IP"].nunique()),
       "ddos_dst_unique": int(atk["Dst IP"].nunique()),
       "ddos_time_min": str(atk["Timestamp"].min()), "ddos_time_max": str(atk["Timestamp"].max())}

# per-label source diversity
by_label = []
for lab, sub in atk.groupby("Label"):
    by_label.append({"label": lab, "rows": int(len(sub)),
                     "src_unique": int(sub["Src IP"].nunique()),
                     "dst_unique": int(sub["Dst IP"].nunique()),
                     "src_top": sub["Src IP"].value_counts().head(12).to_dict(),
                     "dst_top": sub["Dst IP"].value_counts().head(5).to_dict(),
                     "start": str(sub["Timestamp"].min()), "end": str(sub["Timestamp"].max())})
res["by_label"] = by_label
print(json.dumps(by_label, ensure_ascii=False, indent=1), flush=True)

# per-minute source diversity
atk["minute"] = atk["Timestamp"].dt.floor("1min")
win = atk.groupby(["minute", "Label"]).agg(
    flows=("Src IP", "size"),
    src_unique=("Src IP", "nunique"),
    dst_unique=("Dst IP", "nunique"),
    dports=("Dst Port", "nunique"),
).reset_index()
win.to_csv(os.path.join(OUT, "ddos_windows_1min.csv"), index=False)
res["windows"] = int(len(win))
res["windows_src_unique_min"] = int(win["src_unique"].min()) if len(win) else 0
res["windows_src_unique_median"] = float(win["src_unique"].median()) if len(win) else 0
res["windows_src_unique_max"] = int(win["src_unique"].max()) if len(win) else 0

# source -> destinations / destination -> sources
src_dst = atk.groupby("Src IP").agg(flows=("Dst IP", "size"), dst_unique=("Dst IP", "nunique")).sort_values("flows", ascending=False)
dst_src = atk.groupby("Dst IP").agg(flows=("Src IP", "size"), src_unique=("Src IP", "nunique")).sort_values("flows", ascending=False)
src_dst.to_csv(os.path.join(OUT, "ddos_src_ip_summary.csv"))
dst_src.to_csv(os.path.join(OUT, "ddos_dst_ip_summary.csv"))

# CICIDS2017 reference
res["cicids2017_reference"] = {
    "DoS_src_unique": 1,
    "DDoS_src_unique_in_flow_csv": 1,
    "note": "GeneratedLabelledFlows 里 DoS/DDoS 都基本只有一个攻击源 IP"
}

with open(os.path.join(OUT, "cicids2018_ddos_diversity.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

print(json.dumps(res, ensure_ascii=False, indent=1))
print("saved", OUT)
