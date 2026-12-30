"""Export the first N minutes of a live15 snapshot, with timing and packet checks."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(data, minutes):
    earliest = data["windows"][0]["start"]
    long = [r for r in data["baseline"] if r["start"]>=earliest][:minutes]
    assert long, "no aligned complete minute"
    short = [r for r in data["windows"] if r["start"]>=long[0]["start"]][:minutes*4]
    assert minutes > 0 and len(short)==4*minutes and len(long)==minutes, "insufficient data"
    by_start = {r["start"]:r for r in short}
    assert len(by_start)==len(short)
    for a,b in zip(short,short[1:]):
        assert b["start"]-a["start"]==15
    for row in long:
        parts = [by_start[row["start"]+i*15] for i in range(4)]
        assert sum(p["packets"] for p in parts)==row["packets"],row["window"]
    for row in short+long:
        assert sum(row["pred_counts"].values())==row["n_flows"]
    intervals = [b["published"]-a["published"] for a,b in zip(short,short[1:])]
    delays = [r["delay"] for r in short]
    for name,x in (("interval",intervals),("delay",delays)):
        print(name,"mean/p95/max",*(round(v,3) for v in (sum(x)/len(x),sorted(x)[math.ceil(len(x)*.95)-1],max(x))))
    print("totals", {k:sum(r[k] for r in short) for k in ["packets","n_flows","late","alert"]})
    return short,long


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--minutes",type=int,default=5)
    parser.add_argument("--csv",type=Path)
    args=parser.parse_args()
    data=json.loads((ROOT/"web/data/live15.json").read_text())
    groups=check(data,args.minutes)
    if args.csv:
        with args.csv.open("x",newline="") as f:
            columns=["window","start","published","delay","infer_ms","packets","late","n_flows","pred_type","alert"]
            writer=csv.writer(f)
            writer.writerow(["seconds",*columns])
            for width,group in zip([15,60],groups):
                for row in group:
                    writer.writerow([width,*[row[c] for c in columns]])
