"""Resolve dayparts for selected CICIDS2017 windows only. Preserve raw times."""
import json
import argparse

import pandas as pd
import torch

from _build_activity_v2 import (OUT, W, build, check, fingerprints, generate,
                                read_raw, save_json, sha, SPLIT)

ROOT = OUT.parent / "activity_clock"
SOURCE = "https://www.unb.ca/cic/datasets/ids-2017.html"


def correct(plan):
    # Restrict to the windows independently matched to the published sessions.
    rules = [
        ("Tuesday-", "02:09", "03:11", 12, "Tuesday afternoon SSH"),
        ("Tuesday-", "09:19", "10:20", 0, "Tuesday morning FTP"),
        ("Wednesday-", "09:48", "11:19", 0, "Wednesday morning DoS"),
        ("Thursday-WorkingHours-Morning-", "09:22", "10:35", 0, "Thursday morning Web"),
        ("Friday-WorkingHours-Afternoon-PortScan", "01:55", "03:23", 12, "Friday afternoon scan"),
        ("Friday-WorkingHours-Afternoon-DDos", "03:56", "04:16", 12, "Friday afternoon DDoS"),
    ]
    plan = plan.copy()
    plan["raw_window"] = plan[W]
    plan["original_split"] = plan.split
    clock = plan[W].dt.strftime("%H:%M")
    for prefix, lo, hi, shift, evidence in rules:
        mask = plan.file.str.startswith(prefix) & clock.between(lo, hi)
        plan.loc[mask, "offset_hours"] = shift
        plan.loc[mask, "evidence"] = evidence
    check(plan.evidence.notna().all(), "unresolved time, refuse to infer")
    plan["offset_hours"] = plan.offset_hours.astype(int)
    plan["confidence"] = "schedule-supported, not packet-verified"
    plan[W] += pd.to_timedelta(plan.offset_hours, unit="h")
    check(plan[W].is_unique, "time collision")
    return plan


def repartition(plan, mode):
    p = plan.sort_values(W).reset_index(drop=True)
    if mode == "activity":
        for _, g in p.groupby("dominant_6"):
            blocks = [b.index for _, b in g.groupby(g[W].diff().gt(pd.Timedelta(minutes=5)).cumsum())]
            check(len(blocks) >= 2, "single episode")
            p.loc[g.index, "split"] = "train"
            val = blocks[-2] if len(blocks)>2 else blocks[0][max(1,int(.85*len(blocks[0]))):]
            p.loc[val, "split"] = "val"
            p.loc[blocks[-1], "split"] = "test"
        parts = [g for _,g in p.groupby("dominant_6")]
    elif mode == "global":
        p["split"] = p[W].dt.day.map({4:"train",5:"train",6:"val",7:"test"})
        parts = [p]
    else:
        raise ValueError(mode)
    for g in parts:
        tr, va, te = [g.loc[g.split == k,W] for k in ("train","val","test")]
        check(tr.max() < va.min() <= va.max() < te.min(), "non-forward split")
    keys = ["file","dominant_6","split"]
    p["segment"] = (p[keys].ne(p[keys].shift()).any(axis=1)
                    | p[W].diff().gt(pd.Timedelta(minutes=5))).cumsum()
    return p


def remap(d, p, reorder):
    out = d.copy()
    lookup = p.set_index("raw_window")
    for key in ("split","segment"):
        out[key] = out[W].map(lookup[key])
    out["time"] += pd.to_timedelta(out[W].map(lookup.offset_hours), unit="h")
    out[W] = out[W].map(lookup[W])
    check(out.time.dt.floor("min").equals(out[W]), "unmapped record")
    if reorder:
        out = out.sort_values("time", kind="stable").reset_index(drop=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["fixed","activity","global"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    ROOT.mkdir(exist_ok=True)
    raw, d, cols = read_raw()
    p = correct(raw)
    p.to_csv(ROOT / "time_map.csv", index=False)
    if args.only in (None, "fixed"):
        # Preserve order for paired inference and for identical numerical reductions.
        fixed = remap(d, p, False)
        graphs, stats, _ = build(fixed, cols)
        fp = fingerprints(graphs, stats)
        old = json.loads((OUT / "isolation_test.json").read_text())["baseline"]
        check([g.window for g in graphs] == p[W].astype(str).tolist(), "alignment")
        torch.save(graphs, ROOT / "fixed.pt")
        save_json(ROOT, "fixed.json", dict(source=SOURCE, split_sha256=sha(SPLIT),
                  fixed_sha256=sha(ROOT/"fixed.pt"), original=old, corrected=fp,
                  identical=fp==old, shifted=int(p.offset_hours.gt(0).sum()),
                  shifted_rows=int(p.loc[p.offset_hours.gt(0),"flows"].sum())))
        print("identical inputs", fp==old, flush=True)
        del graphs, fixed
    for mode in ("activity","global"):
        if args.only not in (None, mode):
            continue
        plan = repartition(p, mode)
        print(mode, plan.split.value_counts(), flush=True)
        generate(plan, remap(d, plan, True), cols, ROOT / mode, mode)


if __name__ == "__main__":
    main()
