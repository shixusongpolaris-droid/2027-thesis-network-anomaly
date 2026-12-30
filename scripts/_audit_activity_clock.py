"""Check time protocol boundaries and aggregate all three-seed runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
CLOCK = ROOT / "activity_clock"
KEY = "window_1min"
RUNS = {(v, s) for v in ["static","temporal"] for s in [42,2027,3407]}


def report():
    times = pd.read_csv(CLOCK / "time_map.csv", parse_dates=["raw_window",KEY])
    assert times.raw_window.is_unique and times[KEY].is_unique and len(times)==284
    assert (times.raw_window + pd.to_timedelta(times.offset_hours, unit="h")).equals(times[KEY])
    assert times.offset_hours.value_counts().to_dict() == {0:185,12:99}
    assert json.loads((CLOCK / "fixed.json").read_text())["identical"]
    rows = []
    for mode in ["original","activity","global"]:
        path = ROOT / "activity_v2" if mode == "original" else CLOCK / mode
        p = pd.read_csv(path / "split_manifest.csv", parse_dates=[KEY])
        assert set(p[KEY]) == set(times.raw_window if mode == "original" else times[KEY])
        if mode == "global":
            assert p.groupby(KEY).split.nunique().max() == 1
            assert p[KEY].dt.day.map({4:"train",5:"train",6:"val",7:"test"}).equals(p.split)
        if mode != "original":
            for _, part in p.groupby("dominant_6") if mode=="activity" else [(None,p)]:
                a,b,c = [part.loc[part.split==s,KEY] for s in ("train","val","test")]
                assert a.max() < b.min() <= b.max() < c.min()
            assert p.groupby("segment").split.nunique().max() == 1
        assert json.loads((path/"isolation_test.json").read_text())["passed"]
        metrics = json.loads((path/"activity_holdout_metrics.json").read_text())
        n = int(p.loc[p.split=="test","flows"].sum())
        for v, scores in metrics["variants"].items():
            for r in scores:
                rows.append(row(mode, v, r["seed"], r, n))
    for kind in ["paired","common"]:
        scores = json.loads((CLOCK / f"{kind}.json").read_text())
        assert len(scores)==6 and {(r["variant"],r["seed"]) for r in scores}==RUNS
        for r in scores:
            if kind == "paired":
                assert r["max_prob_diff"]==0 and r["flips"]==0
                assert r["before"]==r["after"]
                ref = next(x for x in rows if x["protocol"]=="original" and
                           x["variant"]==r["variant"] and x["seed"]==r["seed"])
                assert ref["accuracy"]==r["after"]["accuracy"]
            else:
                for tag in ("before","after"):
                    rows.append(row("common_"+tag,r["variant"],r["seed"],r[tag],r["n"],r["flips"]))
    df = pd.DataFrame(rows)
    for _,g in df.groupby("protocol"):
        assert len(g)==6 and set(zip(g.variant,g.seed))==RUNS
    df.to_csv(CLOCK/"comparison.csv",index=False)
    print(df.groupby(["protocol","variant"])[["accuracy","macro_present","macro_fixed5"]]
          .agg(["mean","std"]).round(5).to_string())


def row(mode, variant, seed, result, n, flips=None):
    cm = np.asarray(result["confusion"])
    assert cm.sum()==n and np.isclose(cm.trace()/n,result["accuracy"])
    denom = cm.sum(0)+cm.sum(1)
    f = 2*np.diag(cm)/np.maximum(denom,1)
    return dict(protocol=mode,variant=variant,seed=seed,n=n,accuracy=result["accuracy"],
                macro_present=f[cm.sum(1)>0].mean(),macro_fixed5=f.mean(),flips=flips,
                **{f"recall_{i}":cm[i,i]/a if a else None for i,a in enumerate(cm.sum(1))})


if __name__ == "__main__":
    report()
