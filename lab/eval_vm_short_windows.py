"""Retrain comparable VM GATs on packet-sliced captures; no live service access."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch_geometric.data import Batch
import live_monitor_multiclass as lm
import vm_multiclass_gnn as vm

OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = vm.LAB / "short_window_v1"
CFG = dict(hidden=32, heads=4, dropout=.3, lr=.003, wd=.0001, epochs=15)


def capture(i, kind, width, offset=0, history_steps=lm.HISTORY_STEPS):
    name = f"new_machine{i}_{kind}" + ("_ext" if i == 8 and kind == "normal" else "")
    ref = pd.read_csv(vm.LAB / f"{name}_predictions.csv")
    suffix = f"_phase{offset}" if offset else ""
    raw = pd.read_csv(CACHE / f"{name}_{width}{suffix}.csv")
    victim, normal, source = [f"192.168.64.{x}" for x in (2*i+1, 2*i+2, 3)]
    d = lm.prepare_flows(raw, victim, source, normal)
    # Each labelled campaign minute contains one event type; include reverse fragments.
    ref = ref[ref.y > 0]
    events = pd.to_datetime(ref.timestamp).dt.floor("min")
    labels = ref.groupby(events).y
    assert labels.nunique().le(1).all()
    involved = (d.src_ip == source) | (d.dst_ip == source)
    d["y"] = d.timestamp.dt.floor("min").map(labels.first()).where(involved, 0)
    assert d.y.notna().all() and set(d.y) == set(ref.y) | {0}
    d["y"] = d.y.astype(int)
    shift = pd.Timedelta(seconds=offset)
    d["start"] = (d.timestamp-shift).dt.floor(f"{width}s")+shift
    # Map one actual slot to one synthetic minute for the existing history code.
    # Thus 15/60 are slot counts, never fractional timestamps rounded to minutes.
    d["age"] = ((d.start - d.start.min()).dt.total_seconds() / width).astype(int)
    d["window_1min"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(d.age, unit="min")
    params = dict(mu=0., sd=1., log_cols=[j for j,c in enumerate(vm.TCOLS)
                  if any(k in c for k in ("count","windows","extra_sum","streak"))])
    # P0-3: offline captures use the same bounded-history rule as online inference.
    # Pass a huge history_steps only in validation code to reproduce the old
    # full-history features for comparison.
    feat = lm.sequential_temporal_features(d, params, max_steps=history_steps)
    assert (feat.loc[feat.age == 0, "ss_prev60_count"] == 0).all()
    for start, sub in feat.groupby("start"):
        yield vm.build_raw_graph(sub, str(start), name), sub[["start","timestamp","age","y"]].assign(name=name,host=i,phase=offset)


def evaluate(meta, probs, width, split, seed, model):
    d = meta.assign(pred=probs.argmax(1))
    counts = d.groupby(["name","start"])
    y = counts.y.max()
    alarm = counts.pred.max() > 0
    row = dict(seconds=width, split=split, seed=seed, model=model, flows=len(d),
               windows=len(y), normal_windows=int((y==0).sum()),
               false_windows=int((alarm & (y==0)).sum()),
               macro_f1=f1_score(d.y,d.pred,labels=range(4),average="macro",zero_division=0))
    for k, label in enumerate(("normal","scan","dos","brute")):
        part = d[d.y == k]
        row[label+"_n"] = len(part)
        row[label+"_recall"] = (part.pred == k).mean()
        if k:
            hit = part[part.pred == k]
            row[label+"_windows"] = part.start.nunique()
            row[label+"_hit_windows"] = hit.start.nunique()
            row[label+"_wait_s"] = (hit.start.min()-part.timestamp.min()).total_seconds()+width
    return row


def run(width):
    raw, meta = zip(*(pair for i in range(4,9) for offset in ([0,7] if i==8 else [0])
                      for kind in ("attack","normal") for pair in capture(i,kind,width,offset)))
    def select(hosts, phase=0):
        return [j for j,d in enumerate(meta) if d.host.iloc[0] in hosts and d.phase.iloc[0]==phase]
    train = select([4,5,6])
    splits = {"val":select([7]), "test":select([8]), "phase7":select([8],7)}
    scaler = vm.TargetNormalScaler([raw[j] for j in train])
    graphs = [scaler.graph(g) for g in raw]
    rows = []
    for variant in ("temporal","static"):
        group = graphs if variant == "temporal" else [g.clone() for g in graphs]
        if variant == "static":
            for g in group:
                g["flow"].x = g["flow"].x[:,:76]
        # Disconnected mini-batches preserve per-window edges.
        order = np.random.RandomState(42).permutation(train)
        batches = [Batch.from_data_list([group[j] for j in order[b:b+6]])
                   for b in range(0,len(train),6)]
        mask = np.ones(sum(len(g["flow"].y) for g in batches),bool)
        predictions = {s:[] for s in splits}
        for seed in vm.SEEDS_DEFAULT:
            model, _ = vm.train_gat(batches,mask,seed,CFG)
            print(width,variant,seed,flush=True)
            for split, ids in splits.items():
                frame = pd.concat([meta[j] for j in ids],ignore_index=True)
                p = vm.predict_gat(model,[group[j] for j in ids])
                predictions[split].append(p)
                rows.append(evaluate(frame,p,width,split,seed,variant))
                if seed == vm.SEEDS_DEFAULT[-1]:
                    rows.append(evaluate(frame,np.mean(predictions[split],0),width,split,"ensemble",variant))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    rows = []
    for width in (60,30,15):
        rows.extend(run(width))
        pd.DataFrame(rows).to_csv(OUT/"vm_short_windows.csv",index=False)
