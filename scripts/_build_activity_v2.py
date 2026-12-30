"""Build activity graphs from raw CICIDS rows with train-only preprocessing."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from _paths import CICIDS2017_CLEAN, CICIDS2017_RAW, REPO_ROOT
sys.path.insert(0, str(REPO_ROOT / "lab"))
from live_monitor_multiclass import TCOLS, history_features

OUT = REPO_ROOT / "results/activity_v2"
SPLIT = OUT.parent / "activity_holdout_split.csv"
W = "window_1min"
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PARTS = {"train": 136, "val": 43, "test": 105}
LOG = [c for c in TCOLS if any(s in c for s in ("count", "windows", "extra_sum", "streak"))]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_raw():
    plan = pd.read_csv(SPLIT, parse_dates=[W]).sort_values(W)
    check(plan[W].is_unique and plan.split.value_counts().to_dict() == PARTS, "split mismatch")
    check(set(plan.dominant_6) == set(CLASSES[1:]), "unexpected classes")
    mapping = pd.read_csv(CICIDS2017_CLEAN / "label_mapping.csv").set_index("raw_label").label7
    cols = json.loads((CICIDS2017_CLEAN / "clean_summary.json").read_text())["features"]
    cols = [c for c in cols if c != "hour"]
    check(len(set(cols)) == len(cols) == 76, "flow schema")
    parts = []
    for path in sorted(CICIDS2017_RAW.glob("*.csv")):
        chunks = []
        for df in pd.read_csv(path, encoding="latin-1", chunksize=50000, low_memory=False):
            df.columns = df.columns.str.strip()
            df = df.dropna(subset=["Flow ID", "Label"]).drop(columns="Fwd Header Length.1", errors="ignore")
            df[W] = pd.to_datetime(df.Timestamp, format="mixed", dayfirst=True).dt.floor("min")
            chunks.append(df.loc[df[W].isin(plan[W])].copy())
        d = pd.concat(chunks).drop_duplicates()
        if d.empty:
            continue
        d["record"] = d.index + 2
        d["file"] = path.name
        d["y"] = (d.Label.str.strip().str.replace("\x96", "-", regex=False)
                  .str.replace("–", "-", regex=False).map(mapping)
                  .replace({"DoS": CLASSES[2], "DDoS": CLASSES[2]})
                  .map(dict(zip(CLASSES, range(5)))).astype("int64"))
        d["time"] = pd.to_datetime(d.Timestamp, format="mixed", dayfirst=True)
        parts.append(d[["file", "record", "Timestamp", "time", W, "y", "Source IP",
                        "Destination IP", "Destination Port", "Protocol"] + cols])
        print(path.name, len(d), flush=True)
    d = pd.concat(parts).sort_values(["time", "file", "record"]).reset_index(drop=True)
    counts = pd.read_csv(CICIDS2017_CLEAN / "windows_1min.csv", parse_dates=[W]).groupby(W).flows.sum()
    check(d.groupby(W).size().equals(counts.loc[plan[W]]), "raw/clean window sizes differ")
    check(d.groupby(W).file.nunique().eq(1).all(), "ambiguous source files")
    plan["file"] = plan[W].map(d.groupby(W).file.first())
    plan["flows"] = plan[W].map(counts)
    # Match the original >5 minute activity boundary and reset at every split transition.
    plan["segment"] = (plan[["file", "dominant_6", "split"]].ne(
        plan[["file", "dominant_6", "split"]].shift()).any(axis=1)
        | plan[W].diff().gt(pd.Timedelta(minutes=5))).cumsum()
    d = d.merge(plan[[W, "segment", "split"]], on=W, validate="many_to_one")
    d = d.rename(columns={"Source IP":"src", "Destination IP":"dst",
                          "Destination Port":"port", "Protocol":"proto"})
    check(not d[["src","dst","port","proto"]].isna().any().any(), "missing topology key")
    d[["port","proto"]] = d[["port","proto"]].astype("int64")
    return plan, d, cols


def temporal(d):
    f = d[["segment", W, "src", "dst", "service"]].copy()
    f["pos"] = np.arange(len(f))
    for prefix, names in [("ss", ["src","service"]), ("ds", ["dst","service"]),
                          ("sd", ["src","dst"]), ("sh", ["src"])]:
        keys = ["segment"] + names
        group = f.groupby([W] + keys, sort=False)
        table = group.size().rename("n").to_frame()
        if prefix == "ds":
            table["unique"] = group.src.nunique()
        hist = history_features(table.reset_index(), keys, prefix,
                                extra_sum_col="unique" if prefix == "ds" else None,
                                with_cv=prefix in ("ss", "ds"))
        f = f.merge(hist, on=[W] + keys, how="left", validate="many_to_one")
    check(np.array_equal(f.pos, np.arange(len(f))), "temporal join reordered rows")
    first = f[W].eq(f.groupby("segment")[W].transform("min"))
    check(f.loc[first, LOG].eq(0).all().all(), "nonempty initial history")
    f[LOG] = np.log1p(f[LOG])
    return f[TCOLS].to_numpy(dtype=np.float64)


def topology(sub):
    n = len(sub)
    hosts, ids = np.unique(np.r_[sub.src.values, sub.dst.values], return_inverse=True)
    services, first, svc = np.unique(sub.service.values, return_index=True, return_inverse=True)
    degree = np.bincount(ids)
    host = np.column_stack([np.log1p(degree), degree])
    service = np.column_stack([np.log1p(sub.port.values[first]), sub.proto.values[first],
                               np.log1p(np.bincount(svc))])
    g = HeteroData()
    g.window = str(sub[W].iat[0])
    g.split = sub.split.iat[0]
    g.host_ips = hosts.tolist()
    g.service_keys = services.tolist()
    g["flow"].y = torch.from_numpy(sub.y.to_numpy(copy=True))
    g["flow", "to", "host"].edge_index = torch.from_numpy(np.stack([np.tile(np.arange(n), 2), ids]))
    g["flow", "to", "service"].edge_index = torch.from_numpy(np.stack([np.arange(n), svc]))
    return g, host, service


def standardize(x, train, key, stats):
    fit = x[train]
    mean = fit.mean(axis=0, dtype=np.float64)
    scale = fit.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.
    stats[key + "_mean"] = mean
    stats[key + "_scale"] = scale
    stats[key + "_n"] = np.array(len(fit))
    out = ((x - mean) / scale).astype("float32")
    check(np.isfinite(out).all(), key + " not finite")
    if key == "temporal":
        np.clip(out, -20, 20, out=out)
    return out


def build(data, cols, perturb=None):
    d = data.drop(columns=cols).copy()
    x = data[cols].to_numpy(dtype=np.float64, copy=True)
    x[~np.isfinite(x)] = np.nan
    train = d.split.eq("train").to_numpy()
    if perturb:
        mask = d.split.eq(perturb).to_numpy()
        x[mask] = x[mask] * 2 + 101
        # Also change the held-out topology, hence degrees, services and histories.
        d.loc[mask, "port"] = 0
        d.loc[mask, "dst"] = "held-out"
    d["service"] = d.port.astype(str) + "|" + d.proto.astype(str)
    missing = {p: dict(zip(cols, np.isnan(x[d.split.eq(p)]).sum(0).tolist())) for p in PARTS}
    med = pd.DataFrame(x[train]).median().to_numpy(copy=True)
    fallback = np.isnan(med)
    med[fallback] = 0
    stats = {"median":med, "fallback":fallback}
    i, j = np.where(np.isnan(x))
    x[i,j] = med[j]
    flow = standardize(x, train, "flow", stats)
    del x
    t = standardize(temporal(d), train, "temporal", stats)
    graphs, matrices = [], {"host":[], "service":[]}
    for _, sub in d.groupby(W, sort=False):
        g, h, s = topology(sub)
        g["flow"].x = torch.from_numpy(flow[sub.index])
        g["flow"].temporal = torch.from_numpy(t[sub.index])
        matrices["host"].append(h)
        matrices["service"].append(s)
        graphs.append(g)
    for key, arrays in matrices.items():
        fit = np.repeat([g.split == "train" for g in graphs], [len(a) for a in arrays])
        values = standardize(np.concatenate(arrays), fit, key, stats)
        offset = 0
        for g, a in zip(graphs, arrays):
            g[key].x = torch.from_numpy(values[offset:offset+len(a)].copy())
            offset += len(a)
    return [ToUndirected()(g) for g in graphs], stats, missing


def digest(arrays):
    h = hashlib.sha256()
    for x in arrays:
        x = np.asarray(x)
        h.update(str((x.shape, x.dtype)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def fingerprints(graphs, stats):
    result = {"stats":digest(stats[k] for k in sorted(stats))}
    for p in PARTS:
        gs = [g for g in graphs if g.split == p]
        result[p + "_features"] = digest(a for g in gs for a in
            [g["flow"].x, g["flow"].temporal, g["host"].x, g["service"].x, g["flow"].y])
        result[p + "_edges"] = digest(e for g in gs for e in g.edge_index_dict.values())
    return result


def save_json(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def generate(plan, d, cols, out=OUT, protocol="original"):
    out.mkdir(parents=True, exist_ok=True)
    print("Building baseline", flush=True)
    graphs, stats, missing = build(d, cols)
    base = fingerprints(graphs, stats)
    tests = {"baseline":base}
    for p in ("val", "test"):
        print("Perturbing", p, flush=True)
        other, fitted, _ = build(d, cols, p)
        changed = fingerprints(other, fitted)
        del other
        for key in base:
            check((base[key] != changed[key]) == key.startswith(p + "_"), "isolation: " + key)
        tests[p] = changed
    tests["passed"] = True
    plan.to_csv(out / "split_manifest.csv", index=False)
    ids = d[[W, "file", "record", "Timestamp", "split", "segment", "y"]].copy()
    ids["flow_index"] = ids.groupby(W).cumcount()
    ids.to_csv(out / "rows.csv.gz", index=False, compression={"method":"gzip","compresslevel":1})
    np.savez(out / "preprocess_stats.npz", **stats)
    torch.save(graphs, out / "graphs.pt")
    save_json(out, "isolation_test.json", tests)
    save_json(out, "fit_scope.json", {
        "classes":CLASSES, "fit":"train", "protocol":protocol, "windows":plan.split.value_counts().to_dict(), "split_sha256":sha(SPLIT),
        "flows":plan.groupby("split").flows.sum().to_dict(),
        "fit_counts":{k:int(v) for k,v in stats.items() if k.endswith("_n")},
        "train_id_sha256":hashlib.sha256(ids.loc[ids.split == "train", ["file","record"]]
                                           .to_csv(index=False).encode()).hexdigest(),
        "columns":{"flow":cols, "temporal":TCOLS, "host":["log1p_degree","degree"],
                   "service":["log1p_port","protocol","log1p_degree"]},
        "log1p_temporal":LOG, "history":"selected only, reset on file/dominant/split change or gap >5 min",
        "missing":missing, "fallback_zero":[c for c,b in zip(cols,stats["fallback"]) if b],
        "raw_sha256":{p.name:sha(p) for p in sorted(CICIDS2017_RAW.glob("*.csv"))},
        "artifacts":{name:sha(out/name) for name in
                     ["split_manifest.csv","rows.csv.gz","preprocess_stats.npz","graphs.pt","isolation_test.json"]}})
    print("Isolation passed", out, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    generate(*read_raw())
