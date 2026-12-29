"""Paired replay on contiguous held-out minute runs. Reset after every gap."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
import live_monitor_multiclass as lm
import vm_multiclass_gnn as vm

BASE = Path(vm.EXPERIMENTS)
OUT = Path(__file__).resolve().parents[1] / "results"
SEEDS = vm.SEEDS_DEFAULT


def metadata(g):
    n = len(g["flow"].x)
    host = g["flow","to","host"].edge_index.numpy()
    svc = g["flow","to","service"].edge_index.numpy()
    assert np.array_equal(host[0],np.tile(np.arange(n),2))
    assert np.array_equal(svc[0],np.arange(n))
    ip = np.asarray(g.host_ips)
    keys = np.asarray([s.split("|") for s in g.service_keys])[svc[1]]
    return pd.DataFrame(dict(window_1min=pd.Timestamp(g.window),src_ip=ip[host[1,:n]],
                             dst_ip=ip[host[1,n:]],dst_port=keys[:,0],protocol=keys[:,1]))


def replay(graphs,params):
    frames, ages = [], []
    last = None
    for g in graphs:
        now = pd.Timestamp(g.window)
        if last is None or now-last != pd.Timedelta(minutes=1):
            age = 0
        else:
            age += 1
        # Separate entity identities across resets, even when gaps are under 60 min.
        if age == 0:
            prefix = str(now) + "/"
        d = metadata(g)
        for field in ("src_ip","dst_ip"):
            d[field] = prefix + d[field]
        frames.append(d)
        ages.extend([age]*len(d))
        last = now
    _, feat = lm.add_temporal_features(pd.DataFrame(),pd.concat(frames,ignore_index=True),params)
    restart = feat[vm.TCOLS].to_numpy(np.float32)
    cold = np.array([61 if c.endswith("last_gap") else 0 for c in vm.TCOLS],np.float32)
    cold = np.clip((cold-params["mu"])/params["sd"],-20,20)
    ages = np.asarray(ages)
    assert np.allclose(restart[ages==0],cold)
    return ages, restart, np.broadcast_to(cold,restart.shape).copy()


@torch.no_grad()
def infer(gs, inputs):
    predictions = {name:[] for name in inputs}
    for seed in SEEDS:
        for static in (True,False):
            path = (BASE/"six_class_seeds"/f"gat_plain_seed{seed}.pt" if static else
                    BASE/"six_class_temporal_only_gat"/f"gat_seed{seed}.pt")
            model = vm.TemporalHeteroGAT(gs[0].edge_types,out=6)
            model.load_state_dict(torch.load(path,weights_only=True))
            model.eval()
            for name, features in inputs.items():
                if (features is None) != static:
                    continue
                offset, parts = 0, []
                for g in gs:
                    x = dict(g.x_dict)
                    n = len(x["flow"])
                    if not static:
                        t = torch.from_numpy(features[offset:offset+n])
                        x["flow"] = torch.cat([x["flow"],t],1)
                    parts.append(model(x,g.edge_index_dict).softmax(1).numpy())
                    offset += n
                predictions[name].append(np.concatenate(parts))
    return {k:np.stack(v) for k,v in predictions.items()}


def macro(y,p):
    return f1_score(y,p.argmax(-1),labels=range(6),average="macro",zero_division=0)


def main():
    torch.set_num_threads(2)
    wd = BASE/"window_graphs_6class"
    graphs = torch.load(wd/"six_window_graphs.pt",weights_only=False)
    split = pd.read_csv(wd/"window_split_6class.csv").set_index("window_1min").split
    table = pd.read_pickle(BASE/"window_graphs_7class"/"temporal_features.pkl")
    assert list(table.drop(columns="window")) == vm.TCOLS
    stamps = np.repeat([str(g.window) for g in graphs],[len(g["flow"].x) for g in graphs])
    assert np.array_equal(stamps,table.window.astype(str))
    t = table[vm.TCOLS].to_numpy(np.float32,copy=True)
    log = [i for i,c in enumerate(vm.TCOLS) if any(x in c for x in ("count","windows","extra_sum","streak"))]
    t[:,log] = np.log1p(np.maximum(t[:,log],0))
    train = t[split.loc[stamps].values=="train"]
    mu, sd = train.mean(0), train.std(0)
    sd[sd<1e-6] = 1
    params = dict(mu=mu,sd=sd,log_cols=log)
    warm = np.clip((t-mu)/sd,-20,20)
    rows, windows = [], []
    for fold in ("val","test"):
        gs = [g for g in graphs if split[str(g.window)]==fold]
        assert [g.window for g in gs] == sorted(g.window for g in gs)
        y = np.concatenate([g["flow"].y.numpy() for g in gs])
        age, restart, cold = replay(gs,params)
        probs = infer(gs,dict(static=None,warm=warm[split.loc[stamps].values==fold],
                               no_history=cold,restart=restart))
        a,b = probs["static"],probs["restart"]
        probs["fixed_half"] = (a+b)/2
        def ramp(k):
            alpha = np.minimum(age/k,1).astype(np.float32)[:,None]
            return a*(1-alpha)+b*alpha
        if fold == "val":
            search = {k:macro(y,ramp(k).mean(0)) for k in (1,2,3,5,10,15)}
            best = max(search,key=search.get)
            print("validation",search,"chosen",best,flush=True)
            pd.DataFrame(list(search.items()),columns=["minutes","val_macro_f1"]).to_csv(
                OUT/"cicids_restart_selection.csv",index=False)
        probs["adaptive"] = ramp(best)
        offset = 0
        for g in gs:
            ix = slice(offset,offset+len(g["flow"].x))
            windows.append(dict(split=fold,time=g.window,age=age[offset],flows=len(y[ix]),
                **{k:int((p[:,ix].mean(0).argmax(1)!=y[ix]).sum()) for k,p in probs.items()}))
            offset = ix.stop
        for name,p in probs.items():
            for seed,prob in zip([*SEEDS,"ensemble"],[*p,p.mean(0)]):
                pred = prob.argmax(1)
                rows.append(dict(split=fold,method=name,seed=seed,flows=len(y),windows=len(gs),
                    macro_f1=macro(y,prob),accuracy=(pred==y).mean(),
                    first_errors=(pred[age==0]!=y[age==0]).sum(),
                    later_errors=(pred[age>0]!=y[age>0]).sum(),
                    **dict(zip(["normal","scan","dos","brute","web","botnet"],
                        f1_score(y,pred,labels=range(6),average=None,zero_division=0)))))
    pd.DataFrame(rows).to_csv(OUT/"cicids_restart.csv",index=False)
    pd.DataFrame(windows).to_csv(OUT/"cicids_restart_windows.csv",index=False)


if __name__ == "__main__":
    main()
