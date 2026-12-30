"""Read-only subscriber to published 60s captures. No remote or alert writes."""
import argparse
import fcntl
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from eval_vm_short_windows import Batch, CFG, capture, lm, np, pd, torch, vm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web/data"
WORK = Path("/tmp/victim8_realtime/work")
MODEL = vm.LAB / "shadow15_v1.pt"
OUTPUT = DATA / "shadow15.json"


def train():
    raw = [g for i in (4,5,6) for kind in ("attack","normal")
           for g,_ in capture(i,kind,15)]
    scaler = vm.TargetNormalScaler(raw)
    order = np.random.RandomState(42).permutation(len(raw))
    batches = [Batch.from_data_list([scaler.graph(raw[j]) for j in order[b:b+6]])
               for b in range(0,len(raw),6)]
    mask = np.ones(sum(len(g["flow"].y) for g in batches),bool)
    saved = dict(stats={k:tuple(torch.from_numpy(a) for a in v) for k,v in scaler.stats.items()},
                 edges=batches[0].edge_types, weights=[], config=CFG, seeds=vm.SEEDS_DEFAULT,
                 history_protocol=lm.HISTORY_PROTOCOL, history_steps=lm.HISTORY_STEPS)
    for seed in vm.SEEDS_DEFAULT:
        model,_ = vm.train_gat(batches,mask,seed,CFG)
        saved["weights"].append(model.state_dict())
        print("trained",seed,flush=True)
    temp = MODEL.with_suffix(".tmp")
    torch.save(saved,temp)
    temp.replace(MODEL)


def load():
    saved = torch.load(MODEL,weights_only=True,map_location="cpu")
    scaler = vm.TargetNormalScaler.__new__(vm.TargetNormalScaler)
    scaler.stats = {k:tuple(a.numpy() for a in v) for k,v in saved["stats"].items()}
    scaler.clip = 8.
    models = []
    for weights in saved["weights"]:
        model = vm.TemporalHeteroGAT(saved["edges"])
        model.load_state_dict(weights)
        models.append(model.eval())
    return scaler,models


def process(pair, bundle, history):
    scaler, models = bundle
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp)/"flows.csv"
        args = [ROOT/".venv-lab/bin/python","-B",ROOT/"lab/shadow15_extract.py",
                *pair,csv]
        result = subprocess.run(args,timeout=120,capture_output=True,text=True,
                                env=dict(os.environ,TZ="Asia/Shanghai"),check=True)
        start,end = json.loads(result.stdout.splitlines()[-1])
        if not 0 < end-start <= 120:
            raise ValueError("capture gap")
        raw = pd.read_csv(csv) if csv.stat().st_size else pd.DataFrame()
    d = lm.prepare_flows(raw,"192.168.64.17","192.168.64.3","192.168.64.18")
    if not d.empty:
        d["slot"] = (d.timestamp.dt.tz_localize("Asia/Shanghai").astype("datetime64[ns, Asia/Shanghai]").astype("int64")//15000000000)*15
        d = d[(d.slot>=start)&(d.slot<end)].copy()
    rows = []
    if not d.empty:
        d["window_1min"] = pd.to_datetime((d.slot//15)*60,unit="s")
        d["y"] = 0
        params = dict(mu=0.,sd=1.,log_cols=[j for j,c in enumerate(vm.TCOLS)
                      if any(k in c for k in ("count","windows","extra_sum","streak"))])
        # P0-3: use the shared bounded-history entry point (60 previous 15s steps).
        history, feat = lm.add_temporal_features_bounded(history,d,params)
        for slot,sub in feat.groupby("slot"):
            graph = scaler.graph(vm.build_raw_graph(sub,str(slot),"shadow"))
            pred = np.mean([vm.predict_gat(m,[graph]) for m in models],0).argmax(1)
            counts = dict(zip(vm.CLASSES,np.bincount(pred,minlength=4).tolist()))
            rows.append(dict(start=int(slot),counts=counts,n=len(pred)))
    present = {r["start"]:r for r in rows}
    return history,[present.get(t,dict(start=t,n=0,counts={})) for t in range(start,end,15)]


def publish(payload):
    path = OUTPUT.with_suffix(".tmp")
    path.write_text(json.dumps(payload,allow_nan=False))
    path.replace(OUTPUT)


def watch(bundle):
    session, last, history, rows = None,None,pd.DataFrame(),[]
    while True:
        try:
            state = json.loads((DATA/"realtime_state.json").read_text())
            if state["status"]!="running" or len(state["windows"])<2:
                publish(dict(status="waiting"))
                last = None
                history,rows = pd.DataFrame(),[]
            else:
                windows = state["windows"]
                if session != state["started_at"] or (last is not None and last < windows[-1]["i"]-3):
                    session, last, history, rows = state["started_at"],None,pd.DataFrame(),[]
                recent = windows[-4:]
                for prev,cur in zip(recent,recent[1:]):
                    if last is not None and cur["i"]<=last:
                        continue
                    tick = time.monotonic()
                    pair = [WORK/f"cap_{w['i']:04d}.pcap" for w in (prev,cur)]
                    if any(p.name!=w["pcap"] for p,w in zip(pair,(prev,cur))):
                        raise ValueError("capture index mismatch")
                    history, batch = process(pair,bundle,history)
                    rows = (rows+batch)[-60:]
                    now = time.time()
                    publish(dict(status="ok",updated=now,session=session,
                                 feature_protocol=lm.HISTORY_PROTOCOL,history_steps=lm.HISTORY_STEPS,
                                 elapsed=round(time.monotonic()-tick,2),
                                 primary={k:cur[k] for k in ("i","window","pred_type","n_flows")},
                                 rows=rows))
                    last = cur["i"]
                    print(last, batch,flush=True)
        except Exception as exc:
            print(repr(exc),getattr(exc,"stderr",""),flush=True)
            publish(dict(status="error",error=type(exc).__name__))
            time.sleep(8)
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--check",type=int,help="replay a local pair ending at this index")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train:
        train()
        load()
    elif args.check:
        print(process([WORK/f"cap_{i:04d}.pcap" for i in (args.check-1,args.check)],
                      load(),pd.DataFrame())[1])
    else:
        with (vm.LAB/"shadow15.pid").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            lock.seek(0)
            lock.truncate()
            lock.write(str(os.getpid()))
            lock.flush()
            watch(load())
