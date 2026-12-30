"""Replay local frozen captures. No VM, network or model updates."""
import json
from pathlib import Path
import time
import tempfile

import pandas as pd
import torch
import _p0_3_history_align as h
import p1_online as rules
from p1_runtime import process_health

root = Path(__file__).resolve().parents[1]
frozen = root/"results/p1/p1_3_events_20261230_0652"


def replay(phase, bundle):
    label = "natural" if not phase else "phase7"
    ref = pd.read_csv(frozen/f"alerts_test_{label}.csv")
    expected = {r["class"]: [int(x) for x in str(r["trigger_windows_epoch"]).split(";")]
                for _,r in ref.iterrows()}
    events = {}
    for kind in ("attack","normal_ext"):
        suffix = "_phase7" if phase else ""
        path = h.vm.LAB/"short_window_v1"/f"new_machine8_{kind}_15{suffix}.csv"
        raw = h.load_15s_slots(path, phase)
        hist, policy = pd.DataFrame(), rules.Episodes("test")
        for i,t in enumerate(range(int(raw._slot.min()),int(raw._slot.max())+1,15)):
            flows = h.raw_slot_rows(raw,t)
            msg = dict(width=15,start=t,flows=flows,packets=len(flows),late=0)
            hist,row = h.l15.evaluate(msg,bundle,hist,i)
            legacy = row["alert"]
            row["status"] = "ok" if flows else "empty"
            policy.apply(row)
            assert row["legacy_alert"] == legacy
            for c in row["trigger_classes"]:
                assert kind=="attack"
                if c in row["new_events"]:
                    assert c not in events
                    events[c] = []
                events[c].append(t)
    assert events == expected, (events,expected)
    return events


def boundaries():
    p = rules.Episodes("sample")
    def step(t, hit=True):
        row = dict(start=t,status="ok",alert=hit,class_scores={
            name:dict(mass=c["theta"],support=c["min_support"])
            for name,c in rules.RULES["classes"].items()} if hit else {})
        p.apply(row)
        return row
    a=step(0)
    assert len(a["new_events"])==3
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/"windows"
        f.write_text(json.dumps(dict(a,run_id="sample",width_s=15,start_at=0))+"\n")
        p=rules.Episodes("sample",f)
    step(15,False)
    assert not step(30)["new_events"]
    step(45,False)
    assert len(step(60,False)["recovered_events"])==3
    assert len(step(75)["new_events"])==3
    assert len(step(105)["interrupted_events"])==3
    c=rules.Coverage(15,60)
    for i in range(61):
        s=c.observe(i*15,"ok")
        assert s["history_available_steps"]==i and s["warmup"]==(i<60)
    assert c.observe(123*15,"empty")["history_missing_steps"]==60


if __name__=="__main__":
    torch.set_num_threads(3)
    assert rules.CONFIG.read_bytes()==(frozen/"thresholds.json").read_bytes()
    assert process_health()["cpu_percent"] is None
    time.sleep(.5)
    idle=process_health()["cpu_percent"]
    end=time.monotonic()+.6
    while time.monotonic()<end:
        pass
    busy=process_health()["cpu_percent"]
    assert busy>idle
    boundaries()
    sc,models=h.s15.load()
    bundle=dict(scaler=sc,models=models,cicids=h.params15())
    print(json.dumps(dict(cpu_idle=idle,cpu_busy=busy,boundaries=True,
                          natural=replay(0,bundle),phase7=replay(7,bundle)),indent=2))
