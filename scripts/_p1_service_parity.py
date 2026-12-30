"""Drive the real service in an isolated directory with existing VM cache rows."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
import _p0_3_history_align as replay

ROOT = Path(__file__).resolve().parents[1]


def test(phase):
    kind = "phase7" if phase else "natural"
    suffix = "_phase7" if phase else ""
    raw = replay.load_15s_slots(replay.vm.LAB/"short_window_v1"/f"new_machine8_attack_15{suffix}.csv", phase)
    expected = pd.read_csv(ROOT/f"results/p1/p1_3_events_20261230_0652/alerts_test_{kind}.csv")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        run = path/"parity"
        run.mkdir()
        (run/"protocol.json").write_text(json.dumps(dict(run_id="parity",kind="isolated_cache")))
        messages=[]
        for start in range(int(raw._slot.min()),int(raw._slot.max())+1,15):
            table = raw.loc[raw._slot==start].drop(columns="_slot")
            f = path/f"{start}.csv"
            table.to_csv(f,index=False)
            messages.append(dict(width=15,start=start,packets=len(table),flows_file=str(f)))
        plan = path/"plan.json"
        plan.write_text(json.dumps({"sessions":{"1":messages}}))
        result = subprocess.run([sys.executable,"-B","lab/live15_service.py",
            "--source-script","lab/p1_fake_source.py","--run-dir",str(run),
            "--state-file",str(path/"state.json"),"--max-sessions","1"],timeout=100,
            capture_output=True,text=True,cwd=ROOT,env=dict(os.environ,P1_FAKE_PLAN=str(plan)))
        result.check_returncode()
        def records(key):
            return [json.loads(x) for x in (run/(key+"_log.jsonl")).read_text().splitlines()]
        windows,events=records("window"),records("event")
        assert len(windows)==len(messages) and all(w["status"] in {"ok","empty"} for w in windows)
        assert len(events)==len(expected)==3
        for _,e in expected.iterrows():
            c=e["class"]
            hits=[w for w in windows if c in w["trigger_classes"]]
            event, = [v for v in events if v["pred_type"]==c]
            assert [v["start_at"] for v in hits]==list(map(int,e.trigger_windows_epoch.split(";")))
            assert {v["active_events"][c]["event_id"] for v in hits}=={event["event_id"]}
            assert (event["start_at"],hits[-1]["active_events"][c]["end_at"])==(e.start_epoch,e.end_epoch)
        return dict(windows=len(windows),events=len(events),triggers=sum(len(w["trigger_classes"]) for w in windows),
                    recovered=sum(len(w["recovered_events"]) for w in windows),match=True)


if __name__=="__main__":
    print(json.dumps({str(p):test(p) for p in [0,7]},indent=2))
