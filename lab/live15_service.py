"""15s primary detector and independent minute reference, for the isolated VM lab.

P1-2 adds optional append-only window/event/health logs when --run-dir is given.
15s event thresholds are enabled by default. --legacy-alerts restores single-window alerts.
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import p1_online as online
from shadow15 import ROOT, DATA, vm, lm, np, pd, torch, load, MODEL as SHADOW15_MODEL
from victim8_realtime_service import atomic_write, build_topology, now_iso, MODEL_PATH
from p1_runtime import append_jsonl, epoch_ms, load_window_keys, now_iso as now_iso_cn, process_health, sha256_file

OUT = DATA / "live15.json"
DEFAULT_SOURCE = ROOT / "lab" / "live15_source.py"


class LiveRunLogger:
    """Append-only P1 logs for one run directory (process instance + source sessions)."""

    def __init__(self, run_dir: Path, run_id: str, instance_id: str, model_files: dict):
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.instance_id = instance_id
        self.model_files = model_files
        self.window_path = self.run_dir / "window_log.jsonl"
        self.event_path = self.run_dir / "event_log.jsonl"
        self.health_path = self.run_dir / "health_log.jsonl"
        self.window_keys = load_window_keys(self.window_path)
        self.session_seq = 0
        self.current_session = None
        self.sessions = []
        self.error_count = 0
        self.health_errors = 0
        self.model_versions = {}
        self.model_sha256 = {}
        for w, path in model_files.items():
            try:
                digest = sha256_file(path)
                self.model_sha256[str(w)] = digest
                self.model_versions[str(w)] = f"{Path(path).name}@{digest[:12]}"
            except Exception:
                self.model_sha256[str(w)] = None
                self.model_versions[str(w)] = "unknown"

    def new_session(self, source_pid=None, source_script=None):
        self.session_seq += 1
        self.current_session = f"{self.instance_id}_s{self.session_seq}"
        self.sessions.append(self.current_session)
        self.append_health(
            event="session_start",
            source_pid=source_pid,
            source_script=str(source_script) if source_script else None,
            sessions_total=self.session_seq,
            feature_protocol=lm.HISTORY_PROTOCOL,
            history_steps=lm.HISTORY_STEPS,
            model_versions=self.model_versions,
        )
        return self.current_session

    def append_health(self, **fields):
        rec = {
            "run_id": self.run_id,
            "instance_id": self.instance_id,
            "session_id": fields.pop("session_id", self.current_session),
            "timestamp": now_iso_cn(),
            "monotonic": time.monotonic(),
        }
        rec.update(fields)
        try:
            append_jsonl(self.health_path, rec)
        except Exception:
            self.health_errors += 1

    def append_window(self, rec: dict) -> bool:
        key = (int(rec["width_s"]), int(rec["start_at"]))
        if key in self.window_keys:
            self.append_health(event="duplicate_window_skipped", width_s=key[0], start_at=key[1])
            return False
        append_jsonl(self.window_path, rec)
        self.window_keys.add(key)
        return True

    def append_event(self, rec: dict) -> None:
        append_jsonl(self.event_path, rec)


def model_versions_for_run() -> dict:
    return {"15": str(SHADOW15_MODEL), "60": str(MODEL_PATH)}


def evaluate(msg, model, hist, index):
    width, start = msg["width"], msg["start"]
    stamp = pd.Timestamp(start,unit="s",tz="Asia/Shanghai")
    raw = pd.DataFrame(msg["flows"])
    if msg["packets"] and raw.empty:
        raise ValueError("packets without features")
    d = lm.prepare_flows(raw,"192.168.64.17","192.168.64.3","192.168.64.18")
    if len(raw) != len(d):
        raise ValueError("invalid flow metadata")
    if len(d):
        d["protocol"] = d.protocol.astype(int)
        d["dst_port"] = d.dst_port.astype(int)
        # Use one synthetic minute per 15s step, as in training.
        d["window_1min"] = pd.Timestamp(start//width*60,unit="s")
        # P0-3: 15s and 60s channels share the one bounded-history entry point.
        hist,features = lm.add_temporal_features_bounded(hist,d,model["cicids"])
        probs,pred = lm.predict_window(features,str(stamp),model)
    else:
        probs,pred = np.empty((0,4)),np.empty(0,dtype=int)
    row = lm.summarize_window(probs,pred,index,stamp,None)
    if width == 15:
        row["class_scores"] = online.scores(probs)
    row.update(time=stamp.strftime("%H:%M:%S"),window=stamp.strftime("%Y-%m-%d %H:%M:%S"),
               start=start,packets=msg["packets"],late=msg["late"],
               topology=build_topology(d,pred,probs))
    if not len(d):
        row["pred_type"] = "无流量"
    row["types"] = [k for k,v in row["pred_counts"].items() if k!="Normal" and v]
    return hist,row


def _empty_row(msg, index, error: str | None = None, status: str = "empty"):
    width = int(msg.get("width", 15))
    start = int(msg.get("start", 0))
    stamp = pd.Timestamp(start, unit="s", tz="Asia/Shanghai")
    row = {
        "i": index,
        "time": stamp.strftime("%H:%M:%S"),
        "window": stamp.strftime("%Y-%m-%d %H:%M:%S"),
        "start": start,
        "packets": msg.get("packets", 0),
        "late": msg.get("late", 0),
        "n_flows": 0,
        "pred_type": "处理失败" if error else "无流量",
        "pred_counts": {c: 0 for c in lm.CLASSES},
        "mean_probs": {c: 0.0 for c in lm.CLASSES},
        "attack_flow_share": 0.0,
        "plan_label": None,
        "warmup": False,
        "alert": False,
        "topology": {"center": "192.168.64.17", "peers": []},
        "types": [],
        "trigger_classes": [],
        "status": status,
        "error": error,
        "width_s": width,
    }
    return row


def _log_record(logger, msg, row, index, status, error, tick_mono, recv_mono, recv_wall,
                inferred_mono, state_written_mono, state_written_wall, published_wall,
                dropped_delta, dropped_total, source_pid, source_queue, gap_s):
    width = int(msg["width"])
    start = int(msg["start"])
    end = start + width
    model_version = logger.model_versions.get(str(width), "unknown") if logger else None
    # inferred_mono is a monotonic clock reading; convert to wall clock using
    # the receive-time wall anchor instead of treating it as an epoch timestamp.
    inferred_wall = recv_wall + (inferred_mono - recv_mono)
    inferred_iso = now_iso_cn(inferred_wall)
    written_iso = now_iso_cn(state_written_wall)
    return {
        **{k:row[k] for k in ("history_available_steps","history_nonempty_steps","history_span_s",
            "history_missing_steps","history_gap","warmup","active_events","new_events","recovered_events",
            "interrupted_events","class_scores","legacy_alert","rules_sha256") if k in row},
        "record_type": "window",
        "run_id": logger.run_id if logger else None,
        "instance_id": logger.instance_id if logger else None,
        "session_id": logger.current_session if logger else None,
        "width_s": width,
        "start_at": start,
        "end_at": end,
        "window_iso": now_iso_cn(start),
        "window": row.get("window"),
        "window_index": int(index),
        "received_at": now_iso_cn(recv_wall),
        "ready_at": now_iso_cn(recv_wall),
        "inferred_at": inferred_iso,
        "published_at": now_iso_cn(published_wall),
        "written_at": written_iso,
        "written_epoch_ms": epoch_ms(state_written_wall),
        "displayed_at": None,
        "display_latency_ms": None,
        "model_version": model_version,
        "model_sha256": (logger.model_sha256.get(str(width)) if logger else None),
        "feature_version": lm.HISTORY_PROTOCOL,
        "history_steps": lm.HISTORY_STEPS,
        "packet_count": int(msg.get("packets", 0) or 0),
        "late_count": int(msg.get("late", 0) or 0),
        "dropped_count": int(dropped_delta or 0),
        "dropped_total": dropped_total,
        "flow_count": int(row.get("n_flows", 0) or 0),
        "predicted_counts": row.get("pred_counts", {}),
        "pred_type": row.get("pred_type"),
        "alert": bool(row.get("alert", False)),
        "alert_types": row.get("trigger_classes", []),
        "trigger_classes": row.get("trigger_classes", row.get("types", [])),
        "mean_probs": row.get("mean_probs", {}),
        "status": status,
        "error": error,
        "error_stage": ("evaluate" if error else None),
        "published": published_wall,
        "delay_s": round(published_wall - end, 3),
        "infer_ms": round((inferred_mono - tick_mono) * 1000.0, 2),
        "state_write_ms": round((state_written_mono - inferred_mono) * 1000.0, 2),
        "end_to_written_ms": round((state_written_wall - end) * 1000.0, 2),
        "recv_to_inferred_ms": round((inferred_mono - recv_mono) * 1000.0, 2),
        "gap_from_prev_window_s": gap_s,
        "source_pid": source_pid,
        "source_queue": source_queue,
        "display_receipt": "missing",
    }


def run(models, logger: LiveRunLogger | None = None, source_script: str | Path | None = None,
        deadline: float | None = None, max_sessions: int = 0, state_file: str | Path | None = None, legacy_alerts=False):
    run_id = logger.run_id if logger else None
    instance_id = logger.instance_id if logger else None
    source_script = Path(source_script or DEFAULT_SOURCE)
    out_path = Path(state_file) if state_file else OUT
    session_id = logger.new_session(source_pid=None, source_script=source_script) if logger else None
    state = dict(mode="realtime",live=True,service="live15",campaign="victim8",
                 center="192.168.64.17",model="15s GAT ×3",started_at=now_iso(),
                 window_seconds=15,feature_protocol=lm.HISTORY_PROTOCOL,
                 history_steps=lm.HISTORY_STEPS,
                 windows=[],alerts=[],baseline=[],status="starting",
                 run_id=run_id,instance_id=instance_id,session_id=session_id,
                 p1_logging=bool(logger),
                 alert_policy="legacy" if legacy_alerts else "frozen_victim7_15s",
                 rules_sha256=None if legacy_alerts else online.RULE_HASH)
    atomic_write(out_path,state)
    coverage = {w:online.Coverage(w,lm.HISTORY_STEPS) for w in models}
    episodes = None if legacy_alerts else online.Episodes(run_id, logger.window_path if logger else None)
    hist = {w:pd.DataFrame() for w in models}
    last_start = {w: None for w in models}
    last_dropped_total = 0
    proc = None
    try:
        proc = subprocess.Popen([str(ROOT/".venv-lab/bin/python"),"-B",str(source_script)],
                                stdout=subprocess.PIPE,env=dict(os.environ,TZ="Asia/Shanghai"))
        if logger:
            logger.append_health(event="source_started", source_pid=proc.pid, source_script=str(source_script))
        for index,line in enumerate(proc.stdout):
            if deadline is not None and time.monotonic() >= deadline:
                if logger:
                    logger.append_health(event="duration_reached", pid=proc.pid)
                return "duration"
            recv_mono = time.monotonic(); recv_wall = time.time()
            tick = time.monotonic()
            try:
                msg = json.loads(line)
                w = int(msg["width"]); start = int(msg["start"])
            except Exception as exc:
                if logger:
                    logger.error_count += 1
                    logger.append_health(event="invalid_source_line", error=f"{type(exc).__name__}: {exc}", line=str(line)[:300])
                continue
            if w not in models:
                if logger:
                    logger.error_count += 1
                    logger.append_health(event="unknown_width", width_s=w)
                continue
            key = (w, start)
            if logger and key in logger.window_keys:
                logger.append_health(event="duplicate_window_skipped", width_s=w, start_at=start)
                continue
            if ((last_start[w] is not None and start <= last_start[w]) or
                (w == 15 and episodes and episodes.last is not None and start <= episodes.last)):
                if logger:
                    logger.append_health(event="out_of_order_skipped", width_s=w, start_at=start)
                continue
            dropped_total = int(msg.get("dropped_total", 0) or 0)
            dropped_delta = max(0, dropped_total - last_dropped_total)
            last_dropped_total = dropped_total
            source_queue = msg.get("source_queue")
            source_pid = msg.get("source_pid", proc.pid)
            prev_start = last_start.get(w)
            gap_s = None if prev_start is None else int(start - (prev_start + w))
            if gap_s is not None and gap_s != 0 and logger:
                logger.append_health(event="window_gap_observed", width_s=w, prev_start=prev_start, start_at=start, gap_s=gap_s)
            status = "ok"; error = None; inferred_mono = tick
            try:
                hist[w],row = evaluate(msg,models[w],hist[w],index)
                inferred_mono = time.monotonic()
                if int(row.get("n_flows",0) or 0) == 0:
                    status = "empty" if int(msg.get("packets",0) or 0) == 0 else "no_flows"
                else:
                    status = "ok"
            except Exception as exc:
                inferred_mono = time.monotonic()
                status = "error"
                error = f"{type(exc).__name__}: {exc}"
                row = _empty_row(msg, index, error=error, status="error")
                if logger:
                    logger.error_count += 1
                    logger.append_health(event="window_processing_error", width_s=w, start_at=start, error=error, stage="evaluate")
            row.update(width_s=w, status=status, error=error,
                       run_id=run_id, instance_id=instance_id, session_id=session_id,
                       trigger_classes=row.get("types", []))
            row.update(coverage[w].observe(start, status))
            if w == 15 and episodes:
                episodes.apply(row)
            rows = state["windows" if w==15 else "baseline"]
            rows.append(row)
            del rows[:-120]
            if w==15 and row.get("new_events", row["alert"]):
                state["alerts"].append(row)
                del state["alerts"][:-100]
            now = time.time()
            row.update(published=now,delay=round(now-(start+w),3),
                       infer_ms=round((inferred_mono-tick)*1000.0,1))
            state.update(status="running",updated_at=now_iso())
            if logger:
                state["window_count"] = state.get("window_count",0)+1
            atomic_write(out_path,state)
            state_written_mono = time.monotonic(); state_written_wall = time.time()
            row["written_at"] = now_iso_cn(state_written_wall)
            if logger:
                rec = _log_record(logger, msg, row, index, status, error, tick, recv_mono, recv_wall,
                                  inferred_mono, state_written_mono, state_written_wall, now,
                                  dropped_delta, dropped_total, source_pid, source_queue, gap_s)
                # Persist the window record; duplicates are filtered above.
                logger.append_window(rec)
                if w == 15 and episodes:
                    for name in row["new_events"]:
                        event = row["active_events"][name]
                        logger.append_event({
                            "event_id":event["event_id"], "run_id":logger.run_id,
                            "instance_id":logger.instance_id, "session_id":logger.current_session,
                            "width_s":w, "start_at":start, "end_at":start+w,
                            "alert_types":[name], "trigger_classes":[name], "pred_type":name,
                            "legacy_single_main":False, "first_seen_at":now_iso_cn(state_written_wall),
                            "rules_sha256":online.RULE_HASH})
                elif row["alert"]:
                    ev = {
                        "event_id": f"{logger.run_id}:{w}:{start}:{'+'.join(row.get('types', [])) or 'alert'}",
                        "run_id": logger.run_id, "instance_id": logger.instance_id,
                        "session_id": logger.current_session, "width_s": w,
                        "start_at": start, "end_at": start + w,
                        "alert_types": row.get("trigger_classes", []), "pred_type": row.get("pred_type"),
                        "legacy_single_main": True, "first_seen_at": now_iso_cn(state_written_wall),
                        "trigger_classes": row.get("trigger_classes", []),
                    }
                    try:
                        logger.append_event(ev)
                    except Exception:
                        logger.health_errors += 1
                state_health = process_health()
                logger.append_health(
                    event="window_health",
                    width_s=w, start_at=start, status=status, error=error,
                    flow_count=int(row.get("n_flows",0) or 0),
                    packet_count=int(msg.get("packets",0) or 0),
                    late_count=int(msg.get("late",0) or 0),
                    dropped_count=dropped_delta, dropped_total=dropped_total,
                    source_queue=source_queue, source_pid=source_pid,
                    sessions_total=logger.session_seq, error_count=logger.error_count,
                    health_errors=logger.health_errors,
                    last_window_start=start,
                    **({"health": state_health}),
                )
            last_start[w] = start
            print(w,row["window"],row["pred_counts"],row["delay"],row["late"],flush=True)
        if logger:
            logger.append_health(event="source_lost", source_pid=proc.pid if proc else None)
        raise RuntimeError("telemetry ended")
    finally:
        if proc is not None:
            try:
                proc.terminate(); proc.wait(timeout=5)
            except Exception:
                try: proc.kill()
                except Exception: pass
        state.update(status="stopped",updated_at=now_iso())
        if logger:
            state["session_id"] = session_id
            state["instance_id"] = instance_id
            state["run_id"] = run_id
        try:
            atomic_write(out_path,state)
        except Exception:
            pass
        if logger:
            try:
                logger.append_health(event="session_end", source_pid=proc.pid if proc else None,
                                     error_count=logger.error_count, health_errors=logger.health_errors)
            except Exception:
                pass


def _read_protocol(run_dir: Path) -> dict:
    p = run_dir / "protocol.json"
    if not p.is_file():
        raise RuntimeError(f"protocol.json missing in run dir: {run_dir}")
    proto = json.loads(p.read_text(encoding="utf-8"))
    if proto.get("run_id") != run_dir.name:
        raise RuntimeError(f"protocol run_id mismatch: {proto.get('run_id')} != {run_dir.name}")
    return proto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="P1 run directory (must contain protocol.json); omit for legacy mode")
    ap.add_argument("--legacy-alerts", action="store_true", help="use the original per-window alert policy")
    ap.add_argument("--instance-id", default=None)
    ap.add_argument("--source-script", default=str(DEFAULT_SOURCE))
    ap.add_argument("--state-file", default=None, help="optional isolated state JSON for tests")
    ap.add_argument("--duration-seconds", type=float, default=0.0, help="test/auto-stop after process start; 0 = no limit")
    ap.add_argument("--max-sessions", type=int, default=0, help="test only: stop after N source sessions; 0 = infinite")
    ap.add_argument("--reconnect-delay", type=float, default=10.0)
    args = ap.parse_args()
    if not args.legacy_alerts:
        if (online.RULE_HASH != "29069366172038331a3f7e67270897c2a358284c9421152b3977f9e14cbfdb35"
                or online.RULES["model_sha256"] != sha256_file(SHADOW15_MODEL)
                or online.RULES["history_protocol"] != lm.HISTORY_PROTOCOL
                or online.RULES["history_steps"] != lm.HISTORY_STEPS
                or online.RULES["width_s"] != 15
                or any(lm.CLASSES[c["class_id"]] != k for k,c in online.RULES["classes"].items())):
            raise RuntimeError("frozen alert protocol mismatch")
    lock_path = (Path(args.state_file).with_suffix(".pid") if args.state_file and
                 Path(args.state_file).resolve()!=OUT.resolve() else vm.LAB/"live15.pid")
    lock = lock_path.open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
    signal.signal(signal.SIGTERM,lambda *_:exit(0))
    torch.set_num_threads(2)
    logger = None
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        proto = _read_protocol(run_dir)
        instance_id = args.instance_id or f"{run_dir.name}_pid{os.getpid()}_{epoch_ms()}"
        logger = LiveRunLogger(run_dir, run_dir.name, instance_id, model_versions_for_run())
        logger.append_health(event="process_start", protocol_sha256=hashlib.sha256((run_dir/"protocol.json").read_bytes()).hexdigest(),
                             baseline_ok=proto.get("baseline_integrity",{}).get("ok"), instance_id=instance_id,
                             pid=os.getpid(), source_script=args.source_script, duration_seconds=args.duration_seconds,
                             max_sessions=args.max_sessions,
                             alert_policy="legacy" if args.legacy_alerts else "frozen_victim7_15s",
                             rules_sha256=None if args.legacy_alerts else online.RULE_HASH)
    sc,ensemble = load()
    params = dict(mu=0.,sd=1.,log_cols=[j for j,c in enumerate(vm.TCOLS)
                  if any(k in c for k in ("count","windows","extra_sum","streak"))])
    bundles = {15:dict(scaler=sc,models=ensemble,cicids=params),60:lm.load_bundle(MODEL_PATH)}
    deadline = (time.monotonic() + float(args.duration_seconds)) if args.duration_seconds and args.duration_seconds > 0 else None
    sessions = 0
    while True:
        sessions += 1
        try:
            reason = run(bundles, logger=logger, source_script=args.source_script, deadline=deadline, state_file=args.state_file, legacy_alerts=args.legacy_alerts)
            if reason == "duration":
                break
        except Exception:
            traceback.print_exc()
            if logger:
                try: logger.append_health(event="session_exception", error=traceback.format_exc()[-1500:])
                except Exception: pass
        if args.max_sessions and sessions >= args.max_sessions:
            break
        if deadline is not None and time.monotonic() >= deadline:
            break
        time.sleep(float(args.reconnect_delay))


if __name__=="__main__":
    main()
