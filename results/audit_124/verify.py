#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent audit 124 — task 123 G3 concentrated-miss offline diagnosis.

Read-only audit: writes only under results/audit_124/. Independently recomputes
alignment, four-cell paired counts, window/model metrics, group/cross-seed
summaries and flow diagnostics from the raw 122D predictions + M3 manifest, and
independently replays the three fold_b A weights in CPU eval/inference_mode.
Does NOT import or call g3_miss_diagnosis aggregation helpers; only the frozen
122D loader/model code (scripts/p2/g3_122d.py, g3_diagnostics.py) is reused for
verified view construction and honest weight reload. No training.
"""
from __future__ import annotations
import hashlib, json, math, pathlib, shutil, subprocess, sys, tempfile, time
from datetime import datetime
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
R = ROOT / "results/p2/g3_122d"
REF = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
RUN121 = ROOT / "results/p2/m4b_no_service_20261231_1250"
OUT = ROOT / "results/p2/g3_miss_124_20261231_2130"
AUD = ROOT / "results/audit_124"
AUD122D = ROOT / "results/audit_122D"
PREP = ROOT / "results/p2/m3_20261230_1400/prepared"
MANIFEST = PREP / "oof_manifest.csv.gz"
DOC122C = ROOT / "docs/122C-独立验收与G3门控实验修订意见.md"
DOC122D = ROOT / "docs/122D-G3残差门控实验与独立复核.md"
DOC123 = ROOT / "docs/123-DeepSeek任务书-G3集中漏检诊断.md"
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
PROBS = ["p_" + c for c in CLASSES]
MODELS = ["A", "B", "P", "N", "A0", "A1", "Amu"]
KEY2 = ["Wed|2017-07-05 10:59:00", "Wed|2017-07-05 11:00:00"]
PAIRS = [("A0", "A"), ("A1", "A"), ("A", "A1"), ("Amu", "A"), ("A", "Amu"),
         ("A", "P"), ("P", "A"), ("A", "N"), ("N", "A")]
OUT_ATTACK = ["new_miss", "always_detected", "rescued_miss", "always_miss"]
OUT_NORMAL = ["always_normal", "new_fp", "eliminated_fp", "always_fp"]
OUTS = OUT_ATTACK + OUT_NORMAL
GT = {**{o: "attack" for o in OUT_ATTACK}, **{o: "normal" for o in OUT_NORMAL}}
GSM = ["z_mean", "z_low_frac", "z_high_frac", "norm_f", "norm_g", "norm_r", "ratio_r_f",
       "d_pnormal_A_minus_A0", "d_margin_A_minus_A0", "margin_A0", "margin_A",
       "host_conn_flows", "service_conn_flows", "host_nbr_count", "service_nbr_count",
       "n_window_supervised", "n_window_context"]
EXPECT = {
    "g3_122d_checksums": "e1641a13ed87edfc6d7a97ceba95d17cef8d3ca195e60d704201f3c32c13b7f9",
    "audit_122D_checksums": "0c7dbf8568b3aeba57e7779eae554eba09b1240335bcabbf00112a59d3bcc677",
    "script": "f805f39ae4741fff0a81923df381e411f9b285b1832c9a43a33cd4ad8e66ada6",
    "tests": "e7277d3951595fe94ccb85f21d4648e7e74e5ebbc8eded4c93ec9af760c9f5cc",
    "prepared_manifest": "972bef62d6ebe6ab2f817333c290d5e25d264177e664097121ab22a9cc476f52",
    "prepared_checksums": "947d388611261b19f4d25f75fa3ca4468afab845259e10eb7769a2a16f046482",
    "freeze": "c9d46f53fd8376fb56a2b5b3e2b4e05d01a767bbf51100619e09906189efde4b",
    "bound": "e70052c0149d4801bd17b8c7a096dfee66f2d6e51d6f45d7ce4c71243c854e90",
    "RUN121": "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6",
    "REV122B": "6caac0d9d5d59a10a260f3673af3b869ecddd5efbd63b3649f189ef52f85e1e6",
    "audit122B": "eab6245e511fb7743d78aa6774d261da1289e698a91e15aee8c4bd769c7ba3be",
    "docs122": "a8abfeb090cbdcc51f6e71f3259d6990268e5ebf2ee7da85b2dea3fb0c3714ee",
    "docs122A": "3ef01ee18be052cc4680c6d50a6995059d74a54603e55aa0f8a31521b6718dee",
    "docs122B": "c151976b10dffdc34b505979525ace8e0db67984e90231a8bf84e76edb5661c6",
    "g3draft": "6e1e1935ea42382f817b697d884f9605b33a3b57fadb1699ca2db219d888d2bb",
    "docs122C": "0c83cf410ccf4cbb97f855b0e16b546b000e4162ba5074972077b4c730a5a34c",
    "docs122D": "0ae7134abfad7d85770a917ffa3a0c15337825ae845c828cd0bafb73bbac52cb",
    "docs123": "07d6b87eb222d523ed5b4bda3a6ef7689b0cfba49d5d11d430e282a692b2e187",
    "config": "8800ed8ddac1e1c35b55413e124433ff81197cf58905fb4fb465615083f74f8f",
    "g3_122d.py": "bedc667256905e21fad2035bd6a92f0b695f0c4388a78eb95b6105b1e1de69aa",
    "g3_diagnostics.py": "58e3f09eed119bf95c44957fc520a5bac1f86985101109f2d35a9a8434ffa482",
}
WEXP = {42: "31f3add85ca2e4fe8768199b00d3d459de465c6e2a78fdbb5b6e2cd6ff4d1201",
        2027: "a730b38b449f4e2c92822f82b1ef7268cd60382994034bcaddc646f4e07c577e",
        3407: "1184cc6535bed5667e25d6f9983a20d414a18be2095b028074d26062919e0f9d"}
EX_18 = {42: (422, 2162, 1746, 6), 2027: (330, 9856, 9532, 6), 3407: (34, 56904, 56870, 0)}
EX_K2H = {42: (116, 689), 2027: (216, 2524), 3407: (33, 29472)}
EX_K2N = {42: (583, 0), 2027: (330, 0), 3407: (198, 0)}
EX_OOF42 = {"attack": (328162, 20005, 181, 8146), "normal": (320434, 481, 26663, 120)}
EX_H18_MISS = {"A0": (422, 330, 34), "A": (2162, 9856, 56904), "A1": (154322, 83876, 120046),
               "Amu": (154319, 44640, 57136), "P": (12051, 22, 4993), "N": (7732, 7039, 56),
               "B": (333, 3103, 146523)}
EX_K2_MISS = {"A0": (116, 216, 33), "A": (689, 2524, 29472), "A1": (29622, 29619, 29622),
              "Amu": (29619, 25039, 29417), "P": (12049, 20, 643), "N": (1142, 1095, 24),
              "B": (230, 53, 24939)}
EX_H18_FP = {"A0": (4196, 2756, 1841), "A": (32, 39, 50), "P": (56, 18, 22),
             "N": (237, 212, 118), "B": (211, 77, 250)}
RESULTS = []
OUTDIRS = []

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def lj(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

def rel(p):
    return str(pathlib.Path(p).resolve().relative_to(ROOT))

def log(msg):
    print(msg, flush=True)

def rec(cid, ok, desc, expected=None, actual=None, status=None):
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "desc": desc, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {desc}")
    log(f"       expected={expected}")
    log(f"       actual  ={actual}")

def run(cmd, cwd=None, timeout=900):
    r = subprocess.run(cmd, cwd=str(cwd or ROOT), capture_output=True, text=True, timeout=timeout)
    return r

def shacount(cwd, files=("checksums.txt",)):
    r = run(["shasum", "-a", "256", "-c", files[0]], cwd)
    ok = sum(1 for l in r.stdout.splitlines() if l.endswith(": OK"))
    bad = [l for l in r.stdout.splitlines() if l and not l.endswith(": OK")]
    return r.returncode, ok, bad, r.stderr.strip()

# ------------------------------------------------------------------ 1. frozen
def section_frozen():
    log("\n== 1. Frozen inputs, old artifacts, no new training, git ==")
    g3_rc, g3_ok, g3_bad, g3_err = shacount(R)
    a_rc, a_ok, a_bad, a_err = shacount(AUD122D)
    r122 = run([sys.executable, "-B", "results/audit_122D/verify.py"])
    sf = r122.stdout
    dec = "PASS decisions {'primary': [False, False], 'cost': [True, False], 'effective': False, 'net': False, 'accuracy_goal': False}" in sf
    r122d_files = sorted(str(p.relative_to(R)) for p in R.rglob("*") if p.is_file())
    listed = [l.split(None, 1)[1].strip() for l in (R / "checksums.txt").read_text().splitlines() if l.strip()]
    extra_122d = sorted(set(r122d_files) - set(listed) - {"checksums.txt"})
    g3_hash = sha(R / "checksums.txt"); a_hash = sha(AUD122D / "checksums.txt")
    ckpts = sorted(str(p.relative_to(R)) for p in (R / "arch/checkpoints").rglob("*.pt"))
    ck_listed = [x for x in listed if x.startswith("arch/checkpoints/")]
    mt = max(p.stat().st_mtime for p in R.rglob("*") if p.is_file())
    mt_iso = datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M:%S")
    ok_frozen = (g3_rc == 0 and g3_ok == 198 and not g3_bad and g3_hash == EXPECT["g3_122d_checksums"]
                 and a_rc == 0 and a_ok == 47 and not a_bad and a_hash == EXPECT["audit_122D_checksums"]
                 and r122.returncode == 0 and dec
                 and len(r122d_files) == 199 and not extra_122d
                 and len(ckpts) == 12 and ck_listed == ckpts and mt_iso < "2026-12-31 21:00:38")
    rec("frozen_inputs_122d_122d_audit", ok_frozen,
        f"g3_122d checksums 198/198 ({g3_hash[:8]}…), audit_122D 47/47 ({a_hash[:8]}…); audit_122D/verify.py rc0 with primary=[false,false] cost=[true,false] accuracy_goal=false; 199 files = 198 listed + checksums; 12 checkpoints only (all listed), none newer than diagnosis start 21:00:38 ({mt_iso}); 122D manifest epochs 173/forwards 26,028 in verify output",
        {"g3": [198, EXPECT["g3_122d_checksums"][:8]], "a122d": [47, EXPECT["audit_122D_checksums"][:8]], "rc": 0, "files": 199, "ckpts": 12},
        {"g3": [g3_ok, g3_hash[:8]], "a122d": [a_ok, a_hash[:8]], "rc": r122.returncode, "files": len(r122d_files), "extra": extra_122d, "ckpts": len(ckpts), "max_mtime": mt_iso, "dec": dec})
    log("audit_122D verify tail: " + " | ".join(sf.strip().splitlines()[-5:]))

    # bound doc/input hashes
    docs = {"docs122C": sha(DOC122C), "docs122D": sha(DOC122D), "docs123": sha(DOC123),
            "config": sha(ROOT / "configs/p2/g3_122d.yaml"), "g3_122d.py": sha(ROOT / "scripts/p2/g3_122d.py"),
            "g3_diagnostics.py": sha(ROOT / "scripts/p2/g3_diagnostics.py"),
            "prepared_manifest": sha(MANIFEST), "prepared_checksums": sha(PREP / "prepared_checksums.txt"),
            "freeze": sha(R / "freeze.json"), "bound": sha(R / "bound.json")}
    docs_bad = [k for k, v in docs.items() if v != EXPECT[k]]
    # 122C snapshot in g3_122d equals current docs/122C; 122D is bound by audit_122D checksums
    snap122c = sha(R / "snapshot/docs/122C-独立验收与G3门控实验修订意见.md")
    doc_mt = {"122C": datetime.fromtimestamp(DOC122C.stat().st_mtime).strftime("%H:%M:%S"),
              "122D": datetime.fromtimestamp(DOC122D.stat().st_mtime).strftime("%H:%M:%S"),
              "123": datetime.fromtimestamp(DOC123.stat().st_mtime).strftime("%H:%M:%S")}
    ok_docs = (not docs_bad and snap122c == EXPECT["docs122C"] and DOC123.stat().st_mtime < (OUT / "manifest.json").stat().st_mtime)
    rec("docs_and_frozen_input_hashes", ok_docs,
        "docs/122C (0c83cf41…) equals g3_122d snapshot copy; docs/122D (0ae7134a…) bound by audit_122D 47/47; docs/123 task book 07d6b87e… present before run; config 8800ed8d…, g3_122d.py bedc6672…, g3_diagnostics.py 58e3f09e…, prepared manifest 972bef62…, prepared checksums 947d3886…, freeze c9d46f53…, bound e70052c0…; all match frozen references",
        {"bad": [], "docs123": EXPECT["docs123"][:8]}, {"bad": docs_bad, "snapshot_122C_match": snap122c == EXPECT["docs122C"], "doc_mtimes": doc_mt})

    # old artifacts unchanged
    run_rc, run_ok, run_bad, _ = shacount(RUN121)
    rev_rc, rev_ok, rev_bad, _ = shacount(REF)
    a122b_rc, a122b_ok, a122b_bad, _ = shacount(ROOT / "results/audit_122B")
    docs_old = {"docs122": sha(ROOT / "docs/122-G1服务拓扑消融与门控可行性报告.md"),
                "docs122A": sha(ROOT / "docs/122A-服务拓扑消融独立审查与G3前置修订.md"),
                "docs122B": sha(ROOT / "docs/122B-G1服务拓扑消融勘误与G3前置修订报告.md"),
                "g3draft": sha(ROOT / "docs/122B-G3正式实验预登记草案.md")}
    docs_old_bad = [k for k, v in docs_old.items() if v != EXPECT[k]]
    ok_old = (run_rc == 0 and run_ok == 252 and rev_rc == 0 and rev_ok == 299
              and a122b_rc == 0 and a122b_ok == 4 and not docs_old_bad)
    rec("old_artifacts_unchanged", ok_old,
        "original 121 RUN 252/252 (0f6de3e2…), 122B REV 299/299 (6caac0d9…), audit_122B 4/4 (eab6245e…); docs/122 a8abfeb0…, 122A 3ef01ee1…, 122B c151976b…, G3 prereg draft 6e1e1935… unchanged",
        {"run": [252, "0f6de3e2"], "rev": [299, "6caac0d9"], "audit122B": 4, "docs_bad": []},
        {"run": [run_ok, sha(RUN121 / "checksums.txt")[:8]], "rev": [rev_ok, sha(REF / "checksums.txt")[:8]], "audit122B": a122b_ok, "docs_bad": docs_old_bad})

    # only 2130 under g3_miss_124_*; earlier attempts relocated to /tmp (not deliverables)
    import glob
    dirs = sorted(glob.glob(str(ROOT / "results/p2/g3_miss_124_*")))
    tmp_dirs = sorted(glob.glob("/tmp/g3_miss_124_attempts_*/*"))
    all_out = sorted(p.name for p in OUT.iterdir())
    rec("only_2130_deliverable", (dirs == [str(OUT)] and len(all_out) == 15),
        f"only results/p2/g3_miss_124_20261231_2130 exists under results/p2/g3_miss_124_* ({[pathlib.Path(d).name for d in dirs]}); 15 files in 2130 = 13 manifest outputs + manifest.json + checksums.txt; earlier attempts are only in /tmp/g3_miss_124_attempts_20261231_2103 (not deliverables, not referenced by 2130 text outputs)",
        {"dirs": ["g3_miss_124_20261231_2130"], "files": 15},
        {"dirs": [pathlib.Path(d).name for d in dirs], "files": len(all_out), "tmp_attempts": [pathlib.Path(d).name for d in tmp_dirs]})

    # git state
    head = run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()
    st = run(["git", "-c", "core.quotepath=false", "status", "--short"]).stdout.splitlines()
    mod = sorted(l[2:].strip().strip('"') for l in st if l[:2] in (" M", "M "))
    unt = sorted(l[2:].strip().strip('"') for l in st if l[:2] == "??")
    allowed_mod = {"scripts/p2/m4b_no_service_common.py", "scripts/p2/m4b_no_service_finalize.py",
                   "scripts/p2/m4b_no_service_train.py", "scripts/p2/m4b_no_service_verify.py"}
    allowed_unt = {"configs/p2/g3_122d.yaml", "docs/" + DOC122C.name, "docs/" + DOC122D.name, "docs/" + DOC123.name,
                   "results/p2/g3_122d/", "scripts/p2/g3_122d.py", "scripts/p2/g3_diagnostics.py",
                   "scripts/p2/g3_miss_diagnosis.py", "scripts/p2/g3_report.py",
                   "tests/p2/test_122d_recovery.py", "tests/p2/test_g3_122d.py",
                   "tests/p2/test_g3_miss_diagnosis.py", "tests/p2/test_g3_report.py",
                   "results/audit_122C/", "results/audit_122D/", "results/audit_124/",
                   "results/p2/g3_miss_124_20261231_2130/"}
    allowed_mod |= {"docs/124-G3集中漏检诊断与下一轮建议.md"}  # only after it exists
    extra_mod = [m for m in mod if m not in allowed_mod]
    extra_unt = [u for u in unt if u not in allowed_unt and not u.startswith("docs/124-")]
    rec("git_state_expected", (head == "54286f8" and not extra_mod and not extra_unt and "results/audit_124/" in unt),
        "HEAD 54286f8; only the four 122D recovery-modified m4b scripts are tracked modifications (their current hashes are bound by audit_122D 47/47); untracked entries are only the 122C/122D/123 task materials, 122D/g3 scripts+tests, final 2130 dir, audit dirs and this audit_124 dir; no other tracked changes",
        {"head": "54286f8", "extra_mod": [], "extra_unt": []},
        {"head": head, "mod": mod, "unt": unt, "extra_mod": extra_mod, "extra_unt": extra_unt})

# ------------------------------------------------- 2. manifest + alignment
MATCH = ["fold", "window_key", "avail_window", "y", "activity", "capture_batch"]

def model_paths(m, seed):
    if m in ("A", "B"):
        return [R / "arch/predictions" / f"{m}_seed_{seed}_oof.parquet"]
    if m == "P":
        return [REF / "arch/replay/g1_predictions" / f"G1_seed_{seed}_oof.parquet"]
    if m == "N":
        return [REF / "arch/predictions" / f"G1_no_graph_seed_{seed}_oof.parquet"]
    mode = {"A0": "zero", "A1": "one", "Amu": "mean"}[m]
    return [R / "diagnostics" / f"{mode}_{fold}_{seed}.parquet" for fold in FOLDS]

def align_raw(df, man, name):
    d = df.copy()
    d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
    req = ["session", "record"] + MATCH + PROBS + ["pred"]
    miss = [c for c in req if c not in d.columns]
    if miss:
        raise ValueError(f"{name}: missing columns {miss}")
    dk = pd.MultiIndex.from_frame(d[["session", "record"]])
    if not dk.is_unique:
        raise ValueError(f"{name}: duplicate (session, record) keys ({int(dk.duplicated().sum())})")
    mk = pd.MultiIndex.from_frame(man[["session", "record"]])
    missing = mk.difference(dk); extra = dk.difference(mk)
    if len(missing) or len(extra) or len(d) != len(man):
        raise ValueError(f"{name}: key mismatch rows={len(d)} expected={len(man)} missing={len(missing)} extra={len(extra)}")
    d = d.set_index(["session", "record"]).reindex(mk).reset_index()
    fm = {}
    for c in MATCH:
        a = d[c].astype(int) if c == "y" else d[c].astype(str)
        b = man[c].astype(int) if c == "y" else man[c].astype(str)
        if not np.array_equal(a.to_numpy(), b.to_numpy()):
            bad = int(np.where(a.to_numpy() != b.to_numpy())[0][0])
            raise ValueError(f"{name}: field mismatch {c} at {tuple(man.iloc[bad][['session', 'record']])}")
        fm[c] = 0
    p = d[PROBS].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError(f"{name}: invalid probabilities")
    sum_dev = float(np.abs(p.sum(1) - 1.0).max())
    if sum_dev > 1e-5:
        raise ValueError(f"{name}: probability sum deviation {sum_dev}")
    pred = d["pred"].to_numpy(dtype=np.int64)
    if not np.array_equal(pred, p.argmax(1)):
        raise ValueError(f"{name}: pred != argmax(probabilities)")
    info = {"name": name, "n": int(len(d)), "unique_keys": int(dk.nunique()), "missing": 0, "extra": 0,
            "duplicate": 0, "field_mismatches": fm, "max_prob_sum_dev": sum_dev, "argmax_mismatch": 0,
            "fold_counts": {str(k): int(v) for k, v in d["fold"].value_counts().items()},
            "window_counts": {str(k): int(v) for k, v in d.groupby("fold")["window_key"].nunique().items()}}
    return d, info

def section_alignment(S):
    log("\n== 2. M3 manifest + alignment of 7 models x 3 seeds ==")
    man = pd.read_csv(MANIFEST)
    man["session"] = man.session.astype(str); man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str); man["window_key"] = man.window_key.astype(str)
    man["avail_window"] = man.avail_window.astype(str); man["activity"] = man.activity.astype(str)
    man["capture_batch"] = man.capture_batch.astype(str)
    keys = pd.MultiIndex.from_frame(man[["session", "record"]])
    fc = man.groupby("fold").size().to_dict(); wc = man.groupby("fold")["window_key"].nunique().to_dict()
    ymap = man.groupby("activity")["y"].unique().apply(lambda a: list(a))
    ymap_ok = all(len(v) == 1 for v in ymap) and ymap.get("BENIGN") == [0] and ymap.get("PortScan") == [1] \
        and all(ymap.get(a) == [2] for a in ["DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS slowloris"]) \
        and all(ymap.get(a) == [3] for a in ["FTP-Patator", "SSH-Patator"]) \
        and all(ymap.get(a) == [4] for a in ["Web Attack - Brute Force", "Web Attack - XSS"])
    hulk_windows = sorted(man.loc[(man.fold == "fold_b") & (man.activity == "DoS Hulk"), "window_key"].unique().tolist())
    man_ok = (sha(MANIFEST) == EXPECT["prepared_manifest"] and len(man) == 704192 and keys.is_unique
              and man.oof_order.is_monotonic_increasing and man.oof_order.is_unique
              and fc == {"fold_a": 227699, "fold_b": 476493} and wc == {"fold_a": 159, "fold_b": 142}
              and ymap_ok and len(hulk_windows) == 18 and set(KEY2).issubset(hulk_windows)
              and man.avail_window.notna().all() and (man.y == 0).sum() == 347698)
    S.update(man=man, y=man.y.to_numpy(dtype=np.int64), activity=man.activity.to_numpy(),
             fold=man.fold.to_numpy(), win=man.window_key.to_numpy(), oof_order=man.oof_order.to_numpy(),
             fb_mask=(man.fold == "fold_b").to_numpy(), fb_pos=np.where(man.fold == "fold_b")[0],
             fb_man=man[man.fold == "fold_b"].reset_index(drop=True), hulk_windows=hulk_windows)
    rec("manifest_contract", man_ok,
        "M3 manifest 972bef62…; 704,192 unique keys; oof_order unique/increasing; fold_a 227,699 / 159 windows, fold_b 476,493 / 142 windows; y<->activity single-valued (BENIGN=0, PortScan=1, DoS family=2, Patator=3, WebAttack=4); 18 fold_b Hulk windows incl. both key windows",
        {"rows": 704192, "folds": {"fold_a": [227699, 159], "fold_b": [476493, 142]}, "hulk_windows": 18, "y_ok": True},
        {"rows": len(man), "folds": {k: [fc[k], wc[k]] for k in fc}, "hulk_windows": len(hulk_windows), "y_ok": bool(ymap_ok),
         "keys_unique": bool(keys.is_unique), "oof_order_sorted": bool(man.oof_order.is_monotonic_increasing)})

    al = lj(OUT / "alignment.json")
    deliv = {(c["seed"], m): c["models"][m] for c in al["checks"] for m in c["models"]}
    preds = {s: {} for s in SEEDS}; probs = {s: {} for s in SEEDS}
    errors = []; infos = []; checked = 0; max_sum_dev = 0.0; file_rows = {}
    for seed in SEEDS:
        for m in MODELS:
            paths = model_paths(m, seed)
            try:
                for p in paths:
                    if not p.exists():
                        raise FileNotFoundError(str(p))
                if len(paths) > 1:
                    raws = [pd.read_parquet(p) for p in paths]
                    file_rows[f"{m}/{seed}"] = [len(r) for r in raws]
                    raw = pd.concat(raws, ignore_index=True)
                else:
                    raw = pd.read_parquet(paths[0])
                    file_rows[f"{m}/{seed}"] = [len(raw)]
                d, info = align_raw(raw, man, f"{m}/{seed}")
                info["files"] = [{"path": rel(p), "sha256": sha(p)} for p in paths]
                info["pred_distribution"] = {str(k): int(v) for k, v in d["pred"].value_counts().items()}
                do = deliv.get((seed, m))
                diffs = {}
                if do is None:
                    diffs["missing_in_alignment_json"] = True
                else:
                    for k in ["n", "unique_keys", "missing", "extra", "duplicate", "field_mismatches", "argmax_mismatch",
                              "fold_counts", "window_counts", "files", "pred_distribution"]:
                        if info[k] != do.get(k):
                            diffs[k] = [info[k], do.get(k)]
                    if abs(info["max_prob_sum_dev"] - do.get("max_prob_sum_dev", -1)) > 1e-15:
                        diffs["max_prob_sum_dev"] = [info["max_prob_sum_dev"], do.get("max_prob_sum_dev")]
                if diffs:
                    errors.append({"model": m, "seed": seed, "diffs": diffs})
                if set(info["pred_distribution"]) != {"0", "1", "2", "3", "4"}:
                    errors.append({"model": m, "seed": seed, "classes_missing": sorted(info["pred_distribution"])})
                if m in ("A", "B", "P", "N"):
                    if info["n"] != 704192:
                        errors.append({"model": m, "seed": seed, "rows": info["n"]})
                else:
                    if file_rows[f"{m}/{seed}"] != [227699, 476493]:
                        errors.append({"model": m, "seed": seed, "fold_file_rows": file_rows[f"{m}/{seed}"]})
                preds[seed][m] = d["pred"].to_numpy(dtype=np.int64)
                if m in ("A", "A0"):
                    probs[seed][m] = d[PROBS].to_numpy(dtype=np.float64)
                max_sum_dev = max(max_sum_dev, info["max_prob_sum_dev"])
                infos.append({"model": m, "seed": seed, "max_prob_sum_dev": info["max_prob_sum_dev"], "n": info["n"]})
                checked += 1
            except Exception as e:  # noqa: BLE001
                errors.append({"model": m, "seed": seed, "error": f"{type(e).__name__}: {e}"})
    S["preds"] = preds; S["probs"] = probs
    overall_ok = (al.get("all_unique") is True and al.get("missing_total") == 0 and al.get("extra_total") == 0
                  and al.get("duplicate_total") == 0 and al.get("field_mismatch_total") == 0
                  and al.get("prob_argmax_mismatch_total") == 0 and al.get("manifest", {}).get("rows") == 704192
                  and al.get("manifest", {}).get("manifest_sha256") == EXPECT["prepared_manifest"])
    ok = (not errors and checked == 21 and overall_ok and len(deliv) == 21 and max_sum_dev <= 1e-5)
    rec("alignment_7models_3seeds", ok,
        "all 21 model/seed combinations (A,B,P,N,A0,A1,Amu x 42,2027,3407) aligned by session+record to M3 manifest: 704,192 rows each; zero missing/extra/duplicate/field mismatches (fold, window_key, avail_window, y, activity, capture_batch); 5 probabilities finite in [0,1], row-sum error <=1e-5, argmax==pred; all 5 classes predicted; A0/A1/Amu merge fold_a (227,699)+fold_b (476,493); matches alignment.json",
        {"models_aligned": 21, "errors": 0, "max_prob_sum_dev": "<=1e-5", "overall_totals": 0},
        {"models_aligned": checked, "errors": errors[:4], "n_errors": len(errors), "max_prob_sum_dev": max_sum_dev,
         "max_prob_sum_dev_from_delivery": max(x["max_prob_sum_dev"] for x in deliv.values()),
         "overall_ok": overall_ok, "deliv_models": len(deliv), "file_rows_sample": {k: file_rows[k] for k in list(file_rows)[:3]}})
    log(f"alignment elapsed; errors={len(errors)}")

# ------------------------------------------------- 3. independent replay
def conn_item(it):
    E = it["edge_index_dict"]
    fh = E[("flow", "to", "host")].detach().cpu().numpy()
    hf = E[("host", "rev_to", "flow")].detach().cpu().numpy()
    fs = E[("flow", "to", "service")].detach().cpu().numpy()
    sf = E[("service", "rev_to", "flow")].detach().cpu().numpy()
    if not np.array_equal(fh, hf[::-1]) or not np.array_equal(fs, sf[::-1]):
        raise RuntimeError("reverse edges are not exact transposes")
    fwd_h = {}; rev_h = {}; h2f = {}
    for f, h in zip(fh[0].tolist(), fh[1].tolist()):
        fwd_h.setdefault(f, set()).add(h); h2f.setdefault(h, set()).add(f)
    for h, f in zip(hf[0].tolist(), hf[1].tolist()):
        rev_h.setdefault(f, set()).add(h)
    fwd_s = {}; rev_s = {}; s2f = {}
    for f, s in zip(fs[0].tolist(), fs[1].tolist()):
        fwd_s.setdefault(f, set()).add(s); s2f.setdefault(s, set()).add(f)
    for s, f in zip(sf[0].tolist(), sf[1].tolist()):
        rev_s.setdefault(f, set()).add(s)
    sup = it["sup_idx"].detach().cpu().numpy().astype(int)
    keys = ["host_nbr_count", "host_fwd_nbr_count", "host_rev_nbr_count", "service_nbr_count",
            "service_fwd_nbr_count", "service_rev_nbr_count", "host_conn_flows", "service_conn_flows",
            "host_conn_other_flows", "service_conn_other_flows"]
    cols = {k: [] for k in keys}
    other_mis = self_mis = 0
    for idx in sup.tolist():
        hfwd = fwd_h.get(idx, set()); hrev = rev_h.get(idx, set()); hu = hfwd | hrev
        hconn = set().union(*[h2f[h] for h in hu]) if hu else set()
        sfwd = fwd_s.get(idx, set()); srev = rev_s.get(idx, set()); su = sfwd | srev
        sconn = set().union(*[s2f[s] for s in su]) if su else set()
        # independent semantics: other flows = connected flows with self removed; self in conn iff fwd edge exists
        h_other = len(hconn - {idx}); s_other = len(sconn - {idx})
        cols["host_nbr_count"].append(len(hu)); cols["host_fwd_nbr_count"].append(len(hfwd))
        cols["host_rev_nbr_count"].append(len(hrev)); cols["service_nbr_count"].append(len(su))
        cols["service_fwd_nbr_count"].append(len(sfwd)); cols["service_rev_nbr_count"].append(len(srev))
        cols["host_conn_flows"].append(len(hconn)); cols["service_conn_flows"].append(len(sconn))
        cols["host_conn_other_flows"].append(h_other); cols["service_conn_other_flows"].append(s_other)
        if h_other != len(hconn) - (1 if idx in hconn else 0) or s_other != len(sconn) - (1 if idx in sconn else 0):
            other_mis += 1
        if (idx in hconn) != (len(hfwd) > 0) or (idx in sconn) != (len(sfwd) > 0):
            self_mis += 1
    arr = {k: np.asarray(v, dtype=np.int32) for k, v in cols.items()}
    arr["n_window_supervised"] = np.full(len(sup), int(it["n_sup"]), dtype=np.int32)
    arr["n_window_context"] = np.full(len(sup), int(it["n_total"]) - int(it["n_sup"]), dtype=np.int32)
    meta = {"rows": len(sup), "transpose_ok": True, "other_mismatch": other_mis, "self_rule_mismatch": self_mis}
    return arr, meta

def section_replay(S):
    log("\n== 3. Independent replay of 3 fold_b A weights + flow diagnostics ==")
    import torch
    from scripts.p2 import g3_122d as gm
    from scripts.p2 import g3_diagnostics as gd
    data, man_g = gm.load()
    man = S["man"]
    man_ok = all(np.array_equal(man_g[c].astype(str).to_numpy() if c not in ("record", "y", "oof_order", "target_order", "n_window_nodes", "n_window_supervised")
                                else man_g[c].to_numpy(), man[c].astype(str).to_numpy() if c not in ("record", "y", "oof_order", "target_order", "n_window_nodes", "n_window_supervised") else man[c].to_numpy())
                 for c in ["session", "record", "fold", "window_key", "avail_window", "y", "activity", "capture_batch", "oof_order", "target_order", "n_window_nodes", "n_window_supervised"])
    bound = gm.read(R / "bound.json")
    digest = bound["input_digests"]["fold_b"]
    v = gd.adapter.build_verified_views(gm.VIEW, data, "fold_b", bound)
    views_digest = v["combined_digest"]
    items = gm.trainer._prepare_items(v["views_val"], "gat")
    ns = sum(int(it["n_sup"]) for it in items); nt = sum(int(it["n_total"]) for it in items); ctx = nt - ns
    fb_man = S["fb_man"]; hulk_windows = S["hulk_windows"]; hulk_set = set(hulk_windows)
    win_ok = True
    for it in items:
        w = str(it["window_key"])
        if int(it["n_sup"]) != int(fb_man.loc[fb_man.window_key == w, "n_window_supervised"].iloc[0]):
            win_ok = False
        if int(it["n_total"]) != int(fb_man.loc[fb_man.window_key == w, "n_window_nodes"].iloc[0]):
            win_ok = False
        if str(it["window_key"]) not in set(fb_man.window_key):
            win_ok = False
    item_keys = [str(it["window_key"]) for it in items]
    item_ok = (len(items) == 142 and sorted(item_keys) == sorted(set(fb_man.window_key)) and win_ok
               and ns == 476493 and nt == 523249 and ctx == 46756)
    rec("replay_inputs_and_views", item_ok and man_ok and views_digest == digest,
        "gm.load() manifest equals M3 manifest; bound fold_b input digest 53edb3a2… recomputed by verified views; 142 fold_b windows; supervised 476,493 + context 46,756 = 523,249; per-window n_sup/n_total equal manifest; keys per window equal manifest",
        {"items": 142, "n_sup": 476493, "context": 46756, "digest": "53edb3a2"},
        {"items": len(items), "n_sup": ns, "n_total": nt, "context": ctx, "digest": views_digest[:8], "man_ok": bool(man_ok), "win_ok": bool(win_ok), "items_sorted_ok": sorted(item_keys) == sorted(set(fb_man.window_key))})

    fd = pd.read_parquet(OUT / "flow_diagnostics.parquet")
    fd_shape = fd.shape
    fd_cols = list(fd.columns)
    fd_keys_unique = not fd.duplicated(["seed", "session", "record"]).any()
    fd_seed_counts = fd["seed"].value_counts().to_dict()

    rj = lj(OUT / "replay.json")
    rj_map = {x["seed"]: x for x in rj["seed_details"]}
    rj_ok = (rj.get("all_passed") is True and rj.get("fold") == "fold_b" and rj.get("replay_weights") == 3
             and set(rj_map) == set(SEEDS) and rj.get("rows") == "3 seeds x 476,493 = 1,429,479")
    fb_pos = S["fb_pos"]
    preds = S["preds"]; probs = S["probs"]
    fd_bad = {}; fd_max = {}; fd_rows = 0
    replay_stats = []; ours = []; conn_meta = {"transpose_ok": True, "other_mismatch": 0, "self_rule_mismatch": 0, "rows": 0}
    conns_all = []
    for it in items:
        a_, m_ = conn_item(it)
        conns_all.append((a_, m_))
        conn_meta["other_mismatch"] += m_["other_mismatch"]
        conn_meta["self_rule_mismatch"] += m_["self_rule_mismatch"]
        conn_meta["rows"] += m_["rows"]
    t_rep = time.time()
    for seed in SEEDS:
        ps = gm.paths("A", "fold_b", seed)
        wsha = sha(ps["weights"])
        verified = gm.read(ps["verified"])
        w_ok = (wsha == WEXP[seed] and wsha == verified["hashes"]["weights"] and wsha == rj_map[seed]["weight_sha256"])
        model = gm.reload_model("A", "fold_b", seed)
        parts = []
        with torch.inference_mode():
            for it, (conn_arr, _conn_m) in zip(items, conns_all):
                out, f, g_, z, inc = model(it["x_dict"], it["edge_index_dict"], True)
                sup = it["sup_idx"]
                out_s = out[sup]; f_s = f[sup]; g_s = g_[sup]; z_s = z[sup]; inc_s = inc[sup]
                logits0 = model.head(f_s)
                pA = torch.softmax(out_s, dim=1); pA0 = torch.softmax(logits0, dim=1)
                margin_A = out_s[:, 0] - out_s[:, 1:].max(dim=1).values
                margin_A0 = logits0[:, 0] - logits0[:, 1:].max(dim=1).values
                topA = torch.topk(out_s, 2, dim=1).values; topA0 = torch.topk(logits0, 2, dim=1).values
                gapA = topA[:, 0] - topA[:, 1]; gapA0 = topA0[:, 0] - topA0[:, 1]
                r_s = z_s * g_s
                nf = torch.linalg.vector_norm(f_s, dim=1); ng = torch.linalg.vector_norm(g_s, dim=1)
                nr = torch.linalg.vector_norm(r_s, dim=1)
                keys = it["keys"]
                d = {
                    "session": [str(k[0]) for k in keys], "record": [int(k[1]) for k in keys],
                    "p_Normal_A": pA[:, 0].cpu().numpy().astype(np.float64),
                    "p_Normal_A0": pA0[:, 0].cpu().numpy().astype(np.float64),
                    "margin_A": margin_A.cpu().numpy().astype(np.float64),
                    "margin_A0": margin_A0.cpu().numpy().astype(np.float64),
                    "logit_gap_A": gapA.cpu().numpy().astype(np.float64),
                    "logit_gap_A0": gapA0.cpu().numpy().astype(np.float64),
                    "tie_A": (gapA <= 1e-12).cpu().numpy(), "tie_A0": (gapA0 <= 1e-12).cpu().numpy(),
                    "z_mean": z_s.mean(dim=1).cpu().numpy().astype(np.float32),
                    "z_low_frac": (z_s <= 0.05).float().mean(dim=1).cpu().numpy().astype(np.float32),
                    "z_high_frac": (z_s >= 0.95).float().mean(dim=1).cpu().numpy().astype(np.float32),
                    "z_all_low": (z_s <= 0.05).all(dim=1).cpu().numpy(),
                    "norm_f": nf.cpu().numpy().astype(np.float32), "norm_g": ng.cpu().numpy().astype(np.float32),
                    "norm_r": nr.cpu().numpy().astype(np.float32),
                    "ratio_r_f": (nr / (nf + 1e-8)).cpu().numpy().astype(np.float32),
                    "incoming": inc_s.cpu().numpy().astype(bool),
                    "pred_replay_A": out_s.argmax(dim=1).cpu().numpy().astype(np.int64),
                    "pred_replay_A0": logits0.argmax(dim=1).cpu().numpy().astype(np.int64),
                }
                for i in range(5):
                    d[f"_rA_{i}"] = pA[:, i].cpu().numpy().astype(np.float64)
                    d[f"_rA0_{i}"] = pA0[:, i].cpu().numpy().astype(np.float64)
                for k, vv in conn_arr.items():
                    d[k] = vv
                parts.append(pd.DataFrame(d))
        rep = pd.concat(parts, ignore_index=True)
        rep["session"] = rep.session.astype(str); rep["record"] = rep.record.astype(int)
        fb_keys = pd.MultiIndex.from_frame(fb_man[["session", "record"]])
        rep = rep.set_index(["session", "record"]).reindex(fb_keys)
        if rep["p_Normal_A"].isna().any():
            raise RuntimeError(f"replay missing keys seed {seed}")
        rep = rep.reset_index()
        key_ok = (len(rep) == len(fb_man)
                  and (rep["session"].astype(str).to_numpy() == fb_man["session"].astype(str).to_numpy()).all()
                  and (rep["record"].astype(int).to_numpy() == fb_man["record"].astype(int).to_numpy()).all())
        # attach manifest metadata
        for c in ["fold", "window_key", "avail_window", "y", "activity", "capture_batch", "oof_order", "target_order"]:
            rep[c] = fb_man[c].to_numpy()
        rep["seed"] = seed
        # replay vs history (A and A0 full 5-class probabilities)
        histA = probs[seed]["A"][fb_pos]; histA0 = probs[seed]["A0"][fb_pos]
        rA_full = rep[[f"_rA_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
        rA0_full = rep[[f"_rA0_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
        dA = float(np.abs(rA_full - histA).max()); dA0 = float(np.abs(rA0_full - histA0).max())
        flipsA = int((rA_full.argmax(1) != preds[seed]["A"][fb_pos]).sum())
        flipsA0 = int((rA0_full.argmax(1) != preds[seed]["A0"][fb_pos]).sum())
        # p_Normal / preds consistency
        pA_ok = bool(np.abs(rA_full.sum(1) - 1).max() <= 1e-5 and np.abs(rA0_full.sum(1) - 1).max() <= 1e-5)
        hist_match_A = int((rep["pred_replay_A"].to_numpy() != preds[seed]["A"][fb_pos]).sum())
        hist_match_A0 = int((rep["pred_replay_A0"].to_numpy() != preds[seed]["A0"][fb_pos]).sum())
        # outcome + groups + derived
        yv = fb_man["y"].to_numpy(dtype=int); a0 = preds[seed]["A0"][fb_pos]; a1 = preds[seed]["A"][fb_pos]
        attack = yv > 0
        out = np.empty(len(yv), dtype=object)
        out[attack & (a0 != 0) & (a1 == 0)] = "new_miss"
        out[attack & (a0 != 0) & (a1 != 0)] = "always_detected"
        out[attack & (a0 == 0) & (a1 != 0)] = "rescued_miss"
        out[attack & (a0 == 0) & (a1 == 0)] = "always_miss"
        nrm = ~attack
        out[nrm & (a0 == 0) & (a1 == 0)] = "always_normal"
        out[nrm & (a0 == 0) & (a1 != 0)] = "new_fp"
        out[nrm & (a0 != 0) & (a1 == 0)] = "eliminated_fp"
        out[nrm & (a0 != 0) & (a1 != 0)] = "always_fp"
        wgroups = np.array(["key2_1059" if w == KEY2[0] else "key2_1100" if w == KEY2[1] else
                            ("hulk_other16" if w in hulk_set else "non_hulk124") for w in fb_man["window_key"].astype(str)])
        ours_cols = {
            "session": rep["session"].astype(str).to_numpy(), "record": rep["record"].astype(int).to_numpy(),
            "p_Normal_A": rep["p_Normal_A"].to_numpy(dtype=np.float64), "p_Normal_A0": rep["p_Normal_A0"].to_numpy(dtype=np.float64),
            "margin_A": rep["margin_A"].to_numpy(dtype=np.float64), "margin_A0": rep["margin_A0"].to_numpy(dtype=np.float64),
            "logit_gap_A": rep["logit_gap_A"].to_numpy(dtype=np.float64), "logit_gap_A0": rep["logit_gap_A0"].to_numpy(dtype=np.float64),
            "tie_A": rep["tie_A"].to_numpy(dtype=bool), "tie_A0": rep["tie_A0"].to_numpy(dtype=bool),
            "z_mean": rep["z_mean"].to_numpy(dtype=np.float32), "z_low_frac": rep["z_low_frac"].to_numpy(dtype=np.float32),
            "z_high_frac": rep["z_high_frac"].to_numpy(dtype=np.float32), "z_all_low": rep["z_all_low"].to_numpy(dtype=bool),
            "norm_f": rep["norm_f"].to_numpy(dtype=np.float32), "norm_g": rep["norm_g"].to_numpy(dtype=np.float32),
            "norm_r": rep["norm_r"].to_numpy(dtype=np.float32), "ratio_r_f": rep["ratio_r_f"].to_numpy(dtype=np.float32),
            "incoming": rep["incoming"].to_numpy(dtype=bool),
            "pred_replay_A": rep["pred_replay_A"].to_numpy(dtype=np.int64), "pred_replay_A0": rep["pred_replay_A0"].to_numpy(dtype=np.int64),
            "fold": fb_man["fold"].astype(str).to_numpy(), "window_key": fb_man["window_key"].astype(str).to_numpy(),
            "avail_window": fb_man["avail_window"].astype(str).to_numpy(), "y": fb_man["y"].to_numpy(dtype=np.int64),
            "activity": fb_man["activity"].astype(str).to_numpy(), "capture_batch": fb_man["capture_batch"].astype(str).to_numpy(),
            "oof_order": fb_man["oof_order"].to_numpy(dtype=np.int64), "target_order": fb_man["target_order"].to_numpy(dtype=np.int64),
            "seed": np.full(len(yv), seed, dtype=np.int64),
            "window_group": wgroups,
            "is_key2": np.isin(fb_man["window_key"].astype(str).to_numpy(), KEY2),
            "is_hulk_window": fb_man["window_key"].astype(str).isin(hulk_set).to_numpy(),
            "is_hulk": (fb_man["activity"].astype(str).to_numpy() == "DoS Hulk"),
            "A0A_outcome": out,
            "group_type": np.where(attack, "attack", "normal"),
            "d_pnormal_A_minus_A0": (rep["p_Normal_A"] - rep["p_Normal_A0"]).to_numpy(dtype=np.float64),
            "d_margin_A_minus_A0": (rep["margin_A"] - rep["margin_A0"]).to_numpy(dtype=np.float64),
        }
        for m in MODELS:
            ours_cols[f"pred_{m}"] = preds[seed][m][fb_pos]
        for k in ["host_nbr_count", "host_fwd_nbr_count", "host_rev_nbr_count", "service_nbr_count",
                  "service_fwd_nbr_count", "service_rev_nbr_count", "host_conn_flows", "service_conn_flows",
                  "host_conn_other_flows", "service_conn_other_flows", "n_window_supervised", "n_window_context"]:
            ours_cols[k] = rep[k].to_numpy()
        ds = fd[fd["seed"] == seed].sort_values("oof_order", kind="stable").reset_index(drop=True)
        order_ok = len(ds) == len(fb_man) and np.array_equal(ds["oof_order"].to_numpy(), fb_man["oof_order"].to_numpy()) \
            and np.array_equal(ds["session"].astype(str).to_numpy(), fb_man["session"].astype(str).to_numpy()) \
            and np.array_equal(ds["record"].astype(int).to_numpy(), fb_man["record"].to_numpy())
        fd_rows += len(ds)
        if not order_ok:
            fd_bad[f"seed{seed}_order"] = "delivered fd order/keys differ from manifest fold_b order"
        for c in fd_cols:
            if c not in ours_cols:
                fd_bad[f"{c}_missing_in_ours"] = True
                continue
            ours_v = ours_cols[c]; del_v = ds[c].to_numpy()
            if del_v.dtype.kind in "fi":
                # float columns: exact for integers; tolerance for floats
                if c in ("host_nbr_count", "host_fwd_nbr_count", "host_rev_nbr_count", "service_nbr_count",
                         "service_fwd_nbr_count", "service_rev_nbr_count", "host_conn_flows", "service_conn_flows",
                         "host_conn_other_flows", "service_conn_other_flows", "n_window_supervised", "n_window_context",
                         "oof_order", "target_order", "record", "seed", "y"):
                    okc = np.array_equal(ours_v.astype(np.int64), del_v.astype(np.int64))
                    if not okc:
                        fd_bad[c] = fd_bad.get(c, 0) + int((ours_v.astype(np.int64) != del_v.astype(np.int64)).sum())
                elif c in ("pred_replay_A", "pred_replay_A0", "pred_A", "pred_B", "pred_P", "pred_N", "pred_A0", "pred_A1", "pred_Amu"):
                    okc = np.array_equal(ours_v.astype(np.int64), del_v.astype(np.int64))
                    if not okc:
                        fd_bad[c] = fd_bad.get(c, 0) + int((ours_v.astype(np.int64) != del_v.astype(np.int64)).sum())
                else:
                    tol = 1e-5 if c in ("z_mean", "z_low_frac", "z_high_frac", "norm_f", "norm_g", "norm_r", "ratio_r_f") else 1e-6
                    dd = np.abs(ours_v.astype(np.float64) - del_v.astype(np.float64))
                    mx = float(dd.max()) if len(dd) else 0.0
                    fd_max[c] = max(fd_max.get(c, 0.0), mx)
                    if mx > tol:
                        fd_bad[c] = fd_bad.get(c, 0) + int((dd > tol).sum())
            elif del_v.dtype.kind == "b":
                if not np.array_equal(ours_v.astype(bool), del_v.astype(bool)):
                    fd_bad[c] = fd_bad.get(c, 0) + int((ours_v.astype(bool) != del_v.astype(bool)).sum())
            else:
                if not np.array_equal(ours_v.astype(str), del_v.astype(str)):
                    fd_bad[c] = fd_bad.get(c, 0) + int((ours_v.astype(str) != del_v.astype(str)).sum())
        # extra consistency checks
        tieA = int(rep["tie_A"].sum()); tieA0 = int(rep["tie_A0"].sum())
        inc_false = int((~rep["incoming"].to_numpy(dtype=bool)).sum())
        margin_sign_A = int(((rep["margin_A"].to_numpy() > 0) != (rep["pred_replay_A"].to_numpy() == 0)).sum())
        margin_sign_A0 = int(((rep["margin_A0"].to_numpy() > 0) != (rep["pred_replay_A0"].to_numpy() == 0)).sum())
        no_inc = int((~rep["incoming"].to_numpy(dtype=bool)).sum())
        replay_stats.append({
            "seed": seed, "weight_sha256": wsha, "weight_ok": w_ok, "input_digest": digest,
            "replay_A_max_abs_prob_diff": dA, "replay_A0_max_abs_prob_diff": dA0,
            "replay_A_flips": flipsA, "replay_A0_flips": flipsA0,
            "tie_A": tieA, "tie_A0": tieA0, "no_incoming": no_inc, "n_supervised": len(rep),
            "key_ok": bool(key_ok), "order_ok": bool(order_ok), "prob_rows_ok": pA_ok,
            "hist_pred_mismatch_A": hist_match_A, "hist_pred_mismatch_A0": hist_match_A0,
            "margin_sign_mismatch_A": margin_sign_A, "margin_sign_mismatch_A0": margin_sign_A0,
            "rj": rj_map[seed], "w_verified": verified.get("passed") is True,
        })
        # slim frame for group/cross-seed summaries
        ours.append(pd.DataFrame({
            "seed": np.full(len(yv), seed, dtype=np.int64), "session": fb_man["session"].astype(str).to_numpy(),
            "record": fb_man["record"].to_numpy(), "oof_order": fb_man["oof_order"].to_numpy(),
            "pred_A0": a0, "pred_A": a1, "p_Normal_A0": rep["p_Normal_A0"].to_numpy(dtype=np.float64),
            "p_Normal_A": rep["p_Normal_A"].to_numpy(dtype=np.float64),
            "margin_A0": rep["margin_A0"].to_numpy(dtype=np.float64), "margin_A": rep["margin_A"].to_numpy(dtype=np.float64),
            "z_mean": rep["z_mean"].to_numpy(dtype=np.float32), "z_low_frac": rep["z_low_frac"].to_numpy(dtype=np.float32),
            "z_high_frac": rep["z_high_frac"].to_numpy(dtype=np.float32), "norm_f": rep["norm_f"].to_numpy(dtype=np.float32),
            "norm_g": rep["norm_g"].to_numpy(dtype=np.float32), "norm_r": rep["norm_r"].to_numpy(dtype=np.float32),
            "ratio_r_f": rep["ratio_r_f"].to_numpy(dtype=np.float32),
            "d_pnormal_A_minus_A0": (rep["p_Normal_A"] - rep["p_Normal_A0"]).to_numpy(dtype=np.float64),
            "d_margin_A_minus_A0": (rep["margin_A"] - rep["margin_A0"]).to_numpy(dtype=np.float64),
            "host_conn_flows": rep["host_conn_flows"].to_numpy(), "service_conn_flows": rep["service_conn_flows"].to_numpy(),
            "host_nbr_count": rep["host_nbr_count"].to_numpy(), "service_nbr_count": rep["service_nbr_count"].to_numpy(),
            "n_window_supervised": rep["n_window_supervised"].to_numpy(), "n_window_context": rep["n_window_context"].to_numpy(),
            "window_key": fb_man["window_key"].astype(str).to_numpy(), "activity": fb_man["activity"].astype(str).to_numpy(),
            "y": fb_man["y"].to_numpy(dtype=np.int64), "is_hulk": (fb_man["activity"].astype(str).to_numpy() == "DoS Hulk"),
            "is_hulk_window": fb_man["window_key"].astype(str).isin(hulk_set).to_numpy(),
            "is_key2": np.isin(fb_man["window_key"].astype(str).to_numpy(), KEY2),
            "window_group": wgroups, "A0A_outcome": out, "group_type": np.where(attack, "attack", "normal"),
        }))
        log(f"  seed {seed}: replay A diff {dA:.3g}, A0 diff {dA0:.3g}, flips {flipsA}/{flipsA0}, tie {tieA}/{tieA0}, no_incoming {no_inc}; t={time.time()-t_rep:.1f}s")
    S["ours"] = pd.concat(ours, ignore_index=True)
    S["replay_stats"] = replay_stats
    S["fd_stats"] = {"shape": list(fd_shape), "cols": len(fd_cols), "unique": bool(fd_keys_unique),
                     "seed_counts": {int(k): int(v) for k, v in fd_seed_counts.items()}, "rows_compared": fd_rows,
                     "bad": fd_bad, "max_abs_diff": fd_max}
    del fd
    # ---- check: replay weights and evidence
    rj_fields_ok = all(
        abs(x["replay_A_max_abs_prob_diff"] - rj_map[x["seed"]]["replay_A_max_abs_prob_diff"]) <= 1e-12
        and abs(x["replay_A0_max_abs_prob_diff"] - rj_map[x["seed"]]["replay_A0_max_abs_prob_diff"]) <= 1e-12
        and x["replay_A_flips"] == rj_map[x["seed"]]["replay_A_flips"] == 0
        and x["replay_A0_flips"] == rj_map[x["seed"]]["replay_A0_flips"] == 0
        and rj_map[x["seed"]]["n_items"] == 142 and rj_map[x["seed"]]["n_supervised"] == 476493
        and rj_map[x["seed"]]["tie_A_count"] == 0 and rj_map[x["seed"]]["tie_A0_count"] == 0
        and rj_map[x["seed"]]["no_incoming_supervised"] == 0
        and rj_map[x["seed"]]["A1_Amu_historical_alignment_verified"] is True
        and rj_map[x["seed"]]["input_digest"] == digest and x["weight_ok"] and x["w_verified"]
        for x in replay_stats)
    ok_rep = (rj_ok and rj_fields_ok and all(x["weight_ok"] for x in replay_stats)
              and all(x["key_ok"] and x["order_ok"] and x["prob_rows_ok"] for x in replay_stats)
              and all(x["replay_A_max_abs_prob_diff"] <= 1e-5 and x["replay_A0_max_abs_prob_diff"] <= 1e-5 for x in replay_stats)
              and all(x["replay_A_flips"] == 0 and x["replay_A0_flips"] == 0 for x in replay_stats)
              and all(x["tie_A"] == 0 and x["tie_A0"] == 0 and x["no_incoming"] == 0 for x in replay_stats)
              and all(x["hist_pred_mismatch_A"] == 0 and x["hist_pred_mismatch_A0"] == 0 for x in replay_stats)
              and all(x["margin_sign_mismatch_A"] == 0 and x["margin_sign_mismatch_A0"] == 0 for x in replay_stats))
    rec("replay_three_A_weights", ok_rep,
        "three fold_b A weights replayed in CPU eval/inference_mode from frozen reload logic: weight SHA-256 42 31f3add8…, 2027 a730b38b…, 3407 1184cc65…; A and A0 (forced z=0) full 5-class probabilities vs history max abs diff 0.0 (<=1e-5), flips 0; 1,429,479 rows; ties 0; no-incoming 0; hist preds equal; margin sign matches argmax; replay.json fields agree; A1/Amu historical predictions aligned (not replayed)",
        {"weights": 3, "max_prob_diff": 0.0, "flips": 0, "ties": 0, "no_incoming": 0, "rows": 1429479},
        {"details": [{k: x[k] for k in ["seed", "weight_sha256", "replay_A_max_abs_prob_diff", "replay_A0_max_abs_prob_diff", "replay_A_flips", "replay_A0_flips", "tie_A", "tie_A0", "no_incoming", "n_supervised", "key_ok", "order_ok", "hist_pred_mismatch_A", "hist_pred_mismatch_A0", "margin_sign_mismatch_A", "margin_sign_mismatch_A0"]} for x in replay_stats], "rj_ok": bool(rj_ok), "rj_fields_ok": bool(rj_fields_ok)})

    # ---- check: flow diagnostics
    maxf = {k: round(v, 9) for k, v in sorted(S["fd_stats"]["max_abs_diff"].items())}
    ok_fd = (fd_shape == (1429479, 57) and fd_keys_unique and fd_seed_counts == {42: 476493, 2027: 476493, 3407: 476493}
             and fd_rows == 1429479 and not S["fd_stats"]["bad"]
             and conn_meta["other_mismatch"] == 0 and conn_meta["self_rule_mismatch"] == 0
             and all(x["order_ok"] for x in replay_stats))
    rec("flow_diagnostics_rows_and_columns", ok_fd,
        "flow_diagnostics.parquet 1,429,479 rows = 3 x 476,493 fold_b keys; one row per seed/key; 57 columns recomputed independently from replay+manifest with zero mismatches: replay probabilities/margins/gaps/ties, gate stats (z_mean, low/high fraction, all-low), norms and ratio, incoming (all true), replay preds, all 7 preds, manifest fields, window groups, outcomes, d_pnormal/d_margin; host/service connectivity counts (fwd/rev transpose, deduplicated union, other-flows = conn minus self, self rule) match; n_window_supervised sum 476,493, context sum 46,756; delivered dtype/float32 tolerances respected",
        {"shape": [1429479, 57], "per_seed": 476493, "bad_columns": {}, "conn_other_mismatch": 0, "conn_self_mismatch": 0},
        {"shape": list(fd_shape), "seed_counts": S["fd_stats"]["seed_counts"], "rows_compared": fd_rows,
         "bad_columns": S["fd_stats"]["bad"], "conn_meta": {k: conn_meta[k] for k in ["transpose_ok", "other_mismatch", "self_rule_mismatch", "rows"]},
         "max_abs_diff_sample": {k: maxf[k] for k in list(maxf)[:10]}})

# ------------------------------------------------- 4. four-cell paired counts
def safe_rate(num, den):
    return (float(num) / float(den)) if den else None

def build_pairs_expected(S):
    y = S["y"]; act = S["activity"]; fold = S["fold"]; win = S["win"]; preds = S["preds"]
    acts = sorted(set(act.tolist()))
    hulk_set = set(S["hulk_windows"])
    def wg_of(w):
        return "key2_1059" if w == KEY2[0] else "key2_1100" if w == KEY2[1] else ("hulk_other16" if w in hulk_set else "non_hulk124")
    fbpos = S["fb_pos"]; fbw = win[fbpos]
    wins = sorted(set(fbw.tolist()))
    rows = []
    for seed in SEEDS:
        for old, new in PAIRS:
            po = preds[seed][old]; pn = preds[seed][new]
            atk = y > 0
            ob = np.where(atk, po == 0, po != 0); nb = np.where(atk, pn == 0, pn != 0)
            code = np.empty(len(y), dtype=np.int8)
            code[ob & nb] = 0; code[~ob & nb] = 1; code[ob & ~nb] = 2; code[~ob & ~nb] = 3
            old_miss = atk & (po == 0); new_miss = atk & (pn == 0)
            old_fp = (~atk) & (po != 0); new_fp = (~atk) & (pn != 0)
            old_tc = atk & (po != 0) & (po != y); new_tc = atk & (pn != 0) & (pn != y)
            comparison = "same_weight_intervention" if (old in ("A0", "A1", "Amu", "A") and new in ("A0", "A1", "Amu", "A")) else "independent_performance_only"
            def add_idx(idx, scope, fld, w, wg, a, fg, gt):
                if len(idx) == 0:
                    return
                c = np.bincount(code[idx], minlength=4)
                ag = int(c[3]); nbad = int(c[1]); res = int(c[2]); abad = int(c[0])
                bo = abad + res; bn = abad + nbad
                n = int(len(idx))
                rows.append({
                    "pair": f"{old}->{new}", "old_arm": old, "new_arm": new, "comparison_type": comparison,
                    "seed": int(seed), "scope": scope, "fold": fld, "window_key": w, "window_group": wg,
                    "activity": a, "flow_group": fg, "group_type": gt, "n_support": n,
                    "always_good": ag, "new_bad": nbad, "rescued": res, "always_bad": abad,
                    "bad_old": bo, "bad_new": bn, "bad_delta": bn - bo, "new_bad_minus_rescued": nbad - res,
                    "old_miss": int(old_miss[idx].sum()), "new_miss": int(new_miss[idx].sum()),
                    "old_fp": int(old_fp[idx].sum()), "new_fp": int(new_fp[idx].sum()),
                    "old_type_confusion": int(old_tc[idx].sum()), "new_type_confusion": int(new_tc[idx].sum()),
                    "sum4": ag + nbad + res + abad,
                    "conservation_ok": bool(ag + nbad + res + abad == n and nbad - res == bn - bo),
                })
            for scope, sm, fld in [("oof", np.ones(len(y), dtype=bool), ""), ("fold_a", fold == "fold_a", "fold_a"), ("fold_b", fold == "fold_b", "fold_b")]:
                for fg, mask, gt in [("attack_all", sm & atk, "attack"), ("Hulk", sm & (act == "DoS Hulk"), "attack"),
                                     ("attack_other", sm & atk & (act != "DoS Hulk"), "attack"), ("normal", sm & (~atk), "normal")]:
                    add_idx(np.where(mask)[0], scope, fld, "", "", "", fg, gt)
                for a in acts:
                    mask = sm & (act == a)
                    add_idx(np.where(mask)[0], scope, fld, "", "", a, "activity", "normal" if a == "BENIGN" else "attack")
            for w in wins:
                wpos = fbpos[fbw == w]
                wg = wg_of(w)
                for fg, lm, gt in [("attack_all", y[wpos] > 0, "attack"), ("Hulk", act[wpos] == "DoS Hulk", "attack"),
                                   ("attack_other", (y[wpos] > 0) & (act[wpos] != "DoS Hulk"), "attack"), ("normal", y[wpos] == 0, "normal")]:
                    add_idx(wpos[lm], "fold_b_window", "fold_b", w, wg, "", fg, gt)
    return pd.DataFrame(rows)

def validate_paired_independent(df):
    """Independent structural validation of the four-cell table (raises on fault)."""
    req = ["pair", "old_arm", "new_arm", "comparison_type", "seed", "scope", "fold", "window_key", "window_group",
           "activity", "flow_group", "group_type", "n_support", "always_good", "new_bad", "rescued", "always_bad",
           "bad_old", "bad_new", "bad_delta", "new_bad_minus_rescued", "old_miss", "new_miss", "old_fp", "new_fp",
           "old_type_confusion", "new_type_confusion", "sum4", "conservation_ok"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"missing columns {miss}")
    if df.duplicated(["pair", "seed", "scope", "fold", "window_key", "activity", "flow_group"]).any():
        raise ValueError("duplicate key rows")
    for i, r in df.iterrows():
        s4 = int(r["always_good"]) + int(r["new_bad"]) + int(r["rescued"]) + int(r["always_bad"])
        n = int(r["n_support"]); nd = int(r["new_bad"]) - int(r["rescued"])
        if s4 != n or int(r["sum4"]) != s4:
            raise ValueError(f"four-cell sum != support at row {i}")
        if int(r["new_bad_minus_rescued"]) != nd or int(r["bad_delta"]) != int(r["bad_new"]) - int(r["bad_old"]) or nd != int(r["bad_new"]) - int(r["bad_old"]):
            raise ValueError(f"direction identity violated at row {i}")
        if not bool(r["conservation_ok"]):
            raise ValueError(f"conservation flag false at row {i}")
        if r["group_type"] == "attack":
            if int(r["old_miss"]) != int(r["bad_old"]) or int(r["new_miss"]) != int(r["bad_new"]) or int(r["old_fp"]) or int(r["new_fp"]):
                raise ValueError(f"attack row fields inconsistent at row {i}")
            if int(r["old_type_confusion"]) > int(r["always_good"]) + int(r["new_bad"]) or int(r["new_type_confusion"]) > int(r["always_good"]) + int(r["rescued"]):
                raise ValueError(f"attack type-confusion subcount exceeds old/new detected at row {i}")
        elif r["group_type"] == "normal":
            if int(r["old_fp"]) != int(r["bad_old"]) or int(r["new_fp"]) != int(r["bad_new"]) or int(r["old_miss"]) or int(r["new_miss"]):
                raise ValueError(f"normal row fields inconsistent at row {i}")
            if int(r["old_type_confusion"]) or int(r["new_type_confusion"]):
                raise ValueError(f"normal row has type confusion at row {i}")
        else:
            raise ValueError(f"bad group_type at row {i}")

def section_pairs(S):
    log("\n== 4. Four-cell paired counts (A0->A, A1/A, Amu/A, P/N) ==")
    exp = build_pairs_expected(S)
    validate_paired_independent(exp)
    csv = pd.read_csv(OUT / "paired_counts.csv")
    for c in ["fold", "window_key", "window_group", "activity"]:
        csv[c] = csv[c].fillna("").astype(str)
    keys = ["pair", "seed", "scope", "fold", "window_key", "activity", "flow_group"]
    numcols = ["n_support", "always_good", "new_bad", "rescued", "always_bad", "bad_old", "bad_new", "bad_delta",
               "new_bad_minus_rescued", "old_miss", "new_miss", "old_fp", "new_fp", "old_type_confusion",
               "new_type_confusion", "sum4", "conservation_ok"]
    strcols = ["old_arm", "new_arm", "comparison_type", "window_group", "group_type"]
    exp_s = exp.sort_values(keys, kind="stable").reset_index(drop=True)
    csv_s = csv.sort_values(keys, kind="stable").reset_index(drop=True)
    diffs = []
    if len(exp_s) != len(csv_s):
        diffs.append(["row_count", len(exp_s), len(csv_s)])
    if not exp_s[keys].astype(str).equals(csv_s[keys].astype(str)):
        diffs.append(["keys_differ"])
    if not diffs:
        for c in numcols:
            a = exp_s[c].to_numpy(); b = csv_s[c].to_numpy()
            if c == "conservation_ok":
                if not np.array_equal(a.astype(bool), b.astype(bool)):
                    diffs.append([c, int((a.astype(bool) != b.astype(bool)).sum())])
            elif not np.array_equal(a.astype(np.int64), b.astype(np.int64)):
                diffs.append([c, int((a.astype(np.int64) != b.astype(np.int64)).sum())])
        for c in strcols:
            if not np.array_equal(exp_s[c].astype(str).to_numpy(), csv_s[c].astype(str).to_numpy()):
                diffs.append([c, "string"])
        validate_paired_independent(csv_s)
    # ---- acceptance values from independent table
    def agg(old, new, seed, scope, fg, wset=None, group_type=None):
        q = exp[(exp.pair == f"{old}->{new}") & (exp.seed == seed) & (exp.scope == scope) & (exp.flow_group == fg)]
        if wset is not None:
            q = q[q.window_key.isin(wset)]
        if group_type is not None:
            q = q[q.group_type == group_type]
        return q
    huk = S["hulk_windows"]; hset = set(huk)
    acc = []; acc_bad = []
    def ck(name, got, want):
        ok = (list(got) == list(want))
        acc.append({"check": name, "got": list(got), "want": list(want), "ok": ok})
        if not ok:
            acc_bad.append(name)
    for seed in SEEDS:
        q = agg("A0", "A", seed, "fold_b_window", "Hulk", hset)
        ck(f"{seed}_18win_hulk", [int(q.n_support.sum()), int(q.bad_old.sum()), int(q.bad_new.sum()), int(q.new_bad.sum()), int(q.rescued.sum())],
           [154669, EX_18[seed][0], EX_18[seed][1], EX_18[seed][2], EX_18[seed][3]])
        q = agg("A0", "A", seed, "fold_b_window", "Hulk", KEY2)
        ck(f"{seed}_key2_hulk", [int(q.n_support.sum()), int(q.bad_old.sum()), int(q.bad_new.sum())], [29622, EX_K2H[seed][0], EX_K2H[seed][1]])
        q = agg("A0", "A", seed, "fold_b_window", "normal", KEY2)
        ck(f"{seed}_key2_normal", [int(q.n_support.sum()), int(q.bad_old.sum()), int(q.bad_new.sum())], [3004, EX_K2N[seed][0], EX_K2N[seed][1]])
    qa = agg("A0", "A", 42, "oof", "attack_all"); qn = agg("A0", "A", 42, "oof", "normal")
    ck("42_oof_attack", [int(qa.always_good.sum()), int(qa.new_bad.sum()), int(qa.rescued.sum()), int(qa.always_bad.sum())], list(EX_OOF42["attack"]))
    ck("42_oof_normal", [int(qn.always_good.sum()), int(qn.new_bad.sum()), int(qn.rescued.sum()), int(qn.always_bad.sum())], list(EX_OOF42["normal"]))
    q18 = agg("A0", "A", 42, "fold_b_window", "Hulk", hset)
    q18n = agg("A0", "A", 42, "fold_b_window", "normal", hset)
    ck("18win_support_hulk_normal", [int(q18.n_support.sum()), int(q18n.n_support.sum())], [154669, 18158])
    # A1 / Amu miss counts on 3407 key2 Hulk + bidirectional flips (avoid cancellation)
    a1m = agg("A1", "A", 3407, "fold_b_window", "Hulk", KEY2).bad_old.sum(); am = agg("Amu", "A", 3407, "fold_b_window", "Hulk", KEY2).bad_old.sum()
    ck("3407_key2_hulk_A1_Amu_miss", [int(a1m), int(am)], [29622, 29417])
    flip = {}
    for old, new in [("A1", "A"), ("A", "A1"), ("Amu", "A"), ("A", "Amu"), ("A0", "A"), ("A", "A0")]:
        q = agg(old, new, 3407, "fold_b_window", "Hulk", KEY2)
        flip[f"{old}->{new}"] = {"old_bad": int(q.bad_old.sum()), "new_bad": int(q.bad_new.sum()),
                                 "new_bad_cell": int(q.new_bad.sum()), "rescued": int(q.rescued.sum()),
                                 "always_bad": int(q.always_bad.sum()), "always_good": int(q.always_good.sum())}
    # fold_b A0->A for the 42 seed (report)
    fb_atk = agg("A0", "A", 42, "fold_b", "attack_all"); fb_nor = agg("A0", "A", 42, "fold_b", "normal")
    fb42 = {"attack": [int(fb_atk.always_good.sum()), int(fb_atk.new_bad.sum()), int(fb_atk.rescued.sum()), int(fb_atk.always_bad.sum())],
            "normal": [int(fb_nor.always_good.sum()), int(fb_nor.new_bad.sum()), int(fb_nor.rescued.sum()), int(fb_nor.always_bad.sum())]}
    ok = not diffs and not acc_bad
    rec("paired_counts_four_cell", ok,
        "paired_counts.csv (12,069 rows, 9 pairs x 3 seeds x {oof,fold_a,fold_b} overall/activity rows + 142-window x 4 group rows) recomputed independently from raw predictions: every count matches; acceptance: 18-win Hulk A0->A 42 422->2,162 (new 1,746 / rescued 6), 2027 330->9,856 (9,532 / 6), 3407 34->56,904 (56,870 / 0); key2 Hulk 116->689 / 216->2,524 / 33->29,472; key2 normal 583->0 / 330->0 / 198->0; 18-win support 154,669 Hulk + 18,158 normal; 3407 key2 Hulk A1 miss 29,622, Amu miss 29,417; 42 OOF attack 328,162/20,005/181/8,146, normal 320,434/481/26,663/120; type confusion counted separately; conservation and direction identities hold",
        {"rows": 12069, "diffs": [], "acceptance_bad": []},
        {"rows": len(exp_s), "csv_rows": len(csv_s), "diffs": diffs[:6], "acceptance_bad": acc_bad,
         "acceptance": acc, "flips_3407_key2_hulk": flip, "fold_b_42_A0A": fb42})
    log(f"  paired rows expected={len(exp_s)} csv={len(csv_s)} diffs={diffs[:4]}")

# ------------------------------------------------- 5. window rates
def section_window_rates(S):
    log("\n== 5. Window rates (flow vs window weighted) ==")
    y = S["y"]; act = S["activity"]; win = S["win"]; preds = S["preds"]; fbpos = S["fb_pos"]
    huk = S["hulk_windows"]; hset = set(huk)
    yfb = y[fbpos]; actfb = act[fbpos]; winfb = win[fbpos]
    wins = sorted(set(winfb.tolist()))
    per_rows = []
    for seed in SEEDS:
        pA = preds[seed]["A"][fbpos]; pA0 = preds[seed]["A0"][fbpos]
        for w in wins:
            m = winfb == w
            hu = m & (actfb == "DoS Hulk"); no = m & (yfb == 0)
            hs = int(hu.sum()); ns = int(no.sum())
            a_h = int((pA[hu] == 0).sum()); a0_h = int((pA0[hu] == 0).sum())
            a_n = int((pA[no] != 0).sum()); a0_n = int((pA0[no] != 0).sum())
            wg = "key2_1059" if w == KEY2[0] else "key2_1100" if w == KEY2[1] else ("hulk_other16" if w in hset else "non_hulk124")
            per_rows.append({
                "seed": int(seed), "window_key": w, "window_group": wg,
                "hulk_support": hs, "hulk_miss_A": a_h, "hulk_miss_A0": a0_h,
                "hulk_miss_rate_A": safe_rate(a_h, hs), "hulk_miss_rate_A0": safe_rate(a0_h, hs),
                "new_hulk_miss": int((m & (actfb == "DoS Hulk") & (pA0 != 0) & (pA == 0)).sum()),
                "rescued_hulk_miss": int((m & (actfb == "DoS Hulk") & (pA0 == 0) & (pA != 0)).sum()),
                "normal_support": ns, "normal_fp_A": a_n, "normal_fp_A0": a0_n,
                "normal_fp_rate_A": safe_rate(a_n, ns), "normal_fp_rate_A0": safe_rate(a0_n, ns),
                "new_normal_fp": int((m & (yfb == 0) & (pA0 == 0) & (pA != 0)).sum()),
                "eliminated_normal_fp": int((m & (yfb == 0) & (pA0 != 0) & (pA == 0)).sum()),
            })
    per = pd.DataFrame(per_rows)
    # ranges
    ranges = {"fold_b_all142": wins, "hulk18": huk, "key2": KEY2,
              "hulk_other16": [w for w in huk if w not in set(KEY2)],
              "non_hulk124": [w for w in wins if w not in hset]}
    wr_rows = []
    for seed in SEEDS:
        pA = preds[seed]["A"][fbpos]; pA0 = preds[seed]["A0"][fbpos]
        all_h = actfb == "DoS Hulk"; all_n = yfb == 0
        all_hulk_miss_A = int((pA[all_h] == 0).sum())
        all_new_h = int(((pA0[all_h] != 0) & (pA[all_h] == 0)).sum())
        k2 = np.isin(winfb, KEY2)
        k2_h = all_h & k2
        share_all = safe_rate(int((pA[k2_h] == 0).sum()), all_hulk_miss_A)
        share_new = safe_rate(int(((pA0[k2_h] != 0) & (pA[k2_h] == 0)).sum()), all_new_h)
        pdf = per[per.seed == seed]
        for rng, ws in ranges.items():
            wset = set(ws)
            sub = np.isin(winfb, list(wset))
            hu = sub & all_h; no = sub & all_n
            hs = int(hu.sum()); ns = int(no.sum())
            a_h = int((pA[hu] == 0).sum()); a0_h = int((pA0[hu] == 0).sum())
            a_n = int((pA[no] != 0).sum()); a0_n = int((pA0[no] != 0).sum())
            wsub = pdf[pdf.window_key.isin(wset)]
            hv = wsub[wsub.hulk_support > 0]; nv = wsub[wsub.normal_support > 0]
            wr_rows.append({
                "seed": int(seed), "aggregation": "per_seed", "range": rng, "n_windows": len(ws),
                "hulk_support": hs, "hulk_miss_A": a_h, "hulk_miss_A0": a0_h,
                "hulk_flow_miss_rate_A": safe_rate(a_h, hs), "hulk_flow_miss_rate_A0": safe_rate(a0_h, hs),
                "hulk_window_miss_rate_A": (float(hv.hulk_miss_rate_A.mean()) if len(hv) else None),
                "hulk_window_miss_rate_A0": (float(hv.hulk_miss_rate_A0.mean()) if len(hv) else None),
                "hulk_valid_windows": int(len(hv)), "hulk_unsupported_windows": int(len(wsub) - len(hv)),
                "normal_support": ns, "normal_fp_A": a_n, "normal_fp_A0": a0_n,
                "normal_flow_fp_rate_A": safe_rate(a_n, ns), "normal_flow_fp_rate_A0": safe_rate(a0_n, ns),
                "normal_window_fp_rate_A": (float(nv.normal_fp_rate_A.mean()) if len(nv) else None),
                "normal_window_fp_rate_A0": (float(nv.normal_fp_rate_A0.mean()) if len(nv) else None),
                "normal_valid_windows": int(len(nv)), "normal_unsupported_windows": int(len(wsub) - len(nv)),
                "new_hulk_miss": int((hu & (pA0 != 0) & (pA == 0)).sum()),
                "rescued_hulk_miss": int((hu & (pA0 == 0) & (pA != 0)).sum()),
                "new_normal_fp": int((no & (pA0 == 0) & (pA != 0)).sum()),
                "eliminated_normal_fp": int((no & (pA0 != 0) & (pA == 0)).sum()),
                "key2_share_of_A_hulk_miss": (share_all if rng in ("fold_b_all142", "hulk18") else None),
                "key2_share_of_new_hulk_miss": (share_new if rng in ("fold_b_all142", "hulk18") else None),
            })
    wr = pd.DataFrame(wr_rows)
    num_wr = [c for c in wr.columns if c not in ("seed", "aggregation", "range")]
    mean = wr.groupby("range", dropna=False)[num_wr].mean().reset_index()
    mean["seed"] = "mean"; mean["aggregation"] = "mean_of_seeds"
    wr = pd.concat([wr, mean[wr.columns]], ignore_index=True)
    # compare per-window to CSV
    wl_csv = pd.read_csv(OUT / "window_level_rates.csv")
    per_s = per.sort_values(["seed", "window_key"]).reset_index(drop=True)
    wl_s = wl_csv.sort_values(["seed", "window_key"]).reset_index(drop=True)
    diffs = []
    if len(per_s) != len(wl_s):
        diffs.append(["rows", len(per_s), len(wl_s)])
    if not diffs:
        for c in per.columns:
            if c in ("window_key", "window_group"):
                if not np.array_equal(per_s[c].astype(str).to_numpy(), wl_s[c].astype(str).to_numpy()):
                    diffs.append([c, "str"])
            elif c == "seed":
                if not np.array_equal(per_s[c].astype(int).to_numpy(), wl_s[c].astype(int).to_numpy()):
                    diffs.append([c, "seed"])
            elif per_s[c].dtype.kind in "fi":
                a = per_s[c].to_numpy(dtype=np.float64); b = wl_s[c].to_numpy(dtype=np.float64)
                dd = np.abs(a - b); mx = float(np.nanmax(dd)) if len(dd) else 0.0
                if np.isnan(a).any() or np.isnan(b).any():
                    if not np.array_equal(np.isnan(a), np.isnan(b)):
                        diffs.append([c, "nan_pattern"])
                if mx > 1e-12:
                    diffs.append([c, mx])
            else:
                if not np.array_equal(per_s[c].astype(str).to_numpy(), wl_s[c].astype(str).to_numpy()):
                    diffs.append([c, "str"])
    # compare window_rates.csv
    wr_csv = pd.read_csv(OUT / "window_rates.csv")
    for c in ["seed"]:
        wr[c] = wr[c].astype(str); wr_csv[c] = wr_csv[c].astype(str)
    wr_s = wr.sort_values(["seed", "range"]).reset_index(drop=True)
    wc_s = wr_csv.sort_values(["seed", "range"]).reset_index(drop=True)
    wr_diffs = []
    if len(wr_s) != len(wc_s):
        wr_diffs.append(["rows", len(wr_s), len(wc_s)])
    if not wr_diffs:
        for c in wr.columns:
            if c in ("aggregation", "range", "seed"):
                if not np.array_equal(wr_s[c].astype(str).to_numpy(), wc_s[c].astype(str).to_numpy()):
                    wr_diffs.append([c, "str"])
            else:
                a = wr_s[c].to_numpy(dtype=np.float64); b = wc_s[c].to_numpy(dtype=np.float64)
                if not np.array_equal(np.isnan(a), np.isnan(b)):
                    wr_diffs.append([c, "nan_pattern"])
                msk = ~np.isnan(a) & ~np.isnan(b)
                mx = float(np.abs(a[msk] - b[msk]).max()) if msk.any() else 0.0
                if mx > 1e-12:
                    wr_diffs.append([c, mx])
    # acceptance checks
    def wrow(seed, rng):
        return wr[(wr.seed.astype(str) == str(seed)) & (wr["range"] == rng)].iloc[0]
    r = wrow(3407, "hulk18")
    acc = []
    acc.append({"check": "3407_hulk18_rates", "got": [float(r.hulk_flow_miss_rate_A), float(r.hulk_window_miss_rate_A)],
                "want": [0.367908242763579, 0.2505760867778462],
                "ok": abs(float(r.hulk_flow_miss_rate_A) - 0.367908242763579) <= 1e-12 and abs(float(r.hulk_window_miss_rate_A) - 0.2505760867778462) <= 1e-12})
    r142 = wrow(3407, "fold_b_all142")
    acc.append({"check": "3407_fold_b_all142_valid_unsupported", "got": [int(r142.hulk_valid_windows), int(r142.hulk_unsupported_windows), int(r142.normal_valid_windows), int(r142.normal_unsupported_windows)],
                "want": [18, 124, 142, 0], "ok": [int(r142.hulk_valid_windows), int(r142.hulk_unsupported_windows), int(r142.normal_valid_windows), int(r142.normal_unsupported_windows)] == [18, 124, 142, 0]})
    acc.append({"check": "3407_hulk18_valid_unsupported", "got": [int(r.hulk_valid_windows), int(r.hulk_unsupported_windows), int(r.normal_valid_windows), int(r.normal_unsupported_windows)],
                "want": [18, 0, 18, 0], "ok": [int(r.hulk_valid_windows), int(r.hulk_unsupported_windows), int(r.normal_valid_windows), int(r.normal_unsupported_windows)] == [18, 0, 18, 0]})
    # 18 windows composition and supports
    h18m = np.isin(winfb, huk)
    comp = {"rows": int(h18m.sum()), "hulk": int((h18m & (actfb == "DoS Hulk")).sum()), "normal": int((h18m & (yfb == 0)).sum()),
            "other_attack": int((h18m & (yfb > 0) & (actfb != "DoS Hulk")).sum()),
            "activities": sorted(set(actfb[h18m].tolist()))}
    fb_other = int(((yfb > 0) & (actfb != "DoS Hulk")).sum())
    k2m = np.isin(winfb, KEY2)
    k2comp = {"rows": int(k2m.sum()), "hulk": int((k2m & (actfb == "DoS Hulk")).sum()), "normal": int((k2m & (yfb == 0)).sum()),
              "other_attack": int((k2m & (yfb > 0) & (actfb != "DoS Hulk")).sum())}
    k2shares = {str(seed): {"fold_b_all142": [wrow(seed, "fold_b_all142").key2_share_of_A_hulk_miss, wrow(seed, "fold_b_all142").key2_share_of_new_hulk_miss],
                            "hulk18": [wrow(seed, "hulk18").key2_share_of_A_hulk_miss, wrow(seed, "hulk18").key2_share_of_new_hulk_miss]} for seed in SEEDS}
    comp_ok = (comp["rows"] == 172827 and comp["hulk"] == 154669 and comp["normal"] == 18158 and comp["other_attack"] == 0
               and comp["activities"] == ["BENIGN", "DoS Hulk"] and fb_other == 156030
               and k2comp == {"rows": 32626, "hulk": 29622, "normal": 3004, "other_attack": 0})
    ok = not diffs and not wr_diffs and all(a["ok"] for a in acc) and comp_ok
    rec("window_rates_flow_vs_window", ok,
        "window_level_rates.csv 426 rows (3 seeds x 142 fold_b windows) and window_rates.csv 20 rows (3 seeds + mean x 5 ranges) recomputed: every field matches; 3407 hulk18 Hulk flow-weighted miss 0.367908242763579, window-weighted 0.2505760867778462; valid 18 / unsupported 124 Hulk, valid 142 / unsupported 0 normal; 18 windows contain only DoS Hulk (154,669) + BENIGN (18,158), no other attacks; fold_b other attacks 156,030; both key windows 29,622 Hulk + 3,004 normal; unsupported Hulk windows NA; key2 contribution shares recomputed",
        {"per_window": 426, "wr": 20, "diffs": [], "acceptance_ok": True},
        {"per_window_diffs": diffs[:6], "wr_diffs": wr_diffs[:6], "acceptance": acc, "hulk18_composition": comp, "key2_composition": k2comp,
         "fold_b_other_attack": fb_other, "k2_shares": k2shares})

# ------------------------------------------------- 6. model metrics
def metric_row(yv, pv):
    atk = yv > 0; n = len(yv); na = int(atk.sum()); nn = n - na
    mis = int((atk & (pv == 0)).sum()); det = int((atk & (pv != 0)).sum())
    tc = int((atk & (pv != 0) & (pv != yv)).sum()); fp = int(((~atk) & (pv != 0)).sum())
    ac = int((atk & (pv == yv)).sum()); nc = int(((~atk) & (pv == 0)).sum()); corr = int((pv == yv).sum())
    cm = np.bincount(5 * yv + pv, minlength=25).reshape(5, 5)
    tp = cm.diagonal(); den = cm.sum(0) + cm.sum(1)
    f1 = np.zeros(5); np.divide(2.0 * tp, den, out=f1, where=den > 0)
    return {"n": n, "attack_support": na, "normal_support": nn, "correct": corr, "attack_detected": det,
            "miss": mis, "type_confusion": tc, "normal_fp": fp, "attack_correct": ac, "normal_correct": nc,
            "macro_f1": float(f1.mean()), "accuracy": corr / n if n else None,
            "anomaly_recall": safe_rate(det, na), "normal_fp_rate": safe_rate(fp, nn),
            "type_confusion_rate": safe_rate(tc, na),
            "sum_conserved": bool(corr + mis + tc + fp == n)}

def section_model_metrics(S):
    log("\n== 6. Model metrics (7 models x 3 seeds x scopes/windows) ==")
    y = S["y"]; fold = S["fold"]; win = S["win"]; preds = S["preds"]; fbpos = S["fb_pos"]
    huk = S["hulk_windows"]; hset = set(huk); wins = sorted(set(win[fbpos].tolist()))
    rows = []
    for seed in SEEDS:
        for m in MODELS:
            pv = preds[seed][m]
            for scope, mask, fld in [("oof", np.ones(len(y), dtype=bool), ""), ("fold_a", fold == "fold_a", "fold_a"), ("fold_b", fold == "fold_b", "fold_b")]:
                st = metric_row(y[mask], pv[mask])
                rows.append({"model": m, "seed": int(seed), "scope": scope, "fold": fld, "window_key": "", "window_group": "", "aggregation": "per_seed", **st})
            for w in wins:
                idx = fbpos[win[fbpos] == w]
                st = metric_row(y[idx], pv[idx])
                wg = "key2_1059" if w == KEY2[0] else "key2_1100" if w == KEY2[1] else ("hulk_other16" if w in hset else "non_hulk124")
                rows.append({"model": m, "seed": int(seed), "scope": "fold_b_window", "fold": "fold_b", "window_key": w, "window_group": wg, "aggregation": "per_seed", **st})
    exp = pd.DataFrame(rows)
    numcols = [c for c in exp.columns if c not in ("model", "seed", "scope", "fold", "window_key", "window_group", "aggregation")]
    mean = exp.groupby(["model", "scope", "fold", "window_key", "window_group"], dropna=False)[numcols].mean().reset_index()
    mean["seed"] = "mean"; mean["aggregation"] = "mean_of_seeds"
    exp_all = pd.concat([exp, mean[exp.columns]], ignore_index=True)
    csv = pd.read_csv(OUT / "model_metrics.csv")
    for d in (exp_all, csv):
        for c in ["fold", "window_key", "window_group"]:
            d[c] = d[c].fillna("").astype(str)
        d["seed"] = d["seed"].astype(str)
    keys = ["model", "seed", "scope", "fold", "window_key", "window_group"]
    e = exp_all.sort_values(keys, kind="stable").reset_index(drop=True)
    c = csv.sort_values(keys, kind="stable").reset_index(drop=True)
    diffs = []
    if len(e) != len(c):
        diffs.append(["rows", len(e), len(c)])
    if not diffs:
        for col in keys:
            if not np.array_equal(e[col].astype(str).to_numpy(), c[col].astype(str).to_numpy()):
                diffs.append([col, "key"])
        for col in numcols:
            if col == "sum_conserved":
                def _b(x):
                    if isinstance(x, str):
                        xl = x.strip().lower()
                        return 1.0 if xl == "true" else (0.0 if xl == "false" else float(x))
                    return float(x)
                a = np.array([_b(x) for x in e[col].tolist()]); b = np.array([_b(x) for x in c[col].tolist()])
            else:
                a = e[col].to_numpy(dtype=np.float64); b = c[col].to_numpy(dtype=np.float64)
            dd = np.abs(a - b)
            if np.isnan(a).any() or np.isnan(b).any():
                if not np.array_equal(np.isnan(a), np.isnan(b)):
                    diffs.append([col, "nan"])
            mx = float(np.nanmax(dd)) if len(dd) else 0.0
            if mx > 1e-9:
                diffs.append([col, mx])
    # acceptance: Hulk18 / key2 misses and Hulk18 normal FP
    def sum_metric(model, seed, metric, wset):
        q = exp[(exp.model == model) & (exp.seed == seed) & (exp.scope == "fold_b_window") & (exp.window_key.isin(list(wset)))]
        return int(q[metric].sum())
    acc = []; acc_bad = []
    for m in MODELS:
        got_h = [sum_metric(m, s, "miss", hset) for s in SEEDS]
        want_h = list(EX_H18_MISS[m])
        acc.append({"check": f"{m}_hulk18_miss", "got": got_h, "want": want_h, "ok": got_h == want_h})
        if got_h != want_h:
            acc_bad.append(f"{m}_hulk18_miss")
        got_k = [sum_metric(m, s, "miss", set(KEY2)) for s in SEEDS]
        want_k = list(EX_K2_MISS[m])
        acc.append({"check": f"{m}_key2_miss", "got": got_k, "want": want_k, "ok": got_k == want_k})
        if got_k != want_k:
            acc_bad.append(f"{m}_key2_miss")
    for m, want in EX_H18_FP.items():
        got = [sum_metric(m, s, "normal_fp", hset) for s in SEEDS]
        acc.append({"check": f"{m}_hulk18_normal_fp", "got": got, "want": list(want), "ok": got == list(want)})
        if got != list(want):
            acc_bad.append(f"{m}_hulk18_normal_fp")
    # overall mean rows (report)
    def mean_row(model, scope):
        q = exp_all[(exp_all.model == model) & (exp_all.scope == scope) & (exp_all.seed == "mean")].iloc[0]
        return {k: (float(q[k]) if k in ("macro_f1", "accuracy", "anomaly_recall", "normal_fp_rate", "type_confusion_rate") else int(round(float(q[k])))) for k in ["macro_f1", "accuracy", "anomaly_recall", "normal_fp_rate", "type_confusion_rate", "miss", "normal_fp", "type_confusion"]}
    overall = {m: {"oof": mean_row(m, "oof"), "fold_b": mean_row(m, "fold_b")} for m in MODELS}
    # OOF miss/FP shift A0 -> A per seed (report for FP benefit vs miss cost)
    def oof_vals(model):
        q = exp[(exp.model == model) & (exp.scope == "oof")].sort_values("seed")
        return {"miss": [int(v) for v in q.miss], "normal_fp": [int(v) for v in q.normal_fp], "type_confusion": [int(v) for v in q.type_confusion]}
    shift = {"A0": oof_vals("A0"), "A": oof_vals("A")}
    ok = not diffs and not acc_bad
    rec("model_metrics_7models", ok,
        "model_metrics.csv 4,060 rows recomputed: 7 models x 3 seeds x {oof, fold_a, fold_b, 142 windows} + mean_of_seeds; all counts/rates/macro-F1/accuracy match; expected Hulk18 misses A0 422/330/34, A 2,162/9,856/56,904, A1 154,322/83,876/120,046, Amu 154,319/44,640/57,136, P 12,051/22/4,993, N 7,732/7,039/56, B 333/3,103/146,523; key2 misses A0 116/216/33, A 689/2,524/29,472, A1 29,622/29,619/29,622, Amu 29,619/25,039/29,417, P 12,049/20/643, N 1,142/1,095/24, B 230/53/24,939; Hulk18 normal FP A0 4,196/2,756/1,841, A 32/39/50, P 56/18/22, N 237/212/118, B 211/77/250; A overall OOF mean macro-F1 0.860422 / recall 0.888532 / normal FPR 0.002198 (matches 122D 86.04% / 88.85% / 0.22%)",
        {"rows": 4060, "diffs": [], "acceptance_bad": []},
        {"rows": len(e), "csv_rows": len(c), "diffs": diffs[:6], "acceptance_bad": acc_bad,
         "overall_mean": overall, "oof_miss_fp": shift})

# ------------------------------------------------- 7. group summary + cross-seed
def section_group_cross(S):
    log("\n== 7. Group summary + cross-seed same-key comparison ==")
    ours = S["ours"]; hulk_set = set(S["hulk_windows"]); key2 = set(KEY2)
    sd_all = ours
    rows = []
    sets = ["fold_b_all", "fold_b_hulk", "hulk18_all_rows", "key2_1059_all_rows", "key2_1100_all_rows",
            "hulk_other16_all_rows", "non_hulk124_all_rows", "fold_b_other_activities",
            "key2_1059_hulk", "key2_1100_hulk", "hulk_other16_hulk"]
    for seed in SEEDS:
        sd = sd_all[sd_all.seed == seed]
        masks = {
            "fold_b_all": np.ones(len(sd), dtype=bool),
            "fold_b_hulk": sd.is_hulk.to_numpy(dtype=bool),
            "hulk18_all_rows": sd.is_hulk_window.to_numpy(dtype=bool),
            "key2_1059_all_rows": (sd.window_key == KEY2[0]).to_numpy(),
            "key2_1100_all_rows": (sd.window_key == KEY2[1]).to_numpy(),
            "hulk_other16_all_rows": (sd.window_group == "hulk_other16").to_numpy(),
            "non_hulk124_all_rows": (sd.window_group == "non_hulk124").to_numpy(),
            "fold_b_other_activities": (sd.activity != "DoS Hulk").to_numpy(),
            "key2_1059_hulk": ((sd.window_key == KEY2[0]) & sd.is_hulk).to_numpy(),
            "key2_1100_hulk": ((sd.window_key == KEY2[1]) & sd.is_hulk).to_numpy(),
            "hulk_other16_hulk": ((sd.window_group == "hulk_other16") & sd.is_hulk).to_numpy(),
        }
        for name in sets:
            sub = sd[masks[name]]
            for outcome in OUTS:
                q = sub[sub.A0A_outcome == outcome]
                for metric in GSM:
                    vals = q[metric].to_numpy(dtype=np.float64)
                    vals = vals[np.isfinite(vals)]
                    n = len(vals)
                    p05, p50, p95 = (np.quantile(vals, [0.05, 0.5, 0.95]).tolist() if n else [None, None, None])
                    rows.append({"seed": str(seed), "aggregation": "per_seed", "analysis_set": name,
                                 "window_key": KEY2[0] if name in ("key2_1059_all_rows", "key2_1059_hulk") else (KEY2[1] if name in ("key2_1100_all_rows", "key2_1100_hulk") else ""),
                                 "outcome_group": outcome, "group_type": GT[outcome], "metric": metric,
                                 "n_rows": int(len(q)), "n_valid": int(n), "p05": p05, "p50": p50, "p95": p95})
    gs_exp = pd.DataFrame(rows)
    num = ["n_rows", "n_valid", "p05", "p50", "p95"]
    mean = gs_exp.groupby(["analysis_set", "window_key", "outcome_group", "group_type", "metric"], dropna=False)[num].mean().reset_index()
    mean["seed"] = "mean"; mean["aggregation"] = "mean_of_seeds"
    mean = mean[["seed", "aggregation", "analysis_set", "window_key", "outcome_group", "group_type", "metric", "n_rows", "n_valid", "p05", "p50", "p95"]]
    gs_exp = pd.concat([gs_exp, mean], ignore_index=True)
    gs_csv = pd.read_csv(OUT / "group_summary.csv")
    for d in (gs_exp, gs_csv):
        d["seed"] = d["seed"].astype(str); d["window_key"] = d["window_key"].fillna("").astype(str)
        for c in ["n_rows", "n_valid"]:
            d[c] = d[c].astype(int)
    keys = ["seed", "aggregation", "analysis_set", "window_key", "outcome_group", "group_type", "metric"]
    e = gs_exp.sort_values(keys, kind="stable").reset_index(drop=True)
    c = gs_csv.sort_values(keys, kind="stable").reset_index(drop=True)
    gs_diffs = []
    if len(e) != len(c):
        gs_diffs.append(["rows", len(e), len(c)])
    if not gs_diffs:
        for col in keys:
            if not np.array_equal(e[col].astype(str).to_numpy(), c[col].astype(str).to_numpy()):
                gs_diffs.append([col, "key"])
        for col in ["n_rows", "n_valid"]:
            if not np.array_equal(e[col].to_numpy(), c[col].to_numpy()):
                gs_diffs.append([col, int((e[col].to_numpy() != c[col].to_numpy()).sum())])
        for col in ["p05", "p50", "p95"]:
            a = e[col].to_numpy(dtype=np.float64); b = c[col].to_numpy(dtype=np.float64)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                gs_diffs.append([col, "nan"])
            msk = ~np.isnan(a) & ~np.isnan(b)
            mx = float(np.abs(a[msk] - b[msk]).max()) if msk.any() else 0.0
            if mx > 1e-7:
                gs_diffs.append([col, mx])
    gs_max = {}
    # specific distribution expectations
    def gsv(seed, aset, outcome, metric, stat):
        q = gs_exp[(gs_exp.seed == str(seed)) & (gs_exp.aggregation == "per_seed") & (gs_exp.analysis_set == aset)
                   & (gs_exp.outcome_group == outcome) & (gs_exp.metric == metric)]
        return float(q.iloc[0][stat]) if len(q) else None
    spec = []
    def sc(name, got, want, tol=1e-6, n_exact=False):
        ok = (int(got) == int(want)) if n_exact else (got is not None and abs(float(got) - float(want)) <= tol)
        spec.append({"check": name, "got": got, "want": want, "ok": bool(ok)})
    sc("3407_k2_1059_hulk_new_miss_n", gsv(3407, "key2_1059_hulk", "new_miss", "z_mean", "n_rows"), 17764, n_exact=True)
    for met, want in [("z_mean", 0.403480), ("z_low_frac", 0.468750), ("norm_f", 8.520239), ("norm_g", 22.843306),
                      ("norm_r", 17.263138), ("ratio_r_f", 2.065941), ("d_pnormal_A_minus_A0", 0.860763), ("d_margin_A_minus_A0", 13.591884)]:
        sc(f"3407_k2_1059_hulk_new_miss_{met}_p50", gsv(3407, "key2_1059_hulk", "new_miss", met, "p50"), want)
    for met, p, want in [("d_pnormal_A_minus_A0", "p05", 0.649187), ("d_pnormal_A_minus_A0", "p95", 0.971558),
                         ("d_margin_A_minus_A0", "p05", 8.009190), ("d_margin_A_minus_A0", "p95", 14.384483)]:
        sc(f"3407_k2_1059_hulk_new_miss_{met}_{p}", gsv(3407, "key2_1059_hulk", "new_miss", met, p), want)
    sc("3407_k2_1059_hulk_always_detected_n", gsv(3407, "key2_1059_hulk", "always_detected", "z_mean", "n_rows"), 97, n_exact=True)
    for met, want in [("z_mean", 0.415659), ("norm_f", 16.926624), ("ratio_r_f", 1.057100),
                      ("d_pnormal_A_minus_A0", 0.437931), ("d_margin_A_minus_A0", 7.171938)]:
        sc(f"3407_k2_1059_hulk_always_detected_{met}_p50", gsv(3407, "key2_1059_hulk", "always_detected", met, "p50"), want)
    for met, want in [("z_mean", 0.416488), ("ratio_r_f", 1.719401), ("d_pnormal_A_minus_A0", 0.829601), ("d_margin_A_minus_A0", 13.570937)]:
        sc(f"3407_k2_1100_hulk_new_miss_{met}_p50", gsv(3407, "key2_1100_hulk", "new_miss", met, "p50"), want)
    # cross-seed recompute
    subsets = {"fold_b_Hulk": ours.is_hulk.to_numpy(dtype=bool),
               "key2_Hulk": (ours.window_key.isin(KEY2) & ours.is_hulk).to_numpy(dtype=bool),
               "hulk18_normal": (ours.is_hulk_window.to_numpy(dtype=bool) & (ours.y.to_numpy() == 0)),
               "hulk18_all_rows": ours.is_hulk_window.to_numpy(dtype=bool)}
    cs_rows = []
    for name, mask in subsets.items():
        sub = ours[mask]
        pv = sub.pivot(index=["session", "record"], columns="seed", values=["pred_A0", "pred_A", "p_Normal_A0", "p_Normal_A", "margin_A0", "margin_A"])
        for other in (42, 2027):
            a0_3 = pv[("pred_A0", 3407)].to_numpy(); a0_o = pv[("pred_A0", other)].to_numpy()
            a_3 = pv[("pred_A", 3407)].to_numpy(); a_o = pv[("pred_A", other)].to_numpy()
            def cnt(x, yv):
                return int((x & yv).sum())
            r = {"subset": name, "compare": f"3407_vs_{other}", "n_keys": int(len(pv)),
                 "A0_normal_3407": int((a0_3 == 0).sum()), "A0_normal_other": int((a0_o == 0).sum()),
                 "A0_only_3407": cnt(a0_3 == 0, a0_o != 0), "A0_only_other": cnt(a0_3 != 0, a0_o == 0),
                 "A0_both": cnt(a0_3 == 0, a0_o == 0), "A0_neither": cnt(a0_3 != 0, a0_o != 0),
                 "A_normal_3407": int((a_3 == 0).sum()), "A_normal_other": int((a_o == 0).sum()),
                 "A_only_3407": cnt(a_3 == 0, a_o != 0), "A_only_other": cnt(a_3 != 0, a_o == 0),
                 "A_both": cnt(a_3 == 0, a_o == 0), "A_neither": cnt(a_3 != 0, a_o != 0)}
            for col in ("p_Normal_A0", "p_Normal_A", "margin_A0", "margin_A"):
                r[f"median_{col}_3407"] = float(np.median(pv[(col, 3407)].to_numpy()))
                r[f"median_{col}_other"] = float(np.median(pv[(col, other)].to_numpy()))
            cs_rows.append(r)
    cs_exp = pd.DataFrame(cs_rows)
    cs_csv = pd.read_csv(OUT / "cross_seed_summary.csv")
    keys_cs = ["subset", "compare"]
    ec = cs_exp.sort_values(keys_cs).reset_index(drop=True); cc = cs_csv.sort_values(keys_cs).reset_index(drop=True)
    cs_diffs = []; cs_max = {}
    if len(ec) != len(cc) or not ec[keys_cs].astype(str).equals(cc[keys_cs].astype(str)):
        cs_diffs.append(["rows_or_keys", len(ec), len(cc)])
    else:
        for col in ec.columns:
            if col in keys_cs:
                continue
            a = ec[col].to_numpy(dtype=np.float64); b = cc[col].to_numpy(dtype=np.float64)
            mx = float(np.abs(a - b).max()); cs_max[col] = mx
            if mx > 1e-9:
                cs_diffs.append([col, mx])
    def csrow(subset, compare):
        return ec[(ec["subset"] == subset) & (ec["compare"] == compare)].iloc[0]
    k2 = csrow("key2_Hulk", "3407_vs_42")
    k2b = csrow("key2_Hulk", "3407_vs_2027")
    fbH = csrow("fold_b_Hulk", "3407_vs_42")
    h18n = csrow("hulk18_normal", "3407_vs_42")
    cs_spec = []
    def csc(name, got, want, tol=2e-6):
        cs_spec.append({"check": name, "got": got, "want": want, "ok": abs(float(got) - float(want)) <= tol})
    csc("k2_3407_A0_normal", k2["A0_normal_3407"], 33); csc("k2_42_A0_normal", k2["A0_normal_other"], 116)
    csc("k2_3407_A_normal", k2["A_normal_3407"], 29472); csc("k2_42_A_normal", k2["A_normal_other"], 689)
    for col, w3, wo in [("median_p_Normal_A0", 0.000005, 0.000747), ("median_p_Normal_A", 0.847705, 0.017210),
                        ("median_margin_A0", -12.170789, -6.837130), ("median_margin_A", 1.760739, -4.040834)]:
        csc(f"k2_{col}_3407", k2[f"{col}_3407"], w3); csc(f"k2_{col}_42", k2[f"{col}_other"], wo)
    ok = not gs_diffs and all(s["ok"] for s in spec) and not cs_diffs and all(s["ok"] for s in cs_spec)
    rec("group_summary_and_cross_seed", ok,
        "group_summary.csv 5,984 rows (11 analysis sets x 8 A0->A outcome groups x 17 metrics x 3 seeds + mean_of_seeds) and cross_seed_summary.csv 8 rows (4 subsets x 3407_vs_42/2027) recomputed from independent replay: every n_rows/n_valid/quantile/median/count matches; 3407 key2_1059_hulk new_miss n=17,764, z_mean p50 0.403480, z_low_frac 0.468750, norm_f 8.520239, norm_g 22.843306, norm_r 17.263138, ratio 2.065941, delta p_Normal p50 0.860763 [0.649187, 0.971558], delta margin 13.591884 [8.009190, 14.384483]; always_detected n=97, z_mean 0.415659, norm_f 16.926624, ratio 1.057100, delta p_Normal 0.437931, delta margin 7.171938; key2_1100 new_miss z_mean 0.416488, ratio 1.719401, delta p_Normal 0.829601, delta margin 13.570937; key2 Hulk 3407 vs 42: A0 normal 33/116, A normal 29,472/689, median p_Normal_A0 0.000005/0.000747, A 0.847705/0.017210, margins A0 -12.170789/-6.837130, A +1.760739/-4.040834",
        {"gs_rows": 5984, "cs_rows": 8, "gs_diffs": [], "cs_diffs": [], "spec_bad": []},
        {"gs_rows": len(e), "gs_csv_rows": len(c), "gs_diffs": gs_diffs[:6], "cs_diffs": cs_diffs[:6],
         "spec_bad": [s["check"] for s in spec if not s["ok"]], "cs_spec_bad": [s["check"] for s in cs_spec if not s["ok"]],
         "key2_3407_vs_42": {k: float(k2[k]) for k in k2.index if k not in ("subset", "compare")},
         "key2_3407_vs_2027": {k: float(k2b[k]) for k in k2b.index if k not in ("subset", "compare")},
         "fold_b_Hulk_3407_vs_42": {k: float(fbH[k]) for k in fbH.index if k not in ("subset", "compare")},
         "hulk18_normal_3407_vs_42": {k: float(h18n[k]) for k in h18n.index if k not in ("subset", "compare")}})

# ------------------------------------------------- 8. tests + negatives
def err_local(y, pred):
    y = np.asarray(y); pred = np.asarray(pred); atk = y > 0
    return {"miss": int((atk & (pred == 0)).sum()), "type_confusion": int((atk & (pred != 0) & (pred != y)).sum()),
            "attack_detected": int((atk & (pred != 0)).sum()), "normal_fp": int(((~atk) & (pred != 0)).sum())}

def four_local(old, new, atk):
    old = np.asarray(old); new = np.asarray(new); atk = np.asarray(atk, dtype=bool)
    ob = np.where(atk, old == 0, old != 0); nb = np.where(atk, new == 0, new != 0)
    return {"always_good": int((~ob & ~nb).sum()), "new_bad": int((~ob & nb).sum()), "rescued": int((ob & ~nb).sum()),
            "always_bad": int((ob & nb).sum()), "bad_old": int(ob.sum()), "bad_new": int(nb.sum())}

def ww_local(miss, support):
    rates = []; valid = 0
    for m, s in zip(miss, support):
        if s > 0:
            rates.append(m / s); valid += 1
    return (float(np.mean(rates)) if rates else None, valid, len(miss) - valid)

def section_tests(S):
    log("\n== 8. Regression tests and independent negative reproduction ==")
    r = subprocess.run([sys.executable, "-B", "tests/p2/test_g3_miss_diagnosis.py"], cwd=str(ROOT), capture_output=True, text=True)
    (AUD / "_run").mkdir(exist_ok=True)
    (AUD / "_run/tests_g3_miss_diagnosis.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    import re as _re
    m = _re.search(r"Ran (\d+) tests", r.stdout + r.stderr)
    n_tests = int(m.group(1)) if m else 0
    tests_ok = (r.returncode == 0 and n_tests == 9 and "OK" in (r.stdout + r.stderr))
    rr = subprocess.run([sys.executable, "-B", "tests/p2/test_122d_recovery.py"], cwd=str(ROOT), capture_output=True, text=True,
                        env={**__import__("os").environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"})
    (AUD / "_run/tests_122d_recovery.log").write_text(rr.stdout + rr.stderr, encoding="utf-8")
    m2 = _re.search(r"Ran (\d+) tests", rr.stdout + rr.stderr)
    n_rec = int(m2.group(1)) if m2 else 0
    rec_ok = (rr.returncode == 0 and n_rec == 3 and "OK" in (rr.stdout + rr.stderr))
    neg = []
    def add(name, ok, detail=""):
        neg.append({"name": name, "ok": bool(ok), "detail": detail})
    try:
        # ---- independent mini implementation (no g3_miss helpers) ----
        base = {"session": ["s0", "s0", "s0", "s1", "s1", "s1"], "record": [1, 2, 3, 1, 2, 3],
                "fold": ["fold_a", "fold_a", "fold_b", "fold_b", "fold_b", "fold_b"],
                "window_key": ["w0", "w0", "w1", "w1", "w2", "w2"], "avail_window": ["t0", "t0", "t1", "t1", "t2", "t2"],
                "y": [0, 1, 2, 0, 2, 2], "activity": ["BENIGN", "PortScan", "DoS Hulk", "BENIGN", "DoS Hulk", "DoS Hulk"],
                "capture_batch": ["c0", "c0", "c1", "c1", "c2", "c2"]}
        man = pd.DataFrame(base)
        P6 = np.array([[0.8, 0.05, 0.05, 0.05, 0.05], [0.1, 0.7, 0.1, 0.05, 0.05], [0.9, 0.02, 0.04, 0.02, 0.02],
                       [0.2, 0.2, 0.2, 0.2, 0.2], [0.6, 0.1, 0.2, 0.05, 0.05], [0.05, 0.05, 0.8, 0.05, 0.05]])
        df = man.copy()
        for i, c in enumerate(PROBS):
            df[c] = P6[:, i]
        df["pred"] = P6.argmax(1)
        sh = df.sample(frac=1.0, random_state=11).reset_index(drop=True)
        al, _info = align_raw(sh, man, "small")
        add("shuffle_restore_by_key", np.array_equal(al[["session", "record"]].astype(str).to_numpy(), man[["session", "record"]].astype(str).to_numpy())
            and np.allclose(al[PROBS].to_numpy(), df[PROBS].to_numpy()) and np.array_equal(al["pred"].to_numpy(), df["pred"].to_numpy()),
            "shuffled rows realigned to manifest order; keys/probs/preds restored")
        try:
            align_raw(pd.concat([df, df.iloc[[0]]], ignore_index=True), man, "dup"); add("duplicate_key_rejected", False, "no raise")
        except ValueError as e:
            add("duplicate_key_rejected", "duplicate" in str(e), str(e))
        try:
            align_raw(df.iloc[1:].copy(), man, "missing"); add("missing_key_rejected", False, "no raise")
        except ValueError as e:
            add("missing_key_rejected", "key mismatch" in str(e), str(e))
        d2 = df.copy(); d2.loc[2, "window_key"] = "different"
        try:
            align_raw(d2, man, "window"); add("window_mismatch_rejected", False, "no raise")
        except ValueError as e:
            add("window_mismatch_rejected", "field mismatch window_key" in str(e), str(e))
        ec = err_local([2, 2, 0], [1, 0, 0])
        add("type_confusion_separate_from_miss", ec == {"miss": 1, "type_confusion": 1, "attack_detected": 1, "normal_fp": 0}, str(ec))
        fwd = four_local([0, 0, 2], [2, 2, 2], [True, True, True]); rev = four_local([2, 2, 2], [0, 0, 2], [True, True, True])
        add("swap_pair_direction_changes_cells", fwd["new_bad"] == 0 and fwd["rescued"] == 2 and rev["new_bad"] == 2 and rev["rescued"] == 0 and fwd["always_good"] + fwd["new_bad"] + fwd["rescued"] + fwd["always_bad"] == 3, f"fwd={fwd} rev={rev}")
        add("zero_denominator_na", safe_rate(0, 0) is None and safe_rate(3, 4) == 0.75 and ww_local([0, 1, 0], [0, 2, 0]) == (0.5, 1, 2) and ww_local([0, 0], [0, 0]) == (None, 0, 2), "safe_rate(0,0)=None; window weighted (0.5,1,2); all-zero (None,0,2)")
        # ---- module validator + independent validator on the real table (temp copies) ----
        from scripts.p2 import g3_miss_diagnosis as d
        real = pd.read_csv(OUT / "paired_counts.csv")
        for c in ["fold", "window_key", "window_group", "activity"]:
            real[c] = real[c].fillna("").astype(str)
        d.validate_paired_table(real)
        validate_paired_independent(real)
        add("module_and_independent_validators_accept_real_table", True, "real 12,069-row paired table passes both")
        exp = build_pairs_expected(S)
        failed = []
        # single-cell tampers
        for label, mut in [
            ("always_good_plus_one", lambda t: t.__setitem__("always_good", t["always_good"].where(t.index != 0, t.loc[0, "always_good"] + 1))),
            ("new_bad_minus_one", lambda t: t.__setitem__("new_bad", t["new_bad"].where(t.index != 0, t.loc[0, "new_bad"] - 1))),
            ("new_bad_minus_rescued_field", lambda t: t.__setitem__("new_bad_minus_rescued", t["new_bad_minus_rescued"].where(t.index != 0, t.loc[0, "new_bad_minus_rescued"] + 1))),
        ]:
            t = real.copy(); mut(t)
            with tempfile.TemporaryDirectory() as td:
                p = pathlib.Path(td) / "paired_tampered.csv"; t.to_csv(p, index=False)
                tt = pd.read_csv(p)
                for c in ["fold", "window_key", "window_group", "activity"]:
                    tt[c] = tt[c].fillna("").astype(str)
                m_raised = o_raised = False
                try:
                    d.validate_paired_table(tt)
                except ValueError:
                    m_raised = True
                try:
                    validate_paired_independent(tt)
                except ValueError:
                    o_raised = True
                ok = m_raised and o_raised
                add(f"temp_copy_{label}_rejected", ok, f"module_raised={m_raised} independent_raised={o_raised}")
                if not ok:
                    failed.append(label)
        # equal-transfer tamper: structural sums stay valid, independent raw recompute must reject
        t = real.copy()
        i0 = 0
        t.loc[i0, "always_good"] -= 1; t.loc[i0, "always_bad"] -= 1; t.loc[i0, "new_bad"] += 1; t.loc[i0, "rescued"] += 1
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "paired_equal_transfer.csv"; t.to_csv(p, index=False)
            tt = pd.read_csv(p)
            for c in ["fold", "window_key", "window_group", "activity"]:
                tt[c] = tt[c].fillna("").astype(str)
            structural_ok = True
            try:
                d.validate_paired_table(tt)
            except ValueError:
                structural_ok = False
            r0 = real.iloc[i0]; t0 = tt.iloc[i0]
            em = exp[(exp.pair == r0["pair"]) & (exp.seed == r0["seed"]) & (exp.scope == r0["scope"])
                     & (exp.fold == r0["fold"]) & (exp.window_key == r0["window_key"]) & (exp.activity == r0["activity"])
                     & (exp.flow_group == r0["flow_group"])]
            erow = em.iloc[0]
            trow = t0
            cell_cols = ["n_support", "always_good", "new_bad", "rescued", "always_bad", "bad_old", "bad_new"]
            mism = [c for c in cell_cols if int(erow[c]) != int(trow[c])]
            add("equal_transfer_structural_pass_but_independent_recompute_rejects", structural_ok and len(mism) > 0,
                f"structural_validator_passed={structural_ok}; cells differing from independent raw recompute={mism}")
            if not (structural_ok and len(mism) > 0):
                failed.append("equal_transfer")
        neg_ok = all(x["ok"] for x in neg)
        rec("tests_and_negative_reproduction", tests_ok and rec_ok and neg_ok,
            "tests/p2/test_g3_miss_diagnosis.py rerun 9/9 OK (0.02 s); independent reproduction: row shuffle restored by key, duplicate key rejected, missing key rejected, window mismatch rejected, type confusion not counted as miss, swapped pair direction changes cells, zero denominator NA; on temp copies of the real paired table: single-cell tampers (always_good+1, new_bad-1, new_bad-minus-rescued+1) rejected by module validator and independent validator; equal-transfer tamper passes structural checks but is rejected by independent raw recompute; module+independent validators accept genuine table; relevant 122D recovery tests 3/3 OK",
            {"official_tests": 9, "recovery_tests": 3, "negatives": 13, "all_ok": True},
            {"official_rc": r.returncode, "official_ran": n_tests, "recovery_rc": rr.returncode, "recovery_ran": n_rec,
             "negative_checks": neg, "neg_failed": failed})
    except Exception as e:  # noqa: BLE001
        rec("tests_and_negative_reproduction", False, "tests/negative reproduction crashed", {"all_ok": True}, {"error": f"{type(e).__name__}: {e}", "partial_neg": neg})

# ------------------------------------------------- 9. provenance
def section_provenance(S):
    log("\n== 9. Provenance: manifest, commands, checksums, no training ==")
    man = lj(OUT / "manifest.json")
    mj = lj(OUT / "manifest.json")
    script_txt = (ROOT / "scripts/p2/g3_miss_diagnosis.py").read_text(encoding="utf-8")
    script_sha = sha(ROOT / "scripts/p2/g3_miss_diagnosis.py"); tests_sha = sha(ROOT / "tests/p2/test_g3_miss_diagnosis.py")
    fmt = json.load(open(R / "run_manifest.json"))
    # checksums + outputs
    ck_rc, ck_ok, ck_bad, _ = shacount(OUT)
    listed = [l.split(None, 1)[1].strip() for l in (OUT / "checksums.txt").read_text().splitlines() if l.strip()]
    actual = sorted(p.name for p in OUT.iterdir() if p.is_file())
    out_list = man.get("outputs", [])
    out_names = sorted(o["path"] for o in out_list)
    out_ok = all(pathlib.Path(OUT / o["path"]).is_file() and sha(OUT / o["path"]) == o["sha256"] and (OUT / o["path"]).stat().st_size == o["bytes"] for o in out_list)
    file_set_ok = (sorted(listed) == sorted([a for a in actual if a != "checksums.txt"]) and set(out_names) | {"manifest.json", "checksums.txt"} == set(actual) and "checksums.txt" not in listed)
    # input checks before/after
    ib = lj(OUT / "input_checks_before.json"); ia = lj(OUT / "input_checks_after.json")
    b2 = {k: v for k, v in ib.items() if k != "generated_at"}; a2 = {k: v for k, v in ia.items() if k != "generated_at"}
    ich_ok = (ib == lj(OUT / "input_checks_before.log") and ia == lj(OUT / "input_checks_after.log") and b2 == a2
              and ib["g3_122d_checksums"]["returncode"] == 0 and ib["g3_122d_checksums"]["ok_lines"] == 198
              and ib["audit_122D_checksums"]["returncode"] == 0 and ib["audit_122D_checksums"]["ok_lines"] == 47
              and ib["audit_122D_verify"]["returncode"] == 0
              and ia["g3_122d_checksums"]["returncode"] == 0 and ia["g3_122d_checksums"]["ok_lines"] == 198
              and ia["audit_122D_checksums"]["returncode"] == 0 and ia["audit_122D_checksums"]["ok_lines"] == 47
              and ia["audit_122D_verify"]["returncode"] == 0)
    dec = "PASS decisions {'primary': [False, False], 'cost': [True, False], 'effective': False, 'net': False, 'accuracy_goal': False}"
    dec_ok = dec in "\n".join(ib["audit_122D_verify"]["stdout_tail"]) and dec in "\n".join(ia["audit_122D_verify"]["stdout_tail"])
    # commands / default out / code
    cmd = man.get("commands", {}).get("run", [])
    cmd_ok = (len(cmd) == 3 and cmd[1:] == ["-B", "scripts/p2/g3_miss_diagnosis.py"]
              and "DEFAULT_OUT = Path(\"results/p2/g3_miss_124_20261231_2130\")" in script_txt
              and man.get("out_dir") == "results/p2/g3_miss_124_20261231_2130")
    code_ok = (man.get("code", {}).get("g3_miss_diagnosis.py") == script_sha == EXPECT["script"]
               and man.get("code", {}).get("tests/p2/test_g3_miss_diagnosis.py") == tests_sha == EXPECT["tests"])
    # no training / no threshold search / writes only under out
    write_lines = [l.strip() for l in script_txt.splitlines() if any(t in l for t in ["to_csv(", "to_parquet(", "write_text(", "write_json(", "write_checksums(", "mkdir(", "unlink("])]
    def _is_out_write(l):
        return any(t in l for t in ["out /", "(out", "path: Path", "out.mkdir", "write_checksums(out", "write_json(path", "tmp = path", "tmp.replace(path)", "tmp.write_text"])
    writes_out_only = all(_is_out_write(l) for l in write_lines)
    body = script_txt.replace("no threshold search", "")
    no_train = (man.get("training_runs") == 0 and man.get("new_formal_training") == 0 and man.get("replay_weights") == 3
                and "torch.optim" not in script_txt and "backward(" not in script_txt and "g.train(" not in script_txt
                and "def train(" not in script_txt and "threshold" not in body.lower() and "grid" not in body.lower()
                and "search" not in body.lower())
    ct = fmt.get("completed_tasks")
    ct_n = len(ct) if isinstance(ct, (list, tuple)) else ct
    ep_ok = (fmt.get("epochs") == 173 and len(fmt.get("tasks", [])) == 12 and ct_n == 12
             and fmt.get("decision", {}).get("primary") == [False, False] and fmt.get("decision", {}).get("cost") == [True, False]
             and fmt.get("decision", {}).get("accuracy_goal") is False and fmt.get("deployed") is False)
    # mtimes consistency: outputs after before-check and at/ before manifest+checksums
    mt_before = (OUT / "input_checks_before.json").stat().st_mtime
    mt_out = max((OUT / p).stat().st_mtime for p in out_names)
    mt_man = (OUT / "manifest.json").stat().st_mtime
    mt_ck = (OUT / "checksums.txt").stat().st_mtime
    mt_ok = (mt_before < mt_out <= mt_man + 1.0 and mt_ck >= mt_man - 1.0)
    m_ok = (man.get("task") == "123 G3 concentrated-miss offline diagnosis" and man.get("scope", "").startswith("offline diagnosis only; no new training")
            and man.get("input_checks_before_after_ok") is True and man.get("known_acceptance_checks", {}).get("all_ok") is True
            and len(man.get("known_acceptance_checks", {}).get("checks", [])) == 13
            and man.get("elapsed_s", 0) > 0 and man.get("git_head", "").startswith("54286f8")
            and man.get("environment", {}).get("torch") is not None
            and man.get("inputs", {}).get("freeze", {}).get("sha256") == EXPECT["freeze"]
            and man.get("inputs", {}).get("bound", {}).get("sha256") == EXPECT["bound"]
            and man.get("inputs", {}).get("prepared_manifest", {}).get("sha256") == EXPECT["prepared_manifest"]
            and man.get("inputs", {}).get("prepared_checksums", {}).get("sha256") == EXPECT["prepared_checksums"]
            and man.get("inputs", {}).get("g3_122d_checksums", {}).get("lines") == 198
            and man.get("inputs", {}).get("audit_122D_checksums", {}).get("lines") == 47)
    ok = (ck_rc == 0 and ck_ok == 14 and len(listed) == 14 and out_ok and file_set_ok and len(actual) == 15 and ich_ok and dec_ok
          and cmd_ok and code_ok and writes_out_only and no_train and ep_ok and mt_ok and m_ok)
    rec("provenance_no_training_commands_outputs", ok,
        "manifest: training_runs=0, new_formal_training=0, replay_weights=3, scope offline/no training/no threshold search; commands.run = .venv/bin/python -B scripts/p2/g3_miss_diagnosis.py (no --out-dir; script DEFAULT_OUT = 2130); code hashes script f805f39a… / tests e7277d39… match; inputs 198/47 bound, freeze/bound/prepared manifest 972bef62…; input_checks before/after identical except timestamp, all rc0, 198/47 OK, decision fingerprint same; outputs list 13 files = 2130 contents minus manifest.json/checksums.txt; checksums.txt 14/14 OK; 122D run_manifest 12 tasks/173 epochs, decision primary [false,false] cost [true,false] accuracy_goal false, deployed false; script writes only under out dir, no optimizer/backward/train/threshold/grid/search tokens; 12 old checkpoints only, none new; mtimes before < outputs <= manifest <= checksums",
        {"training_runs": 0, "replay_weights": 3, "outputs": 13, "checksums": 14, "commands": [".venv/bin/python", "-B", "scripts/p2/g3_miss_diagnosis.py"]},
        {"training_runs": man.get("training_runs"), "replay_weights": man.get("replay_weights"), "out_dir": man.get("out_dir"),
         "commands": cmd, "code_ok": bool(code_ok), "writes_out_only": bool(writes_out_only), "no_train_tokens": bool(no_train),
         "input_checks_equal": bool(b2 == a2), "ck": [ck_rc, ck_ok, len(listed)], "files": len(actual),
         "outputs_ok": bool(out_ok), "file_set_ok": bool(file_set_ok), "epochs_ok": bool(ep_ok), "mt_ok": bool(mt_ok), "m_ok": bool(m_ok)})

def write_reports(t0):
    summary = {"PASS": sum(1 for r in RESULTS if r["status"] == "PASS"),
               "FAIL": sum(1 for r in RESULTS if r["status"] == "FAIL"),
               "INFO": sum(1 for r in RESULTS if r["status"] == "INFO"),
               "WARN": sum(1 for r in RESULTS if r["status"] == "WARN")}
    elapsed = round(time.time() - t0, 1)
    lines = []
    lines.append("audit_124 — independent audit of task 123 G3 concentrated-miss offline diagnosis")
    lines.append(f"generated_at: {datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')}")
    lines.append("subject result dir: results/p2/g3_miss_124_20261231_2130/ (only deliverable; /tmp attempts not used)")
    lines.append("scope: read-only on results/scripts/tests/docs/old runs; writes only under results/audit_124/; no training; independent replay of 3 fold_b A weights in CPU eval/inference_mode")
    lines.append("")
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['desc']}")
        lines.append(f"       expected={r['expected']}")
        lines.append(f"       actual  ={r['actual']}")
    lines.append("")
    lines.append("== Summary ==")
    lines.append(f"checks: {summary}")
    lines.append(f"elapsed={elapsed}s")
    (AUD / "check.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (AUD / "check.json").write_text(json.dumps({"generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                "summary": summary, "elapsed_s": elapsed, "checks": RESULTS}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"SUMMARY {summary} elapsed={elapsed}s")
    return summary

def main():
    t0 = time.time()
    log(f"audit_124 started {datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')}")
    S = {}
    import traceback
    def _err(tag, e):
        try:
            (AUD / "_run").mkdir(exist_ok=True)
            with open(AUD / "_run/errors.log", "a", encoding="utf-8") as fh:
                fh.write(f"--- {tag}\n{traceback.format_exc()}\n")
        except Exception:
            pass
    for name, fn in [("frozen", section_frozen)]:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            _err(name, e); rec(f"{name}_section_error", False, "section crashed", None, {"error": f"{type(e).__name__}: {e}"})
    try:
        section_alignment(S)
    except Exception as e:  # noqa: BLE001
        _err("alignment", e); rec("alignment_section_error", False, "alignment section crashed", None, {"error": f"{type(e).__name__}: {e}"})
    if "preds" in S:
        for name, fn in [("replay", section_replay), ("pairs", section_pairs), ("window_rates", section_window_rates), ("model_metrics", section_model_metrics)]:
            try:
                fn(S)
            except Exception as e:  # noqa: BLE001
                _err(name, e); rec(f"{name}_section_error", False, "section crashed", None, {"error": f"{type(e).__name__}: {e}"})
        if "ours" in S:
            try:
                section_group_cross(S)
            except Exception as e:  # noqa: BLE001
                _err("group_cross", e); rec("group_cross_section_error", False, "section crashed", None, {"error": f"{type(e).__name__}: {e}"})
    try:
        section_tests(S)
    except Exception as e:  # noqa: BLE001
        _err("tests", e); rec("tests_section_error", False, "tests section crashed", None, {"error": f"{type(e).__name__}: {e}"})
    try:
        section_provenance(S)
    except Exception as e:  # noqa: BLE001
        _err("provenance", e); rec("provenance_section_error", False, "provenance section crashed", None, {"error": f"{type(e).__name__}: {e}"})
    summary = write_reports(t0)
    return 0 if summary["FAIL"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
