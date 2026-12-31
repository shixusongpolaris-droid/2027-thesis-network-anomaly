#!/usr/bin/env python3
"""Independent audit 122B — G1_no_service errata + G3 prerequisites (122A revisions).

Read-only audit: writes only under results/audit_122B/. Recomputes the 63-row
error decomposition and the 122B corrected conclusions from the OOF parquet;
verifies review/postprocess/order-evidence code and independently reproduced
temp-copy evidence; checks REV/original/frozen state, docs and G3 draft.
"""
from __future__ import annotations
import hashlib, json, math, pathlib, re, subprocess, sys, time
from datetime import datetime
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN = ROOT / "results/p2/m4b_no_service_20261231_1250"
REV = ROOT / "results/p2/m4b_no_service_122b_20261231_1500"
R122 = REV / "revision_122b"
ORIG = RUN
DOCS122B = ROOT / "docs/122B-G1服务拓扑消融勘误与G3前置修订报告.md"
DRAFT = ROOT / "docs/122B-G3正式实验预登记草案.md"
DOCS122 = ROOT / "docs/122-G1服务拓扑消融与门控可行性报告.md"
DOCS122A = ROOT / "docs/122A-服务拓扑消融独立审查与G3前置修订.md"
AUD = ROOT / "results/audit_122B"
REPRO = AUD / "_repro"
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
ARMS = ["G1", "G1_no_service", "G1_no_graph"]
DOCS122B_SHA = "d2318c9ab86c222a85740195c6a6c5b62bded845d7593c421bd392130b92e939"
DRAFT_SHA = "6e1e1935ea42382f817b697d884f9605b33a3b57fadb1699ca2db219d888d2bb"
DOCS122_SHA = "a8abfeb090cbdcc51f6e71f3259d6990268e5ebf2ee7da85b2dea3fb0c3714ee"
DOCS122A_SHA = "3ef01ee18be052cc4680c6d50a6995059d74a54603e55aa0f8a31521b6718dee"
RUN_CKSUM = "0f6de3e289a1e85ce73601ac0fcc3213f3ab568101b3c3d55ddab45ffe81b0a6"
REV_CKSUM = "6caac0d9d5d59a10a260f3673af3b869ecddd5efbd63b3649f189ef52f85e1e6"
REV_MAN = "19b69db74bc60a0cd66692e0dbe5a74fff3db261becb0cd5eacc048f4b0d8b9c"
OLD = [("M3", "results/p2/m3_20261230_1400", "checksums.txt", 449), ("prepared", "results/p2/m3_20261230_1400/prepared", "prepared_checksums.txt", 11),
       ("M4-A", "results/p2/m4a_20261230_1640", "checksums.txt", 60), ("M4-B", "results/p2/m4b_20261230_1930", "checksums.txt", 139),
       ("119", "results/p2/m4b_nograph_20261231_0930", "checksums.txt", 261), ("120B", "results/p2/m4b_nograph_120b_20261231_1045", "checksums.txt", 354),
       ("audit_118", "results/audit_118", "checksums.txt", 15), ("audit_120", "results/audit_120", "checksums.txt", 16),
       ("audit_120C", "results/audit_120C", "checksums.txt", 6), ("audit_120B_orig", "results/audit_120B", "checksums.txt", 4),
       ("audit_120B_addendum", "results/audit_120B", "post_audit_checksums.txt", 9), ("audit_119_orig", "results/audit_119", "checksums.txt", 4),
       ("audit_119_addendum", "results/audit_119", "post_audit_checksums.txt", 9), ("audit_121_orig", "results/audit_121", "checksums.txt", 4),
       ("audit_121_addendum", "results/audit_121", "post_audit_checksums.txt", 9), ("audit_122A", "results/audit_122A", "checksums.txt", 14)]
OLD_DOCS = {"docs/122-G1服务拓扑消融与门控可行性报告.md": DOCS122_SHA, "docs/122A-服务拓扑消融独立审查与G3前置修订.md": DOCS122A_SHA,
            "docs/120-G1无图对照与时序准备报告.md": "5cd9c60cf2d0271be8830d7765f9f0f443dcae0c6921dbcdcd804aa04a6db87b",
            "docs/120B-G1无图对照勘误与工程修复报告.md": "4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c",
            "docs/121-DeepSeek任务书-G1服务拓扑消融与门控评估.md": "2c8df598fe81100fd5b631b1d1cb7dde237f222ae7f92ea51c8a8390356e1cd3"}
G1W = {"fold_a|42": "9ccf9a4ca904278b6dbb21e749f6541f06974030d68690815d344ae6211d51b4", "fold_b|42": "7ab715982dfb98796926d84f6c3730331d13b3bbac5c40394650cdad851af168",
       "fold_a|2027": "85a8130a7d53b39db9d7c7dc77ff38437a15f91c3d65d78a29b33f43e89f650e", "fold_b|2027": "bda6e98d1a453d79493e1e3157f1fb9039df6058f7f35f4e79e3932309bfd09d",
       "fold_a|3407": "b1c7d7c495204c484a45a41f8880b9bbed05d8609484810372d77af5592c5e22", "fold_b|3407": "ea45dc25aa1d8f120475babf3c7af5c95ed31c6bd3684bffffeccb0457f5c56b"}
EVID = {"negative_results.json": "e5bf075f22ff", "rebuild_evidence.json": "cd12249a53f0", "official_option_guards.json": "90f3b3ff22e7",
        "order_evidence.json": "8388e7fad8fc", "evidence_summary.json": "ac3af1674213", "step1_summary.json": "79a84b066621",
        "step2_summary.json": "d76dd6c4e287", "step3_summary.json": "8207cd035009", "step4_summary.json": "f3ecc9728f7f"}
RESULTS = []
def log(m=""): print(m, flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def lj(p): return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
def rec(cid, ok, detail, expected=None, actual=None, status=None):
    st = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"id": cid, "status": st, "detail": detail, "expected": expected, "actual": actual})
    log(f"[{st}] {cid}: {detail}")
    if expected is not None or actual is not None: log(f"       expected={expected!r}\n       actual  ={actual!r}")
def allv(x):
    return bool(x) if isinstance(x, (bool, np.bool_)) else all(x.values())

def isna(x):
    try: return bool(pd.isna(x))
    except Exception: return x is None
def close(a, b, tol=2e-6):
    if isna(a) or isna(b): return isna(a) and isna(b)
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)): return bool(a) == bool(b)
    try: return abs(float(a) - float(b)) <= tol
    except Exception: return str(a) == str(b)
def eq_series(a, b):
    if pd.api.types.is_string_dtype(a.dtype) or pd.api.types.is_string_dtype(b.dtype) or a.dtype == object or b.dtype == object:
        na, nb = a.isna(), b.isna(); return (na & nb) | ((~na) & (~nb) & (a.astype(str) == b.astype(str)))
    na, nb = a.isna(), b.isna(); return (na & nb) | ((~na) & (~nb) & np.isclose(a.astype(float), b.astype(float), atol=1e-12, rtol=0))
def scan(path, base):
    ents, bad, miss = [], [], []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        h, p = line.split(None, 1); p = p.strip(); ents.append(p)
        t = pathlib.Path(base) / p
        if not t.is_file(): miss.append(p)
        elif sha(t) != h: bad.append(p)
    return ents, bad, miss

# ---------------- 1. docs / frozen / git ----------------
def section_docs_state():
    log("\n== 1. Docs hashes/links, frozen state, git ==")
    t0 = time.time()
    for cid, path, exp, lines, size, nlinks in [("docs122b_hash_links", DOCS122B, DOCS122B_SHA, 147, 21497, 18), ("g3_draft_hash_links", DRAFT, DRAFT_SHA, 120, 14510, 2)]:
        t = path.read_text(encoding="utf-8"); links = re.findall(r"\]\(([^)]+)\)", t)
        bad = [l for l in links if not l.startswith(("http://", "https://", "#", "mailto:")) and not (path.parent / l.split("#")[0]).resolve().exists()]
        ok = sha(path) == exp and len(t.splitlines()) == lines and path.stat().st_size == size and len(links) == nlinks and not bad
        rec(cid, ok, f"{path.name}: SHA {exp[:8]}…, {lines} lines, {size:,} B, {nlinks} links, 0 broken",
            {"sha": exp, "lines": lines, "bytes": size, "links": nlinks, "broken": []},
            {"sha": sha(path), "lines": len(t.splitlines()), "bytes": path.stat().st_size, "links": len(links), "broken": bad})
    frs = []
    for name, d, ck, n in OLD:
        ee, bb, mm = scan(ROOT / d / ck, ROOT / d)
        frs.append({"name": name, "n": len(ee), "ok": len(ee) == n and not bb and not mm})
    docs_bad = [f for f, h in OLD_DOCS.items() if sha(ROOT / f) != h]
    # original 121 RUN
    oents, obad, omiss = scan(RUN / "checksums.txt", RUN)
    oreg = [p for p in RUN.rglob("*") if p.is_file()]
    o_ok = (len(oents) == 252 and not obad and not omiss and len(oreg) == 260 and sha(RUN / "checksums.txt") == RUN_CKSUM)
    g1_bad = [k for k, h in G1W.items() if sha(ROOT / f"results/p2/m4b_20261230_1930/arch/checkpoints/G1/{k.split('|')[0]}_seed_{k.split('|')[1]}.pt") != h]
    gs_raw = subprocess.run(["git", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    gs = "\n".join(x for x in gs_raw.splitlines() if x.strip() and "results/audit_122B/" not in x)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    git_ok = (head == "486ff3a" and gs == "")
    rec("frozen_old_and_git", all(x["ok"] for x in frs) and not docs_bad and o_ok and not g1_bad and git_ok,
        "original 121 RUN 252/252 (0f6de3e2…, 260 files); old baselines/audits unchanged: M3 449, prepared 11, M4-A 60, M4-B 139, 119 261, 120B 354, audit_118 15, audit_120 16, audit_120C 6, audit_120B 4+9, audit_119 4+9, audit_121 4+9, audit_122A 14; docs/122 a8abfeb0… and 122A 3ef01ee1… unchanged; M4-B G1 6 weights unchanged; HEAD 486ff3a clean tree",
        {"frozen": len(frs), "git": "clean", "head": "486ff3a"}, {"frs": [x for x in frs if not x["ok"]], "docs_bad": docs_bad, "orig": [len(oents), len(oreg), obad[:2]], "g1_bad": g1_bad, "head": head, "git": gs})
    return {"t122b": DOCS122B.read_text(encoding="utf-8"), "tdraft": DRAFT.read_text(encoding="utf-8")}

# ---------------- 2. REV checksums & clone ----------------
def section_rev():
    log("\n== 2. REV checksums, nested manifests, clone preservation, evidence hashes ==")
    t0 = time.time()
    ents, bad, miss = scan(REV / "checksums.txt", REV)
    reg = sorted(str(p.relative_to(REV)) for p in REV.rglob("*") if p.is_file())
    cks = [x for x in reg if pathlib.Path(x).name == "checksums.txt"]
    unc = sorted(set(reg) - set(ents)); unexp = sorted(set(ents) - set(reg))
    root_ok = (sha(REV / "checksums.txt") == REV_CKSUM and len(ents) == 299 and not bad and not miss and len(reg) == 308 and len(cks) == 9 and unc == cks and not unexp)
    nested = []
    for mf, base, n in [("g3/checksums.txt", REV / "g3", 70), ("g3/phase2_no_service/checksums.txt", REV / "g3/phase2_no_service", 23),
                        ("g3/branch_mask_g1/checksums.txt", REV / "g3/branch_mask_g1", 21), ("g3/independent_120b/checksums.txt", REV / "g3/independent_120b", 20),
                        ("source_before/checksums.txt", REV / "source_before", 12), ("source_after/checksums.txt", REV / "source_after", 32),
                        ("revision_122b/g3_prereg_evidence/checksums.txt", REV / "revision_122b/g3_prereg_evidence", 6)]:
        ee, bb, mm = scan(REV / mf, base)
        nested.append({"manifest": mf, "n": len(ee), "bad": bb[:3], "miss": mm[:3], "ok": len(ee) == n and not bb and not mm})
    # core-223 snapshot: 3/3 self check; historical manifest changed vs current derived revision
    c223 = REV / "source_before/finalization_core_223"
    c223_ok = (sha(c223 / "checksums.txt") == "4b5201e564987de004489e248e4d9c621c26ab6cae9402d3447c5930e7d3170f"
               and sha(c223 / "run_manifest.json") == "58db77e2818a685eedc6a079bf79258fd1d284c215c6c0d471822518c8c2815f"
               and sha(c223 / "checksums_info.json") == "be7db3d1650a06bfbae62c5d30922da9bead7a2f7374682a1591a2bd766a39c6")
    ce, cb, cm = scan(c223 / "checksums.txt", REV)
    # 54 training artifacts identical
    arts = []
    for pat in ["arch/checkpoints/G1_no_service/*", "arch/logs/G1_no_service/*", "arch/predictions/per_run/G1_no_service/*", "arch/order_traces/G1_no_service/*", "arch/identity/G1_no_service/*", "arch/results/G1_no_service/*", "arch/audits/**/*.json"]:
        arts += [p for p in ORIG.glob(pat) if p.is_file()]
    arts = sorted(set(arts))
    art_bad = [str(p.relative_to(ORIG)) for p in arts if not (REV / p.relative_to(ORIG)).is_file() or sha(p) != sha(REV / p.relative_to(ORIG))]
    ckpts = sorted((REV / "arch/checkpoints").rglob("*.pt")); g3_ck = [p for p in (REV / "g3").rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt")]
    traces = sorted(ORIG.glob("arch/order_traces/G1_no_service/*.json")); tr_bad = [p.name for p in traces if sha(p) != sha(REV / p.relative_to(ORIG))]
    ev_bad = []
    for f, h in EVID.items():
        p = next((q for q in R122.rglob(f) if q.is_file()), None)
        if p is None or not sha(p).startswith(h): ev_bad.append(f)
    man_ok = (sha(REV / "run_manifest.json") == REV_MAN and lj(REV / "run_manifest.json").get("revision_122b", {}).get("origin_unchanged") is True)
    rev_ok = (root_ok and all(x["ok"] for x in nested) and c223_ok and len(arts) == 54 and not art_bad and len(ckpts) == 6 and not g3_ck and not tr_bad and not ev_bad and man_ok)
    rec("rev_checksums_clone", bool(rev_ok),
        "REV root checksums 6caac0d9…: 299 entries / 299 OK; 308 regular files = 299 + 9 checksums.txt basenames; listed = regular minus 9, 0 unexpected; 7 nested manifests self-verify (g3 70, phase2 23, branch 21, independent_120b 20, source_before 12, source_after 32, g3_prereg_evidence 6); core-223 snapshot 3 files match 4b5201e5…/58db77e2…/be7db3d1…, historical 223-entry manifest has %d changed vs revised REV (expected: derived tables/review changed; 0 missing); 54 training artifacts (6 ckpts, 6 logs, 6 per-run fold preds, 6 order traces, 6 identities, 6 results, 18 audits) byte-identical to original; 6 old order traces identical; only 6 checkpoints, none in g3; run_manifest 19b69db7…; evidence hashes match" % len(cb),
        {"root": [299, "6caac0d9"], "regular": 308, "basenames": 9, "nested": 7, "training_artifacts": 54, "old_traces": 6, "evidence": len(EVID)},
        {"root_ok": root_ok, "bad": bad[:3], "miss": miss[:3], "unc": unc, "unexp": unexp[:3], "nested": nested, "core223_changed": cb, "core223_missing": cm,
         "art_bad": art_bad[:5], "ns_art": len(arts), "ckpts": len(ckpts), "g3_ck": len(g3_ck), "tr_bad": tr_bad, "ev_bad": ev_bad, "man_ok": man_ok})
    log(f"rev elapsed {time.time()-t0:.1f}s")
    return {"root_ents": ents, "core223_changed": cb}

# ---------------- 3. OOF + 63-row ED + conclusions ----------------
def load_all():
    P = {}
    for s in SEEDS:
        for arm, p in [("G1", REV / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet"),
                       ("G1_no_service", REV / f"arch/predictions/G1_no_service_seed_{s}_oof.parquet"),
                       ("G1_no_graph", REV / f"arch/predictions/G1_no_graph_seed_{s}_oof.parquet")]:
            d = pd.read_parquet(p)
            for c in ["session", "record", "fold", "activity", "window_key"]: d[c] = d[c].astype(str)
            d["record"] = d["record"].astype(int)
            P[(arm, s)] = d.sort_values("oof_order").reset_index(drop=True)
    ref = P[("G1", 42)]
    keys_ok = all(list(zip(P[(a, s)].session, P[(a, s)].record)) == list(zip(ref.session, ref.record)) for a in ARMS for s in SEEDS)
    y_ok = all((P[(a, s)].y.to_numpy() == ref.y.to_numpy()).all() and (P[(a, s)].fold.to_numpy() == ref.fold.to_numpy()).all()
               and (P[(a, s)].window_key.to_numpy() == ref.window_key.to_numpy()).all() and (P[(a, s)].activity.to_numpy() == ref.activity.to_numpy()).all() for a in ARMS for s in SEEDS)
    # REV OOF equals ORIG 121 predictions (values; G1 replay, NS, NG)
    same_v = True
    for s in SEEDS:
        for arm, pr, po in [("G1", REV / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet", RUN / f"arch/replay/g1_predictions/G1_seed_{s}_oof.parquet"),
                            ("G1_no_service", REV / f"arch/predictions/G1_no_service_seed_{s}_oof.parquet", RUN / f"arch/predictions/G1_no_service_seed_{s}_oof.parquet"),
                            ("G1_no_graph", REV / f"arch/predictions/G1_no_graph_seed_{s}_oof.parquet", RUN / f"arch/predictions/G1_no_graph_seed_{s}_oof.parquet")]:
            a = pd.read_parquet(pr).sort_values("oof_order").reset_index(drop=True); b = pd.read_parquet(po).sort_values("oof_order").reset_index(drop=True)
            same_v = same_v and bool((a.session.astype(str).values == b.session.astype(str).values).all() and (a.record.astype(int).values == b.record.astype(int).values).all()
                                     and (a.y.values == b.y.values).all() and (a.pred.values == b.pred.values).all() and float(np.abs(a.p_Normal.values - b.p_Normal.values).max()) <= 1e-12)
    return P, keys_ok, y_ok, same_v

def metric(y, p, act, fold):
    y = np.asarray(y, np.int64); p = np.asarray(p, np.int64); act = np.asarray([str(x) for x in act]); fold = np.asarray([str(x) for x in fold])
    n = len(y); cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(float); sup = cm.sum(1).astype(float); pds = cm.sum(0).astype(float)
    rec_ = np.divide(tp, sup, out=np.full(5, np.nan), where=sup > 0); prec = np.divide(tp, pds, out=np.full(5, np.nan), where=pds > 0)
    pr_ = np.nan_to_num(prec, nan=0.0); re_ = np.nan_to_num(rec_, nan=0.0)
    f1 = np.divide(2 * pr_ * re_, pr_ + re_, out=np.zeros(5), where=(pr_ + re_) > 0)
    at = y != 0; atn = int((at & (p == 0)).sum()); tc = int((at & (p != 0) & (p != y)).sum()); ac = int((at & (p == y)).sum()); na = int(at.sum()); nn = int((~at).sum())
    out = {"n": n, "accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()), "normal_fp_rate": float(cm[0, 1:].sum() / sup[0]),
           "normal_fp_count": float(cm[0, 1:].sum()), "attack_total": na, "normal_total": nn, "anomaly_recall": float(1 - atn / na),
           "attack_to_normal_rate": float(atn / na), "type_confusion_rate": float(tc / na), "type_confusion_count": float(tc),
           "precision": prec, "recall": rec_, "f1": f1, "support": sup.astype(int), "cm": cm, "cm_pred": pds.astype(int)}
    for i, c in enumerate(CLASSES): out[c.replace("/", "_") + "_recall"] = float(rec_[i]); out[c.replace("/", "_") + "_precision"] = float(prec[i]); out[c.replace("/", "_") + "_f1"] = float(f1[i])
    for nm, lab in (("ftp", "FTP-Patator"), ("ssh", "SSH-Patator")):
        m = (y == 3) & (act == lab); out[nm + "_support"] = int(m.sum()); out[nm + "_recall"] = float((p[m] == 3).mean()) if m.sum() else float("nan")
    return out

def group_w(ref):
    g = pd.read_parquet(ROOT / "results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet")
    g["session"] = g.session.astype(str); g["record"] = g.record.astype(int)
    base = ref[["session", "record", "y"]].copy()
    ga = base.merge(g[["session", "record", "group_id", "group_size"]], on=["session", "record"], how="left", validate="1:1")
    return 1.0 / ga["group_size"].to_numpy(float), int(ga["group_id"].nunique())

def group_f1(y, p, w):
    cm = np.bincount(y * 5 + p, weights=w, minlength=25).reshape(5, 5)
    rs = cm.sum(1); cs = cm.sum(0); dg = cm.diagonal()
    f1 = np.divide(2 * dg, np.maximum(rs + cs, 1e-300), out=np.zeros(5), where=(rs + cs) > 0)
    return float(f1.mean())

def section_ed_and_conclusions():
    log("\n== 3. 63-row error decomposition + independent 122B conclusions ==")
    t0 = time.time()
    P, keys_ok, y_ok, same_v = load_all()
    ref = P[("G1", 42)]; y = ref.y.to_numpy(np.int64); fold = ref.fold.to_numpy(); act = ref.activity.to_numpy()
    masks = {"per_seed_oof": np.ones(len(y), bool), "fold_a": fold == "fold_a", "fold_b": fold == "fold_b"}
    y1 = {s: P[("G1", s)].y.to_numpy(np.int64) for s in SEEDS}
    p1 = {s: P[("G1", s)].pred.to_numpy(np.int64) for s in SEEDS}
    p2 = {s: P[("G1_no_service", s)].pred.to_numpy(np.int64) for s in SEEDS}
    p3 = {s: P[("G1_no_graph", s)].pred.to_numpy(np.int64) for s in SEEDS}
    labels = CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]
    exp = {}
    for scope in ["per_seed_oof", "fold_a", "fold_b"]:
        for s in SEEDS:
            m = masks[scope]; yy = y; a = p1[s]; b = p2[s]
            # per class
            rows = {}
            for ci, c in enumerate(CLASSES):
                sel = m & (yy == ci)
                both = int((sel & (a == ci) & (b == ci)).sum()); o1 = int((sel & (a == ci) & (b != ci)).sum())
                o2 = int((sel & (a != ci) & (b == ci)).sum()); bw = int((sel & (a != ci) & (b != ci)).sum())
                if ci == 0:
                    cats = {k: 0 for k in ["both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type"]}; nt = bw
                else:
                    cats = {"both_miss": int((sel & (a == 0) & (b == 0)).sum()),
                            "only_g1_miss": int((sel & (a == 0) & (b != 0) & (b != ci)).sum()),
                            "only_g1_no_service_miss": int((sel & (b == 0) & (a != 0) & (a != ci)).sum()),
                            "both_wrong_type": int((sel & (a != 0) & (b != 0) & (a != ci) & (b != ci)).sum())}
                    nt = 0
                rows[c] = {"n_support": int(sel.sum()), "both_correct": both, "only_g1_correct": o1, "only_g1_no_service_correct": o2, "both_wrong": bw, **cats,
                           "both_wrong_attack_categories_sum": sum(cats.values()), "both_wrong_normal_truth": nt,
                           "both_wrong_total_components_sum": sum(cats.values()) + nt, "both_wrong_split_sum": sum(cats.values()),
                           "both_wrong_split_conserved": bool(sum(cats.values()) + nt == bw), "counts_conserve_n_support": bool(both + o1 + o2 + bw == int(sel.sum()))}
            for lab, cs in [("ALL_ATTACK", CLASSES[1:]), ("ALL_CLASSES", CLASSES)]:
                agg = {k: sum(rows[c][k] for c in cs) for k in ["n_support", "both_correct", "only_g1_correct", "only_g1_no_service_correct", "both_wrong",
                                                                "both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type", "both_wrong_attack_categories_sum", "both_wrong_normal_truth", "both_wrong_total_components_sum", "both_wrong_split_sum"]}
                agg["both_wrong_split_conserved"] = bool(agg["both_wrong_split_sum"] == agg["both_wrong_attack_categories_sum"] and agg["both_wrong_total_components_sum"] == agg["both_wrong"])
                agg["counts_conserve_n_support"] = bool(agg["both_correct"] + agg["only_g1_correct"] + agg["only_g1_no_service_correct"] + agg["both_wrong"] == agg["n_support"])
                rows[lab] = agg
            for lab in labels:
                exp[(scope, s, lab)] = rows[lab]
    ed = pd.read_csv(REV / "m4b_no_service_error_decomposition.csv"); sk = pd.read_csv(REV / "m4b_no_service_same_key_2x2.csv")
    cv = pd.read_csv(REV / "m4b_no_service_error_decomposition_120b_convention.csv")
    ed_bad = []; sk_bad = []; cv_bad = []
    for _, r in ed.iterrows():
        k = (str(r["scope"]), int(r["seed"]), str(r["true_class"])); e = exp.get(k)
        if e is None: ed_bad.append({"key": k, "field": "row"}); continue
        for f in ["n_support", "both_correct", "only_g1_correct", "only_g1_no_service_correct", "both_wrong", "both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type",
                  "both_wrong_attack_categories_sum", "both_wrong_normal_truth", "both_wrong_total_components_sum", "both_wrong_split_sum"]:
            if not close(r[f], e[f], 1e-9): ed_bad.append({"key": k, "field": f, "saved": r[f], "expected": e[f]})
        for f in ["both_wrong_split_conserved", "counts_conserve_n_support"]:
            if bool(r[f]) != e[f]: ed_bad.append({"key": k, "field": f})
    for _, r in sk.iterrows():
        k = (str(r["scope"]), int(r["seed"]), str(r["true_class"])); e = exp.get(k)
        if e is None: sk_bad.append({"key": k, "field": "row"}); continue
        for f in ["n_support", "both_correct", "only_g1_correct", "only_g1_no_service_correct", "both_wrong", "both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type",
                  "both_wrong_attack_categories_sum", "both_wrong_normal_truth", "both_wrong_total_components_sum"]:
            if f in sk.columns and not close(r[f], e[f], 1e-9): sk_bad.append({"key": k, "field": f, "saved": r[f], "expected": e[f]})
        if "sum_conserved" in sk.columns and bool(r["sum_conserved"]) is not True: sk_bad.append({"key": k, "field": "sum_conserved"})
    cap = {"only_g1_correct": "only_G1_correct", "only_g1_no_service_correct": "only_G1_no_service_correct"}
    for _, r in cv.iterrows():
        k = (str(r["scope"]), int(r["seed"]), str(r["true_class"])); e = exp.get(k)
        if e is None: cv_bad.append({"key": k, "field": "row"}); continue
        for f, ev in [("n_support", e["n_support"]), ("both_correct", e["both_correct"]), ("only_g1_correct", e["only_g1_correct"]), ("only_g1_no_service_correct", e["only_g1_no_service_correct"]),
                      ("both_wrong", e["both_wrong"]), ("both_wrong_both_normal", e["both_miss"]), ("both_wrong_G1_normal_no_service_wrong_type", e["only_g1_miss"]),
                      ("both_wrong_no_service_normal_G1_wrong_type", e["only_g1_no_service_miss"]), ("both_wrong_both_wrong_attack_type", e["both_wrong_type"]),
                      ("both_wrong_attack_categories_sum", e["both_wrong_attack_categories_sum"]), ("both_wrong_normal_truth", e["both_wrong_normal_truth"])]:
            col = cap.get(f, f)
            if not close(r[col], ev, 1e-9): cv_bad.append({"key": k, "field": col, "saved": r[col], "expected": ev})
        if bool(r["category_sum_plus_normal_truth_equals_both_wrong"]) is not True or bool(r["counts_conserve_n_support"]) is not True:
            cv_bad.append({"key": k, "field": "flags"})
    labs = sorted(set(ed["true_class"].astype(str)))
    sup_ok = (all(exp[("per_seed_oof", s, "ALL_CLASSES")]["n_support"] == 704192 and exp[("per_seed_oof", s, "ALL_ATTACK")]["n_support"] == 356494 for s in SEEDS)
              and all(exp[("fold_a", s, "ALL_CLASSES")]["n_support"] == 227699 and exp[("fold_a", s, "ALL_ATTACK")]["n_support"] == 45795 for s in SEEDS)
              and all(exp[("fold_b", s, "ALL_CLASSES")]["n_support"] == 476493 and exp[("fold_b", s, "ALL_ATTACK")]["n_support"] == 310699 for s in SEEDS))
    id_ok = (len(ed) == 63 and len(sk) == 63 and len(cv) == 63 and len(exp) == 63 and labs == sorted(labels) and ed["true_class"].notna().all() and (ed["true_class"].astype(str).str.strip() != "").all()
             and len(set(zip(ed.scope, ed.seed, ed.true_class))) == 63 and sup_ok)
    ed_ok = id_ok and not ed_bad and not sk_bad and not cv_bad
    rec("p1_error_decomposition_63_rows", bool(ed_ok),
        "63-row ED recomputed from REV OOF (G1 vs G1_no_service): exactly 63 unique (scope,seed,label) = 3 scopes × 3 seeds × 7 labels (5 classes + ALL_ATTACK + ALL_CLASSES); no NaN/empty labels; supports ALL_CLASSES 704,192 / ALL_ATTACK 356,494 (fold A 227,699/45,795; B 476,493/310,699); four attack-truth both-wrong subcounts and Normal-truth both-wrong recomputed; ALL_ATTACK both_wrong = 4 subcounts; ALL_CLASSES both_wrong = 4 attack subcounts + normal_truth; Normal row attack cats 0 and normal_truth=both_wrong; all conservation flags true; ED, same_key and 120B-convention (capitalized columns) 63/63 match",
        {"rows": 63, "labels": 7, "supports": [704192, 356494], "mismatches": []},
        {"ed_bad": ed_bad[:6], "sk_bad": sk_bad[:6], "cv_bad": cv_bad[:6], "id_ok": id_ok, "labs": labs, "keys_ok": keys_ok, "y_ok": y_ok, "oof_values_equal_origin": same_v})
    # ---- independent conclusions ----
    M = {}
    for arm in ARMS:
        for s in SEEDS:
            d = P[(arm, s)]; yy = d.y.to_numpy(np.int64); pp = d.pred.to_numpy(np.int64); aa = d.activity.to_numpy(); ff = d.fold.to_numpy()
            M[(arm, s, "per_seed_oof")] = metric(yy, pp, aa, ff)
            for f in FOLDS:
                mm = ff == f; M[(arm, s, f)] = metric(yy[mm], pp[mm], aa[mm], ff[mm])
    def mean(arm, field, scope="per_seed_oof"): return float(np.mean([M[(arm, s, scope)][field] for s in SEEDS]))
    macro_d = mean("G1", "macro_f1") - mean("G1_no_graph", "macro_f1")
    seed_d = [M[("G1", s, "per_seed_oof")]["macro_f1"] - M[("G1_no_graph", s, "per_seed_oof")]["macro_f1"] for s in SEEDS]
    fe = [float(np.mean([M[("G1", s, f)]["macro_f1"] - M[("G1_no_graph", s, f)]["macro_f1"] for f in FOLDS])) for s in SEEDS]
    fe_d = float(np.mean(fe))
    w, ng = group_w(ref)
    g1_grp = float(np.mean([group_f1(y1[s], p1[s], w) for s in SEEDS])); ng_grp = float(np.mean([group_f1(y1[s], p3[s], w) for s in SEEDS]))
    # F1/5 decomposition
    comp = {}
    for ci, c in enumerate(CLASSES):
        g = float(np.mean([M[("G1", s, "per_seed_oof")]["f1"][ci] for s in SEEDS]))
        n = float(np.mean([M[("G1_no_graph", s, "per_seed_oof")]["f1"][ci] for s in SEEDS]))
        comp[c] = (g - n) / 5 * 100
    comp_sum = sum(comp.values())
    # subgroups
    sub = {
        "WebAttack_precision": {a: mean(a, "WebAttack_precision") for a in ARMS},
        "BruteForce_recall": {a: mean(a, "BruteForce_recall") for a in ARMS},
        "fold_a_DoS_recall": {a: mean(a, "DoS_DDoS_recall", "fold_a") for a in ARMS},
        "fold_b_SSH_recall": {a: mean(a, "ssh_recall", "fold_b") for a in ARMS},
    }
    # bidirectional G1 vs G1_no_graph
    def bidir(ci_list, label):
        cells = 0
        for s in SEEDS:
            for f in FOLDS:
                m = masks[f]
                if label == "ALL_CLASSES": sel = m
                elif label == "ALL_ATTACK": sel = m & (y != 0)
                else: sel = m & (y == ci_list[0])
                if label in ("ALL_CLASSES", "ALL_ATTACK"):
                    o1 = int((sel & (p1[s] == y) & (p3[s] != y)).sum()); o3 = int((sel & (p3[s] == y) & (p1[s] != y)).sum())
                else:
                    ci = ci_list[0]; o1 = int((sel & (p1[s] == ci) & (p3[s] != ci)).sum()); o3 = int((sel & (p3[s] == ci) & (p1[s] != ci)).sum())
                if o1 > 0 and o3 > 0: cells += 1
        return cells
    bd = {c: bidir([i], c) for i, c in enumerate(CLASSES)}; bd["ALL_ATTACK"] = bidir([], "ALL_ATTACK"); bd["ALL_CLASSES"] = bidir([], "ALL_CLASSES")
    # 2027/A BF
    mm = masks["fold_a"] & (y == 3); bf_o1 = int((mm & (p1[2027] == 3) & (p3[2027] != 3)).sum()); bf_o3 = int((mm & (p3[2027] == 3) & (p1[2027] != 3)).sum())
    # four-way means
    fw = {k: float(np.mean([exp[("per_seed_oof", s, "ALL_ATTACK")][k] for s in SEEDS])) for k in ["both_miss", "only_g1_miss", "only_g1_no_service_miss", "both_wrong_type", "both_wrong_total_components_sum"]}
    fw["normal_both_wrong"] = float(np.mean([exp[("per_seed_oof", s, "Normal")]["both_wrong"] for s in SEEDS]))
    fw["all_classes_both_wrong"] = float(np.mean([exp[("per_seed_oof", s, "ALL_CLASSES")]["both_wrong"] for s in SEEDS]))
    # evidence_summary cross-check (ac3af167 content must equal recompute)
    ev = lj(R122 / "g3_prereg_evidence/evidence_summary.json")
    ev_bad = []
    for a in ARMS:
        for c in CLASSES:
            if not close(ev["five_class_means"][a][c], float(np.mean([M[(a, s, "per_seed_oof")]["f1"][CLASSES.index(c)] for s in SEEDS])), 1e-12): ev_bad.append(("five", a, c))
    for c in CLASSES:
        if not close(ev["f1_decomposition"]["delta_over_5_pp"][c], comp[c], 1e-9): ev_bad.append(("f1decomp", c))
    if not close(ev["f1_decomposition"]["sum_delta_over_5"], macro_d, 1e-9): ev_bad.append(("f1sum",))
    for k, ec_key in [("accuracy_mean", "accuracy"), ("macro_f1_mean", "macro_f1"), ("normal_fp_rate_mean", "normal_fp_rate"), ("anomaly_recall_mean", "anomaly_recall"), ("type_confusion_rate_mean", "type_confusion_rate")]:
        for a in ARMS:
            if not close(ev["key_subgroups"][k][a], mean(a, ec_key), 1e-12): ev_bad.append((k, a))
    for k, sk_, sc_ in [("webattack_precision", "WebAttack_precision", "per_seed_oof"), ("bruteforce_recall", "BruteForce_recall", "per_seed_oof"), ("fold_a_DOS_recall_mean", "DoS_DDoS_recall", "fold_a"), ("fold_b_SSH_recall_mean", "ssh_recall", "fold_b")]:
        for a in ARMS:
            if not close(ev["key_subgroups"][k][a], mean(a, sk_, sc_), 1e-12): ev_bad.append((k, a))
    if not close(ev["key_subgroups"]["fold_equal_macro_f1_mean"]["G1"], float(np.mean([float(np.mean([M[("G1", s, f)]["macro_f1"] for f in FOLDS])) for s in SEEDS])), 1e-12): ev_bad.append(("fold_equal",))
    bd_ev = {x["class"]: x["both_directions"] for x in ev["bidirectional"]["G1_vs_G1_no_graph"]}
    for c, n in bd.items():
        if bd_ev.get(c) != n: ev_bad.append(("bidir", c, bd_ev.get(c), n))
    if ev["one_sided_example"]["only_G1_correct"] != bf_o1 or ev["one_sided_example"]["only_G1_no_graph_correct"] != bf_o3: ev_bad.append(("onesided", bf_o1, bf_o3))
    for k, kk in [("both_wrong_both_normal", "both_miss"), ("only_g1_miss_no_service_wrong_type", "only_g1_miss"), ("only_no_service_miss_g1_wrong_type", "only_g1_no_service_miss"), ("both_wrong_type", "both_wrong_type"), ("both_wrong_attack_sum", "both_wrong_total_components_sum")]:
        if not close(ev["four_way_correction"][k], fw[kk], 1e-9): ev_bad.append(("fourway", k, ev["four_way_correction"][k], fw[kk]))
    nums_ok = (abs(macro_d - 0.018156502130402357) < 1e-9 and sum(1 for x in seed_d if x > 0) == 1 and abs(fe_d - (-0.0010492088545605016)) < 1e-9 and abs(g1_grp - ng_grp - 0.09664798730942419) < 1e-9
               and abs(comp["WebAttack"] - 7.002219015770903) < 1e-6 and abs(comp["Normal"] + 0.17453070529520387) < 1e-6 and abs(comp["Scan"] + 1.4498698741745386) < 1e-6
               and abs(comp["DoS/DDoS"] + 0.3165221163697862) < 1e-6 and abs(comp["BruteForce"] + 3.24564610689114) < 1e-6 and abs(comp_sum - 1.815650213040234) < 1e-6
               and abs(mean("G1", "accuracy") - 0.9444237745766304) < 1e-9 and abs(mean("G1_no_graph", "accuracy") - 0.9600236867218032) < 1e-9 and abs(mean("G1_no_service", "accuracy") - 0.8777686577902996) < 1e-9
               and abs(mean("G1", "normal_fp_rate") - 0.0037743482370716) < 1e-9 and abs(mean("G1_no_graph", "normal_fp_rate") - 0.0108887597857911) < 1e-9 and abs(mean("G1_no_service", "normal_fp_rate") - 0.0183367941911275) < 1e-9
               and abs(mean("G1", "anomaly_recall") - 0.9349619722445072) < 1e-9 and abs(mean("G1_no_graph", "anomaly_recall") - 0.9603321982043644) < 1e-9 and abs(mean("G1_no_service", "anomaly_recall") - 0.911509497121036) < 1e-9
               and abs(sub["WebAttack_precision"]["G1"] - 0.7259885393450217) < 1e-9 and abs(sub["WebAttack_precision"]["G1_no_service"] - 0.5142579424301063) < 1e-9 and abs(sub["WebAttack_precision"]["G1_no_graph"] - 0.29273321207765907) < 1e-9
               and abs(sub["BruteForce_recall"]["G1"] - 0.42148003566350994) < 1e-9 and abs(sub["BruteForce_recall"]["G1_no_service"] - 0.5395069760717126) < 1e-9 and abs(sub["BruteForce_recall"]["G1_no_graph"] - 0.6276054844695053) < 1e-9
               and abs(sub["fold_a_DoS_recall"]["G1"] - 0.1239293519995274) < 1e-9 and abs(sub["fold_a_DoS_recall"]["G1_no_service"] - 0.1804004961899699) < 1e-9 and abs(sub["fold_a_DoS_recall"]["G1_no_graph"] - 0.2941697678539784) < 1e-9
               and abs(sub["fold_b_SSH_recall"]["G1"] - 0.1578768865524843) < 1e-9 and abs(sub["fold_b_SSH_recall"]["G1_no_service"] - 0.3848284438415013) < 1e-9 and abs(sub["fold_b_SSH_recall"]["G1_no_graph"] - 0.3158102990221016) < 1e-9
               and bd == {"Normal": 6, "Scan": 4, "DoS/DDoS": 6, "BruteForce": 4, "WebAttack": 5, "ALL_ATTACK": 6, "ALL_CLASSES": 6} and bf_o1 == 0 and bf_o3 == 6091
               and abs(fw["both_miss"] - 11571.333333333334) < 1e-6 and abs(fw["only_g1_miss"] - 3775.3333333333335) < 1e-6 and abs(fw["only_g1_no_service_miss"] - 770.0) < 1e-6
               and abs(fw["both_wrong_type"] - 1918.3333333333333) < 1e-6 and abs(fw["both_wrong_total_components_sum"] - 18035.0) < 1e-6 and abs(fw["normal_both_wrong"] - 139.66666666666666) < 1e-6
               and abs(fw["all_classes_both_wrong"] - 18174.666666666668) < 1e-6 and not ev_bad)
    rec("conclusions_122b_recomputed", bool(nums_ok),
        "122B corrected conclusions recomputed from 9 OOF files: G1 vs G1_no_graph Macro-F1 +0.018157 (+1.82 pp), 1/3 seeds (+0.111694/−0.029508/−0.027717), fold-equal −0.001049 (advantage gone), group-equal +0.096648; F1/5 decomposition WebAttack +7.0022 pp, Normal −0.1745, Scan −1.4499, DoS −0.3165, BF −3.2456, sum +1.8157 pp = Macro delta; accuracy G1 94.4424% / NS 87.7769% / NG 96.0024%; normal FP 0.3774/1.8337/1.0889%; anomaly recall 93.4962/91.1509/96.0332%; type confusion 4.1062/13.5072/2.8678%; WebAttack precision 72.60/51.43/29.27%, BF recall 42.15/53.95/62.76%, A-fold DoS recall 12.39/18.04/29.42%, B-fold SSH 15.79/38.48/31.58%; bidirectional G1 vs NG: overall/ALL_ATTACK 6/6, Normal 6/6, Scan 4/6, DoS 6/6, BF 4/6, WebAttack 5/6; 2027/A BF only-G1 0 / only-NG 6,091; four-way ALL_ATTACK means both-miss 11,571.33 (largest), only-G1-miss 3,775.33, reverse 770.00, both-wrong-type 1,918.33, total 18,035.00; all-class both-wrong 18,174.67 (= attack + 139.67 normal); evidence_summary ac3af167… matches all recomputed values",
        {"macro_delta": 0.018157, "accuracy": [0.944424, 0.877769, 0.960024], "f1_decomp": comp, "bidir": bd},
        {"nums_ok": nums_ok, "ev_bad": ev_bad[:8], "macro_d": macro_d, "seed_d": seed_d, "fold_equal_d": fe_d, "group_d": g1_grp - ng_grp, "comp": comp, "bd": bd, "bf": [bf_o1, bf_o3], "fw": fw})
    log(f"ED/conclusions elapsed {time.time()-t0:.1f}s")
    return {"P": P, "M": M, "exp": exp, "fw": fw}

# ---------------- 4. P1 review + negatives, P1 postprocess/guards ----------------
def section_p1_evidence():
    log("\n== 4. P1 review negatives, postprocess rebuild, official option guards ==")
    t0 = time.time()
    vs = (ROOT / "scripts/p2/m4b_no_service_verify.py").read_text(encoding="utf-8")
    cm = (ROOT / "scripts/p2/m4b_no_service_common.py").read_text(encoding="utf-8")
    tr = (ROOT / "scripts/p2/m4b_no_service_train.py").read_text(encoding="utf-8")
    fn = (ROOT / "scripts/p2/m4b_no_service_finalize.py").read_text(encoding="utf-8")
    rev_ok = all(x in vs for x in ["def _expected_decomposition", "def _preds_for_report", '"both_miss"', '"only_g1_miss"', '"only_g1_no_service_miss"', '"both_wrong_type"',
                                    '"both_wrong_normal_truth"', '"both_wrong_total_components_sum"', "def _check_decomp_structure", "expected 63 rows", "known label/scope/seed",
                                    "convention_120b", "same_key_2x2"]) and "_expected_decomposition(preds, y, man)" in vs
    nr = lj(R122 / "negative_tests/negative_results.json")
    cases = {c["case"]: c for c in nr["cases"]}
    nr_ok = (nr.get("all_ok") is True and nr.get("n_cases") == 7 and len(cases) == 7
             and cases["clean_positive"]["returncode"] == 0 and cases["clean_positive"]["all_passed"] is True
             and all(cases[k]["expected"] == "reject" and cases[k]["returncode"] == 1 and cases[k]["all_passed"] is False and cases[k].get("first_diff") for k in
                     ["subitem_plus_one", "equal_transfer", "empty_label", "missing_row", "duplicate_row", "convention_tamper"])
             and cases["equal_transfer"]["mutation"].get("note", "").startswith("parent both_wrong and subitem sum unchanged")
             and cases["subitem_plus_one"]["first_diff"]["first"]["field"] == "both_miss"
             and cases["convention_tamper"]["first_diff"]["table"] == "convention_120b")
    # our independent rerun of the negative script (temp copies only)
    rnr = lj(REPRO / "negative_results.json") if (REPRO / "negative_results.json").is_file() else None
    rnr_ok = False
    rdetail = None
    if rnr is not None:
        rc = {c["case"]: c for c in rnr["cases"]}
        rnr_ok = (rnr.get("all_ok") is True and rnr.get("n_cases") == 7 and len(rc) == 7 and rc["clean_positive"]["returncode"] == 0 and rc["clean_positive"]["all_passed"] is True
                  and all(rc[k]["returncode"] == 1 and rc[k]["all_passed"] is False and rc[k].get("first_diff") for k in ["subitem_plus_one", "equal_transfer", "empty_label", "missing_row", "duplicate_row", "convention_tamper"])
                  and rc["equal_transfer"]["first_diff"]["first"]["field"] in ("both_miss", "only_g1_miss") and rc["subitem_plus_one"]["first_diff"]["first"]["field"] == "both_miss")
        rdetail = {k: [rc[k]["returncode"], rc[k]["all_passed"], (rc[k].get("first_diff") or {}).get("table")] for k in rc}
    rec("p1_review_independent_subcounts_negatives", bool(rev_ok and nr_ok and rnr_ok),
        "review code independently recomputes all 63 rows' outer counts + four attack both-wrong subcounts (both_miss / only_g1_miss / only_g1_no_service_miss / both_wrong_type) + Normal-truth both_wrong from per-flow OOF predictions; structure checks reject empty label, missing row, duplicate/extra row; negative evidence 7/7 (clean rc0 pass; subitem +1, equal transfer, empty label, missing row, duplicate row, 120B tamper → rc1/all_passed=false with first diff; equal-transfer keeps parent/sum unchanged and is still caught); AUDIT independent rerun of negative script on temp copies matches 7/7 (no official writes)",
        {"negatives": 7, "reject": 6, "independent_rerun": True},
        {"rev_ok": rev_ok, "evidence": {k: [cases[k]["returncode"], cases[k]["all_passed"], (cases[k].get("first_diff") or {}).get("table")] for k in cases}, "rerun_ok": rnr_ok, "rerun": rdetail})
    # postprocess source
    common_ok = all(x in cm for x in ["def build_no_service_oof", "def run_post_steps", "missing per-run fold predictions (stop and locate)", "build_no_service_oof"])
    train_ok = all(x in tr for x in ["--post-only", "nsc.run_post_steps", "m4b_no_service_common.run_post_steps", "REFUSE: test-only options are not allowed on the official run directory"])
    fin_ok = "run_post_steps" in fn and "m4b_no_service_common" in fn
    rb = lj(R122 / "postprocess/rebuild_evidence.json")
    c = rb["cases"]["clean_rebuild_two_runs"]; mf = rb["cases"]["missing_one_fold"]
    rb_ok = (rb.get("all_ok") is True and c["first_rc"] == 0 and c["second_rc"] == 0 and c["oof_files_rebuilt"] == 3 and c["oof_hashes_equal_revision"] is True
             and allv(c["report_table_hashes_equal_revision"]) and c["ed_rows"] == 63 and allv(c["weights_unchanged_run1"]) and allv(c["logs_unchanged_run1"])
             and allv(c["fold_predictions_unchanged_run1"]) and allv(c["weights_unchanged_run2"]) and allv(c["logs_unchanged_run2"]) and allv(c["fold_predictions_unchanged_run2"])
             and mf["rc"] != 0 and "fold_b|2027" in mf["error"] and "arch/predictions/per_run/G1_no_service/fold_b_seed_2027.parquet" in mf["error"]
             and mf["locates_fold_seed_path"] is True and mf["stopped_before_oof_write"] is True and mf["weights_unchanged"] is True and mf["logs_unchanged"] is True)
    # our independent rebuild rerun
    rrb = lj(REPRO / "rebuild_evidence.json") if (REPRO / "rebuild_evidence.json").is_file() else None
    rrb_ok = False; rrb_detail = None
    if rrb is not None:
        rc = rrb["cases"]["clean_rebuild_two_runs"]; rm = rrb["cases"]["missing_one_fold"]
        cur_oof = {p.name: sha(p) for p in (REV / "arch/predictions").glob("G1_no_service_seed_*_oof.parquet")}
        rrb_ok = (rrb.get("all_ok") is True and rc["first_rc"] == 0 and rc["second_rc"] == 0 and rc["oof_files_rebuilt"] == 3 and rc["oof_hashes_equal_revision"] is True
                  and rc.get("oof_hash_details") == cur_oof and allv(rc["report_table_hashes_equal_revision"]) and rc["ed_rows"] == 63
                  and allv(rc["weights_unchanged_run1"]) and allv(rc["logs_unchanged_run1"]) and allv(rc["fold_predictions_unchanged_run1"])
                  and allv(rc["weights_unchanged_run2"]) and allv(rc["logs_unchanged_run2"]) and allv(rc["fold_predictions_unchanged_run2"])
                  and rm["rc"] != 0 and "fold_b|2027" in rm["error"] and "fold_b_seed_2027.parquet" in rm["error"] and rm["locates_fold_seed_path"] is True
                  and rm["stopped_before_oof_write"] is True and rm["weights_unchanged"] is True and rm["logs_unchanged"] is True)
        rrb_detail = {"clean_rc": [rc["first_rc"], rc["second_rc"]], "oof_equal": rc["oof_hashes_equal_revision"], "hash_details_match": rc.get("oof_hash_details") == cur_oof,
                      "tables": allv(rc["report_table_hashes_equal_revision"]), "ed_rows": rc["ed_rows"], "missing": [rm["rc"], rm["locates_fold_seed_path"], rm["stopped_before_oof_write"]]}
    # official option guards
    og = lj(R122 / "postprocess/official_option_guards.json")
    og_ok = (og.get("unchanged") is True and og["before"]["checksums_sha"] == RUN_CKSUM and og["after"]["checksums_sha"] == RUN_CKSUM and og["before"]["n"] == 260 and og["after"]["n"] == 260
             and len(og["cases"]) == 4 and all(x["returncode"] == 1 and x["ok"] is True and any("REFUSE: test-only options are not allowed on the official run directory" in s for s in x["stderr_tail"]) for x in og["cases"])
             and {x["flag"] for x in og["cases"]} == {"--no-snapshots", "--skip-preflight-check", "--skip-post", "--test-budget"})
    rog = lj(REPRO / "official_option_guards.json") if (REPRO / "official_option_guards.json").is_file() else None
    rog_ok = False
    if rog is not None:
        rog_ok = (rog.get("unchanged") is True and rog["before"]["checksums_sha"] == RUN_CKSUM and rog["after"]["checksums_sha"] == RUN_CKSUM
                  and len(rog["cases"]) == 4 and all(x["returncode"] == 1 and x["ok"] is True and any("REFUSE: test-only options" in s for s in x["stderr_tail"]) for x in rog["cases"]))
    rec("p1_postprocess_shared_and_guards", bool(common_ok and train_ok and fin_ok and rb_ok and rrb_ok and og_ok and rog_ok),
        "shared postprocess: build_no_service_oof (missing-fold localisation before any OOF write) + run_post_steps (OOF merge→verify→report→supplement→review) in common; train --post-only and finalize wrapper share it; official-run test-only options refused before writes. Evidence: clean rebuild two runs rc0, 3 OOF rebuilt with hashes equal REV, report tables equal, ED 63 rows, weights/logs/fold-preds unchanged run1/run2; missing fold_b_seed_2027 → rc1 with exact fold/path, no OOF written, weights/logs unchanged; 4 guards rc1 REFUSE, original 121 RUN unchanged 260/0f6de3e2…. AUDIT independent rerun on temp copies reproduces rebuild, missing-fold and guard outcomes",
        {"rebuild_two_runs": "rc0/rc0", "oOF": 3, "missing_fold": "fold_b|2027", "guards": 4},
        {"common_ok": common_ok, "train_ok": train_ok, "fin_ok": fin_ok, "rb_ok": rb_ok, "rerun_ok": rrb_ok, "rerun": rrb_detail, "og_ok": og_ok, "rog_ok": rog_ok})
    # REV postprocess TV/IR and manifest post_steps
    tv = lj(REV / "technical_verification.json"); ir = lj(REV / "independent_review.json"); man = lj(REV / "run_manifest.json")
    edc = ir.get("error_decomposition_full_check", {})
    tv_ir_ok = (tv.get("all_passed") is True and tv.get("exit_code") == 0 and tv.get("n_new_tasks_passed") == 6 and tv.get("n_new_tasks") == 6
                and ir.get("all_passed") is True and ir.get("exit_code") == 0 and ir.get("main_table_ok") is True and ir.get("g1_no_graph_reuse_sha_unchanged") is True
                and edc.get("ok") is True and edc.get("ed", {}).get("n_rows") == 63 and edc.get("ed", {}).get("n_mismatches") == 0
                and edc.get("same_key", {}).get("n_mismatches") == 0 and edc.get("convention_120b", {}).get("n_mismatches") == 0
                and [p.get("name") for p in man.get("post_steps", [])] == ["build_no_service_oof", "technical_verification", "report", "supplement", "independent_review"]
                and all(p.get("returncode") == 0 for p in man.get("post_steps", [])) and man.get("post_steps_all_passed") is True)
    rec("rev_postprocess_tv_ir", bool(tv_ir_ok),
        "REV unified postprocess results: manifest post_steps = build_no_service_oof → technical_verification → report → supplement → independent_review, all rc=0, post_steps_all_passed=true; technical_verification all_passed=true (exit 0, 6/6 new tasks); independent_review all_passed=true (exit 0, elapsed %.2f s, main_table_ok, G1_no_graph reuse hash unchanged), full ED check 63/63 rows 0 mismatches (ED/same-key/120B), 0 structure issues" % float(ir.get("elapsed_s", 0)),
        {"post_steps": 5, "tv": True, "ir": True, "ed": [63, 0]}, {"tv": [tv.get("all_passed"), tv.get("exit_code"), tv.get("n_new_tasks_passed")], "ir": [ir.get("all_passed"), ir.get("exit_code"), ir.get("elapsed_s")], "edc_ok": edc.get("ok")})
    log(f"P1 evidence elapsed {time.time()-t0:.1f}s")

# ---------------- 5. P2 order evidence ----------------
def section_order():
    log("\n== 5. P2 per-epoch order evidence (v2) and legacy 121 ==")
    t0 = time.time()
    ad = (ROOT / "scripts/p2/m4b_train_adapter.py").read_text(encoding="utf-8")
    tr = (ROOT / "scripts/p2/m4b_no_service_train.py").read_text(encoding="utf-8")
    vs = (ROOT / "scripts/p2/m4b_no_service_verify.py").read_text(encoding="utf-8")
    src_ok = all(x in ad for x in ["def epochs_evidence_digest", "def check_full_forward_sequence", "window_index_sequence", "window_sequence_digest", "fingerprint_digest", "expected_fingerprint_digest", "matches_plan", "actual_epochs"]) \
             and all(x in tr for x in ["order_evidence_version", "actual_epochs", "actual_epochs_sha256"]) \
             and all(x in vs for x in ["def verify_epoch_order_evidence", "order_epoch_evidence", "legacy", "def verify_task", "actual_epochs"])
    oe = lj(R122 / "order_evidence/order_evidence.json")
    c = oe["cases"]
    ev_ok = (oe.get("all_ok") is True and oe.get("no_formal_training") is True
             and c["new_run_per_epoch_trace"]["order_evidence_version"] == 2 and c["new_run_per_epoch_trace"]["epochs_run"] == 1 and c["new_run_per_epoch_trace"]["n_train"] == 142
             and c["new_run_per_epoch_trace"]["all_sequences_fixed_order"] is True and c["new_run_per_epoch_trace"]["all_matches_plan"] is True
             and c["new_run_per_epoch_trace"]["actual_epochs_sha256_binds"] is True and c["new_run_per_epoch_trace"]["audit_version"] == 2 and c["new_run_per_epoch_trace"]["audit_digest_matches_trace"] is True
             and c["clean_v2_verify"]["rc"] == 0 and c["clean_v2_verify"]["passed"] is True and c["clean_v2_verify"]["order_epoch_evidence"]["passed"] is True
             and c["clean_v2_verify"]["order_epoch_evidence"]["legacy"] is False and c["clean_v2_verify"]["order_epoch_evidence"]["version"] == 2
             and all(c[k]["rc"] == 1 and c[k]["passed"] is False and "order_epoch_evidence" in c[k].get("failed_checks", []) and c[k]["order_epoch_evidence"]["passed"] is False for k in
                     ["tamper_permutation", "tamper_truncation", "tamper_fingerprint_digest", "tamper_sequence_digest"])
             and c["legacy_121_trace"]["passed"] is True and c["legacy_121_trace"]["order_epoch_evidence"]["legacy"] is True and c["legacy_121_trace"]["order_epoch_evidence"]["version"] == 1
             and oe.get("legacy_order_traces_unchanged_origin_vs_revision") is True and len(oe.get("legacy_trace_sha256", {})) == 6)
    # old 121 traces: legacy shapes, no retrofitted per-epoch fields
    old_bad = []
    for s in SEEDS:
        for f in FOLDS:
            p = REV / f"arch/order_traces/G1_no_service/{f}_seed_{s}.json"; d = lj(p)
            if "order_evidence_version" in d or "actual_epochs" in d or "actual_epochs_sha256" in d: old_bad.append(p.name)
            if sha(p) != sha(ORIG / p.relative_to(REV)): old_bad.append(p.name + ":changed")
    # our independent rerun
    roe = lj(REPRO / "order_evidence.json") if (REPRO / "order_evidence.json").is_file() else None
    roe_ok = False; rdetail = None
    if roe is not None:
        rc = roe["cases"]
        roe_ok = (roe.get("all_ok") is True and rc["new_run_per_epoch_trace"]["order_evidence_version"] == 2 and rc["clean_v2_verify"]["rc"] == 0 and rc["clean_v2_verify"]["passed"] is True
                  and rc["clean_v2_verify"]["order_epoch_evidence"]["passed"] is True
                  and all(rc[k]["rc"] == 1 and rc[k]["passed"] is False and "order_epoch_evidence" in rc[k].get("failed_checks", []) for k in
                          ["tamper_permutation", "tamper_truncation", "tamper_fingerprint_digest", "tamper_sequence_digest"])
                  and rc["legacy_121_trace"]["passed"] is True and rc["legacy_121_trace"]["order_epoch_evidence"]["legacy"] is True)
        rdetail = {"trace_version": rc["new_run_per_epoch_trace"]["order_evidence_version"], "clean_rc": rc["clean_v2_verify"]["rc"],
                   "tamper": {k: [rc[k]["rc"], rc[k]["passed"]] for k in ["tamper_permutation", "tamper_truncation", "tamper_fingerprint_digest", "tamper_sequence_digest"]},
                   "legacy": rc["legacy_121_trace"]["order_epoch_evidence"]["legacy"]}
    rec("p2_per_epoch_order_evidence", bool(src_ok and ev_ok and not old_bad and roe_ok),
        "v2 per-epoch actual order evidence: adapter records compact per-epoch window_index_sequence + window_sequence_digest + fingerprint_digest + expected_fingerprint_digest + matches_plan from real forward hooks (not plan copied); train writes order_evidence_version=2 / actual_epochs / actual_epochs_sha256; verify recomputes each epoch and enforces for v2. Evidence: temp --test-budget 1 run (1 task/1 epoch, non-formal) writes v2 trace (n_train 142, fixed order), verify --mode task passes with order_epoch_evidence passed/legacy=false; permutation, truncation, fingerprint_digest and sequence_digest tampering → rc1 failed order_epoch_evidence; legacy 121 trace passes legacy=true/version 1. Old six 121 order traces byte-identical and contain no retrofitted actual_epochs/order_evidence_version. AUDIT independent temp rerun reproduces v2 trace, clean pass, 4 tamper rejections and legacy pass",
        {"v2": True, "tamper_rejected": 4, "legacy": True, "old_traces": 6},
        {"src_ok": src_ok, "ev_ok": ev_ok, "old_bad": old_bad, "rerun_ok": roe_ok, "rerun": rdetail})
    log(f"order elapsed {time.time()-t0:.1f}s")

# ---------------- 6. Tests, G3 draft, docs, main ----------------
def section_tests_g3_docs(docs):
    log("\n== 6. Tests (18+6+16+21+9+16=86), G3 draft/no-impl, docs content ==")
    t0 = time.time()
    suites = [("test_18.log", 18, "tests/p2/test_m4b_no_service.py"), ("test_6.log", 6, "tests/p2/test_m4b_no_service_122b.py"),
              ("test_16.log", 16, "tests/p2/test_m4b_nograph.py"), ("test_21.log", 21, "tests/p2/test_m4b_nograph_120b.py"),
              ("test_9.log", 9, "tests/p2/test_m4b_nograph_temporal.py"), ("test_16b.log", 16, "tests/p2/test_m4b_nograph_temporal_120b.py")]
    res = []; total = 0
    for fn, n, rel in suites:
        p = AUD / "_run" / fn; txt = p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else ""
        mm = re.findall(r"Ran (\d+) tests", txt); rc = re.findall(r"EXIT=(\d+)", txt)
        ok = bool(mm and int(mm[-1]) == n and rc and rc[-1] == "0" and re.search(r"^OK\s*$", txt, re.M))
        res.append({"file": fn, "rel": rel, "ran": int(mm[-1]) if mm else None, "rc": rc[-1] if rc else None, "ok": ok}); total += n if ok else 0
    stored = {"tests_step1.log": 18, "tests_step2.log": 18, "tests_step3.log": 18, "tests_122b_unit.log": 6}
    st_bad = []
    for fn, n in stored.items():
        tx = (R122 / fn).read_text(encoding="utf-8", errors="ignore")
        if f"Ran {n} tests" not in tx or not re.search(r"^OK\s*$", tx, re.M): st_bad.append(fn)
    # REV/RUN still intact after tests
    re_ok = (sha(RUN / "checksums.txt") == RUN_CKSUM and sha(REV / "checksums.txt") == REV_CKSUM)
    t_ok = all(x["ok"] for x in res) and total == 86 and not st_bad and re_ok
    rec("tests_86_independent", bool(t_ok),
        "AUDIT independently reran all six suites (python -B) in this audit on the current tree: test_m4b_no_service 18/18, test_m4b_no_service_122b 6/6, test_m4b_nograph 16/16, test_m4b_nograph_120b 21/21, test_m4b_nograph_temporal 9/9, test_m4b_nograph_temporal_120b 16/16 = 86/86 OK, all exit 0; stored REV logs show 18/18 (step1/2/3) and 6/6; frozen RUN and REV checksum files unchanged after tests",
        {"tests": [18, 6, 16, 21, 9, 16], "total": 86}, {"suites": res, "stored_bad": st_bad, "checksums_unchanged": re_ok})
    # G3 prereg draft + formula corrections + no implementation
    td = docs["tdraft"]; tb = docs["t122b"]
    req_d = ["草案，不是执行授权", "残差门控", "f + z*g", "拼接投影", "Linear(64,32)([f,g])", "G1 父模型", "f + g", "z*f + (1-z)*g", "仅作备选", "不追加第三组",
             "2,080", "93,189", "12 次", "无邻居", "LayerNorm(32)", "G1_no_graph", "96.0024", "+0.50 pp", "1.00 pp", "0.50 pp", "−0.005", "2/3", "GPT", "用户另行授权",
             "本轮不实现 G3 代码、不训练 G3", "oracle", "同权重", "验证标签", "无独立密封测试", "静态线性融合", "会改变 f 的系数", "不能称为保留 G1 单位系数流残差",
             "不报告 oracle 上限为收益", "禁止", "不得", "仅此 12 次", "两臂均未通过", "门控诊断", "描述性", "批准流程", "冻结清单"]
    miss_d = [x for x in req_d if x not in td]
    # exactly one G3 draft file; no G3 model implementation in scripts/commits; no G3 checkpoints (checked in rev)
    g3_docs = sorted(p.name for p in (ROOT / "docs").glob("122B-G3*"))
    g3_script_hits = []
    for p in (ROOT / "scripts").rglob("*.py"):
        tx = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"f\s*\+\s*z\s*\*\s*g|gated_residual|G3Model|class\s+G3|g3_residual", tx): g3_script_hits.append(str(p.relative_to(ROOT)))
    commits = subprocess.run(["git", "log", "--format=%h %s", "-4"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip().splitlines()
    commit_files = subprocess.run(["git", "log", "--name-only", "--format=", "-4"], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    cf = sorted(set(x.strip() for x in commit_files if x.strip()))
    g3_impl = [f for f in cf if ("g3" in f.lower() and f.startswith("scripts/")) or ("g3_model" in f.lower())]
    commits_ok = ([c.split()[0] for c in commits] == ["486ff3a", "e398e65", "145363a", "3eed771"]) and not g3_impl and not g3_script_hits
    g3_ok = not miss_d and len(g3_docs) == 1 and g3_docs[0] == "122B-G3正式实验预登记草案.md" and commits_ok and "本轮不实现、不训练 G3" in tb
    rec("g3_prereg_draft_and_no_g3_impl", bool(g3_ok),
        "one G3 prereg draft only (docs/122B-G3正式实验预登记草案.md; 120 lines; DRAFT status, not authorization): two arms — residual gating f+z*g (z=sigmoid(Linear(64,32)([f,g]))) and concat projection Linear(64,32)([f,g]) — parent G1 (f+g), no-neighbor f, same LayerNorm(32)/head, +2,080 params each (91,109→93,189), 12 future runs (2 folds × 3 seeds × 2 arms); original guide weighted fusion z*f+(1-z)*g described as alternative only, not a third group; comparison objects = other arm + G1 parent + independent G1_no_graph; accuracy must be compared with G1_no_graph 96.0024%; prewritten success criteria (mean >0, ≥2/3 seeds, worst ≥−0.005, fold-equal >0) and cost thresholds (FP +0.50 pp, recall −1.00 pp, type +1.00 pp, accuracy −0.50 pp); gate diagnostics descriptive; oracle/same-weight not gains; dev-sharing/early-stop/no independent test/no significance; requires GPT final formula/control/threshold approval + user authorization; no G3 code/implementation in scripts or commits; no G3 checkpoints",
        {"drafts": 1, "arms": 2, "params": 93189, "runs": 12, "g3_impl": 0}, {"missing": miss_d, "g3_docs": g3_docs, "script_hits": g3_script_hits, "g3_impl_files": g3_impl, "commits": commits})
    # 122B content/claims/links/hash tokens
    tb_txt = docs["t122b"]
    req_b = ["63 行", "63 个唯一组合", "356,494", "704,192", "45,795", "227,699", "310,699", "476,493", "9 行空类别", "7/7", "子项等量转移", "120B 表篡改",
             "缺折", "fold_b|2027", "两次运行", "4 个测试专用选项", "54 个", "逐字节一致", "order_evidence_version=2", "legacy", "置换", "截断", "fingerprint_digest", "window_sequence_digest",
             "18/18", "6/6", "91,109", "93,189", "2,080", "12 次", "f+z*g", "z*f+(1-z)*g", "f + g", "静态线性融合", "会改变 f 的系数", "保留 G1 单位系数流残差", "表述错误",
             "WebAttack", "+7.0022 pp", "−0.1745 pp", "−1.4499 pp", "−0.3165 pp", "−3.2456 pp", "+0.018157", "−0.001049", "94.4424%", "87.7769%", "96.0024%",
             "0.3774%", "1.8337%", "1.0889%", "93.4962%", "91.1509%", "96.0332%", "72.60%", "51.43%", "29.27%", "42.15%", "53.95%", "62.76%", "12.39%", "18.04%", "29.42%",
             "15.79%", "38.48%", "31.58%", "6/6", "4/6", "5/6", "6,091", "11,571.33", "3,775.33", "770.00", "1,918.33", "18,035.00", "139.67", "18,174.67",
             "尚无稳定全面领先", "必须同时与 G1_no_graph 比较", "删除服务", "0 次", "未实现或训练 G3", "252/252", "3ef01ee1", "a8abfeb0", "GPT"]
    miss_b = [x for x in req_b if x not in tb_txt]
    links_b = re.findall(r"\]\(([^)]+)\)", tb_txt)
    bad_b = [l for l in links_b if not l.startswith(("http://", "https://", "#", "mailto:")) and not (DOCS122B.parent / l.split("#")[0]).resolve().exists()]
    toks_b = sorted(set(re.findall(r"`([0-9a-f]{8,64})(?:…)?`", tb_txt)))
    pool = {"0f6de3e2", "3ef01ee1", "8388e7fa", "90f3b3ff", "9dfd1ae0", "a8abfeb0", "cd12249a", "e5bf075f", "d2318c9a", "6e1e1935"}
    tok_bad = [x for x in toks_b if not any(x.startswith(p) or p.startswith(x) for p in pool)]
    # old erroneous statements absent as claims (check corrected statements)
    old_wrong = ["所有攻击类均 6/6 双向", "G1 稳定全面领先", "删除服务提高准确率", "全部服务信息无用"]
    # allow only explicitly negated occurrences
    neg_ok = True
    for phrase in old_wrong:
        for m in re.finditer(re.escape(phrase), tb_txt):
            ctx = tb_txt[max(0, m.start() - 30):m.start()]
            if "不能" not in ctx and "不得" not in ctx and "并非" not in ctx: neg_ok = False
    docs_ok = not miss_b and not bad_b and not tok_bad and neg_ok
    rec("docs122b_content_claims", bool(docs_ok),
        "docs/122B (147 lines, 21,497 B, 18 links/0 broken) documents: 63-row ED fix (63 unique combos, supports 356,494/704,192 and folds, 9 empty rows cause, 120B semantics), review independent subcounts + 7/7 negatives (incl equal transfer & 120B tamper), unified postprocess (two clean rebuilds, missing fold_b|2027 localisation, 4 official option refusals), v2 per-epoch order evidence (permutation/truncation/digest tamper; legacy), 54 artifacts unchanged, 18/18 & 6/6 tests, corrected conclusions (Macro +0.018157 1/3; F1/5 WebAttack +7.0022 pp, Normal −0.1745, Scan −1.4499, DoS −0.3165, BF −3.2456; accuracy 94.4424/87.7769/96.0024%; FP 0.3774/1.8337/1.0889%; recall 93.4962/91.1509/96.0332%; subgroups; bidirectional 6/6,4/6,6/6,4/6,5/6; 2027/A BF 0 vs 6,091; four-way 11,571.33 largest, 18,035.00, 18,174.67), G3 formula corrections (f+z*g, z*f+(1-z)*g alternative, f+g father, concat static), G3 not implemented/trained, 0 new formal training, frozen 122/122A/original 252/252; all 8 cited hashes resolve; no overclaim",
        {"missing": [], "old_wrong_unnegated": [], "links": [18, 0], "hash_tokens_bad": []},
        {"missing": miss_b, "links": len(links_b), "bad": bad_b, "tok_bad": tok_bad, "neg_ok": neg_ok})
    # minor documentation timing/historical notes (non-blocking; docs may be updated with audit status)
    ir_elapsed = float(lj(REV / "independent_review.json").get("elapsed_s", 0))
    rev_txts = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in REV.rglob("*") if p.is_file() and p.suffix in (".json", ".md", ".txt", ".log") and p.name != "checksums.txt")
    warn_notes = []
    if "23.49 s" in tb_txt and abs(ir_elapsed - 23.49) > 0.01:
        warn_notes.append("122B §1.1 cites independent_review.json rerun 23.49 s (Step-1 review; step1_summary); after Step-3 unified postprocess the current final independent_review.json reports elapsed_s %.2f s (all_passed=true, 0 mismatches unchanged). Clarify Step-1 23.49 s vs final %.2f s." % (ir_elapsed, ir_elapsed))
    if "9dfd1ae0" in tb_txt and "9dfd1ae0" not in rev_txts:
        warn_notes.append("122B §1.4 cites Step-3 root checksums hash 9dfd1ae0… (291/291); that file was overwritten by Step 4 and the hash is not recoverable from current REV evidence; current root 6caac0d9… 299/299 verified. Suggest noting it as a Step-3 recorded value not preserved, or dropping the hash.")
    rec("docs122b_minor_timing_notes", not warn_notes,
        "minor non-blocking documentation notes: (1) §1.1 23.49 s is the Step-1 review; final independent_review.json after Step-3 is %.2f s (still all_passed, 0 mismatches); (2) Step-3 root checksum 9dfd1ae0… is not preserved/recoverable in REV (current root 6caac0d9… 299/299 verified). Neither affects results, evidence, fixes or G3 draft; optional clarification when adding audit status." % ir_elapsed,
        {"notes": 0}, {"notes": warn_notes}, status=("PASS" if not warn_notes else "WARN"))
    # audit status pending INFO (122B waits for audit addendum)
    pend = ("定向 addendum" in tb_txt or "audit addendum" in tb_txt or "审计 addendum" in tb_txt) and "results/audit_122B/" in tb_txt
    rec("docs122b_audit_status_pending", pend,
        "docs/122B says final root checksums are in step4_summary.json and the audit addendum; external audit results/audit_122B/ PASS status is pending (expected at audit time; lead will add status and bind final docs hashes via addendum)",
        {"pending_expected": True}, {"pending": pend}, status="INFO")
    log(f"tests/g3/docs elapsed {time.time()-t0:.1f}s")

def main():
    t0 = time.time()
    log(f"audit_122B independent verification started {datetime.now().isoformat(timespec='seconds')} (root={ROOT})")
    docs = section_docs_state()
    rev = section_rev()
    ctx = section_ed_and_conclusions()
    section_p1_evidence()
    section_order()
    section_tests_g3_docs(docs)
    summary = {k: sum(1 for r in RESULTS if r["status"] == k) for k in ("PASS", "FAIL", "INFO", "WARN")}
    elapsed = round(time.time() - t0, 1)
    log("\n== Summary =="); log(f"checks: {summary}; elapsed={elapsed}s")
    for k in ("FAIL", "WARN"):
        ids = [r["id"] for r in RESULTS if r["status"] == k]
        if ids: log(f"{k} checks: " + ", ".join(ids))
    out = {"script": "results/audit_122B/verify.py", "audit": "audit_122B", "generated_at": datetime.now().isoformat(timespec="seconds"), "root": str(ROOT), "elapsed_s": elapsed, "summary": summary, "checks": RESULTS}
    (AUD / "check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"audit_122B independent verification — {datetime.now().isoformat(timespec='seconds')}", f"root={ROOT}", f"checks: PASS={summary['PASS']}, FAIL={summary['FAIL']}, INFO={summary['INFO']}, WARN={summary['WARN']}; elapsed={elapsed}s", ""]
    for r in RESULTS:
        lines.append(f"[{r['status']}] {r['id']}: {r['detail']}")
        if r.get("expected") is not None or r.get("actual") is not None:
            lines.append(f"       expected={r.get('expected')!r}\n       actual  ={r.get('actual')!r}")
    lines += ["", f"SUMMARY PASS={summary['PASS']} FAIL={summary['FAIL']} INFO={summary['INFO']} WARN={summary['WARN']} elapsed={elapsed}s"]
    (AUD / "check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if summary["FAIL"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
