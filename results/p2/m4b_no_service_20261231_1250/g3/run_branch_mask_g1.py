#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G3 Phase 1 — inference-only branch-masking diagnostics on frozen G1 weights.

Task 121 §5: "若需要推理诊断，可用冻结 G1 在 eval 模式下比较完整、屏蔽图路径、
屏蔽流路径，固定同一分类头，不更新权重。该结果不能直接解释为门控可达到的成绩。"

What this script does (and does NOT do)
---------------------------------------
* Loads the 6 frozen M4-B G1 checkpoints (2 folds x 3 seeds), eval mode, no_grad.
  No optimizer is constructed; no parameter is updated.  Weight hashes are
  checked before/after inference.
* For the same 2,112,576 held-out OOF rows (6 checkpoints; 704,192 unique
  supervised flows per seed) it computes logits under three interventions that
  use the SAME trained weights, SAME LayerNorm, SAME classifier, SAME flow
  encoder and SAME graph encoder:

    full_g1    : logits = classifier(norm(h_flow + graph_proj))
    graph_zero : logits = classifier(norm(h_flow))            (graph contribution
                 set to zero; identical to a G1_no_graph forward built from the
                 same G1 state dict, verified)
    flow_zero  : logits = classifier(norm(graph_proj))        (flow residual
                 removed; graph path + LayerNorm + classifier only; graph_proj
                 keeps the incoming-edge zeroing for isolated flows)

  These are inference-only same-weight interventions.  They are NOT independent
  trained models: `graph_zero` re-uses a head/normalisation trained with the
  graph residual present; `flow_zero` re-uses a graph encoder trained jointly
  with the flow residual.  Neither is a gate's achievable performance, and the
  post-hoc "pick whichever branch is right per row" count is an oracle, not a
  realisable gain.
* Compares full_g1 to the frozen G1 replay OOF (0 flips, prob diff 0 expected),
  and compares same-weight `graph_zero` to the independently trained
  G1_no_graph OOF (120B) to make the distinction explicit.
* Writes per-row probabilities/labels, per-seed/fold/class metrics,
  complementarity (2x2 correctness, both-wrong attack breakdown, net class
  changes), per-window contributions, verification and a manifest of hashes.

Read-only with respect to every upstream artefact.  Outputs go only under
results/p2/m4b_no_service_20261231_1250/g3/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

# Repo imports (read-only).
ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2 import m3_common as mc  # noqa: E402
from scripts.p2 import m3_models as mmodel  # noqa: E402
from scripts.p2 import m3_train as m3t  # noqa: E402
from scripts.p2 import m4b_arch as ma  # noqa: E402
from scripts.p2 import m4b_nograph_arch as na  # noqa: E402
from scripts.p2 import m4b_nograph_common as nc  # noqa: E402

SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
INTERVENTIONS = ["full_g1", "graph_zero", "flow_zero"]
PROB_COLS = ["p_Normal", "p_Scan", "p_DoS/DDoS", "p_BruteForce", "p_WebAttack"]
CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
OUT_REL = "results/p2/m4b_no_service_20261231_1250/g3"
N_RUN = {"fold_a": 227699, "fold_b": 476493, "OOF": 704192}
N_TOTAL_ROWS = 2112576
CHECKPOINT_DIR_REL = "results/p2/m4b_20261230_1930/arch/checkpoints/G1"
M4B_OOF_DIR_REL = "results/p2/m4b_20261230_1930/arch/predictions"
NOGRAPH_RUN_REL = "results/p2/m4b_nograph_120b_20261231_1045"
NOGRAPH_OOF_REL = NOGRAPH_RUN_REL + "/arch/predictions"
G1_REPLAY_OOF_REL = NOGRAPH_RUN_REL + "/arch/replay/g1_predictions"
MAIN_TABLE_REL = NOGRAPH_RUN_REL + "/m4b_nograph_main_table.csv"
CONFIG_REL = "configs/p2/m4b_nograph_protocol.yaml"
FROZEN_CONFIG_REL = "configs/p2/m4b_nograph_protocol.yaml"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def git_info() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, cmd in [
        ("git_head", ["git", "rev-parse", "HEAD"]),
        ("git_status_short", ["git", "status", "--porcelain"]),
    ]:
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            out[key] = r.stdout.strip() if r.returncode == 0 else None
        except Exception as exc:  # pragma: no cover
            out[key] = f"error: {exc}"
    return out


def env_info() -> Dict[str, Any]:
    info = {
        "generated_at": now_iso(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "dtype": "float32",
        "device": "cpu",
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import pyarrow
        info["pyarrow"] = pyarrow.__version__
    except Exception:
        pass
    info.update(git_info())
    return info


def key_series(df: pd.DataFrame) -> pd.Series:
    return pd.Series(list(zip(df["session"].astype(str), df["record"].astype(int))), index=df.index)


# ---------------------------------------------------------------------------
# Same-key correctness / error decomposition for arbitrary two prediction arms
# ---------------------------------------------------------------------------
def correctness_breakdown(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    class_filter: str,
) -> Dict[str, Any]:
    """Counts for true class `class_filter` (one of CLASSES, ALL_ATTACK, ALL_CLASSES).

    Definitions (mutually exclusive, exhaustive for the filtered rows):
      both_correct, only_A_correct, only_B_correct, both_wrong
    both_wrong on attack rows is split into four exclusive categories (as 120B):
      both_normal, A_normal_B_wrong_type, B_normal_A_wrong_type, both_wrong_type
    ("wrong type" = predicted an attack class different from the true attack class).
    only_A_correct / only_B_correct are further split by the other arm's predicted
    label (5 columns) so a "rescue from Normal miss" vs "rescue from type error"
    is explicit.  For Normal truth, the "other" arm's wrong label is a false positive.
    """
    y = np.asarray(y, dtype=np.int64)
    a = np.asarray(pred_a, dtype=np.int64)
    b = np.asarray(pred_b, dtype=np.int64)
    if class_filter == "ALL_CLASSES":
        sel = np.ones(len(y), dtype=bool)
    elif class_filter == "ALL_ATTACK":
        sel = y != 0
    else:
        ci = CLASSES.index(class_filter)
        sel = y == ci
    yy, aa, bb = y[sel], a[sel], b[sel]
    n = int(len(yy))
    a_ok = aa == yy
    b_ok = bb == yy
    both_ok = a_ok & b_ok
    only_a = a_ok & ~b_ok
    only_b = ~a_ok & b_ok
    both_wrong = ~a_ok & ~b_ok
    row: Dict[str, Any] = {
        "n_support": n,
        "both_correct": int(both_ok.sum()),
        "only_A_correct": int(only_a.sum()),
        "only_B_correct": int(only_b.sum()),
        "both_wrong": int(both_wrong.sum()),
        "net_correct_A_minus_B": int(only_a.sum() - only_b.sum()),
    }
    for ci, cname in enumerate(CLASSES):
        row[f"only_A_correct_B_pred_{cname}"] = int((only_a & (bb == ci)).sum())
        row[f"only_B_correct_A_pred_{cname}"] = int((only_b & (aa == ci)).sum())
    # both-wrong breakdown.  For Normal truth there is no "miss" concept; the
    # four attack categories are only defined on attack rows.
    is_atk_true = yy != 0
    bn = both_wrong & (aa == 0) & (bb == 0)
    a_norm_b_wrong = both_wrong & is_atk_true & (aa == 0) & (bb != 0)
    b_norm_a_wrong = both_wrong & is_atk_true & (bb == 0) & (aa != 0)
    both_type = both_wrong & is_atk_true & (aa != 0) & (bb != 0) & (aa != yy) & (bb != yy)
    # On Normal truth both_wrong means both predict some attack (false positives).
    normal_truth_both_wrong = both_wrong & (~is_atk_true)
    row.update({
        "attack_support": int(is_atk_true.sum()),
        "both_wrong_both_normal": int(bn.sum()),
        "both_wrong_A_normal_B_wrong_type": int(a_norm_b_wrong.sum()),
        "both_wrong_B_normal_A_wrong_type": int(b_norm_a_wrong.sum()),
        "both_wrong_both_wrong_attack_type": int(both_type.sum()),
        "both_wrong_attack_categories_sum": int((bn | a_norm_b_wrong | b_norm_a_wrong | both_type).sum()),
        "both_wrong_normal_truth": int(normal_truth_both_wrong.sum()),
    })
    # conservation checks
    row["conservation_ok"] = bool(
        row["both_correct"] + row["only_A_correct"] + row["only_B_correct"] + row["both_wrong"] == n
    )
    if n > 0:
        atk_only_wrong = row["both_wrong"] - row["both_wrong_normal_truth"]
        row["attack_both_wrong_conservation_ok"] = bool(
            atk_only_wrong == row["both_wrong_attack_categories_sum"]
        )
    else:
        row["attack_both_wrong_conservation_ok"] = True
    return row


def classify_scope(fold: str) -> str:
    return "OOF" if fold not in FOLDS else fold


# ---------------------------------------------------------------------------
# Inference: exact same code path for all three interventions
# ---------------------------------------------------------------------------
def run_inference(
    ckpt: Path,
    seed: int,
    views_val: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Return (probs_by_intervention, meta_by_intervention, info).

    Uses a fresh G1 model built from the public factory, loads the frozen G1
    state dict strictly, then in eval/no_grad mode runs:
      full_g1    : model forward, graph_branch=True
      graph_zero : model forward with graph_branch=False (weights untouched)
      flow_zero  : classifier(norm(graph_proj)) from the full forward's debug
    """
    torch.set_num_threads(4)
    model = ma.build_model_for_architecture("G1", flow_dim=99, seed=seed)
    want_keys = ma.expected_state_keys("G1")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError(f"{ckpt}: not a state_dict")
    if list(state.keys()) != want_keys:
        raise RuntimeError(f"{ckpt}: state keys differ from G1 expectation")
    # weight hash before inference (all tensors)
    h_before = hashlib.sha256()
    for k in want_keys:
        h_before.update(k.encode())
        h_before.update(np.ascontiguousarray(state[k].detach().cpu().numpy()).tobytes())
    model.load_state_dict(state, strict=True)
    model.eval()
    if not bool(getattr(model, "graph_branch", False)):
        raise RuntimeError("built G1 model does not have graph_branch=True")

    # Reference G1_no_graph model loaded with the SAME G1 weights, only for
    # verifying that graph_zero == same-weight G1_no_graph forward.
    ref_no_graph = na.build_model(flow_dim=99, seed=seed)
    ref_no_graph.load_state_dict(state, strict=True)
    ref_no_graph.eval()

    items = mmodel._prepare_items(views_val, "gat")
    out: Dict[str, List[np.ndarray]] = {k: [] for k in INTERVENTIONS}
    ys: List[np.ndarray] = []
    keys: List[Tuple[str, int]] = []
    windows: List[str] = []
    folds: List[str] = []
    isolated_sup = 0
    sup_total = 0
    max_full_manual = 0.0
    max_graphzero_ref = 0.0
    max_full_ref_forward = 0.0

    with torch.no_grad():
        for it in items:
            x_dict = it["x_dict"]
            edge_index_dict = it["edge_index_dict"]
            sup_idx = it["sup_idx"]
            n = int(x_dict["flow"].shape[0])

            # full G1
            dbg = model(x_dict, edge_index_dict, debug=True)
            logits_full = dbg["logits"]
            # manual reconstruction check: classifier(norm(h_flow + graph_proj))
            fused_manual = dbg["h_flow"] + dbg["graph_proj"]
            logits_manual = model.classifier(model.norm(fused_manual))
            max_full_manual = max(max_full_manual, float((logits_full - logits_manual).abs().max().item()))
            # graph_zero: exact same G1 modules with graph_branch disabled
            model.graph_branch = False
            dbg_gz = model(x_dict, edge_index_dict, debug=True)
            model.graph_branch = True
            logits_gz = dbg_gz["logits"]
            # graph_zero reference: same G1 weights in G1_no_graph architecture
            ref_logits = ref_no_graph(x_dict, edge_index_dict)
            max_graphzero_ref = max(max_graphzero_ref, float((logits_gz - ref_logits).abs().max().item()))
            # flow_zero: graph path + LN + classifier only
            logits_fz = model.classifier(model.norm(dbg["graph_proj"]))
            # isolated-flow diagnostics on supervised flows
            inc = dbg["incoming_mask"].to(torch.bool)
            isolated_sup += int((~inc[sup_idx]).sum().item())
            sup_total += int(sup_idx.numel())

            for name, lg in (("full_g1", logits_full), ("graph_zero", logits_gz), ("flow_zero", logits_fz)):
                out[name].append(torch.softmax(lg[sup_idx], dim=1).cpu().numpy().astype(np.float64))
            ys.append(it["y_np"].astype(np.int64))
            keys.extend(it["keys"])
            windows.extend([str(it["window_key"])] * int(it["n_sup"]))
            folds.extend([views_val[0].get("fold", "fold_a")] * int(it["n_sup"]))
    probs = {k: np.concatenate(v, axis=0) for k, v in out.items()}
    y = np.concatenate(ys, axis=0)
    if not (np.isfinite(probs["full_g1"]).all() and np.isfinite(probs["graph_zero"]).all()
            and np.isfinite(probs["flow_zero"]).all()):
        raise RuntimeError("non-finite probabilities")
    sum_dev = max(float(np.abs(v.sum(axis=1) - 1.0).max()) for v in probs.values())

    # weight hash after inference
    h_after = hashlib.sha256()
    named = dict(model.named_parameters())
    for k in want_keys:
        h_after.update(k.encode())
        h_after.update(np.ascontiguousarray(named[k].detach().cpu().numpy()).tobytes())
    weights_unchanged = bool(h_before.hexdigest() == h_after.hexdigest())
    info = {
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(ckpt),
        "seed": int(seed),
        "n_supervised_rows": int(len(y)),
        "probs_finite": True,
        "max_prob_sum_dev": sum_dev,
        "weights_unchanged": weights_unchanged,
        "weight_tensor_hash_before": h_before.hexdigest(),
        "weight_tensor_hash_after": h_after.hexdigest(),
        "max_abs_logit_full_vs_manual_reconstruction": max_full_manual,
        "max_abs_logit_graph_zero_vs_same_weight_G1_no_graph_arch": max_graphzero_ref,
        "supervised_flows_total": sup_total,
        "supervised_flows_without_incoming_edge": isolated_sup,
        "graph_branch_true_at_start": True,
    }
    return probs, {"y": y, "keys": keys, "windows": windows, "folds": folds}, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / OUT_REL))
    ap.add_argument("--config", default=str(ROOT / CONFIG_REL))
    args = ap.parse_args()
    t_start = time.time()
    out_dir = Path(args.out_dir)
    bm_dir = out_dir / "branch_mask_g1"
    pred_dir = bm_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    print("[g3] loading prepared data and building C4 (zero-service-attr) views ...", flush=True)
    data = m3t.load_prepared_data(ROOT / cfg["frozen_inputs"]["m3"]["run_dir"])
    man = data["oof_manifest"].copy()
    man["session"] = man.session.astype(str)
    man["record"] = man.record.astype(int)
    man["fold"] = man.fold.astype(str)
    man = man.sort_values("oof_order").reset_index(drop=True)
    if len(man) != N_RUN["OOF"]:
        raise RuntimeError(f"manifest rows {len(man)} != {N_RUN['OOF']}")
    for fold in FOLDS:
        n_fold = int((man["fold"] == fold).sum())
        if n_fold != N_RUN[fold]:
            raise RuntimeError(f"{fold} rows {n_fold} != {N_RUN[fold]}")
    views = {fold: na.make_views(data, fold) for fold in FOLDS}

    # frozen OOF references
    ref_g1 = {}
    for seed in SEEDS:
        d = pd.read_parquet(ROOT / G1_REPLAY_OOF_REL / f"G1_seed_{seed}_oof.parquet")
        d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
        d = d.set_index(["session", "record"]).reindex(pd.MultiIndex.from_frame(man[["session", "record"]]))
        if d["pred"].isna().any():
            raise RuntimeError(f"G1 replay reference missing rows for seed {seed}")
        ref_g1[seed] = d
    # original M4B per-run G1 predictions (for a second reproduction check)
    orig_g1_per_run = {}
    for seed in SEEDS:
        for fold in FOLDS:
            d = pd.read_parquet(ROOT / M4B_OOF_DIR_REL / "per_run/G1" / f"{fold}_seed_{seed}.parquet")
            d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
            orig_g1_per_run[(seed, fold)] = d

    # independent G1_no_graph OOF (120B)
    independent = {}
    for seed in SEEDS:
        d = pd.read_parquet(ROOT / NOGRAPH_OOF_REL / f"G1_no_graph_seed_{seed}_oof.parquet")
        d["session"] = d.session.astype(str); d["record"] = d.record.astype(int)
        d = d.set_index(["session", "record"]).reindex(pd.MultiIndex.from_frame(man[["session", "record"]]))
        if d["pred"].isna().any():
            raise RuntimeError(f"G1_no_graph reference missing rows for seed {seed}")
        independent[seed] = d
    manifest_idx = pd.MultiIndex.from_frame(man[["session", "record"]])
    man_y = man["y"].to_numpy(dtype=np.int64)
    man_fold = man["fold"].to_numpy()
    for seed in SEEDS:
        if not np.array_equal(ref_g1[seed]["y"].to_numpy(dtype=np.int64), man_y):
            raise RuntimeError(f"manifest y mismatch vs G1 replay seed {seed}")
        if not np.array_equal(independent[seed]["y"].to_numpy(dtype=np.int64), man_y):
            raise RuntimeError(f"manifest y mismatch vs G1_no_graph seed {seed}")

    checkpoint_infos: List[Dict[str, Any]] = []
    all_rows: Dict[Tuple[int, str], pd.DataFrame] = {}
    all_probs: Dict[Tuple[int, str], np.ndarray] = {}
    repro: List[Dict[str, Any]] = []
    same_weight_vs_independent: List[Dict[str, Any]] = []

    print("[g3] running eval-only branch masking on 6 frozen G1 checkpoints ...", flush=True)
    for seed in SEEDS:
        seed_probs: Dict[str, List[np.ndarray]] = {k: [] for k in INTERVENTIONS}
        seed_keys: List[Tuple[str, int]] = []
        seed_y: List[np.ndarray] = []
        seed_windows: List[str] = []
        seed_folds: List[str] = []
        for fold in FOLDS:
            ckpt = ROOT / CHECKPOINT_DIR_REL / f"{fold}_seed_{seed}.pt"
            probs, meta, info = run_inference(ckpt, seed, views[fold][1])
            info["fold"] = fold
            checkpoint_infos.append(info)
            if not info["weights_unchanged"]:
                raise RuntimeError(f"weights changed during inference: {ckpt}")
            if info["n_supervised_rows"] != N_RUN[fold]:
                raise RuntimeError(f"{ckpt}: rows {info['n_supervised_rows']} != {N_RUN[fold]}")
            if info["max_abs_logit_full_vs_manual_reconstruction"] > 1e-6:
                raise RuntimeError(f"{ckpt}: manual full reconstruction mismatch")
            if info["max_abs_logit_graph_zero_vs_same_weight_G1_no_graph_arch"] > 1e-6:
                raise RuntimeError(f"{ckpt}: graph_zero != same-weight G1_no_graph forward")
            expected_fold = man[man["fold"] == fold]
            exp_keys = list(zip(expected_fold["session"].astype(str), expected_fold["record"].astype(int)))
            got_keys = [(str(k[0]), int(k[1])) for k in meta["keys"]]
            if got_keys != exp_keys:
                # allow different within-fold order but require exact set equality
                if set(got_keys) != set(exp_keys) or len(got_keys) != len(exp_keys):
                    raise RuntimeError(f"{ckpt}: fold keys do not match manifest")
            for name in INTERVENTIONS:
                seed_probs[name].append(probs[name])
            seed_y.append(meta["y"])
            seed_keys.extend(got_keys)
            seed_windows.extend(meta["windows"])
            seed_folds.extend([fold] * len(meta["y"]))
        # assemble per seed in manifest order
        got_index = pd.MultiIndex.from_tuples(seed_keys)
        pos = pd.Series(np.arange(len(seed_keys)), index=got_index)
        order = pos.reindex(manifest_idx)
        if order.isna().any():
            raise RuntimeError(f"seed {seed}: missing keys when assembling OOF")
        order = order.to_numpy(dtype=np.int64)
        y_all = np.concatenate(seed_y, axis=0)
        if not np.array_equal(y_all[order], man_y):
            raise RuntimeError(f"seed {seed}: y mismatch after alignment")
        win_all = np.array(seed_windows, dtype=object)[order]
        if not np.array_equal(win_all, man["window_key"].to_numpy(dtype=object)):
            raise RuntimeError(f"seed {seed}: window mismatch after alignment")
        for name in INTERVENTIONS:
            p = np.concatenate(seed_probs[name], axis=0)[order]
            all_probs[(seed, name)] = p
            pred = p.argmax(axis=1).astype(np.int64)
            df = pd.DataFrame({
                "oof_order": np.arange(len(man), dtype=np.int64),
                "session": man["session"].to_numpy(),
                "record": man["record"].to_numpy(dtype=np.int64),
                "fold": man_fold,
                "seed": np.full(len(man), seed, dtype=np.int64),
                "intervention": name,
                "y": man_y,
                "avail_window": man["avail_window"].astype(str).to_numpy(),
                "window_key": man["window_key"].astype(str).to_numpy(),
                "activity": man["activity"].astype(str).to_numpy(),
                "capture_batch": man["capture_batch"].astype(str).to_numpy(),
            })
            for i, c in enumerate(PROB_COLS):
                df[c] = p[:, i].astype(np.float32)
            df["pred"] = pred
            df.to_parquet(pred_dir / f"G1_{name}_seed_{seed}_oof.parquet", index=False)
            all_rows[(seed, name)] = df
            # -- reproduction checks for full_g1 against frozen G1 OOF
            if name == "full_g1":
                r = ref_g1[seed]
                ref_p = r[PROB_COLS].to_numpy(dtype=np.float64)
                flips = int((pred != r["pred"].to_numpy(dtype=np.int64)).sum())
                max_diff = float(np.max(np.abs(p - ref_p)))
                max_diff_f32 = float(np.max(np.abs(p.astype(np.float32) - r[PROB_COLS].to_numpy(dtype=np.float32))))
                # original M4B per-run second check
                orig_max = 0.0
                orig_flips = 0
                orig_rows = 0
                for fold in FOLDS:
                    od = orig_g1_per_run[(seed, fold)]
                    sub = man[man["fold"] == fold][["session", "record"]].copy()
                    idx = pd.MultiIndex.from_frame(sub)
                    p_f = p[man_fold == fold]  # p is already in manifest (oof_order) order
                    od2 = od.set_index(["session", "record"]).reindex(idx)
                    odp = od2[PROB_COLS].to_numpy(dtype=np.float64)
                    orig_max = max(orig_max, float(np.max(np.abs(p_f - odp))))
                    orig_flips += int((p_f.argmax(1) != od2["pred"].to_numpy(dtype=np.int64)).sum())
                    orig_rows += int(len(od2))
                rec = {
                    "seed": int(seed), "reference": "120B G1 replay OOF (verified equal to frozen M4B G1)",
                    "n_rows": int(len(man)), "n_reference_rows": int(len(r)),
                    "key_alignment": "manifest (session, record) order", "flips": flips,
                    "max_abs_prob_diff": max_diff, "max_abs_prob_diff_float32": max_diff_f32,
                    "original_m4b_per_run_rows": orig_rows, "original_m4b_flips": orig_flips,
                    "original_m4b_max_abs_prob_diff": orig_max,
                    "passed": bool(flips == 0 and max_diff <= 1e-5 and orig_flips == 0 and orig_max <= 1e-5),
                }
                repro.append(rec)
                if not rec["passed"]:
                    raise RuntimeError(f"seed {seed}: full_g1 does not reproduce frozen G1: {rec}")

        # same-weight graph_zero vs independently trained G1_no_graph, per seed
        for fold_scope in FOLDS + ["OOF"]:
            if fold_scope == "OOF":
                sel = np.ones(len(man), dtype=bool)
            else:
                sel = man_fold == fold_scope
            gz = all_rows[(seed, "graph_zero")]["pred"].to_numpy(dtype=np.int64)
            ind = independent[seed]["pred"].to_numpy(dtype=np.int64)
            p_gz = all_probs[(seed, "graph_zero")]
            p_ind = independent[seed][PROB_COLS].to_numpy(dtype=np.float64)
            row = {"seed": int(seed), "scope": fold_scope, "n": int(sel.sum()),
                   "prediction_flips_graph_zero_vs_independent": int((gz[sel] != ind[sel]).sum()),
                   "same_prediction_rate": float((gz[sel] == ind[sel]).mean()),
                   "mean_abs_prob_diff": float(np.mean(np.abs(p_gz[sel].astype(np.float32) - p_ind[sel].astype(np.float32)))),
                   "max_abs_prob_diff": float(np.max(np.abs(p_gz[sel].astype(np.float32) - p_ind[sel].astype(np.float32)))),
                   }
            # correctness 2x2: A = same-weight graph_zero, B = independent G1_no_graph
            row.update(correctness_breakdown(man_y[sel], gz[sel], ind[sel], "ALL_CLASSES"))
            same_weight_vs_independent.append(row)

    print("[g3] computing metrics by seed / fold / true class ...", flush=True)
    metric_rows = []
    confusion_rows = []
    per_class_rows = []
    for seed in SEEDS:
        for scope in FOLDS + ["OOF"]:
            sel = np.ones(len(man), dtype=bool) if scope == "OOF" else (man_fold == scope)
            y = man_y[sel]
            for name in INTERVENTIONS:
                pred = all_rows[(seed, name)]["pred"].to_numpy(dtype=np.int64)[sel]
                st = nc.stats(y, pred)
                an = nc.anomaly_stats(y, pred)
                row = {
                    "seed": int(seed), "scope": scope, "intervention": name, "n": int(st["n"]),
                    "accuracy": st["accuracy"], "macro_f1_fixed5": st["macro_f1"],
                    "anomaly_recall": an["anomaly_recall"], "attack_count": an["attack_total"],
                    "attack_correct": an["attack_correct_count"],
                    "attack_to_normal_count": an["attack_to_normal_count"],
                    "attack_to_normal_rate": an["attack_to_normal_rate"],
                    "normal_count": an["normal_total"],
                    "normal_fp_count": an["normal_fp_count"],
                    "normal_fp_rate": an["normal_fp_rate"],
                    "type_confusion_count": an["type_confusion_count"],
                    "type_confusion_rate": an["type_confusion_rate"],
                }
                for ci, cname in enumerate(CLASSES):
                    row[f"recall_{cname}"] = st["recall"][ci]
                    row[f"precision_{cname}"] = st["precision"][ci]
                    row[f"f1_{cname}"] = st["f1"][ci]
                    row[f"support_{cname}"] = int(st["support"][ci])
                metric_rows.append(row)
                cm = st["cm"]
                for ti, tc in enumerate(CLASSES):
                    crow = {"seed": int(seed), "scope": scope, "intervention": name,
                            "true_class": tc, "support": int(st["support"][ti])}
                    for pi, pc in enumerate(CLASSES):
                        crow[f"pred_{pc}"] = int(cm[ti, pi])
                    confusion_rows.append(crow)
                # per-class rows (also include ALL_ATTACK / ALL_CLASSES)
                for ci, cname in enumerate(CLASSES):
                    per_class_rows.append({
                        "seed": int(seed), "scope": scope, "intervention": name,
                        "true_class": cname, "support": int(st["support"][ci]),
                        "n_predicted": int(st["pred"][ci]), "recall": st["recall"][ci],
                        "precision": st["precision"][ci], "f1": st["f1"][ci],
                    })
                # attack-as-binary and all-classes summary rows via correctness_breakdown
                for cname in ["ALL_ATTACK", "ALL_CLASSES"]:
                    cb = correctness_breakdown(y, pred, y, cname)  # no reference arm here
                    per_class_rows.append({
                        "seed": int(seed), "scope": scope, "intervention": name,
                        "true_class": cname, "support": cb["n_support"],
                        "n_predicted": None, "recall": None, "precision": None, "f1": None,
                    })
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(bm_dir / "metrics_by_seed_fold_intervention.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(bm_dir / "confusion_matrices.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(bm_dir / "per_class_metrics.csv", index=False)

    # mean over seeds at OOF scope and per-fold
    agg_cols = ["accuracy", "macro_f1_fixed5", "anomaly_recall", "attack_to_normal_rate",
                "normal_fp_rate", "type_confusion_rate"]
    mean_rows = []
    for scope in FOLDS + ["OOF"]:
        for name in INTERVENTIONS:
            sub = metrics_df[(metrics_df["scope"] == scope) & (metrics_df["intervention"] == name)]
            for metric in agg_cols:
                vals = sub[metric].to_numpy(dtype=float)
                mean_rows.append({"scope": scope, "intervention": name, "n_seeds": int(len(vals)),
                                  "metric": metric, "mean": float(np.mean(vals)),
                                  "sample_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
                                  "min": float(np.min(vals)), "max": float(np.max(vals))})
    pd.DataFrame(mean_rows).to_csv(bm_dir / "metrics_mean_over_seeds.csv", index=False)

    # verification against 120B main table for full_g1
    mt = pd.read_csv(ROOT / MAIN_TABLE_REL)
    g1_main = mt[(mt["architecture"] == "G1") & (mt["aggregation"] == "per_seed")].copy()
    map_cols = {
        "accuracy": "accuracy", "macro_f1": "macro_f1_fixed5", "anomaly_recall": "anomaly_recall",
        "normal_misclassification_rate": "normal_fp_rate", "type_confusion_rate": "type_confusion_rate",
    }
    table_checks = []
    for _, r in g1_main.iterrows():
        seed = int(r["seed"]); scope = str(r["scope"])
        ours = metrics_df[(metrics_df["seed"] == seed) & (metrics_df["scope"] == scope)
                          & (metrics_df["intervention"] == "full_g1")].iloc[0]
        for mc_col, our_col in map_cols.items():
            diff = abs(float(r[mc_col]) - float(ours[our_col]))
            table_checks.append({"seed": seed, "scope": scope, "metric": mc_col,
                                 "main_table": float(r[mc_col]), "recomputed": float(ours[our_col]),
                                 "abs_diff": diff, "passed": bool(diff <= 2e-6)})
    table_ok = bool(all(c["passed"] for c in table_checks))

    print("[g3] computing complementarity and net class changes ...", flush=True)
    # Build pair tables.  A/B naming: A is the first-listed (reference) arm.
    pairs = [
        ("same_weight_branch_mask", "full_g1", "graph_zero"),
        ("same_weight_branch_mask", "full_g1", "flow_zero"),
        ("same_weight_branch_mask", "graph_zero", "flow_zero"),
        ("independent_model", "full_g1", "G1_no_graph_independent"),
        ("same_weight_vs_independent", "graph_zero", "G1_no_graph_independent"),
    ]
    comp_rows = []
    window_rows = []
    # cache per-seed prediction arrays for independent arm
    ind_pred = {seed: independent[seed]["pred"].to_numpy(dtype=np.int64) for seed in SEEDS}
    for kind, arm_a, arm_b in pairs:
        for seed in SEEDS:
            for scope in FOLDS + ["OOF"]:
                sel = np.ones(len(man), dtype=bool) if scope == "OOF" else (man_fold == scope)
                if arm_a == "G1_no_graph_independent":
                    pa = ind_pred[seed]
                else:
                    pa = all_rows[(seed, arm_a)]["pred"].to_numpy(dtype=np.int64)
                if arm_b == "G1_no_graph_independent":
                    pb = ind_pred[seed]
                else:
                    pb = all_rows[(seed, arm_b)]["pred"].to_numpy(dtype=np.int64)
                for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
                    row = {"kind": kind, "pair": f"{arm_a}-vs-{arm_b}", "arm_A": arm_a, "arm_B": arm_b,
                           "seed": int(seed), "scope": scope, "true_class": cname}
                    row.update(correctness_breakdown(man_y[sel], pa[sel], pb[sel], cname))
                    comp_rows.append(row)
                # window-level rows (OOF only, all rows; fold already encoded in window/fold)
                if scope == "OOF":
                    dfw = pd.DataFrame({
                        "fold": man_fold, "window_key": man["window_key"].astype(str).to_numpy(),
                        "y": man_y, "a": pa, "b": pb,
                    })
                    for (fold, wk), g in dfw.groupby(["fold", "window_key"], sort=True):
                        cb = correctness_breakdown(g["y"].to_numpy(), g["a"].to_numpy(), g["b"].to_numpy(), "ALL_CLASSES")
                        cba = correctness_breakdown(g["y"].to_numpy(), g["a"].to_numpy(), g["b"].to_numpy(), "ALL_ATTACK")
                        window_rows.append({
                            "kind": kind, "pair": f"{arm_a}-vs-{arm_b}", "seed": int(seed),
                            "fold": fold, "window_key": wk, "n": cb["n_support"],
                            "n_attack": cba["n_support"],
                            "both_correct": cb["both_correct"],
                            "only_A_correct": cb["only_A_correct"],
                            "only_B_correct": cb["only_B_correct"],
                            "both_wrong": cb["both_wrong"],
                            "net_correct_A_minus_B": cb["net_correct_A_minus_B"],
                            "atk_both_wrong_both_normal": cba["both_wrong_both_normal"],
                            "atk_both_wrong_A_normal_B_wrong_type": cba["both_wrong_A_normal_B_wrong_type"],
                            "atk_both_wrong_B_normal_A_wrong_type": cba["both_wrong_B_normal_A_wrong_type"],
                            "atk_both_wrong_both_wrong_attack_type": cba["both_wrong_both_wrong_attack_type"],
                        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(bm_dir / "complementarity.csv", index=False)
    win_df = pd.DataFrame(window_rows)
    win_df.to_csv(bm_dir / "complementarity_by_window.csv", index=False)
    pd.DataFrame(same_weight_vs_independent).to_csv(bm_dir / "same_weight_vs_independent.csv", index=False)

    # ---- sign-repeat matrices for the independent-model analysis (main G3 evidence)
    sign_rows = []
    for cname in CLASSES + ["ALL_ATTACK", "ALL_CLASSES"]:
        for scope in FOLDS + ["OOF"]:
            sub = comp_df[(comp_df["kind"] == "independent_model") & (comp_df["true_class"] == cname)
                          & (comp_df["scope"] == scope)].sort_values("seed")
            vals = sub["net_correct_A_minus_B"].to_numpy(dtype=np.int64)
            sign_rows.append({
                "true_class": cname, "scope": scope,
                "net_by_seed_A=G1": {str(int(s)): int(v) for s, v in zip(sub["seed"], vals)},
                "n_cells": int(len(vals)), "n_A_favored": int((vals > 0).sum()),
                "n_B_favored": int((vals < 0).sum()), "n_tie": int((vals == 0).sum()),
                "both_directions_present_in_cells": int(
                    ((sub["only_A_correct"] > 0) & (sub["only_B_correct"] > 0)).sum()),
                "all_cells_have_both_directions": bool(
                    ((sub["only_A_correct"] > 0) & (sub["only_B_correct"] > 0)).all()),
            })
    sign_df = pd.DataFrame(sign_rows)
    sign_df.to_csv(bm_dir / "sign_repeat_independent_model.csv", index=False)

    # ---- window concentration summary for independent model (G1 vs no_graph)
    conc_rows = []
    for seed in SEEDS:
        w = win_df[(win_df["kind"] == "independent_model") & (win_df["seed"] == seed)]
        w = w[w["pair"] == "full_g1-vs-G1_no_graph_independent"]
        absnet = w["net_correct_A_minus_B"].abs().sort_values(ascending=False)
        tot = float(absnet.sum())
        atk = w[w["n_attack"] > 0]
        conc_rows.append({
            "seed": int(seed), "n_windows": int(len(w)),
            "n_windows_net_positive_A_favored": int((w["net_correct_A_minus_B"] > 0).sum()),
            "n_windows_net_negative_B_favored": int((w["net_correct_A_minus_B"] < 0).sum()),
            "n_windows_net_zero": int((w["net_correct_A_minus_B"] == 0).sum()),
            "sum_abs_net": tot,
            "top1_share_abs_net": float(absnet.iloc[0] / tot) if tot else None,
            "top3_share_abs_net": float(absnet.iloc[:3].sum() / tot) if tot else None,
            "top10_share_abs_net": float(absnet.iloc[:10].sum() / tot) if tot else None,
            "top_window": str(w.loc[absnet.index[0], "window_key"]) if len(w) else None,
            "top_window_net": int(w.loc[absnet.index[0], "net_correct_A_minus_B"]) if len(w) else None,
            "attack_only_A_total": int(w["only_A_correct"].sum()),
            "attack_only_B_total": int(w["only_B_correct"].sum()),
            "attack_top1_share_onlyB": float(w.sort_values("only_B_correct", ascending=False)["only_B_correct"].iloc[0]
                                             / max(int(w["only_B_correct"].sum()), 1)),
        })
    pd.DataFrame(conc_rows).to_csv(bm_dir / "window_concentration_independent_model.csv", index=False)

    # ---- verification / manifest
    verification = {
        "generated_at": now_iso(),
        "role": "G3 Phase 1 inference-only branch-masking diagnostics on frozen M4-B G1 weights; no training, no weight updates",
        "n_checkpoints": 6, "n_seeds": 3, "n_folds": 2,
        "total_rows_per_intervention": int(3 * N_RUN["OOF"]),
        "total_rows_all_interventions": int(3 * N_RUN["OOF"] * 3),
        "n_oof_rows_per_seed": N_RUN["OOF"],
        "fold_rows": N_RUN,
        "checkpoints": checkpoint_infos,
        "full_g1_reproduction": repro,
        "full_g1_reproduction_all_passed": bool(all(r["passed"] for r in repro)),
        "main_table_full_g1_check": {"n_checks": len(table_checks), "all_passed": table_ok,
                                     "checks": table_checks},
        "weights_unchanged_all": bool(all(c["weights_unchanged"] for c in checkpoint_infos)),
        "all_probs_finite": True,
        "interventions": {
            "full_g1": "frozen G1 forward: classifier(norm(h_flow + graph_proj)), graph_branch=True",
            "graph_zero": "same G1 state_dict, graph_branch=False: classifier(norm(h_flow))",
            "flow_zero": "same G1 state_dict, flow residual removed: classifier(norm(graph_proj)); graph_proj keeps incoming-edge zeroing",
        },
        "caveats": [
            "These are inference-only interventions on ONE trained model, not independently trained architectures.",
            "graph_zero uses a head/normalisation trained with the graph residual present; flow_zero uses a graph encoder trained jointly with the flow residual. Their scores are not the scores of separately trained G1_no_graph / pure-graph models.",
            "The post-hoc per-row choice of the correct branch is an oracle upper bound and must not be reported as achievable gate performance.",
            "flow_zero yields classifier(norm(0)) = classifier.bias for flows with no incoming edge; count recorded per checkpoint.",
            "Two-fold development set; validation labels participated in G1 early stopping; no independent sealed test.",
            "All G1 checkpoints are frozen M4-B weights; no model was trained or modified for G3.",
        ],
    }
    write_json(bm_dir / "verification.json", verification)

    manifest = {
        "generated_at": now_iso(),
        "task": "docs/121 §5 G3 evidence analysis — Phase 1",
        "command": sys.argv,
        "cwd": str(Path.cwd()),
        "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)),
                   "sha256": sha256_file(Path(__file__).resolve())},
        "env": env_info(),
        "inputs": {
            "config": {"path": CONFIG_REL, "sha256": sha256_file(ROOT / CONFIG_REL)},
            "checkpoints": {f"{fold}_seed_{seed}": sha256_file(ROOT / CHECKPOINT_DIR_REL / f"{fold}_seed_{seed}.pt")
                            for seed in SEEDS for fold in FOLDS},
            "g1_replay_oof": {f"G1_seed_{seed}_oof.parquet": sha256_file(ROOT / G1_REPLAY_OOF_REL / f"G1_seed_{seed}_oof.parquet")
                              for seed in SEEDS},
            "g1_m4b_original_per_run": {f"{fold}_seed_{seed}.parquet": sha256_file(ROOT / M4B_OOF_DIR_REL / "per_run/G1" / f"{fold}_seed_{seed}.parquet")
                                        for seed in SEEDS for fold in FOLDS},
            "g1_no_graph_oof": {f"G1_no_graph_seed_{seed}_oof.parquet": sha256_file(ROOT / NOGRAPH_OOF_REL / f"G1_no_graph_seed_{seed}_oof.parquet")
                                for seed in SEEDS},
            "main_table_120b": {"path": MAIN_TABLE_REL, "sha256": sha256_file(ROOT / MAIN_TABLE_REL)},
            "m3_prepared_checksums": {"path": "results/p2/m3_20261230_1400/prepared/checksums.txt",
                                      "sha256": sha256_file(ROOT / "results/p2/m3_20261230_1400/prepared/checksums.txt")}
            if (ROOT / "results/p2/m3_20261230_1400/prepared/checksums.txt").exists() else None,
        },
        "outputs": {},
    }
    for p in sorted(pred_dir.glob("*.parquet")):
        manifest["outputs"][str(p.relative_to(bm_dir))] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    for name in ["metrics_by_seed_fold_intervention.csv", "metrics_mean_over_seeds.csv",
                 "per_class_metrics.csv", "confusion_matrices.csv", "complementarity.csv",
                 "complementarity_by_window.csv", "same_weight_vs_independent.csv",
                 "sign_repeat_independent_model.csv", "window_concentration_independent_model.csv",
                 "verification.json"]:
        p = bm_dir / name
        manifest["outputs"][name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest["counts"] = {
        "metrics_rows": int(len(metrics_df)), "complementarity_rows": int(len(comp_df)),
        "window_rows": int(len(win_df)), "confusion_rows": int(len(confusion_rows)),
        "per_class_rows": int(len(per_class_rows)),
    }
    manifest["elapsed_s"] = round(time.time() - t_start, 2)
    write_json(bm_dir / "manifest.json", manifest)

    # checksums (relative to bm_dir, excluding manifest/checksums)
    lines = []
    for rel, meta in manifest["outputs"].items():
        lines.append(f"{meta['sha256']}  {rel}")
    lines.append(f"{sha256_file(bm_dir / 'manifest.json')}  manifest.json")
    (bm_dir / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- human-readable summary
    print("[g3] writing summary.md ...", flush=True)
    md = []
    md.append("# G3 Phase 1 — frozen G1 branch-masking diagnostics (inference only)\n")
    md.append(f"Generated {now_iso()} from `{Path(__file__).name}`. **No model was trained; no weight was updated.**\n")
    md.append("## Design\n")
    md.append("- Checkpoints: 6 frozen M4-B G1 weights (`fold_a`/`fold_b` × seeds 42/2027/3407), eval mode, `no_grad`, CPU float32.")
    md.append("- Rows: same 2,112,576 OOF rows (704,192 unique supervised flows per seed; 227,699 fold_a + 476,493 fold_b).")
    md.append("- Same trained weights, LayerNorm and classifier for all three interventions:")
    md.append("  - `full_g1`: `classifier(norm(h_flow + graph_proj))`")
    md.append("  - `graph_zero`: `classifier(norm(h_flow))` — graph contribution zeroed; equals a G1_no_graph forward built from the same G1 state dict (max logit diff "
              f"{max(c['max_abs_logit_graph_zero_vs_same_weight_G1_no_graph_arch'] for c in checkpoint_infos):.2e}).")
    md.append("  - `flow_zero`: `classifier(norm(graph_proj))` — flow residual removed, graph path + LN + classifier only.")
    md.append("- Frozen-G1 reproduction for `full_g1`: "
              + "; ".join(f"seed {r['seed']}: flips={r['flips']}, max|Δp|={r['max_abs_prob_diff']:.2e}"
                          for r in repro) + f"; 120B main-table full-G1 metrics reproduced: {table_ok}.\n")
    md.append("**Caveat.** These are same-weight inference interventions, not independent trained models, and not a gate's achievable performance. "
              "The per-row oracle choice of the correct branch is not a realisable gain.\n")
    md.append("## OOF metrics (mean over seeds; per-seed values in `metrics_by_seed_fold_intervention.csv`)\n")
    md.append("| intervention | accuracy | Macro-F1 | anomaly recall | normal FP rate | type-confusion rate |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for name in INTERVENTIONS:
        sub = metrics_df[(metrics_df["scope"] == "OOF") & (metrics_df["intervention"] == name)]
        md.append(f"| {name} | {sub['accuracy'].mean():.6f} | {sub['macro_f1_fixed5'].mean():.6f} | "
                  f"{sub['anomaly_recall'].mean():.6f} | {sub['normal_fp_rate'].mean():.6f} | {sub['type_confusion_rate'].mean():.6f} |")
    md.append("\n## Per-seed OOF\n")
    md.append("| seed | intervention | accuracy | Macro-F1 | anomaly recall | normal FP rate | type-confusion rate |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for seed in SEEDS:
        for name in INTERVENTIONS:
            r = metrics_df[(metrics_df["seed"] == seed) & (metrics_df["scope"] == "OOF") & (metrics_df["intervention"] == name)].iloc[0]
            md.append(f"| {seed} | {name} | {r['accuracy']:.6f} | {r['macro_f1_fixed5']:.6f} | {r['anomaly_recall']:.6f} | {r['normal_fp_rate']:.6f} | {r['type_confusion_rate']:.6f} |")
    md.append("\n## Same-weight branch complementarity (OOF, by seed)\n")
    md.append("`only_A_correct` / `only_B_correct` are same-key rows where exactly one intervention is right. "
              "`net = only_A - only_B` (positive favors A).\n")
    md.append("| pair (A vs B) | seed | both correct | only A | only B | both wrong | net | only A: B predicted Normal / wrong attack | only B: A predicted Normal / wrong attack |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for kind, arm_a, arm_b in pairs[:3]:
        for seed in SEEDS:
            r = comp_df[(comp_df["kind"] == kind) & (comp_df["pair"] == f"{arm_a}-vs-{arm_b}")
                        & (comp_df["seed"] == seed) & (comp_df["scope"] == "OOF")
                        & (comp_df["true_class"] == "ALL_CLASSES")].iloc[0]
            a_other_norm = r["only_A_correct_B_pred_Normal"]
            a_other_type = int(sum(r[f"only_A_correct_B_pred_{c}"] for c in CLASSES[1:]))
            b_other_norm = r["only_B_correct_A_pred_Normal"]
            b_other_type = int(sum(r[f"only_B_correct_A_pred_{c}"] for c in CLASSES[1:]))
            md.append(f"| {arm_a} vs {arm_b} | {seed} | {r['both_correct']} | {r['only_A_correct']} | {r['only_B_correct']} | "
                      f"{r['both_wrong']} | {r['net_correct_A_minus_B']:+d} | {a_other_norm} / {a_other_type} | {b_other_norm} / {b_other_type} |")
    md.append("\n## Same-weight graph_zero vs independently trained G1_no_graph\n")
    md.append("| seed | flips | same-pred rate | mean abs prob diff | both correct | only graph_zero | only independent | both wrong |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in same_weight_vs_independent:
        if r["scope"] != "OOF":
            continue
        md.append(f"| {r['seed']} | {r['prediction_flips_graph_zero_vs_independent']} | {r['same_prediction_rate']:.4f} | "
                  f"{r['mean_abs_prob_diff']:.6f} | {r['both_correct']} | {r['only_A_correct']} | {r['only_B_correct']} | {r['both_wrong']} |")
    md.append("\nFull tables: `complementarity.csv`, `complementarity_by_window.csv`, `confusion_matrices.csv`, `per_class_metrics.csv`, `same_weight_vs_independent.csv`.")
    md.append("\n## Files and hashes\n")
    md.append("See `manifest.json` (exact command, git head, environment, input/output SHA-256) and `checksums.txt`.")
    (bm_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # include summary.md in manifest/checksums (written last)
    manifest["outputs"]["summary.md"] = {"sha256": sha256_file(bm_dir / "summary.md"),
                                         "bytes": (bm_dir / "summary.md").stat().st_size}
    write_json(bm_dir / "manifest.json", manifest)
    lines = [f"{meta['sha256']}  {rel}" for rel, meta in manifest["outputs"].items()]
    lines.append(f"{sha256_file(bm_dir / 'manifest.json')}  manifest.json")
    (bm_dir / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[g3] done in {time.time() - t_start:.1f}s; outputs in {bm_dir}", flush=True)
    print(json.dumps({"repro_passed": all(r["passed"] for r in repro),
                      "table_ok": table_ok,
                      "weights_unchanged": all(c["weights_unchanged"] for c in checkpoint_infos),
                      "outputs": len(manifest["outputs"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
