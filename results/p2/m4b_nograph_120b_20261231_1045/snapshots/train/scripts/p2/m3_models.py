#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 model wrappers and training loops (CPU only).

Implements:
  * G0 temporal GAT (scripts/p2/models.py build_model, read-only) with lazy init
  * FlowMLP (original scripts/_activity_repair_lib.FlowMLP, read-only)
  * XGBoost multi:softprob baseline via original-compatible recipe (libomp
    re-exec is handled by scripts/p2/m3_train.py before importing xgboost)
  * plain CE / activity-equal / balanced class-weight per-graph losses and
    per-epoch gradient/logit-contribution diagnostics
  * original pooled validation selector and grouped (capture-batch) selector
  * per-epoch logging, DoS collapse onset, best-state checkpointing, inference timing

All budgets follow configs/p2/m3_protocol.yaml (formal) or reduced smoke budgets.
No file writes here; callers persist logs/checkpoints/predictions.
"""
from __future__ import annotations

import copy
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scripts.p2 import m3_common as mc
from scripts.p2 import m3_metrics as mm
from scripts.p2 import models as p2models

ROOT = mc.ROOT
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from _activity_repair_lib import FlowMLP  # noqa: E402  (read-only original MLP)


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes
    if sys.platform == "darwin":
        return float(r) / (1024.0 * 1024.0)
    return float(r) / 1024.0


def make_model(candidate: Mapping[str, Any], flow_dim: int, seed: int) -> torch.nn.Module:
    torch.manual_seed(int(seed))
    model_type = candidate["model"]
    if model_type == "gat":
        model = p2models.build_model(
            str(ROOT / mc.ARCH_CONFIG),
            metadata={
                "architecture": "G0", "dataset": "public_5class", "flow_dim": int(flow_dim),
                "node_dims": {"flow": int(flow_dim), "host": 2, "service": 3},
            },
        )
    elif model_type == "mlp":
        model = FlowMLP(in_dim=int(flow_dim), hidden=128, dropout=0.2, out=5)
    else:
        raise ValueError(f"make_model: unsupported model {model_type!r}")
    return model


def _prepare_items(views: Sequence[Mapping[str, Any]], model_type: str) -> List[Dict[str, Any]]:
    ordered = sorted(views, key=lambda v: int(v.get("target_order", 0)))
    items: List[Dict[str, Any]] = []
    for v in ordered:
        sup = np.asarray(v["supervised"].numpy(), dtype=bool)
        sup_idx = np.flatnonzero(sup)
        y_np = np.asarray(v["y"].numpy(), dtype=np.int64)[sup]
        act = np.asarray(v["activity"].numpy(), dtype=np.int64)[sup]
        batch = np.asarray(v["batch"].numpy(), dtype=np.int64)[sup]
        keys = [v["flow_keys"][int(i)] for i in sup_idx]
        item: Dict[str, Any] = {
            "y": torch.from_numpy(y_np), "y_np": y_np,
            "activity": act, "batch": batch, "keys": keys,
            "window_key": v.get("window_key"), "session": v.get("session"),
            "window_start": str(v.get("window_start")), "target_order": int(v.get("target_order", 0)),
            "n_sup": int(len(y_np)), "n_total": int(len(sup)),
        }
        if model_type == "gat":
            item["x_dict"] = v["x_dict"]
            item["edge_index_dict"] = v["edge_index_dict"]
            item["sup_idx"] = torch.from_numpy(sup_idx)
        elif model_type == "mlp":
            item["x"] = torch.from_numpy(np.ascontiguousarray(np.asarray(v["flow_x"].numpy(), dtype=np.float32)[sup_idx]))
        elif model_type == "xgb":
            item["x"] = np.asarray(v["flow_x"].numpy(), dtype=np.float32)[sup_idx]
        else:
            raise ValueError(model_type)
        items.append(item)
    return items


def _forward_item(model: torch.nn.Module, item: Mapping[str, Any], model_type: str) -> torch.Tensor:
    if model_type == "gat":
        logits = model(item["x_dict"], item["edge_index_dict"])
        return logits[item["sup_idx"]]
    if model_type == "mlp":
        return model(item["x"])
    raise ValueError(model_type)


def _loss_and_diag(logits: torch.Tensor, y: torch.Tensor, activity: np.ndarray,
                   loss_type: str, class_weights: Optional[torch.Tensor],
                   n_classes: int = 5) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Per-graph pre-registered loss and logit-gradient/log-loss contributions."""
    n = int(y.numel())
    if n == 0:
        raise ValueError("empty supervised graph")
    ce = F.cross_entropy(logits, y, reduction="none")  # [N]
    if loss_type == "ce":
        u = torch.full((n,), 1.0 / n, dtype=ce.dtype)
        loss = ce.mean()
        n_act = 0
    elif loss_type == "activity_equal":
        codes = torch.as_tensor(activity, dtype=torch.long)
        uniq, counts = torch.unique(codes, return_counts=True)
        n_act = int(uniq.numel())
        u = torch.empty(n, dtype=ce.dtype)
        for a, c in zip(uniq.tolist(), counts.tolist()):
            u[codes == int(a)] = 1.0 / (n_act * float(c))
        loss = (u * ce).sum()
    elif loss_type == "class_weight":
        if class_weights is None:
            raise ValueError("class_weight loss needs class_weights")
        w_i = class_weights[y]
        u = w_i / w_i.sum()
        loss = (u * ce).sum()
        n_act = 0
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}")
    with torch.no_grad():
        p = F.softmax(logits, dim=1)
        onehot = F.one_hot(y, num_classes=n_classes).to(p.dtype)
        g = u.unsqueeze(1) * (p - onehot)
        norms = g.norm(dim=1)
        total_grad = float(norms.sum().item())
        # vectorized class/activity loss and logit-gradient mass aggregation
        loss_i = (u * ce).detach().double().cpu()
        norms_cpu = norms.detach().double().cpu()
        y_cpu = y.detach().cpu()
        cl = torch.zeros(n_classes, dtype=torch.float64).scatter_add_(0, y_cpu, loss_i)
        cg = torch.zeros(n_classes, dtype=torch.float64).scatter_add_(0, y_cpu, norms_cpu)
        class_counts_t = torch.bincount(y_cpu, minlength=n_classes)
        class_counts = {int(c): int(class_counts_t[c].item()) for c in range(n_classes)}
        act_cpu = torch.as_tensor(activity, dtype=torch.long)
        uniq, inv = torch.unique(act_cpu, return_inverse=True)
        act_loss_t = torch.zeros(int(uniq.numel()), dtype=torch.float64).index_add_(0, inv, loss_i)
        act_grad_t = torch.zeros(int(uniq.numel()), dtype=torch.float64).index_add_(0, inv, norms_cpu)
        act_cnt_t = torch.bincount(inv, minlength=int(uniq.numel()))
        act_loss: Dict[int, float] = {int(a): float(act_loss_t[i].item()) for i, a in enumerate(uniq.tolist())}
        act_grad: Dict[int, float] = {int(a): float(act_grad_t[i].item()) for i, a in enumerate(uniq.tolist())}
        act_counts = {int(a): int(act_cnt_t[i].item()) for i, a in enumerate(uniq.tolist())}
        diag = {
            "loss": float(loss.detach().item()),
            "total_grad_mass": total_grad,
            "class_loss": cl.tolist(), "class_grad": cg.tolist(),
            "activity_loss": act_loss, "activity_grad": act_grad,
            "class_counts": class_counts, "activity_counts": act_counts,
            "n_activities": int(n_act if n_act else len(act_counts)),
        }
    return loss, diag


def _eval_views(model: torch.nn.Module, items: Sequence[Mapping[str, Any]], model_type: str) -> Dict[str, Any]:
    model.eval()
    probs_list, y_list, act_list, batch_list, keys_list, win_list = [], [], [], [], [], []
    with torch.no_grad():
        for it in items:
            if it["n_sup"] == 0:
                continue
            logits = _forward_item(model, it, model_type)
            probs_list.append(F.softmax(logits, dim=1).cpu().numpy().astype(np.float64))
            y_list.append(it["y_np"])
            act_list.append(it["activity"])
            batch_list.append(it["batch"])
            keys_list.extend(it["keys"])
            win_list.extend([it["window_key"]] * it["n_sup"])
    if not probs_list:
        raise RuntimeError("no supervised validation flows")
    return {
        "probs": np.concatenate(probs_list, axis=0),
        "y": np.concatenate(y_list, axis=0),
        "activity": np.concatenate(act_list, axis=0),
        "batch": np.concatenate(batch_list, axis=0),
        "keys": keys_list, "window_keys": win_list,
    }


def _expected_batch_grouping(batch_codes: np.ndarray, expected_codes: Sequence[int],
                             batch_vocab: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    names = [batch_vocab[int(c)] for c in expected_codes]
    mapping = {int(c): i for i, c in enumerate(expected_codes)}
    codes = np.array([mapping.get(int(b), -1) for b in batch_codes], dtype=np.int64)
    if (codes < 0).any():
        bad = sorted(set(int(b) for b in batch_codes if int(b) not in mapping))
        raise RuntimeError(f"validation flows in batches outside pre-registered held-out batches: {bad}")
    return codes, names


def _metrics_block(y: np.ndarray, probs: np.ndarray, activity: np.ndarray, batch: np.ndarray,
                   activity_vocab: Sequence[str], expected_batch_codes: Sequence[int],
                   batch_vocab: Sequence[str], *, with_activity: bool = True) -> Dict[str, Any]:
    pred = probs.argmax(axis=1).astype(np.int64)
    pooled = mm.metrics_from_probs(y, probs)
    gcodes, gnames = _expected_batch_grouping(batch, expected_batch_codes, batch_vocab)
    grouped = mm.grouped_metrics(y, pred, gcodes, gnames, expected_groups=gnames)
    out = {"pooled": pooled, "grouped": grouped}
    if with_activity:
        anames = list(activity_vocab)
        out["per_activity"] = mm.per_activity_metrics(y, pred, activity, anames)
    return out


def _compact_epoch_val(block: Mapping[str, Any]) -> Dict[str, Any]:
    p = block["pooled"]
    g = block["grouped"]
    return {
        "pooled": {
            "accuracy": p["accuracy"], "macro_f1_fixed5": p["macro_f1_fixed5"],
            "macro_f1_present": p["macro_f1_present"], "macro_recall_present": p["macro_recall_present"],
            "worst_class_recall": p["worst_class_recall"], "macro_present_classes": p["macro_present_classes"],
            "missing_true_classes": p["missing_true_classes"],
            "per_class_recall": {c: p["per_class"][c]["recall"] for c in mc.CLASSES},
            "per_class_precision": {c: p["per_class"][c]["precision"] for c in mc.CLASSES},
            "per_class_f1": {c: p["per_class"][c]["f1"] for c in mc.CLASSES},
            "support": p["support"], "pred_counts": p["pred_counts"], "pred_share": p["pred_share"],
        },
        "grouped": {
            "grouped_macro_f1_fixed5_mean": g["grouped_macro_f1_fixed5_mean"],
            "grouped_macro_f1_present_mean": g["grouped_macro_f1_present_mean"],
            "per_group_macro_f1_fixed5": g["per_group_macro_f1_fixed5"],
            "missing_groups": g["missing_groups"], "n_groups_present": g["n_groups_present"],
        },
    }


def _ema(n: Dict[int, float], value: Dict[int, Any], sign: float = 1.0) -> None:
    for k, v in value.items():
        n[int(k)] = float(n.get(int(k), 0.0) + sign * float(v))


def _dos_collapse(logs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pre-registered DoS/DDoS collapse diagnostics from pooled per-epoch recall."""
    rec = [e["val"]["pooled"]["per_class_recall"].get("DoS/DDoS") for e in logs]
    pred = [e["val"]["pooled"]["pred_share"].get("DoS/DDoS") for e in logs]
    first_zero_rec = None
    if len(rec) >= 2 and rec[0] is not None and rec[0] > 0:
        for i in range(1, len(rec)):
            if rec[i] is not None and rec[i] == 0:
                first_zero_rec = int(logs[i]["epoch"]); break
    first_zero_pred = None
    for i in range(len(pred)):
        if pred[i] is not None and pred[i] == 0:
            first_zero_pred = int(logs[i]["epoch"]); break
    return {
        "definition": "first epoch >=2 with pooled validation DoS/DDoS recall == 0 while epoch 1 recall > 0; also first epoch with predicted share 0",
        "dos_recall_trajectory": rec,
        "dos_pred_share_trajectory": pred,
        "onset_zero_recall_epoch": first_zero_rec,
        "onset_zero_pred_share_epoch": first_zero_pred,
        "zero_recall_epochs": [int(e["epoch"]) for e, r in zip(logs, rec) if r is not None and r == 0],
        "zero_pred_share_epochs": [int(e["epoch"]) for e, pv in zip(logs, pred) if pv is not None and pv == 0],
    }


def _build_predictions(res: Mapping[str, Any], fold: str, candidate_id: str, seed: int,
                       activity_vocab: Sequence[str], batch_vocab: Sequence[str]) -> pd.DataFrame:
    keys = res["keys"]
    y = res["y"]; probs = res["probs"]; pred = probs.argmax(axis=1).astype(np.int64)
    sess = [str(k[0]) for k in keys]
    rec = [int(k[1]) for k in keys]
    act = [activity_vocab[int(c)] for c in res["activity"]]
    bat = [batch_vocab[int(c)] if int(c) >= 0 else "" for c in res["batch"]]
    df = pd.DataFrame({
        "candidate": candidate_id, "seed": int(seed), "fold": str(fold),
        "session": sess, "record": rec, "window_key": res["window_keys"],
        "y": y.astype(np.int64), "activity": act, "capture_batch": bat,
    })
    for i, c in enumerate(mc.CLASSES):
        df["p_" + c] = probs[:, i].astype(np.float32)
    df["pred"] = pred.astype(np.int64)
    return df


# ---------------------------------------------------------------------------
# Torch candidates (GAT / MLP)
# ---------------------------------------------------------------------------
def train_torch_candidate(views_fit: Sequence[Mapping[str, Any]], views_val: Sequence[Mapping[str, Any]],
                          candidate: Mapping[str, Any], seed: int, *, fold: str,
                          activity_vocab: Sequence[str], batch_vocab: Sequence[str],
                          expected_val_batch_codes: Sequence[int],
                          max_epochs: int = 61, patience: int = 6,
                          torch_threads: int = 4, grad_logging: bool = True) -> Dict[str, Any]:
    torch.set_num_threads(int(torch_threads))
    t_start = time.perf_counter()
    t_cpu0 = time.process_time()
    model_type = candidate["model"]
    loss_type = candidate["loss"]
    selector = candidate["selector"]
    training_order = candidate["training_order"]
    cid = candidate["id"]
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    items_fit = _prepare_items(views_fit, model_type)
    items_val = _prepare_items(views_val, model_type)
    if not items_fit or not items_val:
        raise RuntimeError("empty train/val views")
    flow_dim = int(items_fit[0]["x_dict"]["flow"].shape[1]) if model_type == "gat" else int(items_fit[0]["x"].shape[1])
    model = make_model(candidate, flow_dim, seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    # class weights (training fold only)
    class_weights: Optional[torch.Tensor] = None
    class_weights_info: Optional[Dict[str, Any]] = None
    if loss_type == "class_weight":
        all_y = np.concatenate([it["y_np"] for it in items_fit], axis=0)
        counts = np.bincount(all_y, minlength=5).astype(np.int64)
        if (counts == 0).any():
            raise RuntimeError(f"class_weight: training fold missing class counts {counts.tolist()}")
        N_train = int(counts.sum())
        w = N_train / (5.0 * counts.astype(np.float64))
        class_weights = torch.tensor(w, dtype=torch.float32)
        class_weights_info = {"N_train": N_train, "class_counts": {c: int(counts[i]) for i, c in enumerate(mc.CLASSES)},
                              "weights": {c: float(w[i]) for i, c in enumerate(mc.CLASSES)},
                              "formula": "w_c = N_train/(5*n_c); per-graph weighted mean sum(w*ce)/sum(w)"}
    best_state = None; best_sel = -float("inf"); best_epoch = 0; bad = 0; stop_reason = "max_epochs"
    n_params = None; n_param_tensors = None; param_report = None
    logs: List[Dict[str, Any]] = []
    pooled_best = -float("inf"); pooled_best_epoch = 0
    grouped_best = -float("inf"); grouped_best_epoch = 0
    t_train0 = time.perf_counter()
    for epoch in range(1, int(max_epochs) + 1):
        ep_t0 = time.perf_counter()
        model.train()
        n_train = len(items_fit)
        if training_order == "fixed":
            order = np.arange(n_train, dtype=np.int64)
        elif training_order == "shuffle":
            order = np.random.RandomState(int(seed) * 100000 + int(epoch)).permutation(n_train)
        else:
            raise ValueError(training_order)
        class_loss_mass = np.zeros(5, dtype=np.float64)
        class_grad_mass = np.zeros(5, dtype=np.float64)
        act_loss_mass: Dict[int, float] = {}
        act_grad_mass: Dict[int, float] = {}
        total_graph_loss = 0.0
        total_grad = 0.0
        weighted_loss_num = 0.0
        weighted_loss_den = 0
        graph_recs: List[Dict[str, Any]] = []
        for idx in order:
            it = items_fit[int(idx)]
            opt.zero_grad()
            logits = _forward_item(model, it, model_type)
            if n_params is None:
                rep = p2models.unique_parameter_report(model)
                n_params = int(rep["unique_trainable_parameters"])
                n_param_tensors = int(rep["n_unique_parameter_tensors"])
                param_report = {k: rep[k] for k in ("unique_trainable_parameters", "n_unique_parameter_tensors",
                                                   "sum_named_numel", "parameter_storage_bytes_fp32",
                                                   "parameter_plus_adam_bytes_fp32")}
            loss, diag = _loss_and_diag(logits, it["y"], it["activity"], loss_type, class_weights)
            loss.backward()
            opt.step()
            total_graph_loss += diag["loss"]
            total_grad += diag["total_grad_mass"]
            weighted_loss_num += diag["loss"] * it["n_sup"]
            weighted_loss_den += it["n_sup"]
            class_loss_mass += np.asarray(diag["class_loss"], dtype=np.float64)
            class_grad_mass += np.asarray(diag["class_grad"], dtype=np.float64)
            _ema(act_loss_mass, diag["activity_loss"])
            _ema(act_grad_mass, diag["activity_grad"])
            if grad_logging:
                graph_recs.append({
                    "window_key": it["window_key"], "n_sup": int(it["n_sup"]), "n_total": int(it["n_total"]),
                    "n_activities": int(diag["n_activities"]), "loss": diag["loss"],
                    "grad_mass": diag["total_grad_mass"],
                    "activity_counts": {str(a): int(n) for a, n in diag["activity_counts"].items()},
                })
        # ---- epoch gradient/impact summary
        grad_summary: Dict[str, Any] = {"enabled": bool(grad_logging)}
        if grad_logging and graph_recs:
            graph_recs_sorted = sorted(graph_recs, key=lambda r: (-r["n_sup"], str(r["window_key"])))
            top5 = graph_recs_sorted[:5]
            extreme_thr = 10000
            extreme = [r for r in graph_recs if r["n_sup"] >= extreme_thr]
            denom_loss = total_graph_loss if total_graph_loss > 0 else None
            denom_grad = total_grad if total_grad > 0 else None
            def _share(vals, denom):
                return (float(sum(vals) / denom) if denom else None)
            grad_summary.update({
                "n_graphs": len(graph_recs),
                "total_graph_loss": float(total_graph_loss),
                "total_grad_mass": float(total_grad),
                "class_loss_share": {c: _share([class_loss_mass[i]], denom_loss) for i, c in enumerate(mc.CLASSES)},
                "class_grad_mass_share": {c: _share([class_grad_mass[i]], denom_grad) for i, c in enumerate(mc.CLASSES)},
                "activity_loss_share": {activity_vocab[int(a)] if int(a) >= 0 and int(a) < len(activity_vocab) else str(a):
                                        _share([v], denom_loss) for a, v in sorted(act_loss_mass.items())},
                "activity_grad_mass_share": {activity_vocab[int(a)] if int(a) >= 0 and int(a) < len(activity_vocab) else str(a):
                                             _share([v], denom_grad) for a, v in sorted(act_grad_mass.items())},
                "extreme_threshold_n_sup": extreme_thr,
                "n_extreme_graphs": len(extreme),
                "extreme_share_loss": _share([r["loss"] for r in extreme], denom_loss),
                "extreme_share_grad": _share([r["grad_mass"] for r in extreme], denom_grad),
                "top1_n_sup_share_loss": _share([top5[0]["loss"]], denom_loss),
                "top5_n_sup_share_loss": _share([r["loss"] for r in top5], denom_loss),
                "top5_n_sup_share_grad": _share([r["grad_mass"] for r in top5], denom_grad),
                "top_graphs": [{k: r[k] for k in ("window_key", "n_sup", "n_total", "n_activities", "loss", "grad_mass")}
                               for r in top5],
            })
        # ---- validation
        val = _eval_views(model, items_val, model_type)
        block = _metrics_block(val["y"], val["probs"], val["activity"], val["batch"],
                               activity_vocab, expected_val_batch_codes, batch_vocab, with_activity=False)
        pooled_f1 = block["pooled"]["macro_f1_fixed5"]
        grouped_f1 = block["grouped"]["grouped_macro_f1_fixed5_mean"]
        if pooled_f1 > pooled_best + 1e-5:
            pooled_best, pooled_best_epoch = pooled_f1, epoch
        if grouped_f1 is not None and grouped_f1 > grouped_best + 1e-5:
            grouped_best, grouped_best_epoch = grouped_f1, epoch
        sel_val = grouped_f1 if selector == "grouped" else pooled_f1
        if sel_val is None:
            raise RuntimeError("selector value is None")
        improved = bool(sel_val > best_sel + 1e-5)
        if improved:
            best_sel, best_epoch, bad = float(sel_val), int(epoch), 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        logs.append({
            "epoch": int(epoch),
            "elapsed_s": round(time.perf_counter() - t_start, 3),
            "epoch_seconds": round(time.perf_counter() - ep_t0, 3),
            "train_loss_sup_weighted": float(weighted_loss_num / max(weighted_loss_den, 1)),
            "train_loss_graph_mean": float(total_graph_loss / max(len(graph_recs), 1)),
            "n_train_graphs": int(len(items_fit)), "n_sup_train": int(weighted_loss_den),
            "selector_name": selector, "selector_value": float(sel_val),
            "best_so_far": float(best_sel), "improved": improved,
            "best_epoch_so_far": int(best_epoch), "bad_epochs": int(bad),
            "val": _compact_epoch_val(block),
            "gradient": grad_summary,
        })
        if bad >= int(patience):
            stop_reason = "early_stop"
            break
    if best_state is None:
        raise RuntimeError("no best state recorded")
    train_seconds = time.perf_counter() - t_train0
    model.load_state_dict(best_state)
    # timed inference pass
    t_inf0 = time.perf_counter()
    final_val = _eval_views(model, items_val, model_type)
    inf_seconds = time.perf_counter() - t_inf0
    # recompute final block (with activity)
    final_block = _metrics_block(final_val["y"], final_val["probs"], final_val["activity"], final_val["batch"],
                                 activity_vocab, expected_val_batch_codes, batch_vocab, with_activity=True)
    n_val = int(len(final_val["y"]))
    pred_df = _build_predictions(final_val, fold, cid, seed, activity_vocab, batch_vocab)
    total_seconds = time.perf_counter() - t_start
    return {
        "candidate": cid, "model": model_type, "seed": int(seed), "fold": str(fold),
        "selector": selector, "loss": loss_type, "training_order": training_order,
        "flow_dim": int(flow_dim), "n_params": n_params, "n_param_tensors": n_param_tensors,
        "param_report": param_report,
        "class_weights": class_weights_info,
        "best_epoch": int(best_epoch), "best_selector_value": float(best_sel),
        "best_epoch_pooled_selector": int(pooled_best_epoch),
        "best_epoch_grouped_selector": int(grouped_best_epoch),
        "best_value_pooled_selector": float(pooled_best),
        "best_value_grouped_selector": None if grouped_best == -float("inf") else float(grouped_best),
        "epochs_run": int(len(logs)), "stop_reason": stop_reason,
        "max_epochs": int(max_epochs), "patience": int(patience),
        "logs": logs,
        "dos_collapse": _dos_collapse(logs),
        "final_pooled": final_block["pooled"], "final_grouped": final_block["grouped"],
        "final_per_activity": final_block["per_activity"],
        "val_n": n_val,
        "predictions": pred_df,
        "train_seconds": float(train_seconds), "inference_seconds": float(inf_seconds),
        "inference_seconds_per_1000_flows": float(inf_seconds * 1000.0 / max(n_val, 1)),
        "total_seconds": float(total_seconds),
        "cpu_seconds": float(time.process_time() - t_cpu0),
        "peak_rss_mb": _rss_mb(), "torch_threads": int(torch_threads),
        "torch_version": torch.__version__, "device": "cpu",
        "best_state": best_state,
    }


# ---------------------------------------------------------------------------
# XGBoost candidate (C0-XGB99)
# ---------------------------------------------------------------------------
XGB_BASE_PARAMS = {
    "objective": "multi:softprob", "num_class": 5, "tree_method": "hist",
    "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
    "min_child_weight": 1, "reg_lambda": 1.0, "max_bin": 256,
    "disable_default_eval_metric": 1, "verbosity": 0,
}


def train_xgb_candidate(views_fit: Sequence[Mapping[str, Any]], views_val: Sequence[Mapping[str, Any]],
                        candidate: Mapping[str, Any], seed: int, *, fold: str,
                        activity_vocab: Sequence[str], batch_vocab: Sequence[str],
                        expected_val_batch_codes: Sequence[int],
                        max_rounds: int = 500, early_stopping_rounds: int = 20,
                        nthread: int = 8) -> Dict[str, Any]:
    import xgboost as xgb

    t_start = time.perf_counter(); t_cpu0 = time.process_time()
    cid = candidate["id"]
    items_fit = _prepare_items(views_fit, "xgb")
    items_val = _prepare_items(views_val, "xgb")
    if not items_fit or not items_val:
        raise RuntimeError("empty train/val views")
    X_train = np.concatenate([it["x"] for it in items_fit], axis=0).astype(np.float32)
    y_train = np.concatenate([it["y_np"] for it in items_fit], axis=0).astype(np.int64)
    X_val = np.concatenate([it["x"] for it in items_val], axis=0).astype(np.float32)
    y_val = np.concatenate([it["y_np"] for it in items_val], axis=0).astype(np.int64)
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise RuntimeError("non-finite XGB input")
    dtrain = xgb.DMatrix(X_train, label=y_train, nthread=nthread)
    dval = xgb.DMatrix(X_val, label=y_val, nthread=nthread)
    params = dict(XGB_BASE_PARAMS)
    params.update({"seed": int(seed), "nthread": int(nthread)})

    def feval(preds, dmatrix):
        y = dmatrix.get_label().astype(np.int64)
        p = np.asarray(preds, dtype=np.float64).reshape(len(y), 5)
        return "macro_f1_fixed5", float(mm.metrics_from_probs(y, p)["macro_f1_fixed5"])

    evals_result: Dict[str, Any] = {}
    booster = xgb.train(
        params, dtrain, num_boost_round=int(max_rounds),
        evals=[(dval, "val")], custom_metric=feval, maximize=True,
        early_stopping_rounds=int(early_stopping_rounds), evals_result=evals_result,
        verbose_eval=False,
    )
    curve = [float(v) for v in evals_result["val"]["macro_f1_fixed5"]]
    best_iter = int(np.argmax(curve))  # earliest max
    xgb_best_iteration = int(getattr(booster, "best_iteration", best_iter))
    # final predictions at earliest best iteration
    t_inf0 = time.perf_counter()
    probs = np.asarray(booster.predict(dval, iteration_range=(0, best_iter + 1)), dtype=np.float64)
    inf_seconds = time.perf_counter() - t_inf0
    pred = probs.argmax(axis=1).astype(np.int64)
    pooled = mm.metrics_from_probs(y_val, probs)
    gcodes, gnames = _expected_batch_grouping(np.concatenate([it["batch"] for it in items_val], axis=0),
                                              expected_val_batch_codes, batch_vocab)
    grouped = mm.grouped_metrics(y_val, pred, gcodes, gnames, expected_groups=gnames)
    act = np.concatenate([it["activity"] for it in items_val], axis=0)
    per_act = mm.per_activity_metrics(y_val, pred, act, list(activity_vocab))
    keys = [k for it in items_val for k in it["keys"]]
    wins = [it["window_key"] for it in items_val for _ in range(it["n_sup"])]
    res = {"keys": keys, "y": y_val, "probs": probs, "activity": act,
           "batch": np.concatenate([it["batch"] for it in items_val], axis=0),
           "window_keys": wins}
    pred_df = _build_predictions(res, fold, cid, seed, activity_vocab, batch_vocab)
    total_seconds = time.perf_counter() - t_start
    return {
        "candidate": cid, "model": "xgb", "seed": int(seed), "fold": str(fold),
        "selector": "pooled", "loss": "ce", "training_order": "fixed", "flow_dim": int(X_train.shape[1]),
        "xgb_params": params, "n_rounds_run": int(len(curve)),
        "best_iteration": int(best_iter), "xgb_best_iteration": xgb_best_iteration,
        "best_iteration_matches_earliest_argmax": bool(best_iter == xgb_best_iteration),
        "best_selector_value": float(curve[best_iter]), "best_epoch": int(best_iter + 1),
        "best_epoch_pooled_selector": int(best_iter + 1),
        "best_epoch_grouped_selector": None,
        "grouped_selector_note": "XGBoost uses the pre-registered pooled selector; final grouped-batch metrics are logged for diagnosis; per-round grouped curve is not computed",
        "epochs_run": int(len(curve)), "stop_reason": "early_stop" if len(curve) < int(max_rounds) else "max_rounds",
        "max_rounds": int(max_rounds), "early_stopping_rounds": int(early_stopping_rounds),
        "logs": [{"round": int(i + 1), "val_macro_f1_fixed5": v} for i, v in enumerate(curve)],
        "final_pooled": pooled, "final_grouped": grouped, "final_per_activity": per_act,
        "val_n": int(len(y_val)), "predictions": pred_df,
        "train_seconds": float(total_seconds),
        "inference_seconds": float(inf_seconds),
        "inference_seconds_per_1000_flows": float(inf_seconds * 1000.0 / max(len(y_val), 1)),
        "total_seconds": float(total_seconds), "cpu_seconds": float(time.process_time() - t_cpu0),
        "peak_rss_mb": _rss_mb(), "nthread": int(nthread),
        "n_params": int(best_iter + 1), "n_params_note": "XGBoost: number of boosting rounds/trees retained (no dense trainable parameter vector)",
        "xgboost_version": getattr(xgb, "__version__", None),
        "device": "cpu", "booster": booster,
    }


__all__ = [
    "make_model", "train_torch_candidate", "train_xgb_candidate", "XGB_BASE_PARAMS",
    "_prepare_items", "_eval_views", "_loss_and_diag", "_expected_batch_grouping",
]
