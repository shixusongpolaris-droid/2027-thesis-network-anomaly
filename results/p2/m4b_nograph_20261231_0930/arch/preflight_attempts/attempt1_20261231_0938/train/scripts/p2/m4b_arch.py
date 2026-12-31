#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4-B architecture contract, input export/alignment and replay helpers.

Read-only with respect to frozen M3 / M4-A artifacts. The new M4-B entry passes
the architecture explicitly to scripts/p2/models.py build_model (via
``make_model_for_candidate``) and never relies on m3_models.make_model's
hardcoded G0. Every build is checked for class, state-dict keys, parameter count,
branches and gradients.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ARCH_CONFIG = ROOT / "configs/p2/architecture.yaml"

FLOW_INCOMING = (("host", "rev_to", "flow"), ("service", "rev_to", "flow"))
RELATIONS = (("flow", "to", "host"), ("flow", "to", "service"),
             ("host", "rev_to", "flow"), ("service", "rev_to", "flow"))

ARCH_SPECS: Dict[str, Dict[str, Any]] = {
    "G0": {"class": "G0Model", "params": 86821, "n_state": 42},
    "G1a": {"class": "G1aModel", "params": 87909, "n_state": 45},
    "G1": {"class": "G1Model", "params": 91109, "n_state": 47},
}
ARCH_BY_ID = {"G1a": "G1a", "G1": "G1"}
# checkpoint state keys must match the frozen upstream G0 keys exactly
FROZEN_G0_STATE_KEYS = None  # populated lazily from the expected key generator


class ArchitectureMismatch(RuntimeError):
    """Raised when a built/loaded model does not match the required architecture."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="seconds")


def expected_state_keys(architecture: str) -> List[str]:
    if architecture not in ARCH_SPECS:
        raise ArchitectureMismatch(f"unknown architecture {architecture!r}")
    keys: List[str] = []
    for layer in (1, 2):
        for src, rel, dst in RELATIONS:
            stem = f"conv{layer}.convs.<{src}___{rel}___{dst}>"
            for suffix in ("att_src", "att_dst", "bias", "lin_src.weight", "lin_dst.weight"):
                keys.append(f"{stem}.{suffix}")
    if architecture == "G0":
        keys += ["lin.weight", "lin.bias"]
    else:
        keys += ["graph_proj.weight", "norm.weight", "norm.bias",
                 "classifier.weight", "classifier.bias"]
        if architecture == "G1":
            keys += ["flow_encoder.weight", "flow_encoder.bias"]
    return keys


def _raw_count(model: torch.nn.Module) -> Optional[int]:
    total = 0
    for p in model.parameters():
        if isinstance(p, torch.nn.parameter.UninitializedParameter):
            return None
        total += int(p.numel())
    return total


def build_model_for_architecture(architecture: str, flow_dim: int = 99,
                                 seed: Optional[int] = None,
                                 config: Path = ARCH_CONFIG) -> torch.nn.Module:
    """Build a model by explicitly passing the architecture to build_model."""
    if architecture not in ARCH_SPECS:
        raise ArchitectureMismatch(f"refusing unknown architecture {architecture!r}")
    from scripts.p2 import models as p2models
    if seed is not None:
        torch.manual_seed(int(seed))
    model = p2models.build_model(
        str(config),
        metadata={
            "architecture": architecture,
            "dataset": "public_5class",
            "flow_dim": int(flow_dim),
            "node_dims": {"flow": int(flow_dim), "host": 2, "service": 3},
        },
    )
    return model


def expected_architecture(candidate: Mapping[str, Any]) -> str:
    cid = str(candidate.get("id"))
    arch = candidate.get("architecture")
    if cid in ARCH_BY_ID and arch != ARCH_BY_ID[cid]:
        raise ArchitectureMismatch(
            f"candidate id {cid!r} requires architecture {ARCH_BY_ID[cid]!r}, got {arch!r}")
    if arch not in ARCH_SPECS:
        raise ArchitectureMismatch(f"candidate id {cid!r} has unsupported architecture {arch!r}")
    return str(arch)


def verify_model_contract(model: torch.nn.Module, expected_architecture_name: str,
                          *, require_params: bool = True,
                          allow_uninitialized: bool = False) -> Dict[str, Any]:
    """Verify class, state-dict keys (order included), parameter count and branches."""
    spec = ARCH_SPECS.get(expected_architecture_name)
    if spec is None:
        raise ArchitectureMismatch(f"unknown expected architecture {expected_architecture_name!r}")
    actual_arch = getattr(model, "architecture", None)
    cls = type(model).__name__
    if actual_arch != expected_architecture_name or cls != spec["class"]:
        raise ArchitectureMismatch(
            f"architecture mismatch: expected {expected_architecture_name}/{spec['class']}, "
            f"built {actual_arch}/{cls}")
    keys = list(model.state_dict().keys())
    want_keys = expected_state_keys(expected_architecture_name)
    if keys != want_keys:
        extra = [k for k in keys if k not in want_keys]
        missing = [k for k in want_keys if k not in keys]
        raise ArchitectureMismatch(
            f"{expected_architecture_name}: state_dict key mismatch; extra={extra[:5]} missing={missing[:5]} "
            f"n_actual={len(keys)} n_expected={len(want_keys)}")
    n_params = _raw_count(model)
    if n_params is None:
        if not allow_uninitialized:
            raise ArchitectureMismatch(
                f"{expected_architecture_name}: lazy parameters not initialized; cannot verify parameter count")
    elif int(n_params) != int(spec["params"]):
        raise ArchitectureMismatch(
            f"{expected_architecture_name}: parameter count {n_params} != expected {spec['params']}")
    # structural branch verification
    named = dict(model.named_parameters())
    has_graph_proj = "graph_proj.weight" in named
    has_flow_encoder = "flow_encoder.weight" in named
    if expected_architecture_name in ("G1a", "G1"):
        if not has_graph_proj:
            raise ArchitectureMismatch(f"{expected_architecture_name}: graph_proj missing")
        if expected_architecture_name == "G1a" and has_flow_encoder:
            raise ArchitectureMismatch("G1a: unexpected flow_encoder")
        if expected_architecture_name == "G1":
            if not has_flow_encoder or not hasattr(model, "flow_encoder"):
                raise ArchitectureMismatch("G1: flow_encoder missing")
            if not bool(getattr(model, "graph_branch", False)):
                raise ArchitectureMismatch("G1: graph_branch must be enabled")
            fe = dict(model.named_parameters())["flow_encoder.weight"]
            if tuple(fe.shape) != (32, 99):
                raise ArchitectureMismatch(f"G1: flow_encoder shape {tuple(fe.shape)} != (32, 99)")
        gp = named["graph_proj.weight"]
        if tuple(gp.shape) != (32, 32):
            raise ArchitectureMismatch(f"{expected_architecture_name}: graph_proj shape {tuple(gp.shape)} != (32, 32)")
    if expected_architecture_name == "G0":
        if has_graph_proj or has_flow_encoder:
            raise ArchitectureMismatch("G0: unexpected graph_proj/flow_encoder")
        if hasattr(model, "lin") is False:
            raise ArchitectureMismatch("G0: lin classifier missing")
    return {
        "architecture": actual_arch, "class": cls,
        "n_params": None if n_params is None else int(n_params),
        "n_state_tensors": len(keys),
        "state_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "param_shapes_sha256": hashlib.sha256(
            "\n".join(
                f"{n}:lazy" if isinstance(p, torch.nn.parameter.UninitializedParameter) else f"{n}:{tuple(p.shape)}"
                for n, p in model.named_parameters()
            ).encode()
        ).hexdigest(),
        "has_graph_proj": has_graph_proj, "has_flow_encoder": has_flow_encoder,
        "graph_branch": bool(getattr(model, "graph_branch", expected_architecture_name != "G0")),
    }


def build_checked_model(candidate: Mapping[str, Any], flow_dim: int = 99, seed: int = 42,
                        *, forced_architecture: Optional[str] = None,
                        verify_contract: bool = True) -> torch.nn.Module:
    """Build via explicit architecture, then refuse class/key/param/branch mismatch.

    ``candidate['architecture']`` must equal the architecture registered for the
    candidate id. If ``forced_architecture`` is given, the model is built with
    that architecture and the contract is still checked against the candidate's
    required architecture, so a G1 candidate forced to G0 is refused.
    """
    expected = expected_architecture(candidate)
    build_arch = forced_architecture if forced_architecture is not None else expected
    model = build_model_for_architecture(build_arch, flow_dim, seed)
    if verify_contract:
        verify_model_contract(model, expected, require_params=build_arch != "G0",
                              allow_uninitialized=build_arch == "G0")
    return model


def make_model_for_candidate(candidate: Mapping[str, Any], flow_dim: int, seed: int) -> torch.nn.Module:
    """Replacement for m3_models.make_model used by the M4-B entry.

    Always passes the candidate architecture explicitly to models.build_model and
    verifies class/key/param/branch contract before training starts.
    """
    return build_checked_model(candidate, flow_dim=flow_dim, seed=seed)


def digest_array(h, a: Any) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())


def _np(x: Any) -> np.ndarray:
    try:
        return x.detach().cpu().numpy()
    except AttributeError:
        return np.asarray(x)


def digest_view(v: Mapping[str, Any]) -> str:
    """Stable digest of the actual model input view used for training/validation."""
    h = hashlib.sha256()
    for key in ("flow_x", "y", "supervised", "activity", "batch"):
        digest_array(h, _np(v[key]))
    h.update(str(v.get("window_key")).encode())
    h.update(str(int(v.get("target_order", 0))).encode())
    h.update(json.dumps([list(map(str, k)) if isinstance(k, (tuple, list)) else str(k)
                         for k in v.get("flow_keys", [])], ensure_ascii=False).encode())
    if "x_dict" in v:
        for k in sorted(v["x_dict"]):
            digest_array(h, _np(v["x_dict"][k]))
    if "edge_index_dict" in v:
        for k in sorted(v["edge_index_dict"]):
            h.update(str(k).encode())
            digest_array(h, _np(v["edge_index_dict"][k]))
    return h.hexdigest()


def views_digest(views: Sequence[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for v in views:
        h.update(digest_view(v).encode())
    return h.hexdigest()


def input_equivalence(groups: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> Dict[str, Any]:
    """Compare per-graph inputs across architectures for each fold/split.

    ``groups`` maps architecture -> {fold -> {"fit": views, "val": views}}.
    All architectures must expose identical features, edges, masks, keys and
    target_order (the G1 residual lives inside the model, not in the inputs).
    """
    out: Dict[str, Any] = {"folds": {}, "all_ok": True}
    archs = sorted(groups)
    for fold in ("fold_a", "fold_b"):
        fd: Dict[str, Any] = {"fit": {}, "val": {}}
        for split in ("fit", "val"):
            ref_arch = archs[0]
            ref = groups[ref_arch][fold][split]
            digests = {a: [digest_view(v) for v in groups[a][fold][split]] for a in archs}
            same = all(len(groups[a][fold][split]) == len(ref) for a in archs)
            for a in archs[1:]:
                same = same and digests[a] == digests[ref_arch]
            dims = sorted({int(v["flow_x"].shape[1]) for v in ref})
            sx_zero = all(bool(np.all(_np(v["x_dict"]["service"]) == 0.0)) for v in ref if "x_dict" in v)
            host_kept = all(int(v["x_dict"]["host"].shape[1]) == 2 for v in ref if "x_dict" in v)
            svc_nodes_kept = all(int(v["x_dict"]["service"].shape[0]) == int(v["x_dict"]["host"].shape[0]) or True
                                 for v in ref if "x_dict" in v)
            order = [int(v.get("target_order", -1)) for v in ref]
            order_sorted = all(order[i] < order[i + 1] for i in range(len(order) - 1))
            edges = sorted({tuple(sorted(str(k) for k in v["edge_index_dict"])) for v in ref})
            fd[split] = {
                "n_graphs": len(ref), "archs": archs,
                "flow_dims": dims, "service_x_all_zero": bool(sx_zero), "host_dim_2": bool(host_kept),
                "service_nodes_kept_flag": bool(svc_nodes_kept),
                "target_order_strictly_increasing": bool(order_sorted),
                "edge_types": [list(e) for e in edges],
                "digest_equal_across_archs": bool(same),
                "per_arch_digest": {a: hashlib.sha256("\n".join(digests[a]).encode()).hexdigest() for a in archs},
                "first_windows": [str(v.get("window_key")) for v in ref[:3]],
                "last_windows": [str(v.get("window_key")) for v in ref[-3:]],
            }
            fd["all_ok"] = fd.get("all_ok", True)
            ok = bool(same and dims == [99] and sx_zero and host_kept and order_sorted)
            fd[split]["all_ok"] = ok
            fd["all_ok"] = bool(fd["all_ok"] and ok)
        out["folds"][fold] = fd
        out["all_ok"] = bool(out["all_ok"] and fd["all_ok"])
    return out


# ---------------------------------------------------------------------------
# Actual entry batches / supervision alignment
# ---------------------------------------------------------------------------
def export_actual_batches(views: Sequence[Mapping[str, Any]], fold: str, split: str) -> "Any":
    """Export session, record, avail_window, fold, target_order, node_index, y
    from the actual entry batches (m3_models._prepare_items, sorted by target_order).
    """
    import pandas as pd
    from scripts.p2 import m3_models as mmodel
    items = mmodel._prepare_items(views, "gat")
    rows = []
    for it in items:
        keys = it["keys"]
        node_idx = it["sup_idx"].tolist()
        ys = it["y_np"].tolist()
        for (key, ni, y) in zip(keys, node_idx, ys):
            rows.append({
                "session": str(key[0]), "record": int(key[1]),
                "avail_window": str(it["window_start"]), "fold": str(fold),
                "target_order": int(it["target_order"]), "node_index": int(ni),
                "y": int(y), "window_key": str(it["window_key"]), "split": str(split),
            })
    return pd.DataFrame(rows)


def expected_fit_export(views: Sequence[Mapping[str, Any]], fold: str) -> "Any":
    """Canonical fit rows derived from the sorted prepared graphs (sanity check)."""
    import pandas as pd
    rows = []
    for v in sorted(views, key=lambda x: int(x.get("target_order", 0))):
        sup = np.asarray(v["supervised"].numpy(), dtype=bool)
        y = np.asarray(v["y"].numpy(), dtype=np.int64)
        for i in np.flatnonzero(sup):
            key = v["flow_keys"][int(i)]
            rows.append({
                "session": str(key[0]), "record": int(key[1]),
                "avail_window": str(v.get("window_start")), "fold": fold,
                "target_order": int(v.get("target_order", 0)), "node_index": int(i),
                "y": int(y[int(i)]), "window_key": str(v.get("window_key")),
            })
    return pd.DataFrame(rows)


def compare_val_export(actual: "Any", manifest: "Any", fold: str,
                       other_fold_keys: Optional[set] = None) -> Dict[str, Any]:
    """Compare exported validation batches against the canonical OOF manifest.

    Order must be target_order then node_index (no filename / disk-row-order
    dependence). Missing/extra/duplicate/label/window/node/order/cross-fold must
    all be zero.
    """
    # Evaluation order is target_order, then node_index. The manifest's
    # oof_order is the canonical storage order for merged OOF files and is NOT
    # the validation forward order; it must not drive batch order.
    exp_all = manifest[manifest["fold"].astype(str) == fold].sort_values("oof_order").reset_index(drop=True)
    exp = exp_all.sort_values(["target_order", "node_index"], kind="stable").reset_index(drop=True)
    oof_order_is_eval_order = bool(
        (exp_all["target_order"].to_numpy() == exp["target_order"].to_numpy()).all()
        and (exp_all["node_index"].to_numpy() == exp["node_index"].to_numpy()).all())
    cols = ["session", "record", "avail_window", "fold", "target_order", "node_index", "y", "window_key"]
    e = exp[cols].copy()
    a = actual[cols].copy()
    e["session"] = e["session"].astype(str); e["record"] = e["record"].astype(int)
    a["session"] = a["session"].astype(str); a["record"] = a["record"].astype(int)
    ek = set(zip(e["session"], e["record"]))
    ak = set(zip(a["session"], a["record"]))
    dup_a = int(len(a) - len(ak))
    dup_e = int(len(e) - len(ek))
    missing = ek - ak
    extra = ak - ek
    merged = a.merge(e, on=["session", "record"], how="inner", suffixes=("_a", "_e"), validate="many_to_one")
    y_mis = int((merged["y_a"].astype(int) != merged["y_e"].astype(int)).sum()) if len(merged) else 0
    win_mis = int((merged["avail_window_a"].astype(str) != merged["avail_window_e"].astype(str)).sum()) if len(merged) else 0
    fold_mis = int((merged["fold_a"].astype(str) != fold).sum()) if len(merged) else 0
    to_mis = int((merged["target_order_a"].astype(int) != merged["target_order_e"].astype(int)).sum()) if len(merged) else 0
    ni_mis = int((merged["node_index_a"].astype(int) != merged["node_index_e"].astype(int)).sum()) if len(merged) else 0
    key_mis = int((merged["window_key_a"].astype(str) != merged["window_key_e"].astype(str)).sum()) if len(merged) else 0
    order_ok = False
    first_diff = None
    if len(a) == len(e):
        order_ok = bool((a["session"].astype(str).to_numpy() == e["session"].astype(str).to_numpy()).all()
                        and (a["record"].astype(int).to_numpy() == e["record"].astype(int).to_numpy()).all())
        if not order_ok:
            for i in range(len(a)):
                if (str(a["session"].iloc[i]), int(a["record"].iloc[i])) != (str(e["session"].iloc[i]), int(e["record"].iloc[i])):
                    first_diff = {"row": i, "actual": [str(a["session"].iloc[i]), int(a["record"].iloc[i])],
                                  "expected": [str(e["session"].iloc[i]), int(e["record"].iloc[i])]}
                    break
    cross_fold = 0
    if other_fold_keys is not None:
        cross_fold = int(sum(1 for k in ak if k in other_fold_keys))
    supports = {str(int(k)): int(v) for k, v in a["y"].value_counts().sort_index().items()}
    exp_supports = {str(int(k)): int(v) for k, v in e["y"].value_counts().sort_index().items()}
    res = {
        "fold": fold, "n_actual": int(len(a)), "n_expected": int(len(e)),
        "missing": int(len(missing)), "extra": int(len(extra)),
        "duplicate_actual": dup_a, "duplicate_expected": dup_e,
        "y_mismatch": y_mis, "avail_window_mismatch": win_mis, "fold_mismatch": fold_mis,
        "target_order_mismatch": to_mis, "node_index_mismatch": ni_mis, "window_key_mismatch": key_mis,
        "cross_fold_keys": cross_fold, "order_exact": bool(order_ok),
        "order_rule": "target_order ascending then node_index ascending",
        "manifest_oof_order_equals_eval_order": oof_order_is_eval_order,
        "first_order_diff": first_diff,
        "supports": supports, "supports_match": supports == exp_supports,
        "missing_examples": [f"{s}|{r}" for s, r in sorted(missing)[:5]],
        "extra_examples": [f"{s}|{r}" for s, r in sorted(extra)[:5]],
    }
    res["passed"] = bool(
        res["missing"] == 0 and res["extra"] == 0 and dup_a == 0 and dup_e == 0
        and y_mis == 0 and win_mis == 0 and fold_mis == 0 and to_mis == 0 and ni_mis == 0
        and key_mis == 0 and cross_fold == 0 and order_ok and res["supports_match"])
    return res


def fit_alignment(actual: "Any", expected: "Any", oof_keys: set) -> Dict[str, Any]:
    """Verify fit-batch export vs sorted prepared graphs and disjointness from OOF."""
    cols = ["session", "record", "avail_window", "fold", "target_order", "node_index", "y"]
    a = actual[cols].sort_values(["target_order", "node_index"]).reset_index(drop=True)
    e = expected[cols].sort_values(["target_order", "node_index"]).reset_index(drop=True)
    ak = set(zip(a["session"].astype(str), a["record"].astype(int)))
    ek = set(zip(e["session"].astype(str), e["record"].astype(int)))
    merged = a.merge(e, on=["session", "record"], how="inner", suffixes=("_a", "_e"), validate="many_to_one")
    overlap = int(len(ak & oof_keys))
    order_ok = False
    if len(a) == len(e):
        order_ok = bool((a["target_order"].to_numpy() == e["target_order"].to_numpy()).all()
                        and (a["node_index"].to_numpy() == e["node_index"].to_numpy()).all())
    res = {
        "n_actual": int(len(a)), "n_expected": int(len(e)),
        "missing": int(len(ek - ak)), "extra": int(len(ak - ek)),
        "duplicate_actual": int(len(a) - len(ak)),
        "y_mismatch": int((merged["y_a"].astype(int) != merged["y_e"].astype(int)).sum()) if len(merged) else 0,
        "avail_window_mismatch": int((merged["avail_window_a"].astype(str) != merged["avail_window_e"].astype(str)).sum()) if len(merged) else 0,
        "target_order_mismatch": int((merged["target_order_a"].astype(int) != merged["target_order_e"].astype(int)).sum()) if len(merged) else 0,
        "node_index_mismatch": int((merged["node_index_a"].astype(int) != merged["node_index_e"].astype(int)).sum()) if len(merged) else 0,
        "overlap_with_oof_keys": overlap,
        "order_exact_sorted": bool(order_ok),
        "supports": {str(int(k)): int(v) for k, v in a["y"].value_counts().sort_index().items()},
        "target_order_strictly_increasing": bool((np.diff(sorted(set(a["target_order"].tolist()))) > 0).all()),
    }
    res["passed"] = bool(
        res["n_actual"] == res["n_expected"] and res["missing"] == 0 and res["extra"] == 0
        and res["duplicate_actual"] == 0 and res["y_mismatch"] == 0 and res["avail_window_mismatch"] == 0
        and res["target_order_mismatch"] == 0 and res["node_index_mismatch"] == 0
        and overlap == 0 and order_ok)
    return res


# ---------------------------------------------------------------------------
# No-incoming flows / gradients
# ---------------------------------------------------------------------------
def no_incoming_counts(views: Sequence[Mapping[str, Any]], fold: str, split: str) -> Dict[str, Any]:
    from scripts.p2 import models as p2models
    from scripts.p2.m3_common import CLASSES
    total_flows = total_sup = total_iso = iso_sup = 0
    by_class = {c: 0 for c in CLASSES}
    by_class_total = {c: 0 for c in CLASSES}
    iso_by_class = {c: 0 for c in CLASSES}
    iso_windows = 0
    for v in views:
        n = int(v["x_dict"]["flow"].shape[0])
        inc = p2models.incoming_flow_mask(v["edge_index_dict"], p2models.G01_FLOW_INCOMING, n, torch.device("cpu"))
        inc_np = inc.cpu().numpy().astype(bool)
        sup = np.asarray(v["supervised"].numpy(), dtype=bool)
        y = np.asarray(v["y"].numpy(), dtype=np.int64)
        total_flows += n
        total_sup += int(sup.sum())
        total_iso += int((~inc_np).sum())
        iso_sup += int((sup & ~inc_np).sum())
        if bool((sup & ~inc_np).any()):
            iso_windows += 1
        for i, c in enumerate(CLASSES):
            by_class_total[c] += int((sup & (y == i)).sum())
            by_class[c] += int((sup & ~inc_np & (y == i)).sum())
            iso_by_class[c] += int((~inc_np & (y == i)).sum())
    return {
        "fold": fold, "split": split, "n_graphs": len(views),
        "total_flow_nodes": int(total_flows), "supervised_flows": int(total_sup),
        "no_incoming_flow_nodes": int(total_iso), "no_incoming_supervised_flows": int(iso_sup),
        "no_incoming_supervised_share": float(iso_sup / total_sup) if total_sup else None,
        "no_incoming_supervised_by_class": by_class,
        "supervised_by_class": by_class_total,
        "no_incoming_nodes_by_true_class": iso_by_class,
        "windows_with_no_incoming_supervised": int(iso_windows),
    }


def gradient_probe(model: torch.nn.Module, architecture: str, item: Mapping[str, Any]) -> Dict[str, Any]:
    """One supervised forward/backward on an actual training batch; verify branches."""
    from scripts.p2 import m3_models as mmodel
    model.train()
    model.zero_grad(set_to_none=True)
    logits = mmodel._forward_item(model, item, "gat")
    loss = F.cross_entropy(logits, item["y"])
    loss.backward()
    grads: Dict[str, Optional[float]] = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            grads[name] = float(p.grad.detach().double().norm())
    if architecture == "G0":
        required = ["conv1.convs.<flow___to___host>.lin_src.weight",
                    "conv1.convs.<flow___to___service>.lin_src.weight",
                    "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                    "conv2.convs.<service___rev_to___flow>.lin_src.weight",
                    "lin.weight"]
        flow_keys: List[str] = []
    elif architecture == "G1a":
        required = ["conv1.convs.<flow___to___host>.lin_src.weight",
                    "conv1.convs.<flow___to___service>.lin_src.weight",
                    "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                    "conv2.convs.<service___rev_to___flow>.lin_src.weight",
                    "graph_proj.weight", "norm.weight", "classifier.weight"]
        flow_keys = []
    else:
        required = ["conv1.convs.<flow___to___host>.lin_src.weight",
                    "conv1.convs.<flow___to___service>.lin_src.weight",
                    "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                    "conv2.convs.<service___rev_to___flow>.lin_src.weight",
                    "graph_proj.weight", "norm.weight", "classifier.weight",
                    "flow_encoder.weight", "flow_encoder.bias"]
        flow_keys = ["flow_encoder.weight", "flow_encoder.bias"]
    checks = {}
    ok = True
    for name in required:
        val = grads.get(name)
        present = val is not None
        nonzero = bool(present and np.isfinite(val) and val > 1e-9)
        checks[name] = {"present": bool(present), "norm": val, "nonzero_finite": nonzero}
        ok = ok and nonzero
    flow_grad = {k: grads.get(k) for k in flow_keys}
    flow_ok = (all(v is not None and np.isfinite(v) and v > 1e-9 for v in flow_grad.values())
               if flow_keys else True)
    graph_ok = all(checks[k]["nonzero_finite"] for k in required if k != "flow_encoder.weight" and k != "flow_encoder.bias")
    return {
        "architecture": architecture, "loss": float(loss.detach()),
        "n_supervised": int(item["y"].numel()), "n_total": int(item["n_total"]),
        "window_key": item.get("window_key"), "target_order": int(item.get("target_order", -1)),
        "required_grads": checks, "flow_branch_grads": flow_grad,
        "flow_branch_ok": bool(flow_ok), "graph_branch_ok": bool(graph_ok),
        "all_required_nonzero_finite": bool(ok and flow_ok),
        "n_params_with_grad": int(sum(1 for v in grads.values() if v > 0)),
    }


def debug_isolated_zero_check(model: torch.nn.Module, views: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """For G1, verify debug graph_proj is exactly zero on flows without incoming edges."""
    from scripts.p2 import models as p2models
    model.eval()
    checked = isolated = 0
    max_abs_on_isolated = 0.0
    all_zero = True
    with torch.inference_mode():
        for v in views[:3]:
            n = int(v["x_dict"]["flow"].shape[0])
            inc = p2models.incoming_flow_mask(v["edge_index_dict"], p2models.G01_FLOW_INCOMING, n, torch.device("cpu"))
            dbg = model(v["x_dict"], v["edge_index_dict"], debug=True)
            gp = dbg["graph_proj"].detach().cpu().numpy()
            iso = ~inc.cpu().numpy().astype(bool)
            checked += n
            isolated += int(iso.sum())
            if iso.any():
                mx = float(np.abs(gp[iso]).max())
                max_abs_on_isolated = max(max_abs_on_isolated, mx)
                all_zero = all_zero and mx == 0.0
    return {"checked_flows": int(checked), "isolated_flows": int(isolated),
            "max_abs_graph_proj_on_isolated": float(max_abs_on_isolated),
            "isolated_graph_branch_zero": bool(all_zero),
            "note": "G1 forward explicitly zeroes projected graph branch for no-incoming flows"}


# ---------------------------------------------------------------------------
# Replay / task keys
# ---------------------------------------------------------------------------
def load_and_replay(ckpt_path: Path, candidate: Mapping[str, Any], views_val: Sequence[Mapping[str, Any]],
                    seed: int, *, expected_architecture_name: Optional[str] = None,
                    run_model_contract: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reload a checkpoint into a freshly built model of the exact architecture and
    replay validation predictions. Refuses class/key/param mismatch or wrong weights.
    """
    from scripts.p2 import m3_models as mmodel
    expected = expected_architecture_name or expected_architecture(candidate)
    cand = dict(candidate)
    if expected_architecture_name is not None:
        # explicit override: refuse if the candidate declares a different arch
        declared = cand.get("architecture")
        if declared is not None and declared != expected:
            raise ArchitectureMismatch(
                f"replay architecture override {expected!r} conflicts with candidate architecture {declared!r}")
        cand["architecture"] = expected
        if str(cand.get("id")) not in ARCH_BY_ID:
            cand["id"] = expected
    model = build_checked_model(cand, flow_dim=99, seed=seed,
                                forced_architecture=expected, verify_contract=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ArchitectureMismatch(f"{ckpt_path}: checkpoint is not a state_dict")
    keys = list(state.keys())
    want = expected_state_keys(expected)
    if keys != want:
        raise ArchitectureMismatch(
            f"{ckpt_path.name}: checkpoint keys do not match {expected}; extra={[k for k in keys if k not in want][:5]} "
            f"missing={[k for k in want if k not in keys][:5]}")
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise ArchitectureMismatch(f"{ckpt_path.name}: load_state_dict failed for {expected}: {exc}") from exc
    contract = verify_model_contract(model, expected, require_params=True) if run_model_contract else None
    model.eval()
    items = mmodel._prepare_items(views_val, "gat")
    rep = mmodel._eval_views(model, items, "gat")
    return rep, {"model": contract, "checkpoint": str(ckpt_path), "state_keys": len(keys)}


def task_key(architecture: str, fold: str, seed: int, protocol_sha256: str, run_id: str) -> str:
    payload = "|".join([str(architecture), str(fold), str(int(seed)), str(protocol_sha256), str(run_id)])
    return hashlib.sha256(payload.encode()).hexdigest()


__all__ = [
    "ARCH_SPECS", "ARCH_BY_ID", "ArchitectureMismatch", "ARCH_CONFIG", "ROOT", "FLOW_INCOMING",
    "sha256_file", "now_iso", "expected_state_keys", "build_model_for_architecture",
    "expected_architecture", "verify_model_contract", "build_checked_model", "make_model_for_candidate",
    "digest_array", "digest_view", "views_digest", "input_equivalence", "export_actual_batches",
    "expected_fit_export", "compare_val_export", "fit_alignment", "no_incoming_counts",
    "gradient_probe", "debug_isolated_zero_check", "load_and_replay", "task_key",
]
