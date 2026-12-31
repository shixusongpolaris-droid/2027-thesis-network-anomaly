#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 M3 common constants, candidate registry, hashing and GO-gate helpers.

Read-only w.r.t. strict v1/v2 code. M3 writes only configs/p2/m3_*,
scripts/p2/m3_*, tests/p2/test_m3_* and results/p2/m3_*.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "configs/p2/m3_protocol.yaml"
FOLDS_PATH = ROOT / "configs/p2/m3_folds.csv"
ARCH_CONFIG = "configs/p2/architecture.yaml"
STRICT_V2_CONFIG = "configs/p2/features_strict_v2.yaml"
M1_CV_BATCHES = "results/p2/m1_public_20261230_1035/cv_folds_batch.csv"

CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
SEEDS = [42, 2027, 3407]
FOLDS = ["fold_a", "fold_b"]
SESSION_ORDER = ["Tue", "Wed", "ThuAM", "FriPortScan", "FriDDoS"]
FOLD_VAL_BATCHES = {
    "fold_a": ["cb01", "cb03", "cb05", "cb07", "cb09", "cb11"],
    "fold_b": ["cb02", "cb04", "cb06", "cb08", "cb10", "cb12"],
}
FOLD_TRAIN_BATCHES = {
    "fold_a": ["cb02", "cb04", "cb06", "cb08", "cb10", "cb12"],
    "fold_b": ["cb01", "cb03", "cb05", "cb07", "cb09", "cb11"],
}
ALL_BATCHES = ["cb%02d" % i for i in range(1, 13)]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def write_json(path: Any, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, Path):
        return str(obj)
    return obj


def relpath(path: Any) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def load_protocol(path: Any = PROTOCOL_PATH) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def protocol_sha256(path: Any = PROTOCOL_PATH) -> str:
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Candidate registry: one factor at a time relative to parent C0-GAT.
# Normalized factor fields used for the one-factor check:
#   model, input, loss, selector, training_order, service_view
# ---------------------------------------------------------------------------
CANDIDATES: List[Dict[str, Any]] = [
    dict(id="C0-GAT", family="C0", parent=None, model="gat", input="full99", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="original temporal GAT G0 on strict v2, 99-dim input, baseline service attrs/edges, fixed order, plain CE, pooled val selector"),
    dict(id="C0-XGB99", family="C0", parent=None, model="xgb", input="full99", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="XGBoost strong tabular baseline, 99-dim standardized input, original-compatible XGB recipe"),
    dict(id="C0-MLP99", family="C0", parent=None, model="mlp", input="full99", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="FlowMLP strong flow-only neural baseline, 99-dim input, original recipe"),
    dict(id="C0-GAT76", family="C0", parent=None, model="gat", input="full76", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="no-history graph baseline: G0 with flow_dim=76 (flow76 only), same graph/recipe"),
    dict(id="C0-MLP76", family="C0", parent=None, model="mlp", input="full76", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="no-history flow-only baseline: FlowMLP in_dim=76, same recipe"),
    dict(id="C1-shuffle", family="C1", parent="C0-GAT", model="gat", input="full99", loss="ce",
         selector="pooled", training_order="shuffle", service_view="baseline",
         description="per-epoch deterministic training graph shuffle vs fixed order; history remains time-ordered"),
    dict(id="C2-activity-equal", family="C2", parent="C0-GAT", model="gat", input="full99", loss="activity_equal",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="within-graph activity-internal mean CE first, then mean over activities present"),
    dict(id="C2-class-weight", family="C2", parent="C0-GAT", model="gat", input="full99", loss="class_weight",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="balanced class weights N_train/(5*n_c) on training fold, PyTorch weighted CE mean per graph"),
    dict(id="C3-grouped-val-selector", family="C3", parent="C0-GAT", model="gat", input="full99", loss="ce",
         selector="grouped", training_order="fixed", service_view="baseline",
         description="grouped validation selector: mean over validation capture batches of fixed5 Macro-F1; grouped early stopping"),
    dict(id="C4-hide-port", family="C4", parent="C0-GAT", model="gat", input="full99", loss="ce",
         selector="pooled", training_order="fixed", service_view="hide_port",
         description="service standardized port column set to 0; protocol/degree/service keys/edges/history unchanged"),
    dict(id="C4-zero-service-attrs", family="C4", parent="C0-GAT", model="gat", input="full99", loss="ce",
         selector="pooled", training_order="fixed", service_view="zero_attrs",
         description="all standardized service attrs set to 0; service keys/edges/history unchanged"),
    dict(id="C4-service-bucket", family="C4", parent="C0-GAT", model="gat", input="full99", loss="ce",
         selector="pooled", training_order="fixed", service_view="bucket",
         description="rebuild service keys/attrs into port buckets (bucket edges); bucket stats refit on fold train; history unchanged"),
    dict(id="C5-no-service-history", family="C5", parent="C0-GAT", model="gat", input="no_service_history84", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="remove service-keyed history columns ss+ds; keep sd+sh; flow dim 84; graph unchanged"),
    dict(id="C5-host-only", family="C5", parent="C0-GAT", model="gat", input="host_only78", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="history restricted to source-host sh columns; flow dim 78; graph unchanged"),
    dict(id="C5-host-addback", family="C5", parent="C0-GAT", model="gat", input="host_addback86", loss="ce",
         selector="pooled", training_order="fixed", service_view="baseline",
         description="host-only history + 8 causal source-host behavior features; flow dim 86; train-fold fit only"),
]
CANDIDATE_BY_ID = {c["id"]: c for c in CANDIDATES}
FACTOR_FIELDS = ["model", "input", "loss", "selector", "training_order", "service_view"]
INPUT_DIM = {
    "full99": 99,
    "full76": 76,
    "no_service_history84": 84,
    "host_only78": 78,
    "host_addback86": 86,
}


def validate_candidate_matrix(candidates: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    cands = candidates if candidates is not None else CANDIDATES
    by_id = {c["id"]: c for c in cands}
    problems: List[str] = []
    if len(by_id) != len(cands):
        problems.append("duplicate candidate ids")
    for c in cands:
        if c["parent"] is not None:
            if c["parent"] not in by_id:
                problems.append(f"{c['id']}: unknown parent {c['parent']}")
                continue
            p = by_id[c["parent"]]
            changed = [f for f in FACTOR_FIELDS if c[f] != p[f]]
            if len(changed) != 1:
                problems.append(f"{c['id']}: expected exactly one changed factor vs {c['parent']}, got {changed}")
    if "C0-GAT" not in by_id:
        problems.append("missing C0-GAT parent")
    if len(cands) != 15:
        problems.append(f"expected 15 candidates, got {len(cands)}")
    if not problems:
        # every family C1-C5 present and parented to C0-GAT
        for fam in ("C1", "C2", "C3", "C4", "C5"):
            fams = [c for c in cands if c["family"] == fam]
            if not fams:
                problems.append(f"missing family {fam}")
            if any(c["parent"] != "C0-GAT" for c in fams):
                problems.append(f"family {fam} not parented to C0-GAT")
    return {"ok": not problems, "problems": problems, "n_candidates": len(cands),
            "n_runs": len(cands) * len(FOLDS) * len(SEEDS)}


def go_gate(protocol: Optional[Mapping[str, Any]] = None, *, go_flag: bool = False,
            freeze_manifest: Optional[Mapping[str, Any]] = None,
            require_frozen: bool = True) -> Dict[str, Any]:
    """Check whether formal M3 training is authorized.

    Formal training requires: explicit GO flag/env, protocol status frozen, and a
    frozen strict v2 freeze block (script/config hashes + canonical run + review PASS).
    """
    proto = dict(protocol) if protocol is not None else load_protocol()
    env_go = os.environ.get("M3_GO", "").strip() in ("1", "true", "TRUE", "yes", "YES")
    go = bool(go_flag or env_go)
    reasons: List[str] = []
    if not go:
        reasons.append("no explicit GO (--go or M3_GO=1)")
    if require_frozen:
        if str(proto.get("status", "")) not in ("frozen_for_M3_training", "frozen"):
            reasons.append(f"protocol status is not frozen_for_M3_training: {proto.get('status')}")
        frz = proto.get("strict_v2_freeze") or {}
        if str(frz.get("status", "")) != "frozen":
            reasons.append("strict_v2_freeze.status is not frozen")
        for key in ("script_sha256", "config_sha256", "canonical_run", "fold_cache_run", "independent_review"):
            if not frz.get(key):
                reasons.append(f"strict_v2_freeze.{key} missing")
    if freeze_manifest is not None:
        frz = proto.get("strict_v2_freeze") or {}
        for key in ("script_sha256", "config_sha256"):
            want = frz.get(key)
            got = freeze_manifest.get(key)
            if want and got and want != got:
                reasons.append(f"freeze hash mismatch for {key}: protocol {want} != manifest {got}")
        if str(frz.get("canonical_run", "")) and freeze_manifest.get("canonical_run") and \
                str(frz.get("canonical_run")) != str(freeze_manifest.get("canonical_run")):
            reasons.append("canonical_run mismatch between protocol and freeze manifest")
    return {"go": go, "allowed": not reasons, "reasons": reasons}


def prepare_gate(protocol: Optional[Mapping[str, Any]] = None,
                 freeze_manifest: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Gate for non-training M3 cache preparation from the frozen v2 fold cache.

    Allowed while protocol status is ready_for_GO_pending_audit (or frozen) once
    the frozen v2 code/config/canonical/fold-cache references are recorded.
    Independent review and lead GO are NOT required for preparation (no model
    training, no candidate outcome); formal training still uses go_gate().
    """
    proto = dict(protocol) if protocol is not None else load_protocol()
    reasons: List[str] = []
    if str(proto.get("status", "")) not in ("ready_for_GO_pending_audit", "frozen_for_M3_training", "frozen"):
        reasons.append(f"protocol status not ready_for_GO_pending_audit/frozen: {proto.get('status')}")
    frz = proto.get("strict_v2_freeze") or {}
    if str(frz.get("status", "")) not in ("frozen_code_and_caches_pending_audit", "frozen"):
        reasons.append(f"strict_v2_freeze.status not frozen_code_and_caches_pending_audit/frozen: {frz.get('status')}")
    for key in ("script_sha256", "config_sha256", "canonical_run", "fold_cache_run"):
        if not frz.get(key):
            reasons.append(f"strict_v2_freeze.{key} missing")
    if freeze_manifest is not None:
        code = freeze_manifest.get("code_sha256", {}) if isinstance(freeze_manifest, Mapping) else {}
        if frz.get("script_sha256") and code.get("scripts/p2/strict_v2.py") and \
                frz["script_sha256"] != code["scripts/p2/strict_v2.py"]:
            reasons.append("strict_v2.py hash mismatch between protocol and fold-cache manifest")
        if frz.get("config_sha256") and code.get("configs/p2/features_strict_v2.yaml") and \
                frz["config_sha256"] != code["configs/p2/features_strict_v2.yaml"]:
            reasons.append("features_strict_v2.yaml hash mismatch between protocol and fold-cache manifest")
        if frz.get("fold_cache_script_sha256") and code.get("scripts/p2/strict_v2_fold_cache.py") and \
                frz["fold_cache_script_sha256"] != code["scripts/p2/strict_v2_fold_cache.py"]:
            reasons.append("strict_v2_fold_cache.py hash mismatch between protocol and fold-cache manifest")
    return {"allowed": not reasons, "reasons": reasons, "prepare_only": True}


__all__ = [
    "ROOT", "PROTOCOL_PATH", "FOLDS_PATH", "ARCH_CONFIG", "STRICT_V2_CONFIG", "M1_CV_BATCHES",
    "CLASSES", "CLASS_TO_ID", "SEEDS", "FOLDS", "SESSION_ORDER", "FOLD_VAL_BATCHES",
    "FOLD_TRAIN_BATCHES", "ALL_BATCHES", "CANDIDATES", "CANDIDATE_BY_ID", "FACTOR_FIELDS",
    "INPUT_DIM", "now_iso", "sha256_file", "sha256_bytes", "sha256_json", "write_json",
    "relpath", "load_protocol", "protocol_sha256", "validate_candidate_matrix", "go_gate", "prepare_gate",
]
