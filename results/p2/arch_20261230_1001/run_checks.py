# -*- coding: utf-8 -*-
"""First-round P2 architecture checks for arch_20261230_1001.

Reads only existing repo artifacts; writes only under --out (default: this
directory).  No training, no writes to P0/P1 data/results/services, no git
operations.  Heavy old-graph comparison is deferred until after the 20-minute
P1 live short test ends (10:10 local) and after it is no longer running.

Typical use (from repository root):

    .venv/bin/python -B results/p2/arch_20261230_1001/run_checks.py \
        --out results/p2/arch_20261230_1001 --real-graphs

For a fresh reproduction into a new directory (refuses existing non-empty
outputs):

    .venv/bin/python -B results/p2/arch_20261230_1001/run_checks.py \
        --out results/p2/arch_<new_run_id> --real-graphs

Outputs: summary.json, parameter_shapes.json, test_output.txt,
g0_compat_real_windows.json (with --real-graphs).  manifest.json and report.md
are produced separately (see results dir).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT, ROOT / "scripts" / "p2", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402

import models as p2m  # noqa: E402
import synthetic_graph as sg  # noqa: E402

TZ = datetime.timezone(datetime.timedelta(hours=8))
ALL_VARIANTS = ["G0", "G1a", "G1", "G1_no_graph", "G2a", "G2b"]
SMALL_FLOW_N = 256


def now_iso() -> str:
    return datetime.datetime.now(TZ).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_model(variant: str, *, dataset: str = "public_5class", flow_dim: int = 99, seed: int = 0, config=None):
    torch.manual_seed(seed)
    meta = sg.make_metadata(variant, dataset=dataset, flow_dim=flow_dim)
    return p2m.build_model(CONFIG if config is None else config, meta)


def mode_of(variant: str) -> str:
    return "roles" if variant.startswith("G2") else "legacy"


def small_flows(n: int = SMALL_FLOW_N):
    """Deterministic tiny multi-neighbour window (24 hosts, 5 services)."""
    rng = np.random.RandomState(20261230)
    hosts = [f"H{i:02d}" for i in range(24)]
    ports = [22, 53, 80, 443, 8080]
    protos = {22: 6, 53: 17, 80: 6, 443: 6, 8080: 6}
    rows = []
    for _ in range(n):
        port = ports[int(rng.randint(len(ports)))]
        rows.append(
            {
                "src": hosts[int(rng.randint(len(hosts)))],
                "dst": hosts[int(rng.randint(len(hosts)))],
                "port": port,
                "proto": protos[port],
            }
        )
    return rows


def rss_bytes() -> int:
    val = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports KiB.
    return val if sys.platform == "darwin" else val * 1024


CONFIG = p2m.load_architecture_config()
TOL_G0 = CONFIG["pre_registered_tolerances"]["g0_vs_old"]
TOL_INV = CONFIG["pre_registered_tolerances"]["node_permutation_and_batch_split"]


# ---------------------------------------------------------------------------
# 1. Environment and hashes
# ---------------------------------------------------------------------------
def environment_info() -> dict:
    env = {
        "checked_at": now_iso(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",
        "torch_num_threads": int(torch.get_num_threads()),
        "numpy": np.__version__,
        "argv": sys.argv,
        "pid": os.getpid(),
    }
    for mod_name in ("torch_geometric", "pandas", "sklearn", "yaml"):
        try:
            mod = __import__(mod_name)
            env[mod_name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover
            env[mod_name] = f"import_error: {exc}"
    try:
        env["git_head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        env["git_head"] = None
    return env


HASH_FILES = [
    "scripts/p2/models.py",
    "scripts/p2/synthetic_graph.py",
    "scripts/p2/graph.py",
    "configs/p2/architecture.yaml",
    "configs/p2/protocol.yaml",
    "configs/p2/features.yaml",
    "tests/p2/test_models.py",
    "docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md",
    "datasets/CICIDS2017_clean/label_mapping.csv",
    "scripts/_activity_repair_lib.py",
    "results/activity_clock/activity/temporal_42.pt",
    "results/activity_clock/activity/temporal_2027.pt",
    "results/activity_clock/activity/temporal_3407.pt",
    "results/activity_clock/activity/graphs.pt",
    "results/activity_clock/activity/fit_scope.json",
]


def hashes() -> dict:
    out = {}
    for rel in HASH_FILES:
        p = ROOT / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    for p in sorted((HERE / "snapshots").glob("*")):
        out[f"results/p2/{HERE.name}/snapshots/{p.name}"] = sha256_file(p)
    for name in ("preregistration.json", "preregistration_source.json"):
        p = HERE / name
        if p.is_file():
            out[f"results/p2/{HERE.name}/{name}"] = sha256_file(p)
    return out


# ---------------------------------------------------------------------------
# 2. Model summaries / parameter counts
# ---------------------------------------------------------------------------
def model_summaries() -> tuple[dict, dict]:
    grid = [("public_5class", 99), ("vm_4class", 99), ("public_5class", 76)]
    g_public = sg.multi_neighbor_graph(flow_dim=99)
    summary = {}
    shapes = {}
    for dataset, flow_dim in grid:
        g = g_public if flow_dim == 99 else sg.multi_neighbor_graph(flow_dim=flow_dim)
        summary.setdefault(dataset, {})[str(flow_dim)] = {}
        for v in ALL_VARIANTS:
            m = make_model(v, dataset=dataset, flow_dim=flow_dim, seed=0)
            m.eval()
            with torch.no_grad():
                out = m(g.x_dict, g.edges(mode_of(v)))  # initialise lazy G0 params
            rep = p2m.unique_parameter_report(m)
            opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=1e-4)
            opt_check = p2m.check_optimizer_no_duplicate_parameters(m, opt)
            rows = p2m.parameter_table(m)
            entry = {
                "architecture": v,
                "dataset": dataset,
                "flow_dim": flow_dim,
                "num_classes": int(m.num_classes),
                "class_names": list(m.class_names),
                "logits_shape_on_multi_graph": list(out.shape),
                "unique_trainable_parameters": rep["unique_trainable_parameters"],
                "n_named_parameter_tensors": rep["n_named_parameter_tensors"],
                "n_unique_parameter_tensors": rep["n_unique_parameter_tensors"],
                "sum_named_numel": rep["sum_named_numel"],
                "alias_groups": rep["alias_groups"],
                "parameter_storage_bytes_fp32": rep["parameter_storage_bytes_fp32"],
                "adam_state_bytes_fp32": rep["adam_state_bytes_fp32"],
                "parameter_plus_adam_bytes_fp32": rep["parameter_plus_adam_bytes_fp32"],
                "optimizer_check": opt_check,
                "state_dict_n_keys": len(m.state_dict()),
                "state_dict_keys_sha256": hashlib.sha256(
                    "\n".join(sorted(m.state_dict().keys())).encode()
                ).hexdigest(),
            }
            summary[dataset][str(flow_dim)][v] = entry
            if dataset == "public_5class" and flow_dim == 99:
                shapes[v] = rows
    return summary, shapes


# ---------------------------------------------------------------------------
# 3. Micro graph, forward, relation norms, G2 branches
# ---------------------------------------------------------------------------
def micro_checks() -> dict:
    g = sg.micro_graph(seed=0)
    out = {
        "nodes": {"flows": g.n_flows, "hosts": g.n_hosts, "services": g.n_services},
        "hosts": g.hosts,
        "services": g.services,
        "src_idx": g.src_idx.tolist(),
        "dst_idx": g.dst_idx.tolist(),
        "svc_idx": g.svc_idx.tolist(),
        "edge_counts": sg.edge_counts(g),
        "edges": {
            mode: {"|".join(k): v.tolist() for k, v in g.edges(mode).items()}
            for mode in ("legacy", "roles")
        },
        "A_to_A_roles": {
            "src": g.edge_roles[("flow", "to_src_host", "host")][:, g.edge_roles[("flow", "to_src_host", "host")][0] == 2].tolist(),
            "dst": g.edge_roles[("flow", "to_dst_host", "host")][:, g.edge_roles[("flow", "to_dst_host", "host")][0] == 2].tolist(),
            "legacy_host_edges_for_flow_2": g.edge_legacy[("flow", "to", "host")][:, g.edge_legacy[("flow", "to", "host")][0] == 2].tolist(),
        },
        "forward": {},
        "g2_relation_norms": {},
    }
    for v in ALL_VARIANTS:
        m = make_model(v, seed=0)
        m.eval()
        with torch.no_grad():
            _ = m(g.x_dict, g.edges(mode_of(v)))
            dbg = m(g.x_dict, g.edges(mode_of(v)), debug=True)
        entry = {
            "logits_shape": list(dbg["logits"].shape),
            "logits_finite": bool(torch.isfinite(dbg["logits"]).all()),
            "branch_norms": {},
        }
        for key in ("h_graph", "h_flow", "graph_proj", "fused", "normalized"):
            if key in dbg:
                entry["branch_norms"][key] = {
                    "mean_l2_over_nodes": round(float(dbg[key].norm(dim=1).mean()), 6),
                    "total_l2": round(float(dbg[key].norm()), 6),
                }
        out["forward"][v] = entry
        if v.startswith("G2"):
            rel = dbg["relation_outputs"]
            for layer in ("layer1", "layer2"):
                out["g2_relation_norms"].setdefault(v, {}).setdefault(layer, {})
                for k, tensor in rel[layer].items():
                    name = "|".join(k)
                    norms = tensor.norm(dim=1)
                    out["g2_relation_norms"][v][layer][name] = {
                        "target": k[2],
                        "n_targets": int(tensor.shape[0]),
                        "n_edges": int(g.edge_roles[k].shape[1]),
                        "output_width": int(tensor.shape[1]),
                        "targets_with_edges": sorted(int(x) for x in g.edge_roles[k][1].tolist()),
                        "mean_l2_over_targets": round(float(norms.mean()), 6) if norms.numel() else 0.0,
                        "max_l2": round(float(norms.max()), 6) if norms.numel() else 0.0,
                    }
    return out


# ---------------------------------------------------------------------------
# 4. Invariance and gradient checks
# ---------------------------------------------------------------------------
def invariance_checks() -> dict:
    g = sg.multi_neighbor_graph(seed=31)
    g2 = sg.second_window_graph(seed=34)
    merged, sizes = sg.merge_graphs(g, g2)
    rng = np.random.RandomState(123)
    perms = {
        "random": (rng.permutation(g.n_flows), rng.permutation(g.n_hosts), rng.permutation(g.n_services)),
        "reversed": (
            np.arange(g.n_flows)[::-1].copy(),
            np.arange(g.n_hosts)[::-1].copy(),
            np.arange(g.n_services)[::-1].copy(),
        ),
    }
    inv_flow = {}
    g_perm = {}
    for name, (fp, hp, sp) in perms.items():
        inv = np.empty_like(fp)
        inv[fp] = np.arange(len(fp))
        inv_flow[name] = torch.as_tensor(inv)
        g_perm[name] = sg.permute_nodes(g, fp, hp, sp)
    out = {"tolerance": TOL_INV, "variants": {}}
    for v in ALL_VARIANTS:
        m = make_model(v, seed=32)
        m.eval()
        with torch.no_grad():
            _ = m(g.x_dict, g.edges(mode_of(v)))
            base = m(g.x_dict, g.edges(mode_of(v)))
            entry = {"permutation": {}, "batch_split": {}}
            for name in perms:
                perm = m(g_perm[name].x_dict, g_perm[name].edges(mode_of(v)))
                back = perm[inv_flow[name]]
                max_abs = float((base - back).abs().max())
                entry["permutation"][name] = {
                    "max_abs_error": max_abs,
                    "allclose": bool(torch.allclose(base, back, atol=TOL_INV["atol"], rtol=TOL_INV["rtol"])),
                }
            alone1 = m(g.x_dict, g.edges(mode_of(v)))
            alone2 = m(g2.x_dict, g2.edges(mode_of(v)))
            both = m(merged.x_dict, merged.edges(mode_of(v)))
            s1, s2 = both[: sizes[0]], both[sizes[0] :]
            e1 = float((alone1 - s1).abs().max())
            e2 = float((alone2 - s2).abs().max())
            entry["batch_split"] = {
                "sizes": sizes,
                "max_abs_error_window1": e1,
                "max_abs_error_window2": e2,
                "allclose_w1": bool(torch.allclose(alone1, s1, atol=TOL_INV["atol"], rtol=TOL_INV["rtol"])),
                "allclose_w2": bool(torch.allclose(alone2, s2, atol=TOL_INV["atol"], rtol=TOL_INV["rtol"])),
            }
        out["variants"][v] = entry
    return out


def gradient_checks() -> dict:
    g = sg.multi_neighbor_graph(seed=41)
    labels = sg.deterministic_labels(g.n_flows)
    out = {"tolerance": {"nonzero_min_norm": 1e-9, "dead_max_norm": 1e-12}, "variants": {}}
    for v in ALL_VARIANTS:
        m = make_model(v, seed=42)
        m.train()
        m.zero_grad(set_to_none=True)
        logits = m(g.x_dict, g.edges(mode_of(v)))
        loss = p2m.cross_entropy_loss(logits, labels)
        loss.backward()
        named = dict(m.named_parameters())
        entry = {"loss": float(loss.detach()), "incoming_mask_all": None}
        if v not in ("G0", "G1a"):
            with torch.no_grad():
                m.eval()
                dbg = m(g.x_dict, g.edges(mode_of(v)), debug=True)
                entry["incoming_mask_all"] = bool(dbg["incoming_mask"].all())
                m.train()
        if v in ("G1", "G1_no_graph", "G2a", "G2b"):
            entry["flow_encoder_weight_grad_norm"] = float(named["flow_encoder.weight"].grad.norm())
        if v == "G0":
            graph_names = [
                "conv1.convs.<flow___to___host>.lin_src.weight",
                "conv1.convs.<flow___to___service>.lin_src.weight",
                "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                "conv2.convs.<service___rev_to___flow>.lin_src.weight",
            ]
        elif v == "G1a":
            graph_names = [
                "conv1.convs.<flow___to___host>.lin_src.weight",
                "conv1.convs.<flow___to___service>.lin_src.weight",
                "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                "conv2.convs.<service___rev_to___flow>.lin_src.weight",
            ]
        elif v == "G1":
            graph_names = [
                "conv1.convs.<flow___to___host>.lin_src.weight",
                "conv1.convs.<flow___to___service>.lin_src.weight",
                "conv2.convs.<host___rev_to___flow>.lin_src.weight",
                "conv2.convs.<service___rev_to___flow>.lin_src.weight",
            ]
        elif v == "G1_no_graph":
            graph_names = [
                "conv1.convs.<flow___to___host>.lin_src.weight",
                "conv2.convs.<host___rev_to___flow>.lin_src.weight",
            ]
        elif v == "G2a":
            graph_names = [
                "conv1.host_forward.lin_src.weight",
                "conv1.host_forward.lin_dst.weight",
                "conv1.service_forward.lin_src.weight",
                "conv2.host_reverse.lin_src.weight",
                "conv2.service_reverse.lin_src.weight",
            ]
        else:
            graph_names = [
                "conv1.host_forward_src.lin_src.weight",
                "conv1.host_forward_dst.lin_src.weight",
                "conv1.service_forward.lin_src.weight",
                "conv2.host_reverse_src.lin_src.weight",
                "conv2.host_reverse_dst.lin_src.weight",
                "conv2.service_reverse.lin_src.weight",
            ]
        entry["graph_path_weight_grad_norms"] = {
            n: (None if named[n].grad is None else float(named[n].grad.norm())) for n in graph_names
        }
        if v == "G0":
            entry["head_weight_grad_norm"] = float(named["lin.weight"].grad.norm())
        else:
            entry["head_weight_grad_norm"] = float(named["classifier.weight"].grad.norm())
            entry["graph_proj_weight_grad_norm"] = (
                None if named["graph_proj.weight"].grad is None else float(named["graph_proj.weight"].grad.norm())
            )
        if v == "G2a":
            dead_prefixes = ("conv1.host_reverse.", "conv1.service_reverse.", "conv2.host_forward.", "conv2.service_forward.")
            dead = {}
            for prefix in dead_prefixes:
                for n, p in named.items():
                    if n.startswith(prefix):
                        dead[n] = None if p.grad is None else float(p.grad.norm())
            entry["dead_param_grad_norms"] = dead
            entry["observation"] = (
                "G2 split: each flow has one incoming edge per role/service relation, so softmax over "
                "that target is constant 1; layer1 reverse outputs feed only layer2 attention targets "
                "and layer2 host/service target outputs are unused -> zero/None gradients. "
                "Effective graph path: layer1 flow->host/service (multi-incoming target attention) -> "
                "layer2 host/service->flow (lin_src)."
            )
        out["variants"][v] = entry
    return out


# ---------------------------------------------------------------------------
# 5. G0 old implementation compatibility
# ---------------------------------------------------------------------------
def g0_synthetic_checks() -> dict:
    import _activity_repair_lib as lib

    graphs = {"micro": sg.micro_graph(seed=21), "multi_neighbor": sg.multi_neighbor_graph(seed=22)}
    entries = []
    for seed in (42, 2027, 3407):
        weights = ROOT / f"results/activity_clock/activity/temporal_{seed}.pt"
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        old_model = lib.HeteroGAT(list(p2m.G01_EDGE_TYPES))
        old_model.load_state_dict(sd, strict=True)
        new_model = make_model("G0", seed=0)
        new_model.load_state_dict(sd, strict=True)
        old_model.eval()
        new_model.eval()
        for gname, g in graphs.items():
            with torch.no_grad():
                old_logits = old_model(g.x_dict, g.edge_legacy)
                new_logits = new_model(g.x_dict, g.edge_legacy)
            diff = (old_logits - new_logits).abs()
            entries.append(
                {
                    "weights": str(weights.relative_to(ROOT)),
                    "seed": seed,
                    "graph": gname,
                    "n_flows": g.n_flows,
                    "max_abs_error": float(diff.max()),
                    "max_abs_rel_error": float((diff / old_logits.abs().clamp_min(1e-12)).max()),
                    "class_flips": int((old_logits.argmax(1) != new_logits.argmax(1)).sum()),
                    "allclose": bool(torch.allclose(new_logits, old_logits, atol=TOL_G0["atol"], rtol=TOL_G0["rtol"])),
                    "bitwise_equal": bool(torch.equal(old_logits, new_logits)),
                    "state_dict_keys_equal": bool(set(old_model.state_dict().keys()) == set(sd.keys()) == set(new_model.state_dict().keys())),
                }
            )
    return {
        "tolerance": TOL_G0,
        "reference": "scripts/_activity_repair_lib.py HeteroGAT (old implementation)",
        "entries": entries,
        "aggregate": {
            "comparisons": len(entries),
            "total_flows": int(sum(e["n_flows"] for e in entries)),
            "max_abs_error": float(max(e["max_abs_error"] for e in entries)),
            "class_flips": int(sum(e["class_flips"] for e in entries)),
            "allclose": bool(all(e["allclose"] for e in entries)),
            "bitwise_equal": bool(all(e["bitwise_equal"] for e in entries)),
        },
    }


def _stats(old_logits: torch.Tensor, new_logits: torch.Tensor) -> dict:
    diff = (old_logits - new_logits).abs()
    return {
        "n_flows": int(old_logits.shape[0]),
        "max_abs_error": float(diff.max()) if diff.numel() else 0.0,
        "max_abs_rel_error": float((diff / old_logits.abs().clamp_min(1e-12)).max()) if diff.numel() else 0.0,
        "class_flips": int((old_logits.argmax(1) != new_logits.argmax(1)).sum()),
        "allclose": bool(torch.allclose(new_logits, old_logits, atol=TOL_G0["atol"], rtol=TOL_G0["rtol"])),
        "bitwise_equal": bool(torch.equal(old_logits, new_logits)),
    }


def _aggregate_stats(entries: list[dict]) -> dict:
    if not entries:
        return {"comparisons": 0, "total_flows": 0, "max_abs_error": None, "class_flips": 0, "allclose": None, "bitwise_equal": None}
    return {
        "comparisons": len(entries),
        "total_flows": int(sum(e["n_flows"] for e in entries)),
        "max_abs_error": float(max(e["max_abs_error"] for e in entries)),
        "max_abs_rel_error": float(max(e["max_abs_rel_error"] for e in entries)),
        "class_flips": int(sum(e["class_flips"] for e in entries)),
        "allclose": bool(all(e["allclose"] for e in entries)),
        "bitwise_equal": bool(all(e["bitwise_equal"] for e in entries)),
    }


def g0_real_checks(seeds=(42, 2027, 3407), per_split=4, full_seed=42, full_splits=("test",)) -> dict:
    """Load old real graphs once and compare old vs new G0 per flow.

    per_split: quantile windows per split for all seeds (smallest, 1/3, 2/3, largest).
    full_seed/full_splits: additionally run every window in the given split(s) for
    one seed (None to disable).
    """
    import _activity_repair_lib as lib

    t0 = time.time()
    graphs = lib.load_graphs()  # 357MB; flow x concatenated 76+23=99
    load_s = time.time() - t0
    by_split = defaultdict(list)
    for idx, g in enumerate(graphs):
        by_split[str(g.split)].append((idx, g))

    def g_summary(g) -> dict:
        e = g.edge_index_dict
        return {
            "window": str(getattr(g, "window", "")),
            "split": str(g.split),
            "n_flows": int(g["flow"].num_nodes),
            "n_hosts": int(g["host"].num_nodes),
            "n_services": int(g["service"].num_nodes),
            "edge_counts_legacy": {f"{k[0]}->{k[1]}->{k[2]}": int(v.shape[1]) for k, v in e.items()},
        }

    # Deterministic quantile selection per split by flow count.
    selected = []
    for split in ("train", "val", "test"):
        items = sorted(by_split.get(split, []), key=lambda t: int(t[1]["flow"].num_nodes))
        n = len(items)
        if n == 0:
            continue
        q_idx = sorted(set([0, n // 3, (2 * n) // 3, n - 1]))[:per_split]
        for q in q_idx:
            selected.append(items[q])

    old_models = {}
    new_models = {}
    for seed in seeds:
        weights = ROOT / f"results/activity_clock/activity/temporal_{seed}.pt"
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        old_m = lib.HeteroGAT(list(p2m.G01_EDGE_TYPES))
        old_m.load_state_dict(sd, strict=True)
        old_m.eval()
        new_m = make_model("G0", seed=0)
        new_m.load_state_dict(sd, strict=True)
        new_m.eval()
        old_models[seed] = old_m
        new_models[seed] = new_m

    selected_entries = []
    details = []
    for seed in seeds:
        old_m, new_m = old_models[seed], new_models[seed]
        for idx, g in selected:
            with torch.no_grad():
                old_logits = old_m(g.x_dict, g.edge_index_dict)
                new_logits = new_m(g.x_dict, g.edge_index_dict)
            st = _stats(old_logits, new_logits)
            rec = {"weights_seed": seed, **_stat_base(g_summary(g)), **st}
            selected_entries.append(rec)
            details.append(rec)

    full_entries = []
    full_by_split = {}
    full_details = []
    if full_seed is not None and full_splits:
        old_m, new_m = old_models[full_seed], new_models[full_seed]
        for split in full_splits:
            items = by_split.get(split, [])
            entries = []
            for idx, g in items:
                with torch.no_grad():
                    old_logits = old_m(g.x_dict, g.edge_index_dict)
                    new_logits = new_m(g.x_dict, g.edge_index_dict)
                st = _stats(old_logits, new_logits)
                rec = {"weights_seed": full_seed, **g_summary(g), **st}
                entries.append(rec)
                full_details.append(rec)
            full_entries.extend(entries)
            full_by_split[split] = {"aggregate": _aggregate_stats(entries), "n_windows": len(entries)}
    result = {
        "tolerance": TOL_G0,
        "loaded_in_seconds": round(load_s, 3),
        "n_graphs_loaded": len(graphs),
        "selected_windows": [g_summary(g) for _, g in selected],
        "selected_all_seeds": {
            "seeds": list(seeds),
            "entries": selected_entries,
            "aggregate": _aggregate_stats(selected_entries),
        },
        "full": {
            "seed": full_seed,
            "splits": list(full_splits) if full_splits else [],
            "by_split": full_by_split,
            "aggregate": _aggregate_stats(full_entries),
        },
        "note": "All comparisons use the old HeteroGAT weights loaded strict into both old and new G0, float32 CPU, eval mode, identical real graph tensors (old ToUndirected edge order preserved).",
    }
    return result, details + full_details


def _stat_base(g_summary: dict) -> dict:
    return {k: v for k, v in g_summary.items()}


# ---------------------------------------------------------------------------
# 6. Tiny synthetic inference time and peak memory
# ---------------------------------------------------------------------------
MEM_CHILD = r'''
import json, resource, sys, time
from pathlib import Path
import numpy as np, torch
root = Path(sys.argv[1]); variant = sys.argv[2]
sys.path.insert(0, str(root / "scripts" / "p2"))
import models, synthetic_graph as sg
torch.set_num_threads(1)
def rss():
    v = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v if sys.platform == "darwin" else v * 1024
rng = np.random.RandomState(20261230)
hosts = [f"H{i:02d}" for i in range(24)]
ports = [22, 53, 80, 443, 8080]; protos = {22: 6, 53: 17, 80: 6, 443: 6, 8080: 6}
rows = []
for _ in range(256):
    port = ports[int(rng.randint(len(ports)))]
    rows.append({"src": hosts[int(rng.randint(len(hosts)))], "dst": hosts[int(rng.randint(len(hosts)))], "port": port, "proto": protos[port]})
g = sg.build_graph(rows, seed=7)
mode = "roles" if variant.startswith("G2") else "legacy"
cfg = models.load_architecture_config()
torch.manual_seed(0)
m = models.build_model(cfg, sg.make_metadata(variant))
base = rss()
m.eval()
with torch.no_grad():  # no_grad (not inference_mode): G0 lazy params must stay usable in autograd
    out = m(g.x_dict, g.edges(mode))
after_eval = rss()
m.train(); m.zero_grad(set_to_none=True)
loss = models.cross_entropy_loss(m(g.x_dict, g.edges(mode)), sg.deterministic_labels(g.n_flows))
loss.backward()
after_train = rss()
rep = models.unique_parameter_report(m) if variant != "G0" else None
print(json.dumps({"variant": variant, "rss_units": "bytes", "baseline_after_import_rss": base, "after_model_eval_rss": after_eval, "after_train_step_rss": after_train, "delta_peak_over_import": after_train - base, "n_flows": g.n_flows, "n_hosts": g.n_hosts, "n_services": g.n_services, "loss": float(loss.detach())}))
'''


def memory_inference_checks() -> dict:
    g_micro = sg.micro_graph(seed=0)
    g_small = sg.build_graph(small_flows(SMALL_FLOW_N), seed=7)
    timing = {"threads": 1, "device": "cpu", "dtype": "float32", "micro_n_flows": g_micro.n_flows, "small_n_flows": g_small.n_flows, "variants": {}}
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for v in ALL_VARIANTS:
            m = make_model(v, seed=0)
            m.eval()
            mode = mode_of(v)
            with torch.inference_mode():
                _ = m(g_micro.x_dict, g_micro.edges(mode))  # lazy init / warmup
                for _ in range(10):
                    m(g_micro.x_dict, g_micro.edges(mode))
                ts_micro = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    m(g_micro.x_dict, g_micro.edges(mode))
                    ts_micro.append(time.perf_counter() - t0)
                for _ in range(5):
                    m(g_small.x_dict, g_small.edges(mode))
                ts_small = []
                for _ in range(50):
                    t0 = time.perf_counter()
                    m(g_small.x_dict, g_small.edges(mode))
                    ts_small.append(time.perf_counter() - t0)
            timing["variants"][v] = {
                "micro_median_ms": round(float(np.median(ts_micro)) * 1000, 4),
                "micro_min_ms": round(float(np.min(ts_micro)) * 1000, 4),
                "micro_repeats": len(ts_micro),
                "small_median_ms": round(float(np.median(ts_small)) * 1000, 4),
                "small_min_ms": round(float(np.min(ts_small)) * 1000, 4),
                "small_repeats": len(ts_small),
            }
    finally:
        torch.set_num_threads(prev_threads)

    mem = {"rss_units": "bytes on macOS ru_maxrss; Linux converted from KiB", "note": "fresh subprocess per variant; baseline measured after imports, peak is ru_maxrss high-water after one eval forward + one train forward/backward on 256-flow synthetic graph; includes PyTorch allocator caching; approximate", "variants": {}}
    for v in ALL_VARIANTS:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", MEM_CHILD, str(ROOT), v],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
        if proc.returncode != 0 or not lines:
            mem["variants"][v] = {"error": proc.stderr[-1200:], "returncode": proc.returncode}
            continue
        mem["variants"][v] = json.loads(lines[-1])
    mem["g2b_minus_g2a"] = {}
    a, b = mem["variants"].get("G2a", {}), mem["variants"].get("G2b", {})
    if "delta_peak_over_import" in a and "delta_peak_over_import" in b:
        mem["g2b_minus_g2a"] = {
            "delta_peak_over_import_bytes": int(b["delta_peak_over_import"] - a["delta_peak_over_import"]),
            "after_train_step_rss_bytes": int(b["after_train_step_rss"] - a["after_train_step_rss"]),
            "parameter_bytes_fp32_increment": 43200 * 4,
            "adam_state_bytes_fp32_increment": 43200 * 8,
            "parameter_plus_adam_bytes_fp32_increment": 43200 * 12,
            "cuda_available": bool(torch.cuda.is_available()),
            "note": "no GPU present; CPU RSS is noisy; parameter/Adam increments are exact; CUDA VRAM not measured",
        }
    return {"inference_time": timing, "peak_memory": mem}


# ---------------------------------------------------------------------------
# 7. Test suite run
# ---------------------------------------------------------------------------
def run_tests(out_dir: Path) -> dict:
    cmd = [sys.executable, "-B", "tests/p2/test_models.py", "-v"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr.strip() else "")
    (out_dir / "test_output.txt").write_text(text, encoding="utf-8")
    m = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", text)
    status = "OK" if re.search(r"\nOK\s*$", text.strip()) else "FAILED"
    return {
        "command": ".venv/bin/python -B tests/p2/test_models.py -v",
        "argv": cmd,
        "returncode": int(proc.returncode),
        "status": status,
        "tests_run": int(m.group(1)) if m else None,
        "duration_s": float(m.group(2)) if m else None,
        "output_file": "test_output.txt",
        "output_sha256": sha256_file(out_dir / "test_output.txt"),
        "tail": "\n".join(text.strip().splitlines()[-12:]),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--real-graphs", action="store_true", help="run old-vs-new G0 on real activity graphs (heavy; after P1 10:10)")
    ap.add_argument("--force-real", action="store_true", help="ignore the 10:10/live-service guard (for later reproduction)")
    ap.add_argument("--per-split", type=int, default=4)
    ap.add_argument("--seeds", default="42,2027,3407")
    ap.add_argument("--full-seed", type=int, default=42)
    ap.add_argument("--full-splits", default="test")
    ap.add_argument("--no-full", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    here = out_dir.resolve() == HERE.resolve()
    if not here:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"refusing to overwrite non-empty output dir {out_dir}; use a fresh run id")
        out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists() and not here:
        raise SystemExit(f"summary.json already exists in {out_dir}; refusing overwrite")

    t_start = time.time()
    log = lambda msg: print(f"[{now_iso()}] {msg}", flush=True)

    log("environment + hashes")
    env = environment_info()
    seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    full_splits = tuple(x for x in args.full_splits.split(",") if x.strip()) if not args.no_full else ()
    summary = {
        "run_id": HERE.name,
        "generated_at": now_iso(),
        "status": "in_progress",
        "scope": "first-round G0/G1/G2 interfaces, model code, configs, synthetic small-graph tests; no M3/M4 training",
        "environment": env,
        "hashes": hashes(),
        "pre_registered_tolerances": {
            "g0_vs_old": TOL_G0,
            "node_permutation_and_batch_split": TOL_INV,
            "source": "configs/p2/architecture.yaml + configs/p2/protocol.yaml + preregistration.json (written before comparisons)",
        },
        "class_order": {
            "public_5class": p2m.public_class_order_from_mapping(),
            "vm_4class": list(p2m.VM_CLASS_NAMES),
            "label_mapping_sha256": sha256_file(ROOT / "datasets/CICIDS2017_clean/label_mapping.csv"),
        },
        "gates": {
            "G0": "implemented_tested_not_trained",
            "G1a": "implemented_tested_not_trained",
            "G1": "implemented_tested_not_trained",
            "G1_no_graph": "implemented_tested_not_trained_control",
            "G2a": "implemented_tested_not_trained",
            "G2b": "implemented_tested_not_trained",
            "G3": "gated_not_run",
            "G4": "deferred_formal_experiment_not_run",
        },
    }

    log("model summaries / parameter counts")
    summary["models"], shapes = model_summaries()
    write_json(out_dir / "parameter_shapes.json", {"run_id": HERE.name, "dataset": "public_5class", "flow_dim": 99, "variants": shapes})

    log("micro graph checks")
    summary["micro_graph"] = micro_checks()

    log("invariance checks")
    summary["invariance"] = invariance_checks()

    log("gradient checks")
    summary["gradients"] = gradient_checks()

    log("G0 old synthetic compatibility")
    summary["g0_compat_synthetic"] = g0_synthetic_checks()

    # Real old graphs: guard against interfering with the running P1 short test.
    summary["g0_compat_real"] = {"status": "not_run"}
    if args.real_graphs:
        now = datetime.datetime.now(TZ)
        cutoff = datetime.datetime(2026, 12, 30, 10, 11, 0, tzinfo=TZ)
        ps = subprocess.run(["ps", "-ax", "-o", "pid,command"], capture_output=True, text=True).stdout
        live_pids = [ln.strip() for ln in ps.splitlines() if "lab/live15_service.py" in ln and "grep" not in ln]
        if not args.force_real and (now < cutoff or live_pids):
            summary["g0_compat_real"] = {
                "status": "deferred",
                "reason": f"now={now.isoformat(timespec='seconds')} cutoff={cutoff.isoformat(timespec='seconds')} live_pids={live_pids}; avoid heavy work until P1 short test ends",
            }
            log("real-graph G0 check deferred: " + summary["g0_compat_real"]["reason"])
        else:
            log("G0 old real-graph compatibility (heavy; starts now)")
            real, real_details = g0_real_checks(
                seeds=tuple(seed_list),
                per_split=args.per_split,
                full_seed=None if args.no_full else args.full_seed,
                full_splits=full_splits,
            )
            summary["g0_compat_real"] = {"status": "done", **real}
            write_json(
                out_dir / "g0_compat_real_windows.json",
                {
                    "run_id": HERE.name,
                    "generated_at": now_iso(),
                    "tolerance": TOL_G0,
                    "note": "Old HeteroGAT vs new G0 on identical real activity graph tensors (old edge order), float32 CPU eval; one entry per window/seed.",
                    "entries": real_details,
                },
            )
            log(
                "real G0 compat done: selected max_abs="
                f"{real['selected_all_seeds']['aggregate']['max_abs_error']} flips={real['selected_all_seeds']['aggregate']['class_flips']}; "
                f"full {full_splits} seed {args.full_seed}: "
                f"{real['full']['aggregate']}"
            )
    else:
        summary["g0_compat_real"] = {"status": "skipped_no_flag"}

    log("tiny synthetic memory / inference time")
    summary["memory_inference"] = memory_inference_checks()

    if (HERE / "preregistration.json").is_file() and not here:
        # Copy preregistration into reproduced dir for provenance (never overwrite).
        (out_dir / "preregistration_source.json").write_text(
            (HERE / "preregistration.json").read_text(encoding="utf-8"), encoding="utf-8"
        )

    log("run test suite")
    summary["tests"] = run_tests(out_dir)
    log(f"tests: {summary['tests']['status']} ran={summary['tests']['tests_run']} rc={summary['tests']['returncode']}")

    summary["limitations"] = [
        "No M3/M4 training; no real-data accuracy/generalization claim; no M4 comparison.",
        "G3 is gated_not_run (requires development-set complementary-error evidence); G4 is deferred_formal_experiment (relation-mean aggregation + rewiring structure control).",
        "CPU only (torch.cuda.is_available()=False): memory is CPU RSS from fresh subprocesses, approximate; no CUDA VRAM measured. Parameter and Adam-state byte counts are exact.",
        "G2a/G2b relation split makes flow-target softmax degenerate on real windows: each flow has exactly one incoming edge per role/service relation, so attention over that target is constant 1. Gradient checks show layer-1 reverse relations and unused layer-2 target outputs receive zero/None gradient; effective G2 graph path is layer-1 flow->host/service (multi-incoming host attention) -> layer-2 host/service->flow (message path). This is a design observation to evaluate in M4, not a training result.",
        "Old G0 (and G1/G2) layer-2 host/service target outputs are unused because only the flow representation feeds the classifier; some graph-encoder parameters receive no gradient (pre-existing in old HeteroGAT).",
        "GATConv target-side transform (lin_dst) gradients can be zero/tiny because the target attention term is common to all incoming edges of a target (softmax shift invariance; LeakyReLU sign effects can make it small nonzero). Tests assert gradients on effective message-path parameters, not on lin_dst.",
        "G0 compatibility is demonstrated on finite float32 CPU inputs (synthetic 3/7-flow graphs and selected/full real activity graphs); non-finite inputs now fail fast with ValueError (old implementation would propagate NaN).",
        "Class order for public set is read from datasets/CICIDS2017_clean/label_mapping.csv and asserted; VM 4-class head is configured separately from lab/vm_multiclass_gnn.py CLASSES. VM graph mode/feature width awaits M1/M3.",
        "Model expects flow input already 76+23 concatenated once (D=99; or D=76 feature ablation) and train-fold standardized host/service features; standardization/imputation is upstream. graph.py x_dict returns flow_x if provided, so the loader must pass concatenated features.",
        "Edge/role correctness relies on graph.py constructing role edges from raw endpoints; model validation enforces counts, reverse symmetry and (when both legacy and role relations are present) union consistency, but cannot recover original endpoints from edges alone.",
        "No class weights, loss, optimizer or selection tuning was tested beyond the recorded M3 recipe; tests use synthetic labels only for gradient checks.",
        "Heavy old-graph checks were deferred until after 10:11 local (P1 short test end) per instructions; check ps/live-service record in g0_compat_real.",
    ]
    summary["elapsed_seconds"] = round(time.time() - t_start, 2)
    summary["status"] = "done"
    write_json(out_dir / "summary.json", summary)
    log(f"wrote {out_dir / 'summary.json'} in {summary['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
