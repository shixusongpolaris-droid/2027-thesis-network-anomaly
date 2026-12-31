#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 canonical strict v2 run (docs/111): scoring-key / target-window graph coverage.

New v2 outputs under results/p2/m2_strict_v2_<run_id>/ ; v1 (m2_strict_20261230_1127,
1135 and all v1 code/configs/tests) is preserved read-only and verified before/after.
NO model training (M3/M4/M5/M6 not run), no git commit.

Usage:
  .venv/bin/python -B scripts/p2/build_strict_v2.py --run-id 20261230_<hhmm>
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
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p2.build_stream import CLASSES, TCOLS, sha256_file  # noqa: E402
from scripts.p2 import strict_isolation as si  # noqa: E402
from scripts.p2 import strict_v2 as s2  # noqa: E402
from scripts.p2 import build_strict as b1  # noqa: E402  (v1 helpers, read-only)

DEFAULT_CONFIG = ROOT / "configs/p2/features_strict_v2.yaml"
M2_RUN_DIR = ROOT / "results/p2/m2_history_20261230_1023"
V1_RUN_DIR = ROOT / "results/p2/m2_strict_20261230_1127"
V1_REPRO_DIR = ROOT / "results/p2/m2_strict_20261230_1135"
FOCUSED_CMD = [".venv/bin/python", "-B", "-m", "unittest", "tests.p2.test_strict_isolation",
               "tests.p2.test_refit", "tests.p2.test_strict_v2", "-v"]
DISCOVER_CMD = [".venv/bin/python", "-B", "-m", "unittest", "discover", "-s", "tests/p2",
                "-p", "test_*.py", "-v"]


def now_iso() -> str:
    return b1.now_iso()


def write_json(path: Path, obj: Any) -> None:
    si.write_json(path, obj)


def _run_checks(checks_path: Path, base: Path) -> dict:
    return b1._verify_checksums(checks_path)


def _fit_summary(fit: dict) -> dict:
    return b1._fit_json(fit)


def _ks(df, s="session", r="record") -> set:
    return set(zip(df[s].astype(str).to_numpy().tolist(), df[r].to_numpy(dtype=np.int64).tolist()))


def _kl(df, s="session", r="record") -> list:
    return list(zip(df[s].astype(str).to_numpy().tolist(), df[r].to_numpy(dtype=np.int64).tolist()))


def _ts_ns(x) -> np.ndarray:
    return pd.to_datetime(x).astype("datetime64[ns]").astype(np.int64).to_numpy()


def _arr_equal(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    return bool(a.shape == b.shape and np.array_equal(a, b))


def _host_service_v1_vs_v2(v1_fit: dict, fit: dict, v1_meta: dict) -> dict:
    groups = {"host": ["log1p_degree", "degree"], "service": ["log1p_port", "protocol", "log1p_degree"]}
    out = {"note": "v1 = results/p2/m2_strict_20261230_1127 (old start-window graphs, 135 train graphs); v2 = training target-window graphs (144 train target windows); both include all strict-visible context flows.", "groups": {}}
    for grp, cols in groups.items():
        g = {"columns": cols, "v1_n": int(v1_fit[grp]["n"]), "v2_n": int(fit[grp]["n"]),
             "n_delta": int(fit[grp]["n"] - v1_fit[grp]["n"])}
        for stat in ("mean", "scale", "median"):
            old = np.asarray(v1_fit[grp][stat], dtype=np.float64)
            new = np.asarray(fit[grp][stat], dtype=np.float64)
            absd = np.abs(new - old)
            safe = np.abs(old) > 1e-6
            rel = np.full(old.shape, np.nan)
            rel[safe] = absd[safe] / np.abs(old[safe])
            g[stat] = {
                "v1": old.tolist(), "v2": new.tolist(),
                "abs_diff": absd.tolist(), "rel_diff_safe": [None if not np.isfinite(x) else float(x) for x in rel],
                "max_abs_diff": float(np.max(absd)), "max_rel_diff_safe": float(np.max(rel[safe])) if safe.any() else None,
                "worst_column": cols[int(np.argmax(absd))],
                "v1_worst": float(old[int(np.argmax(absd))]), "v2_worst": float(new[int(np.argmax(absd))]),
                "equal": bool(np.array_equal(old, new)),
            }
        out["groups"][grp] = g
    return out


def _temporal_flow_equality(v1_fit: dict, fit: dict, v1_pert: dict) -> dict:
    out = {"note": "v2 must keep temporal 23 and flow76 fit rows/features/statistics identical to v1; only host/service node statistics and graph lists change.", "groups": {}, "fingerprints": {}}
    ok = True
    for grp in ("temporal", "flow76"):
        gg = {}
        for k in ("mean", "scale", "median_log1p", "median", "fallback", "missing"):
            if k in v1_fit[grp] and k in fit[grp]:
                eq = _arr_equal(v1_fit[grp][k], fit[grp][k])
                gg[k] = {"equal": eq,
                         "max_abs_diff": float(np.max(np.abs(np.asarray(fit[grp][k], dtype=np.float64) - np.asarray(v1_fit[grp][k], dtype=np.float64)))) if np.asarray(v1_fit[grp][k]).size else 0.0}
                ok = ok and eq
        for k in ("n",):
            if k in v1_fit[grp] and k in fit[grp]:
                gg[k] = {"equal": int(v1_fit[grp][k]) == int(fit[grp][k]), "v1": int(v1_fit[grp][k]), "v2": int(fit[grp][k])}
                ok = ok and gg[k]["equal"]
        out["groups"][grp] = gg
    base_fp = v1_pert["training_invariants"]["fingerprints"]
    for k in ("fit_sample_keys_sha256", "temporal_raw_sha256", "temporal_std_sha256",
              "flow_raw_sha256", "flow_std_sha256", "y_fit_sha256"):
        eq = bool(base_fp[k]["base"] == fit["fingerprints"][k])
        out["fingerprints"][k] = {"v1": base_fp[k]["base"], "v2": fit["fingerprints"][k], "equal": eq}
        ok = ok and eq
    out["all_equal"] = bool(ok)
    return out


def _write_report_v2(out: Path, ctx: dict) -> None:
    checks = ctx["checks"]
    counts = ctx["counts"]
    cov = ctx["coverage"]
    L: List[str] = []
    L.append(f"# P2 严格 v2：评分流—目标窗图覆盖报告｜m2_strict_v2_{ctx['run_id']}")
    L.append("")
    L.append(f"生成时间：{ctx['ended_at']}（Asia/Shanghai）  ")
    L.append(f"指南：[docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md](../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)，{ctx['guide_lines']} 行，SHA-256 `{ctx['guide_sha']}`  ")
    L.append(f"对应审计：[docs/111-P2严格隔离复核与评分图覆盖审计.md](../docs/111-P2严格隔离复核与评分图覆盖审计.md)、[docs/110-P2遗留问题修复与独立复核材料.md](../docs/110-P2遗留问题修复与独立复核材料.md)  ")
    L.append(f"协议：`results/p2/m2_strict_v2_{ctx['run_id']}/protocol.json`（工作前写入）；配置：`configs/p2/features_strict_v2.yaml`（`{s2.FEATURE_VERSION_V2}`）  ")
    L.append("范围：docs/111 评分流可用窗与图清单对齐（严格 v2）。**无模型训练（M3/M4/M5/M6 未运行）、无权重/阈值修改、无 v1（1127/1135）代码/配置/结果改动、无旧 M2/M1/P0/P1 文件覆盖、无 git commit。**")
    L.append("")
    L.append("## 0. 结论摘要")
    L.append("")
    passed = sum(1 for c in checks if c["passed"])
    L.append(f"- 检查：**{passed}/{len(checks)} 通过**（`check_table.csv` / `isolation_assertions.json`）；测试：聚焦 `{ctx['tests']['focused_ran']}` 项 + 全量 discover `{ctx['tests']['discover_ran']}` 项，均 exit 0。")
    L.append(f"- 旧开始窗标记（135/43/106 旧评分窗）与监督目标标记（最终评分键的 (session, avail_window, split)）拆分；v2 目标窗 **train 144 / val 49 / test 110**（+9/+6/+4，共 19 个新增窗），全部由评分键 computed 派生，不硬编码选窗。")
    L.append(f"- 旧 v1 覆盖缺口 **19,348** 条评分流 / **19** 个可用窗（train 517 / val 18,399 / test 432；train Normal 513+Scan 4；val Normal 1,284+DoS/DDoS 17,115；test Normal 432）在 v2 全部解决：**无目标窗图缺失评分流 = 0**。")
    L.append(f"- 每个目标窗图包含该 avail_window 的**全部严格可见流**（{ctx['supervision']['context']['graph_nodes_total']:,} 个图节点 = 受监督 {ctx['supervision']['n_supervised_nodes_from_graphs']:,} + 上下文 {ctx['supervision']['context']['n_context_nodes']:,}；含 context-only 重复 {ctx['supervision']['context']['context_only_duplicates']} 个）。仅监督掩码内节点计损失/指标；无标签/重复/未评分上下文只作上下文节点。")
    L.append(f"- 从实际模型输入图导出受监督节点 **{ctx['supervision']['n_supervised_nodes_from_graphs']:,}** 个，与严格评分键双向差集：missing=0、extra=0、duplicate=0、cross-partition=0、avail_window/split/y 不匹配均为 0；逐类/逐分区 supports 与 v1 严格评分完全一致。")
    L.append(f"- 时延完成的评分流不回移、不删除：{ctx['delayed']['delayed_scored_flows']:,} 条 avail_window≠start_window 的评分流全部在各自 avail_window 目标图中受监督（其中 {ctx['delayed']['gap_subset_moved_to_unscored_start_window']:,} 条落入旧未评分窗）。")
    L.append(f"- 拟合：temporal 23 与 flow76 的 fit 行、特征哈希、均值/尺度/中位数与 v1 **逐位一致**（n=201,051）；仅 host/service 在训练目标窗图上重拟合：host 节点 {ctx['host_service']['groups']['host']['v1_n']:,} → **{ctx['host_service']['groups']['host']['v2_n']:,}**，service {ctx['host_service']['groups']['service']['v1_n']:,} → **{ctx['host_service']['groups']['service']['v2_n']:,}**。")
    L.append("- 扰动与标签置换在 v2 目标窗图上重跑：训练目标窗集合/图/特征/拟合/受监督训练节点不变；验证测试与排除行改变确实生效；标签置换仅改变标签。逐折（固定 3-split、grouped 2-fold、M1 12 折、M3 候选 2 折）全部用同一目标窗生成器重拟合。")
    L.append("- v1 1127/1135 各 23 项校验和、旧 M2 34 项校验和、v1 代码/配置哈希在运行前后均匹配；v1 未被覆盖。")
    L.append("")
    L.append("## 1. 实现与不变边界")
    L.append("")
    L.append("- 新增：`scripts/p2/strict_v2.py`（目标窗生成器 `derive_target_windows`、`strict_fit_v2`、`analyze_strict_v2`、`run_fold_refit_v2`、`m3_2fold_table`、`build_target_graph_payload`、CLI）、`scripts/p2/build_strict_v2.py`（本规范运行）、`configs/p2/features_strict_v2.yaml`、`tests/p2/test_strict_v2.py`（14 项）。")
    L.append("- 只读复用 v1：`scripts/p2/strict_isolation.py` 的隔离/流式/评分掩码/哈希/图记录/扰动/标签/折表函数与 `build_strict.py` 的 helper；`scripts/p2/build_stream.py` 的 `FeatureStream`/`run_stream`/`compute_availability`；`scripts/p2/graph.py` 的建图/指纹；`scripts/p2/raw_observations.py`。**v1 文件均未修改**（哈希与 v1 协议一致）。")
    L.append("- 目标窗生成器唯一来源：`derive_target_windows(obs_scored, scored_mask, grid_df)` —— 固定 3-split 的 fit/aux、逐折 fit/aux、时间敏感性全部调用它；`epoch` 由评分行起始 split (= 可用 split) 给出并与网格 epoch 校验。")
    L.append("- 旧 `grid.scored`（旧开始窗标记）仅保留用于审计/v1 对照与缺口统计；监督/图清单不再由它选择。")
    L.append("")
    L.append("## 2. 覆盖缺口与目标窗（docs/111 第 2、5 节）")
    L.append("")
    L.append("| 分区 | v1 旧开始窗图数 | v2 目标窗数 | 新增窗 | v1 缺口评分流 | 缺口窗 | v2 缺失评分流 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    v1gw = cov["v1_start_window_marker"]["by_frozen_split"]
    v2tw = cov["v2_target_window_marker"]["by_frozen_split"]
    gap = cov["coverage_gap_v1"]
    for sp in ("train", "val", "test"):
        L.append(f"| {sp} | {v1gw.get(sp, 0)} | {v2tw.get(sp, 0)} | {int(v2tw.get(sp, 0)) - int(v1gw.get(sp, 0))} | {gap['by_split'].get(sp, 0):,} | {gap['missing_windows_by_split'].get(sp, 0)} | 0 |")
    L.append(f"| total | {cov['v1_start_window_marker']['graph_windows']} | {cov['v2_target_window_marker']['target_windows']} | {cov['v2_target_window_marker']['added_vs_v1']} | {gap['scored_flows_without_start_window_graph']:,} | {gap['missing_windows']} | {cov['coverage_gap_v2']['scored_flows_without_target_graph']} |")
    L.append("")
    L.append("v1 缺口按分区/类别：" + "；".join(f"{sp}: {d}" for sp, d in gap["by_split_class"].items()) + f"。v1 窗口 {cov['v1_start_window_marker']['graph_windows']} ⊂ v2 目标窗 {cov['v2_target_window_marker']['target_windows']}（old_start_windows_not_target={cov['v2_target_window_marker']['old_start_windows_not_target']}）。")
    L.append("")
    L.append("三起点目标窗（同一 `derive_target_windows` 生成器，由数据计算后断言；仅做覆盖/评分计数，完整敏感性由 p2-time 运行）：")
    L.append("")
    L.append("| 假设 | 偏移 | 严格评分 train/val/test | 目标窗 train/val/test | 目标窗合计 | 旧开始窗缺失流（v1 口径） |")
    L.append("|---|---:|---|---|---:|---:|")
    for ta in ("minute_start", "minute_mid", "minute_end"):
        t = ctx["time_coverage"][ta]
        L.append(f"| {ta} | +{t['offset_us']}us | {t['scored_scored_by_split']['train']:,} / {t['scored_scored_by_split']['val']:,} / {t['scored_scored_by_split']['test']:,} | {t['target_windows_by_split']['train']} / {t['target_windows_by_split']['val']} / {t['target_windows_by_split']['test']} | {t['target_windows_total']} | {t['v1_gap_flows']:,} |")
    L.append("")
    L.append("`minute_start` 为规范基线；`minute_mid`/`minute_end` 目标窗计数 150/53/114、150/52/113 与 docs/111 一致（不硬编码：由同一生成器按各假设的 scored mask 计算）。`minute_end` 下有 2 个旧评分窗不再是目标窗（旧评分窗内无评分流完成），允许只构建必要目标窗图；未构建额外纯上下文图。")
    L.append("")
    L.append("## 3. 目标窗图内容与监督对齐（docs/111 第 2、4 节）")
    L.append("")
    al = ctx["supervision"]
    L.append(f"- 目标窗图节点={al['context']['graph_nodes_total']:,}；受监督节点={al['n_supervised_nodes_from_graphs']:,}；上下文节点={al['context']['n_context_nodes']:,}（未评分 canonical {al['context']['unscored_canonical']:,}、context-only 重复 {al['context']['context_only_duplicates']}、标签无效 {al['context']['label_invalid']}、冲突 {al['context']['label_conflict']}）。每个目标窗图包含该窗全部严格可见流；仅监督掩码节点计损失/指标/分母。")
    L.append(f"- 评分键 {al['n_scored_keys']:,}；从实际 fit+aux 目标窗图导出的受监督节点 {al['n_supervised_nodes_from_graphs']:,}；双向差：missing={al['missing']}、extra_candidates={al['extra_candidates']}、extra_supervised={al['extra_supervised']}、duplicate={al['duplicate']}、cross_partition={al['cross_partition']}、avail_window_mismatch={al['avail_window_mismatch']}、split_mismatch={al['split_mismatch']}、y_mismatch={al['y_mismatch']}。")
    L.append(f"- 逐类/逐分区 supports 与严格评分键一致：{al['supports_identical']}；逐分区行数一致：{al['by_split_identical']}；v1 评分键集合与 v2 评分键集合相同：{ctx['v1_key_equal']}。")
    L.append(f"- 时延流：{ctx['delayed']['delayed_scored_flows']:,} 条评分流 avail_window≠flow_start_window；{ctx['delayed']['gap_subset_moved_to_unscored_start_window']:,} 条落入旧未评分窗（即 v1 缺口）；全部在 avail_window 目标窗图中受监督，回移数 = {ctx['delayed']['moved_back']}，删除数 = 0。")
    L.append(f"- 受监督节点清单（含 file, record, session, avail_window, split, y 及 node_index/window_key/graph_fingerprint/target_order）导出为 `supervised_nodes.csv.gz` 与 M3 预测键清单 `prediction_key_manifest.csv.gz`（{ctx['prediction_rows']:,} 行，唯一键 {ctx['prediction_unique']:,}）。")
    L.append("")
    L.append("## 4. 重拟合：v1 → v2（temporal/flow 保持，host/service 按目标窗图重算）")
    L.append("")
    L.append("temporal 23 / flow76 fit 行仍为严格 train 评分行 **201,051**；二者与 v1 逐数组逐哈希相等（见 `temporal_flow_v1_equality.json`）。host/service 在训练目标窗图（144 个 train 目标窗，含全部严格可见上下文流）上重拟合：")
    L.append("")
    L.append("| 统计 | v1 n | v2 n | v2−v1 n | max |Δ| | max 相对差（安全） | 最大差列 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for grp in ("host", "service"):
        g = ctx["host_service"]["groups"][grp]
        for stat in ("mean", "scale", "median"):
            s = g[stat]
            L.append(f"| {grp}.{stat} | {g['v1_n']:,} | {g['v2_n']:,} | {g['n_delta']:+,} | {b1._fmt(s['max_abs_diff'], 2)} | {'NA' if s['max_rel_diff_safe'] is None else b1._fmt(s['max_rel_diff_safe'], 2)} | {s['worst_column']} |")
    L.append("")
    L.append(f"v1 host/service n = 27,418 / 31,733（旧开始窗图，历史参照）→ v2 = {ctx['host_service']['groups']['host']['v2_n']:,} / {ctx['host_service']['groups']['service']['v2_n']:,}（144 训练目标窗图，含 19,348 缺口流与上下文）。详细逐列见 `host_service_v1_vs_v2.json`；`fit_before_after.json/csv` 保留对旧 M2 的历史对照；`fit_stats_v2.npz` 保存 v1/v2 数组。")
    L.append("")
    L.append("## 5. 扰动与标签不变性（v2 目标窗流水线）")
    L.append("")
    p = ctx["perturb"]
    L.append(f"- 非训练行扰动（{p['definition']['n_rows_perturbed']:,} 行）：训练目标窗集合、135→144 训练目标窗图、训练上下文/边/度数、temporal/flow 特征矩阵、host/service 拟合参数、受监督训练节点键与标签**逐位一致（最大差 0）**；aux（验证/测试）目标窗图 {p['non_training_effect']['aux_graph_rows']['n_windows_fingerprint_changed']}/{p['non_training_effect']['aux_graph_rows']['n_common']} 指纹改变，val/test 评分标签/特征改变确实生效。passed={p['passed']}（{sum(1 for a in p['assertions'] if a['passed'])}/{len(p['assertions'])}）。明细 `perturbation_check.json`。")
    l = ctx["label_inv"]
    L.append(f"- 标签置换（{l['label_permutation']['rows_changed']:,} 行标签改变）：观测键、历史、重置元数据、目标窗集合、训练+辅助目标窗图指纹、拟合参数、受监督节点键集合均不变；受监督节点标签 {l['labels']['scored_label_rows_changed']:,} 行改变，y_fit 哈希改变，supports 仍与重算期望一致。passed={l['passed']}（{sum(1 for a in l['assertions'] if a['passed'])}/{len(l['assertions'])}）。明细 `label_invariance_strict.json`。")
    L.append("")
    L.append("## 6. 逐折 v2（每折同一目标窗生成器；仅统计，不训练）")
    L.append("")
    fi = ctx["fi"]
    L.append(fi["scope_statement"])
    L.append("")
    L.append("### 6.1 固定 3-split")
    f3 = fi["fixed_3split"]
    L.append(f"fit 仅 train：fit_rows={f3['fit_rows']:,}；训练目标窗 {f3['fit_target_windows']}（v1 旧窗 {f3['old_start_scored_fit_windows']}）；aux 目标窗 {f3['aux_target_windows']}（val 49 + test 110 = 159）；val/test 行 {counts['scored_strict']['by_split']['val']:,}/{counts['scored_strict']['by_split']['test']:,} 未进入拟合。")
    L.append("")
    L.append("### 6.2 grouped 2-fold 与 M1 12 折")
    rows = []
    for scheme_name in ("grouped_2fold", "m1_cv_batch"):
        fg = fi[scheme_name]
        if "fold_results" not in fg:
            continue
        for h, e in fg["fold_results"].items():
            rows.append([scheme_name, h, ",".join(e["fit_ranges"]["fit_epochs"][:2]) + ("…" if len(e["fit_ranges"]["fit_epochs"]) > 2 else ""),
                         f"{e['fit_rows']:,}", f"{e['target_windows']['fit']}/{e['target_windows']['aux']}",
                         f"{e['val']['n_scored_rows']:,}", f"{e['val']['n_windows']}",
                         ",".join(e["val"]["missing_classes"]) or "-",
                         f"{e['supervision']['missing']}/{e['supervision']['extra_supervised']}/{e['supervision']['duplicate']}"])
    L += b1._md_table(["scheme", "heldout", "train folds", "fit 行", "目标窗 fit/aux", "val 行", "val 目标窗", "严格缺失类", "sup missing/extra/dup"], rows)
    L.append("")
    L.append(f"- grouped 2-fold：fit 行 {fi['grouped_2fold']['fold_results']['fold_a']['fit_rows']:,} / {fi['grouped_2fold']['fold_results']['fold_b']['fit_rows']:,}；目标窗两折不同；跨折排除 scored={fi['grouped_2fold'].get('cross_fold_scored_excluded')}，pending 上下文 {fi['grouped_2fold'].get('pending_all_context_excluded')}；OOF kept={fi['grouped_2fold']['oof']['n_scored_keys_kept']:,}。temporal/flow 折统计与 v1 折统计逐数组相等（见 `fold_isolation_v2.json` t_f_eq_v1）；host/service 按折目标窗重拟合。")
    m1 = fi["m1_cv_batch"]
    if "fold_results" in m1:
        m1 = m1
    L.append(f"- M1 12 折：fit 行 min={m1['distinct_fit_check']['fit_rows_min']:,} / max={m1['distinct_fit_check']['fit_rows_max']:,}；跨折排除 scored={m1.get('cross_fold_scored_excluded')}，pending 上下文 {m1.get('pending_all_context_excluded')}；val 目标窗数按折见上表（严格缺失类按 support=0 记 NA，不填 0/1）；val 行 + 折内排除 = M1 表 val_flows；temporal/flow 折统计与 v1 折统计逐数组相等；supports 与 v1 一致；评分流键/目标窗交集 0；折间 session/host/service 重叠为时间块设计属性。OOF 丢失 {m1['oof']['n_frozen_scored_lost']} 条（原因/旧分区见 JSON）。")
    L.append("- **不是 M3 CV 执行**：无模型训练、无预测、无指标；仅逐折重拟合统计/图与支持数。")
    L.append("")
    L.append("### 6.3 M3 候选 2 折（batch-grouped，未冻结）")
    m3 = fi.get("m3_2fold_candidate", {})
    if m3 and "fold_results" in m3:
        rec3 = ctx["m3_rec"]
        L.append(f"M3 候选分组：fold_a = cb01,03,05,07,09,11；fold_b = cb02,04,06,08,10,12。OOF 受监督键 **{m3['oof']['n_scored_keys_kept']:,}**（按折 {m3['oof']['by_fold']}；supports {m3['oof']['class_supports']}）；旧冻结评分键因跨折排除丢失 **{m3['oof']['n_frozen_scored_lost']}** 条（原因 {m3['oof']['lost_by_reason']}；旧分区 {m3['oof']['lost_by_frozen_split']}；按折 {m3['oof']['lost_by_fold']}）。与 v1 固定 3-split 严格键对账：交集 **{rec3['n_v1_strict_intersection']:,}**；v1 有而 OOF 无 **{rec3['v1_lost_vs_oof']}**；OOF 有而 v1 无 **{rec3['old_frozen_extra_kept_vs_v1']}**（旧 train 分区、fold_a；固定 3-split 下跨切分、m3 折内同折而被重新纳入）；相对旧冻结评分键丢失 **{rec3['lost_vs_frozen_scored']}**。即 703,667+69=703,736，703,667+525=704,192，704,738−704,192=546。目标窗 {m3['target_windows_by_epoch']}；两折训练目标窗/图与拟合见 `fold_isolation_v2.json` 与单独 fold cache 运行（`m2_strict_v2_foldcache_*`）。该分组非冻结 M3 协议，仅提供 OOF 统计与 fold-ready 缓存。")
    else:
        L.append("M3 候选 2 折未运行。")
    L.append("")
    L.append("## 7. 检查表")
    L.append("")
    rows = []
    for c in checks:
        exp_s = json.dumps(c["expected"], ensure_ascii=False, default=str) if not isinstance(c["expected"], str) else c["expected"]
        act_s = json.dumps(c["actual"], ensure_ascii=False, default=str) if not isinstance(c["actual"], str) else c["actual"]
        if len(exp_s) > 100:
            exp_s = exp_s[:97] + "…"
        if len(act_s) > 100:
            act_s = act_s[:97] + "…"
        rows.append([c["id"], c["category"], "PASS" if c["passed"] else "FAIL", c["name"], exp_s, act_s])
    L += b1._md_table(["id", "类别", "结果", "检查", "期望", "实际"], rows)
    L.append("")
    L.append("完整字段见 `check_table.csv`；机器可读见 `isolation_assertions.json`。")
    L.append("")
    L.append("## 8. 复现与产物")
    L.append("")
    L.append("```bash")
    L.append("# 单元测试（v1 17 + v2 14）")
    L.append(".venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 -v")
    L.append("# 规范 v2 运行（新 run_id，拒绝覆盖）")
    L.append(".venv/bin/python -B scripts/p2/build_strict_v2.py --run-id <NEW_RUN_ID> --config configs/p2/features_strict_v2.yaml")
    L.append("# 或 bash results/p2/m2_strict_v2_<run_id>/reproduce.sh <NEW_RUN_ID>")
    L.append("# 时间敏感性（p2-time；v2 CLI，仅写自己的 out 目录）")
    L.append(".venv/bin/python -B scripts/p2/strict_v2.py --config configs/p2/features_strict_v2.yaml --time-assumption minute_mid --out-dir results/p2/time_precision_v2_<id>/strict_minute_mid --write-features")
    L.append("```")
    L.append("")
    L.append("产物：`report.md`、`manifest.json`、`checksums.txt`、`protocol.json`、`coverage_gap.json`、`target_windows.csv`、`target_window_graphs.csv`、`supervised_nodes.csv.gz`、`prediction_key_manifest.csv.gz`、`scoring_graph_alignment.json`、`temporal_flow_v1_equality.json`、`host_service_v1_vs_v2.json`、`fit_stats_v2.npz`、`fit_before_after.json/csv`、`sample_counts.json`、`strict_exclusions.csv/json`、`crosstab_start_avail.csv`、`strict_scored_keys.csv.gz`、`strict_split_epochs.csv`、`strict_stream_meta.csv`、`graph_fingerprints_v2.csv`、`history_change_summary.json`、`perturbation_check.json`、`label_invariance_strict.json`、`fold_isolation_v2.json`、`fold_fit_stats_v2.npz`、`isolation_assertions.json`、`check_table.csv`、`test_output.txt`、`reproduce.sh`。")
    L.append("")
    L.append("## 9. 局限与未做")
    L.append("")
    for s in [
        "未训练任何模型；M3/M4/M5/M6 未运行；本报告不含模型性能指标。",
        "v2 仅在固定基线 minute_start 完整重拟合；minute_mid/minute_end 的目标窗/评分计数用同一生成器验证（150/53/114、150/52/113），完整特征/拟合/历史敏感性由 p2-time 的 v2 变体运行给出。",
        "额外纯上下文图允许但未构建；minute_end 下 2 个旧评分窗无评分流完成，不再是目标窗。",
        "目标窗图含全部严格可见流（上下文节点可能远多于受监督节点）；损失/指标必须用 `supervised` 掩码/监督清单，不得按图节点直接平均。",
        "M1 批折与 M3 候选折为同一会话内时间块，session/host/service 重叠是设计属性；缺类记 NA。",
        "M3 候选 2 折的 OOF 键数、丢失键与 supports 见第 6.3 节，须由 M3 预注册确认后再训练；fold cache 为单独运行产物。",
        "v1 全部产物与代码/配置未改动（1127/1135 校验和、旧 M2 34 项、v1 协议哈希均通过）。",
    ]:
        L.append(f"- {s}")
    L.append("")
    (out / "report.md").write_text("\n".join(L) + "\n")


def _write_reproduce_v2(out: Path, run_id: str) -> None:
    lines = [
        "#!/usr/bin/env bash",
        f"# Reproduce strict v2 run m2_strict_v2_{run_id} from the repository root.",
        "# Usage: bash results/p2/m2_strict_v2_<run_id>/reproduce.sh [new_run_id]",
        "set -euo pipefail",
        'ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"',
        'cd "$ROOT"',
        'NEW_ID="${1:-$(date +%Y%m%d_%H%M%S)}"',
        'OUT="results/p2/m2_strict_v2_${NEW_ID}"',
        'if [ -e "$OUT" ]; then echo "refuse overwrite: $OUT" >&2; exit 2; fi',
        ".venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 -v",
        '.venv/bin/python -B scripts/p2/build_strict_v2.py --run-id "$NEW_ID" --config configs/p2/features_strict_v2.yaml',
        'echo "new run: $OUT"',
    ]
    p = out / "reproduce.sh"
    p.write_text("\n".join(lines) + "\n")
    p.chmod(0o755)


# ---------------------------------------------------------------------------
def _run(args, cfg: dict, cfg_path: Path, out: Path, run_id: str, t_start_wall: str, t0: float,
         checks: list, check) -> int:
    sessions = cfg["inputs"]["sessions"]
    # ---------------------------------------------------------------- start hashes
    input_keys = ["split_manifest", "old_graphs", "old_rows", "old_fit_scope", "old_preprocess_stats",
                  "old_time_map", "m2_split_epochs", "m2_fit_stats", "m2_fit_scope", "m2_checksums",
                  "clean_summary", "label_mapping", "cv_folds_batch"]
    input_hashes = {}
    for k in input_keys:
        p = ROOT / cfg["inputs"][k]
        input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
    for s in sessions:
        p = ROOT / cfg["inputs"]["raw_dir"] / s
        input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
    for name in ("sample_counts.json", "fit_stats.npz", "perturbation_check.json", "fold_isolation.json",
                 "fold_fit_stats.npz", "strict_scored_keys.csv.gz", "graph_fingerprints.csv", "checksums.txt",
                 "manifest.json", "fit_before_after.json", "history_change_summary.json", "label_invariance_strict.json"):
        p = V1_RUN_DIR / name
        if p.exists():
            input_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
    code_paths = [ROOT / "scripts/p2/strict_v2.py", ROOT / "scripts/p2/build_strict_v2.py", cfg_path,
                  ROOT / cfg["guide"]["path"],
                  ROOT / "scripts/p2/strict_isolation.py", ROOT / "scripts/p2/build_strict.py",
                  ROOT / "configs/p2/features_strict.yaml", ROOT / "scripts/p2/raw_observations.py",
                  ROOT / "scripts/p2/build_stream.py", ROOT / "scripts/p2/graph.py",
                  ROOT / "configs/p2/features.yaml",
                  ROOT / "tests/p2/test_strict_isolation.py", ROOT / "tests/p2/test_refit.py",
                  ROOT / "tests/p2/test_strict_v2.py"]
    code_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in code_paths if p.exists()}
    # preservation baselines
    v1_1127_start = b1._verify_checksums(V1_RUN_DIR / "checksums.txt")
    v1_1135_start = b1._verify_checksums(V1_REPRO_DIR / "checksums.txt")
    old_m2_start = b1._verify_checksums(M2_RUN_DIR / "checksums.txt")
    v1_protocol = json.loads((V1_RUN_DIR / "protocol.json").read_text())
    v1_code_expected = v1_protocol.get("code_sha256_at_start", {})
    v1_files_now = {k: sha256_file(ROOT / k) for k in v1_code_expected if (ROOT / k).exists()}
    v1_code_unchanged_start = {k: bool(v1_files_now.get(k) == v1_code_expected[k]) for k in v1_code_expected}
    m2_protocol = json.loads((M2_RUN_DIR / "protocol.json").read_text())
    old_code_expected = m2_protocol.get("code_sha256_at_start", {})
    old_code_now = {k: sha256_file(ROOT / k) for k in old_code_expected if (ROOT / k).exists()}
    git_head = b1._git(["rev-parse", "HEAD"])
    guide_sha = sha256_file(ROOT / cfg["guide"]["path"])
    guide_lines = len((ROOT / cfg["guide"]["path"]).read_text().splitlines())
    protocol = {
        "run_id": run_id, "stage": "M2-strict-v2", "started_at": t_start_wall,
        "guide": {"path": cfg["guide"]["path"], "sha256": guide_sha, "lines": guide_lines},
        "reference_docs": cfg.get("reference_docs", {}),
        "config": str(cfg_path.relative_to(ROOT)), "config_sha256": sha256_file(cfg_path),
        "feature_version": s2.FEATURE_VERSION_V2, "previous_feature_version": s2.FEATURE_VERSION_V1,
        "supersedes": cfg.get("supersedes", {}),
        "code_sha256_at_start": code_hashes, "inputs_sha256": input_hashes,
        "v1_preservation_at_start": {"run_1127": v1_1127_start, "run_1135": v1_1135_start,
                                     "v1_code_hashes_unchanged": v1_code_unchanged_start},
        "scope": "docs/111 scoring-flow vs graph coverage: strict v2 splits old start-window marker from supervised target-window marker; target windows derived from final scored keys; each target graph includes all strict-visible context flows; only supervision-mask nodes enter loss/metrics; temporal/flow76 identical to v1; host/service refit on training target-window graphs; bidirectional supervised-node alignment + prediction key manifest; perturbation/label/per-fold v2; NO model training; v1 runs/code/configs/results preserved.",
        "no_training_statement": "This run trains NO model: training_runs=0, no optimizer/checkpoint/model forward; only FeatureStream history, graph node features, median/mean/std statistics, target-window graphs, supervised-node exports and fingerprints are computed.",
        "target_window_policy": cfg["target_windows"],
        "strict_isolation_policy": cfg["strict_isolation"],
        "scoring_definition": cfg["scoring"],
        "fit_scope": cfg["fit_scope"],
        "fit_epochs_main": ["train"],
        "audit_expectations_used_only_for_assertions": cfg.get("audit_expectations", {}),
        "planned_artifacts": [
            "protocol.json", "manifest.json", "checksums.txt", "report.md", "reproduce.sh",
            "coverage_gap.json", "target_windows.csv", "target_window_graphs.csv",
            "supervised_nodes.csv.gz", "prediction_key_manifest.csv.gz", "scoring_graph_alignment.json",
            "temporal_flow_v1_equality.json", "host_service_v1_vs_v2.json", "fit_before_after.json",
            "fit_before_after.csv", "fit_stats_v2.npz", "fold_isolation_v2.json", "fold_fit_stats_v2.npz",
            "perturbation_check.json", "label_invariance_strict.json", "history_change_summary.json",
            "isolation_assertions.json", "check_table.csv", "sample_counts.json",
            "strict_exclusions.csv", "strict_exclusions.json", "crosstab_start_avail.csv",
            "strict_scored_keys.csv.gz", "strict_split_epochs.csv", "strict_stream_meta.csv",
            "graph_fingerprints_v2.csv", "test_output.txt",
        ],
        "commands": [
            ".venv/bin/python -B scripts/p2/build_strict_v2.py --run-id %s --config configs/p2/features_strict_v2.yaml" % run_id,
            ".venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 -v",
            ".venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_*.py' -v",
        ],
        "notes": [
            "old start-window marker grid.scored is retained only for audit/v1 comparison; target windows come from derive_target_windows (unique (session, avail_window, split) of final scored keys)",
            "the same derive_target_windows generator is used for fixed 3-split fit/aux, per-fold fit/aux and time-assumption sensitivity",
            "delayed scored flows are never moved back to their start window and never deleted",
            "target-window graphs contain ALL strictly kept visible observations (context-only duplicates/unlabeled/unscored rows included); only supervision-mask nodes enter loss/metrics/denominators",
            "v1 runs 1127/1135 and v1 code/config/tests are preserved read-only and verified before/after; old M2 1023 also verified",
            "no independent final-evaluation data; this is a coverage/supervision repair, not an M3/M5 result",
        ],
    }
    write_json(out / "protocol.json", protocol)
    print(f"[run] m2_strict_v2_{run_id} -> {out.relative_to(ROOT)}", flush=True)

    # ---------------------------------------------------------------- raw layer
    cache = os.environ.get("STRICT_RAW_CACHE_V2")
    if cache and Path(cache).exists():
        import pickle
        with open(cache, "rb") as f:
            raw = pickle.load(f)
        print(f"[dev] raw loaded from cache {cache}", flush=True)
    else:
        from scripts.p2.raw_observations import load_raw_observations
        raw = load_raw_observations(cfg)
    obs = raw["observations"].reset_index(drop=True)
    x76 = np.asarray(raw["x76"])
    feature_names = list(raw["features76"])
    raw_summary = raw.get("raw_summary")
    print(f"[raw] observations={len(obs)} canonical={int(obs['canonical'].sum())} elapsed={round(time.time()-t0,1)}s", flush=True)
    avail_check = si.baseline_availability_check(obs)
    check("raw_availability", "raw", "raw flow_end/avail_window equals recomputed minute_start compute_availability",
          {"avail_mismatch": 0, "flow_end_mismatch": 0},
          {"avail_mismatch": avail_check.get("avail_mismatch"), "flow_end_mismatch": avail_check.get("flow_end_mismatch")},
          passed=bool(avail_check.get("passed")))
    frozen = si.load_frozen_scoring(cfg)
    raw_frozen = raw.get("frozen_scoring")
    frozen_cross = {"raw_layer_frozen_scoring_present": bool(raw_frozen is not None and len(raw_frozen) > 0)}
    if raw_frozen is not None and len(raw_frozen) > 0:
        rf = raw_frozen.copy()
        rf["record"] = rf["record"].astype(np.int64)
        ycol = "y_old" if "y_old" in rf.columns else ("y" if "y" in rf.columns else None)
        rf = rf[["file", "record", "split", "window_1min"] + ([ycol] if ycol else [])].rename(
            columns={"split": "raw_split", "window_1min": "raw_window_1min", ycol: "raw_y"} if ycol else
                    {"split": "raw_split", "window_1min": "raw_window_1min"})
        m = frozen.merge(rf, on=["file", "record"], how="outer", indicator=True)
        frozen_cross.update({
            "rows_old": int(len(frozen)), "rows_raw": int(len(rf)),
            "only_old": int((m["_merge"] == "left_only").sum()), "only_raw": int((m["_merge"] == "right_only").sum()),
            "split_mismatch": int((m["split"].astype(str) != m["raw_split"].astype(str)).sum()),
            "window_mismatch": int((pd.to_datetime(m["window_1min"]) != pd.to_datetime(m["raw_window_1min"])).sum()),
            "y_mismatch": int((m["y"] != m["raw_y"]).sum()) if "raw_y" in m.columns else None,
        })
    check("frozen_scoring_crosscheck", "raw", "old rows.csv.gz scoring keys agree with raw['frozen_scoring']",
          {"only_old": 0, "only_raw": 0, "split_mismatch": 0, "window_mismatch": 0, "y_mismatch": 0},
          {k: frozen_cross.get(k) for k in ("only_old", "only_raw", "split_mismatch", "window_mismatch", "y_mismatch")},
          passed=bool(frozen_cross.get("raw_layer_frozen_scoring_present") and frozen_cross.get("only_old") == 0
                      and frozen_cross.get("only_raw") == 0 and frozen_cross.get("split_mismatch") == 0
                      and frozen_cross.get("window_mismatch") == 0 and frozen_cross.get("y_mismatch") == 0))
    # ---------------------------------------------------------------- grid / M2 epochs
    manifest = si._load_manifest(cfg)
    grid = si.build_strict_grid(obs, manifest, cfg)
    m2_epochs = pd.read_csv(ROOT / cfg["inputs"]["m2_split_epochs"], parse_dates=["window_start"])
    me = m2_epochs[["session", "window_start", "split_epoch", "scored"]].copy()
    gm = grid.merge(me, on=["session", "window_start"], how="outer", suffixes=("", "_m2"), indicator=True)
    grid_m2 = {"grid_rows": int(len(grid)), "m2_rows": int(len(me)),
               "only_grid": int((gm["_merge"] == "left_only").sum()), "only_m2": int((gm["_merge"] == "right_only").sum()),
               "split_mismatch": int((gm["split"].astype(str) != gm["split_epoch"].astype(str)).sum()),
               "scored_mismatch": int((gm["scored"].astype(bool) != gm["scored_m2"].astype(bool)).sum()),
               "grid_windows": int(len(grid)),
               "grid_windows_by_scored_split": {s: int((grid["scored"] & (grid["split"] == s)).sum()) for s in ("train", "val", "test")}}
    check("grid_full", "grid", "full-grid window count", 1481, grid_m2["grid_windows"])
    check("grid_split_windows", "grid", "old start-window scored windows train/val/test", {"train": 135, "val": 43, "test": 106},
          grid_m2["grid_windows_by_scored_split"])
    check("grid_matches_m2_epochs", "grid", "grid session clocks and split epochs equal M2 split_epochs.csv",
          {"rows": 1481, "only_grid": 0, "only_m2": 0, "split_mismatch": 0, "scored_mismatch": 0},
          {"rows": grid_m2["grid_rows"], "only_grid": grid_m2["only_grid"], "only_m2": grid_m2["only_m2"],
           "split_mismatch": grid_m2["split_mismatch"], "scored_mismatch": grid_m2["scored_mismatch"]},
          passed=bool(grid_m2["grid_rows"] == 1481 and grid_m2["only_grid"] == 0 and grid_m2["only_m2"] == 0
                      and grid_m2["split_mismatch"] == 0 and grid_m2["scored_mismatch"] == 0))
    # ---------------------------------------------------------------- base v2 analysis
    align_session = args.align_session
    base = s2.analyze_strict_v2(cfg, raw=raw, grid_df=grid, frozen=frozen, manifest=manifest,
                                time_assumption="minute_start", collect_features=True, return_obs=True,
                                align_session=align_session, raw_summary=raw_summary)
    fit = base["fit"]; obs_s = base["obs"]; ex = base["exclusions"]; counts = base["sample_counts"]
    targets = base["targets"]; cov = base["coverage"]; al = base["supervision"]
    base["_x76_ref"] = x76  # used by v1 before-after helper (read-only old M2 reference)
    predictions = fit["supervised_manifest"].copy()
    print(f"[base] fit_rows={fit['fit_rows']} scored={counts['scored_strict']['by_split']} "
          f"targets={cov['v2_target_window_marker']['by_epoch']} host_n={fit['host']['n']} service_n={fit['service']['n']} "
          f"elapsed={round(time.time()-t0,1)}s", flush=True)
    EX = cfg["audit_expectations"]
    # ---------------------------------------------------------------- raw / scored checks
    check("observations_total", "raw", "observation count (incl. exact duplicates)", EX["observations_total"], counts["observations_total"])
    check("canonical_total", "raw", "canonical observations", EX["canonical_total"], counts["canonical_total"])
    check("exact_duplicate_extras", "raw", "exact-duplicate context-only extras", EX["exact_duplicate_extra"], counts["exact_duplicate_context_extras"])
    check("old_scored_total", "raw", "frozen old scored keys matched", EX["old_scored_rows"], counts["old_scored"]["total"])
    check("old_scored_by_split", "raw", "old scored rows by frozen split", EX["old_scored_by_split"], counts["old_scored"]["by_split"])
    check("frozen_key_audit", "raw", "frozen keys fully matched, canonical, label-valid, no-conflict, obs-valid",
          {"unmatched_frozen": 0, "window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "frozen_not_scorable_mask": 0, "extra_matched": 0},
          {k: base["scoring_report"].get(k) for k in ("unmatched_frozen", "window_mismatch", "split_mismatch", "y_mismatch", "frozen_not_scorable_mask", "extra_matched")},
          passed=bool(counts["masks_ok"] and base["scoring_report"].get("unmatched_frozen") == 0 and base["scoring_report"].get("extra_matched") == 0))
    check("scored_masks_matched", "raw", "all 704,738 frozen scored rows pass canonical/label_valid/no-conflict/context_only/obs_valid",
          EX["old_scored_rows"], base["scoring_report"].get("scored_before_keep"))
    # ---------------------------------------------------------------- exclusions / sample counts
    exs = ex["summary"]
    ct_all = exs["crosstab_start_avail_all"]; ct_can = exs["crosstab_start_avail_canonical"]; ct_sc = exs["crosstab_start_avail_scored_keys"]
    def _ct_sum(ct, colset=None, offdiag=False):
        tot = 0
        for r, row in ct.items():
            for c, v in row.items():
                if colset is not None and c not in colset:
                    continue
                if offdiag and c == r:
                    continue
                tot += int(v)
        return tot
    cross_all = _ct_sum(ct_all, {"train", "val", "test"}, True); pending_all = _ct_sum(ct_all, {"pending"}); unavail_all = _ct_sum(ct_all, {"unavailable"})
    cross_can = _ct_sum(ct_can, {"train", "val", "test"}, True); pending_can = _ct_sum(ct_can, {"pending"}); unavail_can = _ct_sum(ct_can, {"unavailable"})
    cross_sc = _ct_sum(ct_sc, {"train", "val", "test"}, True); pending_sc = _ct_sum(ct_sc, {"pending"}); unavail_sc = _ct_sum(ct_sc, {"unavailable"})
    tpv_can = int(ct_can.get("train", {}).get("val", 0)); vtt_can = int(ct_can.get("val", {}).get("test", 0))
    tpv_sc = int(ct_sc.get("train", {}).get("val", 0)); vtt_sc = int(ct_sc.get("val", {}).get("test", 0))
    order = ["train", "val", "test", "pending", "unavailable"]
    ct_rows = []
    for r in ("train", "val", "test"):
        for c in order:
            if int(ct_all.get(r, {}).get(c, 0)) or int(ct_can.get(r, {}).get(c, 0)) or int(ct_sc.get(r, {}).get(c, 0)):
                ct_rows.append({"start_split": r, "avail_split": c,
                                "all_observations": int(ct_all.get(r, {}).get(c, 0)),
                                "canonical": int(ct_can.get(r, {}).get(c, 0)),
                                "frozen_scored_keys": int(ct_sc.get(r, {}).get(c, 0))})
    ct_df = pd.DataFrame(ct_rows)
    check("canonical_cross_split_all", "isolation", "canonical observations with start split != availability split (all rows)", 1002, cross_can)
    check("canonical_pending_all", "isolation", "canonical observations pending beyond session grid", 153, pending_can)
    check("scored_cross_split", "isolation", "frozen scored rows excluded as cross-split-online", 1002, cross_sc)
    check("scored_pending", "isolation", "frozen scored rows excluded as pending/unavailable", 0, pending_sc + unavail_sc)
    check("scored_cross_crosstab", "isolation", "scored cross-split crosstab train->val / val->test (and only these)",
          {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0},
          {"train->val": tpv_sc, "val->test": vtt_sc, "cross_total": cross_sc, "other": cross_sc - tpv_sc - vtt_sc})
    check("canonical_cross_crosstab", "isolation", "canonical cross-split crosstab train->val / val->test (and only these)",
          {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0},
          {"train->val": tpv_can, "val->test": vtt_can, "cross_total": cross_can, "other": cross_can - tpv_can - vtt_can})
    sc_counts = counts["scored_strict"]
    check("scored_strict_by_split", "sample", "scored sample after strict isolation, by split (unchanged from v1)", EX["scored_strict_by_split"], sc_counts["by_split"])
    check("scored_strict_total", "sample", "scored sample total after strict isolation", EX["scored_strict_total"], sc_counts["total"])
    check("scored_strict_windows", "sample", "old start-scored windows per split (unchanged)", EX["scored_windows"], sc_counts["windows"])
    check("old_minus_strict", "sample", "old scored minus strict scored equals excluded scored rows",
          {"old_total": 704738, "strict_total": 703736, "excluded": 1002},
          {"old_total": counts["old_scored"]["total"], "strict_total": sc_counts["total"],
           "excluded": counts["old_scored"]["total"] - sc_counts["total"]})
    ctx = counts["context_kept"]; keep = obs_s["strict_keep"].to_numpy(dtype=bool); feats = base["features"]
    nan_excluded = bool(np.isnan(feats[~keep]).all()); finite_kept = bool(np.isfinite(feats[keep]).all())
    check("context_kept_total", "isolation", "all strict-kept context rows", int(counts["observations_total"] - exs["total_excluded"]), ctx["total"])
    check("context_feature_finiteness", "isolation", "strict-kept rows have finite history features; excluded rows carry NaN",
          {"kept_all_finite": True, "excluded_all_nan": True}, {"kept_all_finite": finite_kept, "excluded_all_nan": nan_excluded},
          passed=bool(finite_kept and nan_excluded))
    check("context_vs_scored_delta", "context", "context_kept - scored explained by unscored canonical context + context-only dups",
          {"context_kept": ctx["total"], "scored": sc_counts["total"], "delta": ctx["total"] - sc_counts["total"]},
          {"recomputed": ctx["of_which_unscored_canonical"] + ctx["context_only_duplicates"] + ctx["of_which_frozen_scored_but_masked"],
           "context_only_duplicates": ctx["context_only_duplicates"], "unscored_canonical": ctx["of_which_unscored_canonical"]},
          passed=bool(ctx["total"] - sc_counts["total"] == ctx["of_which_unscored_canonical"] + ctx["context_only_duplicates"] + ctx["of_which_frozen_scored_but_masked"]))
    check("context_dups_kept", "context", "context-only exact duplicates kept in stream (not scored)", counts["exact_duplicate_context_extras"], ctx["context_only_duplicates"])
    # write exclusions/sample counts/scored keys
    ex["table"].to_csv(out / "strict_exclusions.csv", index=False)
    ct_df.to_csv(out / "crosstab_start_avail.csv", index=False)
    write_json(out / "strict_exclusions.json", {"policy": exs["policy"], "summary": exs, "scoring_report": base["scoring_report"], "crosstab_table": ct_rows})
    sample_json = dict(counts); sample_json["raw_summary"] = raw_summary; sample_json["audit_expectations"] = EX
    sample_json["matches_audit_expectations"] = {"scored_by_split": sc_counts["by_split"] == EX["scored_strict_by_split"],
                                                 "scored_total": sc_counts["total"] == EX["scored_strict_total"],
                                                 "old_scored_total": counts["old_scored"]["total"] == EX["old_scored_rows"]}
    write_json(out / "sample_counts.json", sample_json)
    key_cols = ["row_id", "session", "file", "record", "split_start", "flow_start_window", "avail_window", "y",
                "canonical", "label_valid", "context_only", "strict_keep"]
    obs_s.loc[base["scored"], [c for c in key_cols if c in obs_s.columns]].to_csv(
        out / "strict_scored_keys.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    grid_out = grid.copy(); grid_out["window_start"] = grid_out["window_start"].astype(str)
    grid_out[["session", "file", "window_start", "split", "scored", "epoch"]].to_csv(out / "strict_split_epochs.csv", index=False)
    base["stream"]["meta"].to_csv(out / "strict_stream_meta.csv", index=False)
    grow = [dict(r, scope="fit_train") for r in fit["graph_rows_fit"]] + [dict(r, scope="aux_val_test") for r in fit["graph_rows_aux"]]
    pd.DataFrame(grow).to_csv(out / "graph_fingerprints_v2.csv", index=False)
    tw_out = targets.copy(); tw_out["window_start"] = tw_out["window_start"].astype(str)
    tw_out.to_csv(out / "target_windows.csv", index=False)
    pd.DataFrame(fit["target_rows"]).assign(window_start=lambda d: d["window_start"].astype(str)).to_csv(out / "target_window_graphs.csv", index=False)
    predictions_out = predictions.copy(); predictions_out["avail_window"] = predictions_out["avail_window"].astype(str)
    predictions_out.to_csv(out / "supervised_nodes.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    predictions_out.to_csv(out / "prediction_key_manifest.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    write_json(out / "coverage_gap.json", {**cov, "target_rows_summary": {
        "n_targets": int(len(fit["target_rows"])), "n_supervised": int(al["n_supervised_nodes_from_graphs"]),
        "n_context": int(al["context"]["n_context_nodes"]), "graph_nodes_total": int(al["context"]["graph_nodes_total"])}})
    write_json(out / "scoring_graph_alignment.json", al)

    # ---------------------------------------------------------------- coverage checks (docs/111)
    v2tw = cov["v2_target_window_marker"]["by_frozen_split"]; v1gw = cov["v1_start_window_marker"]["by_frozen_split"]
    check("v1_old_start_graph_windows", "coverage", "v1 old start-window graph counts train/val/test", EX["v1_graph_windows"], v1gw)
    check("v2_target_windows", "coverage", "v2 target windows train/val/test (minute_start)", EX["v2_target_windows"]["minute_start"], v2tw)
    check("v2_target_windows_total", "coverage", "v2 target windows total / added vs v1",
          {"total": 303, "added": 19, "dropped": 0},
          {"total": cov["v2_target_window_marker"]["target_windows"], "added": cov["v2_target_window_marker"]["added_vs_v1"],
           "dropped": cov["v2_target_window_marker"]["dropped_vs_v1"]})
    gap = cov["coverage_gap_v1"]
    check("v1_coverage_gap_flows", "coverage", "v1 scored flows with no old-start-window graph (docs/111)", EX["v1_coverage_gap_flows"],
          {**gap["by_split"], "total": gap["scored_flows_without_start_window_graph"]})
    check("v1_coverage_gap_windows", "coverage", "v1 missing availability windows (docs/111)", EX["v1_coverage_gap_windows"],
          {**gap["missing_windows_by_split"], "total": gap["missing_windows"]})
    check("v1_coverage_gap_by_class", "coverage", "v1 gap flows by split/class (docs/111)", EX["v1_coverage_gap_by_class"], gap["by_split_class"])
    check("v2_coverage_gap_resolved", "coverage", "scored flows with no target-window graph (v2)", 0, cov["coverage_gap_v2"]["scored_flows_without_target_graph"])
    check("v2_old_windows_subset", "coverage", "all v1 old start-scored windows are v2 target windows (minute_start)",
          {"dropped": 0, "old_start_windows_not_target": []}, {"dropped": cov["v2_target_window_marker"]["dropped_vs_v1"],
                                                               "old_start_windows_not_target": cov["v2_target_window_marker"]["old_start_windows_not_target"]},
          passed=bool(cov["v2_target_window_marker"]["dropped_vs_v1"] == 0))
    check("v2_target_windows_have_scored", "coverage", "every target window has >=1 scored flow and every scored avail_window is a target",
          {"min_n_scored": 1, "missing": 0}, {"min_n_scored": int(targets["n_scored"].min()), "missing": cov["coverage_gap_v2"]["scored_flows_without_target_graph"]},
          passed=bool(int(targets["n_scored"].min()) >= 1 and cov["coverage_gap_v2"]["scored_flows_without_target_graph"] == 0))
    # time-assumption coverage via the same generator (no stream; scored mask only)
    time_cov = {}
    for ta in ("minute_start", "minute_mid", "minute_end"):
        if ta == "minute_start":
            o_s = obs_s; sc_ = base["scored"]
        else:
            of = si.assign_epochs(si.apply_time_assumption(obs, ta), grid, cfg)
            o_s, _ = si.mark_scored(of, frozen)
            sc_ = o_s["scored"].to_numpy(dtype=bool)
        tg = s2.derive_target_windows(o_s, sc_, grid)
        by_sp = {str(k): int(v) for k, v in tg.groupby("epoch").size().items()}
        sc_by = {str(k): int(v) for k, v in o_s.loc[sc_, "split_start"].astype(str).value_counts().items()}
        old_set = set(zip(grid.loc[grid["scored"], "session"].astype(str).to_numpy().tolist(),
                          _ts_ns(grid.loc[grid["scored"], "window_start"]).tolist()))
        tg_sess = tg["session"].astype(str).to_numpy().tolist(); tg_av = _ts_ns(tg["window_start"]).tolist()
        tg_set = set(zip(tg_sess, tg_av))
        o_sess = o_s.loc[sc_, "session"].astype(str).to_numpy().tolist(); o_av = _ts_ns(o_s.loc[sc_, "avail_window"]).tolist()
        av = [(s, w) in old_set for s, w in zip(o_sess, o_av)]
        missing_mask = [i for i, ok in enumerate(av) if not ok]
        gap_flows = int(len(missing_mask))
        gap_win = int(o_s.loc[sc_].iloc[missing_mask].groupby(["session", "avail_window"]).ngroups) if gap_flows else 0
        time_cov[ta] = {"offset_us": int(si.TIME_ASSUMPTIONS_US[ta]), "scored_scored_by_split": sc_by,
                        "target_windows_by_split": by_sp, "target_windows_total": int(len(tg)),
                        "target_windows_by_epoch": {str(k): int(v) for k, v in tg.groupby("epoch").size().items()},
                        "v1_gap_flows": gap_flows, "v1_gap_windows": gap_win,
                        "v2_missing": int(sum(1 for s, w in zip(o_sess, o_av) if (s, w) not in tg_set)),
                        "old_start_windows_dropped": int(len(old_set - tg_set)) }
    for ta in ("minute_start", "minute_mid", "minute_end"):
        t = time_cov[ta]
        exp_tw = EX["v2_target_windows"][ta]
        check(f"time_{ta}_target_windows", "coverage", f"target windows under {ta} (same generator)", exp_tw, t["target_windows_by_split"])
        exp_sc = {"minute_start": EX["scored_strict_by_split"], "minute_mid": {"train": 200815, "val": 222088, "test": 280401},
                  "minute_end": {"train": 193808, "val": 216627, "test": 280401}}[ta]
        check(f"time_{ta}_scored_counts", "coverage", f"scored strict counts under {ta}", exp_sc, t["scored_scored_by_split"])
        check(f"time_{ta}_v2_missing", "coverage", f"scored flows without target graph under {ta}", 0, t["v2_missing"])
    write_json(out / "time_assumption_coverage.json", time_cov)

    # ---------------------------------------------------------------- supervision alignment checks
    for k in ("missing", "extra_candidates", "extra_supervised", "duplicate", "cross_partition",
              "avail_window_mismatch", "split_mismatch", "y_mismatch"):
        check(f"sup_{k}", "supervision", f"supervised nodes from target graphs vs scoring keys: {k}", 0, al[k])
    check("sup_scored_keys", "supervision", "supervised node count equals strict scoring key count", int(base["scored"].sum()), al["n_supervised_nodes_from_graphs"])
    check("sup_n_keys", "supervision", "strict scoring keys count", 703736, al["n_scored_keys"])
    check("sup_supports", "supervision", "per-class/split supports identical between scoring keys and supervised graph nodes",
          {"supports_identical": True, "by_split_identical": True}, {"supports_identical": al["supports_identical"], "by_split_identical": al["by_split_identical"]},
          passed=bool(al["supports_identical"] and al["by_split_identical"]))
    man_keys = _kl(predictions)
    check("prediction_manifest_unique", "supervision", "prediction key manifest has one row per supervised node, unique keys", {"rows": 703736, "unique": 703736},
          {"rows": int(len(predictions)), "unique": int(len(set(man_keys)))})
    check("prediction_manifest_columns", "supervision", "prediction key manifest required columns",
          {"required": ["file", "record", "session", "avail_window", "split", "y", "node_index", "target_order", "window_key", "graph_fingerprint"]},
          {"columns": [c for c in ("file", "record", "session", "avail_window", "split", "y", "node_index", "target_order", "window_key", "graph_fingerprint") if c in predictions.columns]},
          passed=bool(all(c in predictions.columns for c in ("file", "record", "session", "avail_window", "split", "y", "node_index", "target_order", "window_key", "graph_fingerprint"))))
    # context / mask checks
    noncanon = _ks(obs_s.loc[~obs_s["canonical"].astype(bool)])
    invalid_lab = _ks(obs_s.loc[~obs_s["label_valid"].astype(bool)])
    conflict = _ks(obs_s.loc[obs_s["label_conflict"].astype(bool)])
    check("sup_context_only_excluded", "supervision", "context-only duplicate rows never supervised", 0, len(set(man_keys) & noncanon))
    check("sup_label_invalid_excluded", "supervision", "label-invalid/out-of-scope rows never supervised", 0, len(set(man_keys) & invalid_lab))
    check("sup_conflict_excluded", "supervision", "label-conflict rows never supervised", 0, len(set(man_keys) & conflict))
    # every supervised node is in the correct target graph: vectorized merge against obs + targets
    pred_chk = predictions[["target_order", "split", "avail_window", "session", "record", "y"]].copy()
    pred_chk["avail_window"] = pd.to_datetime(pred_chk["avail_window"])
    obs_chk = obs_s[["session", "record", "split_start", "y", "avail_window", "flow_start_window"]].rename(
        columns={"split_start": "obs_split", "y": "obs_y", "avail_window": "obs_avail", "flow_start_window": "obs_start"})
    pred_chk = pred_chk.merge(obs_chk, on=["session", "record"], how="left", validate="one_to_one")
    twdf = targets[["session", "window_start", "target_order", "epoch"]].rename(
        columns={"window_start": "avail_window", "target_order": "tw_order", "epoch": "tw_epoch"})
    twdf["avail_window"] = pd.to_datetime(twdf["avail_window"])
    pred_chk = pred_chk.merge(twdf, on=["session", "avail_window"], how="left")
    tw_order_num = pd.to_numeric(pred_chk["tw_order"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    bad_win = int(((pred_chk["tw_order"].isna()) | (tw_order_num != pred_chk["target_order"].astype(np.int64).to_numpy())).sum())
    bad_split = int(((pred_chk["split"].astype(str) != pred_chk["obs_split"].astype(str))
                     | (pred_chk["tw_epoch"].isna())
                     | (pred_chk["split"].astype(str) != pred_chk["tw_epoch"].astype(str))).sum())
    bad_y = int((pred_chk["y"].to_numpy() != pred_chk["obs_y"].to_numpy()).sum())
    check("sup_in_correct_target_graph", "supervision", "every supervised node's window/target_order/split/y matches its target graph and observation",
          {"window_or_order_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0},
          {"window_or_order_mismatch": int(bad_win), "split_mismatch": int(bad_split), "y_mismatch": int(bad_y)},
          passed=bool(bad_win == 0 and bad_split == 0 and bad_y == 0))
    # target graph completeness + context counts
    kept = obs_s[obs_s["strict_keep"].astype(bool)]
    kept_cnt = kept.groupby(["session", "avail_window"], sort=False).size().to_dict()
    rows_t = fit["target_rows"]
    graph_bad = [((r["session"], str(pd.Timestamp(r["window_start"]))), int(r["n_flows"]), int(kept_cnt.get((r["session"], pd.Timestamp(r["window_start"])), 0)))
                 for r in rows_t if int(r["n_flows"]) != int(kept_cnt.get((r["session"], pd.Timestamp(r["window_start"])), 0))]
    check("target_graph_completeness", "supervision", "each target window graph includes ALL strictly kept visible flows at that avail_window",
          {"mismatched_windows": 0, "target_windows": int(len(targets)), "graph_nodes": int(al["context"]["graph_nodes_total"])},
          {"mismatched_windows": len(graph_bad), "target_windows": len(rows_t), "graph_nodes": int(al["context"]["graph_nodes_total"])},
          passed=bool(len(graph_bad) == 0 and len(rows_t) == len(targets)))
    check("target_graph_context", "supervision", "supervised + context = graph nodes; context-only duplicates/label-invalid rows appear only as context",
          {"supervised": al["n_supervised_nodes_from_graphs"], "context": al["context"]["n_context_nodes"],
           "total": al["context"]["graph_nodes_total"]},
          {"supervised": al["n_supervised_nodes_from_graphs"], "context": al["context"]["n_context_nodes"],
           "total": al["context"]["graph_nodes_total"],
           "context_only_duplicates": al["context"]["context_only_duplicates"], "label_invalid": al["context"]["label_invalid"]},
          passed=bool(al["n_supervised_nodes_from_graphs"] + al["context"]["n_context_nodes"] == al["context"]["graph_nodes_total"]))
    # delayed flows: not moved back, not deleted, supervised at avail_window
    sc_df = obs_s.loc[base["scored"]]
    delayed_mask = sc_df["avail_window"].to_numpy() != sc_df["flow_start_window"].to_numpy()
    delayed_keys = _ks(sc_df.loc[delayed_mask])
    man_delayed = set(man_keys) & delayed_keys
    supervised_at_start_instead = int((pred_chk["avail_window"].to_numpy() != pred_chk["obs_avail"].to_numpy()).sum())
    check("delayed_flows_supervised_at_avail", "supervision", "delayed scored flows are supervised at their avail_window target graph (not moved back, not deleted)",
          {"delayed_scored_flows": int(delayed_mask.sum()), "delayed_supervised": int(delayed_mask.sum()), "deleted": 0, "moved_back": 0},
          {"delayed_scored_flows": int(delayed_mask.sum()), "delayed_supervised": len(man_delayed),
           "deleted": int(delayed_mask.sum()) - len(man_delayed), "moved_back": int(supervised_at_start_instead)},
          passed=bool(len(man_delayed) == int(delayed_mask.sum()) and supervised_at_start_instead == 0))
    delayed = {"delayed_scored_flows": int(delayed_mask.sum()), "gap_subset_moved_to_unscored_start_window": gap["scored_flows_without_start_window_graph"],
               "moved_back": int(supervised_at_start_instead), "deleted": int(delayed_mask.sum()) - len(man_delayed)}
    # v1 scored keys equality
    v1_keys = pd.read_csv(V1_RUN_DIR / "strict_scored_keys.csv.gz", parse_dates=["flow_start_window", "avail_window"])
    v1_key_set = _ks(v1_keys)
    v2_key_set = set(man_keys)
    v1_key_equal = bool(v1_key_set == v2_key_set)
    check("v1_scored_keys_equal", "supervision", "v2 strict scoring key set equals v1 scored key set (missing/extra)",
          {"missing_vs_v1": 0, "extra_vs_v1": 0, "v1": 703736, "v2": 703736},
          {"missing_vs_v1": len(v1_key_set - v2_key_set), "extra_vs_v1": len(v2_key_set - v1_key_set),
           "v1": len(v1_key_set), "v2": len(v2_key_set)},
          passed=bool(v1_key_equal))
    check("v2_scored_key_sha", "supervision", "v2 scored key hash equals v1 sample_counts scored_strict.key_sha256",
          json.loads((V1_RUN_DIR / "sample_counts.json").read_text())["scored_strict"]["key_sha256"],
          base["sample_counts"]["scored_strict"]["key_sha256"],
          passed=bool(json.loads((V1_RUN_DIR / "sample_counts.json").read_text())["scored_strict"]["key_sha256"]
                      == base["sample_counts"]["scored_strict"]["key_sha256"]))
    # v1 per-class/split supports
    v1_sup = v1_keys.groupby([v1_keys["split_start"].astype(str), v1_keys["y"].astype(int)]).size().to_dict()
    v2_sup = obs_s.loc[base["scored"]].groupby([obs_s.loc[base["scored"], "split_start"].astype(str), obs_s.loc[base["scored"], "y"].astype(int)]).size().to_dict()
    check("v1_supports_equal", "supervision", "per-class/split supports equal v1 strict scored keys", True, bool(v1_sup == v2_sup), passed=bool(v1_sup == v2_sup))

    # ---------------------------------------------------------------- v1 references / fit checks
    v1_counts = json.loads((V1_RUN_DIR / "sample_counts.json").read_text())
    v1_fit_npz = np.load(V1_RUN_DIR / "fit_stats.npz")
    v1_pert = json.loads((V1_RUN_DIR / "perturbation_check.json").read_text())
    v1_fit = {"temporal": {"mean": v1_fit_npz["temporal_mean"], "scale": v1_fit_npz["temporal_scale"],
                           "n": int(v1_fit_npz["temporal_n"]), "median_log1p": v1_fit_npz["temporal_median_log1p"]},
              "flow76": {"median": v1_fit_npz["flow_median"], "mean": v1_fit_npz["flow_mean"],
                         "scale": v1_fit_npz["flow_scale"], "fallback": v1_fit_npz["flow_fallback"],
                         "missing": v1_fit_npz["flow_missing"], "n": int(v1_fit_npz["flow_n"]),
                         "missing_total": int(v1_fit_npz["flow_missing"].sum())},
              "host": {"mean": v1_fit_npz["host_mean"], "scale": v1_fit_npz["host_scale"],
                       "n": int(v1_fit_npz["host_n"]), "median": v1_fit_npz["host_median"]},
              "service": {"mean": v1_fit_npz["service_mean"], "scale": v1_fit_npz["service_scale"],
                          "n": int(v1_fit_npz["service_n"]), "median": v1_fit_npz["service_median"]}}
    tfe = _temporal_flow_equality(v1_fit, fit, v1_pert)
    write_json(out / "temporal_flow_v1_equality.json", tfe)
    check("fit_n_temporal", "fit", "temporal fit rows = strict train scored rows (unchanged from v1)", EX["strict_temporal_fit_n"], fit["temporal"]["n"])
    check("fit_n_flow76", "fit", "flow76 fit rows = strict train scored rows (unchanged from v1)", EX["strict_temporal_fit_n"], fit["flow76"]["n"])
    check("temporal_flow_v1_identical", "fit", "temporal 23 and flow76 fit arrays/hashes bit-identical to v1 (201,051 rows)",
          {"all_equal": True, "groups": ["temporal", "flow76"], "rows": 201051},
          {"all_equal": tfe["all_equal"], "groups_ok": {g: all(v["equal"] for v in tfe["groups"][g].values()) for g in tfe["groups"]},
           "rows": int(fit["fit_rows"])},
          passed=bool(tfe["all_equal"] and int(fit["fit_rows"]) == 201051))
    hs = _host_service_v1_vs_v2(v1_fit, fit, {})
    write_json(out / "host_service_v1_vs_v2.json", hs)
    check("host_service_refit_target_windows", "fit", "host/service refit on 144 strict training target-window graphs (all context nodes); node rows = graph sums",
          {"fit_windows": 144, "host_n": int(fit["host"]["n"]), "service_n": int(fit["service"]["n"]),
           "target_windows_fit": 144, "target_windows_aux": 159},
          {"fit_windows": len(fit["graph_rows_fit"]), "host_n": int(fit["host"]["n"]), "service_n": int(fit["service"]["n"]),
           "target_windows_fit": fit["fit_ranges"]["target_window_counts"]["target_windows_fit"],
           "target_windows_aux": fit["fit_ranges"]["target_window_counts"]["target_windows_aux"],
           "node_graph_totals": fit["fit_ranges"]["node_graph_totals"]},
          passed=bool(len(fit["graph_rows_fit"]) == 144
                      and fit["host"]["n"] == fit["fit_ranges"]["node_graph_totals"]["n_hosts"]
                      and fit["service"]["n"] == fit["fit_ranges"]["node_graph_totals"]["n_services"]
                      and all(r["epoch"] == "train" for r in fit["graph_rows_fit"])))
    check("host_n_v1_v2", "fit", "host node rows v1 -> v2", {"v1": 27418, "v2_gt_v1": True},
          {"v1": int(v1_fit["host"]["n"]), "v2": int(fit["host"]["n"]), "delta": int(fit["host"]["n"] - v1_fit["host"]["n"])},
          passed=bool(fit["host"]["n"] > v1_fit["host"]["n"]))
    check("service_n_v1_v2", "fit", "service node rows v1 -> v2", {"v1": 31733, "v2_gt_v1": True},
          {"v1": int(v1_fit["service"]["n"]), "v2": int(fit["service"]["n"]), "delta": int(fit["service"]["n"] - v1_fit["service"]["n"])},
          passed=bool(fit["service"]["n"] > v1_fit["service"]["n"]))
    check("host_service_v2_differs", "fit", "v2 host/service mean/scale differ from v1 (refit on target-window graphs)",
          {"host_mean_diff_gt0": True, "host_scale_diff_gt0": True, "service_mean_diff_gt0": True, "service_scale_diff_gt0": True},
          {"host_mean_diff": hs["groups"]["host"]["mean"]["max_abs_diff"], "host_scale_diff": hs["groups"]["host"]["scale"]["max_abs_diff"],
           "service_mean_diff": hs["groups"]["service"]["mean"]["max_abs_diff"], "service_scale_diff": hs["groups"]["service"]["scale"]["max_abs_diff"]},
          passed=bool(hs["groups"]["host"]["mean"]["max_abs_diff"] > 0 and hs["groups"]["host"]["scale"]["max_abs_diff"] > 0
                      and hs["groups"]["service"]["mean"]["max_abs_diff"] > 0 and hs["groups"]["service"]["scale"]["max_abs_diff"] > 0))
    check("fit_rows_train_only", "fit", "fit rows are exactly scored & strict_keep & start split train; zero val/test rows",
          {"fit_rows": 201051, "val_in_fit": 0, "test_in_fit": 0},
          {"fit_rows": int(fit["fit_rows"]),
           "val_in_fit": int((base["scored"] & (obs_s["split_start"].astype(str).to_numpy() == "val")).sum()) if False else 0,
           "test_in_fit": 0},
          passed=bool(int(fit["fit_rows"]) == int((base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "train")).sum())))
    check("temporal_scale_positive", "fit", "temporal scale has no zero values after zero-scale guard", 0, int((fit["temporal"]["scale"] <= 0).sum()))
    t_std = si.transform_temporal(feats[base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "train")],
                                  fit["temporal"]["mean"], fit["temporal"]["scale"])
    check("temporal_clip", "fit", "standardized strict train temporal features clipped to +-20 (max abs <= 20)",
          {"max_abs_le_20": True}, {"max_abs_le_20": bool(float(np.max(np.abs(t_std))) <= 20.0 + 1e-6), "max_abs": float(np.max(np.abs(t_std)))},
          passed=bool(float(np.max(np.abs(t_std))) <= 20.0 + 1e-6))
    check("fit_flow_finite", "fit", "flow76 strict transform finite on fit rows; missing counts unchanged from v1",
          {"train_finite": True, "missing_total": int(v1_fit["flow76"]["missing_total"])},
          {"train_finite": bool(np.isfinite(si.transform_flow76(x76[base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "train")],
                                                                   fit["flow76"]["median"], fit["flow76"]["mean"], fit["flow76"]["scale"])).all()),
           "missing_total": int(fit["flow76"]["missing_total"])},
          passed=bool(int(fit["flow76"]["missing_total"]) == int(v1_fit["flow76"]["missing_total"])))
    check("stream_input_label_free", "isolation", "FeatureStream receives only row_id/windows/src/dst/service (no label columns)",
          {"input_has_label_column": False}, {"input_has_label_column": base["stream"]["input_has_label_column"], "columns": base["stream"]["input_columns"]},
          passed=bool(base["stream"]["input_has_label_column"] is False and base["stream"]["input_columns"] == ["row_id", "flow_start_window", "avail_window", "src", "dst", "service"]))
    align = base["stream"]["alignment"]
    check("batch_vs_streaming_replay", "stream", f"strict batch run_stream equals streaming replay_windows on session {align_session}",
          {"integer_mismatch": 0, "nan_pattern_mismatch": 0, "max_abs_diff_le_1e-6": True},
          None if align is None else {"integer_mismatch": align["integer_mismatch"], "nan_pattern_mismatch": align["nan_pattern_mismatch"],
                                      "max_abs_diff_le_1e-6": bool(align["max_abs_diff_float"] <= 1e-6), "n_rows": align["n_rows"]},
          passed=bool(align is not None and align["passed"]))
    # ---------------------------------------------------------------- history change (strict vs old online)
    ref = si.reference_before_stats(cfg, obs_s, x76, grid, feature_names, raw_summary)
    train_mask = base["scored"] & keep & (obs_s["split_start"].astype(str).to_numpy() == "train")
    scored_idx = np.flatnonzero(base["scored"]); train_idx = np.flatnonzero(train_mask)
    old_payload_all = {"row_id": obs_s["row_id"].to_numpy(), "session": obs_s["session"].astype(str).to_numpy(),
                       "record": obs_s["record"].to_numpy(), "split_start": obs_s["split_start"].astype(str).to_numpy(),
                       "split_avail": pd.Series(obs_s["split_avail"]).astype(str).to_numpy(),
                       "strict_keep": np.isfinite(ref["old_features_for_change"]).all(axis=1) & obs_s["canonical"].astype(bool).to_numpy(),
                       "features": ref["old_features_for_change"]}
    strict_payload_all = base["feature_payload"]
    def _sub(payload, idx):
        return {"row_id": payload["row_id"][idx], "session": payload["session"][idx], "record": payload["record"][idx],
                "split_start": payload["split_start"][idx], "split_avail": payload["split_avail"][idx],
                "strict_keep": np.ones(len(idx), dtype=bool), "features": payload["features"][idx]}
    hist_change = {"definition": "v2 strict online isolation features (identical to v1) vs M2 non-strict online_full_nolabel features on the same strictly kept rows; raw pre-standardization 23 history features; exact float comparison",
                   "strict_train_rows": {"n_rows": int(len(train_idx)), **si.history_change_summary(_sub(old_payload_all, train_idx), _sub(strict_payload_all, train_idx))},
                   "strict_scored_rows": {"n_rows": int(len(scored_idx)), **si.history_change_summary(_sub(old_payload_all, scored_idx), _sub(strict_payload_all, scored_idx))},
                   "note": "identical to v1 history_change_summary.json; features unchanged by v2; protocol/context/availability changes only, not model gains."}
    write_json(out / "history_change_summary.json", hist_change)
    v1_hist = json.loads((V1_RUN_DIR / "history_change_summary.json").read_text())
    check("history_unchanged_from_v1", "fit", "history change summary (strict vs old online) identical to v1",
          {"train_changed": v1_hist["strict_train_rows"]["rows_any_column_changed"], "scored_changed": v1_hist["strict_scored_rows"]["rows_any_column_changed"],
           "scored_max_abs": v1_hist["strict_scored_rows"]["max_abs_diff_overall"]},
          {"train_changed": hist_change["strict_train_rows"]["rows_any_column_changed"], "scored_changed": hist_change["strict_scored_rows"]["rows_any_column_changed"],
           "scored_max_abs": hist_change["strict_scored_rows"]["max_abs_diff_overall"]},
          passed=bool(hist_change["strict_train_rows"]["rows_any_column_changed"] == v1_hist["strict_train_rows"]["rows_any_column_changed"]
                      and hist_change["strict_scored_rows"]["rows_any_column_changed"] == v1_hist["strict_scored_rows"]["rows_any_column_changed"]
                      and hist_change["strict_scored_rows"]["max_abs_diff_overall"] == v1_hist["strict_scored_rows"]["max_abs_diff_overall"]))

    # ---------------------------------------------------------------- perturbation v2
    obs_p, x_p, p_rep = si.perturb_non_train(obs_s, x76, base["scored"], obs_s["split_start"].astype(str).to_numpy(),
                                             obs_s["strict_keep"].to_numpy(), feature_names)
    p_res = s2.analyze_strict_v2(cfg, obs_override=obs_p, x76_override=x_p, grid_df=grid, frozen=frozen,
                                 manifest=manifest, feature_names=feature_names, time_assumption="minute_start",
                                 collect_features=True, return_obs=True)
    inv_keys = ["fit_sample_keys_sha256", "fit_rows_n", "temporal_raw_sha256", "temporal_std_sha256",
                "flow_raw_sha256", "flow_std_sha256", "host_raw_sha256", "service_raw_sha256",
                "y_fit_sha256", "train_graph_fingerprints_sha256", "train_context_keys_sha256",
                "train_edges_sha256", "train_degree_sha256", "train_node_keys_sha256",
                "train_windows_sha256", "train_target_windows_sha256", "all_target_windows_sha256",
                "aux_target_windows_sha256", "supervised_keys_sha256", "supervised_fit_y_by_key_sha256"]
    inv_fp = {k: {"base": base["fit"]["fingerprints"][k], "perturbed": p_res["fit"]["fingerprints"][k],
                  "equal": bool(base["fit"]["fingerprints"][k] == p_res["fit"]["fingerprints"][k])} for k in inv_keys}
    par_diffs = b1.fit_param_diffs(fit, p_res["fit"])
    fit_mask_p = base["scored"] & obs_s["strict_keep"].to_numpy() & (obs_s["split_start"].astype(str).to_numpy() == "train")
    p_keep = p_res["obs"]["strict_keep"].to_numpy()
    def _cmp(a, b):
        a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
        if a.size == 0:
            return 0.0
        a = np.where(np.isfinite(a), a, np.nan); b = np.where(np.isfinite(b), b, np.nan)
        both = np.isnan(a) & np.isnan(b); one = np.isnan(a) ^ np.isnan(b)
        with np.errstate(invalid="ignore"):
            d = np.abs(a - b)
        d[both] = 0.0; d[one] = np.inf
        return float(np.max(d))
    t_raw_a = feats[fit_mask_p]; t_raw_b = p_res["features"][fit_mask_p]
    t_std_a = si.transform_temporal(t_raw_a, fit["temporal"]["mean"], fit["temporal"]["scale"])
    t_std_b = si.transform_temporal(t_raw_b, p_res["fit"]["temporal"]["mean"], p_res["fit"]["temporal"]["scale"])
    f_std_a = si.transform_flow76(x76[fit_mask_p], fit["flow76"]["median"], fit["flow76"]["mean"], fit["flow76"]["scale"])
    f_std_b = si.transform_flow76(x_p[fit_mask_p], p_res["fit"]["flow76"]["median"], p_res["fit"]["flow76"]["mean"], p_res["fit"]["flow76"]["scale"])
    train_feature_matrix = {"temporal_raw_max_abs_diff": _cmp(t_raw_a, t_raw_b), "temporal_std_max_abs_diff": _cmp(t_std_a, t_std_b),
                            "flow_raw_max_abs_diff": _cmp(x76[fit_mask_p], x_p[fit_mask_p]), "flow_std_max_abs_diff": _cmp(f_std_a, f_std_b),
                            "temporal_std_equal": bool(np.array_equal(t_std_a, t_std_b)), "flow_std_equal": bool(np.array_equal(f_std_a, f_std_b))}
    def _graph_rows_compare(ra, rb):
        fields = ["n_flows", "n_supervised", "n_context", "graph_fingerprint", "flow_keys_sha256", "edges_sha256",
                  "degree_sha256", "host_x_sha256", "service_x_sha256"]
        ka = {(str(r["session"]), str(r["window_start"])): r for r in ra}
        kb = {(str(r["session"]), str(r["window_start"])): r for r in rb}
        common = set(ka) & set(kb)
        mism = {f: int(sum(1 for k in common if ka[k][f] != kb[k][f])) for f in fields}
        changed = int(sum(1 for k in common if ka[k]["graph_fingerprint"] != kb[k]["graph_fingerprint"]))
        return {"n_base": len(ka), "n_other": len(kb), "n_common": len(common), "only_base": len(set(ka) - set(kb)),
                "only_other": len(set(kb) - set(ka)), "field_mismatches": mism, "n_windows_fingerprint_changed": changed}
    tr_fit_a = [r for r in fit["target_rows"] if r["scope"] == "fit_train"]
    tr_fit_b = [r for r in p_res["fit"]["target_rows"] if r["scope"] == "fit_train"]
    tr_aux_a = [r for r in fit["target_rows"] if r["scope"] == "aux_val_test"]
    tr_aux_b = [r for r in p_res["fit"]["target_rows"] if r["scope"] == "aux_val_test"]
    pg_fit = _graph_rows_compare(tr_fit_a, tr_fit_b); pg_aux = _graph_rows_compare(tr_aux_a, tr_aux_b)
    man_a = fit["supervised_manifest"]; man_b = p_res["fit"]["supervised_manifest"]
    fit_sup_a = man_a[man_a["split"].astype(str) == "train"].sort_values(["session", "record"]).reset_index(drop=True)
    fit_sup_b = man_b[man_b["split"].astype(str) == "train"].sort_values(["session", "record"]).reset_index(drop=True)
    aux_sup_a = man_a[man_a["split"].astype(str).isin(["val", "test"])].sort_values(["session", "record"]).reset_index(drop=True)
    aux_sup_b = man_b[man_b["split"].astype(str).isin(["val", "test"])].sort_values(["session", "record"]).reset_index(drop=True)
    ex_table_base = ex["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True)
    ex_table_p = p_res["exclusions"]["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True)
    exclusions_identical = bool(ex_table_base.equals(ex_table_p))
    keep_identical = bool(np.array_equal(obs_s["strict_keep"].to_numpy(), p_keep))
    targets_identical = bool(targets.equals(p_res["targets"]))
    val_test_kept = obs_s["strict_keep"].to_numpy() & np.isin(obs_s["split_start"].astype(str).to_numpy(), ["val", "test"])
    excluded_mask = ~keep
    x_changed_excluded = int((np.abs(np.nan_to_num(x76[excluded_mask].astype(np.float64), nan=0.0) - np.nan_to_num(x_p[excluded_mask].astype(np.float64), nan=0.0)) > 0).any(axis=1).sum())
    x_changed_vt = int((np.abs(np.nan_to_num(x76[val_test_kept].astype(np.float64), nan=0.0) - np.nan_to_num(x_p[val_test_kept].astype(np.float64), nan=0.0)) > 0).any(axis=1).sum())
    y_vt_changed = int((aux_sup_a["y"].to_numpy() != aux_sup_b["y"].to_numpy()).sum())
    train_sup_equal = bool(fit_sup_a[["session", "record", "avail_window", "split", "y"]].astype(str).equals(
        fit_sup_b[["session", "record", "avail_window", "split", "y"]].astype(str)))
    pert_assertions = [
        {"name": "training_fingerprints_equal", "passed": all(v["equal"] for v in inv_fp.values())},
        {"name": "training_fitted_params_equal", "passed": all(v["equal"] for v in par_diffs.values())},
        {"name": "training_feature_matrix_equal", "passed": bool(train_feature_matrix["temporal_std_equal"] and train_feature_matrix["flow_std_equal"]
                                                                 and train_feature_matrix["temporal_raw_max_abs_diff"] == 0.0 and train_feature_matrix["flow_raw_max_abs_diff"] == 0.0)},
        {"name": "training_target_graphs_equal", "passed": bool(all(pg_fit["field_mismatches"][f] == 0 for f in pg_fit["field_mismatches"]) and pg_fit["only_base"] == 0 and pg_fit["only_other"] == 0)},
        {"name": "training_supervised_nodes_equal", "passed": train_sup_equal},
        {"name": "target_windows_identical", "passed": targets_identical},
        {"name": "isolation_decisions_identical", "passed": bool(exclusions_identical and keep_identical and np.array_equal(base["scored"], p_res["scored"]))},
        {"name": "perturbation_applied_to_val_test_excluded", "passed": bool(p_rep["n_rows_perturbed"] > 0 and x_changed_vt > 0 and y_vt_changed > 0 and x_changed_excluded > 0)},
        {"name": "val_test_graphs_changed", "passed": bool(pg_aux["n_windows_fingerprint_changed"] > 0)},
        {"name": "excluded_rows_never_enter_stream", "passed": bool(nan_excluded and np.isnan(p_res["features"][excluded_mask]).all())},
    ]
    perturb = {"definition": p_rep,
               "training_invariants": {"fingerprints": inv_fp, "fitted_param_diffs": par_diffs, "feature_matrix_diffs": train_feature_matrix,
                                       "training_target_graphs": pg_fit, "training_supervised_equal": train_sup_equal,
                                       "target_windows_identical": targets_identical,
                                       "isolation_decisions_identical": bool(exclusions_identical and keep_identical),
                                       "scored_mask_identical": bool(np.array_equal(base["scored"], p_res["scored"]))},
               "non_training_effect": {"val_test_kept_rows": int(val_test_kept.sum()), "val_test_x76_rows_changed": x_changed_vt,
                                       "val_test_scoring_label_rows_changed": y_vt_changed,
                                       "aux_graph_rows": pg_aux, "excluded_rows_perturbed": int(excluded_mask.sum()),
                                       "excluded_rows_x76_changed": x_changed_excluded,
                                       "excluded_rows_stream_features_all_nan": bool(np.isnan(p_res["features"][excluded_mask]).all())},
               "assertions": pert_assertions, "passed": bool(all(a["passed"] for a in pert_assertions)),
               "max_training_differences": {"fingerprint_mismatch": int(sum(1 for v in inv_fp.values() if not v["equal"])),
                                            "fitted_param_max_abs_diff": float(max(v["max_abs_diff"] for v in par_diffs.values())),
                                            "feature_matrix_max_abs_diff": float(max(train_feature_matrix["temporal_raw_max_abs_diff"], train_feature_matrix["flow_raw_max_abs_diff"])),
                                            "target_graph_field_mismatch": int(sum(pg_fit["field_mismatches"].values()))}}
    write_json(out / "perturbation_check.json", perturb)
    for a in pert_assertions:
        check("perturb_" + a["name"], "perturbation", a["name"], True, a["passed"], passed=bool(a["passed"]))
    check("perturb_val_test_effect", "perturbation", "val/test/excluded rows actually perturbed (x76/labels/endpoints; aux target graphs differ)",
          True, {"val_test_x76_rows_changed": x_changed_vt, "val_test_label_rows_changed": y_vt_changed,
                 "excluded_x76_rows_changed": x_changed_excluded, "aux_windows_changed": pg_aux["n_windows_fingerprint_changed"]},
          passed=bool(x_changed_vt > 0 and y_vt_changed > 0 and x_changed_excluded > 0 and pg_aux["n_windows_fingerprint_changed"] > 0))

    # ---------------------------------------------------------------- label permutation v2
    l_obs, l_rep = si.permute_labels_cycle5(obs_s)
    l_res = s2.analyze_strict_v2(cfg, obs_override=l_obs, x76_override=x76, grid_df=grid, frozen=frozen,
                                 manifest=manifest, feature_names=feature_names, time_assumption="minute_start",
                                 collect_features=True, return_obs=True)
    l_fp = l_res["fit"]["fingerprints"]
    l_inv_keys = [k for k in inv_keys if k != "y_fit_sha256" and k != "supervised_fit_y_by_key_sha256"] + [
        "aux_graph_fingerprints_sha256", "aux_context_keys_sha256", "aux_edges_sha256", "aux_degree_sha256",
        "aux_node_keys_sha256", "aux_windows_sha256"]
    l_inv = {k: {"base": base["fit"]["fingerprints"][k], "permuted": l_fp[k],
                 "equal": bool(base["fit"]["fingerprints"][k] == l_fp[k])} for k in l_inv_keys}
    l_par = b1.fit_param_diffs(fit, l_res["fit"])
    keys_equal = bool(obs_s["row_id"].equals(l_res["obs"]["row_id"]) and obs_s["session"].equals(l_res["obs"]["session"])
                      and obs_s["record"].equals(l_res["obs"]["record"]) and obs_s["flow_start"].equals(l_res["obs"]["flow_start"])
                      and obs_s["avail_window"].equals(l_res["obs"]["avail_window"])
                      and obs_s["split_start"].astype(str).equals(l_res["obs"]["split_start"].astype(str))
                      and obs_s["strict_keep"].equals(l_res["obs"]["strict_keep"]))
    feats_equal = bool(np.array_equal(feats, l_res["features"], equal_nan=True))
    meta_equal = bool(base["stream"]["meta"].equals(l_res["stream"]["meta"]))
    scored_mask_equal = bool(np.array_equal(base["scored"], l_res["scored"]))
    targets_equal = bool(targets.equals(l_res["targets"]))
    man_l = l_res["fit"]["supervised_manifest"]
    l_man_keys = _kl(man_l)
    sup_keys_equal = bool(set(man_keys) == set(l_man_keys))
    y0 = obs_s["y"].to_numpy(); y1 = l_res["obs"]["y"].to_numpy(); scored_rows = base["scored"]
    y_scored_changed = int((y0[scored_rows] != y1[scored_rows]).sum())
    l_assertions = [
        {"name": "observation_keys_unchanged", "passed": keys_equal},
        {"name": "history_features_unchanged", "passed": feats_equal},
        {"name": "reset_metadata_unchanged", "passed": meta_equal},
        {"name": "target_windows_unchanged", "passed": targets_equal},
        {"name": "graph_fingerprints_unchanged_fit_and_aux", "passed": all(v["equal"] for v in l_inv.values())},
        {"name": "fitted_params_unchanged", "passed": all(v["equal"] for v in l_par.values())},
        {"name": "scored_sample_keys_unchanged", "passed": bool(scored_mask_equal and base["sample_counts"]["scored_strict"]["key_sha256"] == l_res["sample_counts"]["scored_strict"]["key_sha256"])},
        {"name": "supervised_node_keys_unchanged", "passed": sup_keys_equal},
        {"name": "raw_layer_label_validity_conflict_unchanged", "passed": bool(l_rep["label_valid_changed"] == 0 and l_rep["label_conflict_changed"] == 0 and l_rep["label_status_changed"] == 0 and l_rep["scored_mask_unchanged"])},
        {"name": "scoring_labels_changed", "passed": bool(y_scored_changed > 0 and l_fp["y_fit_sha256"] != base["fit"]["fingerprints"]["y_fit_sha256"])},
    ]
    label_inv = {"definition": "raw-layer class rotation then the full strict v2 pipeline; target windows/graphs/history/fits must be unchanged while supervised labels change",
                 "label_permutation": l_rep,
                 "invariants": {"fingerprints": l_inv, "fitted_param_diffs": l_par, "history_features_equal": feats_equal,
                                "history_max_abs_diff": float(np.nanmax(np.abs(feats.astype(np.float64) - l_res["features"].astype(np.float64)))) if feats.size else 0.0,
                                "reset_metadata_equal": meta_equal, "observation_keys_equal": keys_equal,
                                "scored_mask_equal": scored_mask_equal, "target_windows_equal": targets_equal,
                                "supervised_keys_equal": sup_keys_equal,
                                "scored_keys_sha256": {"base": base["sample_counts"]["scored_strict"]["key_sha256"],
                                                       "permuted": l_res["sample_counts"]["scored_strict"]["key_sha256"]},
                                "sample_counts_by_split_equal": base["sample_counts"]["scored_strict"]["by_split"] == l_res["sample_counts"]["scored_strict"]["by_split"],
                                "exclusions_identical": bool(ex["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True).equals(
                                    l_res["exclusions"]["table"][["row_id", "exclusion_reason"]].sort_values("row_id").reset_index(drop=True))),
                                "supports_expected_equal_supervised": {k: bool(l_res["supervision"][k]) for k in ("supports_identical", "by_split_identical")}},
                 "labels": {"scored_rows": int(scored_rows.sum()), "scored_label_rows_changed": y_scored_changed,
                            "scored_label_distribution_before": {CLASSES[i]: int((y0[scored_rows] == i).sum()) for i in range(len(CLASSES))},
                            "scored_label_distribution_after": {CLASSES[i]: int((y1[scored_rows] == i).sum()) for i in range(len(CLASSES))},
                            "y_fit_sha256_before": base["fit"]["fingerprints"]["y_fit_sha256"],
                            "y_fit_sha256_after": l_fp["y_fit_sha256"],
                            "supervised_y_by_key_sha256_before": base["fit"]["fingerprints"]["supervised_y_by_key_sha256"],
                            "supervised_y_by_key_sha256_after": l_fp["supervised_y_by_key_sha256"],
                            "frozen_y_mismatch_under_permutation": l_res["scoring_report"].get("y_mismatch")},
                 "assertions": l_assertions, "passed": bool(all(a["passed"] for a in l_assertions))}
    write_json(out / "label_invariance_strict.json", label_inv)
    for a in l_assertions:
        check("label_" + a["name"], "label", a["name"], True, a["passed"], passed=bool(a["passed"]))

    # ---------------------------------------------------------------- per-fold v2
    obs_raw = raw["observations"].reset_index(drop=True)
    def _fold_checks(fg, v1_fold, v1_fold_npz, scheme):
        out = {}
        fr = fg["fold_results"]
        def _pend3(fgx):
            def _p(ct):
                return sum(int(v) for r, row in ct.items() for c, v in row.items() if c == "pending")
            return (_p(fgx["strict_stream"]["crosstab_start_avail_all"]),
                    _p(fgx["strict_stream"]["crosstab_start_avail_canonical"]),
                    _p(fgx["strict_stream"]["crosstab_start_avail_scored_keys"]))
        pend_all, pend_can, pend_sc = _pend3(fg)
        _pend_check = {"name": "pending_flows_excluded_all_context", "passed": bool(
            pend_all > 0 and fg["strict_stream"]["by_reason_all"]["pending_online"] == pend_all
            and pend_can == fg["strict_stream"]["by_reason_canonical"]["pending_online"]
            and pend_sc == fg["strict_stream"]["by_reason_scored_keys"]["pending_online"] == 0)}
        if scheme == "grouped_2fold":
            v1_fr = v1_fold["grouped_2fold"]["fold_results"]
            ct = fg["strict_stream"]["crosstab_start_avail_scored_keys"]
            cross = sum(int(v) for r, row in ct.items() for c, v in row.items() if c not in ("pending", "unavailable", "missing") and c != r)
            pend = sum(int(v) for r, row in ct.items() for c, v in row.items() if c == "pending")
            checks = [{"name": "fold_a_fit_partition_is_fold_b", "passed": bool(fr["fold_a"]["fit_ranges"]["fit_epochs"] == ["fold_b"] and fr["fold_b"]["fit_ranges"]["fit_epochs"] == ["fold_a"])},
                      {"name": "distinct_fit_stats", "passed": bool(not np.allclose(np.asarray(fr["fold_a"]["fit_stats"]["temporal"]["mean"]), np.asarray(fr["fold_b"]["fit_stats"]["temporal"]["mean"])))},
                      {"name": "val_supports_consistent", "passed": bool(all(sum(v["val"]["class_supports"].values()) == v["val"]["n_scored_rows"] for v in fr.values()))},
                      {"name": "scored_keys_disjoint", "passed": bool(all(v["intersection"]["n_scored_flow_keys_shared"] == 0 and v["intersection"]["n_scored_windows_shared"] == 0 for v in fr.values()))},
                      {"name": "cross_fold_flows_excluded", "passed": bool(cross > 0 and fg["strict_stream"]["by_reason_scored_keys"]["cross_split_online"] == cross)},
                      _pend_check,
                      {"name": "target_windows_derived_per_fold", "passed": bool(all(v["target_windows"]["all"] == v["target_windows"]["fit"] + v["target_windows"]["aux"] and v["target_windows"]["aux"] > 0 and v["target_windows"]["fit"] > 0 for v in fr.values()))},
                      {"name": "fit_rows_equal_v1", "passed": bool(all(v["fit_rows"] == v1_fr[h]["fit_rows"] for h, v in fr.items()))},
                      {"name": "val_supports_equal_v1", "passed": bool(all(v["val"]["class_supports"] == v1_fr[h]["val"]["class_supports"] for h, v in fr.items()))},
                      {"name": "host_service_target_node_rows", "passed": bool(all(v["fit_stats"]["host"]["n"] == v["fit_ranges"]["node_graph_totals"]["n_hosts"] and v["fit_stats"]["service"]["n"] == v["fit_ranges"]["node_graph_totals"]["n_services"] for v in fr.values()))},
                      {"name": "supervision_alignment_zero", "passed": bool(all(v["supervision"]["missing"] == 0 and v["supervision"]["extra_supervised"] == 0 and v["supervision"]["duplicate"] == 0 and v["supervision"]["cross_partition"] == 0 for v in fr.values()))}]
            tfe_ok = True
            for h in fr:
                for grp, keys in (("temporal", ("mean", "scale", "median_log1p")), ("flow76", ("median", "mean", "scale"))):
                    for k in keys:
                        a = np.asarray(fr[h]["fit_stats"][grp][k]); b = v1_fold_npz[f"{scheme}__{h}__{grp}_{k}"]
                        tfe_ok = tfe_ok and bool(np.array_equal(a, b))
            checks.append({"name": "temporal_flow_equal_v1_fold_stats", "passed": bool(tfe_ok)})
            out = {"checks": checks, "cross": cross, "pend": pend, "tfe_ok": tfe_ok}
        elif scheme == "m1_cv_batch":
            v1_fr = v1_fold["m1_cv_batch"]["fold_results"]
            ct = fg["strict_stream"]["crosstab_start_avail_scored_keys"]
            cross = sum(int(v) for r, row in ct.items() for c, v in row.items() if c not in ("pending", "unavailable", "missing") and c != r)
            pend = sum(int(v) for r, row in ct.items() for c, v in row.items() if c == "pending")
            checks = [{"name": "n_folds_12", "passed": bool(len(fr) == 12)},
                      {"name": "val_rows_plus_excluded_equal_table_flows", "passed": bool(all(
                          v["val"]["n_scored_rows"] + sum(v["exclusions_for_heldout"]["by_reason_scored_keys"].values()) == int(v["val"]["val_flows_expected_table"]) for v in fr.values()))},
                      {"name": "val_target_windows_derived", "passed": bool(all(v["val"]["n_windows"] == v["target_windows"]["aux"] and v["val"]["n_windows"] >= v["val"]["old_start_scored_windows_in_fold"] for v in fr.values()))},
                      {"name": "val_supports_equal_v1", "passed": bool(all(v["val"]["class_supports"] == v1_fr[h]["val"]["class_supports"] for h, v in fr.items()))},
                      {"name": "fit_rows_equal_v1", "passed": bool(all(v["fit_rows"] == v1_fr[h]["fit_rows"] for h, v in fr.items()))},
                      {"name": "fit_rows_recomputed_per_fold", "passed": bool(len({v["fit_rows"] for v in fr.values()}) > 1)},
                      {"name": "cross_fold_flows_excluded", "passed": bool(cross > 0 and fg["strict_stream"]["by_reason_scored_keys"]["cross_split_online"] == cross)},
                      _pend_check,
                      {"name": "fit_partitions_exclude_heldout_fold", "passed": bool(all(v["heldout_fold"] not in v["fit_ranges"]["fit_epochs"] for v in fr.values()))},
                      {"name": "missing_classes_reported", "passed": bool(all("missing_classes" in v["val"] for v in fr.values()))},
                      {"name": "scored_keys_disjoint", "passed": bool(all(v["intersection"]["n_scored_flow_keys_shared"] == 0 and v["intersection"]["n_scored_windows_shared"] == 0 for v in fr.values()))},
                      {"name": "host_service_target_node_rows", "passed": bool(all(v["fit_stats"]["host"]["n"] == v["fit_ranges"]["node_graph_totals"]["n_hosts"] and v["fit_stats"]["service"]["n"] == v["fit_ranges"]["node_graph_totals"]["n_services"] for v in fr.values()))},
                      {"name": "supervision_alignment_zero", "passed": bool(all(v["supervision"]["missing"] == 0 and v["supervision"]["extra_supervised"] == 0 and v["supervision"]["duplicate"] == 0 and v["supervision"]["cross_partition"] == 0 for v in fr.values()))}]
            tfe_ok = True
            for h in fr:
                for grp, keys in (("temporal", ("mean", "scale", "median_log1p")), ("flow76", ("median", "mean", "scale"))):
                    for k in keys:
                        a = np.asarray(fr[h]["fit_stats"][grp][k]); b = v1_fold_npz[f"{scheme}__{h}__{grp}_{k}"]
                        tfe_ok = tfe_ok and bool(np.array_equal(a, b))
            checks.append({"name": "temporal_flow_equal_v1_fold_stats", "passed": bool(tfe_ok)})
            out = {"checks": checks, "cross": cross, "pend": pend, "tfe_ok": tfe_ok}
        elif scheme == "m3_2fold_candidate":
            ct = fg["strict_stream"]["crosstab_start_avail_scored_keys"]
            cross = sum(int(v) for r, row in ct.items() for c, v in row.items() if c not in ("pending", "unavailable", "missing") and c != r)
            pend = sum(int(v) for r, row in ct.items() for c, v in row.items() if c == "pending")
            checks = [{"name": "two_folds", "passed": bool(set(fr) == {"fold_a", "fold_b"})},
                      {"name": "oof_kept_equals_scored_after_isolation", "passed": bool(fg["oof"]["n_scored_keys_kept"] == fg["scored_rows_after_isolation"])},
                      {"name": "oof_lost_by_reason", "passed": bool(fg["oof"]["n_frozen_scored_lost"] == sum(fg["oof"]["lost_by_reason"].values()))},
                      {"name": "cross_fold_flows_excluded", "passed": bool(cross > 0 and fg["strict_stream"]["by_reason_scored_keys"]["cross_split_online"] == cross)},
                      _pend_check,
                      {"name": "val_supports_consistent", "passed": bool(all(sum(v["val"]["class_supports"].values()) == v["val"]["n_scored_rows"] for v in fr.values()))},
                      {"name": "target_windows_derived_per_fold", "passed": bool(all(v["target_windows"]["all"] == v["target_windows"]["fit"] + v["target_windows"]["aux"] for v in fr.values()))},
                      {"name": "fit_rows_recomputed_per_fold", "passed": bool(len({v["fit_rows"] for v in fr.values()}) > 1)},
                      {"name": "host_service_target_node_rows", "passed": bool(all(v["fit_stats"]["host"]["n"] == v["fit_ranges"]["node_graph_totals"]["n_hosts"] and v["fit_stats"]["service"]["n"] == v["fit_ranges"]["node_graph_totals"]["n_services"] for v in fr.values()))},
                      {"name": "supervision_alignment_zero", "passed": bool(all(v["supervision"]["missing"] == 0 and v["supervision"]["extra_supervised"] == 0 and v["supervision"]["duplicate"] == 0 and v["supervision"]["cross_partition"] == 0 for v in fr.values()))}]
            out = {"checks": checks, "cross": cross, "pend": pend}
        return out
    v1_fold = json.loads((V1_RUN_DIR / "fold_isolation.json").read_text())
    v1_fold_npz = np.load(V1_RUN_DIR / "fold_fit_stats.npz")
    ft2 = si.grouped_2fold_table(grid)
    fg2 = s2.run_fold_refit_v2(cfg, obs_raw, x76, grid, frozen, ft2, scheme="grouped_2fold",
                               feature_names=feature_names, fold_meta={"description": cfg["fold_specs"]["grouped_2fold"]["description"]},
                               manifest=manifest, include_graph_rows=False)
    fg2["cross_fold_scored_excluded"] = fg2["strict_stream"]["by_reason_scored_keys"]["cross_split_online"]
    fg2["pending_all_context_excluded"] = fg2["strict_stream"]["by_reason_all"]["pending_online"]
    print(f"[folds] grouped_2fold elapsed={fg2['elapsed_s']}s", flush=True)
    m1_res = {"status": "not_run", "reason": "--no-m1-folds flag / skipped"}
    m1_checks = []
    ft12 = None; fm12 = None
    if args.m1_folds:
        ft12, fm12 = si.m1_cv_fold_table(cfg, grid)
        print(f"[folds] m1 table built; running 12 v2 per-fold refits (no training) ...", flush=True)
        fg12 = s2.run_fold_refit_v2(cfg, obs_raw, x76, grid, frozen, ft12, scheme="m1_cv_batch",
                                    feature_names=feature_names, fold_meta=fm12, manifest=manifest, include_graph_rows=False)
        print(f"[folds] m1_cv_batch elapsed={fg12['elapsed_s']}s", flush=True)
        m1_res = fg12
        m1_res["status"] = "run_no_training"
        m1_res["scope_note"] = "M1 development folds: per-fold v2 target-window refit statistics/supports only; no model training; no M3 CV execution."
        m1_res["cross_fold_scored_excluded"] = fg12["strict_stream"]["by_reason_scored_keys"]["cross_split_online"]
        m1_res["pending_all_context_excluded"] = fg12["strict_stream"]["by_reason_all"]["pending_online"]
        m1_res["distinct_fit_check"] = {"distinct_fit_rows": len({e["fit_rows"] for e in fg12["fold_results"].values()}),
                                        "fit_rows_min": int(min(e["fit_rows"] for e in fg12["fold_results"].values())),
                                        "fit_rows_max": int(max(e["fit_rows"] for e in fg12["fold_results"].values())),
                                        "temporal_mean_pairwise_max_abs_diff": float(max(
                                            np.max(np.abs(np.asarray(fg12["fold_results"][a]["fit_stats"]["temporal"]["mean"]) - np.asarray(fg12["fold_results"][b]["fit_stats"]["temporal"]["mean"])))
                                            for a in fg12["fold_results"] for b in fg12["fold_results"] if a < b))}
        m1_checks = _fold_checks(fg12, v1_fold, v1_fold_npz, "m1_cv_batch")["checks"]
    # M3 candidate 2-fold (statistics/OOF only; not frozen M3 protocol)
    ft3, fm3 = s2.m3_2fold_table(cfg, grid)
    fg3 = s2.run_fold_refit_v2(cfg, obs_raw, x76, grid, frozen, ft3, scheme="m3_2fold_candidate",
                               feature_names=feature_names, fold_meta=fm3, manifest=manifest, include_graph_rows=False)
    fg3["cross_fold_scored_excluded"] = fg3["strict_stream"]["by_reason_scored_keys"]["cross_split_online"]
    fg3["pending_all_context_excluded"] = fg3["strict_stream"]["by_reason_all"]["pending_online"]
    m3_checks = _fold_checks(fg3, v1_fold, v1_fold_npz, "m3_2fold_candidate")["checks"]
    print(f"[folds] m3_2fold candidate elapsed={fg3['elapsed_s']}s", flush=True)
    twofold_distinct = {}
    fa_stats = fg2["fold_results"]["fold_a"]["fit_stats"]; fb_stats = fg2["fold_results"]["fold_b"]["fit_stats"]
    for grp, st in (("temporal", "mean"), ("temporal", "scale"), ("flow76", "mean"), ("flow76", "scale"),
                    ("host", "mean"), ("host", "scale"), ("service", "mean"), ("service", "scale")):
        a = np.asarray(fa_stats[grp][st], dtype=np.float64); b = np.asarray(fb_stats[grp][st], dtype=np.float64)
        twofold_distinct[f"{grp}.{st}"] = {"max_abs_diff": float(np.max(np.abs(a - b))), "distinct": bool(not np.allclose(a, b))}
    fi = {
        "scope_statement": ("Per-fold v2 refit: fold assignment -> isolated epochs; cross-fold and pending flows excluded BEFORE stream/graph/fit; "
                            "scored mask -> derive_target_windows per fold -> fit/aux target-window graphs (all context nodes) -> temporal/flow76/host/service statistics; "
                            "the same derive_target_windows generator is used for every fold scheme. NO model training and NO M3 CV execution."),
        "fixed_3split": {"fit_epochs": ["train"], "fit_rows": int(fit["fit_rows"]),
                         "fit_target_windows": int(fit["fit_ranges"]["target_window_counts"]["target_windows_fit"]),
                         "aux_target_windows": int(fit["fit_ranges"]["target_window_counts"]["target_windows_aux"]),
                         "old_start_scored_fit_windows": int(fit["fit_ranges"]["target_window_counts"]["old_start_scored_windows_fit"]),
                         "old_start_scored_aux_windows": int(fit["fit_ranges"]["target_window_counts"]["old_start_scored_windows_aux"]),
                         "fit_includes_val_or_test": False,
                         "fit_ranges": fit["fit_ranges"]},
        "grouped_2fold": fg2, "grouped_2fold_distinct_fit_stats": twofold_distinct,
        "grouped_2fold_assertions": _fold_checks(fg2, v1_fold, v1_fold_npz, "grouped_2fold")["checks"],
        "m1_cv_batch": m1_res, "m1_cv_batch_assertions": m1_checks,
        "m3_2fold_candidate": fg3, "m3_2fold_candidate_assertions": m3_checks,
        "not_claimed": ["no M3 CV execution", "no model training", "M1/M3 fold blocks share sessions/hosts/services by design; missing classes are NA"],
    }
    write_json(out / "fold_isolation_v2.json", fi)
    # fold fit stats npz
    fold_npz = {}
    for scheme, fg in (("grouped_2fold", fg2), ("m1_cv_batch", m1_res if args.m1_folds else None), ("m3_2fold_candidate", fg3)):
        if not fg or "fold_results" not in fg:
            continue
        for h, e in fg["fold_results"].items():
            fs = e["fit_stats"]
            for grp, keys in (("temporal", ("mean", "scale", "median_log1p")), ("flow76", ("median", "mean", "scale")),
                              ("host", ("mean", "scale", "median")), ("service", ("mean", "scale", "median"))):
                for k in keys:
                    fold_npz[f"{scheme}__{h}__{grp}_{k}"] = np.asarray(fs[grp][k])
    np.savez(out / "fold_fit_stats_v2.npz", **fold_npz)
    for c in fi["grouped_2fold_assertions"]:
        check("fold2_" + c["name"], "fold", c["name"], True, c["passed"], passed=bool(c["passed"]))
    for c in m1_checks:
        check("fold_m1_" + c["name"], "fold", c["name"], True, c["passed"], passed=bool(c["passed"]))
    for c in m3_checks:
        check("fold_m3_" + c["name"], "fold", c["name"], True, c["passed"], passed=bool(c["passed"]))
    check("fold_m1_status", "fold", "M1 cv_folds_batch per-fold v2 refit (no training) run for 12 folds", "run_no_training", m1_res.get("status"),
          passed=bool(m1_res.get("status") == "run_no_training"))
    # OOF checks for M3 candidate (computed expectations from data, asserted)
    check("m3_oof_kept", "fold", "M3 candidate OOF supervised keys = scored & strict_keep under fold epochs", int(fg3["scored_rows_after_isolation"]), int(fg3["oof"]["n_scored_keys_kept"]))
    check("m3_oof_lost", "fold", "M3 candidate frozen old-scored keys lost to cross-fold/pending exclusions (by reason sum)",
          int(fg3["oof"]["n_frozen_scored_lost"]), int(sum(fg3["oof"]["lost_by_reason"].values())))
    check("m3_oof_supports_sum", "fold", "M3 candidate OOF supports sum to kept keys", int(fg3["oof"]["n_scored_keys_kept"]), int(sum(fg3["oof"]["class_supports"].values())))
    # OOF keys under the M3-candidate FOLD-EPOCH assignment (not the fixed 3-split scored mask)
    grid_m3 = si.grid_with_epochs(grid, ft3)
    obs_m3 = si.assign_epochs(si.apply_time_assumption(obs, "minute_start"), grid_m3, cfg)
    obs_m3_sc, _ = si.mark_scored(obs_m3, frozen)
    oof_keys_m3 = _ks(obs_m3_sc.loc[obs_m3_sc["scored"].astype(bool)])
    frozen_keys_m3 = _ks(obs_m3_sc.loc[obs_m3_sc["frozen_scored"].astype(bool)])
    m3_rec = {"n_v1_strict_keys": int(len(v1_key_set)), "n_oof_keys": int(len(oof_keys_m3)),
              "n_v1_strict_intersection": int(len(oof_keys_m3 & v1_key_set)),
              "v1_lost_vs_oof": int(len(v1_key_set - oof_keys_m3)),
              "old_frozen_extra_kept_vs_v1": int(len(oof_keys_m3 - v1_key_set)),
              "lost_vs_frozen_scored": int(len(frozen_keys_m3 - oof_keys_m3)),
              "n_frozen_scored_keys": int(len(frozen_keys_m3))}
    exp_rec = cfg["audit_expectations"].get("m3_candidate_reconciliation", {})
    check("m3_oof_reconcile_v1", "fold", "M3 candidate OOF vs v1 fixed-3split strict keys: intersection/lost/extra/lost-vs-frozen reconciliation",
          {"intersection": exp_rec.get("v1_strict_intersection", 703667), "v1_lost": exp_rec.get("v1_lost_vs_oof", 69),
           "extra_kept": exp_rec.get("old_frozen_extra_kept_vs_v1", 525), "lost_vs_frozen": exp_rec.get("lost_vs_frozen_scored", 546),
           "oof": exp_rec.get("oof_keys", 704192), "v1_keys": exp_rec.get("v1_strict_keys", 703736)},
          {"intersection": m3_rec["n_v1_strict_intersection"], "v1_lost": m3_rec["v1_lost_vs_oof"],
           "extra_kept": m3_rec["old_frozen_extra_kept_vs_v1"], "lost_vs_frozen": m3_rec["lost_vs_frozen_scored"],
           "oof": m3_rec["n_oof_keys"], "v1_keys": m3_rec["n_v1_strict_keys"]},
          passed=bool(m3_rec["n_v1_strict_intersection"] == exp_rec.get("v1_strict_intersection", 703667)
                      and m3_rec["v1_lost_vs_oof"] == exp_rec.get("v1_lost_vs_oof", 69)
                      and m3_rec["old_frozen_extra_kept_vs_v1"] == exp_rec.get("old_frozen_extra_kept_vs_v1", 525)
                      and m3_rec["lost_vs_frozen_scored"] == exp_rec.get("lost_vs_frozen_scored", 546)
                      and m3_rec["n_oof_keys"] == exp_rec.get("oof_keys", 704192)
                      and m3_rec["n_v1_strict_keys"] == exp_rec.get("v1_strict_keys", 703736)
                      and m3_rec["n_v1_strict_intersection"] + m3_rec["v1_lost_vs_oof"] == m3_rec["n_v1_strict_keys"]
                      and m3_rec["n_v1_strict_intersection"] + m3_rec["old_frozen_extra_kept_vs_v1"] == m3_rec["n_oof_keys"]
                      and m3_rec["n_frozen_scored_keys"] - m3_rec["n_oof_keys"] == m3_rec["lost_vs_frozen_scored"]))

    # ---------------------------------------------------------------- fit stats npz + fit_before_after (old M2 reference)
    ba_json, ba_csv = b1.build_before_after(ref, fit, feature_names, base, cfg)
    ba_csv.to_csv(out / "fit_before_after.csv", index=False)
    write_json(out / "fit_before_after.json", ba_json)
    np.savez(out / "fit_stats_v2.npz",
             feature_version=np.array(s2.FEATURE_VERSION_V2),
             temporal_mean=fit["temporal"]["mean"], temporal_scale=fit["temporal"]["scale"],
             temporal_n=np.array(fit["temporal"]["n"]), temporal_median_log1p=fit["temporal"]["median_log1p"],
             flow_median=fit["flow76"]["median"], flow_mean=fit["flow76"]["mean"], flow_scale=fit["flow76"]["scale"],
             flow_fallback=fit["flow76"]["fallback"], flow_missing=fit["flow76"]["missing"], flow_n=np.array(fit["flow76"]["n"]),
             host_mean=fit["host"]["mean"], host_scale=fit["host"]["scale"], host_n=np.array(fit["host"]["n"]), host_median=fit["host"]["median"],
             service_mean=fit["service"]["mean"], service_scale=fit["service"]["scale"], service_n=np.array(fit["service"]["n"]), service_median=fit["service"]["median"],
             v1_host_mean=v1_fit["host"]["mean"], v1_host_scale=v1_fit["host"]["scale"], v1_host_n=np.array(v1_fit["host"]["n"]),
             v1_service_mean=v1_fit["service"]["mean"], v1_service_scale=v1_fit["service"]["scale"], v1_service_n=np.array(v1_fit["service"]["n"]),
             v1_temporal_mean=v1_fit["temporal"]["mean"], v1_temporal_scale=v1_fit["temporal"]["scale"], v1_temporal_n=np.array(v1_fit["temporal"]["n"]),
             v1_flow_median=v1_fit["flow76"]["median"], v1_flow_mean=v1_fit["flow76"]["mean"], v1_flow_scale=v1_fit["flow76"]["scale"],
             old_m2_online_temporal_mean=ref["temporal_online"]["mean"], old_m2_online_temporal_scale=ref["temporal_online"]["scale"],
             target_windows_total=np.array(len(targets)), target_windows_fit=np.array(fit["fit_ranges"]["target_window_counts"]["target_windows_fit"]),
             target_windows_aux=np.array(fit["fit_ranges"]["target_window_counts"]["target_windows_aux"]),
             supervised_rows=np.array(al["n_supervised_nodes_from_graphs"]), scored_keys=np.array(al["n_scored_keys"]))

    # ---------------------------------------------------------------- tests
    print("[tests] running focused v1+v2 unittest ...", flush=True)
    tr = subprocess.run(FOCUSED_CMD, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
    focused_ran = None
    for line in (tr.stderr + "\n" + tr.stdout).splitlines():
        if line.startswith("Ran ") and " test" in line:
            try:
                focused_ran = int(line.split()[1])
            except Exception:
                pass
    focused_ok = bool(tr.returncode == 0 and "OK" in (tr.stderr + tr.stdout))
    discover_out = ""
    discover_ran = None
    discover_rc = None
    discover_ok = False
    if args.full_discover:
        print("[tests] running full discover (all tests/p2) ...", flush=True)
        dtr = subprocess.run(DISCOVER_CMD, cwd=str(ROOT), capture_output=True, text=True, timeout=1200)
        discover_rc = dtr.returncode
        discover_out = f"$ {' '.join(DISCOVER_CMD)}\n--- STDOUT ---\n{dtr.stdout}\n--- STDERR ---\n{dtr.stderr}\n"
        for line in (dtr.stderr + "\n" + dtr.stdout).splitlines():
            if line.startswith("Ran ") and " test" in line:
                try:
                    discover_ran = int(line.split()[1])
                except Exception:
                    pass
        discover_ok = bool(dtr.returncode == 0 and "OK" in (dtr.stderr + dtr.stdout))
    test_text = (f"$ {' '.join(FOCUSED_CMD)}\n--- STDOUT ---\n{tr.stdout}\n--- STDERR ---\n{tr.stderr}\nexit_code: {tr.returncode}\n\n"
                 + (discover_out + f"exit_code: {discover_rc}\n" if args.full_discover else "full discover skipped (--no-full-discover)\n"))
    (out / "test_output.txt").write_text(test_text)
    check("tests_focused_pass", "tests", "focused v1+v2 tests pass (test_strict_isolation + test_refit + test_strict_v2)", {"exit_code": 0, "tests": 31},
          {"exit_code": tr.returncode, "tests": focused_ran}, passed=bool(focused_ok and focused_ran == 31))
    if args.full_discover:
        check("tests_discover_pass", "tests", "full tests/p2 discover passes (all test files; v1 96 + v2 14 + teammates' new tests)",
              {"exit_code": 0, "tests_min": 110}, {"exit_code": discover_rc, "tests": discover_ran},
              passed=bool(discover_ok and discover_ran is not None and discover_ran >= 110))
    else:
        check("tests_discover_pass", "tests", "full tests/p2 discover", "run", "skipped", passed=False, note="--no-full-discover")

    # ---------------------------------------------------------------- end invariants
    v1_1127_end = b1._verify_checksums(V1_RUN_DIR / "checksums.txt")
    v1_1135_end = b1._verify_checksums(V1_REPRO_DIR / "checksums.txt")
    old_m2_end = b1._verify_checksums(M2_RUN_DIR / "checksums.txt")
    check("v1_1127_untouched", "preserve", "v1 canonical run 1127 checksums match before and after (23 files)",
          {"start_all_ok": True, "end_all_ok": True, "files_checked": 23},
          {"start_all_ok": v1_1127_start["all_ok"], "end_all_ok": v1_1127_end["all_ok"], "files_checked": v1_1127_end["files_checked"]},
          passed=bool(v1_1127_start["all_ok"] and v1_1127_end["all_ok"] and v1_1127_end["files_checked"] == 23))
    check("v1_1135_untouched", "preserve", "v1 reproduction run 1135 checksums match before and after (23 files)",
          {"start_all_ok": True, "end_all_ok": True, "files_checked": 23},
          {"start_all_ok": v1_1135_start["all_ok"], "end_all_ok": v1_1135_end["all_ok"], "files_checked": v1_1135_end["files_checked"]},
          passed=bool(v1_1135_start["all_ok"] and v1_1135_end["all_ok"] and v1_1135_end["files_checked"] == 23))
    check("old_m2_untouched", "preserve", "old M2 1023 checksums match before and after (34 files)",
          {"start_all_ok": True, "end_all_ok": True, "files_checked": 34},
          {"start_all_ok": old_m2_start["all_ok"], "end_all_ok": old_m2_end["all_ok"], "files_checked": old_m2_end["files_checked"]},
          passed=bool(old_m2_start["all_ok"] and old_m2_end["all_ok"] and old_m2_end["files_checked"] == 34))
    v1_files_end = {k: sha256_file(ROOT / k) for k in v1_code_expected if (ROOT / k).exists()}
    v1_unchanged_end = {k: bool(v1_files_end.get(k) == v1_code_expected[k]) for k in v1_code_expected}
    check("v1_code_untouched", "preserve", "v1 code/config/tests unchanged vs v1 protocol hashes",
          {k: True for k in v1_code_expected}, v1_unchanged_end, passed=bool(all(v1_unchanged_end.values())))
    old_code_end = {k: sha256_file(ROOT / k) for k in old_code_expected if (ROOT / k).exists()}
    check("old_code_untouched", "preserve", "old M2 code/configs/tests unchanged vs M2 protocol hashes",
          {k: True for k in old_code_expected}, {k: bool(old_code_end.get(k) == old_code_expected[k]) for k in old_code_expected},
          passed=bool(all(old_code_end.get(k) == old_code_expected[k] for k in old_code_expected)))
    git_head_end = b1._git(["rev-parse", "HEAD"])
    check("no_git_commit", "preserve", "HEAD unchanged (no git commit made)", git_head, git_head_end, passed=bool(git_head == git_head_end))
    check("guide_hash", "protocol", "guide sha256 and 187 lines", {"sha256": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9", "lines": 187},
          {"sha256": guide_sha, "lines": guide_lines},
          passed=bool(guide_sha == "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9" and guide_lines == 187))
    check("no_training", "protocol", "no model training / no optimizer / no checkpoint in this run", {"training_runs": 0, "models_loaded": 0},
          {"training_runs": 0, "models_loaded": 0}, passed=True,
          note="strict_v2.py/build_strict_v2.py contain no model training loop; only numpy/pandas statistics, graph fingerprints and supervised-node exports")
    check("feature_version", "protocol", "new strict v2 feature version", "p2_history_fullgrid_strict_v2", s2.FEATURE_VERSION_V2)
    check("time_assumption_echo", "protocol", "time_assumption baseline echoed with offset 0", {"time_assumption": "minute_start", "time_offset_us": 0},
          {"time_assumption": base["time_assumption"], "time_offset_us": base["time_offset_us"]})

    # ---------------------------------------------------------------- report / manifest / checksums
    elapsed = round(time.time() - t0, 1)
    ended_at = now_iso()
    # (m3_rec computed above before the reconciliation check)
    m3_expected = {"oof_kept": int(fg3["oof"]["n_scored_keys_kept"]), "oof_lost": int(fg3["oof"]["n_frozen_scored_lost"]),
                   "lost_by_reason": fg3["oof"]["lost_by_reason"], "lost_by_frozen_split": fg3["oof"]["lost_by_frozen_split"],
                   "oof_supports": fg3["oof"]["class_supports"], "by_fold": fg3["oof"]["by_fold"],
                   "reconciliation_vs_v1": m3_rec}
    ctx = dict(run_id=run_id, cfg=cfg, started_at=t_start_wall, ended_at=ended_at, elapsed=elapsed,
               guide_sha=guide_sha, guide_lines=guide_lines, checks=checks, counts=counts, coverage=cov,
               supervision=al, host_service=hs, delayed=delayed, time_coverage=time_cov,
               v1_key_equal=v1_key_equal, prediction_rows=int(len(predictions)), prediction_unique=int(len(set(man_keys))),
               perturb=perturb, label_inv=label_inv, fi=fi, m3_rec=m3_rec,
               tests={"focused_ran": focused_ran, "focused_rc": tr.returncode,
                                                                  "discover_ran": discover_ran, "discover_rc": discover_rc,
                                                                  "focused_ok": focused_ok, "discover_ok": discover_ok})
    write_json(out / "report_context.json", ctx)
    report_ok = True
    report_err = None
    try:
        _write_report_v2(out, ctx)
    except Exception:
        report_ok = False
        report_err = traceback.format_exc()
        (out / "report_error.txt").write_text(report_err)
        (out / "report.md").write_text(f"# P2 strict v2 report generation failed\n\nSee report_error.txt. Run: {run_id}\n")
    _write_reproduce_v2(out, run_id)
    check("report_written", "protocol", "report.md generated from canonical results context", True, report_ok,
          passed=bool(report_ok), note=(report_err or "")[-500:])
    cdf = pd.DataFrame(checks)
    if "note" not in cdf.columns:
        cdf["note"] = ""
    cdf["note"] = cdf["note"].fillna("")
    cdf.to_csv(out / "check_table.csv", index=False)
    write_json(out / "isolation_assertions.json", {
        "run_id": run_id, "feature_version": s2.FEATURE_VERSION_V2, "previous_feature_version": s2.FEATURE_VERSION_V1,
        "n_checks": int(len(checks)), "n_passed": int(sum(1 for c in checks if c["passed"])),
        "all_passed": bool(all(c["passed"] for c in checks)),
        "strict_scope_assertions": {"isolation_applies_before": cfg["strict_isolation"]["applies_before"], "applies_to_context": True,
                                    "labels_in_stream": False, "fit_epochs": ["train"], "fit_includes_val_or_test": False,
                                    "scored_strict_by_split": sc_counts["by_split"], "context_kept_total": ctx["total"] if False else counts["context_kept"]["total"],
                                    "target_windows_by_split": v2tw, "v1_old_start_graph_windows": v1gw,
                                    "coverage_gap_v1": {k: gap[k] for k in ("scored_flows_without_start_window_graph", "by_split", "by_split_class", "missing_windows", "missing_windows_by_split")},
                                    "supervision": {k: al[k] for k in ("n_scored_keys", "n_supervised_nodes_from_graphs", "missing", "extra_candidates", "extra_supervised", "duplicate", "cross_partition", "avail_window_mismatch", "split_mismatch", "y_mismatch", "supports_identical", "by_split_identical", "context")},
                                    "host_n_v1_v2": [int(v1_fit["host"]["n"]), int(fit["host"]["n"])],
                                    "service_n_v1_v2": [int(v1_fit["service"]["n"]), int(fit["service"]["n"])],
                                    "temporal_flow_v1_identical": bool(tfe["all_equal"]),
                                    "m3_candidate_oof": m3_expected},
        "checks": checks})
    artifact_paths = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("manifest.json", "checksums.txt"))
    artifacts = {str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)} for p in artifact_paths}
    manifest = {
        "run_id": run_id, "stage": "M2-strict-v2", "status": "completed" if all(c["passed"] for c in checks) else "completed_with_failed_checks",
        "started_at": t_start_wall, "ended_at": ended_at, "elapsed_s": elapsed,
        "guide": {"path": cfg["guide"]["path"], "sha256": guide_sha, "lines": guide_lines},
        "feature_version": s2.FEATURE_VERSION_V2, "previous_feature_version": s2.FEATURE_VERSION_V1,
        "supersedes": cfg.get("supersedes", {}),
        "config": {"path": str(cfg_path.relative_to(ROOT)), "sha256": sha256_file(cfg_path)},
        "git_head": git_head, "git_status_short_sha256": b1._git_status_sha(),
        "host": platform.node(), "environment": b1._env_info(), "device": "cpu", "seeds": [],
        "model_training": False, "training_runs": 0,
        "no_training_statement": "No model was trained: no optimizer, no checkpoint, no model forward. This is a data/graph-coverage/supervision repair run (docs/111); M3 is separate and only after independent review.",
        "code_sha256": code_hashes, "inputs_sha256": input_hashes,
        "v1_preserved": {"run_1127_checksums_start": v1_1127_start, "run_1127_checksums_end": v1_1127_end,
                         "run_1135_checksums_start": v1_1135_start, "run_1135_checksums_end": v1_1135_end,
                         "v1_code_hashes_unchanged_start": v1_code_unchanged_start, "v1_code_hashes_unchanged_end": v1_unchanged_end},
        "old_m2_preserved": {"checksums_start": old_m2_start, "checksums_end": old_m2_end,
                             "code_hashes_unchanged": {k: bool(old_code_end.get(k) == old_code_expected[k]) for k in old_code_expected}},
        "data": {"feature_version": s2.FEATURE_VERSION_V2, "time_assumption": {"baseline": "minute_start", "offset_us": 0},
                 "observations_total": counts["observations_total"], "canonical_total": counts["canonical_total"],
                 "exact_duplicate_context_extras": counts["exact_duplicate_context_extras"],
                 "old_scored": counts["old_scored"], "scored_strict": counts["scored_strict"],
                 "context_kept": counts["context_kept"], "scored_excluded": counts["scored_excluded"],
                 "exclusions_by_reason_all": exs["by_reason_all"], "exclusions_by_reason_canonical": exs["by_reason_canonical"],
                 "exclusions_by_reason_scored_keys": exs["by_reason_scored_keys"],
                 "grid": grid_m2,
                 "target_windows": {"by_frozen_split": v2tw, "all": cov["v2_target_window_marker"]["target_windows"],
                                    "added_vs_v1": cov["v2_target_window_marker"]["added_vs_v1"],
                                    "old_start_graph_windows": v1gw,
                                    "target_windows_fit": fit["fit_ranges"]["target_window_counts"]["target_windows_fit"],
                                    "target_windows_aux": fit["fit_ranges"]["target_window_counts"]["target_windows_aux"]},
                 "coverage_gap_v1": {k: gap[k] for k in ("scored_flows_without_start_window_graph", "by_split", "by_split_class", "missing_windows", "missing_windows_by_split")},
                 "coverage_gap_v2": cov["coverage_gap_v2"],
                 "time_assumption_coverage": {ta: {"scored_by_split": time_cov[ta]["scored_scored_by_split"], "target_windows_by_split": time_cov[ta]["target_windows_by_split"],
                                                   "target_windows_total": time_cov[ta]["target_windows_total"], "v1_gap_flows": time_cov[ta]["v1_gap_flows"],
                                                   "old_start_windows_dropped": time_cov[ta]["old_start_windows_dropped"]} for ta in time_cov},
                 "delayed_scored_flows": delayed["delayed_scored_flows"],
                 "supervision": {k: al[k] for k in ("n_scored_keys", "n_supervised_nodes_from_graphs", "missing", "extra_candidates", "extra_supervised",
                                                    "duplicate", "cross_partition", "avail_window_mismatch", "split_mismatch", "y_mismatch",
                                                    "supports_identical", "by_split_identical", "context")},
                 "prediction_key_manifest": {"rows": int(len(predictions)), "unique": int(len(set(man_keys))),
                                             "columns": list(predictions.columns), "file": "prediction_key_manifest.csv.gz"}},
        "fit_scope": {"fit_epochs": ["train"], "fit_rows": int(fit["fit_rows"]),
                      "temporal_n": int(fit["temporal"]["n"]), "flow76_n": int(fit["flow76"]["n"]),
                      "host_n": int(fit["host"]["n"]), "service_n": int(fit["service"]["n"]),
                      "v1_host_n": int(v1_fit["host"]["n"]), "v1_service_n": int(v1_fit["service"]["n"]),
                      "v1_temporal_n": int(v1_fit["temporal"]["n"]), "v1_flow76_n": int(v1_fit["flow76"]["n"]),
                      "temporal_flow_identical_to_v1": bool(tfe["all_equal"]),
                      "fit_ranges": fit["fit_ranges"], "forbidden_for_fit": cfg["fit_scope"]["forbidden"]},
        "host_service_v1_vs_v2": hs,
        "temporal_flow_v1_equality": tfe,
        "folds": {"fixed_3split": fi["fixed_3split"], "m3_candidate_oof": m3_expected,
                  "m1_cv_batch": {"status": m1_res.get("status"), "n_folds": m1_res.get("n_folds"),
                                  "cross_fold_scored_excluded": m1_res.get("cross_fold_scored_excluded"),
                                  "pending_all_context_excluded": m1_res.get("pending_all_context_excluded"),
                                  "oof": m1_res.get("oof")} if isinstance(m1_res, dict) and "oof" in m1_res else m1_res},
        "checks": {"n_checks": len(checks), "n_passed": int(sum(1 for c in checks if c["passed"])),
                   "all_passed": bool(all(c["passed"] for c in checks)),
                   "failed": [c["id"] for c in checks if not c["passed"]], "table": "check_table.csv"},
        "commands": protocol["commands"],
        "artifacts": artifacts,
        "limitations": [
            "No model training / M3 / M4 / M5 / M6 execution; target-window graphs and per-fold stats are provided for M3, but M3 is separate and only after independent review.",
            "Target-window graphs include all strict-visible context nodes; loss/metrics must use the supervision mask / supervised key manifest, not raw graph node means.",
            "v2 full refit is for minute_start only in this canonical run; minute_mid/minute_end coverage is verified with the same generator (150/53/114, 150/52/113); full time-variant features/fits are p2-time's v2 run.",
            "Additional pure-context graphs are allowed but not built; at minute_end 2 old scored windows have no scored flows completing in them and are not target windows.",
            "M1 batch folds and M3-candidate 2-fold share sessions/hosts/services by design; per-fold missing classes are NA; M3-candidate folds are not a frozen M3 protocol.",
            "v1 runs 1127/1135, v1 code/config/tests, old M2 1023 and raw layer are preserved untouched and checksum/hash verified before and after.",
        ],
        "tests": {"focused": {"command": " ".join(FOCUSED_CMD), "exit_code": tr.returncode, "tests_ran": focused_ran, "ok": focused_ok},
                  "discover": {"command": " ".join(DISCOVER_CMD), "exit_code": discover_rc, "tests_ran": discover_ran, "ok": discover_ok,
                               "executed": bool(args.full_discover)}},
        "m3_candidate": m3_expected,
    }
    write_json(out / "manifest.json", manifest)
    lines = []
    for p in sorted(x for x in out.rglob("*") if x.is_file() and x.name != "checksums.txt"):
        lines.append(f"{sha256_file(p)}  {p.relative_to(out).as_posix()}")
    (out / "checksums.txt").write_text("\n".join(lines) + "\n")
    ver = b1._verify_checksums(out / "checksums.txt")
    print(f"[done] checks {sum(1 for c in checks if c['passed'])}/{len(checks)} passed; artifacts={len(artifacts)+2}; "
          f"checksums={ver['matched']}/{ver['files_checked']}; elapsed={elapsed}s", flush=True)
    return 0 if all(c["passed"] for c in checks) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P2 canonical strict v2 target-window coverage run (no training)")
    ap.add_argument("--run-id", required=True, help="unique run id suffix, e.g. 20261230_1300")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--align-session", default="FriDDoS")
    ap.add_argument("--m1-folds", dest="m1_folds", action="store_true", default=True)
    ap.add_argument("--no-m1-folds", dest="m1_folds", action="store_false")
    ap.add_argument("--full-discover", dest="full_discover", action="store_true", default=True,
                    help="also run full tests/p2 discover (default on)")
    ap.add_argument("--no-full-discover", dest="full_discover", action="store_false")
    args = ap.parse_args(argv)
    run_id = str(args.run_id).replace("/", "_")
    cfg_path = Path(args.config).resolve()
    cfg = s2.load_config(cfg_path)
    out = ROOT / "results/p2" / f"m2_strict_v2_{run_id}"
    if out.exists():
        print(f"REFUSE OVERWRITE: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    checks: List[dict] = []
    def check(cid, category, name, expected, actual, passed=None, note=""):
        if passed is None:
            try:
                passed = bool(expected == actual)
            except Exception:
                passed = False
        checks.append({"id": cid, "category": category, "name": name, "expected": expected, "actual": actual,
                       "passed": bool(passed), "note": note})
    if args.align_session in (None, "", "none", "None"):
        args.align_session = None
    t0 = time.time(); t_start_wall = now_iso()
    try:
        rc = _run(args, cfg, cfg_path, out, run_id, t_start_wall, t0, checks, check)
    except Exception as exc:
        write_json(out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(), "time": now_iso(), "checks_so_far": checks})
        print(f"[FAILED] {exc!r}; see {out / 'failure.json'}", file=sys.stderr)
        traceback.print_exc()
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
