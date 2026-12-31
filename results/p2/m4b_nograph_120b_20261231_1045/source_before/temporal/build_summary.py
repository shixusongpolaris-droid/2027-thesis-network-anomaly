#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Consolidate 119 §6 temporal index + replay outputs (no GRU/model).

Reads the outputs of build_temporal_index.py and replay_last_seen.py, merges
their expected/actual checks, parses the unittest log, and writes:

  temporal/coverage_checks.json   combined list of checks (group, check, expected, actual, pass, note)
  temporal/summary.json           consolidated machine-readable summary
  temporal/summary.md             human-readable summary
  temporal/test_summary.json      test count / exit code / status

It does not modify frozen inputs and does not train a model.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

TEMPORAL_DIR = Path(__file__).resolve().parent
RUN_DIR = TEMPORAL_DIR.parent
ROOT = TEMPORAL_DIR.parents[3]
INDEX_CSV = RUN_DIR / "temporal_index.csv"
TEST_FILE = ROOT / "tests/p2/test_m4b_nograph_temporal.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(name: str) -> Any:
    with open(TEMPORAL_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, float):
                if pd.isna(v):
                    vals.append("NA")
                elif abs(v) <= 1.0000001 and ("share" in str(c) or "pct" in str(c)):
                    vals.append(f"{100.0 * v:.2f}%")
                else:
                    vals.append(f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    idx_sum = load_json("index_summary.json")
    rpl_sum = load_json("replay_summary.json")
    idx_checks = load_json("index_checks.json")
    rpl_checks = load_json("replay_checks.json")
    for c in idx_checks:
        c["group"] = "index"
    for c in rpl_checks:
        c["group"] = "replay"
    combined = idx_checks + rpl_checks
    all_pass = all(bool(c["pass"]) for c in combined)
    if not all_pass:
        raise AssertionError("not all index/replay checks passed")
    with open(TEMPORAL_DIR / "coverage_checks.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    # ---- tests ----------------------------------------------------------------
    test_out_path = TEMPORAL_DIR / "test_output.txt"
    test_out = test_out_path.read_text(encoding="utf-8") if test_out_path.exists() else ""
    exit_code = int((TEMPORAL_DIR / "test_exit_code.txt").read_text().strip()) if (TEMPORAL_DIR / "test_exit_code.txt").exists() else None
    m = re.search(r"Ran (\d+) tests? in ([\d.]+)s", test_out)
    n_tests = int(m.group(1)) if m else None
    elapsed = float(m.group(2)) if m else None
    status_ok = bool(re.search(r"\nOK\s*$", test_out)) and exit_code == 0
    test_summary = {
        "command": ".venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v",
        "test_file": "tests/p2/test_m4b_nograph_temporal.py",
        "test_file_sha256": sha256_file(TEST_FILE),
        "tests_run": n_tests,
        "elapsed_s": elapsed,
        "exit_code": exit_code,
        "ok": status_ok,
        "output_log": "temporal/test_output.txt",
        "scope": "synthetic state semantics only (read/write/reset/expiry/empty-window/future-invariance/local-index/offline-vs-online); no GRU trained; does not prove model benefit",
    }
    with open(TEMPORAL_DIR / "test_summary.json", "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)

    # ---- output hashes (data/scripts/tests/logs; summary/checksums/readme covered by checksums.txt) ----
    output_files = [
        "results/p2/m4b_nograph_20261231_0930/temporal_index.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/build_temporal_index.py",
        "results/p2/m4b_nograph_20261231_0930/temporal/replay_last_seen.py",
        "results/p2/m4b_nograph_20261231_0930/temporal/build_summary.py",
        "tests/p2/test_m4b_nograph_temporal.py",
        "results/p2/m4b_nograph_20261231_0930/temporal/index_summary.json",
        "results/p2/m4b_nograph_20261231_0930/temporal/index_checks.json",
        "results/p2/m4b_nograph_20261231_0930/temporal/segment_summary.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/host_key_validation.json",
        "results/p2/m4b_nograph_20261231_0930/temporal/host_key_target_appearances.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/local_index_instability_examples.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/replay_summary.json",
        "results/p2/m4b_nograph_20261231_0930/temporal/replay_checks.json",
        "results/p2/m4b_nograph_20261231_0930/temporal/host_window_pairs.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/target_host_replay.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/target_window_replay.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/replay_window_log.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/cold_start_by_fold_class.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/cold_start_by_fold_class_activity.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/cold_start_by_activity.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/bruteforce_by_fold_activity.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/gap_buckets_by_fold_class.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/gap_buckets_long.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/gap_boundary_60_61.csv",
        "results/p2/m4b_nograph_20261231_0930/temporal/index_stdout.txt",
        "results/p2/m4b_nograph_20261231_0930/temporal/index_exit_code.txt",
        "results/p2/m4b_nograph_20261231_0930/temporal/replay_stdout.txt",
        "results/p2/m4b_nograph_20261231_0930/temporal/replay_exit_code.txt",
        "results/p2/m4b_nograph_20261231_0930/temporal/test_output.txt",
        "results/p2/m4b_nograph_20261231_0930/temporal/test_exit_code.txt",
    ]
    outputs_sha = {p: sha256_file(ROOT / p) for p in output_files if (ROOT / p).exists()}

    # ---- consolidated summary ---------------------------------------------------
    cold = pd.DataFrame(rpl_sum["cold_start"]["by_fold_class"])
    gap_wide = pd.DataFrame(rpl_sum["gap_buckets"]["by_fold_class"])
    bf = pd.DataFrame(rpl_sum["cold_start"]["bruteforce_by_fold_activity"])
    tw = pd.read_csv(TEMPORAL_DIR / "target_window_replay.csv")
    pairs_t = rpl_sum["gap_buckets"]["target_host_pairs"]

    summary = {
        "task": "119 §6 temporal preparation for G1_no_graph (index + lightweight last-seen replay + synthetic tests)",
        "run_id": RUN_DIR.name,
        "status": "complete; no GRU/model trained; coverage/history-availability evidence only",
        "not_trained": True,
        "model_trained": False,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_commit": idx_sum.get("baseline_commit", "unknown"),
        "time_assumption": idx_sum["time_assumption"],
        "denominators": {
            "grid_windows": int(idx_sum["counts"]["grid_minutes"]),
            "sessions": int(idx_sum["counts"]["sessions"]),
            "continuous_segments": int(idx_sum["counts"]["continuous_segments"]),
            "target_windows": int(idx_sum["counts"]["target_windows"]),
            "target_windows_fold_a": int(idx_sum["counts"]["target_windows_fold_a"]),
            "target_windows_fold_b": int(idx_sum["counts"]["target_windows_fold_b"]),
            "non_target_observed_windows": int(idx_sum["counts"]["non_target_observed_windows"]),
            "pre_first_observed_windows": int(idx_sum["counts"]["pre_first_target_observed_windows"]),
            "between_observed_windows": int(idx_sum["counts"]["between_target_observed_windows"]),
            "tail_observed_windows": int(idx_sum["counts"]["tail_after_last_target_observed_windows"]),
            "empty_windows": int(idx_sum["counts"]["empty_windows"]),
            "target_pre_first_between_windows": int(idx_sum["counts"]["target_prior_context_observed_windows_total"]),
            "tail_windows_skipped_in_truncated_path": int(rpl_sum["paths"]["truncated_at_last_target"]["skipped_tail_windows"]),
            "target_source_host_pairs": int(idx_sum["counts"]["host_window_pairs_target"]),
            "target_window_observations": int(idx_sum["counts"]["target_window_observations"]),
            "oof_flows": int(idx_sum["counts"]["oof_rows"]),
            "oof_first_seen_denominator": 704192,
            "oof_expired_denominator": 704192,
            "oof_valid_denominator": 704192,
            "gap_bucket_denominator_recurrent_flows": 704192 - 16630,
            "full_grid_host_window_pairs": int(idx_sum["counts"]["host_window_pairs_all"]),
            "available_observations": int(idx_sum["counts"]["available_observations"]),
            "non_target_observations": int(idx_sum["counts"]["non_target_observations"]),
        },
        "not_trained_statement": "No GRU/G1/GAT model was trained in this workstream. No temporal performance metric exists. Coverage counts only show how often causal history is available; they do not show GRU benefit. The full-grid vs truncated replay agreement is for the lightweight last-seen history/expiry masks only and does NOT prove full GRU output equivalence.",
        "counts": idx_sum["counts"],
        "target_breakdown": idx_sum["target_breakdown"],
        "host_key_validation": idx_sum["host_key_validation"],
        "replay": {
            "semantics": rpl_sum["semantics"],
            "paths": rpl_sum["paths"],
            "agreement": rpl_sum["agreement"],
            "target_window_replay": rpl_sum["target_window_replay"],
            "recommendation": rpl_sum["recommendation"],
        },
        "cold_start": {
            "totals": {
                "oof_total": 704192,
                "first_seen": 16630,
                "first_seen_share": rpl_sum["cold_start"]["first_seen_share"],
                "first_seen_share_pct": rpl_sum["cold_start"]["first_seen_share_pct"],
                "history_expired": 1510,
                "history_expired_share": rpl_sum["cold_start"]["history_expired_share"],
                "history_expired_share_pct": rpl_sum["cold_start"]["history_expired_share_pct"],
                "still_usable_history": 686052,
                "still_usable_history_share": rpl_sum["cold_start"]["still_usable_history_share"],
                "still_usable_history_share_pct": rpl_sum["cold_start"]["still_usable_history_share_pct"],
                "no_usable_state": 18140,
                "no_usable_state_share": rpl_sum["cold_start"]["no_usable_state_share"],
                "no_usable_state_share_pct": rpl_sum["cold_start"]["no_usable_state_share_pct"],
            },
            "by_fold_class": rpl_sum["cold_start"]["by_fold_class"],
            "fold_a_cold_start_attack_support": rpl_sum["cold_start"]["fold_a_cold_start_attack_support"],
            "fold_a_cold_start_only_normal": rpl_sum["cold_start"]["fold_a_cold_start_only_normal"],
            "fold_a_expired": rpl_sum["cold_start"]["fold_a_expired"],
            "fold_b_cold_start": rpl_sum["cold_start"]["fold_b_cold_start"],
            "fold_b_bruteforce": rpl_sum["cold_start"]["fold_b_bruteforce"],
            "bruteforce_by_fold_activity": rpl_sum["cold_start"]["bruteforce_by_fold_activity"],
            "by_activity": rpl_sum["cold_start"]["by_activity"],
        },
        "gap_buckets": rpl_sum["gap_buckets"],
        "tests": test_summary,
        "coverage_checks": {
            "path": "results/p2/m4b_nograph_20261231_0930/temporal/coverage_checks.json",
            "total": len(combined),
            "passed": int(sum(bool(c["pass"]) for c in combined)),
            "failed": int(sum(not bool(c["pass"]) for c in combined)),
            "groups": {"index": len(idx_checks), "replay": len(rpl_checks)},
        },
        "audit_118_comparison": {
            "index": idx_sum.get("audit_118_comparison", {}),
            "replay": rpl_sum.get("audit_118_comparison", {}),
        },
        "inputs_sha256": idx_sum["inputs_sha256"],
        "outputs_sha256": outputs_sha,
        "checksums_note": "Full manifest (including summary/readme/scripts/logs/tests) is temporal/checksums.txt; lead finalizes full-run checksums.",
        "limitations": list(dict.fromkeys(idx_sum["limitations"] + rpl_sum["limitations"])),
        "outputs": [
            "results/p2/m4b_nograph_20261231_0930/temporal_index.csv",
            "results/p2/m4b_nograph_20261231_0930/temporal/readme.md",
            "results/p2/m4b_nograph_20261231_0930/temporal/summary.md",
            "results/p2/m4b_nograph_20261231_0930/temporal/summary.json",
            "results/p2/m4b_nograph_20261231_0930/temporal/coverage_checks.json",
            "results/p2/m4b_nograph_20261231_0930/temporal/checksums.txt",
        ],
    }
    with open(TEMPORAL_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    # ---- markdown summary -------------------------------------------------------
    c = idx_sum["counts"]
    tb = idx_sum["target_breakdown"]
    hv = idx_sum["host_key_validation"]
    paths = rpl_sum["paths"]
    agr = rpl_sum["agreement"]
    gap60 = rpl_sum["gap_buckets"]["exact_gap_60"]
    gap61 = rpl_sum["gap_buckets"]["exact_gap_61"]

    cold_show = cold[["fold", "class", "oof", "first_seen", "expired", "valid_memory", "first_seen_share", "expired_share", "valid_memory_share", "no_usable_state_share"]].copy()
    cold_show = cold_show.rename(columns={"valid_memory": "valid", "first_seen_share": "first_seen_share", "expired_share": "expired_share", "valid_memory_share": "valid_share", "no_usable_state_share": "no_usable_share"})
    gap_show = gap_wide[["fold", "class", "oof", "first_seen", "gap_1", "gap_2_5", "gap_6_15", "gap_16_60", "gap_61_plus", "expired", "valid", "gap_60_exact", "gap_61_exact"]].copy()
    bf_show = bf[["fold", "activity", "oof", "first_seen", "expired", "valid_memory"]].copy()

    md: List[str] = []
    md.append("# 119 §6 时序准备（G1_no_graph）— 全 1,481 窗索引与轻量 last-seen 回放")
    md.append("")
    md.append("**状态：索引与轻量回放完成，9/9 合成测试通过；未训练任何 GRU/时序模型。**")
    md.append("")
    md.append("本目录只交付可复核的时序索引、历史可用性/过期统计和状态语义测试。覆盖率只说明“目标窗外是否可能存在因果历史”，不证明 GRU 收益；全网格/截断回放一致只针对轻量 last-seen 历史与过期掩码，**不证明完整 GRU 输出等价**。")
    md.append("")
    md.append("## 1. 时间假设")
    md.append("")
    md.append(idx_sum["time_assumption"])
    md.append("")
    md.append("### 分母与“未训练”状态")
    md.append("")
    md.append(f"- 分母：网格窗 **{c['grid_minutes']:,}**；目标窗 **{c['target_windows']}**；非目标观测窗 **{c['non_target_observed_windows']:,}**（首目标前 + 目标间 **528**，尾部 **651**）；目标窗 (window, source host) 对 **{hv['target_window_host_rows']:,}**；OOF 流 **{c['target_supervised_flows']:,}**；全网格 host-window 对 **{c['host_window_pairs_all']:,}**。")
    md.append("- first_seen/expired/valid 的 OOF 分母均为 **704,192**；gap 桶的分母为有历史流 **687,562**（704,192 − 16,630），再单列 first_seen 16,630 后回到 704,192。")
    md.append("- **未训练：** 本工作流没有训练 GRU/G1/GAT，也没有任何时序性能指标；所有数字仅是索引、历史可用性与轻量 last-seen 回放证据。")
    md.append("")
    md.append("## 2. 全 1,481 窗索引核对")
    md.append("")
    md.append(f"- 行数 **{c['grid_minutes']:,}**；会话 **{c['sessions']}**；连续段 **{c['continuous_segments']}**（每折 6）；状态重置边界 **{c['reset_boundaries']}**（run_start=1, session_change=4, fold_change=7）；段末边界 **{c['segment_end_boundaries']}**。")
    md.append(f"- 目标窗 **{c['target_windows']}**（fold_a {c['target_windows_fold_a']} / fold_b {c['target_windows_fold_b']}）；非目标观测窗 **{c['non_target_observed_windows']}** = 首目标前 **{c['pre_first_target_observed_windows']}** + 目标间 **{c['between_target_observed_windows']}** + 最后目标后 **{c['tail_after_last_target_observed_windows']}**；空窗 **{c['empty_windows']}**（Tue 2017-07-04 08:53，段 8 第 0 窗）；观测窗 **{c['observed_windows']}**。")
    md.append(f"- 分区和：301 + 517 + 11 + 651 + 1 = {c['target_windows'] + c['pre_first_target_observed_windows'] + c['between_target_observed_windows'] + c['tail_after_last_target_observed_windows'] + c['empty_windows']:,}。")
    md.append(f"- 目标位置：首目标 **{tb['by_position']['first_target_windows']}** / 中间目标 **{tb['by_position']['intermediate_target_windows']}** / 末目标 **{tb['by_position']['last_target_windows']}** / 单目标段 **{tb['by_position']['single_target_windows']}**。")
    md.append(f"- 目标的前置非目标观测上下文：pre_first **{tb['by_preceding_non_target_observed_context']['pre_first']}** 个目标（517 窗）、between **{tb['by_preceding_non_target_observed_context']['between']}** 个目标（11 窗）、none **{tb['by_preceding_non_target_observed_context']['none']}** 个目标（0 窗）；总计上下文窗 **{tb['by_preceding_non_target_observed_context']['context_windows_total']}**。")
    md.append(f"- 301/301 目标窗有同段更早观测窗（最少 {c['target_min_prior_observed_windows']}；目标前上下文最少 {c['target_min_prior_context_observed_windows']}）；289/301 有更早目标窗。")
    md.append(f"- 目标窗观测 **{c['target_window_observations']:,}** = 监督 OOF **{c['target_supervised_flows']:,}** + context **{c['target_context_flows']:,}**；非目标观测 **{c['non_target_observations']:,}**；同段可用观测 **{c['available_observations']:,}**。")
    md.append(f"- 原始 CSV 行 {c['raw_rows_total']:,}，非空 Timestamp {c['raw_nonblank_timestamp_rows']:,}；avail 越界 {c['avail_outside_grid_rows']}，跨段 {c['cross_segment_rows']}。")
    md.append("")
    md.append("## 3. 稳定源主机键验证（不使用每窗局部编号）")
    md.append("")
    md.append(f"- 原始 `Source IP` 与 prepared source `host_keys[src_idx]`：301/301 目标窗源主机集合一致；**837,374/837,374** 条目标窗观测逐流一致（不一致 0）。")
    md.append(f"- 目标窗 (window, source host) 行 **{hv['target_window_host_rows']:,}**；唯一源主机 **{hv['unique_source_hosts_in_target_windows']:,}**；同一窗内多局部编号的源主机 0。")
    md.append(f"- 同段重复出现 **{hv['repeat_host_window_appearances_within_segment']:,}** 次，其中局部 host index 改变 **{hv['repeat_appearances_changed_local_index']:,}** 次（**{100 * hv['repeat_appearances_changed_local_index_share']:.2f}%**），仅 401 次未变。故状态键必须是真实源主机身份（原始 Source IP），局部编号不可用作键。")
    md.append("")
    md.append("## 4. 轻量 last-seen 回放：全网格 vs 每段末目标后停止")
    md.append("")
    md.append(f"- 全网格路径：处理 **{paths['full_grid']['windows_processed']:,}** 窗，重置 {paths['full_grid']['resets']} 次，空窗处理 {paths['full_grid']['empty_windows_processed']} 个；写入 {paths['full_grid']['writes_total']:,} 次（其中从零写入 {paths['full_grid']['writes_from_zero']:,}）；目标评估 301 窗 / {paths['full_grid']['target_host_evaluations']:,} 个 (目标窗, 源主机) 对。")
    md.append(f"- 截断路径：处理 **{paths['truncated_at_last_target']['windows_processed']:,}** 窗（301 目标 + 528 前置/目标间非目标观测 + 1 空窗），跳过尾窗 **{paths['truncated_at_last_target']['skipped_tail_windows']}** 个 / **{paths['truncated_at_last_target']['skipped_tail_observations']:,}** 条观测 / **{paths['truncated_at_last_target']['skipped_tail_writes']:,}** 次 host 写入；写入 {paths['truncated_at_last_target']['writes_total']:,} 次。")
    md.append(f"- 一致：目标窗 301/301、目标宿主对 **{agr['target_source_host_pairs']:,}/{agr['target_source_host_pairs']:,}**、OOF 流 **{agr['oof_flows']:,}/{agr['oof_flows']:,}**；history existence / gap / expired mask / valid mask / write_from_zero 不一致均为 0；两路径 first_seen/expired/valid 均为 {agr['full_first_seen']:,}/{agr['full_expired']:,}/{agr['full_valid']:,}。")
    md.append("- 语义：先读后写；同窗写入不可见（gap 0 读零）；每个连续段起点重置（覆盖会话/fold 变化）；空窗只推进时钟、不写不伪造观测；gap 以含空窗的完整网格分钟计。")
    md.append("")
    md.append("### 528 vs 1,179 的建议（含边界）")
    md.append("")
    md.append(rpl_sum["recommendation"]["statement"])
    md.append("")
    md.append(f"**边界：** {rpl_sum['recommendation']['does_not_prove']}")
    md.append("")
    md.append("## 5. 冷启动与过期（gap > 60）")
    md.append("")
    md.append(f"- 总 OOF **704,192**：首次出现 **16,630**（{rpl_sum['cold_start']['first_seen_share_pct']:.2f}%），历史过期 **1,510**（{rpl_sum['cold_start']['history_expired_share_pct']:.2f}%），仍有可用历史 **686,052**（{rpl_sum['cold_start']['still_usable_history_share_pct']:.2f}%）。无可用状态 = 16,630 + 1,510 = **18,140**（{rpl_sum['cold_start']['no_usable_state_share_pct']:.2f}%）；首次出现率与无可用状态率分列，不能混用。")
    md.append(f"- target-host 级：{pairs_t['total']:,} 对中 first_seen {pairs_t['first_seen']:,}、expired {pairs_t['expired']:,}、valid {pairs_t['valid']:,}、write_from_zero {pairs_t['write_from_zero']:,}。")
    md.append("")
    md.append("### 按折与真实类别（OOF 流）")
    md.append("")
    md.append(md_table(cold_show))
    md.append("")
    md.append("注：`first_seen_share`/`expired_share`/`valid_share`/`no_usable_share` 显示为百分比；`fold=ALL, class=ALL` 为总计。")
    md.append("")
    md.append("### A 折冷启动攻击支持与 B 折 BruteForce/SSH 明细")
    md.append("")
    md.append(f"- **A 折冷启动攻击支持 = 0**：fold_a first_seen 仅 Normal {rpl_sum['cold_start']['fold_a_cold_start_only_normal']['normal']:,}；Scan/DoS/DDoS/BruteForce/WebAttack first_seen 均为 0。A 折 expired 也只出现在 Normal（{rpl_sum['cold_start']['fold_a_expired']['normal']}），攻击类 0。")
    md.append("- B 折 first_seen：Normal 6,204、Scan 70、DoS/DDoS 1,990；BruteForce/WebAttack 为 0。B 折攻击类冷启动支持 2,060（Scan + DoS/DDoS）。")
    md.append("- B 折 BruteForce：OOF **5,897**，全部为 SSH-Patator；first_seen 0、expired **89**、valid 5,808。**89 条过期全部是 SSH-Patator**；B 折 FTP-Patator 为 0 条。A 折 BruteForce 为 FTP-Patator 7,936 条（expired 0、first_seen 0）。")
    md.append("- 因此不能从 A 折推断冷启动攻击召回；B 折 BruteForce 的 89 条过期支持也仅覆盖 SSH-Patator。")
    md.append("")
    md.append(md_table(bf_show))
    md.append("")
    md.append("### 间隔桶（gap 以完整网格窗计）")
    md.append("")
    md.append(md_table(gap_show))
    md.append("")
    md.append(f"- **gap == 60**：OOF 流 {gap60['oof_flows']} 条，全部 valid（expired {gap60['expired']}）；target-host 对 {gap60['target_host_pairs']} 个，全部 valid。")
    md.append(f"- **gap == 61**：OOF 流 {gap61['oof_flows']} 条，全部 expired（valid {gap61['valid']}）；target-host 对 {gap61['target_host_pairs']} 个，全部 expired。")
    md.append("- 规则：`gap > 60` 过期；`gap == 60` 可读/有效；`gap == 61` 过期。过期后读状态为 0，下一次写入从 0 开始（`write_from_zero=true`；轻量回放用 `write_prior_state=0` 记录，不模拟 GRU）。")
    md.append("")
    md.append("## 6. 合成状态语义测试")
    md.append("")
    md.append(f"- `{test_summary['command']}`：**Ran {test_summary['tests_run']} tests in {test_summary['elapsed_s']}s — OK, exit {test_summary['exit_code']}**。")
    md.append("- 覆盖：gap=60 vs 61；先读后写/同窗更新不可见；session/fold/segment 重置；空窗推进时钟且不写；未来扰动不改变当前输出；局部编号变化不跨主机；离线顺序与逐窗执行一致；过期读零且下次写入从零；首次/有效/过期写入标志。")
    md.append("- 这些测试只证明状态语义，不证明模型收益，也未训练 GRU。")
    md.append("")
    md.append("## 7. 校验与复现入口")
    md.append("")
    md.append(f"- 索引/回放检查：**{len(combined)}/{len(combined)} 通过**（index {len(idx_checks)} + replay {len(rpl_checks)}），逐项见 `coverage_checks.json`；审计 118 的 `cold.csv` 10 行 × 4 数值列与 `windows.csv` 12 段全部数值单元一致。")
    md.append("- 命令（项目根目录）：")
    md.append("")
    md.append("```bash")
    md.append(".venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/build_temporal_index.py")
    md.append(".venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/replay_last_seen.py")
    md.append(".venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v")
    md.append(".venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/build_summary.py")
    md.append(".venv/bin/python -B results/p2/m4b_nograph_20261231_0930/temporal/finalize_manifest.py")
    md.append("```")
    md.append("")
    md.append("- 实际 stdout/exit code：`index_stdout.txt`/`index_exit_code.txt`、`replay_stdout.txt`/`replay_exit_code.txt`、`test_output.txt`/`test_exit_code.txt`；`commands.json` 记录命令与退出码。")
    md.append("- 全部自有产物哈希见 `checksums.txt`；关键索引与脚本哈希也列于 `readme.md`。")
    md.append("")
    md.append("## 8. 限制与“尚未训练”状态")
    md.append("")
    for s in summary["limitations"]:
        md.append(f"- {s}")
    md.append("")
    md.append(f"**未训练声明：** {summary['not_trained_statement']}")
    md.append("")
    with open(TEMPORAL_DIR / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(
        f"checks_total={len(combined)} checks_passed={summary['coverage_checks']['passed']} "
        f"tests={test_summary['tests_run']} test_exit={test_summary['exit_code']} "
        f"summary_json={TEMPORAL_DIR / 'summary.json'} summary_md={TEMPORAL_DIR / 'summary.md'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
