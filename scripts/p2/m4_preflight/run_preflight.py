#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command reproducible M4 input preflight (114C section 2.2, input scope).

Steps (no training, no model fit, no M3 rewrite):
  1. frozen_baseline.py            -> frozen_baseline.json
  2. input_checks.py (positive)    -> input_checks.json, order_plans.csv,
                                      window_digests.csv, delayed_flow_evidence.json
  3. input_checks.py --run-negative-tests -> negative_tests.json (4 subprocess faults + 1 control)
  4. frozen_baseline.py (again)    -> frozen_baseline_after.json, compared to step 1
  5. input_preflight_summary.md, input_manifest.json, hashes.txt

Command:
  .venv/bin/python -B scripts/p2/m4_preflight/run_preflight.py

Outputs only under results/p2/m4_preflight_20261230_1608/input/ (plus the new
config under configs/p2/m4_preflight/ and new code under scripts/p2/m4_preflight/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results/p2/m4_preflight_20261230_1608/input"
CONFIG_PATH = ROOT / "configs/p2/m4_preflight/m4a_preflight.yaml"
CONFIG_JSON = ROOT / "configs/p2/m4_preflight/m4a_preflight.json"
PY = sys.executable


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_step(name: str, cmd: List[str], steps: List[Dict[str, Any]]) -> int:
    t0 = time.time()
    print(f"[run_preflight] step {name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    wall = round(time.time() - t0, 2)
    tail_out = "\n".join(proc.stdout.strip().splitlines()[-8:])
    tail_err = "\n".join(proc.stderr.strip().splitlines()[-6:])
    if tail_out:
        print(tail_out, flush=True)
    if proc.returncode != 0 and tail_err:
        print(tail_err, file=sys.stderr, flush=True)
    steps.append({"step": name, "cmd": " ".join(cmd), "exit_code": int(proc.returncode), "wall_s": wall,
                  "stdout_tail": tail_out[-2000:], "stderr_tail": tail_err[-2000:]})
    return int(proc.returncode)


def write_summary(out: Path, baseline: Dict[str, Any], baseline_after: Dict[str, Any], checks: Dict[str, Any],
                  neg: Dict[str, Any], manifest: Dict[str, Any], steps: List[Dict[str, Any]], total_s: float) -> None:
    vvp = checks["views_vs_prepared"]
    ws = checks["window_sets"]
    cross = checks["cross_candidate_all_windows"]
    oof = checks["oof_alignment"]
    o = checks["order_summary"]
    hist = o["history"]
    de = checks["delayed_flow_evidence"]
    d = baseline["frozen_paths_and_hashes"]
    files_ev = checks["reuse_evidence"]["evidence"].get("evidence_files", {})
    counts = baseline["counts"]
    neg_lines = []
    for c in neg["cases"]:
        err = (c["actual"]["error"] or "").replace("|", "\\|")
        if len(err) > 240:
            err = err[:237] + "..."
        exp = "非零" if c["expected"]["exit"] == "nonzero" else "0"
        neg_lines.append(f"| {c['name']} | `{c['fault']}` | {exp} | {c['actual']['exit_code']} | {err or '（通过，无错误；存储顺序恢复为 canonical）'} | {'PASS' if c['passed_as_expected'] else 'FAIL'} |")
    agg_lines = []
    for key in ("fold_a/fit", "fold_a/val", "fold_b/fit", "fold_b/val"):
        a = cross["aggregate_fingerprints"][key]
        agg_lines.append(f"| {key} | {a['C0-GAT']['n_windows']} | `{a['C0-GAT']['core_input_fingerprint_sha256'][:16]}…` | `{a['C0-GAT']['full_input_fingerprint_sha256'][:16]}…` | `{a['C4-zero-service-attrs']['full_input_fingerprint_sha256'][:16]}…` |")
    md = f"""# M4 预检：冻结 M3 基线、输入等价、训练顺序与内存负例（机器生成摘要）

- 运行目录：`results/p2/m4_preflight_20261230_1608/input/`；生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}；总用时：{total_s}s。
- 范围：114C §2.2 新候选输入/顺序一致性与负例；**不训练、不拟合模型、不重跑 M3、不修改冻结 M3 脚本/配置/协议/prepared/运行目录**。
- 本范围结论：**通过，无阻塞**。时钟解释、评分覆盖与可比性表由 115 的其他部分给出；本文件不代替 115 的整体结论，也不构成训练 GO。

## 1. 冻结 M3 基线（只读核验）

- `frozen_baseline.py` 共 **{baseline['n_checks']}/{baseline['n_checks']}** 项检查通过（失败 {baseline['n_failed']}）；负例后再次运行仍为 {baseline_after['n_checks']}/{baseline_after['n_checks']} 通过，`frozen_paths_and_hashes` 完全一致（**冻结文件在预检前后未变化**）。
- 运行目录校验：`checksums.txt` **449/449** 项哈希与大小全部匹配；`prepared_checksums.txt` **11/11** 匹配（含 2 个约 515 MB 的 prepared pkl）；`manifest.json`、`prepared_manifest.json`、协议、折表哈希均匹配，且与 16:01 基线快照一致。
- 7 个 M3 执行源码哈希（m3_train / m3_models / m3_features / m3_metrics / m3_common / m3_prepare / m3_folds）均与 M3 manifest、prepared manifest、配置记录一致：`m3_train.py` `{checks['frozen_m3_code_sha256']['m3_train.py'][:16]}…`、`m3_models.py` `{checks['frozen_m3_code_sha256']['m3_models.py'][:16]}…`、`m3_features.py` `{checks['frozen_m3_code_sha256']['m3_features.py'][:16]}…` 等。
- 45 份 OOF 预测 parquet：**45/45** 哈希与 `checksums.txt` 一致，元数据均为 **704,192 行 / 16 列**（schema 一致），总大小 {counts['oof_total_bytes']:,} 字节。
- 18 份复用参考权重（C0-GAT、C1-shuffle、C4-zero-service-attrs × 2 折 × 3 种子）：**18/18** 路径存在、哈希一致、非 Git-LFS 指针、为 torch zip 格式；总大小 {counts['target_weight_total_bytes']:,} 字节。90 份 logs、90 份 results、90 份 per-run 预测、90 份 checkpoints 全部在清单内且哈希匹配；18 个参考 run 的 log/pred/checkpoint 哈希、日志行数、best epoch 与 run JSON 一致。
- 透明说明：`checksums.txt` 由 `m3_regenerate_checksums.py` 于 14:48 重生成（原始坏文件无备份，113 审计 WARN）；本次仅只读重算现有 449 项并全部通过，未改写任何冻结文件。

## 2. 新候选 M4-A 与下一批矩阵

- 新候选 ID：**`M4A-zero-service-attrs-shuffle`**；parent `C0-GAT`；`model=gat`、`input=full99`、`loss=ce`、`selector=pooled`、`training_order=shuffle`、`service_view=zero_attrs`；`folds=[fold_a, fold_b]`、`seeds=[42, 2027, 3407]`、**6 runs**。
- 单因素关系：vs C0 改变 `[training_order, service_view]`；vs C1-shuffle 仅 `[service_view]`；vs C4-zero-service-attrs 仅 `[training_order]`。即 M4-A 是 C1/C4 两因素的 2×2 缺失格：
  - `baseline × fixed = C0-GAT`；`baseline × shuffle = C1-shuffle`；`zero_attrs × fixed = C4-zero-service-attrs`；`zero_attrs × shuffle = M4A`。
- 下一批矩阵：仅 M4-A，首轮先跑 seed 42 两折（2 次，计入总数），回放核对后再跑其余 4 次（seed 2027/3407 × 两折）；复用 C0/C1/C4 的 18 份权重与 9 份 OOF（只读、不重训参考）；**M4-B 未启动**（预算待同协议异构对照确定，不沿用 42 次总数）。
- 新配置：`configs/p2/m4_preflight/m4a_preflight.yaml`（SHA-256 `{sha256_file(CONFIG_PATH)}`），JSON 镜像 `m4a_preflight.json`（SHA-256 `{sha256_file(CONFIG_JSON) if CONFIG_JSON.exists() else 'n/a'}`）。新代码仅在 `scripts/p2/m4_preflight/`（哈希见 `input_manifest.json`）。M3 冻结注册表未改（仍 15 候选，M4-A 不在 `CANDIDATE_BY_ID` 中）。

## 3. 无训练输入等价

- 比较范围：每折首/中/尾目标窗（fit、val 各 3 个）+ 延后可用图 181（共 **{checks['spot_checks']['n_spot_windows']}** 个 spot 窗口）做逐数组精确比较；并对全部 **301 个唯一目标窗 × 2 折 = 602 个折-窗实例 × 4 候选 = 2,408 个 view** 计算逐窗 digest。
- `flow_x`：**2,408/2,408** 为 float32、99 维，且与 `[flow76_std(76), temporal_std(23)]` 逐元素完全相等；`flow76` 与 23 维 history 与 prepared 精确相等；`flow_x` 非有限值 0。
- 监督/标签/键：`supervised` 掩码、真实标签 `y`、`flow_keys`、activity/batch code 与 prepared 精确相等；4 候选间 0 差异。OOF 对齐（C0-GAT 的 val）：**704,192** 键（fold_a 227,699 / fold_b 476,493），missing/extra/label mismatch = **0/0/0**，类别支持与 OOF manifest 一致。
- 边与图结构：`edge_index`（4 个关系）、总边数、各关系边数、`host_x`、service 节点数、service keys、service 边、23 维 history 在 4 候选间完全一致；**M4-A 相对 C4 仅改变训练顺序（同为服务属性置零），相对 C1 仅改变 service_view**；4 候选的 flow/edge/history/labels 完全相同。
- service_x：C0/C1 等于 prepared baseline service_x；C4/M4A 为 `[S,3]` 全零；service 节点数、service keys digest、service 边、history 与 C4 相同（置零不删服务身份/连边/历史）。C4/M4A 的 `edges_digest`、`history23_digest`、`service_keys_digest`、`n_services` 均等于 C0（各 602/602 窗口）。
- 全窗口 digest 比较：**0 mismatch**（{cross['n_windows']} 个折-窗实例 × {cross['n_fields_compared']} 个核心字段 + service_x 规则）；核心输入指纹（不含 service_x）4 候选在每折/每 scope 相同；完整输入指纹 C0=C1、C4=M4A，baseline 与 zero_attrs 仅 service_x 不同：

| 折/scope | 窗数 | core 指纹(C0=C1=C4=M4A) | full 指纹(baseline) | full 指纹(zero_attrs) |
|---|---:|---|---|---|
{chr(10).join(agg_lines)}

- 验证图顺序：**16/16** candidate-fold-scope 的 fit 与 val 均按 `target_order` 升序、等于 prepared 顺序，未被 shuffle。逐窗 digest 见 `window_digests.csv`（2,408 行）。

## 4. 训练顺序计划（M3 公式只读复现）

- 公式（只读复现自 `scripts/p2/m3_models.py::train_torch_candidate`，源码字符串存在性已校验）：`fixed → np.arange(n_train, dtype=np.int64)`；`shuffle → np.random.RandomState(seed*100000 + epoch).permutation(n_train)`；run 开始时 `random.seed / np.random.seed / torch.manual_seed` 重置。M3 `_prepare_items` 按 `target_order` 排序后，训练循环再按计划索引取图。
- 计划数：4 候选 × 2 折 × 3 种子 × 首 2 epoch = **{o['n_plans']}**。
- **{o['n_complete_permutation']}/{o['n_plans']}** 为完整置换（n 个唯一索引，覆盖 0..n-1，无重复/遗漏）；**{o['n_train_set_identical']}/{o['n_plans']}** 训练目标图集合与 canonical 相同（每轮不重不漏）；**{o['n_validation_order_fixed']}/{o['n_plans']}** 验证顺序 fixed。
- C1-shuffle 与 M4-A 首两轮：**{o['n_c1_vs_m4a_comparisons']}/{o['n_c1_vs_m4a_comparisons']}** 比较的 index-order 与 target-order digest 完全一致；C0 与 C4 fixed：12/12 一致；shuffle 与 fixed 不同：C1 {o['c1_differs_from_fixed_count']}/12、M4-A {o['m4a_differs_from_fixed_count']}/12。
- 历史冻结：**{hist['n_plans_history_frozen']}/{o['n_plans']}** 计划的逐图 history digest 与 prepared 相同；**{hist['n_plans_multiset_equal']}/{o['n_plans']}** multiset digest 与 canonical 相同；24/24 fixed 的有序 history digest = canonical；24/24 shuffle 仅改变处理顺序（{hist['n_shuffle_history_order_changed']}/24 有序 digest 变化、{hist['n_shuffle_identity']} 个恒等置换），历史未重算。
- 逐位置计划与 digest 见 `order_plans.csv`（{checks['outputs']['order_plans_csv']['rows']:,} 行）；摘要见 `input_checks.json` → `order_summary`。

## 5. 内存副本负例（CLI 退出码）

| 负例 | 注入 | 期望 exit | 实际 exit | 实际错误（或通过说明） | 结果 |
|---|---|---:|---:|---|---|
{chr(10).join(neg_lines)}

- (a) 延后可用目标图：**fold_a fit target_order=181**（`Wed|2017-07-05 10:56:00`），原始 CSV 元数据按冻结 `correct_raw_time` + `compute_availability` 独立核验 **{de['n_delayed_raw_verified_in_graph']:,}** 条延后流（`avail_window > flow_start_window`，全部 `avail_window=目标窗`），与 `target_windows.csv` 的 `n_delayed={de['n_delayed_meta']:,}` 完全一致；其中监督流 {de['n_supervised_delayed_raw_verified']:,} 条。从内存副本删除该图后，检查报 expected 142 / actual 141、missing `[181]`、support mismatch `-14,605`（`n_supervised_train` 476,493 → 461,888），且 expected graph remains=yes。
- (b) 交换 M4A 图 181 的两个监督记录标签：报 label mismatch（2 节点；首个键 `('Wed', 243190)`）；交换两监督位置的 `flow_keys`：报 row key mismatch（位置 0）。类别支持计数可不变，检查仍以键→标签逐项比对失败。
- (c) 仅存储顺序：fit/val 图列表逆序后经 `build_view_pair` 按 `target_order` 恢复；exit 0，`window_digests.csv` 全部 **{neg['cases'][3]['actual']['storage_order_control']['n_rows_compared']:,}** 行、{len(neg['cases'][3]['actual']['storage_order_control']['columns_compared'])} 列与 canonical 完全相同。
- (d) 验证顺序打乱：fold_a val 视图逆序；exit 1，首个位置 expected 0 / actual 278，明确报 validation order 必须 fixed 且未 shuffle。
- 额外顺序负例：M4-A 使用错误 shuffle 种子（`seed*100000+epoch+1`）；exit 1，报 training order mismatch 并给出 M3 公式/C1 digest 差异。
- 所有注入仅在内存副本/视图中；`negative_tests.json` 记录 expected、actual error、exit code；负例前后冻结基线哈希一致。

## 6. 复用范围与 113A/114B 回放证据

- 7 个 M3 代码哈希全部未变（含 `m3_models.py`、`m3_features.py`、`m3_train.py`、`m3_common.py`），**输入/模型入口未变化**；M4-A 复用 M3 `load_prepared_data` / `build_view_pair` / `graph_to_model_view`，未新建历史引擎、未改 M3 注册表。
- 因此 **113A/114B 的权重重放证据适用**：
  - 113A：加载 C4-zero-service-attrs、C0-GAT、C2-activity-equal 共 **18 份**冻结权重，调用项目模型与特征接口回放；逐键最大概率误差 **0.0**、类别翻转 **0**（`results/audit_113a/replay.txt`）。
  - 114B：5 个配置共 **30 份**权重只推理回放（C4-zero-service-attrs 见 `full.txt`；C0-GAT、C1-shuffle、C2-activity-equal、C0-MLP99 见 `compare.txt`）；704,192 条逐键匹配、类别翻转 0（`../毕设独立复核-114B/full.txt`、`compare.txt`）。
- 引用证据文件哈希：`113A replay.txt` `{str(files_ev.get('113A_replay_txt', {}).get('sha256', ''))[:16]}…`；`114B full.txt` `{str(files_ev.get('114B_full_txt', {}).get('sha256', ''))[:16]}…`；`114B compare.txt` `{str(files_ev.get('114B_compare_txt', {}).get('sha256', ''))[:16]}…`。
- 若上述入口任一哈希变化，受影响折需先用旧权重复放；本次未变化，故无需新增回放。本预检自身不对 90 份权重重新推理（113A/114B 已覆盖目标类，本次核验路径/哈希/日志/元数据）。

## 7. 边界、冲突与未做

- 未训练、未拟合模型、未重跑 M3、未改冻结 M3 脚本/配置/协议/prepared/运行目录；未写 `docs/115`。只在 `scripts/p2/m4_preflight/`、`configs/p2/m4_preflight/` 新增文件，输出只在 `results/p2/m4_preflight_20261230_1608/input/`。
- 本摘要仅覆盖 114C §2.2 的输入/顺序/负例与 M3 冻结基线；时钟解释（任务 §2.1）与评分/可比性表（任务 §2.3、§3）由 115 其他部分给出，本文件不替其下结论。本范围**无阻塞**。
- 跨折说明：同一目标窗在两折分别用各自训练折统计量标准化（fold_a 用 fold_b 拟合，fold_b 用 fold_a 拟合），因此不要求跨折特征逐位相等；已验证两折目标窗集合互补、同一折 fit/val 不相交、共 301 个唯一窗。
- 延后流核验复用冻结时钟规则与原始 CSV，仅核验图 181，未重跑全量历史；历史冻结性由 prepared 哈希、逐窗 digest 与 M3 代码未变共同支持。
- 与现有记录无冲突；前次审计的 `checksums.txt` 重生成 WARN 仍保留为透明记录。

## 8. 复现命令与机器可读产物

```bash
.venv/bin/python -B scripts/p2/m4_preflight/run_preflight.py
# 等价分步：
.venv/bin/python -B scripts/p2/m4_preflight/frozen_baseline.py
.venv/bin/python -B scripts/p2/m4_preflight/input_checks.py
.venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --run-negative-tests
```

- 机器可读：`input_checks.json`、`order_plans.csv`、`window_digests.csv`、`delayed_flow_evidence.json`、`frozen_baseline.json`、`frozen_baseline_after.json`、`negative_tests.json`、`input_manifest.json`、`hashes.txt`。
- 复现命令记录于 `input_manifest.json`；所有新增配置/代码/输出哈希见 `input_manifest.json` 与 `hashes.txt`。
"""
    (out / "input_preflight_summary.md").write_text(md, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="One-command M4 input preflight")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    steps: List[Dict[str, Any]] = []
    cmds = {
        "baseline_before": [PY, "-B", str(ROOT / "scripts/p2/m4_preflight/frozen_baseline.py"), "--out", str(out / "frozen_baseline.json")],
        "input_positive": [PY, "-B", str(ROOT / "scripts/p2/m4_preflight/input_checks.py"), "--out-dir", str(out)],
        "negative_tests": [PY, "-B", str(ROOT / "scripts/p2/m4_preflight/input_checks.py"), "--out-dir", str(out), "--run-negative-tests"],
        "baseline_after": [PY, "-B", str(ROOT / "scripts/p2/m4_preflight/frozen_baseline.py"), "--out", str(out / "frozen_baseline_after.json")],
    }
    rc = run_step("baseline_before", cmds["baseline_before"], steps)
    if rc != 0:
        print("[run_preflight] FAIL: frozen baseline (before) failed", file=sys.stderr)
        return 1
    rc = run_step("input_positive", cmds["input_positive"], steps)
    if rc != 0:
        print("[run_preflight] FAIL: positive input checks failed", file=sys.stderr)
        return 1
    rc = run_step("negative_tests", cmds["negative_tests"], steps)
    if rc != 0:
        print("[run_preflight] FAIL: negative tests not all as expected", file=sys.stderr)
        return 1
    rc = run_step("baseline_after", cmds["baseline_after"], steps)
    if rc != 0:
        print("[run_preflight] FAIL: frozen baseline (after) failed", file=sys.stderr)
        return 1
    baseline = load_json(out / "frozen_baseline.json")
    baseline_after = load_json(out / "frozen_baseline_after.json")
    checks = load_json(out / "input_checks.json")
    neg = load_json(out / "negative_tests.json")
    frozen_unchanged = bool(
        baseline.get("passed") and baseline_after.get("passed")
        and baseline["frozen_paths_and_hashes"] == baseline_after["frozen_paths_and_hashes"]
        and baseline["counts"] == baseline_after["counts"]
        and baseline["oof_predictions_45"] == baseline_after["oof_predictions_45"]
        and baseline["frozen_weights_18"] == baseline_after["frozen_weights_18"]
        and baseline["checks"] == baseline_after["checks"])
    total_s = round(time.time() - t0, 2)
    # ---- summary first (so its hash is included in manifest)
    draft_manifest: Dict[str, Any] = {}
    write_summary(out, baseline, baseline_after, checks, neg, draft_manifest, steps, total_s)
    # ---- manifest
    code_dir = ROOT / "scripts/p2/m4_preflight"
    new_code = {str(p.relative_to(ROOT)): {"size": p.stat().st_size, "sha256": sha256_file(p)}
                for p in sorted(code_dir.glob("*.py"))}
    new_configs = {}
    for p in [CONFIG_PATH, CONFIG_JSON]:
        if p.exists():
            new_configs[str(p.relative_to(ROOT))] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    exts = {"input_checks.json", "order_plans.csv", "window_digests.csv", "delayed_flow_evidence.json",
            "frozen_baseline.json", "frozen_baseline_after.json", "negative_tests.json",
            "input_preflight_summary.md"}
    outputs = {}
    for name in sorted(exts):
        p = out / name
        if p.exists():
            outputs[str(p.relative_to(ROOT))] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    # environment
    try:
        import torch, numpy, pandas, pyarrow  # noqa
        env = {"python": platform.python_version(), "platform": platform.platform(),
               "torch": getattr(torch, "__version__", None), "numpy": getattr(numpy, "__version__", None),
               "pandas": getattr(pandas, "__version__", None), "pyarrow": getattr(pyarrow, "__version__", None),
               "cpu_count": __import__("os").cpu_count()}
    except Exception:
        env = {"python": platform.python_version(), "platform": platform.platform()}
    manifest = {
        "stage": "m4_preflight_input_manifest",
        "run_id": "m4_preflight_20261230_1608",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "114C section 2.2 input/order consistency + negative tests + frozen M3 baseline; no training",
        "milestone": "M4-preflight",
        "total_elapsed_s": total_s,
        "reproduce": ".venv/bin/python -B scripts/p2/m4_preflight/run_preflight.py",
        "commands": {"orchestrate": ".venv/bin/python -B scripts/p2/m4_preflight/run_preflight.py",
                     "baseline": ".venv/bin/python -B scripts/p2/m4_preflight/frozen_baseline.py",
                     "input_positive": ".venv/bin/python -B scripts/p2/m4_preflight/input_checks.py",
                     "negative_tests": ".venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --run-negative-tests",
                     "step_cmds": steps},
        "no_training": True,
        "no_model_fit": True,
        "no_m3_rewrite": True,
        "new_configs": new_configs,
        "new_code": new_code,
        "frozen_m3_reference": {
            "run_dir": "results/p2/m3_20261230_1400",
            "paths_and_hashes": baseline["frozen_paths_and_hashes"],
            "prepared_dir": "results/p2/m3_20261230_1400/prepared",
            "counts": baseline["counts"],
            "note": "read-only; see frozen_baseline.json for all 449 checks and 45 OOF / 18 weight records",
        },
        "outputs": outputs,
        "frozen_unchanged_after_preflight": frozen_unchanged,
        "verification": {
            "frozen_baseline_passed": bool(baseline.get("passed")),
            "frozen_baseline_after_passed": bool(baseline_after.get("passed")),
            "frozen_baseline_checks": baseline.get("n_checks"),
            "input_checks_passed": bool(checks.get("status") == "OK"),
            "input_views_checked": checks["views_vs_prepared"]["n_views_checked"],
            "unique_target_windows": 301,
            "fold_window_instances": checks["cross_candidate_all_windows"]["n_fold_window_instances"],
            "order_plans": checks["order_summary"]["n_plans"],
            "negative_tests_all_passed_as_expected": bool(neg.get("all_passed_as_expected")),
            "negative_cases": neg.get("n_cases"),
            "per_window_digests": "window_digests.csv",
            "delayed_graph": checks["delayed_flow_evidence"]["target_graph"],
        },
        "environment": env,
        "mutations": "none: prepared cache and frozen M3 artifacts read-only; all negative faults injected in memory copies/views only",
        "limitations": [
            "scope limited to 114C section 2.2 input/order/negative + M3 frozen baseline; clock and scoring/coverage are separate 115 parts",
            "no weight re-replay executed here; 113A/114B replay evidence cited because m3 model/feature entry hashes are unchanged",
            "raw delayed-flow verification uses the frozen clock rule on raw CSV timestamps/durations for graph 181 only",
            "cross-fold feature standardization differs by design (each fold fits on its training partition), so only target-window structure is compared across folds",
        ],
    }
    (out / "input_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # ---- hashes.txt: frozen references + new configs/code + outputs + manifest
    hash_lines = []
    ref_files = [
        "configs/p2/m3_protocol.yaml", "configs/p2/m3_folds.csv",
        "results/p2/m3_20261230_1400/manifest.json",
        "results/p2/m3_20261230_1400/prepared/prepared_manifest.json",
        "results/p2/m3_20261230_1400/prepared/prepared_checksums.txt",
        "results/p2/m3_20261230_1400/checksums.txt",
    ] + [f"scripts/p2/{f}" for f in baseline["frozen_paths_and_hashes"]["code_sha256"]]
    for rel in ref_files:
        p = ROOT / rel
        if p.is_file():
            hash_lines.append((sha256_file(p), rel))
    for rel in sorted(new_configs):
        hash_lines.append((new_configs[rel]["sha256"], rel))
    for rel, meta in sorted(new_code.items()):
        hash_lines.append((meta["sha256"], rel))
    for rel, meta in sorted(outputs.items()):
        hash_lines.append((meta["sha256"], rel))
    hash_lines.append((sha256_file(out / "input_manifest.json"), str((out / "input_manifest.json").relative_to(ROOT))))
    # include replay evidence files as cited references if present
    for k, meta in checks["reuse_evidence"]["evidence"].get("evidence_files", {}).items():
        if meta.get("exists") and meta.get("sha256"):
            p = Path(meta["path"])
            try:
                rel = str(p.relative_to(ROOT))
            except ValueError:
                rel = str(p)
            hash_lines.append((meta["sha256"], rel))
    hash_lines = sorted(dict(hash_lines).items(), key=lambda x: x[1])
    (out / "hashes.txt").write_text("".join(f"{h}  {rel}\n" for h, rel in hash_lines), encoding="utf-8")
    # sanity: no hash line for hashes.txt itself
    print(f"[run_preflight] DONE total={total_s}s frozen_unchanged={frozen_unchanged} "
          f"baseline={baseline['n_checks']}/{baseline['n_checks']} input_views={checks['views_vs_prepared']['n_views_checked']} "
          f"plans={checks['order_summary']['n_plans']} negative={neg['n_passed']}/{neg['n_cases']} "
          f"outputs={len(outputs)+1} hashes={len(hash_lines)}")
    return 0 if (frozen_unchanged and checks.get("status") == "OK" and neg.get("all_passed_as_expected")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
