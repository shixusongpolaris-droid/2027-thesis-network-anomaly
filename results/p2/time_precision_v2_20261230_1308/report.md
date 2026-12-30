# P2 时间精度与分钟内起点敏感性 v2 报告（run 20261230_1308）

- 协议：[configs/p2/time_precision_v2.yaml](../../../configs/p2/time_precision_v2.yaml)；脚本：[scripts/p2/time_precision_v2.py](../../../scripts/p2/time_precision_v2.py)
- 依据：[docs/111](../../../docs/111-P2严格隔离复核与评分图覆盖审计.md)（严格 v2 评分图目标窗修复）；保留 [v1 run 1134](../time_precision_20261230_1134/report.md)、[v1 strict 1127](../m2_strict_20261230_1127/report.md) 与 v1 代码/配置/测试不变。
- 范围：**只读审计 + strict v2 三起点敏感性；未运行 M3/M4 训练；未改 datasets/P0/P1/M2/v1 旧产物；未 git commit。**

## 1. 结论摘要

1. **原始时间只有分钟精度（与 v1 相同）。** 五个公开 CSV 的 1,821,190 条非空观测记录全部为 `M/D/YYYY H:MM`；解析后 seconds=0、microseconds=0；288,602 条全空行（仅 ThuAM）Timestamp 为空（NaT）；唯一分钟 1,481 个。原始记录没有秒/亚秒字段，无法恢复精确秒数；也无法确认真实起点秒数是被向下取整、四舍五入还是丢弃。
2. **strict v2 目标窗修复已生效。** 评分目标按其可用窗 `(session, avail_window)` 建立目标图；minute_start 目标窗 **144 / 49 / 110**（v1 旧开始窗图 135 / 43 / 106），minute_mid **150 / 53 / 114**，minute_end **150 / 52 / 113**。v2 三变体 `missing_flow_count=0`；v1 minute_start 的 **19,348** 条无图评分流（train 517 / val 18,399 / test 432；Normal 513+1,284+432、Scan 4、DoS/DDoS 17,115）已全部覆盖；v1 旧图清单下 mid/end 参考缺口 20,973 / 66,002 亦归零。supervision 与严格评分键双向差集 missing/extra_supervised/extra_candidates/duplicate/cross_partition 均为 0，avail/split/y 错配 0，supports/by_split 一致；目标图 `n_supervised` 合计等于 strict 评分总数。
3. **可用性敏感性计数与 v1 完全一致。** 同一 raw 层、同一 offset 与同一可用性规则；v2 只改变严格建图的目标窗集合。scored_old 严格可用仍为 minute_start 201,051/222,284/280,401；minute_mid 200,815/222,088/280,401；minute_end 193,808/216,627/280,401；移动/跨切分/pending 计数逐项等于 v1。
4. **temporal 23 与 flow76 拟合与 v1 逐位相同；host/service 因目标图集扩大而重拟合。** 三种假设下 temporal/flow76 的 mean/scale/median/missing 与 v1 最大绝对差均为 0（训练评分键/特征未变）；host/service 使用 v2 目标训练图（minute_start 144 个 train 图 vs v1 135 个）重拟合，报告新旧节点数、均值与尺度差。历史 23 维 payload 与 v1 相同，跨变体历史变化率与 v1 相同。
5. **v2 三变体相对 minute_start 的敏感性仍然显著**：mid/end 均触发拟合统计（含 v2 目标图下更大的 host/service 变化）与历史大效应；end 另触发 >1% 严格样本变化；详见第 4 节。**公开集分钟级时间不能当作真实秒级在线表现**；`minute_start` 是模拟/最早起点假设，`minute_end` 仅在向下取整/左截断假设下是条件上界。

## 2. strict v2 目标窗覆盖与监督对齐

目标窗由最终可评分键的 `(session, avail_window, split)` 去重派生（非旧开始窗清单、非硬编码）；每个可用窗使用当窗全部严格可见流建图，仅监督掩码内流计损失/指标，无标签/上下文/重复行不计分母。逐变体输出见 `strict_<variant>/` 的 `target_windows.csv`、`target_window_graphs.csv`、`supervised_nodes.csv.gz`、`prediction_key_manifest.csv.gz`、`scoring_graph_alignment.json`。

| 变体 | 目标窗 train/val/test | v2 目标图 train/val/test | v1 旧图 | 新增图 | v1 缺失流参考 | v2 missing_flow_count | supervision missing/extra/dup/cross | n_supervised 合计 | strict scored 合计 |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| minute_start | 144/49/110 | 144/49/110 | 135/43/106 | 9/6/4 | 19,348 | 0 | 0/0/0/0 | 703,736 | 703,736 |
| minute_mid | 150/53/114 | 150/53/114 | 135/43/106 | 15/10/8 | 20,973 | 0 | 0/0/0/0 | 703,304 | 703,304 |
| minute_end | 150/52/113 | 150/52/113 | 135/43/106 | 15/10/8 | 66,002 | 0 | 0/0/0/0 | 690,836 | 690,836 |

- minute_start: target_window_graphs=303 行；target_windows.csv=303 行；old_start_scored 窗={'train': 135, 'val': 43, 'test': 106}（相对 v1 旧图减少 0）；supervised_nodes.csv.gz=703736 行；prediction_key_manifest.csv.gz=703736 行；missing_flow_count=0（v1 19,348）；graphs_cover_all_targets=True；resolved=True。
  - scoring_graph_alignment 标量摘要：{"n_scored_keys": 703736, "n_supervised_nodes_from_graphs": 703736, "n_supervision_eligible_graph_nodes": 703736, "missing": 0, "extra_candidates": 0, "extra_supervised": 0, "duplicate": 0, "cross_partition": 0, "avail_window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "supports_identical": true, "by_split_identical": true, "context_only_supervised": 0, "note": "supervised nodes are exported from the actual target-window graphs (fit+aux); only scoring-mask nodes are supervised; context nodes in the same graphs are excluded."}
- minute_mid: target_window_graphs=317 行；target_windows.csv=317 行；old_start_scored 窗={'train': 135, 'val': 43, 'test': 106}（相对 v1 旧图减少 0）；supervised_nodes.csv.gz=703304 行；prediction_key_manifest.csv.gz=703304 行；missing_flow_count=0（v1 20,973）；graphs_cover_all_targets=True；resolved=True。
  - scoring_graph_alignment 标量摘要：{"n_scored_keys": 703304, "n_supervised_nodes_from_graphs": 703304, "n_supervision_eligible_graph_nodes": 703304, "missing": 0, "extra_candidates": 0, "extra_supervised": 0, "duplicate": 0, "cross_partition": 0, "avail_window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "supports_identical": true, "by_split_identical": true, "context_only_supervised": 0, "note": "supervised nodes are exported from the actual target-window graphs (fit+aux); only scoring-mask nodes are supervised; context nodes in the same graphs are excluded."}
- minute_end: target_window_graphs=315 行；target_windows.csv=315 行；old_start_scored 窗={'train': 135, 'val': 42, 'test': 105}（相对 v1 旧图减少 2）；supervised_nodes.csv.gz=690836 行；prediction_key_manifest.csv.gz=690836 行；missing_flow_count=0（v1 66,002）；graphs_cover_all_targets=True；resolved=True。
  - scoring_graph_alignment 标量摘要：{"n_scored_keys": 690836, "n_supervised_nodes_from_graphs": 690836, "n_supervision_eligible_graph_nodes": 690836, "missing": 0, "extra_candidates": 0, "extra_supervised": 0, "duplicate": 0, "cross_partition": 0, "avail_window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "supports_identical": true, "by_split_identical": true, "context_only_supervised": 0, "note": "supervised nodes are exported from the actual target-window graphs (fit+aux); only scoring-mask nodes are supervised; context nodes in the same graphs are excluded."}

- v1 参考缺口：minute_start 19,348 条（train 517 / val 18,399 / test 432）；v1 每变体若沿用旧图清单的参考缺失流为 {"minute_start": 19348, "minute_mid": 20973, "minute_end": 66002}（仅参考；v1 只构建了 minute_start）。v2 三变体 missing_flow_count 均为 0，且目标图数与目标窗数一致。
- v2 supervision 与 `target_window_graphs.csv` 的 `n_supervised` 合计、strict 评分总数三者一致；目标图包含当窗严格可见流（`n_flows` 含 context-only/无标签/非监督流），未把延后完成流移回开始窗，也未为对齐旧图删除流。

## 3. v1 ↔ v2 拟合/历史/样本对比

| 变体 | temporal 23 = v1（maxΔmean/scale） | flow76 = v1（maxΔmedian/mean/scale） | history payload = v1（maxΔ） | sample counts = v1 | host n v1→v2（Δ），maxΔmean/scale | service n v1→v2（Δ），maxΔmean/scale |
|---|---|---|---|---|---|---|
| minute_start | True (0.0 / 0.0) | True (0.0 / 0.0 / 0.0) | True (0.0) | True | 27,418→28,679 (+1,261)，5.37355 / 359.189 | 31,733→35,345 (+3,612)，0.154884 / 0.238079 |
| minute_mid | True (0.0 / 0.0) | True (0.0 / 0.0 / 0.0) | True (0.0) | True | 24,942→26,881 (+1,939)，8.91658 / 501.365 | 31,725→37,341 (+5,616)，0.222369 / 0.322779 |
| minute_end | True (0.0 / 0.0) | True (0.0 / 0.0 / 0.0) | True (0.0) | True | 27,806→30,033 (+2,227)，2.81153 / 61.7184 | 30,718→37,039 (+6,321)，0.156306 / 0.0872051 |

- **temporal 23 与 flow76 逐位相同**：三种假设下 mean/scale/median/missing/fallback 数组与 v1 完全相等（最大绝对差 0），训练行数与类别支持不变。
- **host/service 是 v2 唯一变化的拟合部分**：训练目标图分钟起点从 135 个旧开始窗增至 144 个目标窗；旧/新节点数与均值/尺度差见上表与 [v1_v2_fit_comparison.csv](v1_v2_fit_comparison.csv)。若 v1 与 v2 的流/历史训练键和特征不变，则 temporal/flow76 必须一致，本 run 已逐位核验。
- **历史 payload 与 v1 逐位相同**（相同 23 列原始历史特征、相同 strict_keep、相同行键）；v2 跨变体历史变化率与 v1 相同（see §4.3）。

## 4. v2 三变体敏感性

### 4.1 样本数与排除

| 变体 | 偏移 | v2 strict scored train / val / test | strict total | scored 排除 (cross / pending) | context kept | 拟合 n |
|---|---:|---|---:|---|---:|---:|
| minute_start | +0s | 201,051 / 222,284 / 280,401 | 703,736 | 1,002 (1,002 / 0) | 1,820,035 | 201,051 |
| minute_mid | +30s | 200,815 / 222,088 / 280,401 | 703,304 | 1,434 (1,434 / 0) | 1,819,208 | 200,815 |
| minute_end | +59.999999s | 193,808 / 216,627 / 280,401 | 690,836 | 13,902 (13,902 / 0) | 1,804,713 | 193,808 |

### 4.2 v2 拟合统计相对 v2 minute_start 的差异

| 变体 | temporal n | temporal maxΔmean / maxΔscale | flow76 n | flow76 maxΔmedian / mean / scale | host n | host maxΔmean / maxΔscale | service n | service maxΔmean / maxΔscale |
|---|---:|---|---:|---|---:|---|---:|---|
| minute_start | 201,051 | 0 / 0 | 201,051 | 0 / 0 / 0 | 28,679 | 0 / 0 | 35,345 | 0 / 0 |
| minute_mid | 200,815 | 0.0393962 / 0.0204648 | 200,815 | 57.333 / 65083.8 / 65053.1 | 26,881 | 5.00021 / 147.568 | 37,341 | 0.0680256 / 0.0853079 |
| minute_end | 193,808 | 2.23943 / 0.571169 | 193,808 | 220.448 / 350249 / 1.22451e+06 | 30,033 | 2.40209 / 111.557 | 37,039 | 0.0699158 / 0.0896082 |

- 数值容差：atol=1e-06；大效应阈值：样本变化 >1.0%、拟合统计绝对差 >0.01、历史任列变化率 >5.0%。
- minute_mid 相对 v2 minute_start 的最大拟合变化：temporal mean 0.0393962（rel 4.08%，`ss_streak`）；temporal scale 0.0204648（rel 2.40%，`ss_last_gap`）；flow76 mean 65083.8（rel 1.88%，`Flow Duration`）；flow76 scale 65053.1（rel 0.95%，`Bwd IAT Total`）；host mean 5.00021（rel 24.84%，`degree`）；host scale 147.568（rel 30.59%，`degree`）；service mean 0.0680256（rel 6.49%，`log1p(degree)`）；service scale 0.0853079（rel 9.18%，`log1p(degree)`）。
- minute_end 相对 v2 minute_start 的最大拟合变化：temporal mean 2.23943（rel 14.80%，`sd_last_gap`）；temporal scale 0.571169（rel 6.12%，`sd_last_gap`）；flow76 mean 350249（rel 6.89%，`Flow Duration`）；flow76 scale 1.22451e+06（rel 18.14%，`Flow Bytes/s`）；host mean 2.40209（rel 11.93%，`degree`）；host scale 111.557（rel 23.12%，`degree`）；service mean 0.0699158（rel 6.67%，`log1p(degree)`）；service scale 0.0896082（rel 9.64%，`log1p(degree)`）。

### 4.3 历史特征变化（相对 v2 minute_start，与 v1 相同）

| 变体 | all common kept n | 任列变化率 | 最大单列变化率 | scored common n | scored 任列变化率 | scored 最大单列变化率 | = v1 |
|---|---:|---:|---:|---:|---:|---:|---|
| minute_start | 1,820,035 | 0.0000% | 0.0000% | 703,736 | 0.0000% | 0.0000% | True |
| minute_mid | 1,819,208 | 75.0344% | 44.5947% | 703,304 | 71.3259% | 53.0269% | True |
| minute_end | 1,804,713 | 51.0083% | 41.2205% | 690,836 | 51.8821% | 41.2147% | True |

- minute_mid 最大变化列：all common kept = `ss_prev15_count` 44.59%, `ss_prev60_count` 43.30%, `sd_prev15_count` 40.40%；scored common = `ss_prev15_count` 53.03%, `ss_prev60_count` 50.89%, `ds_prev15_count` 49.37%。
  - scored 按 start split 任列变化率：train 71.9408%（n=200,815）、val 87.3496%（n=222,088）、test 58.1942%（n=280,401）。
- minute_end 最大变化列：all common kept = `sh_prev60_windows` 41.22%, `sd_prev60_windows` 27.37%, `sd_prev15_count` 25.71%；scored common = `sh_prev60_windows` 41.21%, `sd_prev15_count` 32.53%, `sd_prev60_count` 32.30%。
  - scored 按 start split 任列变化率：train 45.4269%（n=193,808）、val 88.7955%（n=216,627）、test 27.8259%（n=280,401）。

### 4.4 大效应与条件检查

| 变体 | 大效应 | 触发项 |
|---|---|---|
| minute_start | 否 | — |
| minute_mid | 是 | fit_stat:flow76_mean; fit_stat:flow76_scale; fit_stat:host_mean; fit_stat:host_scale; fit_stat:service_mean; fit_stat:service_scale; fit_stat:temporal_mean; fit_stat:temporal_scale; history_change:all_common_kept; history_change:scored_common_kept |
| minute_end | 是 | fit_stat:flow76_mean; fit_stat:flow76_scale; fit_stat:host_mean; fit_stat:host_scale; fit_stat:service_mean; fit_stat:service_scale; fit_stat:temporal_mean; fit_stat:temporal_scale; history_change:all_common_kept; history_change:scored_common_kept; sample_count:scored_strict_train; sample_count:scored_strict_val |

- 与可用性敏感性独立交叉核对：全部通过 = **True**；目标窗与目标图数、missing_flow_count=0、supervision 四类差集=0、n_supervised=strict scored、temporal/flow/history 与 v1 相等均通过。
- 逐变体完整 v2 输出：`strict_<variant>/strict_analysis.json`、`strict_fit_stats.npz`、`strict_features.npz`、`target_windows.csv`、`target_window_graphs.csv`、`supervised_nodes.csv.gz`、`prediction_key_manifest.csv.gz`、`scoring_graph_alignment.json`、`cli_stdout.txt`。

### 4.5 可用性敏感性（与 v1 完全一致）

| 变体 | 偏移 | scored 移动流数 | 占比 | scored cross | scored pending | 严格可用 train/val/test | canonical strict total |
|---|---:|---:|---:|---:|---:|---|---:|
| minute_start | +0s | 0 | 0.0000% | 1,002 | 0 | 201,051 / 222,284 / 280,401 | 1,820,010 |
| minute_mid | +30s | 102,032 | 14.4780% | 1,434 | 0 | 200,815 / 222,088 / 280,401 | 1,819,183 |
| minute_end | +59.999999s | 694,238 | 98.5101% | 13,902 | 0 | 193,808 / 216,627 / 280,401 | 1,804,688 |

- minute_start 旧评分表与 audit 108 逐格一致 = True；三变体计数与 v1 逐项相同 = True。
- 可用性规则/offset/原始层未变；只有 strict 建图目标窗从旧开始窗改为评分目标可用窗。移动/跨切分/pending/严格可用数与 v1 报告 [availability_sensitivity.csv](../time_precision_20261230_1134/availability_sensitivity.csv) 一致，本 run 的 [availability_sensitivity.csv](availability_sensitivity.csv) 为独立重算结果。

## 5. 原始时间精度与假设约束

| 文件 | 数据行 | 非空行 | 全空行 | 分钟格式行 | 秒格式行 | 唯一时间戳 |
|---|---:|---:|---:|---:|---:|---:|
| Tuesday-WorkingHours | 445,909 | 445,909 | 0 | 445,909 | 0 | 488 |
| Wednesday-workingHours | 692,703 | 692,703 | 0 | 692,703 | 0 | 509 |
| Thursday-WorkingHours-Morning-WebAttacks | 458,968 | 170,366 | 288,602 | 170,366 | 0 | 241 |
| Fri-PortScan | 286,467 | 286,467 | 0 | 286,467 | 0 | 150 |
| Fri-DDos | 225,745 | 225,745 | 0 | 225,745 | 0 | 93 |

- 全空行 Timestamp 均为空（0 条带时间戳）；空串解析 NaT=True；解析秒/微秒≠0=0/0；与 v1 相同的分钟精度事实。
- 时钟修正仍为 schedule-supported、非 packet-verified；`minute_start` 是模拟/最早起点；`minute_mid` 中心敏感性；`minute_end` 仅在向下取整/左截断假设下为条件上界。
- **公开集不能建立真实秒级可用性**；真实 15 秒延迟引用 VM/P1 精确时间戳链路：P1-2 30 分钟 15 秒窗发布间隔 P95 15.114s、窗末到写盘 P95 1,517.91ms；M0 v2 20 分钟 15 秒窗发布间隔 P95 15.122s、窗末到写盘 P95 1,490.76ms；P1-4 15s/60s 首个正确告警窗末 15s/60s（docs/104、docs/108）。

## 6. 测试、命令与证据

- 命令：`.venv/bin/python -B -m unittest tests.p2.test_time_precision tests.p2.test_time_precision_v2 -v`；退出码 **0**；完整输出见 [test_output.txt](test_output.txt)。测试覆盖 v1 边界/原始时间/敏感性/标签无关 + v2 目标窗覆盖/监督对齐/v1↔v2 相等性。
- v1 run 1134 校验和：运行前 24/24 OK；运行后 24/24 OK（保持原位）。

| 步骤 | 命令 | 退出码 |
|---|---|---:|
| main | `.venv/bin/python -B scripts/p2/time_precision_v2.py --run-id 20261230_1308 --config configs/p2/time_precision_v2.yaml` | 0 |
| strict_v2_minute_start | `.venv/bin/python -B scripts/p2/strict_v2.py --config configs/p2/features_strict_v2.yaml --time-assumption minute_start --out-dir results/p2/time_precision_v2_20261230_1308/strict_minute_start --write-features` | 0 |
| strict_v2_minute_mid | `.venv/bin/python -B scripts/p2/strict_v2.py --config configs/p2/features_strict_v2.yaml --time-assumption minute_mid --out-dir results/p2/time_precision_v2_20261230_1308/strict_minute_mid --write-features` | 0 |
| strict_v2_minute_end | `.venv/bin/python -B scripts/p2/strict_v2.py --config configs/p2/features_strict_v2.yaml --time-assumption minute_end --out-dir results/p2/time_precision_v2_20261230_1308/strict_minute_end --write-features` | 0 |
| tests | `.venv/bin/python -B -m unittest tests.p2.test_time_precision tests.p2.test_time_precision_v2 -v` | 0 |

## 7. 限制与不可声称

- Public CICIDS2017 CSVs record minute-only timestamps; exact seconds cannot be recovered. We cannot confirm whether seconds were floored, rounded, or dropped.
- minute_start (offset 0) is the current simulation/earliest-start assumption, not a measured start.
- minute_end is a conditional upper bound only under a floor/left-truncation model; it is not a fact.
- Public data cannot establish real second-level availability and must not be used to claim it.
- The 12h clock correction is schedule-supported, not packet-verified.
- Real 15-second online latency evidence must come from the VM/P1 exact-timestamp chain (docs/104, docs/108, M0/P1 results), not from public CICIDS2017.
- 本报告未运行 M3/M4、未训练任何模型、不产生任何新模型指标；v2 是严格隔离/评分图覆盖修复后的时间敏感性，不是 M3 准入或性能证明。
- v2 目标窗覆盖只说明图清单与监督评分键对齐；共享批次、弱标签、独立终评不足仍按 110 号限制处理。

## 8. 文件与过程记录

- 本 run：[report.md](report.md)、[manifest.json](manifest.json)、[checksums.txt](checksums.txt)、[protocol.json](protocol.json)、[strict_variant_comparison.json](strict_variant_comparison.json)、[strict_variant_comparison.csv](strict_variant_comparison.csv)、[v2_target_coverage.csv](v2_target_coverage.csv)、[v1_v2_fit_comparison.csv](v1_v2_fit_comparison.csv)、[availability_sensitivity.json](availability_sensitivity.json)、[availability_sensitivity.csv](availability_sensitivity.csv)、[test_output.txt](test_output.txt)、[command_log.json](command_log.json)、[process_notes.md](process_notes.md)、[reproduce.sh](reproduce.sh)。
- 保留的 v1 参考：[time_precision_20261230_1134/report.md](../time_precision_20261230_1134/report.md)、[m2_strict_20261230_1127/report.md](../m2_strict_20261230_1127/report.md)；v1 代码/配置/测试未改。
- 过程记录：
  - v1 canonical run results/p2/time_precision_20261230_1134 and v1 strict run results/p2/m2_strict_20261230_1127 are preserved read-only; v1 code/config/tests are not edited.
  - This v2 run uses p2-strict v2 generator scripts/p2/strict_v2.py + configs/p2/features_strict_v2.yaml for all three time assumptions, with a strict-code/config hash guard before/after each variant.
  - Hash guard covers strict_v2.py, raw_observations.py, features_strict_v2.yaml and imported dependencies (build_stream.py, graph.py, features.yaml, v1 strict_isolation.py). build_strict_v2.py and strict_v2_fold_cache.py are not imported by this CLI path; their start hashes are recorded in protocol.json/manifest.json but they are not abort-guarded.
  - Availability sensitivity counts are expected unchanged from v1 (same raw layer, same offsets, same availability rule); v2 only fixes strict target-window graph coverage.
  - No M3/M4 training; no model weights or metrics; no git commit; no datasets/P0/P1/M2 overwrite.

