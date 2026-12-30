# P2 时间精度与分钟内起点敏感性报告（run 20261230_1134）

- 协议：[configs/p2/time_precision.yaml](../../../configs/p2/time_precision.yaml)；脚本：[scripts/p2/time_precision.py](../../../scripts/p2/time_precision.py)
- 依据：[docs/109](../109-P2首轮独立复核与M3准入条件.md) 优先修复 2；保留 [docs/108](108-P2首轮M0-M2与G0-G2交付.md) 与 M2 旧诊断。
- 范围：**只读审计与敏感性模拟；未运行 M3/M4 训练；未改 datasets/P0/P1/M2 旧产物；未 git commit。**

## 1. 结论摘要

1. **原始时间只有分钟精度。** 五个公开 CSV 的 1,821,190 条非空观测记录全部为 `M/D/YYYY H:MM` 格式；解析后 seconds=0、microseconds=0；288,602 条全空行（仅 ThuAM）Timestamp 为空（NaT）。原始记录**没有秒或亚秒字段**，无法恢复精确秒数；也无法确认真实起点秒数是被向下取整、四舍五入还是丢弃。
2. **现有 1,821,190 条非空原始记录中 25 条为旧去重口径丢弃的精确重复行**；标签无关层保留全部记录，canonical 观测 1,821,165 条，与旧 M2 valid flows 一致；旧评分口径 scored flows 704,738 条（284 窗）。
3. **当前 `compute_availability` 的分钟 :00 起点是模拟/最早起点假设，不是观测事实。** 在该假设下复算旧评分表：train 201,051 / val 222,284 / test 280,401 条严格可用（与 audit 108 逐格一致；跨切分 1,002 = train→val 669 + val→test 333；旧评分行无 pending）。
4. **分钟内起点敏感性（scored_old，共 704,738 条）：**

| 变体 | 偏移 | 可用窗移动流数 | 占比 | 跨切分 online | pending | 严格可用 train/val/test | 相对基线严格可用 Δ |
|---|---:|---:|---:|---:|---:|---|---|
| minute_start | 0s | 0 | 0.0000% | 1,002 | 0 | 201,051 / 222,284 / 280,401 | train +0 / val +0 / test +0 |
| minute_mid | +30s | 102,032 | 14.4780% | 1,434 | 0 | 200,815 / 222,088 / 280,401 | train -236 / val -196 / test +0 |
| minute_end | +59.999999s | 694,238 | 98.5101% | 13,902 | 0 | 193,808 / 216,627 / 280,401 | train -7,243 / val -5,657 / test +0 |

   - 全部 1,821,190 条原始非空记录（含 25 条 context-only 重复）：minute_mid 移动 205,667 条（11.2930%），minute_end 移动 1,799,082 条（98.7861%）；均只出现 0/+1 分钟移动。
   - **minute_end 只是条件上界**：仅当原始时间确为向下取整/左截断时才成立；公开数据无法确认取整规则，故不能当事实。**公开集不得用于声称真实秒级可用性。**
5. **真实 15 秒延迟必须引用 VM/P1 精确时间戳链路**（docs/104、docs/108）：P1-2 30 分钟 15 秒窗发布间隔 P95 15.114s、窗末到写盘 P95 1,517.91ms；M0 v2 20 分钟 15 秒窗发布间隔 P95 15.122s、窗末到写盘 P95 1,490.76ms（80/80 窗）；P1-4 VM 配对实验 15 秒窗首个正确告警窗末在事件起点后 15 秒、60 秒窗为 60 秒。公开 CICIDS2017 不能支撑秒级延迟结论。

## 2. 原始时间戳精度核验

扫描范围：协议登记的五份原始 CSV（Tuesday、Wednesday、Thursday Morning-WebAttacks、Friday Afternoon-PortScan、Friday Afternoon-DDos），逐个物理数据行（不做旧去重/筛选）。逐文件结果见 [raw_timestamp_precision.json](raw_timestamp_precision.json)。

| 文件 | 数据行 | 非空行 | 全空行 | 分钟格式行 | 秒格式行 | 其他格式 | 唯一时间戳 | 解析秒≠0 | 解析微秒≠0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuesday-WorkingHours | 445,909 | 445,909 | 0 | 445,909 | 0 | 0 | 488 | 0 | 0 |
| Wednesday-workingHours | 692,703 | 692,703 | 0 | 692,703 | 0 | 0 | 509 | 0 | 0 |
| Thursday-WorkingHours-Morning-WebAttacks | 458,968 | 170,366 | 288,602 | 170,366 | 0 | 0 | 241 | 0 | 0 |
| Fri-PortScan | 286,467 | 286,467 | 0 | 286,467 | 0 | 0 | 150 | 0 | 0 |
| Fri-DDos | 225,745 | 225,745 | 0 | 225,745 | 0 | 0 | 93 | 0 | 0 |
| **合计** | 2,109,792 | 1,821,190 | 288,602 | 1,821,190 | 0 | 0 | 1,481 | 0 | 0 |

- 全空行 Timestamp 均为空（0 条带时间戳）；非空行 Timestamp 均非空（0 条为空）；空串解析为 NaT 校验=True。
- 唯一时间戳合计 1,481 个（Tue 488 / Wed 509 / ThuAM 241 / FriPortScan 150 / FriDDoS 93），与 M2 全网格 1,481 个 1 分钟窗一一对应；**没有任何秒/亚秒格式出现**，因此不存在可恢复的精确秒数。
- 原始扫描自检：{"nonblank_rows": {"expected": 1821190, "observed": 1821190, "ok": true}, "blank_rows": {"expected": 288602, "observed": 288602, "ok": true}, "seconds_format_rows": {"expected": 0, "observed": 0, "ok": true}, "other_format_rows": {"expected": 0, "observed": 0, "ok": true}, "nonblank_rows_empty_timestamp": {"expected": 0, "observed": 0, "ok": true}, "blank_rows_with_timestamp": {"expected": 0, "observed": 0, "ok": true}, "unique_timestamps": {"expected": 1481, "observed": 1481, "ok": true}, "parsed_seconds_nonzero_zero": {"expected": 0, "observed": 0, "ok": true}, "parsed_microseconds_nonzero_zero": {"expected": 0, "observed": 0, "ok": true}, "blank_timestamp_parses_to_nat": {"expected": true, "observed": true, "ok": true}, "all_unique_match_minute_pattern": {"expected": true, "observed": true, "ok": true}, "all_ok": true}
- 与标签无关 raw_observations 层 `time_precision_audit` 交叉核对：observations=1,821,190、valid=1,821,190、valid_seconds_nonzero=0、microseconds_nonzero_valid=0、all_zero_subminute_valid=True、与原始扫描行数一致=True。
- 分母说明：`observations` 1,821,190 条（含 25 条精确重复的 context-only 副本）与 canonical 1,821,165 条（旧 M2 口径）；canonical 中 11 条为 out-of-scope 标签行（scorable=False），但可用性只依赖时间列，标签不影响本报告任何敏感性结果。
- **取整规则未知**：秒字段缺失不等于真实起点在 :00，也无法区分 floored / rounded / dropped。

## 3. 时钟与起点假设

- 时钟修正：沿用 features.yaml / M2 的 12 小时规则（raw hour < 6 → +12h），依据采集日程与时间映射，**schedule-supported，不是 packet-verified**。本报告不重新验证时钟。
- 起点假设（预注册于 config）：
  - `minute_start`：偏移 0s，把记录分钟当 :00，当前 `compute_availability` 口径；是**模拟/最早起点假设**，用于复现旧 M2 诊断。
  - `minute_mid`：偏移 30s，中心敏感性，不是点估计。
  - `minute_end`：偏移 59.999999s（60s−1µs），在“左截断/向下取整”模型下是最晚起点，**条件上界**；不是事实，若实际为四舍五入或任意丢秒则不是上界。
- 可用性规则：`flow_end = corrected recorded start + offset + max(Flow Duration, 0)`；`flow_start_window = floor(corrected recorded start)` 始终不变；窗口可见条件 `flow_end <= window_cutoff`（含等号）；可用窗为第一个 cutoff ≥ flow_end 的窗并夹到不早于开始窗。实现直接调用 `build_stream.compute_availability`，未改旧文件。
- 负时长 sentinel（−1µs）按 max(duration,0)=0 处理并在加载层标记。

## 4. 可用性敏感性

口径与阈值均预注册于 configs/p2/time_precision.yaml。CSV 明细见 [availability_sensitivity.csv](availability_sensitivity.csv)，JSON 见 [availability_sensitivity.json](availability_sensitivity.json)。

### 4.1 旧评分口径（scored_old，704,738 条）start split → availability split

| 变体 | start | avail train | avail val | avail test | pending | 合计 | 严格可用 |
|---|---|---:|---:|---:|---:|---:|---:|
| minute_start | train | 201,051 | 669 | 0 | 0 | 201,720 | 201,051 |
| minute_start | val | 0 | 222,284 | 333 | 0 | 222,617 | 222,284 |
| minute_start | test | 0 | 0 | 280,401 | 0 | 280,401 | 280,401 |
| minute_mid | train | 200,815 | 905 | 0 | 0 | 201,720 | 200,815 |
| minute_mid | val | 0 | 222,088 | 529 | 0 | 222,617 | 222,088 |
| minute_mid | test | 0 | 0 | 280,401 | 0 | 280,401 | 280,401 |
| minute_end | train | 193,808 | 7,912 | 0 | 0 | 201,720 | 193,808 |
| minute_end | val | 0 | 216,627 | 5,990 | 0 | 222,617 | 216,627 |
| minute_end | test | 0 | 0 | 280,401 | 0 | 280,401 | 280,401 |

### 4.2 偏移移动分布与时长区间

| 变体 | 口径 | 移动 0 分钟 | 移动 +1 分钟 | 移动 +2 分钟及以上 | 负向移动 |
|---|---|---:|---:|---:|---:|
| minute_start | canonical 全量 | 1,821,165 | 0 | 0 | 0 |
| minute_mid | canonical 全量 | 1,615,498 | 205,667 | 0 | 0 |
| minute_end | canonical 全量 | 22,085 | 1,799,080 | 0 | 0 |

- minute_mid canonical 时长区间移动：[0,1e-06)s 0/2,187 (0.00%)；[1e-06,30)s 0/1,490,872 (0.00%)；[30,60)s 22,888/22,888 (100.00%)；[60,90)s 0/122,439 (0.00%)；[90,120)s 182,779/182,779 (100.00%)；>=120s 0/0 (0.00%)
- minute_end canonical 时长区间移动：[0,1e-06)s 0/2,187 (0.00%)；[1e-06,30)s 1,470,974/1,490,872 (98.67%)；[30,60)s 22,888/22,888 (100.00%)；[60,90)s 122,439/122,439 (100.00%)；[90,120)s 182,779/182,779 (100.00%)；>=120s 0/0 (0.00%)

### 4.3 全部非空原始记录（含 25 条 context-only 重复）

| 变体 | 记录数 | 移动流数 | 占比 | 跨切分 online | pending | 严格可用 |
|---|---:|---:|---:|---:|---:|---:|
| minute_start | 1,821,190 | 0 | 0.0000% | 1,002 | 153 | 1,820,035 |
| minute_mid | 1,821,190 | 205,667 | 11.2930% | 1,695 | 287 | 1,819,208 |
| minute_end | 1,821,190 | 1,799,082 | 98.7861% | 14,276 | 2,201 | 1,804,713 |

canonical 观测（1,821,165 条）按 start split 的 strict-eligible：

| 变体 | train | val | test | strict total | cross | pending |
|---|---:|---:|---:|---:|---:|---:|
| minute_start | 515,194 | 611,634 | 693,182 | 1,820,010 | 1,002 | 153 |
| minute_mid | 514,697 | 611,438 | 693,048 | 1,819,183 | 1,695 | 287 |
| minute_end | 507,577 | 605,976 | 691,135 | 1,804,688 | 14,276 | 2,201 |

逐会话、逐 start split 的 moved / cross / pending / strict-eligible 见 CSV；其中 `group` 为 `train/val/test` 的行即按 start split 统计，`avail_*` 列给出该 start split 的可用切分分布。

## 5. 严格隔离流水线影响（p2-strict）

- 引擎：`p2-strict scripts/p2/strict_isolation.py CLI (analyze_strict, --write-features); configs/p2/features_strict.yaml`；参考变体 minute_start，对比 minute_mid/minute_end；逐变体输出见 `strict_<variant>/` 与 [strict_variant_comparison.json](strict_variant_comparison.json) / [strict_variant_comparison.csv](strict_variant_comparison.csv)。
- 训练统计、样本数、排除项、历史变化与大效应见下节表格（由 p2-strict 返回结构与特征矩阵计算，未重复实现严格隔离逻辑）。

### 5.1 样本数与排除

| 变体 | 偏移 | old scored | strict scored train / val / test | strict total | scored 排除 (cross / pending) | context kept (canonical / dup) | 拟合 n |
|---|---:|---:|---|---:|---|---:|---:|
| minute_start | +0s | 704,738 | 201,051 / 222,284 / 280,401 | 703,736 | 1,002 (1,002 / 0) | 1,820,035 (1,820,010 / 25) | 201,051 |
| minute_mid | +30s | 704,738 | 200,815 / 222,088 / 280,401 | 703,304 | 1,434 (1,434 / 0) | 1,819,208 (1,819,183 / 25) | 200,815 |
| minute_end | +59.999999s | 704,738 | 193,808 / 216,627 / 280,401 | 690,836 | 13,902 (13,902 / 0) | 1,804,713 (1,804,688 / 25) | 193,808 |

排除原因（scored old keys / 全部观测 / canonical）：

| 变体 | scored cross | scored pending | all cross | all pending | canonical cross | canonical pending |
|---|---:|---:|---:|---:|---:|---:|
| minute_start | 1,002 | 0 | 1,002 | 153 | 1,002 | 153 |
| minute_mid | 1,434 | 0 | 1,695 | 287 | 1,695 | 287 |
| minute_end | 13,902 | 0 | 14,276 | 2,201 | 14,276 | 2,201 |

### 5.2 训练统计差异（相对 minute_start；全部在 strict 训练样本上重拟合）

| 变体 | temporal n | temporal maxΔmean / maxΔscale | flow76 n | flow76 maxΔmedian / maxΔmean / maxΔscale | host n | host maxΔmean / maxΔscale | service n | service maxΔmean / maxΔscale |
|---|---:|---|---:|---|---:|---|---:|---|
| minute_start | 201,051 | 0 / 0 | 201,051 | 0 / 0 / 0 | 27,418 | 0 / 0 | 31,733 | 0 / 0 |
| minute_mid | 200,815 | 0.0393962 / 0.0204648 | 200,815 | 57.333 / 65083.8 / 65053.1 | 24,942 | 1.45718 / 5.39228 | 31,725 | 0.000855993 / 0.00158209 |
| minute_end | 193,808 | 2.23943 / 0.571169 | 193,808 | 220.448 / 350249 / 1.22451e+06 | 27,806 | 4.9641 / 409.028 | 30,718 | 0.118169 / 0.273041 |

- 数值容差（预注册）：atol=1e-06；大效应阈值：样本变化 >1.0%、拟合统计绝对差 >0.01、历史任列变化率 >5.0%。
- minute_mid 最大拟合变化：temporal mean 0.0393962（rel 4.08%，`ss_streak`）；temporal scale 0.0204648（rel 2.40%，`ss_last_gap`）；flow76 mean 65083.8（rel 1.88%，`Flow Duration`）；flow76 scale 65053.1（rel 0.95%，`Bwd IAT Total`）；host mean 1.45718（rel 9.87%，`degree`）；host scale 5.39228（rel 4.37%，`degree`）；service mean 0.000855993（rel 0.06%，`protocol`）；service scale 0.00158209（rel 0.10%，`log1p(port)`）；flow76 median 57.333（rel 1.69%，`Flow IAT Mean`）。
- minute_end 最大拟合变化：temporal mean 2.23943（rel 14.80%，`sd_last_gap`）；temporal scale 0.571169（rel 6.12%，`sd_last_gap`）；flow76 mean 350249（rel 6.89%，`Flow Duration`）；flow76 scale 1.22451e+06（rel 18.14%，`Flow Bytes/s`）；host mean 4.9641（rel 33.64%，`degree`）；host scale 409.028（rel 331.75%，`degree`）；service mean 0.118169（rel 13.24%，`log1p(degree)`）；service scale 0.273041（rel 39.50%，`log1p(degree)`）；flow76 median 220.448（rel 6.47%，`Flow IAT Mean`）。

- strict 训练拟合样本类别支持：
  - minute_start：n=201,051，Normal 165,614、Scan 16,209、DoS/DDoS 11,286、BruteForce 6,703、WebAttack 1,239。
  - minute_mid：n=200,815，Normal 165,380、Scan 16,209、DoS/DDoS 11,286、BruteForce 6,703、WebAttack 1,237。
  - minute_end：n=193,808，Normal 159,653、Scan 15,227、DoS/DDoS 11,161、BruteForce 6,567、WebAttack 1,200。

### 5.3 历史特征变化（相对 minute_start）

注：历史变化率在两种变体共同 strict-kept 的键 (session, record) 上计算；minute_end 排除了更多流动，共同键集合与 minute_mid 不同，因此变化率不一定随偏移单调增大。

| 变体 | all common kept n | 任列变化率 | 最大单列变化率 | scored common n | scored 任列变化率 | scored 最大单列变化率 |
|---|---:|---:|---:|---:|---:|---:|
| minute_start | 1,820,035 | 0.0000% | 0.0000% | 703,736 | 0.0000% | 0.0000% |
| minute_mid | 1,819,208 | 75.0344% | 44.5947% | 703,304 | 71.3259% | 53.0269% |
| minute_end | 1,804,713 | 51.0083% | 41.2205% | 690,836 | 51.8821% | 41.2147% |

- minute_mid 变化最大的历史列：all common kept = `ss_prev15_count` 44.59%, `ss_prev60_count` 43.30%, `sd_prev15_count` 40.40%；scored common = `ss_prev15_count` 53.03%, `ss_prev60_count` 50.89%, `ds_prev15_count` 49.37%。
  - scored 按 start split 任列变化率：train 71.9408%（n=200,815）、val 87.3496%（n=222,088）、test 58.1942%（n=280,401）。
- minute_end 变化最大的历史列：all common kept = `sh_prev60_windows` 41.22%, `sd_prev60_windows` 27.37%, `sd_prev15_count` 25.71%；scored common = `sh_prev60_windows` 41.21%, `sd_prev15_count` 32.53%, `sd_prev60_count` 32.30%。
  - scored 按 start split 任列变化率：train 45.4269%（n=193,808）、val 88.7955%（n=216,627）、test 27.8259%（n=280,401）。

### 5.4 大效应与条件检查

| 变体 | 大效应 | 触发项 |
|---|---|---|
| minute_start | 否 | — |
| minute_mid | 是 | fit_stat:flow76_mean; fit_stat:flow76_scale; fit_stat:host_mean; fit_stat:host_scale; fit_stat:temporal_mean; fit_stat:temporal_scale; history_change:all_common_kept; history_change:scored_common_kept |
| minute_end | 是 | fit_stat:flow76_mean; fit_stat:flow76_scale; fit_stat:host_mean; fit_stat:host_scale; fit_stat:service_mean; fit_stat:service_scale; fit_stat:temporal_mean; fit_stat:temporal_scale; history_change:all_common_kept; history_change:scored_common_kept; sample_count:scored_strict_train; sample_count:scored_strict_val |

- 与可用性敏感性独立交叉核对：全部通过 = **True**（逐变体 strict scored by split、scored cross/pending、context kept total/canonical 与第 4 节独立计算一致）。
  - minute_start: scored {'train': 201051, 'val': 222284, 'test': 280401} / cross 1002 / pending 0 / context 1,820,035；minute_mid: scored {'train': 200815, 'val': 222088, 'test': 280401} / cross 1434 / pending 0 / context 1,819,208；minute_end: scored {'train': 193808, 'val': 216627, 'test': 280401} / cross 13902 / pending 0 / context 1,804,713
- 逐变体完整输出：`strict_<variant>/strict_analysis.json`（拟合统计、样本数、排除摘要、fingerprints）、`strict_fit_stats.npz`、`strict_features.npz`（23 列原始历史特征 payload）、`cli_stdout.txt`。
- 每折/全量 strict 阈值与图谱指纹变化：见 [strict_variant_comparison.json](strict_variant_comparison.json) 的 `variants.*.fingerprint_changes_vs_minute_start`（训练样本/边/度/节点键 fingerprint 变化）。

## 6. 测试

- 命令：`.venv/bin/python -B -m unittest tests.p2.test_time_precision -v`；退出码 **0**；完整输出见 [test_output.txt](test_output.txt)。
- 覆盖：0/1µs/60s/60s+1µs × 0/30/59.999999s 精确边界、cutoff 含等号、开始窗不变；五份原始 CSV 全部有效时间戳秒=0 与空行 NaT；敏感性移动与计数一致性；预注册偏移/配置；标签无关性。

## 7. 限制与不可声称

- Public CICIDS2017 CSVs record minute-only timestamps; exact seconds cannot be recovered. We cannot confirm whether seconds were floored, rounded, or dropped.
- minute_start (offset 0) is the current simulation/earliest-start assumption, not a measured start.
- minute_end is a conditional upper bound only under a floor/left-truncation model; it is not a fact.
- Public data cannot establish real second-level availability and must not be used to claim it.
- The 12h clock correction is schedule-supported, not packet-verified.
- Real 15-second online latency evidence must come from the VM/P1 exact-timestamp chain (docs/104, docs/108, M0/P1 results), not from public CICIDS2017.
- 本报告未运行 M3/M4，未训练任何模型，不产生任何新模型指标。
- 严格流水线结果依赖 p2-strict 的隔离定义与标签无关观测层；其样本数与旧 704,738 口径需按其定义分别报告。

## 8. 命令与退出码

| 步骤 | 命令 | 退出码 |
|---|---|---:|
| main | `.venv/bin/python -B scripts/p2/time_precision.py --run-id 20261230_1134 --config configs/p2/time_precision.yaml` | 0 |
| strict_minute_start | `.venv/bin/python -B scripts/p2/strict_isolation.py --config configs/p2/features_strict.yaml --time-assumption minute_start --out-dir results/p2/time_precision_20261230_1134/strict_minute_start --write-features` | 0 |
| strict_minute_mid | `.venv/bin/python -B scripts/p2/strict_isolation.py --config configs/p2/features_strict.yaml --time-assumption minute_mid --out-dir results/p2/time_precision_20261230_1134/strict_minute_mid --write-features` | 0 |
| strict_minute_end | `.venv/bin/python -B scripts/p2/strict_isolation.py --config configs/p2/features_strict.yaml --time-assumption minute_end --out-dir results/p2/time_precision_20261230_1134/strict_minute_end --write-features` | 0 |
| tests | `.venv/bin/python -B -m unittest tests.p2.test_time_precision -v` | 0 |

## 9. 文件

- [protocol.json](protocol.json)、[raw_timestamp_precision.json](raw_timestamp_precision.json)、[availability_sensitivity.json](availability_sensitivity.json)、[availability_sensitivity.csv](availability_sensitivity.csv)、[strict_variant_comparison.json](strict_variant_comparison.json)、[strict_variant_comparison.csv](strict_variant_comparison.csv)、[test_output.txt](test_output.txt)、[command_log.json](command_log.json)、[manifest.json](manifest.json)、[checksums.txt](checksums.txt)、[reproduce.sh](reproduce.sh)
- 逐变体 strict 输出：`strict_minute_start/`、`strict_minute_mid/`、`strict_minute_end/`（各含 strict_analysis.json、strict_fit_stats.npz、strict_features.npz、cli_stdout.txt）。

## 10. 过程记录与失败尝试

- results/p2/time_precision_20261230_1118 is preserved as a process/failed attempt: it was aborted by the strict-code hash guard because scripts/p2/strict_isolation.py changed during that run (after minute_start). It has no manifest/checksums and is not the canonical denominator.
- results/p2/time_precision_20261230_1124 is preserved as a superseded process run: all data, strict outputs and frozen code hashes were valid, but report.md formatted minute_end's offset as +60s instead of +59.999999s. It is not the canonical denominator; the report formatting was fixed and the canonical CLI rerun under a new run id.
- The canonical run was launched only after p2-strict's CODE FROZEN notice (strict_isolation.py 64ce2b78..., raw_observations.py 71d3d71a..., features_strict.yaml 33c8d22f...); strict_variant_comparison.json records strict_code_hashes, and the hash guard verifies all three variants used identical scripts/p2/strict_isolation.py, scripts/p2/raw_observations.py and configs/p2/features_strict.yaml.
- No old M2 diagnostics, datasets or P0/P1 artifacts were modified; no M3/M4 training was run; no git commit was made.

