# 原始观测标签层审计报告｜raw_labels_20261230_1058

依据 [109 号独立复核](../../../docs/109-P2首轮独立复核与M3准入条件.md) 第 3 项：将原始标签关联与观测处理分离，固定原始记录键，保留无标签/重复观测在上下文，监督与评分单独屏蔽。

**范围**：仅新增 `scripts/p2/raw_observations.py`、`tests/p2/test_raw_labels.py` 与本运行目录；未修改 `build_stream.py`、`build_strict.py`、`strict_isolation.py`、现有配置或测试；未运行 M3/M4 训练；未修改数据集/P0/P1/既有结果；未 git commit。

## 1. 计数与分母

| 项目 | 数值 |
|---|---:|
| 五个原始 CSV 总行数 | 2,109,792 |
| 排除的无效/空白记录 | 288,602（原因：{"blank_all_observation_columns": 288602}） |
| 观测有效记录（全部保留在 observations/上下文） | 1,821,190 |
| 精确非标签重复组 / 多出行 | 14 / 25 |
| canonical | 1,821,165 |
| context_only（非 canonical 重复副本） | 25 |
| scorable（canonical & label_valid & ~conflict & ~context_only & obs_valid） | 1,821,154 |
| 有效观测标签缺失 / 未知 / 范围外 | 0 / 0 / 11 |
| 重复组标签冲突（组 / 行） | 0 / 0 |
| 原始秒字段非零（valid observations） | 0 |

说明：`out_of_scope` 为已知映射但 5 类范围外（当前 11 行），`label7` 保留、`y=-1`、`label_valid=False`、`scorable=False`；`label7` 中 DoS/DDoS 按旧 M2 口径归并为 `DoS/DDoS`。

## 2. 标签关联与掩码口径

- `Label` 在独立 Pass C 读取，按 `(file, record)` 关联；`record = 原始数据行号 + 2`（1-based 数据行 + 表头），与旧 M2/rows.csv.gz 一致。
- 观测有效性只看观测列（非全空、Flow ID 存在、Timestamp 可解析），不看 Label；全空白行在标签读取前已排除，理由为 `blank_all_observation_columns`。
- 有效观测缺少标签时保留在 `observations`/图中：`label_valid=False, y=-1, scorable=False`。
- `scorable = canonical & label_valid & ~label_conflict & ~context_only & obs_valid`；旧冻结评分掩码由 strict builder 用 `frozen_scoring`/`apply_frozen_scoring` 另行施加，不写入 `scorable`。
- 重复组标签冲突定义：duplicate group with >1 distinct valid normalized raw label; all rows of the group get label_conflict=True；所有组内行保留，canonical 不参与评分。

## 3. 重复保留策略

- 分组列：全部非 Label 观测列（84 列，含 Flow ID、时间戳、时长、端点、全部特征与重复表头列 `Fwd Header Length.1`），原始 CSV 文本值。
- 分组范围：五个文件全局；canonical 固定为 `(cfg inputs.sessions 顺序, record 升序)` 的首条记录。
- 保留所有原始记录，不做整行（含 Label）`drop_duplicates`；非 canonical 副本 `context_only=True, scorable=False`，仍进入观测键、图和历史上下文。
- 旧行为对照：旧 `read_raw_sessions` 先按 Flow ID+Label 过滤，再对含 Label 的整行哈希去重；当前数据标签一致时旧行为丢弃 25 条重复。该旧脚本/旧运行保持只读保留。
- 当前重复组：14 组 / 39 行，多出 25 行；标签冲突 0 组 / 0 行。

| group（前 12 位） | 组大小 | canonical record | 记录 | 标签 | 旧评分行 |
|---|---:|---:|---|---|---:|
| `27ec2ca9ebf9…` | 2 | Wed:461637 | 461637, 461638 | BENIGN | 0 |
| `3896b19993a4…` | 2 | Tue:100671 | 100671, 100672 | BENIGN | 0 |
| `485f026f4955…` | 2 | ThuAM:164290 | 164290, 164291 | BENIGN | 0 |
| `4a966c6188c6…` | 2 | FriDDoS:59710 | 59710, 59711 | BENIGN | 1 |
| `74096692a496…` | 2 | Tue:230335 | 230335, 230336 | BENIGN | 0 |
| `776d0dfde25f…` | 2 | Wed:126687 | 126687, 135648 | DoS Hulk | 1 |
| `80bf230b1ae8…` | 2 | Tue:176850 | 176850, 176855 | BENIGN | 1 |
| `aa20ae6a5ab6…` | 2 | Wed:470429 | 470429, 470430 | BENIGN | 0 |
| `b81ee82f6721…` | 2 | Tue:165501 | 165501, 165502 | BENIGN | 1 |
| `c47d3d48e106…` | 2 | Wed:489943 | 489943, 489944 | BENIGN | 0 |
| `c6cb94f926d8…` | 13 | Wed:515225 | 515225, 515226, 515227, 515228, 515231, 515232… | BENIGN | 0 |
| `da3d2ad8ced0…` | 2 | Wed:324762 | 324762, 324763 | BENIGN | 1 |
| `de946fd1911d…` | 2 | FriPortScan:268518 | 268518, 268522 | BENIGN | 1 |
| `f53970133e0c…` | 2 | FriDDoS:17645 | 17645, 17646 | BENIGN | 0 |

逐行重复组见 [duplicate_groups.csv](duplicate_groups.csv)。

## 4. 旧评分键重叠

- 旧冻结评分键（results/activity_clock/activity/rows.csv.gz）：704,738 行；匹配新观测 704,738，未匹配 0。
- 匹配行中 canonical 704,738，非 canonical 0；scorable 704,738，label_valid 704,738，obs_valid 704,738。
- 旧评分键中属于重复组成员 6 行（均为 canonical），属于多出副本 0 行；旧 y 与新 y 不一致 0 行，窗口不一致 0 行。
- 旧 split 计数（strict 跨界/未完成排除前）：{'test': 280401, 'val': 222617, 'train': 201720}。严格排除后的计数与最终监督掩码由 p2-strict 负责，不在此硬编码。

## 5. 原始时间精度

- 原始 Timestamp 为 `M/D/YYYY H:MM` 分钟精度；有效观测中秒字段非零 0、微秒非零 0。
- `flow_end`/`avail_window` 沿用旧 M2 的分钟起始假设，仅作兼容列；分钟内起点敏感性由 p2-time 负责，本层不固化替代假设。

## 6. 不变性测试与原始审计

- 测试文件：`tests/p2/test_raw_labels.py`（unittest，无 pytest），覆盖：原始标签缺失保留上下文、重复标签冲突、标签置换、精确重复保留/旧含标签去重对照、固定记录键与无效空白行、真实原始数据计数。
- 测试仅改写 `y`/标签掩码时，`observation_fingerprint`、图指纹（`graph_fingerprint(include_y=False)`）、历史 23 维特征与 reset 点保持不变；无标签行仍在图和历史上下文中。
- 命令 `/Users/polaris/项目/2027-thesis-network-anomaly/.venv/bin/python -B -m unittest tests.p2.test_raw_labels -v` → exit 0（输出 `test_output.txt`）。
- 命令 `/Users/polaris/项目/2027-thesis-network-anomaly/.venv/bin/python -B -m unittest discover -s tests/p2 -p test_*.py -v` → exit 0（输出 `discover_output.txt`）。
- 命令 `/Users/polaris/项目/2027-thesis-network-anomaly/.venv/bin/python -B tests/p2/test_raw_labels.py --checks-out /Users/polaris/项目/2027-thesis-network-anomaly/results/p2/raw_labels_20261230_1058/invariance_checks.json` → exit 0（输出 `invariance_checks_stdout.txt`）。

## 7. 关键检查

- `observation_rows`: 1821190
- `observation_fingerprint_unchanged_by_label_attach`: True
- `row_id_contiguous`: True
- `unique_session_record`: True
- `canonical_plus_context_only_equals_observations`: True
- `canonical_equals_observations_minus_context_only`: True
- `label_valid_implies_y_ge_0`: True
- `scorable_matches_definition`: True
- `duplicate_extra_rows_dropped`: 0
- `candidate_rows_not_exact_group`: 0
- `canonical_rows`: 1821165
- `context_only_rows`: 25
- `scorable_rows`: 1821154
- `old_scored_keys`: 704738
- `old_scored_matched`: 704738
- `old_scored_all_matched`: True
- `old_scored_all_canonical`: True
- `old_scored_all_scorable`: True
- `old_scored_extra_duplicate_copies`: 0
- `old_scored_duplicate_group_members`: 6
- `old_y_mismatch`: 0

## 8. 产物与复现

- `raw_summary.json`：全量分母、重复/标签/评分计数、旧评分重叠；`duplicate_policy.json`：重复策略；`label_audit.json`：标签映射与范围；`time_precision_audit.json`：时间精度；`raw_records.json`：记录键与无效行审计；`duplicate_groups.csv`：14 组逐行明细；`invariance_checks.json`：合成数据不变性指纹；`test_output.txt` / `discover_output.txt`：测试输出；`manifest.json`：命令、退出码、输入/代码/产物哈希；`checksums.txt`：产物 SHA-256。
- 复现：`bash reproduce.sh <NEW_RUN_ID>`（拒绝覆盖已有目录）。
- 旧 M2 保留核验：
  - `/Users/polaris/项目/2027-thesis-network-anomaly/results/p2/m2_history_20261230_1023` 的 checksums 34/34 全部匹配=True。

## 9. 限制

- 本运行只审计原始观测/标签层，不做模型训练；不构成 M3 准入或独立终评结论。
- 原始重复分组仅说明观测内容相同与保留策略，不等同于跨实验/跨时间独立；不可据此宣称独立验证。
- `scorable` 是原始层通用掩码，不包含 strict 的 cross-split/pending 排除；两者关系在 strict 报告中核对。
- 288,602 行无效/空白记录经观测列识别后排除；Label 列在独立 Pass C 才读取，空白行标签不参与有效性判断。

生成时间：2026-12-30T11:16:57+08:00；run_id：`20261230_1058`。
