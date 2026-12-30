# P2 严格在线隔离与重拟合报告｜m2_strict_20261230_1127

生成时间：2026-12-30T11:32:02+08:00（Asia/Shanghai）  
指南：[docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md](../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)，187 行，SHA-256 `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`  
协议：`results/p2/m2_strict_20261230_1127/protocol.json`（工作前写入）；配置：`configs/p2/features_strict.yaml`（`p2_history_fullgrid_strict_v1`）  
范围：docs/109 第 1 项（严格在线隔离 + 全量重拟合）及其与原始标签层/时间敏感性的接口。**无模型训练（M3/M4/M5/M6 未运行）、无权重/阈值修改、无旧 M2/M1/P0/P1 文件覆盖、无 git commit。**

## 0. 结论摘要

- 全量检查：**88/88 通过**（逐项见 `check_table.csv` / `isolation_assertions.json`）；测试 `.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v`：exit 0，17 项通过。
- 原始观测 1,821,190（canonical 1,821,165；精确重复上下文额外 25 行）；旧评分键 704,738 条全部匹配 canonical/标签有效/无冲突。
- 严格隔离仅在旧评分口径上排除 **1,002** 条跨界/未完成评分流（cross_split_online 1,002；pending 0），评分样本为 **train 201,051 / val 222,284 / test 280,401，合计 703,736**，与 docs/109 期望一致（由数据计算后断言，非硬编码）。
- 严格上下文保留 **1,820,035** 行（含未评分 canonical 上下文与 25 条 context-only 精确重复；全部进入无标签 FeatureStream，但仅 703,736 条评分）。
- 训练统计全部在严格训练行/窗口上重拟合：temporal n=201,051、flow76 n=201,051、host n=27,418、service n=31,733；旧 online 拟合 n=201,720 不再复用（仅作 before 对照）。
- 扰动：验证/测试/排除行的数值特征、端点与标签改变后，训练特征矩阵、训练图边/度数/上下文键、拟合参数、训练样本键**全部逐位一致**（最大差 0）；标签置换则评分标签改变而观测键/图/历史/重置点/拟合不变。
- 逐折：固定 3-split 仅用 train 拟合；合成 grouped 2-fold 两折拟合统计不同；M1 `cv_folds_batch.csv` 12 个开发折仅做每折重拟合统计/support/交集（**非 M3 CV 执行、无训练**）。
- 旧 M2 1023 的 34 个文件校验和在运行前后均匹配；旧脚本/配置哈希与 M2 协议一致。

## 1. 实现、配置与不变边界

- 新文件：`scripts/p2/strict_isolation.py`（隔离/流式/图/拟合/逐折/扰动/标签 API + CLI）、`scripts/p2/build_strict.py`（本规范运行）、`configs/p2/features_strict.yaml`（新配置，不改旧 features/protocol/experiments）、`tests/p2/test_strict_isolation.py`、`tests/p2/test_refit.py`。
- 复用旧实现：`scripts/p2/build_stream.py` 的 `FeatureStream`/`run_stream`/`replay_windows`/`compute_availability`（只读，未修改）；`scripts/p2/graph.py` 的 `build_window_graph`/`graph_fingerprint`（只读，未修改）。未修改 `raw_observations.py`、`time_precision.py`、旧 M2 代码/结果、docs。
- 原始层：`scripts.p2.raw_observations.load_raw_observations(cfg)` 提供 1,821,190 条观测（含 25 条精确重复，context-only）；旧评分键来自冻结 `results/activity_clock/activity/rows.csv.gz`，按 `(file, record)` 匹配。
- 无标签流：严格保留行只向 `FeatureStream` 传入 `row_id/flow_start_window/avail_window/src/dst/service`（代码编码），不传任何标签列；标签仅用于 `mark_scored` 的样本屏蔽与 y。
- 数据哈希与代码哈希见 `protocol.json` 与 `manifest.json`；旧 M2 1023 未改动（`old_m2_preserved`）。

## 2. 严格隔离规则与排除统计

规则：对每条观测先用 `minute_start` 基线（`compute_availability` 语义）由 `flow_start + duration_us` 计算 `flow_end` 与 `avail_window`，起始 epoch 由 `flow_start_window` 查冻结 `split_manifest.csv` 全网格 epoch；可用 epoch 由 `avail_window` 查同一网格。`strict_keep = obs_valid ∧ avail_window 在会话网格内 ∧ 起始 epoch == 可用 epoch`。不满足者在历史更新、建图/度数、填补、标准化、训练与评分之前排除，且对 context-only 行同样生效。排除原因：`cross_split_online`、`pending_online`、`unavailable_no_availability_split`、`invalid_observation`。

- 全量观测排除 1,155 行；按原因（all）：invalid_observation=0，pending_online=153，unavailable_no_availability_split=0，cross_split_online=1,002。
- canonical 观测按原因：invalid_observation=0，pending_online=153，unavailable_no_availability_split=0，cross_split_online=1,002。
- 冻结评分键按原因：invalid_observation=0，pending_online=0，unavailable_no_availability_split=0，cross_split_online=1,002。

| 起始 split | 可用 split | 全部观测 | canonical | 冻结评分键 |
|---|---|---|---|---|
| train | train | 515,194 | 515,194 | 201,051 |
| train | val | 669 | 669 | 669 |
| val | val | 611,651 | 611,634 | 222,284 |
| val | test | 333 | 333 | 333 |
| test | test | 693,190 | 693,182 | 280,401 |
| test | pending | 153 | 153 | 0 |

起始 split × 可用 split 交叉表（基线 `minute_start`；pending=超出会话网格；unavailable=无可用 epoch）。

评分样本（旧评分键 ∧ canonical ∧ label_valid ∧ ¬label_conflict ∧ ¬context_only ∧ obs_valid ∧ strict_keep）：

| split | 旧评分行 | 严格评分行 | 排除 | 严格评分窗 | 旧评分窗 |
|---|---|---|---|---|---|
| train | 201,720 | 201,051 | 669 | 135 | 135 |
| val | 222,617 | 222,284 | 333 | 43 | 43 |
| test | 280,401 | 280,401 | 0 | 106 | 106 |
| total | 704,738 | 703,736 | 1,002 | - | - |

上下文保留 vs 评分计数：context_kept=1,820,035，scored=703,736，差 1,116,299 = 未评分 canonical 上下文 1,116,274 + context-only 精确重复 25 + 被标签掩码挡下的冻结评分行 0。

逐行排除清单：`strict_exclusions.csv`（1,155 行，含 row_id/session/record/原因/起止窗/split/frozen_scored/scored）；汇总：`strict_exclusions.json`。

## 3. 全量重拟合与修复前后差异

严格拟合范围：temporal 与 flow76 = 严格训练评分行（旧评分键 + 掩码 + strict_keep + 起始 split=train），n=**201,051**；host/service = 135 个冻结 train 评分窗的严格窗口图节点（严格保留上下文流按在线可用时刻可见，含 context-only 重复/无标签行；按起点归属为旧离线图的 201,720 行不再沿用）。旧 online 拟合 n=**201,720**，旧 host/service 节点 n=27,097/31,733 仅作历史参照。

| 组.统计 | 旧 n | 严格 n | max |Δ| | max 相对差（安全） | 最大差列 |
|---|---|---|---|---|---|
| temporal.mean | 201,720 | 201,051 | 0.15802 | 0.011696 | ss_last_gap |
| temporal.scale | 201,720 | 201,051 | 0.11784 | 0.014721 | ss_last_gap |
| temporal.median_log1p | 201,720 | 201,051 | 0.079249 | 0.018706 | ds_prev15_count |
| flow76.median | 201,720 | 201,051 | 158.5 | 0.030336 | Flow IAT Mean |
| flow76.mean | 201,720 | 201,051 | 2.8407e+05 | 0.087884 | Flow Duration |
| flow76.scale | 201,720 | 201,051 | 3.6363e+05 | 0.044941 | Bwd IAT Total |
| host.mean | 27,097 | 27,418 | 0.13069 | 0.010865 | degree |
| host.scale | 27,097 | 27,418 | 1.9545 | 0.015605 | degree |
| host.median | 27,097 | 27,418 | 0 | 0 | log1p_degree |
| service.mean | 31,733 | 31,733 | 0.0021544 | 0.00086918 | log1p_port |
| service.scale | 31,733 | 31,733 | 0.0083149 | 0.0050746 | log1p_port |
| service.median | 31,733 | 31,733 | 1.9073e-05 | 1.7622e-06 | log1p_port |
| temporal_old_preprocess_reference.mean | 201,720 | 201,051 | 5.2989 | 0.58006 | sd_last_gap |
| temporal_old_preprocess_reference.scale | 201,720 | 201,051 | 3.8299 | 0.32301 | sd_last_gap |

说明：temporal mean/scale/median_log1p 位于 log1p 拟合空间；flow76 median 为原始 flow 空间（均值/尺度在填补后空间）；host/service 为原始节点特征空间。相对差仅在 |旧值|>1e-6 的列上计算（其余不可靠，未报告为 0）。

- flow76 缺失（严格评分行，非有限值均视为缺失）：train=312（NaN 55 / +inf 257；旧 train 期望 312），val=1474，test=120；按列差异见 `fit_before_after.json`。全 NaN 回退列：严格 []；旧 []。
- 旧参照重算校验：temporal vs M2 online max |Δ| 0；flow76（旧 preprocess 用 float64 原始 CSV 值拟合，原始层 x76 为 float32）重算 vs 存档 max 相对差 3.77e-08（max |Δ| 8.452e-05/0.01528，属 float32 舍入，存档旧值作为 before 权威值）；host mean/scale max |Δ| 8.29e-09；service mean/scale max |Δ| 6.63e-09；n 校验 temporal 201,720/201,720、host 27,097/27,097、service 31,733/31,733。
- 旧 preprocess temporal（仅历史参照）vs 严格 temporal：mean/scale max |Δ| = 5.299 / 3.83。

完整逐列 before/after 见 `fit_before_after.csv`；数组见 `fit_stats.npz`；拟合范围与范围摘要见 `fit_before_after.json` / `manifest.json.fit_scope`。

严格历史 vs M2 非严格 online（同严格保留行、原始 23 维，exact float 比较）：
| 范围 | n 行 | 任一列变化行 | 行变化率 | 最大列绝对差 | 最大列变化率 |
|---|---|---|---|---|---|
| strict_train_rows | 201,051 | 0 | 0.00% | 0 | 0.00% |
| strict_scored_rows | 703,736 | 186,146 | 26.45% | 135 | 25.48% |

逐列变化率见 `history_change_summary.json`。这是协议/上下文/可用性变化，不是模型增益。

## 4. 扰动与标签不变性回归

- 扰动定义：x -> 1.5*x + 7.25 for finite non-timing flow76 values; src/dst roles swapped with p_/q_ prefix; port+1000 if >=0; proto 17<->6; labels rotate +1 class (valid rows only)。仅改非训练上下文行（验证/测试保留行、全部排除行、验证/测试上下文行），共 1,305,996 行；训练上下文行 515,194 行不动；时序字段（时间戳/时长/起止窗/split）不变，故隔离与可用性判定保持基线。
- 训练不变：指纹不一致 0 项；拟合参数最大差 0；训练特征矩阵最大差 0；边/度数/上下文键不一致 0。训练图 135 个窗口逐字段不一致均为 0。
- 非训练生效：val/test 保留行 x76 改变 1304841 行、评分标签改变 1304830 行、历史特征改变 939118 行（最大差 2.413e+05）；辅助图 149/149 个窗口指纹改变；排除行 x76 改变 1,155 行且其流特征全为 NaN。
- 结论：passed=True（9/9 条断言）。明细 `perturbation_check.json`。

- 标签置换（原始层 5 类循环 +1；raw_label/label7 同步重写；无效/范围外行不变）：改变 1,821,179 行标签；label_valid/conflict/status 改变 0；scorable 屏蔽不变。
- 观测键/历史特征/重置元数据/训练+辅助图指纹/拟合参数/评分样本键全部相同（历史最大差 0；样本键哈希相同 True）；评分标签改变 703,736 行，分布 {'Normal': 347242, 'Scan': 36269, 'DoS/DDoS': 304275, 'BruteForce': 13833, 'WebAttack': 2117} → {'Normal': 2117, 'Scan': 347242, 'DoS/DDoS': 36269, 'BruteForce': 304275, 'WebAttack': 13833}；y_fit 哈希改变。
- 结论：passed=True（8/8 条断言）。明细 `label_invariance_strict.json`。

## 5. 逐折隔离与重拟合（每折统计，不训练）

Per-fold refit only: given a session/window->fold assignment, each fold is an isolated epoch; cross-fold and pending flows are excluded BEFORE stream/graph/fit; history resets at fold boundaries; temporal/flow76/host/service statistics are recomputed from the held-out fold's train partition only. NO model training and NO M3 CV execution.

### 5.1 固定 3-split

仅用 train 拟合：fit_rows=201,051，fit_windows=135，aux（val/test 图指纹）窗口=149；val/test 行 222,284/280,401 未进入任何拟合。

### 5.2 合成 grouped 2-fold 演示（无训练）

| heldout | train folds | fit 行 | fit 窗 | val 行 | val 窗 | val 类别 support | host 交集 | service 交集 |
|---|---|---|---|---|---|---|---|---|
| fold_a | fold_b | 441,738 | 144 | 260,693 | 140 | {'Normal': 180066, 'Scan': 349, 'DoS/DDoS': 71220, 'BruteForce': 7936, 'WebAttack': 1122} | 2606/5377 | 13924/22353 |
| fold_b | fold_a | 260,693 | 140 | 441,738 | 144 | {'Normal': 167280, 'Scan': 35920, 'DoS/DDoS': 231646, 'BruteForce': 5897, 'WebAttack': 995} | 2606/5155 | 13924/26144 |

两折拟合统计差异（fold_a 对 fold_b，max |Δ|）：temporal.mean=2.778；temporal.scale=2.996；flow76.mean=1.818e+07；flow76.scale=2.206e+07；host.mean=20.53；host.scale=311.6；service.mean=0.2141；service.scale=0.305。

说明：fold_a 的训练分区为 fold_b（含 val/test 时段），fold_b 的训练分区为 fold_a，恰好等于冻结 train 评分窗，故 fold_b 的严格拟合与全局 train 拟合逐位一致（一致性校验）；两折统计仍明显不同。

### 5.3 M1 cv_folds_batch 开发折（无训练）

| fold | heldout 类 | val 窗（实际/表） | val 行（严格/表） | 严格缺失类 | fit 行 | train folds | host 交集 | service 交集 |
|---|---|---|---|---|---|---|---|---|
| fold_cb01 | BruteForce | 62/62 | 90,977/91,006 | Scan,DoS/DDoS,WebAttack | 613,215 | fold_cb02,fold_cb03… | 1987/3129 | 7367/8805 |
| fold_cb02 | BruteForce | 63/63 | 73,215/73,215 | Scan,DoS/DDoS,WebAttack | 630,977 | fold_cb01,fold_cb03… | 1771/2718 | 7632/9657 |
| fold_cb03 | DoS/DDoS | 41/41 | 58,838/58,951 | Scan,BruteForce,WebAttack | 645,354 | fold_cb01,fold_cb02… | 1533/2275 | 5191/6465 |
| fold_cb04 | DoS/DDoS | 24/24 | 191,318/191,318 | Scan,BruteForce,WebAttack | 512,874 | fold_cb01,fold_cb02… | 1006/1404 | 5373/6459 |
| fold_cb05 | WebAttack | 38/38 | 43,331/43,370 | Scan,DoS/DDoS,BruteForce | 660,861 | fold_cb01,fold_cb02… | 1380/2086 | 4966/6130 |
| fold_cb06 | WebAttack | 20/20 | 14,751/14,751 | Scan,DoS/DDoS,BruteForce | 689,441 | fold_cb01,fold_cb02… | 630/883 | 2317/2630 |
| fold_cb07 | Scan | 5/5 | 4,857/4,896 | DoS/DDoS,BruteForce,WebAttack | 699,335 | fold_cb01,fold_cb02… | 316/388 | 551/632 |
| fold_cb08 | Scan | 2/2 | 1,947/1,977 | DoS/DDoS,BruteForce,WebAttack | 702,245 | fold_cb01,fold_cb02… | 249/313 | 240/367 |
| fold_cb09 | Scan | 3/3 | 17,376/17,407 | DoS/DDoS,BruteForce,WebAttack | 686,816 | fold_cb01,fold_cb02… | 276/320 | 1281/1321 |
| fold_cb10 | Scan | 3/3 | 15,147/15,412 | DoS/DDoS,BruteForce,WebAttack | 689,045 | fold_cb01,fold_cb02… | 290/368 | 1545/1692 |
| fold_cb11 | Scan | 2/2 | 12,320/12,320 | DoS/DDoS,BruteForce,WebAttack | 691,872 | fold_cb01,fold_cb02… | 238/322 | 1440/1570 |
| fold_cb12 | DoS/DDoS | 21/21 | 180,115/180,115 | Scan,BruteForce,WebAttack | 524,077 | fold_cb01,fold_cb02… | 667/878 | 11084/21222 |

- 每折 fit 行（严格 train 分区）：min=512,874，max=702,245，不同值 12 个；temporal mean 折间最大差 4.0811。
- 每折 fit 范围（fit_epochs/窗口/sessions/n）与统计数组见 `fold_isolation.json`、`fold_fit_stats.npz`。严格隔离按折 epoch 重置历史并排除跨折/未完成流，因此每折 train 分区与 val support 是严格口径；M1 表中的 val 行数为旧口径，差值为跨折排除。
- 交集：折为同一会话内的时间块，session/host/service 必然有重叠（见上表 host/service 交集）；评分流键与评分窗交集为 0（逐折断言）。缺失类按 support=0 记为 NA/缺失，不填 0/1；严格排除可能使某折缺失类多于 M1 表。
- **这不是 M3 CV 执行**：未训练模型、未产生预测或指标；仅重拟合统计与支持数。

## 6. 检查表

| id | 类别 | 结果 | 检查 | 期望 | 实际 |
|---|---|---|---|---|---|
| raw_availability | raw | PASS | raw flow_end/avail_window equals recomputed minute_start compute_availability | {"avail_mismatch": 0, "flow_end_mismatch": 0} | {"avail_mismatch": 0, "flow_end_mismatch": 0} |
| frozen_scoring_crosscheck | raw | PASS | old rows.csv.gz scoring keys agree with raw['frozen_scoring'] | {"only_old": 0, "only_raw": 0, "split_mismatch": 0, "window_mismatch": 0, "y_mismatch": 0} | {"only_old": 0, "only_raw": 0, "split_mismatch": 0, "window_mismatch": 0, "y_mismatch": 0} |
| grid_full | grid | PASS | full-grid window count | 1481 | 1481 |
| grid_split_windows | grid | PASS | frozen scored windows train/val/test | {"train": 135, "val": 43, "test": 106} | {"train": 135, "val": 43, "test": 106} |
| grid_matches_m2_epochs | grid | PASS | grid session clocks and split epochs equal M2 split_epochs.csv | {"rows": 1481, "only_grid": 0, "only_m2": 0, "split_mismatch": 0, "scored_mismatch": 0} | {"rows": 1481, "only_grid": 0, "only_m2": 0, "split_mismatch": 0, "scored_mismatch": 0} |
| observations_total | raw | PASS | observation count (incl. exact duplicates) | 1821190 | 1821190 |
| canonical_total | raw | PASS | canonical observations | 1821165 | 1821165 |
| exact_duplicate_extras | raw | PASS | exact-duplicate context-only extras | 25 | 25 |
| old_scored_total | raw | PASS | frozen old scored keys matched | 704738 | 704738 |
| old_scored_by_split | raw | PASS | old scored rows by frozen split | {"train": 201720, "val": 222617, "test": 280401} | {"train": 201720, "val": 222617, "test": 280401} |
| frozen_key_audit | raw | PASS | frozen keys fully matched, canonical, label-valid, no-conflict, obs-valid | {"unmatched_frozen": 0, "window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "frozen_not_scorable_ma… | {"unmatched_frozen": 0, "window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "frozen_not_scorable_ma… |
| scored_masks_matched | raw | PASS | all 704,738 frozen scored rows pass canonical/label_valid/no-conflict/context_only/obs_valid | 704738 | 704738 |
| canonical_cross_split_all | isolation | PASS | canonical observations with start split != availability split (all rows) | 1002 | 1002 |
| canonical_pending_all | isolation | PASS | canonical observations pending beyond session grid | 153 | 153 |
| scored_cross_split | isolation | PASS | frozen scored rows excluded as cross-split-online | 1002 | 1002 |
| scored_pending | isolation | PASS | frozen scored rows excluded as pending/unavailable | 0 | 0 |
| scored_cross_crosstab | isolation | PASS | scored cross-split crosstab train->val / val->test (and only these) | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} |
| canonical_cross_crosstab | isolation | PASS | canonical cross-split crosstab train->val / val->test (and only these) | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} |
| scored_strict_by_split | sample | PASS | scored sample after strict isolation, by split | {"train": 201051, "val": 222284, "test": 280401} | {"train": 201051, "val": 222284, "test": 280401} |
| scored_strict_total | sample | PASS | scored sample total after strict isolation | 703736 | 703736 |
| scored_strict_windows | sample | PASS | scored windows per split after strict isolation | {"train": 135, "val": 43, "test": 106} | {"train": 135, "val": 43, "test": 106} |
| old_minus_strict | sample | PASS | old scored minus strict scored equals excluded scored rows | {"old_total": 704738, "strict_total": 703736, "excluded": 1002} | {"old_total": 704738, "strict_total": 703736, "excluded": 1002} |
| excluded_scored_total | sample | PASS | scored rows excluded by strict isolation | 1002 | 1002 |
| context_kept_total | isolation | PASS | all strict-kept context rows (scored + unscored canonical + context-only dups + out-of-scope) | 1820035 | 1820035 |
| context_kept_by_split | context | PASS | strict-kept context rows by start split (all obs incl. dups) | null | {"train": 515194, "val": 611651, "test": 693190} |
| context_feature_finiteness | isolation | PASS | strict-kept rows have finite history features; excluded rows carry NaN (never enter stream) | {"kept_all_finite": true, "excluded_all_nan": true} | {"kept_all_finite": true, "excluded_all_nan": true} |
| context_vs_scored_delta | context | PASS | context_kept - scored explained by unscored canonical context + context-only dups | {"context_kept": 1820035, "scored": 703736, "delta": 1116299} | {"context_kept": 1820035, "scored": 703736, "delta": 1116299, "recomputed": 1116299, "context_only_duplicat… |
| context_dups_kept | context | PASS | context-only exact duplicates kept in stream (not scored) | 25 | 25 |
| fit_n_temporal | fit | PASS | temporal fit rows = strict train scored rows | 201051 | 201051 |
| fit_n_flow76 | fit | PASS | flow76 fit rows = strict train scored rows | 201051 | 201051 |
| fit_n_old_online_ref | fit | PASS | old online reference fit rows recomputed | 201720 | 201720 |
| fit_n_old_host_ref | fit | PASS | old host node reference rows recomputed | 27097 | 27097 |
| fit_n_old_service_ref | fit | PASS | old service node reference rows recomputed | 31733 | 31733 |
| old_refs_match_stored | fit | PASS | recomputed old reference stats match stored fit_stats/preprocess_stats (flow76 from float32 x76 within float32 rounding, max rel <= 1e-6) | {"temporal_max_abs": 0.0, "flow_max_rel_safe": 0.0, "host_max_abs": 0.0, "service_max_abs": 0.0, "flow_fall… | {"temporal_max_abs": 0.0, "flow_max_rel_safe": 3.7657e-08, "flow_median_max_abs_float32": 8.5e-05, "flow_me… |
| fit_rows_train_only | fit | PASS | fit rows are exactly scored & strict_keep & start split train; zero val/test rows | {"fit_rows": 201051, "val_in_fit": 0, "test_in_fit": 0, "fit_rows_intersect_valtest": 0} | {"fit_rows": 201051, "val_in_fit": 0, "test_in_fit": 0, "fit_rows_intersect_valtest": 0} |
| host_service_fit_scope | fit | PASS | host/service refit from 135 strict train-window graphs (strict-kept context visible online); node rows = graph sums | {"fit_windows": 135, "host_n": 27418, "service_n": 31733, "graph_flows": 202318} | {"fit_windows": 135, "host_n": 27418, "service_n": 31733, "graph_flows": 202318} |
| temporal_scale_positive | fit | PASS | temporal scale has no zero values after zero-scale guard | 0 | 0 |
| temporal_clip | fit | PASS | standardized strict train temporal features clipped to +-20 (max abs <= 20) | {"max_abs_le_20": true, "max_abs": 5.797940731048584} | {"max_abs_le_20": true, "max_abs": 5.797940731048584, "n_clipped_values": 0} |
| flow76_fit_finite | fit | PASS | flow76 strict transform is finite on fit rows; missing values imputed with strict train median | {"train_finite": true, "missing_total": 312, "missing_records": true} | {"train_finite": true, "missing_total": 312, "missing_records": true} |
| fit_differs_from_old | fit | PASS | strict fitted means are not copies of old fit stats (all 4 groups differ) | true | {"temporal": true, "flow76": true, "host": true, "service": true} |
| temporal_median_is_log1p | fit | PASS | temporal median reported in log1p fit space (recomputed) | true | true |
| stream_input_label_free | isolation | PASS | FeatureStream receives only row_id/windows/src/dst/service (no label columns) | {"input_has_label_column": false, "columns": ["row_id", "flow_start_window", "avail_window", "src", "dst", … | {"input_has_label_column": false, "columns": ["row_id", "flow_start_window", "avail_window", "src", "dst", … |
| batch_vs_streaming_replay | stream | PASS | strict batch run_stream equals streaming replay_windows on session FriDDoS | {"integer_mismatch": 0, "nan_pattern_mismatch": 0, "max_abs_diff_le_1e-6": true} | {"integer_mismatch": 0, "nan_pattern_mismatch": 0, "max_abs_diff_le_1e-6": true, "n_rows": 225745, "session… |
| perturb_training_fingerprints_equal | perturbation | PASS | training_fingerprints_equal | true | true |
| perturb_training_fitted_params_equal | perturbation | PASS | training_fitted_params_equal | true | true |
| perturb_training_feature_matrix_equal | perturbation | PASS | training_feature_matrix_equal | true | true |
| perturb_training_edges_degree_context_keys_equal | perturbation | PASS | training_edges_degree_context_keys_equal | true | true |
| perturb_training_sample_keys_equal | perturbation | PASS | training_sample_keys_equal | true | true |
| perturb_isolation_decisions_identical | perturbation | PASS | isolation_decisions_identical | true | true |
| perturb_perturbation_applied_to_val_test_excluded | perturbation | PASS | perturbation_applied_to_val_test_excluded | true | true |
| perturb_val_test_graphs_changed | perturbation | PASS | val_test_graphs_changed | true | true |
| perturb_excluded_rows_never_enter_stream | perturbation | PASS | excluded_rows_never_enter_stream | true | true |
| perturb_val_test_effect | perturbation | PASS | val/test/excluded rows actually perturbed (x76, labels, endpoints; aux graphs differ) | true | {"val_test_x76_rows_changed": 1304841, "val_test_label_rows_changed": 1304830, "excluded_x76_rows_changed":… |
| label_observation_keys_unchanged | label | PASS | observation_keys_unchanged | true | true |
| label_history_features_unchanged | label | PASS | history_features_unchanged | true | true |
| label_reset_metadata_unchanged | label | PASS | reset_metadata_unchanged | true | true |
| label_graph_fingerprints_unchanged_fit_and_aux | label | PASS | graph_fingerprints_unchanged_fit_and_aux | true | true |
| label_fitted_params_unchanged | label | PASS | fitted_params_unchanged | true | true |
| label_scored_sample_keys_unchanged | label | PASS | scored_sample_keys_unchanged | true | true |
| label_raw_layer_label_validity_conflict_unchanged | label | PASS | raw_layer_label_validity_conflict_unchanged | true | true |
| label_scoring_labels_changed | label | PASS | scoring_labels_changed | true | true |
| fold2_distinct_fit_stats | fold | PASS | distinct_fit_stats | true | true |
| fold2_fold_a_fit_partition_is_fold_b | fold | PASS | fold_a_fit_partition_is_fold_b | true | true |
| fold2_val_supports_consistent | fold | PASS | val_supports_consistent | true | true |
| fold2_scored_keys_disjoint | fold | PASS | scored_keys_disjoint | true | true |
| fold2_fit_windows_are_other_fold_only | fold | PASS | fit_windows_are_other_fold_only | true | true |
| fold2_cross_fold_flows_excluded_before_stream | fold | PASS | cross_fold_flows_excluded_before_stream | true | true |
| fold2_pending_flows_excluded_all_context | fold | PASS | pending_flows_excluded_all_context | true | true |
| fold_m1_n_folds_12 | fold | PASS | n_folds_12 | true | true |
| fold_m1_all_284_scored_windows_assigned | fold | PASS | all_284_scored_windows_assigned | true | true |
| fold_m1_val_windows_match_table | fold | PASS | val_windows_match_table | true | true |
| fold_m1_val_rows_plus_excluded_equal_table_flows | fold | PASS | val_rows_plus_excluded_equal_table_flows | true | true |
| fold_m1_val_supports_consistent | fold | PASS | val_supports_consistent | true | true |
| fold_m1_scored_flow_keys_disjoint | fold | PASS | scored_flow_keys_disjoint | true | true |
| fold_m1_fit_partitions_exclude_heldout_fold | fold | PASS | fit_partitions_exclude_heldout_fold | true | true |
| fold_m1_fit_rows_recomputed_per_fold | fold | PASS | fit_rows_recomputed_per_fold | true | true |
| fold_m1_missing_classes_reported | fold | PASS | missing_classes_reported | true | true |
| fold_m1_cross_fold_flows_excluded_before_stream | fold | PASS | cross_fold_flows_excluded_before_stream | true | true |
| fold_m1_pending_flows_excluded_all_context | fold | PASS | pending_flows_excluded_all_context | true | true |
| fold_m1_status | fold | PASS | M1 cv_folds_batch per-fold refit (no training) run for 12 folds | run_no_training | run_no_training |
| tests_pass | tests | PASS | tests/p2/test_strict_isolation.py + test_refit.py pass | {"exit_code": 0, "tests": 17} | {"exit_code": 0, "tests": 17} |
| old_m2_untouched | preserve | PASS | old M2 1023 checksums verified before and after (34 files) | {"start_all_ok": true, "end_all_ok": true, "files_checked": 34} | {"start_all_ok": true, "end_all_ok": true, "files_checked": 34} |
| old_code_untouched | preserve | PASS | old M2 code/configs/tests unchanged vs M2 protocol hashes | {"scripts/p2/build_stream.py": true, "scripts/p2/graph.py": true, "configs/p2/features.yaml": true, "docs/P… | {"scripts/p2/build_stream.py": true, "scripts/p2/graph.py": true, "configs/p2/features.yaml": true, "docs/P… |
| no_git_commit | preserve | PASS | HEAD unchanged (no git commit made) | 9f877fef4a39b259485d3ffc67479cfde6d7f1b5 | 9f877fef4a39b259485d3ffc67479cfde6d7f1b5 |
| guide_hash | protocol | PASS | guide sha256 and 187 lines | {"sha256": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9", "lines": 187} | {"sha256": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9", "lines": 187} |
| no_training | protocol | PASS | no model training / no optimizer / no checkpoint in this run | {"training_runs": 0, "models_loaded": 0} | {"training_runs": 0, "models_loaded": 0} |
| feature_version | protocol | PASS | new strict feature version | p2_history_fullgrid_strict_v1 | p2_history_fullgrid_strict_v1 |
| time_assumption_echo | protocol | PASS | time_assumption baseline echoed with offset 0 | {"time_assumption": "minute_start", "time_offset_us": 0} | {"time_assumption": "minute_start", "time_offset_us": 0} |

完整字段（含 note）见 `check_table.csv`；机器可读汇总见 `isolation_assertions.json`。

## 7. 复现与产物

```bash
# 1) 单元测试（严格隔离 + 重拟合 + 每折 + 扰动/标签）
.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit -v
# 2) 规范运行（新 run_id，拒绝覆盖）
.venv/bin/python -B scripts/p2/build_strict.py --run-id <NEW_RUN_ID> --config configs/p2/features_strict.yaml
# 或: bash results/p2/m2_strict_<run_id>/reproduce.sh <NEW_RUN_ID>
# 3) 逐时间假设敏感性（p2-time 使用；仅写自己的 out 目录）
.venv/bin/python -B scripts/p2/strict_isolation.py --config configs/p2/features_strict.yaml --time-assumption minute_mid --out-dir results/p2/time_precision_<id>/strict_minute_mid --write-features
```

产物：`report.md`、`manifest.json`、`checksums.txt`、`protocol.json`、`strict_exclusions.csv/json`、`crosstab_start_avail.csv`、`sample_counts.json`、`fit_before_after.json/csv`、`fit_stats.npz`、`fold_isolation.json`、`fold_fit_stats.npz`、`perturbation_check.json`、`label_invariance_strict.json`、`history_change_summary.json`、`isolation_assertions.json`、`check_table.csv`、`strict_scored_keys.csv.gz`、`strict_split_epochs.csv`、`strict_stream_meta.csv`、`graph_fingerprints.csv`、`test_output.txt`、`reproduce.sh`。

## 8. 局限与未做

- 未训练任何模型；M3/M4/M5/M6 未运行，本报告不含新模型性能指标。
- 严格隔离仅处理起始/可用 epoch 跨界的在线流与未完成/不可用流；M1 已报告的其他跨集合重叠（会话/主机/服务/批次）未在此消除。
- 逐折 M1 折为同一会话内的时间块，session/host/service 重叠是设计属性；每折缺失类记为 NA/缺失；逐折统计不是 CV 模型结果。
- before 参照为旧协议重算（只读对照），不是严格拟合输入；严格拟合未复用旧 fit_stats/preprocess_stats。
- 分钟起点假设敏感性（minute_mid/minute_end）由 p2-time 用本模块 `analyze_strict(time_assumption=...)` 单独运行；本规范运行只覆盖 minute_start。原始秒级时间未知，公开集不能声称真实秒级可用。
- 旧 M2 1023 的 34 个文件与旧脚本/配置未改动，校验和运行前后均通过。

