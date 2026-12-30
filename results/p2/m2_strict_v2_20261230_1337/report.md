# P2 严格 v2：评分流—目标窗图覆盖报告｜m2_strict_v2_20261230_1337

生成时间：2026-12-30T13:45:09+08:00（Asia/Shanghai）  
指南：[docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md](../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)，187 行，SHA-256 `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`  
对应审计：[docs/111-P2严格隔离复核与评分图覆盖审计.md](../docs/111-P2严格隔离复核与评分图覆盖审计.md)、[docs/110-P2遗留问题修复与独立复核材料.md](../docs/110-P2遗留问题修复与独立复核材料.md)  
协议：`results/p2/m2_strict_v2_20261230_1337/protocol.json`（工作前写入）；配置：`configs/p2/features_strict_v2.yaml`（`p2_history_fullgrid_strict_v2`）  
范围：docs/111 评分流可用窗与图清单对齐（严格 v2）。**无模型训练（M3/M4/M5/M6 未运行）、无权重/阈值修改、无 v1（1127/1135）代码/配置/结果改动、无旧 M2/M1/P0/P1 文件覆盖、无 git commit。**

## 0. 结论摘要

- 检查：**155/155 通过**（`check_table.csv` / `isolation_assertions.json`）；测试：聚焦 `31` 项 + 全量 discover `163` 项，均 exit 0。
- 旧开始窗标记（135/43/106 旧评分窗）与监督目标标记（最终评分键的 (session, avail_window, split)）拆分；v2 目标窗 **train 144 / val 49 / test 110**（+9/+6/+4，共 19 个新增窗），全部由评分键 computed 派生，不硬编码选窗。
- 旧 v1 覆盖缺口 **19,348** 条评分流 / **19** 个可用窗（train 517 / val 18,399 / test 432；train Normal 513+Scan 4；val Normal 1,284+DoS/DDoS 17,115；test Normal 432）在 v2 全部解决：**无目标窗图缺失评分流 = 0**。
- 每个目标窗图包含该 avail_window 的**全部严格可见流**（838,485 个图节点 = 受监督 703,736 + 上下文 134,749；含 context-only 重复 6 个）。仅监督掩码内节点计损失/指标；无标签/重复/未评分上下文只作上下文节点。
- 从实际模型输入图导出受监督节点 **703,736** 个，与严格评分键双向差集：missing=0、extra=0、duplicate=0、cross-partition=0、avail_window/split/y 不匹配均为 0；逐类/逐分区 supports 与 v1 严格评分完全一致。
- 时延完成的评分流不回移、不删除：167,724 条 avail_window≠start_window 的评分流全部在各自 avail_window 目标图中受监督（其中 19,348 条落入旧未评分窗）。
- 拟合：temporal 23 与 flow76 的 fit 行、特征哈希、均值/尺度/中位数与 v1 **逐位一致**（n=201,051）；仅 host/service 在训练目标窗图上重拟合：host 节点 27,418 → **28,679**，service 31,733 → **35,345**。
- 扰动与标签置换在 v2 目标窗图上重跑：训练目标窗集合/图/特征/拟合/受监督训练节点不变；验证测试与排除行改变确实生效；标签置换仅改变标签。逐折（固定 3-split、grouped 2-fold、M1 12 折、M3 候选 2 折）全部用同一目标窗生成器重拟合。
- v1 1127/1135 各 23 项校验和、旧 M2 34 项校验和、v1 代码/配置哈希在运行前后均匹配；v1 未被覆盖。

## 1. 实现与不变边界

- 新增：`scripts/p2/strict_v2.py`（目标窗生成器 `derive_target_windows`、`strict_fit_v2`、`analyze_strict_v2`、`run_fold_refit_v2`、`m3_2fold_table`、`build_target_graph_payload`、CLI）、`scripts/p2/build_strict_v2.py`（本规范运行）、`configs/p2/features_strict_v2.yaml`、`tests/p2/test_strict_v2.py`（14 项）。
- 只读复用 v1：`scripts/p2/strict_isolation.py` 的隔离/流式/评分掩码/哈希/图记录/扰动/标签/折表函数与 `build_strict.py` 的 helper；`scripts/p2/build_stream.py` 的 `FeatureStream`/`run_stream`/`compute_availability`；`scripts/p2/graph.py` 的建图/指纹；`scripts/p2/raw_observations.py`。**v1 文件均未修改**（哈希与 v1 协议一致）。
- 目标窗生成器唯一来源：`derive_target_windows(obs_scored, scored_mask, grid_df)` —— 固定 3-split 的 fit/aux、逐折 fit/aux、时间敏感性全部调用它；`epoch` 由评分行起始 split (= 可用 split) 给出并与网格 epoch 校验。
- 旧 `grid.scored`（旧开始窗标记）仅保留用于审计/v1 对照与缺口统计；监督/图清单不再由它选择。

## 2. 覆盖缺口与目标窗（docs/111 第 2、5 节）

| 分区 | v1 旧开始窗图数 | v2 目标窗数 | 新增窗 | v1 缺口评分流 | 缺口窗 | v2 缺失评分流 |
|---|---:|---:|---:|---:|---:|---:|
| train | 135 | 144 | 9 | 517 | 9 | 0 |
| val | 43 | 49 | 6 | 18,399 | 6 | 0 |
| test | 106 | 110 | 4 | 432 | 4 | 0 |
| total | 284 | 303 | 19 | 19,348 | 19 | 0 |

v1 缺口按分区/类别：train: {'Normal': 513, 'Scan': 4}；val: {'Normal': 1284, 'DoS/DDoS': 17115}；test: {'Normal': 432}。v1 窗口 284 ⊂ v2 目标窗 303（old_start_windows_not_target=[]）。

三起点目标窗（同一 `derive_target_windows` 生成器，由数据计算后断言；仅做覆盖/评分计数，完整敏感性由 p2-time 运行）：

| 假设 | 偏移 | 严格评分 train/val/test | 目标窗 train/val/test | 目标窗合计 | 旧开始窗缺失流（v1 口径） |
|---|---:|---|---|---:|---:|
| minute_start | +0us | 201,051 / 222,284 / 280,401 | 144 / 49 / 110 | 303 | 19,348 |
| minute_mid | +30000000us | 200,815 / 222,088 / 280,401 | 150 / 53 / 114 | 317 | 20,973 |
| minute_end | +59999999us | 193,808 / 216,627 / 280,401 | 150 / 52 / 113 | 315 | 66,002 |

`minute_start` 为规范基线；`minute_mid`/`minute_end` 目标窗计数 150/53/114、150/52/113 与 docs/111 一致（不硬编码：由同一生成器按各假设的 scored mask 计算）。`minute_end` 下有 2 个旧评分窗不再是目标窗（旧评分窗内无评分流完成），允许只构建必要目标窗图；未构建额外纯上下文图。

## 3. 目标窗图内容与监督对齐（docs/111 第 2、4 节）

- 目标窗图节点=838,485；受监督节点=703,736；上下文节点=134,749（未评分 canonical 134,749、context-only 重复 6、标签无效 0、冲突 0）。每个目标窗图包含该窗全部严格可见流；仅监督掩码节点计损失/指标/分母。
- 评分键 703,736；从实际 fit+aux 目标窗图导出的受监督节点 703,736；双向差：missing=0、extra_candidates=0、extra_supervised=0、duplicate=0、cross_partition=0、avail_window_mismatch=0、split_mismatch=0、y_mismatch=0。
- 逐类/逐分区 supports 与严格评分键一致：True；逐分区行数一致：True；v1 评分键集合与 v2 评分键集合相同：True。
- 时延流：167,724 条评分流 avail_window≠flow_start_window；19,348 条落入旧未评分窗（即 v1 缺口）；全部在 avail_window 目标窗图中受监督，回移数 = 0，删除数 = 0。
- 受监督节点清单（含 file, record, session, avail_window, split, y 及 node_index/window_key/graph_fingerprint/target_order）导出为 `supervised_nodes.csv.gz` 与 M3 预测键清单 `prediction_key_manifest.csv.gz`（703,736 行，唯一键 703,736）。

## 4. 重拟合：v1 → v2（temporal/flow 保持，host/service 按目标窗图重算）

temporal 23 / flow76 fit 行仍为严格 train 评分行 **201,051**；二者与 v1 逐数组逐哈希相等（见 `temporal_flow_v1_equality.json`）。host/service 在训练目标窗图（144 个 train 目标窗，含全部严格可见上下文流）上重拟合：

| 统计 | v1 n | v2 n | v2−v1 n | max |Δ| | max 相对差（安全） | 最大差列 |
|---|---:|---:|---:|---:|---:|---|
| host.mean | 27,418 | 28,679 | +1,261 | 5.4 | 0.36 | degree |
| host.scale | 27,418 | 28,679 | +1,261 | 3.6e+02 | 2.9 | degree |
| host.median | 27,418 | 28,679 | +1,261 | 0 | 0 | log1p_degree |
| service.mean | 31,733 | 35,345 | +3,612 | 0.15 | 0.17 | log1p_degree |
| service.scale | 31,733 | 35,345 | +3,612 | 0.24 | 0.34 | log1p_degree |
| service.median | 31,733 | 35,345 | +3,612 | 0.0052 | 0.00048 | log1p_port |

v1 host/service n = 27,418 / 31,733（旧开始窗图，历史参照）→ v2 = 28,679 / 35,345（144 训练目标窗图，含 19,348 缺口流与上下文）。详细逐列见 `host_service_v1_vs_v2.json`；`fit_before_after.json/csv` 保留对旧 M2 的历史对照；`fit_stats_v2.npz` 保存 v1/v2 数组。

## 5. 扰动与标签不变性（v2 目标窗流水线）

- 非训练行扰动（1,305,996 行）：训练目标窗集合、135→144 训练目标窗图、训练上下文/边/度数、temporal/flow 特征矩阵、host/service 拟合参数、受监督训练节点键与标签**逐位一致（最大差 0）**；aux（验证/测试）目标窗图 159/159 指纹改变，val/test 评分标签/特征改变确实生效。passed=True（10/10）。明细 `perturbation_check.json`。
- 标签置换（1,821,179 行标签改变）：观测键、历史、重置元数据、目标窗集合、训练+辅助目标窗图指纹、拟合参数、受监督节点键集合均不变；受监督节点标签 703,736 行改变，y_fit 哈希改变，supports 仍与重算期望一致。passed=True（10/10）。明细 `label_invariance_strict.json`。

## 6. 逐折 v2（每折同一目标窗生成器；仅统计，不训练）

Per-fold v2 refit: fold assignment -> isolated epochs; cross-fold and pending flows excluded BEFORE stream/graph/fit; scored mask -> derive_target_windows per fold -> fit/aux target-window graphs (all context nodes) -> temporal/flow76/host/service statistics; the same derive_target_windows generator is used for every fold scheme. NO model training and NO M3 CV execution.

### 6.1 固定 3-split
fit 仅 train：fit_rows=201,051；训练目标窗 144（v1 旧窗 135）；aux 目标窗 159（val 49 + test 110 = 159）；val/test 行 222,284/280,401 未进入拟合。

### 6.2 grouped 2-fold 与 M1 12 折
| scheme | heldout | train folds | fit 行 | 目标窗 fit/aux | val 行 | val 目标窗 | 严格缺失类 | sup missing/extra/dup |
|---|---|---|---|---|---|---|---|---|
| grouped_2fold | fold_a | fold_b | 441,738 | 162/144 | 260,693 | 144 | - | 0/0/0 |
| grouped_2fold | fold_b | fold_a | 260,693 | 144/162 | 441,738 | 162 | - | 0/0/0 |
| m1_cv_batch | fold_cb01 | fold_cb02,fold_cb03… | 613,215 | 239/62 | 90,977 | 62 | Scan,DoS/DDoS,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb02 | fold_cb01,fold_cb03… | 630,977 | 237/64 | 73,215 | 64 | Scan,DoS/DDoS,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb03 | fold_cb01,fold_cb02… | 645,354 | 256/45 | 58,838 | 45 | Scan,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb04 | fold_cb01,fold_cb02… | 512,874 | 271/30 | 191,318 | 30 | Scan,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb05 | fold_cb01,fold_cb02… | 660,861 | 263/38 | 43,331 | 38 | Scan,DoS/DDoS,BruteForce | 0/0/0 |
| m1_cv_batch | fold_cb06 | fold_cb01,fold_cb02… | 689,441 | 280/21 | 14,751 | 21 | Scan,DoS/DDoS,BruteForce | 0/0/0 |
| m1_cv_batch | fold_cb07 | fold_cb01,fold_cb02… | 699,335 | 295/6 | 4,857 | 6 | DoS/DDoS,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb08 | fold_cb01,fold_cb02… | 702,245 | 299/2 | 1,947 | 2 | DoS/DDoS,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb09 | fold_cb01,fold_cb02… | 686,816 | 296/5 | 17,376 | 5 | DoS/DDoS,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb10 | fold_cb01,fold_cb02… | 689,045 | 298/3 | 15,147 | 3 | DoS/DDoS,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb11 | fold_cb01,fold_cb02… | 691,872 | 298/3 | 12,320 | 3 | DoS/DDoS,BruteForce,WebAttack | 0/0/0 |
| m1_cv_batch | fold_cb12 | fold_cb01,fold_cb02… | 524,077 | 279/22 | 180,115 | 22 | Scan,BruteForce,WebAttack | 0/0/0 |

- grouped 2-fold：fit 行 441,738 / 260,693；目标窗两折不同；跨折排除 scored=2307，pending 上下文 153；OOF kept=702,431。temporal/flow 折统计与 v1 折统计逐数组相等（见 `fold_isolation_v2.json` t_f_eq_v1）；host/service 按折目标窗重拟合。
- M1 12 折：fit 行 min=512,874 / max=702,245；跨折排除 scored=546，pending 上下文 153；val 目标窗数按折见上表（严格缺失类按 support=0 记 NA，不填 0/1）；val 行 + 折内排除 = M1 表 val_flows；temporal/flow 折统计与 v1 折统计逐数组相等；supports 与 v1 一致；评分流键/目标窗交集 0；折间 session/host/service 重叠为时间块设计属性。OOF 丢失 546 条（原因/旧分区见 JSON）。
- **不是 M3 CV 执行**：无模型训练、无预测、无指标；仅逐折重拟合统计/图与支持数。

### 6.3 M3 候选 2 折（batch-grouped，未冻结）
M3 候选分组：fold_a = cb01,03,05,07,09,11；fold_b = cb02,04,06,08,10,12。OOF 受监督键 **704,192**（按折 {'fold_a': 227699, 'fold_b': 476493}；supports {'Normal': 347698, 'Scan': 36269, 'DoS/DDoS': 304275, 'BruteForce': 13833, 'WebAttack': 2117}）；旧冻结评分键因跨折排除丢失 **546** 条（原因 {'invalid_observation': 0, 'pending_online': 0, 'unavailable_no_availability_split': 0, 'cross_split_online': 546}；旧分区 {'train': 213, 'val': 333}；按折 {'fold_a': 251, 'fold_b': 295}）。与 v1 固定 3-split 严格键对账：交集 **703,667**；v1 有而 OOF 无 **69**；OOF 有而 v1 无 **525**（旧 train 分区、fold_a；固定 3-split 下跨切分、m3 折内同折而被重新纳入）；相对旧冻结评分键丢失 **546**。即 703,667+69=703,736，703,667+525=704,192，704,738−704,192=546。目标窗 {'fold_a': 159, 'fold_b': 142}；两折训练目标窗/图与拟合见 `fold_isolation_v2.json` 与单独 fold cache 运行（`m2_strict_v2_foldcache_*`）。该分组非冻结 M3 协议，仅提供 OOF 统计与 fold-ready 缓存。

## 7. 检查表

| id | 类别 | 结果 | 检查 | 期望 | 实际 |
|---|---|---|---|---|---|
| raw_availability | raw | PASS | raw flow_end/avail_window equals recomputed minute_start compute_availability | {"avail_mismatch": 0, "flow_end_mismatch": 0} | {"avail_mismatch": 0, "flow_end_mismatch": 0} |
| frozen_scoring_crosscheck | raw | PASS | old rows.csv.gz scoring keys agree with raw['frozen_scoring'] | {"only_old": 0, "only_raw": 0, "split_mismatch": 0, "window_mismatch": 0, "y_mismatch": 0} | {"only_old": 0, "only_raw": 0, "split_mismatch": 0, "window_mismatch": 0, "y_mismatch": 0} |
| grid_full | grid | PASS | full-grid window count | 1481 | 1481 |
| grid_split_windows | grid | PASS | old start-window scored windows train/val/test | {"train": 135, "val": 43, "test": 106} | {"train": 135, "val": 43, "test": 106} |
| grid_matches_m2_epochs | grid | PASS | grid session clocks and split epochs equal M2 split_epochs.csv | {"rows": 1481, "only_grid": 0, "only_m2": 0, "split_mismatch": 0, "scored_mismatch": 0} | {"rows": 1481, "only_grid": 0, "only_m2": 0, "split_mismatch": 0, "scored_mismatch": 0} |
| observations_total | raw | PASS | observation count (incl. exact duplicates) | 1821190 | 1821190 |
| canonical_total | raw | PASS | canonical observations | 1821165 | 1821165 |
| exact_duplicate_extras | raw | PASS | exact-duplicate context-only extras | 25 | 25 |
| old_scored_total | raw | PASS | frozen old scored keys matched | 704738 | 704738 |
| old_scored_by_split | raw | PASS | old scored rows by frozen split | {"train": 201720, "val": 222617, "test": 280401} | {"train": 201720, "val": 222617, "test": 280401} |
| frozen_key_audit | raw | PASS | frozen keys fully matched, canonical, label-valid, no-conflict, obs-valid | {"unmatched_frozen": 0, "window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "frozen_not_s… | {"unmatched_frozen": 0, "window_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0, "frozen_not_s… |
| scored_masks_matched | raw | PASS | all 704,738 frozen scored rows pass canonical/label_valid/no-conflict/context_only/obs_valid | 704738 | 704738 |
| canonical_cross_split_all | isolation | PASS | canonical observations with start split != availability split (all rows) | 1002 | 1002 |
| canonical_pending_all | isolation | PASS | canonical observations pending beyond session grid | 153 | 153 |
| scored_cross_split | isolation | PASS | frozen scored rows excluded as cross-split-online | 1002 | 1002 |
| scored_pending | isolation | PASS | frozen scored rows excluded as pending/unavailable | 0 | 0 |
| scored_cross_crosstab | isolation | PASS | scored cross-split crosstab train->val / val->test (and only these) | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} |
| canonical_cross_crosstab | isolation | PASS | canonical cross-split crosstab train->val / val->test (and only these) | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} | {"train->val": 669, "val->test": 333, "cross_total": 1002, "other": 0} |
| scored_strict_by_split | sample | PASS | scored sample after strict isolation, by split (unchanged from v1) | {"train": 201051, "val": 222284, "test": 280401} | {"train": 201051, "val": 222284, "test": 280401} |
| scored_strict_total | sample | PASS | scored sample total after strict isolation | 703736 | 703736 |
| scored_strict_windows | sample | PASS | old start-scored windows per split (unchanged) | {"train": 135, "val": 43, "test": 106} | {"train": 135, "val": 43, "test": 106} |
| old_minus_strict | sample | PASS | old scored minus strict scored equals excluded scored rows | {"old_total": 704738, "strict_total": 703736, "excluded": 1002} | {"old_total": 704738, "strict_total": 703736, "excluded": 1002} |
| context_kept_total | isolation | PASS | all strict-kept context rows | 1820035 | 1820035 |
| context_feature_finiteness | isolation | PASS | strict-kept rows have finite history features; excluded rows carry NaN | {"kept_all_finite": true, "excluded_all_nan": true} | {"kept_all_finite": true, "excluded_all_nan": true} |
| context_vs_scored_delta | context | PASS | context_kept - scored explained by unscored canonical context + context-only dups | {"context_kept": 1820035, "scored": 703736, "delta": 1116299} | {"recomputed": 1116299, "context_only_duplicates": 25, "unscored_canonical": 1116274} |
| context_dups_kept | context | PASS | context-only exact duplicates kept in stream (not scored) | 25 | 25 |
| v1_old_start_graph_windows | coverage | PASS | v1 old start-window graph counts train/val/test | {"train": 135, "val": 43, "test": 106} | {"test": 106, "train": 135, "val": 43} |
| v2_target_windows | coverage | PASS | v2 target windows train/val/test (minute_start) | {"train": 144, "val": 49, "test": 110} | {"test": 110, "train": 144, "val": 49} |
| v2_target_windows_total | coverage | PASS | v2 target windows total / added vs v1 | {"total": 303, "added": 19, "dropped": 0} | {"total": 303, "added": 19, "dropped": 0} |
| v1_coverage_gap_flows | coverage | PASS | v1 scored flows with no old-start-window graph (docs/111) | {"train": 517, "val": 18399, "test": 432, "total": 19348} | {"test": 432, "train": 517, "val": 18399, "total": 19348} |
| v1_coverage_gap_windows | coverage | PASS | v1 missing availability windows (docs/111) | {"train": 9, "val": 6, "test": 4, "total": 19} | {"test": 4, "train": 9, "val": 6, "total": 19} |
| v1_coverage_gap_by_class | coverage | PASS | v1 gap flows by split/class (docs/111) | {"train": {"Normal": 513, "Scan": 4}, "val": {"Normal": 1284, "DoS/DDoS": 17115}, "test": {"Norma… | {"train": {"Normal": 513, "Scan": 4}, "val": {"Normal": 1284, "DoS/DDoS": 17115}, "test": {"Norma… |
| v2_coverage_gap_resolved | coverage | PASS | scored flows with no target-window graph (v2) | 0 | 0 |
| v2_old_windows_subset | coverage | PASS | all v1 old start-scored windows are v2 target windows (minute_start) | {"dropped": 0, "old_start_windows_not_target": []} | {"dropped": 0, "old_start_windows_not_target": []} |
| v2_target_windows_have_scored | coverage | PASS | every target window has >=1 scored flow and every scored avail_window is a target | {"min_n_scored": 1, "missing": 0} | {"min_n_scored": 15, "missing": 0} |
| time_minute_start_target_windows | coverage | PASS | target windows under minute_start (same generator) | {"train": 144, "val": 49, "test": 110} | {"test": 110, "train": 144, "val": 49} |
| time_minute_start_scored_counts | coverage | PASS | scored strict counts under minute_start | {"train": 201051, "val": 222284, "test": 280401} | {"test": 280401, "val": 222284, "train": 201051} |
| time_minute_start_v2_missing | coverage | PASS | scored flows without target graph under minute_start | 0 | 0 |
| time_minute_mid_target_windows | coverage | PASS | target windows under minute_mid (same generator) | {"train": 150, "val": 53, "test": 114} | {"test": 114, "train": 150, "val": 53} |
| time_minute_mid_scored_counts | coverage | PASS | scored strict counts under minute_mid | {"train": 200815, "val": 222088, "test": 280401} | {"test": 280401, "val": 222088, "train": 200815} |
| time_minute_mid_v2_missing | coverage | PASS | scored flows without target graph under minute_mid | 0 | 0 |
| time_minute_end_target_windows | coverage | PASS | target windows under minute_end (same generator) | {"train": 150, "val": 52, "test": 113} | {"test": 113, "train": 150, "val": 52} |
| time_minute_end_scored_counts | coverage | PASS | scored strict counts under minute_end | {"train": 193808, "val": 216627, "test": 280401} | {"test": 280401, "val": 216627, "train": 193808} |
| time_minute_end_v2_missing | coverage | PASS | scored flows without target graph under minute_end | 0 | 0 |
| sup_missing | supervision | PASS | supervised nodes from target graphs vs scoring keys: missing | 0 | 0 |
| sup_extra_candidates | supervision | PASS | supervised nodes from target graphs vs scoring keys: extra_candidates | 0 | 0 |
| sup_extra_supervised | supervision | PASS | supervised nodes from target graphs vs scoring keys: extra_supervised | 0 | 0 |
| sup_duplicate | supervision | PASS | supervised nodes from target graphs vs scoring keys: duplicate | 0 | 0 |
| sup_cross_partition | supervision | PASS | supervised nodes from target graphs vs scoring keys: cross_partition | 0 | 0 |
| sup_avail_window_mismatch | supervision | PASS | supervised nodes from target graphs vs scoring keys: avail_window_mismatch | 0 | 0 |
| sup_split_mismatch | supervision | PASS | supervised nodes from target graphs vs scoring keys: split_mismatch | 0 | 0 |
| sup_y_mismatch | supervision | PASS | supervised nodes from target graphs vs scoring keys: y_mismatch | 0 | 0 |
| sup_scored_keys | supervision | PASS | supervised node count equals strict scoring key count | 703736 | 703736 |
| sup_n_keys | supervision | PASS | strict scoring keys count | 703736 | 703736 |
| sup_supports | supervision | PASS | per-class/split supports identical between scoring keys and supervised graph nodes | {"supports_identical": true, "by_split_identical": true} | {"supports_identical": true, "by_split_identical": true} |
| prediction_manifest_unique | supervision | PASS | prediction key manifest has one row per supervised node, unique keys | {"rows": 703736, "unique": 703736} | {"rows": 703736, "unique": 703736} |
| prediction_manifest_columns | supervision | PASS | prediction key manifest required columns | {"required": ["file", "record", "session", "avail_window", "split", "y", "node_index", "target_or… | {"columns": ["file", "record", "session", "avail_window", "split", "y", "node_index", "target_ord… |
| sup_context_only_excluded | supervision | PASS | context-only duplicate rows never supervised | 0 | 0 |
| sup_label_invalid_excluded | supervision | PASS | label-invalid/out-of-scope rows never supervised | 0 | 0 |
| sup_conflict_excluded | supervision | PASS | label-conflict rows never supervised | 0 | 0 |
| sup_in_correct_target_graph | supervision | PASS | every supervised node's window/target_order/split/y matches its target graph and observation | {"window_or_order_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0} | {"window_or_order_mismatch": 0, "split_mismatch": 0, "y_mismatch": 0} |
| target_graph_completeness | supervision | PASS | each target window graph includes ALL strictly kept visible flows at that avail_window | {"mismatched_windows": 0, "target_windows": 303, "graph_nodes": 838485} | {"mismatched_windows": 0, "target_windows": 303, "graph_nodes": 838485} |
| target_graph_context | supervision | PASS | supervised + context = graph nodes; context-only duplicates/label-invalid rows appear only as context | {"supervised": 703736, "context": 134749, "total": 838485} | {"supervised": 703736, "context": 134749, "total": 838485, "context_only_duplicates": 6, "label_i… |
| delayed_flows_supervised_at_avail | supervision | PASS | delayed scored flows are supervised at their avail_window target graph (not moved back, not deleted) | {"delayed_scored_flows": 167724, "delayed_supervised": 167724, "deleted": 0, "moved_back": 0} | {"delayed_scored_flows": 167724, "delayed_supervised": 167724, "deleted": 0, "moved_back": 0} |
| v1_scored_keys_equal | supervision | PASS | v2 strict scoring key set equals v1 scored key set (missing/extra) | {"missing_vs_v1": 0, "extra_vs_v1": 0, "v1": 703736, "v2": 703736} | {"missing_vs_v1": 0, "extra_vs_v1": 0, "v1": 703736, "v2": 703736} |
| v2_scored_key_sha | supervision | PASS | v2 scored key hash equals v1 sample_counts scored_strict.key_sha256 | 31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829 | 31397109c5e65505dbe1d12364843ff7e0473a7e461b37c1bc56939e8a0f4829 |
| v1_supports_equal | supervision | PASS | per-class/split supports equal v1 strict scored keys | true | true |
| fit_n_temporal | fit | PASS | temporal fit rows = strict train scored rows (unchanged from v1) | 201051 | 201051 |
| fit_n_flow76 | fit | PASS | flow76 fit rows = strict train scored rows (unchanged from v1) | 201051 | 201051 |
| temporal_flow_v1_identical | fit | PASS | temporal 23 and flow76 fit arrays/hashes bit-identical to v1 (201,051 rows) | {"all_equal": true, "groups": ["temporal", "flow76"], "rows": 201051} | {"all_equal": true, "groups_ok": {"temporal": true, "flow76": true}, "rows": 201051} |
| host_service_refit_target_windows | fit | PASS | host/service refit on 144 strict training target-window graphs (all context nodes); node rows = graph sums | {"fit_windows": 144, "host_n": 28679, "service_n": 35345, "target_windows_fit": 144, "target_wind… | {"fit_windows": 144, "host_n": 28679, "service_n": 35345, "target_windows_fit": 144, "target_wind… |
| host_n_v1_v2 | fit | PASS | host node rows v1 -> v2 | {"v1": 27418, "v2_gt_v1": true} | {"v1": 27418, "v2": 28679, "delta": 1261} |
| service_n_v1_v2 | fit | PASS | service node rows v1 -> v2 | {"v1": 31733, "v2_gt_v1": true} | {"v1": 31733, "v2": 35345, "delta": 3612} |
| host_service_v2_differs | fit | PASS | v2 host/service mean/scale differ from v1 (refit on target-window graphs) | {"host_mean_diff_gt0": true, "host_scale_diff_gt0": true, "service_mean_diff_gt0": true, "service… | {"host_mean_diff": 5.3735523844490025, "host_scale_diff": 359.1888064872891, "service_mean_diff":… |
| fit_rows_train_only | fit | PASS | fit rows are exactly scored & strict_keep & start split train; zero val/test rows | {"fit_rows": 201051, "val_in_fit": 0, "test_in_fit": 0} | {"fit_rows": 201051, "val_in_fit": 0, "test_in_fit": 0} |
| temporal_scale_positive | fit | PASS | temporal scale has no zero values after zero-scale guard | 0 | 0 |
| temporal_clip | fit | PASS | standardized strict train temporal features clipped to +-20 (max abs <= 20) | {"max_abs_le_20": true} | {"max_abs_le_20": true, "max_abs": 5.797940731048584} |
| fit_flow_finite | fit | PASS | flow76 strict transform finite on fit rows; missing counts unchanged from v1 | {"train_finite": true, "missing_total": 312} | {"train_finite": true, "missing_total": 312} |
| stream_input_label_free | isolation | PASS | FeatureStream receives only row_id/windows/src/dst/service (no label columns) | {"input_has_label_column": false} | {"input_has_label_column": false, "columns": ["row_id", "flow_start_window", "avail_window", "src… |
| batch_vs_streaming_replay | stream | PASS | strict batch run_stream equals streaming replay_windows on session FriDDoS | {"integer_mismatch": 0, "nan_pattern_mismatch": 0, "max_abs_diff_le_1e-6": true} | {"integer_mismatch": 0, "nan_pattern_mismatch": 0, "max_abs_diff_le_1e-6": true, "n_rows": 225745} |
| history_unchanged_from_v1 | fit | PASS | history change summary (strict vs old online) identical to v1 | {"train_changed": 0, "scored_changed": 186146, "scored_max_abs": 135.0} | {"train_changed": 0, "scored_changed": 186146, "scored_max_abs": 135.0} |
| perturb_training_fingerprints_equal | perturbation | PASS | training_fingerprints_equal | true | true |
| perturb_training_fitted_params_equal | perturbation | PASS | training_fitted_params_equal | true | true |
| perturb_training_feature_matrix_equal | perturbation | PASS | training_feature_matrix_equal | true | true |
| perturb_training_target_graphs_equal | perturbation | PASS | training_target_graphs_equal | true | true |
| perturb_training_supervised_nodes_equal | perturbation | PASS | training_supervised_nodes_equal | true | true |
| perturb_target_windows_identical | perturbation | PASS | target_windows_identical | true | true |
| perturb_isolation_decisions_identical | perturbation | PASS | isolation_decisions_identical | true | true |
| perturb_perturbation_applied_to_val_test_excluded | perturbation | PASS | perturbation_applied_to_val_test_excluded | true | true |
| perturb_val_test_graphs_changed | perturbation | PASS | val_test_graphs_changed | true | true |
| perturb_excluded_rows_never_enter_stream | perturbation | PASS | excluded_rows_never_enter_stream | true | true |
| perturb_val_test_effect | perturbation | PASS | val/test/excluded rows actually perturbed (x76/labels/endpoints; aux target graphs differ) | true | {"val_test_x76_rows_changed": 1304841, "val_test_label_rows_changed": 502685, "excluded_x76_rows_… |
| label_observation_keys_unchanged | label | PASS | observation_keys_unchanged | true | true |
| label_history_features_unchanged | label | PASS | history_features_unchanged | true | true |
| label_reset_metadata_unchanged | label | PASS | reset_metadata_unchanged | true | true |
| label_target_windows_unchanged | label | PASS | target_windows_unchanged | true | true |
| label_graph_fingerprints_unchanged_fit_and_aux | label | PASS | graph_fingerprints_unchanged_fit_and_aux | true | true |
| label_fitted_params_unchanged | label | PASS | fitted_params_unchanged | true | true |
| label_scored_sample_keys_unchanged | label | PASS | scored_sample_keys_unchanged | true | true |
| label_supervised_node_keys_unchanged | label | PASS | supervised_node_keys_unchanged | true | true |
| label_raw_layer_label_validity_conflict_unchanged | label | PASS | raw_layer_label_validity_conflict_unchanged | true | true |
| label_scoring_labels_changed | label | PASS | scoring_labels_changed | true | true |
| fold2_fold_a_fit_partition_is_fold_b | fold | PASS | fold_a_fit_partition_is_fold_b | true | true |
| fold2_distinct_fit_stats | fold | PASS | distinct_fit_stats | true | true |
| fold2_val_supports_consistent | fold | PASS | val_supports_consistent | true | true |
| fold2_scored_keys_disjoint | fold | PASS | scored_keys_disjoint | true | true |
| fold2_cross_fold_flows_excluded | fold | PASS | cross_fold_flows_excluded | true | true |
| fold2_pending_flows_excluded_all_context | fold | PASS | pending_flows_excluded_all_context | true | true |
| fold2_target_windows_derived_per_fold | fold | PASS | target_windows_derived_per_fold | true | true |
| fold2_fit_rows_equal_v1 | fold | PASS | fit_rows_equal_v1 | true | true |
| fold2_val_supports_equal_v1 | fold | PASS | val_supports_equal_v1 | true | true |
| fold2_host_service_target_node_rows | fold | PASS | host_service_target_node_rows | true | true |
| fold2_supervision_alignment_zero | fold | PASS | supervision_alignment_zero | true | true |
| fold2_temporal_flow_equal_v1_fold_stats | fold | PASS | temporal_flow_equal_v1_fold_stats | true | true |
| fold_m1_n_folds_12 | fold | PASS | n_folds_12 | true | true |
| fold_m1_val_rows_plus_excluded_equal_table_flows | fold | PASS | val_rows_plus_excluded_equal_table_flows | true | true |
| fold_m1_val_target_windows_derived | fold | PASS | val_target_windows_derived | true | true |
| fold_m1_val_supports_equal_v1 | fold | PASS | val_supports_equal_v1 | true | true |
| fold_m1_fit_rows_equal_v1 | fold | PASS | fit_rows_equal_v1 | true | true |
| fold_m1_fit_rows_recomputed_per_fold | fold | PASS | fit_rows_recomputed_per_fold | true | true |
| fold_m1_cross_fold_flows_excluded | fold | PASS | cross_fold_flows_excluded | true | true |
| fold_m1_pending_flows_excluded_all_context | fold | PASS | pending_flows_excluded_all_context | true | true |
| fold_m1_fit_partitions_exclude_heldout_fold | fold | PASS | fit_partitions_exclude_heldout_fold | true | true |
| fold_m1_missing_classes_reported | fold | PASS | missing_classes_reported | true | true |
| fold_m1_scored_keys_disjoint | fold | PASS | scored_keys_disjoint | true | true |
| fold_m1_host_service_target_node_rows | fold | PASS | host_service_target_node_rows | true | true |
| fold_m1_supervision_alignment_zero | fold | PASS | supervision_alignment_zero | true | true |
| fold_m1_temporal_flow_equal_v1_fold_stats | fold | PASS | temporal_flow_equal_v1_fold_stats | true | true |
| fold_m3_two_folds | fold | PASS | two_folds | true | true |
| fold_m3_oof_kept_equals_scored_after_isolation | fold | PASS | oof_kept_equals_scored_after_isolation | true | true |
| fold_m3_oof_lost_by_reason | fold | PASS | oof_lost_by_reason | true | true |
| fold_m3_cross_fold_flows_excluded | fold | PASS | cross_fold_flows_excluded | true | true |
| fold_m3_pending_flows_excluded_all_context | fold | PASS | pending_flows_excluded_all_context | true | true |
| fold_m3_val_supports_consistent | fold | PASS | val_supports_consistent | true | true |
| fold_m3_target_windows_derived_per_fold | fold | PASS | target_windows_derived_per_fold | true | true |
| fold_m3_fit_rows_recomputed_per_fold | fold | PASS | fit_rows_recomputed_per_fold | true | true |
| fold_m3_host_service_target_node_rows | fold | PASS | host_service_target_node_rows | true | true |
| fold_m3_supervision_alignment_zero | fold | PASS | supervision_alignment_zero | true | true |
| fold_m1_status | fold | PASS | M1 cv_folds_batch per-fold v2 refit (no training) run for 12 folds | run_no_training | run_no_training |
| m3_oof_kept | fold | PASS | M3 candidate OOF supervised keys = scored & strict_keep under fold epochs | 704192 | 704192 |
| m3_oof_lost | fold | PASS | M3 candidate frozen old-scored keys lost to cross-fold/pending exclusions (by reason sum) | 546 | 546 |
| m3_oof_supports_sum | fold | PASS | M3 candidate OOF supports sum to kept keys | 704192 | 704192 |
| m3_oof_reconcile_v1 | fold | PASS | M3 candidate OOF vs v1 fixed-3split strict keys: intersection/lost/extra/lost-vs-frozen reconciliation | {"intersection": 703667, "v1_lost": 69, "extra_kept": 525, "lost_vs_frozen": 546, "oof": 704192, … | {"intersection": 703667, "v1_lost": 69, "extra_kept": 525, "lost_vs_frozen": 546, "oof": 704192, … |
| tests_focused_pass | tests | PASS | focused v1+v2 tests pass (test_strict_isolation + test_refit + test_strict_v2) | {"exit_code": 0, "tests": 31} | {"exit_code": 0, "tests": 31} |
| tests_discover_pass | tests | PASS | full tests/p2 discover passes (all test files; v1 96 + v2 14 + teammates' new tests) | {"exit_code": 0, "tests_min": 110} | {"exit_code": 0, "tests": 163} |
| v1_1127_untouched | preserve | PASS | v1 canonical run 1127 checksums match before and after (23 files) | {"start_all_ok": true, "end_all_ok": true, "files_checked": 23} | {"start_all_ok": true, "end_all_ok": true, "files_checked": 23} |
| v1_1135_untouched | preserve | PASS | v1 reproduction run 1135 checksums match before and after (23 files) | {"start_all_ok": true, "end_all_ok": true, "files_checked": 23} | {"start_all_ok": true, "end_all_ok": true, "files_checked": 23} |
| old_m2_untouched | preserve | PASS | old M2 1023 checksums match before and after (34 files) | {"start_all_ok": true, "end_all_ok": true, "files_checked": 34} | {"start_all_ok": true, "end_all_ok": true, "files_checked": 34} |
| v1_code_untouched | preserve | PASS | v1 code/config/tests unchanged vs v1 protocol hashes | {"scripts/p2/strict_isolation.py": true, "scripts/p2/build_strict.py": true, "configs/p2/features… | {"scripts/p2/strict_isolation.py": true, "scripts/p2/build_strict.py": true, "configs/p2/features… |
| old_code_untouched | preserve | PASS | old M2 code/configs/tests unchanged vs M2 protocol hashes | {"scripts/p2/build_stream.py": true, "scripts/p2/graph.py": true, "configs/p2/features.yaml": tru… | {"scripts/p2/build_stream.py": true, "scripts/p2/graph.py": true, "configs/p2/features.yaml": tru… |
| no_git_commit | preserve | PASS | HEAD unchanged (no git commit made) | 9f877fef4a39b259485d3ffc67479cfde6d7f1b5 | 9f877fef4a39b259485d3ffc67479cfde6d7f1b5 |
| guide_hash | protocol | PASS | guide sha256 and 187 lines | {"sha256": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9", "lines": 187} | {"sha256": "a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9", "lines": 187} |
| no_training | protocol | PASS | no model training / no optimizer / no checkpoint in this run | {"training_runs": 0, "models_loaded": 0} | {"training_runs": 0, "models_loaded": 0} |
| feature_version | protocol | PASS | new strict v2 feature version | p2_history_fullgrid_strict_v2 | p2_history_fullgrid_strict_v2 |
| time_assumption_echo | protocol | PASS | time_assumption baseline echoed with offset 0 | {"time_assumption": "minute_start", "time_offset_us": 0} | {"time_assumption": "minute_start", "time_offset_us": 0} |

完整字段见 `check_table.csv`；机器可读见 `isolation_assertions.json`。

## 8. 复现与产物

```bash
# 单元测试（v1 17 + v2 14）
.venv/bin/python -B -m unittest tests.p2.test_strict_isolation tests.p2.test_refit tests.p2.test_strict_v2 -v
# 规范 v2 运行（新 run_id，拒绝覆盖）
.venv/bin/python -B scripts/p2/build_strict_v2.py --run-id <NEW_RUN_ID> --config configs/p2/features_strict_v2.yaml
# 或 bash results/p2/m2_strict_v2_<run_id>/reproduce.sh <NEW_RUN_ID>
# 时间敏感性（p2-time；v2 CLI，仅写自己的 out 目录）
.venv/bin/python -B scripts/p2/strict_v2.py --config configs/p2/features_strict_v2.yaml --time-assumption minute_mid --out-dir results/p2/time_precision_v2_<id>/strict_minute_mid --write-features
```

产物：`report.md`、`manifest.json`、`checksums.txt`、`protocol.json`、`coverage_gap.json`、`target_windows.csv`、`target_window_graphs.csv`、`supervised_nodes.csv.gz`、`prediction_key_manifest.csv.gz`、`scoring_graph_alignment.json`、`temporal_flow_v1_equality.json`、`host_service_v1_vs_v2.json`、`fit_stats_v2.npz`、`fit_before_after.json/csv`、`sample_counts.json`、`strict_exclusions.csv/json`、`crosstab_start_avail.csv`、`strict_scored_keys.csv.gz`、`strict_split_epochs.csv`、`strict_stream_meta.csv`、`graph_fingerprints_v2.csv`、`history_change_summary.json`、`perturbation_check.json`、`label_invariance_strict.json`、`fold_isolation_v2.json`、`fold_fit_stats_v2.npz`、`isolation_assertions.json`、`check_table.csv`、`test_output.txt`、`reproduce.sh`。

## 9. 局限与未做

- 未训练任何模型；M3/M4/M5/M6 未运行；本报告不含模型性能指标。
- v2 仅在固定基线 minute_start 完整重拟合；minute_mid/minute_end 的目标窗/评分计数用同一生成器验证（150/53/114、150/52/113），完整特征/拟合/历史敏感性由 p2-time 的 v2 变体运行给出。
- 额外纯上下文图允许但未构建；minute_end 下 2 个旧评分窗无评分流完成，不再是目标窗。
- 目标窗图含全部严格可见流（上下文节点可能远多于受监督节点）；损失/指标必须用 `supervised` 掩码/监督清单，不得按图节点直接平均。
- M1 批折与 M3 候选折为同一会话内时间块，session/host/service 重叠是设计属性；缺类记 NA。
- M3 候选 2 折的 OOF 键数、丢失键与 supports 见第 6.3 节，须由 M3 预注册确认后再训练；fold cache 为单独运行产物。
- v1 全部产物与代码/配置未改动（1127/1135 校验和、旧 M2 34 项、v1 协议哈希均通过）。

