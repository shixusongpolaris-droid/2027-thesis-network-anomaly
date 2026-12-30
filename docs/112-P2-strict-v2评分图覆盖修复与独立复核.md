# 112｜P2 strict v2 评分图覆盖修复与独立复核

2026-12-30 · 对应 [111 号独立复核与评分图覆盖审计](111-P2严格隔离复核与评分图覆盖审计.md)。本轮修复“严格评分流按 `avail_window` 计分，但目标图按旧开始窗生成”的训练前阻塞；**保留 strict v1 与全部旧诊断产物，未训练任何新模型，未修改 P0/P1/旧 M2 结果**。独立复核材料见 [results/audit_111/](../results/audit_111/)。

## 0. 结论总表

| 项目 | 结果 |
|---|---|
| v1 问题 | 旧开始窗图 135/43/106（284 图）；严格评分流中 **19,348 条 / 19 个可用窗**无图（train 517、val 18,399、test 432） |
| v2 修复 | 由最终可评分键的唯一 `(session, avail_window)` 派生目标窗；**144/49/110（303 图）**；每个目标图包含当窗全部严格可见流；仅监督掩码节点计损失/指标 |
| v2 缺失 | **missing=0**；19,348 条缺图评分流全部覆盖；无流被移回开始窗或删除 |
| 双向对齐 | 实际模型输入图导出受监督节点 703,736；与严格评分键相比 **missing/extra/duplicate/cross-partition 全 0**；avail/split/y 错配 0；逐类/逐分区支持一致 |
| 重拟合 | temporal 23、flow76 与 v1 **逐位相同**；host/service 按 144 个训练目标图重拟合：**27,418→28,679**、**31,733→35,345** |
| 时间敏感性 v2 | target 窗 **144/49/110、150/53/114、150/52/113**；三变体 missing=0；host/service 同引擎重拟合；公开时间精度限制不变 |
| M3 开发折 | 2 折批次分组；OOF **704,192**（fold_a 227,699 / fold_b 476,493）；全部 5 类在 train/val 均有支持；fold cache 14/14、25/25 checksums |
| 独立复核 | [results/audit_111/](../results/audit_111/)：**PASS，84 PASS / 0 FAIL / 1 WARN**（唯一 WARN 为 strict v2 报告 3 个 docs 相对链接）；报告 `report.md`、`check.txt`、`verify.py`、`manifest.json`、`checksums.txt` 均已落盘（6/6 校验和通过） |
| 边界 | 无模型训练；M3 正式训练须在独立复核材料落盘并由 lead 发 GO 后启动；M5 独立终评仍缺数据 |

规范产物：strict v2 canonical [m2_strict_v2_20261230_1337](../results/p2/m2_strict_v2_20261230_1337/)；时间 v2 canonical [time_precision_v2_20261230_1308](../results/p2/time_precision_v2_20261230_1308/)；M3 fold cache [m2_strict_v2_foldcache_20261230_1326](../results/p2/m2_strict_v2_foldcache_20261230_1326/)。

## 1. v1 问题与 strict v2 修复原则

111 号审计指出：strict v1 的 `grid.scored` 仍按旧分钟**开始窗**标记，构图却按 `avail_window` 放流；因此同一分区内延后完成的流会落入旧清单中未评分的可用窗。1127 的图指纹与严格评分键联查确认：19 个可用窗无图、19,348 条评分流缺图；验证集缺图流中 17,115 条为 DoS/DDoS（占验证 164,962 的约 10.38%），会直接造成 GAT 与 MLP/XGBoost 分母不一致。该缺口当时尚未造成训练丢样或实测性能偏差，但阻塞 M3。

strict v2 的原则：

1. 保留 strict v1 全部 run/代码/配置/结果；新版本为 `p2_history_fullgrid_strict_v2`。
2. 隔离、无标签历史流、可用性规则、原始观测/标签层不变；仅把“目标图选择”从旧开始窗改为最终评分键的可用窗。
3. 单一生成函数 `derive_target_windows`：对最终可评分键按 `(session, avail_window, epoch)` 去重并校验 epoch；固定 3 分区、全部逐折重拟合与时间敏感性共用它。代码不把 144/49/110 当作选窗规则，只作为审计断言。
4. 每个目标窗用该 `avail_window` 的全部严格可见流构图（含无标签/未评分 canonical/context-only 精确重复）；**只有监督掩码节点**进入损失、指标和分母。延后完成流不回到开始窗，也不删除。
5. 目标图数可多于旧开始窗（允许纯上下文图）；`minute_end` 下 2 个旧开始窗不再是目标窗，按数据自然得到，属预期。

新增/修改文件：

- [scripts/p2/strict_v2.py](../scripts/p2/strict_v2.py)（目标窗、图导出、重拟合、逐折、M3 fold payload/API/CLI）
- [scripts/p2/build_strict_v2.py](../scripts/p2/build_strict_v2.py)（canonical runner）
- [scripts/p2/strict_v2_fold_cache.py](../scripts/p2/strict_v2_fold_cache.py)（M3 2-fold cache）
- [configs/p2/features_strict_v2.yaml](../configs/p2/features_strict_v2.yaml)
- [tests/p2/test_strict_v2.py](../tests/p2/test_strict_v2.py)
- 时间 v2：[scripts/p2/time_precision_v2.py](../scripts/p2/time_precision_v2.py)、[configs/p2/time_precision_v2.yaml](../configs/p2/time_precision_v2.yaml)、[tests/p2/test_time_precision_v2.py](../tests/p2/test_time_precision_v2.py)

旧 v1 `strict_isolation.py`、`build_strict.py`、`features_strict.yaml` 及 1127/1134/1135 未改；旧 M2 1023 的 34 个校验和保持。

## 2. 目标窗覆盖与监督对齐（canonical 1337）

| 分区 | v1 旧开始窗图 | v2 目标窗 | 新增 | v1 缺图流 | v1 缺图窗 | v2 missing |
|---|---:|---:|---:|---:|---:|---:|
| train | 135 | **144** | +9 | 517（Normal 513、Scan 4） | 9 | **0** |
| val | 43 | **49** | +6 | 18,399（Normal 1,284、DoS/DDoS 17,115） | 6 | **0** |
| test | 106 | **110** | +4 | 432（Normal 432） | 4 | **0** |
| 合计 | 284 | **303** | +19 | **19,348** | **19** | **0** |

- 目标图共 303 个，图节点 **838,485** = 受监督 **703,736** + 上下文 **134,749**（其中 6 个 context-only 精确重复；0 标签无效/冲突受监督）；每个目标图的 `n_flows` 等于该窗全部严格可见流数，303/303 完整。
- 受监督节点由**实际目标图**导出，与严格评分键双向核对：missing=0、extra_candidates=0、extra_supervised=0、duplicate=0、cross_partition=0；avail_window/split/y 错配 0；逐类/逐分区分区支持全部一致。`prediction_key_manifest.csv.gz` 与 `supervised_nodes.csv.gz` 均为 703,736 行。
- 延迟完成评分流 167,724 条全部在 `avail_window` 监督；其中 19,348 条落入旧未选中窗；moved_back=0、deleted=0。
- 证据：[coverage_gap.json](../results/p2/m2_strict_v2_20261230_1337/coverage_gap.json)、[target_windows.csv](../results/p2/m2_strict_v2_20261230_1337/target_windows.csv)、[target_window_graphs.csv](../results/p2/m2_strict_v2_20261230_1337/target_window_graphs.csv)、[scoring_graph_alignment.json](../results/p2/m2_strict_v2_20261230_1337/scoring_graph_alignment.json)、[supervised_nodes.csv.gz](../results/p2/m2_strict_v2_20261230_1337/supervised_nodes.csv.gz)、[prediction_key_manifest.csv.gz](../results/p2/m2_strict_v2_20261230_1337/prediction_key_manifest.csv.gz)。

## 3. 重拟合：temporal/flow 不变，host/service 更新

严格训练行仍为 201,051（旧评分键 ∧ canonical/有效/无冲突 ∧ strict_keep ∧ start split=train）；目标训练图为 144 个窗，辅助图为 159 个窗。

- **temporal 23 与 flow76**：全部拟合数组、行键/特征指纹与 v1 1127 逐位一致（`fit_sample_keys`、`temporal_raw/std`、`flow_raw/std`、`y_fit` 均相等）；证明目标窗改变不改变训练流、历史特征及其拟合。
- **host/service**：按 144 个训练目标图重拟合（全部严格可见上下文节点参与节点统计）：
  - host：**27,418 → 28,679**（+1,261）；v1→v2 max|Δmean| **5.3736**（`degree`），max|Δscale| **359.19**（`degree`）；median 0。
  - service：**31,733 → 35,345**（+3,612）；max|Δmean| **0.1549**（`log1p_degree`），max|Δscale| **0.2381**（`log1p_degree`）；median 0.00517（`log1p_port`）。
  - host 相对差大是因为新增窗含高 degree 节点；绝对差与相对差均报告。旧 v1 27,418/31,733 仅作 before 对照，不再复用。
- 证据：[temporal_flow_v1_equality.json](../results/p2/m2_strict_v2_20261230_1337/temporal_flow_v1_equality.json)、[host_service_v1_vs_v2.json](../results/p2/m2_strict_v2_20261230_1337/host_service_v1_vs_v2.json)、[fit_before_after.csv](../results/p2/m2_strict_v2_20261230_1337/fit_before_after.csv)、[fit_stats_v2.npz](../results/p2/m2_strict_v2_20261230_1337/fit_stats_v2.npz)。

## 4. 扰动、标签不变性与逐折

- **非训练行扰动**（1,305,996 行：val/test 保留/上下文、排除行；改数值、端点、端口/协议与标签，不改时序）：训练指纹、拟合参数、特征矩阵、目标窗、144 个训练目标图、受监督训练节点全部一致（max diff 0；**10/10** 断言）；159/159 辅助图、1,304,841 行 val/test x76、502,685 个辅助标签确实改变；1,155 排除行流特征保持 NaN。见 [perturbation_check.json](../results/p2/m2_strict_v2_20261230_1337/perturbation_check.json)。
- **标签置换**（1,821,179 个标签）；历史、target windows、目标图、拟合、受监督 key、reset 全部一致（**10/10**）；703,736 个评分标签改变，supports 与重算期望一致。见 [label_invariance_strict.json](../results/p2/m2_strict_v2_20261230_1337/label_invariance_strict.json)。
- **按折**：grouped 2-fold 拟合行 441,738 / 260,693，跨折 2,307，目标 train/aux 162/144 与 144/162；M1 12 折跨折 546，fit 行 512,874–702,245（与 v1 相同），temporal/flow 折内数组与 v1 一致，val 支持与 v1 一致；目标窗逐折重新派生（如 val 目标窗 62/64/45/30/38/21/6/2/5/3/3/22）。见 [fold_isolation_v2.json](../results/p2/m2_strict_v2_20261230_1337/fold_isolation_v2.json)。
- **新增回归测试**：`test_fixture_flow_completes_in_same_split_unselected_window` 与 `test_v2_creates_target_graph_at_avail_window_and_flow_supervised_there` 覆盖“流在最后一个旧评分窗开始、在同分区未选中窗完成”：v2 在 avail_window 创建目标图并在该处监督，不把它移回开始窗。
- **M3 开发折**：2 折批次分组，OOF **704,192**（fold_a val 227,699；fold_b val 476,493；支持 Normal 347,698 / Scan 36,269 / DoS/DDoS 304,275 / BruteForce 13,833 / WebAttack 2,117）。对旧冻结 704,738 失 546（train 213 / val 333，均 cross-fold）；与 v1 703,736 交集 703,667 = 703,736−69；另有 525 条旧冻结 Normal 在 2 折下同折，重新纳入 OOF；704,738−546=704,192=703,667+525。全部模型共用同一 OOF 键与支持。fold cache 见 [m2_strict_v2_foldcache_20261230_1326](../results/p2/m2_strict_v2_foldcache_20261230_1326/)。

## 5. 时间敏感性 v2（canonical 1308）

与 strict v2 使用同一 target-window 生成器和冻结 hash；保留 v1 1134 不变。

| 变体 | 偏移 | 目标窗 train/val/test | 严格评分 train/val/test | missing | host n v1→v2 | service n v1→v2 |
|---|---:|---|---|---:|---|---|
| minute_start | 0s | **144/49/110** | 201,051 / 222,284 / 280,401 | 0 | 27,418→28,679 | 31,733→35,345 |
| minute_mid | +30s | **150/53/114** | 200,815 / 222,088 / 280,401 | 0 | 24,942→26,881 | 31,725→37,341 |
| minute_end | +59.999999s | **150/52/113** | 193,808 / 216,627 / 280,401 | 0 | 27,806→30,033 | 30,718→37,039 |

- 三变体目标图数 303/317/315；v1 参考缺口 19,348/20,973/66,002 全部归零；supervision 双向差集 missing/extra/duplicate/cross 全 0；temporal/flow 与 v1 逐位相同；history payload 与 v1 相同；可用性移动/跨切分/pending 计数与 v1 一致（minute_start 已对齐 audit_108；mid moved 102,032；end moved 694,238）。
- 限制不变：`minute_start` 是模拟/最早起点；`minute_mid` 是中心敏感性；`minute_end` 仅在原始时间向下取整/左截断时是条件上界。公开集不能建立真实秒级可用性，真实 15 秒延迟仍引用 VM/P1 精确时间戳链路。命令/哈希见 [time v2 报告](../results/p2/time_precision_v2_20261230_1308/report.md)，44/44 校验和、40/40 测试。
- 失败过程记录保留：v2 dev1–dev4、1312、1325 仅为调试/失败 run；**规范只用 1337**（1325 数据与 1337 逐位一致，但报告/断言失败）。

## 6. 独立复核与运行证据

- 独立复核目录：[results/audit_111/](../results/audit_111/)；`verify.py` 不调用 strict_v2/time_v2 核心模块，独立从原始 CSV、旧评分键、M2 切分与 M3 fold 表重算；重建 303 固定、301 逐折、317+315 时间目标图；重算 host/service/temporal/flow 拟合、监督对齐与 OOF。默认命令 exit 0，**84 PASS / 0 FAIL / 1 WARN / 0 INFO**（325.0s；71 项 required + 163 项 discover 测试均通过）。唯一 WARN 为 strict v2 报告 3 个 docs 相对链接（`../docs/...`），不影响任何数据/验收结论；完整日志见 `check.txt`，复核摘要见 `report.md`，机器可读清单见 `manifest.json`，产物校验和见 `checksums.txt`（6/6 通过）。
- 规范命令：`.venv/bin/python -B scripts/p2/build_strict_v2.py --run-id 20261230_1337 --config configs/p2/features_strict_v2.yaml` → exit 0，**156/156 检查、33/33 校验和、646.0s、training_runs=0**；聚焦测试 31/31、全量 discover 163/163 通过。见 [strict v2 报告](../results/p2/m2_strict_v2_20261230_1337/report.md)。
- 非规范过程记录（1312/1325/dev*）保留但不计入规范分母；v1 1127/1135、time v1 1134、raw 1058、old M2 1023 均未被修改。
- 当前关键哈希：`strict_v2.py cb6d4953…`、`build_strict_v2.py 4ebb4cd0…`、`strict_v2_fold_cache.py bc46ae48…`、`features_strict_v2.yaml 9409a051…`、`raw_observations.py 71d3d71a…`、`time_precision_v2.py ca4a0407…`、`time_precision_v2.yaml c0e1c58c…`（以 `manifest.json` 为准）。

## 7. 边界与下一步

1. **M3 正式训练**：用户已授权在本修复和独立复核后进入 M3。M3 预注册见 [configs/p2/m3_protocol.yaml](../configs/p2/m3_protocol.yaml)；采用 2 折批次分组 CV，15 候选（C0–C5）× 2 折 × 3 种子 = 90 次训练；OOF 704,192；所有模型共用键/支持，需满足预测键与逐类支持一致；选择规则保留严格 no-seed-zero 门槛。正式训练结果另见 docs/113（待产出）。
2. **未做**：M4 架构贡献/正式比较、M5 独立终评、M6 VM 移植；无独立终评数据；无新模型指标仍在 112 中。2 折批次分组 CV 共享 session/host/service，只能作为开发诊断，不能宣称独立验证。
3. **C5 范围**：M3 协议中 C5 host-addback 只实现 source-host 的因果行为特征；destination-host/edge-level 特征明确未实现、未声称。

## 8. 主要文件

- [111 号审计](111-P2严格隔离复核与评分图覆盖审计.md)
- [strict v2 报告](../results/p2/m2_strict_v2_20261230_1337/report.md)
- [time precision v2 报告](../results/p2/time_precision_v2_20261230_1308/report.md)
- [M3 fold cache manifest](../results/p2/m2_strict_v2_foldcache_20261230_1326/manifest.json)
- [独立复核 results/audit_111](../results/audit_111/)
- [features_strict_v2.yaml](../configs/p2/features_strict_v2.yaml)
- [strict_v2.py](../scripts/p2/strict_v2.py) · [build_strict_v2.py](../scripts/p2/build_strict_v2.py) · [strict_v2_fold_cache.py](../scripts/p2/strict_v2_fold_cache.py)
- [M3 protocol](../configs/p2/m3_protocol.yaml)
