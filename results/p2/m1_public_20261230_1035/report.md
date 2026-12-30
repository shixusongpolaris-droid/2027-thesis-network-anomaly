# P2 M1 数据审计与旧基线复算报告（公开集 CICIDS2017 五分类）

- run_id: `20261230_1035`
- 生成时间: 2026-12-30T10:31:21+08:00 → 2026-12-30T10:35:43+08:00
- 指南: `docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md`，2026-12-30 09:52 版，187 行，SHA-256 `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`
- 任务范围: P2 M1 公开 CICIDS2017 五分类数据审计 + 旧基线缓存复算；不含 VM 四分类 M1、不含 G0–G4 架构实现（由 p2-arch 负责）、不含模型重训练。
- 脚本: `scripts/p2/audit_data.py`（只读源文件；仅写入本结果目录）；本 run 的 protocol.json SHA-256 `ba1ef1ccf7c482ada0ae2368f2ede52e2a3383afbf36ef6d3e3fce559acaf1a2`
- 本轮重新训练: **否**（training_runs=0）。旧基线数字来自缓存混淆矩阵重算 + 冻结权重只读推理回放（inference-only replay）。

## 0. 完成项 / 反例 / 未完成项 / 下一步

**完成项**

1. 旧基线复算：135/43/106 窗、测试 280,401 流、种子 42/2027/3407；静态 GAT、时序 GAT 与 replay.json 的 36 行全部从混淆矩阵重算；39/39 组冻结权重推理回放与缓存混淆矩阵一致；53 个基线文件与 8 个原始文件 SHA-256 核对；文档 101/107A/98 引用数字在舍入容差内一致。
2. 数据清单/分组：每类独立日期、文件、原始活动标签、capture batch、主机、协议、服务数量；原始行号 record ID、会话 ID、采集批次 ID、匿名主机 ID 全部写入 `groups.csv`/`split.csv`/`capture_batches.csv`；标签来源、缺失、冲突、精确重复（原始 76 维及中位数填补后）、近重复/会话重叠、跨界流检查。
3. 冻结分组与切分图：`split.csv`、`groups.csv`、`split_diagram.md` 在任何后续训练前冻结；14 个历史分段、无跨 split 历史；首窗历史经反标准化核验为零。
4. 四张实验表（同类新活动、未来时间段、未见主机、未见服务）与 FTP→SSH 零样本可行性；独立终评缺口与开发集分组 CV 方案。
5. 可复现：`reproduce.sh`、`manifest.json`（输入/输出哈希、环境、命令、检查结果）、`checksums.txt`。

**反例 / 关键风险（详见 §4–§6）**

1. 测试集不是全局未来时间：83/106 个测试窗（87966 流）早于全局最后训练窗（2017-07-07 14:56:00）；切分是“按主导类活动留出”。
2. 无纯正常测试窗：106 个测试窗全部含攻击（≥20 条攻击流）；1,934 个纯正常分钟 / 1,694,593 流被筛除，因此无法从本切分估计正常流量误报率。
3. 训练/验证共享采集批次：{'BruteForce': ['cb01'], 'DoS/DDoS': [], 'Scan': [], 'WebAttack': ['cb05']}——BF、Web 的 train 与 val 在同一个连续 capture batch 内按时间切；验证不是批次独立估计。
4. 历史含标签驱动成分：历史只用已选窗口，按 file/dominant_6/split 变化或 >5min 间隔重置；reset 原因={'first_segment': 1, 'split_change': 2, 'split_change+gap_gt_5min': 5, 'file_change+dominant_change+split_change+gap_gt_5min': 3, 'gap_gt_5min': 2, 'file_change+dominant_change+gap_gt_5min': 1}；分段内被跳过的分钟 23 个（174424.0 流，其中攻击 150432.0 流）不进入历史。
5. 跨 split 重复/会话：原始 76 维精确重复组跨 split 5965 组/64843 行（填补后 5965 组/64843 行）；Flow ID 会话跨 split 18462 组/158251 行；这是行为/会话层面的重复，不是原始 record 跨集合（原始 record 574 重复=0）。
6. 跨界流：train→val 同文件时间跨界的流 525 条；train→test 0 条；val→test 0 条（详见 leakage_checks.json）。
7. FTP→SSH：训练/验证的 BF 全部为 FTP-Patator；SSH-Patator 只在测试；原始数据中 SSH-Patator 仅 1 个活动簇（1），无独立 SSH 活动可做验证/调阈值/适配。目标服务 22|6 在 train 窗口出现=True、在 val 窗口出现=True（若 True，端口 22 背景流参与服务节点/标准化/历史键）。
8. 独立终评数据缺失：现存 CIC-DDoS2019、CICIDS2018 improved 等均已被使用或任务/标签/schema 不同；详见 §7，结论明确写为 **“缺少独立终评数据”**。

**未完成项**

- VM 四分类 M1 分组/重复/泄漏审计不在本任务范围。
- 未重训任何模型；M2 去标签连续历史、M3 C0–C5、M4 G0–G4、M5 独立终评、M6 移植均未执行。
- 当前没有独立终评数据；“独立验证成功”不可宣称。

**下一步**

- 先按本审计冻结分组表；M2 重建“标签无关”的连续历史并处理跨界流/会话隔离，所有基线在新协议重训。
- 开发阶段只用 grouped CV（leave-one-capture-batch-out，pooled OOF），并在看候选成绩前把规则写入 protocol。
- 若需独立终评：优先补新采集批次（跨日期/主机/服务、含独立 SSH 活动与纯正常背景）；否则继续保持“缺少独立终评数据”。

## 1. 结论摘要

### 1.1 旧基线复算（缓存重算，不重训）

- 窗口数：train/val/test = 135/43/106；测试流 = 280,401；测试真实类支持 = [136810, 9024, 128027, 5897, 643]（Normal/Scan/DoS-DDoS/BruteForce/WebAttack）。
- 缓存重算：`results/audit_101/static.json` 3 行 + `results/audit_101/replay.json` 36 行，全部与缓存 accuracy / Macro-F1 在 1e-9 内一致；静态/时序混淆矩阵与 `activity_holdout_metrics.json` 逐格一致；E2-baseline 的 val/test 与 `E2-baseline/metrics.json`、`per_seed_comparison.csv` 一致。
- 冻结权重推理回放：39/39 组权重（39 组 = 3 static + 15 E2/E3 + 18 ablation + 3 XGB；其中 E2-baseline 与 full_hetero 为重复基线对照）全部复现缓存混淆矩阵；权重文件 SHA-256 全部匹配；E2-baseline 重训权重与 `activity_clock/activity/temporal_*.pt` 逐 tensor 最大差 0.0。
- 因此在本任务定义的“缓存重算 + 冻结权重推理”层面，**没有发现数值不一致**；静态 vs 时序的显著差异来自输入协议（+23 维历史特征）与分别训练/选模，不是重算误差，也不能单独归因于架构。

### 1.2 静态 vs 时序 GAT（3 种子测试，固定五类 Macro-F1）

| model | seed | accuracy | macro_f1_fixed5 | BF_recall | DoS_recall | Web_recall |
|---|---|---|---|---|---|---|
| static | 42 | 0.5211 | 0.5111 | 0.00% | 0.00% | 93.16% |
| static | 2027 | 0.5214 | 0.5166 | 0.00% | 0.00% | 96.89% |
| static | 3407 | 0.5195 | 0.3999 | 0.00% | 0.00% | 93.16% |
| E2-baseline | 42 | 0.9686 | 0.7566 | 0.00% | 98.09% | 96.89% |
| E2-baseline | 2027 | 0.9202 | 0.6019 | 1.29% | 87.10% | 100.00% |
| E2-baseline | 3407 | 0.5223 | 0.5382 | 1.29% | 0.00% | 100.00% |

- 静态 GAT：Accuracy 52.06%，Macro-F1 0.4759 ± 0.0659（最差 0.3999）。
- 时序 GAT：Accuracy 80.37%，Macro-F1 0.6322 ± 0.1123（最差 0.5382）。
- 3 种子配对差：ΔAccuracy 均值 0.2831，ΔMacro-F1 均值 0.1564；三个种子均时序更高：accuracy=True，macro=True。

### 1.3 数据分组/泄漏结论（摘要）

- 284 窗 = 307 个 7 类入选窗去掉 23 个 Botnet 窗（26,436 流）；覆盖全量 2,830,540 流的 24.90%、2,454 分钟的 11.57%；全部选中窗满足 Normal≥20、攻击≥20、总流≤15,000。
- 选中窗前 5 类流：train 201,720 / val 222,617 / test 280,401；Normal 流只出现在混合攻击窗中。
- 采集批次：12 个（BF 2 / DoS/DDoS 3 / Scan 5 / WebAttack 2）；BF、WebAttack 的 train/val 共享同一批；所有类的 test 批与 train/val 批不重叠。
- 原始 record ID 跨 split 重复 = 0；窗口跨 split 重复 = 0；历史分段跨 split = 0。
- 精确 76 维重复：原始 12368 组 / 125476 行，跨 split 5965 组 / 64843 行；中位数填补后 12368 组 / 125476 行，跨 split 5965 组 / 64843 行。
- Flow ID 会话：282,648 组，跨 split 18,462 组 / 158,251 行；端点-服务组跨 split 3,614 组 / 387,164 行。

## 2. 方法、口径与证据边界

### 2.1 输入与版本

- 固定切分：`results/activity_clock/activity/split_manifest.csv`（284 窗）；逐流映射：`results/activity_clock/activity/rows.csv.gz`（704,738 行，原始 `file` + 原始 CSV 记录序号 `record`）。
- 旧缓存：`results/audit_101/static.json`、`results/audit_101/replay.json`、`results/activity_clock/activity/activity_holdout_metrics.json`、`results/activity_repair/20261229_2325/E2-baseline/metrics.json`、`.../per_seed_comparison.csv`。
- 冻结图/权重：`results/activity_clock/activity/graphs.pt`（SHA-256 4c507fae...）、`static_*.pt`、`temporal_*.pt`、`results/activity_repair/20261229_2325/*`、`results/activity_repair/20261229_2335_hetero_ablation/*`、`results/p0_4_xgb/20261229_2345/*`。
- 时间校正：`results/activity_clock/time_map.csv` 对 99/284 窗加 12h（周二 SSH、周五下午 Scan/DDoS），185 窗不变；依据官方日程，**非逐包确认**。校正后 83 个测试窗早于全局最后训练窗。
- 标签来源：CICIDS2017 `TrafficLabelling` 原始 CSV 的逐流 `Label` 列；映射 `datasets/CICIDS2017_clean/label_mapping.csv`；`DoS`+`DDoS`→`DoS/DDoS`；无包级人工复核。

### 2.2 重算 vs 重训（严格区分）

| 工作 | 本轮是否执行 | 说明 |
|---|---|---|
| 从缓存 5×5 混淆矩阵重算 accuracy/每类 P/R/F1/Macro-F1 | 是 | 纯数值重算；公式与 `results/activity_repair/20261229_2325` 的 canonical `read_metric` 一致（固定五类；缺失类 recall=NA） |
| 冻结权重推理回放 | 是（若 `--skip-weight-replay` 未设置） | 只 `load_state_dict`/`load_model` + forward；CPU；无 optimizer/backward；不改变权重 |
| 重新训练 | **否** | training_runs=0；旧 0.6322 等仅作为历史参照与回归基线 |
| 重新生成图/缩放器/历史 | **否** | 使用冻结 `graphs.pt`；M2 才重建历史 |

### 2.3 分层定位（数据 / 预处理 / 权重 / 推理 / 指标）

- **数据层**：39 组缓存混淆矩阵的测试分母均为 106 窗 / 280,401 流，行和 = [136810, 9024, 128027, 5897, 643]；训练 135 窗 / 201,720 流、验证 43 窗 / 222,617 流；未发现样本数或支持数不一致。
- **预处理层**：静态输入 76 维；时序输入 76+23=99 维；同一 `graphs.pt`（SHA-256 4c507fae...）与 train-only scaler。静态 vs 时序的差异是输入协议差异 + 分别训练，不是预处理实现不一致。历史为 selected-only、按 file/dominant_6/split/gap>5min 重置（标签驱动，见 §5）。
- **权重层**：静态 3 组、E2/E3 15 组、消融 18 组、XGB 3 组，共 39 组冻结权重文件 hash 全部匹配。E2-baseline 重训权重与冻结 `activity_clock/activity/temporal_*.pt` 逐 tensor 相等（最大差 0.0），但文件 SHA-256 不同（序列化元数据差异，不影响权重）；E2-baseline 与 ablation `full_hetero` 为两次独立训练但测试混淆矩阵完全相同（重复基线对照，不能算两次独立证据）。
- **推理层**：冻结权重在 CPU 上对 `graphs.pt` 测试 split 的推理回放全部复现缓存混淆矩阵（详见 `weight_replay.json`）。G0 新架构与新实现的逐流对齐由 p2-arch 按指南 §7 单独验收，本报告不做 G0 新接口对比。
- **指标层**：固定五类 Macro-F1（缺失类计 0）、present Macro-F1（只对真实出现类）、legacy union 口径在本次测试集上相等（五类均有支持）；静态/时序每类 P/R/F1/support 与缓存逐项一致（≤1e-9）。旧 global 切分缺类时口径差异很大（docs/98/101），不能混用。

## 3. 旧基线复算明细

### 3.1 三种子逐类（测试，280,401 流）

取时序 E2-baseline 三种子；完整逐类数值见 `baseline_recompute.csv`（含 static 与 replay 全部模型）。

**seed 42**（acc 0.9686，Macro-F1 0.7566，BF 命中 0/5897，DoS 命中 125586/128027）

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Normal | 0.9451 | 0.9970 | 0.9703 | 136810 |
| Scan | 0.9718 | 0.9951 | 0.9833 | 9024 |
| DoS/DDoS | 0.9967 | 0.9809 | 0.9888 | 128027 |
| BruteForce | 0.0000 | 0.0000 | 0.0000 | 5897 |
| WebAttack | 0.7426 | 0.9689 | 0.8408 | 643 |

**seed 2027**（acc 0.9202，Macro-F1 0.6019，BF 命中 76/5897，DoS 命中 111507/128027）

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Normal | 0.9430 | 0.9998 | 0.9706 | 136810 |
| Scan | 0.9971 | 1.0000 | 0.9986 | 9024 |
| DoS/DDoS | 1.0000 | 0.8710 | 0.9310 | 128027 |
| BruteForce | 1.0000 | 0.0129 | 0.0254 | 5897 |
| WebAttack | 0.0437 | 1.0000 | 0.0837 | 643 |

**seed 3407**（acc 0.5223，Macro-F1 0.5382，BF 命中 76/5897，DoS 命中 0/128027）

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Normal | 0.5053 | 0.9994 | 0.6712 | 136810 |
| Scan | 0.9907 | 1.0000 | 0.9953 | 9024 |
| DoS/DDoS | 0.0000 | 0.0000 | 0.0000 | 128027 |
| BruteForce | 1.0000 | 0.0129 | 0.0254 | 5897 |
| WebAttack | 0.9984 | 1.0000 | 0.9992 | 643 |

### 3.2 模型汇总（3 种子均值 ± 样本标准差；最差种子）

| model | n | acc mean | Macro-F1 mean | std | worst | BF recall | DoS recall |
|---|---|---|---|---|---|---|---|
| static hetero GAT (76-dim, 3 seeds) | 3 | 52.06% | 0.4759 | 0.0659 | 0.3999 | 0.00% | 0.00% |
| temporal hetero GAT (99-dim, 3 seeds) | 3 | 80.37% | 0.6322 | 0.1123 | 0.5382 | 0.86% | 61.73% |
| ablation full_hetero retrain (3 seeds) | 3 | 80.37% | 0.6322 | 0.1123 | 0.5382 | 0.86% | 61.73% |
| ablation shared_params | 3 | 65.66% | 0.6053 | 0.1464 | 0.5161 | 0.47% | 30.20% |
| ablation homogeneous | 3 | 52.19% | 0.4331 | 0.0622 | 0.3617 | 7.98% | 1.78% |
| ablation no_host | 3 | 65.00% | 0.4873 | 0.1283 | 0.3636 | 11.24% | 29.00% |
| ablation no_service | 3 | 65.81% | 0.4835 | 0.0960 | 0.3743 | 0.00% | 42.63% |
| E3-flow-mlp (hidden 128) | 3 | 89.60% | 0.5444 | 0.0652 | 0.4775 | 0.45% | 83.76% |
| ablation mlp_flow_only (hidden 64) | 3 | 84.43% | 0.5030 | 0.0817 | 0.4138 | 0.20% | 71.57% |
| E3-service-zero (service attrs zeroed) | 3 | 86.53% | 0.6925 | 0.0874 | 0.6386 | 0.43% | 75.34% |
| E2-shuffle training-order shuffled | 3 | 76.74% | 0.7242 | 0.1639 | 0.5352 | 32.42% | 57.32% |
| E3-no-service-edge (flow-service edges removed) | 3 | 65.81% | 0.4835 | 0.0960 | 0.3743 | 0.00% | 42.63% |
| XGBoost (99-dim) | 3 | 82.15% | 0.5610 | 0.1291 | 0.4495 | 0.27% | 66.21% |

- 文档 101/107A/98 引用数字共比对 55 项；舍入容差内不一致 0 项。
- 说明：表中的 E3-service-zero 0.6925、E2-shuffle 0.7242、E2-shuffle BF 32.42% 等均来自已观察测试集；docs/101 明确指出测试集已反复观察，只能作为后续假设，不能据此换权重或宣称泛化。
- 依赖版本：见 `manifest.json` 的 environment；本次在仓库 `.venv` 下运行。

### 3.3 缓存一致性检查

- 从缓存混淆矩阵重算 accuracy/Macro-F1 与缓存值的最大绝对差：accuracy 0.000e+00，Macro-F1 1.110e-16。
- 静态/时序每类 P/R/F1/support 与 `activity_holdout_metrics.json` 对比最大绝对差 ≤1e-9；`activity_holdout_runs.csv` 与 metrics 一致；`E2-baseline/per_seed_comparison.csv` 一致。
- E2-baseline val（43 窗 / 222,617 流）与 `E2-baseline/metrics.json` 重算一致（val Macro-F1：seed42=0.7521，seed2027=0.9716，seed3407=0.6973）。

## 4. 数据清单、分组与切分

### 4.1 每类独立日期 / 文件 / 活动 / 批次 / 主机 / 服务

按流级真实类统计（Normal 无自身主导窗，仅作为混合窗背景）；日期为校正后时间。

| class | split | dominant windows | class flows | dates | files | activities | batches | src hosts | dst hosts | services | protocols |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Normal | train | 135 | 166283 | 4 | 4 | BENIGN | cb01,cb03,cb05,cb07,cb08,cb09 | 4265 | 5367 | 14637 | 3 |
| Normal | val | 43 | 45151 | 4 | 4 | BENIGN | cb01,cb04,cb05,cb10 | 1881 | 2299 | 8487 | 3 |
| Normal | test | 106 | 136810 | 3 | 4 | BENIGN | cb02,cb06,cb11,cb12 | 3050 | 3833 | 26053 | 3 |
| Scan | train | 10 | 16209 | 1 | 1 | PortScan | cb07,cb08,cb09 | 1 | 1 | 998 | 2 |
| Scan | val | 3 | 11036 | 1 | 1 | PortScan | cb10 | 1 | 1 | 999 | 2 |
| Scan | test | 2 | 9024 | 1 | 1 | PortScan | cb11 | 1 | 1 | 999 | 2 |
| DoS/DDoS | train | 41 | 11286 | 1 | 1 | DoS slowloris,DoS Slowhttptest | cb03 | 1 | 1 | 1 | 1 |
| DoS/DDoS | val | 24 | 164962 | 1 | 1 | DoS Hulk,DoS GoldenEye | cb04 | 1 | 1 | 1 | 1 |
| DoS/DDoS | test | 21 | 128027 | 1 | 1 | DDoS | cb12 | 2 | 2 | 4 | 1 |
| BruteForce | train | 52 | 6703 | 1 | 1 | FTP-Patator | cb01 | 1 | 1 | 1 | 1 |
| BruteForce | val | 10 | 1233 | 1 | 1 | FTP-Patator | cb01 | 1 | 1 | 1 | 1 |
| BruteForce | test | 63 | 5897 | 1 | 1 | SSH-Patator | cb02 | 1 | 1 | 1 | 1 |
| WebAttack | train | 32 | 1239 | 1 | 1 | Web Attack - Brute Force | cb05 | 1 | 1 | 1 | 1 |
| WebAttack | val | 6 | 235 | 1 | 1 | Web Attack - Brute Force | cb05 | 1 | 1 | 1 | 1 |
| WebAttack | test | 20 | 643 | 1 | 1 | Web Attack - XSS | cb06 | 1 | 1 | 1 | 1 |

- 独立日期数（真实类流）：Normal: 4；Scan: 1；DoS/DDoS: 2；BruteForce: 1；WebAttack: 1。
- 独立 capture batch 数：BruteForce: 2；DoS/DDoS: 3；Scan: 5；WebAttack: 2；Normal 无独立窗口，跨全部批次。
- 每类原始活动（完整计数见 `activity_selection.csv`、`data_inventory.csv`）：
  - Normal: ['BENIGN']
  - Scan: ['PortScan']
  - DoS/DDoS: ['DDoS', 'DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest', 'DoS slowloris']
  - BruteForce: ['FTP-Patator', 'SSH-Patator']
  - WebAttack: ['Web Attack - Brute Force', 'Web Attack - XSS']

### 4.2 capture batch 与切分图

`split_diagram.md` 给出逐类逐批时间线。`capture_batches.csv` 给出每批文件、日期、raw/corrected 时间、窗数、流数、类支持、split 归属、活动。要点：

- cb01 BruteForce Tuesday raw 07-04 09:19–07-04 10:20 → corrected 07-04 09:19–07-04 10:20；62 窗 / 91006 流；splits={'train': 52, 'val': 10}
- cb02 BruteForce Tuesday raw 07-04 02:09–07-04 03:11 → corrected 07-04 14:09–07-04 15:11；63 窗 / 73215 流；splits={'test': 63}
- cb03 DoS/DDoS Wednesday raw 07-05 09:48–07-05 10:37 → corrected 07-05 09:48–07-05 10:37；41 窗 / 58951 流；splits={'train': 41}
- cb04 DoS/DDoS Wednesday raw 07-05 10:46–07-05 11:19 → corrected 07-05 10:46–07-05 11:19；24 窗 / 191318 流；splits={'val': 24}
- cb05 WebAttack Thursday-Morning-WebAttacks raw 07-06 09:22–07-06 09:59 → corrected 07-06 09:22–07-06 09:59；38 窗 / 43370 流；splits={'train': 32, 'val': 6}
- cb06 WebAttack Thursday-Morning-WebAttacks raw 07-06 10:16–07-06 10:35 → corrected 07-06 10:16–07-06 10:35；20 窗 / 14751 流；splits={'test': 20}
- cb07 Scan Friday-Afternoon-PortScan raw 07-07 01:55–07-07 02:00 → corrected 07-07 13:55–07-07 14:00；5 窗 / 4896 流；splits={'train': 5}
- cb08 Scan Friday-Afternoon-PortScan raw 07-07 02:14–07-07 02:15 → corrected 07-07 14:14–07-07 14:15；2 窗 / 1977 流；splits={'train': 2}
- cb09 Scan Friday-Afternoon-PortScan raw 07-07 02:51–07-07 02:56 → corrected 07-07 14:51–07-07 14:56；3 窗 / 17407 流；splits={'train': 3}
- cb10 Scan Friday-Afternoon-PortScan raw 07-07 03:08–07-07 03:10 → corrected 07-07 15:08–07-07 15:10；3 窗 / 15412 流；splits={'val': 3}
- cb11 Scan Friday-Afternoon-PortScan raw 07-07 03:22–07-07 03:23 → corrected 07-07 15:22–07-07 15:23；2 窗 / 12320 流；splits={'test': 2}
- cb12 DoS/DDoS Friday-Afternoon-DDos raw 07-07 03:56–07-07 04:16 → corrected 07-07 15:56–07-07 16:16；21 窗 / 180115 流；splits={'test': 21}

### 4.3 标签来源、缺失、冲突

- 清洗级：原始 3,119,345 行，有效 2,830,743，清洗删除完全重复 203 行，clean 2,830,540 行；原始空 Label/Flow ID 行 288,602（WebAttacks 脏行）。
- 选中行逐条回查原始 CSV Label：缺失 0，映射未知 0，raw label→五类与 `y` 不一致 0 行。
- `dominant_6` 与窗内四类攻击 argmax 不一致窗口 = 0；`dominant_6` 不是全部流多数类的窗口 = 238/284（Normal 流常多于主导攻击类，属正常现象，但说明窗标签=最大攻击类，不是整体多数类）。
- 重复特征向量标签冲突：原始 76 维 7 组（跨 split 4 组）；填补后 7 组（跨 split 4 组）。
- 缺失/非有限特征（选中行复算，按 split）：{"train": {"Flow Bytes/s": 156, "Flow Packets/s": 156}, "val": {"Flow Bytes/s": 737, "Flow Packets/s": 737}, "test": {"Flow Bytes/s": 60, "Flow Packets/s": 60}}（与 fit_scope 一致）。
- 数据质量：Flow Duration 非有限 0 行、负值 21 行（保留在冻结输入中；负时长不会计为跨界流）。
- 缺失列统计（来自 fit_scope 与原始复算一致）：`{"train": {"Flow Bytes/s": 156, "Flow Packets/s": 156}, "val": {"Flow Bytes/s": 737, "Flow Packets/s": 737}, "test": {"Flow Bytes/s": 60, "Flow Packets/s": 60}}`；仅 Flow Bytes/s、Flow Packets/s 存在非有限值，使用训练中位数填补（`fallback_zero=[]`）。

### 4.4 筛窗/标签驱动的选择效应

- 入选规则（沿用 docs/94 审计）：7 类并集 Normal≥20 且 某攻击类≥20 且 总流≤15000；`dominant = max attack class`。5 类协议再排除 Botnet 23 窗 / 26,436 流。
- 入选 284/2454 分钟（11.57%），704,738/2,830,540 流（24.90%）；未入选 2170 分钟 / 2,125,802 流。
- 纯正常分钟 1934 个 / 1,694,593 流全部被筛除；有攻击记录分钟 520 个，其中入选 7 类 307、未入选 213；5 类入选窗全部含攻击（纯正常 0）。
- 测试集：106 窗全部含攻击（见 window_selection.json），纯正常测试窗 = 0；测试 Normal 支持 136,810（48.8%），攻击 143,591。 -> **无法估计正常日误报率**；Normal 仅为条件于攻击窗的背景。
- 选中窗口实际范围：normal 流最小 150、攻击流最小 20、总流范围 234–14895，符合规则阈值。
- 原始活动选中覆盖率（`activity_selection.csv`）显示各攻击子类被筛掉的比例；PortScan、DDoS 等大活动并非全部进入 5 类活动留出，进一步说明该测试集不是攻击全集/全天代表样本。

### 4.5 精确重复、近重复与会话/批次分组

- 原始 76 维精确重复：12368 组 / 125476 行；跨 split 5965 组 / 64843 行 / 10374808 跨 split 对；跨 split 行分布 {'test': 18062, 'train': 30665, 'val': 16116}；跨 split 组按 pair {'test|train': 4012, 'test|val': 1678, 'train|val': 2565}。
- 训练中位数填补后精确重复：12368 组 / 125476 行；跨 split 5965 组 / 64843 行。填补只在 Flow Bytes/s、Flow Packets/s 两列产生额外相同值，不能把填补诱导重复当作共享观测。
- 定义与限制：精确重复=76 维原始特征逐值相等（非有限统一为缺失哨兵）；不等于共享原始 record/Flow ID。原始 record ID（file+record）共 704,738 个、跨 split 重复 0；窗口跨 split 重复 0。
- Flow ID 会话（file+Flow ID）：282,648 组；跨 split 18,462 组 / 158,251 行（train=39331, val=103741, test=15179）；组内标签冲突 2632 组。
- 端点-服务组（file+src+dst+dst_port+proto）：98,797 组；跨 split 3,614 组 / 387,164 行。
- 处理建议：不删除正常重复流；对跨 split 特征重复/会话重叠做敏感性分析（按组去重、按组加权、group-held-out）。顶层泄漏结论见 §5 与 `leakage_checks.json`。

## 5. 交集/泄漏检查

- 结构断言：55 项中失败 0 项（详见 `leakage_checks.json` 的 assertions；失败项会自动列在 manifest 的 failed_checks）。
- 关键断言结果：
  - `split_windows`: PASS — window counts equal 135/43/106（actual={"train": 135, "test": 106, "val": 43}）
  - `split_flows`: PASS — flow totals per split equal 201720/222617/280401（actual={"test": 280401, "train": 201720, "val": 222617}）
  - `rows_unique_file_record`: PASS — original record IDs (file,record) are unique（actual=0）
  - `rows_window_counts_match_manifest`: PASS — rows per window equal split_manifest.flows（actual=0）
  - `segments_cross_split`: PASS — no frozen history segment crosses train/val/test（actual=0）
  - `test_support_expected`: PASS — test class supports equal [136810,9024,128027,5897,643]（actual=[136810, 9024, 128027, 5897, 643]）
  - `dominant6_is_argmax_attack`: PASS — dominant_6 equals argmax over four attack classes in every selected window（actual=0）
  - `history_first_window_zero`: PASS — first window of every segment has zero raw history counts, last_gap=61 and gap_cv=0 after inverse standardization（actual={"n_first_windows": 14, "n_rows": 48873, "max_abs_log_dev": 1.7732966917094473e-07, "last_gap_range": [60.99999927225515, 60.99999969831657], "max_abs_gap_cv": 4.947368209551328e-0）
  - `missing_counts_match_fit_scope`: PASS — non-finite counts per feature/split equal fit_scope.missing nonzero entries（actual={"train": {"Flow Bytes/s": 156, "Flow Packets/s": 156}, "val": {"Flow Bytes/s": 737, "Flow Packets/s": 737}, "test": {"Flow Bytes/s": 60, "Flow Packets/s": 60}}）
  - `median_matches_stats`: PASS — train median imputation values (incl. fallback) equal preprocess_stats.npz（actual={"median_max_abs_diff": 0.0, "fallback_equal": true}）
  - `flow_scaler_matches_stats`: PASS — train-only flow mean/scale recomputed from raw equal preprocess_stats.npz（actual={"mean_max_abs_diff": 0.0, "scale_max_abs_diff": 0.0}）
  - `test_batches_independent_of_train_val`: PASS — test capture batches are disjoint from train/val capture batches for every attack class（actual={"BruteForce": [], "DoS/DDoS": [], "Scan": [], "WebAttack": []}）
  - `window_selection_284`: PASS — selected 5-class windows = 284, flows = 704,738（actual=[284, 704738]）

### 5.1 违规/风险清单（violations）

- **V-DUP-RAW** [warning] 5965 exact 76-dim raw-feature duplicate groups (64843 rows) span splits
  - 影响：Not proof of shared raw records; behavioural duplicates / repeated benign patterns across splits. Report sensitivity analysis; do not delete benign flows without evidence.
- **V-DUP-FILLED** [warning] 5965 exact duplicate groups after train-median imputation span splits; imputation can create extra collisions in Flow Bytes/s and Flow Packets/s
  - 影响：Same caveat as V-DUP-RAW; imputation-induced duplicates should be reported separately and not treated as shared observations.
- **V-SESSION** [warning] 18462 Flow-ID session groups span splits (158251 rows; test rows 15179, val rows 103741)
  - 影响：Same bidirectional 5-tuple appears in more than one split; could be repeated flows on the same tuple over time. Must be grouped or isolated for group-held-out/streaming protocols; for random splits it is direct session overlap.
- **V-ENDPOINT-SERVICE** [warning] 3614 (file,src,dst,dst_port,protocol) endpoint-service groups span splits (387164 rows)
  - 影响：Repeated communication on the same endpoint/service across splits; treat as near-duplicate grouping / sensitivity analysis.
- **V-BOUNDARY** [info] Some flows starting in an earlier split overlap later-split window time spans in the same capture file (see cross_boundary_flows)
  - 影响：Temporal continuity across split boundaries; the start-time assignment keeps rows disjoint, but streaming protocols should isolate/reset cross-boundary flows and history.
- **V-BATCH-TRAINVAL** [warning] train and val share a capture batch for classes: ['BruteForce', 'WebAttack']
  - 影响：Validation is temporally forward within the same contiguous capture batch; it is not batch-independent. Grouped CV must merge these windows into one fold; current val is not an independent-activity estimate for these classes.
- **V-NOT-GLOBAL-FORWARD** [warning] 83 test windows (87966 flows) start before the global last train window (2017-07-07 14:56:00)
  - 影响：Split is per-dominant-class chronological holdout, not a global future-time holdout. Cross-class time leakage is not claimed; global future-time table is not directly supported by this split.
- **V-NO-PURE-NORMAL** [warning] 0/106 test windows are pure-normal; every selected window requires attack>=20 and Normal>=20
  - 影响：Normal-class flows only appear as mixed-window background. Cannot estimate normal-only false positive rate / daily false alarms from this split; test normal composition is conditional on attacks.
- **V-HISTORY-LABEL-DRIVEN** [warning] history is selected-only and resets on file/dominant_6/split/gap: reset reasons={'first_segment': 1, 'split_change': 2, 'split_change+gap_gt_5min': 5, 'file_change+dominant_change+split_change+gap_gt_5min': 3, 'gap_gt_5min': 2, 'file_change+dominant_change+gap_gt_5min': 1}; within-segment omitted minutes=23 (174424.0 flows, 150432.0 attack flows)
  - 影响：Label-derived dominant_6 and split boundaries affect model-visible history; M2 must rebuild label-free continuous history. Current temporal gains cannot be attributed solely to architecture.
- **V-NO-INDEPENDENT-SSH** [warning] only one SSH-Patator activity cluster exists in raw data (1 cluster; SSH total=5897, selected=5897); test is the only SSH activity
  - 影响：No independent SSH activity for validation, adaptation or threshold tuning; zero-shot FTP->SSH can only be reported as a single held-out activity with confounding by service/daypart, not as independently validated transfer.
- **V-SSH-SERVICE-IN-TRAIN** [warning] target service 22|6 appears in train/val window traffic (background flows), so port 22 participates in service-node features/scaler/history keys even though SSH-Patator labels are absent
  - 影响：Strict zero-shot target-service exclusion is not satisfied at the service-feature/scaler level; target service participates in normalization and graph construction through background SSH traffic.
- **V-NEGATIVE-DURATION** [info] 21 selected flows have negative raw Flow Duration (retained by the frozen build)
  - 影响：Data-quality caveat for flow_end / boundary analysis; these rows cannot cross a later boundary after start+negative duration. They remain in the frozen inputs and must not be silently dropped when comparing to cached metrics.
- **V-TEST-OBSERVED** [info] The 106-window test set has been observed repeatedly (docs/98, 99, 100, 101, 107A); model selection and feature hypotheses were informed by it
  - 影响：Treat test as a development regression set. It is not independent final-evaluation data; no independent success may be claimed.

### 5.2 跨界流与历史上下文

- train->val: 同文件 A 流 201,720，与 B 窗口时间重叠 525（0.26%）；明细 [('Friday', 24280, 0), ('Thursday', 36552, 168), ('Tuesday', 81937, 357), ('Wednesday', 58951, 0)]
- train->test: 同文件 A 流 142,769，与 B 窗口时间重叠 0（0.00%）；明细 [('Friday', 24280, 0), ('Thursday', 36552, 0), ('Tuesday', 81937, 0)]
- val->test: 同文件 A 流 31,299，与 B 窗口时间重叠 0（0.00%）；明细 [('Friday', 15412, 0), ('Thursday', 6818, 0), ('Tuesday', 9069, 0)]
- 历史分段：14 段，跨 split 段 0；每 split 首窗数 {'train': 6, 'val': 4, 'test': 4}；测试首窗历史为零的窗口 4 个；测试窗中有历史窗口 102/106（仅来自测试集更早的已选窗）。
- 分段内被跳过分钟（未选但处于段内，gaps≤5min）：23 分钟 / 174424.0 流（攻击 150432.0 流）；这些流量不进入历史特征，是 selected-only 的直接效应。
- 首窗历史反算核验：{"n_first_windows": 14, "n_rows": 48873, "max_abs_log_dev": 1.7732966917094473e-07, "last_gap_range": [60.99999927225515, 60.99999969831657], "max_abs_gap_cv": 4.947368209551328e-09, "passed": true, "method": "inverse z-score using preprocess_stats temporal_mean/scale; log1p count/windows/extra_sum/streak expected 0; last_gap expected 61; gap_cv expected 0"}
- 训练特征零均值核验（train-only 标准化）：{"flow": 1.641107461245883e-08, "temporal": 1.4546841247058591e-08, "host": 6.414034415924422e-09, "service": 1.0336380430434393e-08}；std 范围 {"flow": {"min": 0.0, "max": 1.000000032062486, "n": 201720}, "temporal": {"min": 0.9999999802959403, "max": 1.00000002100468, "n": 201720}, "host": {"min": 0.9999999980160955, "max": 1.0000000026717877, "n": 27097}, "service": {"min": 1.0000000000182394, "max": 1.0000000087868632, "n": 31733}}

### 5.3 主机/服务重叠与可见性

| class | test seen-any-host share | test seen-src share | test seen-dst share | attack dst hosts | attack top-dst share | attack src hosts | test new services | V(split,service) | V(split,date) | V(split,activity) |
|---|---|---|---|---|---|---|---|---|---|---|
| Normal | 1.000 | 0.967 | 0.938 | NA | NA | NA | 15801 | 0.377 | 0.429 | NA |
| Scan | 1.000 | 1.000 | 1.000 | 1 | 1.000 | 1 | 0 | 0.055 | NA | NA |
| DoS/DDoS | 1.000 | 1.000 | 1.000 | 2 | 1.000 | 2 | 3 | 0.003 | 1.000 | 1.000 |
| BruteForce | 1.000 | 1.000 | 1.000 | 1 | 1.000 | 1 | 1 | 1.000 | NA | 1.000 |
| WebAttack | 1.000 | 1.000 | 1.000 | 1 | 1.000 | 1 | 0 | NA | NA | 1.000 |

- 结论：现有切分不是未见主机；攻击流目的端高度集中（见 attack dst hosts/top-dst share），将所有端点或目标主机留出会移除类内大部分流量；服务与日期/活动强绑定（BruteForce 服务 21 vs 22 与 FTP/SSH、上下午绑定），结论只能限于该组合。

## 6. 四张实验表与 FTP→SSH 零样本

### 6.1 同类新活动

| class | status | train | val | test | confounds | notes |
|---|---|---|---|---|---|---|
| Normal | not_applicable | activities=['BENIGN'] batches=['cb01', 'cb03', 'cb05', 'cb07', 'cb08', 'cb09'] | activities=['BENIGN'] batches=['cb01', 'cb04', 'cb05', 'cb10'] | activities=['BENIGN'] batches=['cb02', 'cb06', 'cb11', 'cb12'] | class label / capture file / time; see confounding section | Normal has no own selected windows; Normal-only minutes are all excluded (1,934 pure-normal minutes / 1,694,593 flows unselected). Normal appears only as background inside attack-containing windows. |
| Scan | partial_new_episode_same_coarse_activity_development_only | activities=['PortScan'] batches=['cb07', 'cb08', 'cb09'] | activities=['PortScan'] batches=['cb10'] | activities=['PortScan'] batches=['cb11'] | class label / capture file / time; see confounding section | test is a separate capture batch with the same raw activity label set (['PortScan']); new batch, same coarse activity family; already observed test, not independent. |
| DoS/DDoS | not_same_type_cross_activity_or_service | activities=['DoS Slowhttptest', 'DoS slowloris'] batches=['cb03'] | activities=['DoS GoldenEye', 'DoS Hulk'] batches=['cb04'] | activities=['DDoS'] batches=['cb12'] | class label / capture file / time; see confounding section | test raw activities ['DDoS'] are disjoint from train activities ['DoS Slowhttptest', 'DoS slowloris']; not a same-type new-activity holdout. |
| BruteForce | not_same_type_cross_activity_or_service | activities=['FTP-Patator'] batches=['cb01'] | activities=['FTP-Patator'] batches=['cb01'] | activities=['SSH-Patator'] batches=['cb02'] | class label / capture file / time; see confounding section | test raw activities ['SSH-Patator'] are disjoint from train activities ['FTP-Patator']; not a same-type new-activity holdout. |
| WebAttack | not_same_type_cross_activity_or_service | activities=['Web Attack - Brute Force'] batches=['cb05'] | activities=['Web Attack - Brute Force'] batches=['cb05'] | activities=['Web Attack - XSS'] batches=['cb06'] | class label / capture file / time; see confounding section | test raw activities ['Web Attack - XSS'] are disjoint from train activities ['Web Attack - Brute Force']; not a same-type new-activity holdout. |

### 6.2 未来时间段

| class | status | train | val | test | confounds | notes |
|---|---|---|---|---|---|---|
| Normal | not_separately_constructible | dates=['2017-07-04', '2017-07-05', '2017-07-06', '2017-07-07'] | dates=['2017-07-04', '2017-07-05', '2017-07-06', '2017-07-07'] | dates=['2017-07-04', '2017-07-06', '2017-07-07'] | per-dominant-class chronological holdout only; not global forward; service/date/host confounding | Normal flows are background in all windows; no Normal-dominant forward holdout exists in this split. Global pure-normal minutes are excluded. |
| Scan | partial_within_day_forward_only | dates=['2017-07-07'] | dates=['2017-07-07'] | dates=['2017-07-07'] | per-dominant-class chronological holdout only; not global forward; service/date/host confounding | within-class train<val<test in corrected time, but all splits share date(s) ['2017-07-07']; same-day forward only, not a future-date holdout; already observed. |
| DoS/DDoS | partial_forward_cross_date_development_only | dates=['2017-07-05'] | dates=['2017-07-05'] | dates=['2017-07-07'] | per-dominant-class chronological holdout only; not global forward; service/date/host confounding | within-class train<val<test in corrected time and test introduces date(s) ['2017-07-07']; already observed; subtype/activity may differ (['DDoS'] vs ['DoS Slowhttptest', 'DoS slowloris']). |
| BruteForce | partial_within_day_forward_only | dates=['2017-07-04'] | dates=['2017-07-04'] | dates=['2017-07-04'] | per-dominant-class chronological holdout only; not global forward; service/date/host confounding | within-class train<val<test in corrected time, but all splits share date(s) ['2017-07-04']; same-day forward only, not a future-date holdout; already observed. |
| WebAttack | partial_within_day_forward_only | dates=['2017-07-06'] | dates=['2017-07-06'] | dates=['2017-07-06'] | per-dominant-class chronological holdout only; not global forward; service/date/host confounding | within-class train<val<test in corrected time, but all splits share date(s) ['2017-07-06']; same-day forward only, not a future-date holdout; already observed. |

### 6.3 未见主机

| class | status | train | val | test | confounds | notes |
|---|---|---|---|---|---|---|
| Normal | blocked_same_as_background | train unique src/dst hosts=4265/5367 | val unique src/dst hosts=1881/2299 | test unique src/dst hosts=3050/3833; seen-any-host share=1.0 | host tied to victim role/date/service; attack victims shared across windows | Normal hosts are drawn from the same internal/external endpoint pool in all windows; no disjoint normal-host group with enough flows exists in this split. |
| Scan | blocked_attack_hosts_too_concentrated | train unique src/dst hosts=1/1 | val unique src/dst hosts=1/1 | test unique src/dst hosts=1/1; seen-any-host share=1.0 | host tied to victim role/date/service; attack victims shared across windows | existing split is seen-host (1.000 of test flows have an endpoint seen in train/val); attack flows are concentrated on 1 dst host(s) (top share 1.000) and 1 src host(s). Holding out target hosts removes most of a class; all-endpoint holdout removes even more. |
| DoS/DDoS | blocked_attack_hosts_too_concentrated | train unique src/dst hosts=1/1 | val unique src/dst hosts=1/1 | test unique src/dst hosts=2/2; seen-any-host share=0.999976567442805 | host tied to victim role/date/service; attack victims shared across windows | existing split is seen-host (1.000 of test flows have an endpoint seen in train/val); attack flows are concentrated on 2 dst host(s) (top share 1.000) and 2 src host(s). Holding out target hosts removes most of a class; all-endpoint holdout removes even more. |
| BruteForce | blocked_attack_hosts_too_concentrated | train unique src/dst hosts=1/1 | val unique src/dst hosts=1/1 | test unique src/dst hosts=1/1; seen-any-host share=1.0 | host tied to victim role/date/service; attack victims shared across windows | existing split is seen-host (1.000 of test flows have an endpoint seen in train/val); attack flows are concentrated on 1 dst host(s) (top share 1.000) and 1 src host(s). Holding out target hosts removes most of a class; all-endpoint holdout removes even more. |
| WebAttack | blocked_attack_hosts_too_concentrated | train unique src/dst hosts=1/1 | val unique src/dst hosts=1/1 | test unique src/dst hosts=1/1; seen-any-host share=1.0 | host tied to victim role/date/service; attack victims shared across windows | existing split is seen-host (1.000 of test flows have an endpoint seen in train/val); attack flows are concentrated on 1 dst host(s) (top share 1.000) and 1 src host(s). Holding out target hosts removes most of a class; all-endpoint holdout removes even more. |

### 6.4 未见服务

| class | status | train | val | test | confounds | notes |
|---|---|---|---|---|---|---|
| Normal | not_applicable_as_target | n_services=14637; sample=['0\|0', '10397\|17', '10480\|6', '10632\|17', '10702\|6', '10774\|6', '10981\|6', '11001\|6'] | n_services=8487; sample=['0\|0', '123\|17', '135\|6', '137\|17', '138\|17', '139\|6', '14387\|6', '1589\|6'] | n_services=26053; sample=['0\|0', '10121\|6', '10630\|6', '1124\|17', '11279\|6', '11372\|6', '11781\|6', '11788\|6'] | split/service Cramer's V=0.3766724064499926; split/date V=0.4287547946126556; split/activity V=None | Normal services span the same background service pool; no target service label. Same-service normal false positives are not identifiable per service at window level. |
| Scan | no_unseen_service_in_existing_split | n_services=998; sample=['0\|0', '10000\|6', '10001\|6', '10002\|6', '10003\|6', '10004\|6', '10009\|6', '1000\|6'] | n_services=999; sample=['0\|0', '10000\|6', '10001\|6', '10002\|6', '10003\|6', '10004\|6', '10009\|6', '1000\|6'] | n_services=999; sample=['0\|0', '10000\|6', '10001\|6', '10002\|6', '10003\|6', '10004\|6', '10009\|6', '1000\|6'] | split/service Cramer's V=0.054647174274610306; split/date V=None; split/activity V=None | all test services ['0\|0', '10000\|6', '10001\|6', '10002\|6', '10003\|6', '10004\|6', '10009\|6', '1000\|6', '10010\|6', '10012\|6', '1001\|6', '10024\|6', '10025\|6', '1002\|6', '1007\|6', '10082\|6', '1009\|6', '100\|6', '1010\|6', '1011\|6', '10180\|6', '10215\|6', '1021\|6', '1022\|6', '1023\|6', '10243\|6', '1024\|6', '1025\|6', '1026\|6', '1027\|6', '1028\|6', '1029\|6', '1030\|6', '1031\|6', '1032\|6', '1033\|6', '1034\|6', '1035\|6', '1036\|6', '1037\|6', '1038\|6', '1039\|6', '1040\|6', '1041\|6', '1042\|6', '1043\|6', '1044\|6', '1045\|6', '1046\|6', '1047\|6', '1048\|6', '1049\|6', '1050\|6', '1051\|6', '1052\|6', '1053\|6', '1054\|6', '1055\|6', '10566\|6', '1056\|6', '1057\|6', '1058\|6', '1059\|6', '1060\|6', '10616\|6', '10617\|6', '1061\|6', '10621\|6', '10626\|6', '10628\|6', '10629\|6', '1062\|6', '1063\|6', '1064\|6', '1065\|6', '1066\|6', '1067\|6', '1068\|6', '1069\|6', '106\|6', '1070\|6', '1071\|6', '1072\|6', '1073\|6', '1074\|6', '1075\|6', '1076\|6', '10778\|6', '1077\|6', '1078\|6', '1079\|6', '1080\|6', '1081\|6', '1082\|6', '1083\|6', '1084\|6', '1085\|6', '1086\|6', '1087\|6', '1088\|6', '1089\|6', '1090\|6', '1091\|6', '1092\|6', '1093\|6', '1094\|6', '1095\|6', '1096\|6', '1097\|6', '1098\|6', '1099\|6', '109\|6', '1100\|6', '1102\|6', '1104\|6', '1105\|6', '1106\|6', '1107\|6', '1108\|6', '110\|6', '1110\|6', '11110\|6', '11111\|6', '1111\|6', '1112\|6', '1113\|6', '1114\|6', '1117\|6', '1119\|6', '111\|6', '1121\|6', '1122\|6', '1123\|6', '1124\|6', '1126\|6', '1130\|6', '1131\|6', '1132\|6', '1137\|6', '1138\|6', '1141\|6', '1145\|6', '1147\|6', '1148\|6', '1149\|6', '1151\|6', '1152\|6', '1154\|6', '1163\|6', '1164\|6', '1165\|6', '1166\|6', '1169\|6', '1174\|6', '1175\|6', '1183\|6', '1185\|6', '1186\|6', '1187\|6', '1192\|6', '11967\|6', '1198\|6', '1199\|6', '119\|6', '12000\|6', '1201\|6', '1213\|6', '1216\|6', '12174\|6', '1217\|6', '1218\|6', '12265\|6', '1233\|6', '12345\|6', '1234\|6', '1236\|6', '1244\|6', '1247\|6', '1248\|6', '1259\|6', '125\|6', '1271\|6', '1272\|6', '1277\|6', '1287\|6', '1296\|6', '1300\|6', '1301\|6', '1309\|6', '1310\|6', '1311\|6', '1322\|6', '1328\|6', '1334\|6', '13456\|6', '1352\|6', '135\|6', '13722\|6', '13782\|6', '13783\|6', '139\|6', '13\|6', '14000\|6', '1417\|6', '14238\|6', '1433\|6', '1434\|6', '143\|6', '1443\|6', '14441\|6', '14442\|6', '144\|6', '1455\|6', '1461\|6', '146\|6', '1494\|6', '15000\|6', '15002\|6', '15003\|6', '15004\|6', '1500\|6', '1501\|6', '1503\|6', '1521\|6', '1524\|6', '1533\|6', '1556\|6', '15660\|6', '15742\|6', '1580\|6', '1583\|6', '1594\|6', '16000\|6', '16001\|6', '1600\|6', '16012\|6', '16016\|6', '16018\|6', '16080\|6', '16113\|6', '161\|6', '163\|6', '1641\|6', '1658\|6', '1666\|6', '1687\|6', '1688\|6', '16992\|6', '16993\|6', '1700\|6', '1717\|6', '1718\|6', '1719\|6', '1720\|6', '1721\|6', '1723\|6', '1755\|6', '1761\|6', '1782\|6', '1783\|6', '17877\|6', '17988\|6', '179\|6', '17\|6', '1801\|6', '18040\|6', '1805\|6', '18101\|6', '1812\|6', '1839\|6', '1840\|6', '1862\|6', '1863\|6', '1864\|6', '1875\|6', '18988\|6', '1900\|6', '19101\|6', '1914\|6', '19283\|6', '19315\|6', '19350\|6', '1935\|6', '1947\|6', '1971\|6', '1972\|6', '1974\|6', '19780\|6', '19801\|6', '19842\|6', '1984\|6', '1998\|6', '1999\|6', '199\|6', '19\|6', '1\|6', '20000\|6', '20005\|6', '2000\|6', '2001\|6', '2002\|6', '20031\|6', '2003\|6', '2004\|6', '2005\|6', '2006\|6', '2007\|6', '2008\|6', '2009\|6', '2010\|6', '2013\|6', '2020\|6', '2021\|6', '20221\|6', '20222\|6', '2022\|6', '2030\|6', '2033\|6', '2034\|6', '2035\|6', '2038\|6', '2040\|6', '2041\|6', '2042\|6', '2043\|6', '2045\|6', '2046\|6', '2047\|6', '2048\|6', '2049\|6', '2065\|6', '2068\|6', '20828\|6', '2099\|6', '20\|6', '2100\|6', '2103\|6', '2105\|6', '2106\|6', '2107\|6', '2111\|6', '2119\|6', '211\|6', '2121\|6', '2126\|6', '212\|6', '2135\|6', '2144\|6', '21571\|6', '2160\|6', '2161\|6', '2170\|6', '2179\|6', '2190\|6', '2191\|6', '2196\|6', '21\|6', '2200\|6', '2222\|6', '222\|6', '2251\|6', '2260\|6', '2288\|6', '22939\|6', '22\|6', '2301\|6', '2323\|6', '23502\|6', '2366\|6', '2381\|6', '2382\|6', '2383\|6', '2393\|6', '2394\|6', '2399\|6', '23\|6', '2401\|6', '24444\|6', '24800\|6', '2492\|6', '24\|6', '2500\|6', '2522\|6', '2525\|6', '254\|6', '2557\|6', '255\|6', '256\|6', '25734\|6', '25735\|6', '259\|6', '25\|6', '2601\|6', '2602\|6', '2604\|6', '2605\|6', '2607\|6', '2608\|6', '26214\|6', '2638\|6', '264\|6', '26\|6', '27000\|6', '2701\|6', '2702\|6', '2710\|6', '2717\|6', '2718\|6', '2725\|6', '27352\|6', '27353\|6', '27355\|6', '27356\|6', '27715\|6', '2800\|6', '2809\|6', '280\|6', '2811\|6', '28201\|6', '2869\|6', '2875\|6', '2909\|6', '2910\|6', '2920\|6', '2967\|6', '2968\|6', '2998\|6', '30000\|6', '3000\|6', '3001\|6', '3003\|6', '3005\|6', '3006\|6', '3007\|6', '3011\|6', '3013\|6', '3017\|6', '301\|6', '3030\|6', '3031\|6', '3052\|6', '306\|6', '30718\|6', '3071\|6', '3077\|6', '30951\|6', '30\|6', '31038\|6', '311\|6', '3128\|6', '31337\|6', '3168\|6', '3211\|6', '3221\|6', '3260\|6', '3261\|6', '3268\|6', '3269\|6', '32768\|6', '32769\|6', '32770\|6', '32771\|6', '32772\|6', '32773\|6', '32774\|6', '32775\|6', '32776\|6', '32777\|6', '32778\|6', '32779\|6', '32780\|6', '32781\|6', '32782\|6', '32783\|6', '32784\|6', '32785\|6', '3283\|6', '32\|6', '3300\|6', '3301\|6', '3306\|6', '3322\|6', '3323\|6', '3324\|6', '3325\|6', '3333\|6', '33354\|6', '3351\|6', '3367\|6', '3369\|6', '3370\|6', '3371\|6', '3372\|6', '33899\|6', '3389\|6', '3390\|6', '33\|6', '3404\|6', '340\|6', '34571\|6', '34572\|6', '34573\|6', '3476\|6', '3493\|6', '3517\|6', '3527\|6', '3546\|6', '35500\|6', '3551\|6', '3580\|6', '3659\|6', '366\|6', '3689\|6', '3690\|6', '3703\|6', '3737\|6', '3766\|6', '3784\|6', '37\|6', '3800\|6', '3801\|6', '3809\|6', '3814\|6', '3826\|6', '3827\|6', '3828\|6', '38292\|6', '3851\|6', '3869\|6', '3871\|6', '3878\|6', '3880\|6', '3889\|6', '389\|6', '3905\|6', '3914\|6', '3918\|6', '3920\|6', '3945\|6', '3971\|6', '3986\|6', '3995\|6', '3998\|6', '3\|6', '4000\|6', '4001\|6', '4002\|6', '4003\|6', '4004\|6', '4005\|6', '4006\|6', '40193\|6', '4045\|6', '406\|6', '407\|6', '40911\|6', '4111\|6', '4125\|6', '4126\|6', '4129\|6', '41511\|6', '416\|6', '417\|6', '4224\|6', '4242\|6', '42510\|6', '425\|6', '4279\|6', '427\|6', '42\|6', '4321\|6', '4343\|6', '43\|6', '44176\|6', '443\|6', '4443\|6', '44442\|6', '44443\|6', '4444\|6', '4445\|6', '4446\|6', '4449\|6', '444\|6', '44501\|6', '445\|6', '45100\|6', '4550\|6', '4567\|6', '458\|6', '464\|6', '465\|6', '4662\|6', '48080\|6', '481\|6', '4848\|6', '4899\|6', '4900\|6', '49152\|6', '49153\|6', '49154\|6', '49155\|6', '49156\|6', '49157\|6', '49158\|6', '49159\|6', '49160\|6', '49161\|6', '49163\|6', '49165\|6', '49167\|6', '49175\|6', '49176\|6', '49400\|6', '497\|6', '4998\|6', '49999\|6', '49\|6', '4\|6', '50000\|6', '50001\|6', '50002\|6', '50003\|6', '50006\|6', '5000\|6', '5001\|6', '5002\|6', '5003\|6', '5004\|6', '5009\|6', '500\|6', '50300\|6', '5030\|6', '5033\|6', '50389\|6', '50500\|6', '5050\|6', '5051\|6', '5054\|6', '5061\|6', '50636\|6', '50800\|6', '5080\|6', '5087\|6', '5100\|6', '5101\|6', '5102\|6', '51103\|6', '5120\|6', '512\|6', '513\|6', '51493\|6', '514\|6', '515\|6', '5190\|6', '5200\|6', '5214\|6', '5221\|6', '5222\|6', '5225\|6', '5226\|6', '524\|6', '52673\|6', '5269\|6', '5280\|6', '52822\|6', '52848\|6', '52869\|6', '5298\|6', '5357\|6', '53\|6', '54045\|6', '5405\|6', '5414\|6', '541\|6', '5431\|6', '54328\|6', '5432\|6', '543\|6', '5440\|6', '544\|6', '545\|6', '548\|6', '5500\|6', '55055\|6', '55056\|6', '5510\|6', '5544\|6', '554\|6', '5550\|6', '55555\|6', '5555\|6', '555\|6', '55600\|6', '5560\|6', '5566\|6', '5631\|6', '5633\|6', '563\|6', '5666\|6', '56737\|6', '56738\|6', '5678\|6', '5679\|6', '5718\|6', '57294\|6', '5730\|6', '57797\|6', '5800\|6', '5801\|6', '5802\|6', '58080\|6', '5810\|6', '5811\|6', '5815\|6', '5822\|6', '5825\|6', '5850\|6', '5859\|6', '5862\|6', '5877\|6', '587\|6', '5900\|6', '5901\|6', '5902\|6', '5903\|6', '5904\|6', '5906\|6', '5907\|6', '5910\|6', '5911\|6', '5915\|6', '5922\|6', '5925\|6', '593\|6', '5950\|6', '5952\|6', '5959\|6', '5960\|6', '5961\|6', '5962\|6', '5963\|6', '5987\|6', '5988\|6', '5989\|6', '5998\|6', '5999\|6', '6000\|6', '6001\|6', '60020\|6', '6002\|6', '6003\|6', '6004\|6', '6005\|6', '6006\|6', '6007\|6', '6009\|6', '6025\|6', '60443\|6', '6059\|6', '6100\|6', '6101\|6', '6106\|6', '6112\|6', '6123\|6', '6129\|6', '61532\|6', '6156\|6', '616\|6', '617\|6', '61900\|6', '62078\|6', '625\|6', '631\|6', '63331\|6', '6346\|6', '636\|6', '6389\|6', '64623\|6', '64680\|6', '646\|6', '648\|6', '65000\|6', '6502\|6', '6510\|6', '65129\|6', '65389\|6', '6543\|6', '6547\|6', '6565\|6', '6566\|6', '6567\|6', '6580\|6', '6646\|6', '6666\|6', '6667\|6', '6668\|6', '6669\|6', '666\|6', '667\|6', '6689\|6', '668\|6', '6692\|6', '6699\|6', '6779\|6', '6788\|6', '6789\|6', '6792\|6', '6839\|6', '683\|6', '687\|6', '6881\|6', '6901\|6', '691\|6', '6969\|6', '6\|6', '7000\|6', '7001\|6', '7002\|6', '7004\|6', '7007\|6', '700\|6', '7019\|6', '7025\|6', '705\|6', '7070\|6', '70\|6', '7100\|6', '7103\|6', '7106\|6', '711\|6', '714\|6', '7200\|6', '7201\|6', '720\|6', '722\|6', '726\|6', '7402\|6', '7435\|6', '7443\|6', '7496\|6', '749\|6', '7512\|6', '7625\|6', '7627\|6', '765\|6', '7676\|6', '7741\|6', '7777\|6', '7778\|6', '777\|6', '7800\|6', '783\|6', '787\|6', '7911\|6', '7920\|6', '7921\|6', '7937\|6', '7938\|6', '7999\|6', '79\|6', '7\|6', '8000\|6', '8001\|6', '8002\|6', '8007\|6', '8008\|6', '8009\|6', '800\|6', '8010\|6', '8011\|6', '801\|6', '8021\|6', '8022\|6', '8031\|6', '8042\|6', '8045\|6', '8080\|6', '8081\|6', '8082\|6', '8083\|6', '8084\|6', '8085\|6', '8086\|6', '8087\|6', '8088\|6', '8089\|6', '808\|6', '8090\|6', '8093\|6', '8099\|6', '80\|6', '8100\|6', '8180\|6', '8181\|6', '8192\|6', '8193\|6', '8194\|6', '81\|6', '8200\|6', '8222\|6', '8254\|6', '8290\|6', '8291\|6', '8292\|6', '82\|6', '8300\|6', '8333\|6', '8383\|6', '83\|6', '8400\|6', '8402\|6', '843\|6', '8443\|6', '84\|6', '8500\|6', '85\|6', '8600\|6', '8649\|6', '8651\|6', '8652\|6', '8654\|6', '8701\|6', '873\|6', '8800\|6', '880\|6', '8873\|6', '8888\|6', '888\|6', '8899\|6', '88\|6', '898\|6', '8994\|6', '89\|6', '9000\|6', '9001\|6', '9002\|6', '9003\|6', '9009\|6', '900\|6', '9010\|6', '9011\|6', '901\|6', '902\|6', '903\|6', '9040\|6', '9050\|6', '9071\|6', '9080\|6', '9081\|6', '9090\|6', '9091\|6', '9099\|6', '90\|6', '9100\|6', '9101\|6', '9102\|6', '9103\|6', '9110\|6', '9111\|6', '911\|6', '912\|6', '9200\|6', '9207\|6', '9220\|6', '9290\|6', '9415\|6', '9418\|6', '9485\|6', '9500\|6', '9502\|6', '9503\|6', '9535\|6', '9575\|6', '9593\|6', '9594\|6', '9595\|6', '9618\|6', '9666\|6', '981\|6', '9876\|6', '9877\|6', '9878\|6', '987\|6', '9898\|6', '9900\|6', '990\|6', '9917\|6', '9929\|6', '992\|6', '993\|6', '9943\|6', '9944\|6', '995\|6', '9968\|6', '9998\|6', '9999\|6', '999\|6', '99\|6', '9\|6'] appear in train/val; unseen-service holdout not present in existing split. |
| DoS/DDoS | partial_existing_test_has_unseen_service_but_not_designed | n_services=1; sample=['80\|6'] | n_services=1; sample=['80\|6'] | n_services=4; sample=['27636\|6', '64869\|6', '64873\|6', '80\|6'] | split/service Cramer's V=0.0026051092995023387; split/date V=1.0; split/activity V=1.0 | test new services vs train/val: ['27636\|6', '64869\|6', '64873\|6']; test flow share with seen service=0.999976567442805; service split association Cramer's V=0.0026051092995023387; split-exclusive service flow share=9.859502095144195e-06. |
| BruteForce | existing_test_unseen_service_but_target_service_may_leak_through_background | n_services=1; sample=['21\|6'] | n_services=1; sample=['21\|6'] | n_services=1; sample=['22\|6'] | split/service Cramer's V=1.0; split/date V=None; split/activity V=1.0 | BF train/val services=['21\|6'], test services=['22\|6']; target service 22\|6 in train windows=True, in val windows=True; SSH-Patator labels are test-only, but any port-22 background traffic in train/val participates in service features/scaler/history keys. |
| WebAttack | no_unseen_service_in_existing_split | n_services=1; sample=['80\|6'] | n_services=1; sample=['80\|6'] | n_services=1; sample=['80\|6'] | split/service Cramer's V=None; split/date V=None; split/activity V=1.0 | all test services ['80\|6'] appear in train/val; unseen-service holdout not present in existing split. |

### 6.5 FTP→SSH 零样本迁移可行性

- 事实：train BF=6703 流，活动={'FTP-Patator': 6703}，服务=['21|6']；val BF=1233，活动={'FTP-Patator': 1233}，服务=['21|6']；test BF=5897，活动={'SSH-Patator': 5897}，服务=['22|6']。
- 目标 SSH-Patator：原始总数 5897，选中 5897（选外 0），原始时间范围 {'raw_rows': 5897, 'raw_min': '2017-07-04 02:09:00', 'raw_max': '2017-07-04 03:11:00', 'raw_minutes': 63, 'clusters_gap_gt_5min': 1}；活动簇数（gap>5min）=1。FTP-Patator：原始 7938，选中 7936，簇数 2。
- 目标 SSH 标签是否参与 train/val：train={'FTP-Patator': 6703}（无 SSH） / val={'FTP-Patator': 1233}（无 SSH）；测试含 SSH。标签层面 train/val/选模/标准化未使用 SSH-Patator 目标标签；基线路由为 argmax，无调阈值。
- **但**：目标服务 22|6 在 BF train 窗口全部流量中出现=True（210 流），val=True（53 流）；服务节点/scaler/历史键由端口构造。因此严格“目标 SSH 不参与归一化”需按 service-level 判定：False。
- 独立 SSH 活动：无（仅 1 个 SSH 活动簇；无第二个独立 SSH 活动用于验证/调阈值/适配）。加入少量 SSH 标签做适配组也无法用其他独立 SSH 活动测试。
- 结论：label-level zero-shot protocol holds; service-level strict exclusion fails because 22|6 appears in train/val background traffic; no independent SSH activity exists for validation/adaptation。可报告范围：Only a single held-out SSH activity can be reported; with service/date/daypart confounding and no independent SSH validation, cannot claim cross-service transfer or tune on SSH. Adding a few SSH labels for an adaptation group would also need another independent SSH activity for testing (none available).

## 7. 独立终评可行性与开发集分组 CV

### 缺少独立终评数据（missing_independent_final_evaluation_data）

No fresh untouched, same-task five-class dataset/capture batch is available. The existing 106-window test set has been repeatedly observed and used to inform model/feature decisions; existing external assets are either different tasks/label spaces, already touched, or not schema-compatible without refitting and a new protocol. Therefore no independent validation success may be claimed.

已核查资产：

| asset | dates | size | eligible | reason |
|---|---|---|---|---|
| CICIDS2017_clean (source dataset for this audit) | 2017-07-03..2017-07-07 (5 days) | 2830540 | False | Development source already used for all model selection and repeated test observation. |
| cicids2017_normal_only_graphs | 2017-07-03..2017-07-07 (same 5 days, all 1934 pure-normal minutes) | 1694593 | False | Same source (CICIDS2017), same dates and captures; window overlap with selected 284 windows = 0 (raw-window overlap 0); normal-only has no attack labels, different temporal convention (full timeline), and was already used. Overlap=0 does not make it independent: it is a derived normal-only view of the same data. |
| CIC-DDoS2019 (03-11 and 01-12 days) | 2019-01-12 and 2019-03-11 | 19881726 | False | Not a five-class source (binary DDoS only) and already used/touched for cross-dataset diagnostics. It could support a separate DDoS-only external diagnostic after a new frozen protocol, but not the five-class independent final evaluation; it also cannot be called untouched. |
| CICIDS2018 improved (CSE-CIC-IDS2018 improved by Liu et al.) | 2018-02-14..2018-03-02 (10 capture days; see day_label_summary.csv) | 63195145 | False | Already touched/downloaded and used for Botnet and port-shortcut diagnostics; not a fresh untouched source. Feature schema (81 numeric, different names, Attempted labels) is not drop-in compatible with frozen CICIDS2017 5-class weights; using it would require a new mapping/label policy, scaler fit, and a pre-registered protocol. It is a possible future cross-dataset extension only, not current independent final evaluation. |
| CICIDS2018 raw single day + iraklislf Botnet.parquet | 2018-03-02 | NA | False | Not five-class and already used; only Botnet day. |
| CICIDS2017 global future-time diagnostic (activity_clock/global) | 2017-07-04..2017-07-07 | 704738 | False | Already trained/observed; test has only Normal, Scan and DoS/DDoS (BruteForce and WebAttack test support = 0), so fixed five-class Macro-F1 is not comparable; train lacks Scan/WebAttack. It is a diagnostic future-time split only. |
| VM four-class lab captures and other project datasets (CTU13, BH_KSU23, CESNET_CC25, ...) | various | NA | False | Not the same five-class task and already used; excluded from this public five-class independent final-eval pool. |

缺少的东西：
- A fresh, untouched capture period or independent source with independent ground-truth labels for all five classes (Normal, Scan, DoS/DDoS, BruteForce, WebAttack), ideally including a separate SSH-Patator activity and different dates/hosts/loads.
- For FTP->SSH: at least one independent SSH activity (beyond the current single Tuesday afternoon cluster) for validation/threshold/adaptation, plus an independent SSH test activity after adaptation.
- A frozen feature/label mapping and scaler protocol for any cross-dataset candidate (e.g., CICIDS2018 improved) before looking at any candidate results on it.
- Enough independent groups (capture batches/activities) per class to estimate cross-activity variance; currently BruteForce/WebAttack have only 2 capture batches each.

建议：
- Do not claim independent validation. Continue with development grouped CV only (leave-one-capture-batch-out, pooled out-of-fold metrics), keep all seeds and per-class/per-group support, and treat the current 106-window test as a development regression set. If new independent data is collected, freeze protocol before opening it and run final evaluation once.

### 7.1 开发集分组 CV 方案（仅开发，不是独立终评）

- 主方案：Leave-one-capture-batch-out (LOBO) development CV; pooled out-of-fold five-class Macro-F1 and per-class recall; per-fold missing classes NA.
- capture batch 数：12；各类批次数：{'BruteForce': 2, 'DoS/DDoS': 3, 'Scan': 5, 'WebAttack': 2}
- 每折每类流数与独立活动数见 `cv_folds_batch.csv`。汇总：

| fold | heldout | class | file | windows | val flows | val present | val missing | val Normal flows | val attack-dominant flows | train batches(BF/DoS/Scan/Web) |
|---|---|---|---|---|---|---|---|---|---|---|
| fold_cb01 | cb01 | BruteForce | Tuesday | 62 | 91006 | Normal,BruteForce | Scan,DoS/DDoS,WebAttack | 83070 | 7936 | 1/3/5/2 |
| fold_cb02 | cb02 | BruteForce | Tuesday | 63 | 73215 | Normal,BruteForce | Scan,DoS/DDoS,WebAttack | 67318 | 5897 | 1/3/5/2 |
| fold_cb03 | cb03 | DoS/DDoS | Wednesday | 41 | 58951 | Normal,DoS/DDoS | Scan,BruteForce,WebAttack | 47665 | 11286 | 2/2/5/2 |
| fold_cb04 | cb04 | DoS/DDoS | Wednesday | 24 | 191318 | Normal,DoS/DDoS | Scan,BruteForce,WebAttack | 26356 | 164962 | 2/2/5/2 |
| fold_cb05 | cb05 | WebAttack | Thursday-Morning-WebAttacks | 38 | 43370 | Normal,WebAttack | Scan,DoS/DDoS,BruteForce | 41896 | 1474 | 2/3/5/1 |
| fold_cb06 | cb06 | WebAttack | Thursday-Morning-WebAttacks | 20 | 14751 | Normal,WebAttack | Scan,DoS/DDoS,BruteForce | 14108 | 643 | 2/3/5/1 |
| fold_cb07 | cb07 | Scan | Friday-Afternoon-PortScan | 5 | 4896 | Normal,Scan | DoS/DDoS,BruteForce,WebAttack | 4681 | 215 | 2/3/4/2 |
| fold_cb08 | cb08 | Scan | Friday-Afternoon-PortScan | 2 | 1977 | Normal,Scan | DoS/DDoS,BruteForce,WebAttack | 1843 | 134 | 2/3/4/2 |
| fold_cb09 | cb09 | Scan | Friday-Afternoon-PortScan | 3 | 17407 | Normal,Scan | DoS/DDoS,BruteForce,WebAttack | 1547 | 15860 | 2/3/4/2 |
| fold_cb10 | cb10 | Scan | Friday-Afternoon-PortScan | 3 | 15412 | Normal,Scan | DoS/DDoS,BruteForce,WebAttack | 4376 | 11036 | 2/3/4/2 |
| fold_cb11 | cb11 | Scan | Friday-Afternoon-PortScan | 2 | 12320 | Normal,Scan | DoS/DDoS,BruteForce,WebAttack | 3296 | 9024 | 2/3/4/2 |
| fold_cb12 | cb12 | DoS/DDoS | Friday-Afternoon-DDos | 21 | 180115 | Normal,DoS/DDoS | Scan,BruteForce,WebAttack | 52088 | 128027 | 2/2/5/2 |

- 局限：BruteForce and WebAttack each have only 2 capture batches; holding out one leaves only one batch for training, so cross-activity variance cannot be estimated.；FTP batch contains current train+val; SSH batch is current test. Holding out FTP leaves only SSH-Patator for BF training; holding out SSH leaves only FTP. Any BF group-CV result is a cross-service diagnostic, not a clean estimate for FTP.；Do work at development level only; grouped CV is not independent final evaluation.；Random flow split is diagnostic only and must not be primary evidence (same sessions/hosts/behaviour would cross splits).

### 7.2 可做/不可做结论

- 可做：Bounded data inventory and grouping audit from frozen artifacts; recompute baseline cache metrics and replay frozen weights (inference-only).
- 可做：Leave-one-capture-batch-out development CV with pooled OOF metrics and per-class/per-group support, clearly labeled development only.
- 可做：Same-type new-episode / unseen-service diagnostics already present in the observed test set (e.g., BF SSH service unseen; Web/Scan separate same-day batches), as development diagnostics only.
- 可做：Add checks on cross-boundary flows, session overlaps and label-driven history in M2.
- 不可做：Claim independent final validation (missing independent final-eval data).
- 不可做：Claim global future-time generalization from the per-dominant-class activity split.
- 不可做：Estimate normal-only false positive rate / daily false alarms from these selected windows (0 pure-normal windows).
- 不可做：Claim seen-host holdout from the existing split (test flows largely share hosts with train/val).
- 不可做：Claim clean 5-class unseen-host holdout without new data (attack hosts concentrated; see per-class facts).
- 不可做：Claim FTP->SSH zero-shot transfer success or tune/adapt on SSH (single SSH activity cluster; no independent SSH validation).
- 不可做：Treat CIC-DDoS2019/CICIDS2018 as current independent final eval (touched / different schema / binary or Botnet-only subsets).

## 8. 反例与负结果（数据层面）

1. **逐类时间前向≠全局时间前向**：按主导类每类 train<val<test，但 83 个测试窗早于全局最后训练窗；不能把公开集结果写成全局未来时间段泛化。
2. **无纯正常窗**：0/106 测试窗为纯正常；所有 Normal 支持来自混合窗，FPR/误报小时不可估计。
3. **训练/验证同批**：BF、WebAttack 的 train 与 val 同属一个 capture batch；当前 val 不是独立批次验证。
4. **标签驱动历史边界**：dominant_6 由标签取最大攻击类，split 变化也重置；14 段中 reset 原因见上，段内跳过的未选分钟不进入历史。旧时序增益不能直接当作“连续无标签历史”的收益。
5. **FTP→SSH 负结果/缺口**：SSH-Patator 仅一个活动簇；测试是唯一 SSH 活动；无独立 SSH 调参/适配测试集；若端口 22 在 train/val 出现，则服务节点/标准化/历史键层面存在目标服务参与。
6. **外部数据缺口**：无未触碰、同五类、可零样本/兼容评估的独立终评集。CICIDS2018 improved 虽有多类与多日，但已被用于 Botnet/端口捷径诊断且 schema/标签需重映射；CIC-DDoS2019 仅二分类 DDoS 且已使用。
7. **重复/会话重叠**：跨 split 存在行为重复与同 Flow ID 会话（数量见 §4.5/§5）；即使原始 record 不跨 split，也不能宣称样本完全独立；需要分组敏感性分析与 M2 隔离。

## 9. 复现、文件与哈希

- 本 run 原始命令：`/Users/polaris/项目/2027-thesis-network-anomaly/.venv/bin/python -B scripts/p2/audit_data.py --run-id 20261230_1035`
- 复现到新目录：`bash results/p2/m1_public_20261230_1035/reproduce.sh <NEW_RUN_ID>`（脚本拒绝覆盖已有 run；新 run 会重算并写入独立目录）。
- 环境：见 `manifest.json` 的 `environment`；weight replay 使用 CPU、torch 线程 4；XGBoost replay 通过 `.tools/libomp` 的 DYLD_LIBRARY_PATH 导入。
- 主要产物：`manifest.json`、`protocol.json`、`split.csv`、`groups.csv`、`split_diagram.md`、`capture_batches.csv`、`data_inventory.json/.csv`、`activity_selection.csv`、`window_selection.csv/.json`、`segments.json`、`leakage_checks.json`、`leakage_duplicate_examples.csv`、`leakage_cross_split_sessions_top100.csv`（若有）、`baseline_recompute.json/.csv`、`baseline_recompute_models.csv`、`baseline_static_vs_temporal.csv`、`weight_replay.json/.csv`、`feasibility.json`、`experiment_tables.csv`、`cv_folds_batch.csv`、`report.md`、`reproduce.sh`、`checksums.txt`。
- 独立复核者可重算：从 `baseline_recompute.json` 的逐行混淆矩阵按固定五类公式重算 accuracy/Macro-F1；从 `groups.csv`/`split.csv` 按 `original_record_id/session_id/batch_id` 复查交集；从 `weight_replay.json` 抽查任意权重推理。

## 10. 限制与注意事项

- 时间校正（+12h，99 窗）仅有官方日程支持，非逐包确认；原始时间歧义仍在。
- 本审计未重生成图/历史/权重；对 M2 变更后的结论需要新协议重训（M3/M4 才做）。
- 旧测试集已被反复查看（docs/98/99/100/101/107A）；本轮所有测试数字只能作为开发回归/历史参照，不能写独立泛化成功。
- 本报告只覆盖公开集五分类；VM 四分类 M1（含同分钟同端点重复组/不同切窗/回放副本）未在本任务完成，需单独审计。
- 大量数值由脚本自动生成；若报告文本与 JSON 不一致，以 JSON/CSV 原始产物为准（本报告所有数字来自本轮计算）。

