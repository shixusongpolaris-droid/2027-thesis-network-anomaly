# CIC-DDoS2019 外部验证记录

日期：2026-12-24  
目标：在 CICIDS2017 原始数据缺失后恢复主干实验，并用同一个 76 维特征体系测试 CIC-DDoS2019，检查七类模型的跨数据集泛化能力。

相关脚本：

- `scripts/_prepare_cicddos2019.py`
- `scripts/_build_cicddos2019_graphs.py`
- `scripts/_eval_cicddos2019_transfer.py`

相关结果：

- `results/cicddos2019_transfer_metrics.csv`
- `results/cicddos2019_subtype_recall.csv`
- `results/cicids2017_reproduction_check.csv`
- `results/cicids2017_seeds_reproduction_check.csv`

---

## 1. 结论

1. **CICIDS2017 数据恢复成功。** 清洗后 2,830,540 条 flow、76 维特征、2,454 个 1 分钟窗口；七类图实验选出 307 个窗口、731,174 条 flow，train/val/test = 212/43/52。这些数字与旧记录完全一致。
2. **CIC-DDoS2019 与现有特征完全对齐。** 它有 CICFlowMeter 的同一组 76 个数值特征，以及源/目的 IP、端口、协议、时间戳。所有非 `BENIGN` 的 flow 合并为“DDoS”正类，构造成 Normal/Attack 二分类外部测试。
3. **数据集本身可学，但跨数据集零样本泛化明显不足。** 仅用该数据集训练集训练的 XGBoost，在时间留出测试集 Accuracy=0.9975、AUROC=0.9999；但 CICIDS2017 训练好的模型，在全部 131 个 CIC-DDoS2019 混合窗口上的 AUROC 只有 GAT(无权重)=0.6657、GAT(加权)=0.0775、XGBoost(无权重)=0.6661、XGBoost(加权)=0.6749。
4. **不能把“时间留出集 AUROC 0.9692”当成整体结果。** 该测试集只有 21 个窗口，攻击 flow 全部是 Syn；它只代表该时间段/该攻击族，不代表全部 DDoS 类型。

一句话：**新数据集可以使用，但不能直接支撑“模型在外部数据集上准确率很高”的结论；现有证据更支持“跨实验床泛化仍弱”。**

---

## 2. 数据与预处理

### 2.1 CICIDS2017

- 使用 UNB 原始 `GeneratedLabelledFlows` 版本（含 IP/端口/时间戳），不是 `MachineLearningCSV` 版本。
- 8 个 CSV，解压后约 1.2 GB。
- 清洗过程与原脚本一致：删除空行、去重、标签映射、缺失值/无穷值处理、按 Timestamp 排序、1 分钟窗口。

| 指标 | 结果 |
|---|---:|
| 原始行数 | 3,119,345 |
| 删除空行后 | 2,830,743 |
| 完全重复行 | 203 |
| 最终干净 flow | 2,830,540 |
| 特征数 | 76 |
| 1 分钟窗口 | 2,454 |
| 5 分钟窗口 | 496 |

七类图实验：

- 选中 307 个混合窗口，731,174 条 flow；
- train/val/test：212 / 43 / 52 个窗口；
- 各 split 的 flow 数：433,932 / 192,857 / 104,385；
- 与 `README.md`、`docs/03-实验记录.md` 的 R10 数据完全一致。

### 2.2 CIC-DDoS2019

- 使用 **03-11（测试日）** 的 7 个 CSV：UDPLag、UDP、LDAP、MSSQL、NetBIOS、Portmap、Syn。
- 共 20,364,525 行；其中 Syn.csv 内部有 482,799 行完全重复，全局去重后 19,881,726 行（攻击 19,829,165，BENIGN 52,561）。
- 注意：CSV 的 Label 列和文件名并不总一致。例如 UDP.csv 中有 MSSQL、BENIGN，LDAP.csv 中有 NetBIOS。因此 **以 Label 列为准，不按文件名推断类别**；本实验把全部非 BENIGN 标签统一合并为 `DDoS` 正类。
- 另据源 IP 口径核对：03-11 CSV 的攻击标签下只有 `172.16.0.5`、`192.168.50.4` 两个端点 IP，没有多个独立源 IP；它不能作为“多源 DDoS”证据。完整说明见 `docs/15-DoS与DDoS命名及源IP口径核对.md`。
- 窗口选择规则与 CICIDS2017 相同：1 分钟窗口，Normal≥20、Attack≥20、总 flow≤15,000。

| 指标 | 结果 |
|---|---:|
| 去重后总 flow | 19,881,726 |
| 可选混合窗口 | 131 |
| 选中 flow | 41,916（Attack 26,142，Normal 15,774） |
| 按时间切分 | train 91 / val 19 / test 21 窗口 |
| flow 数 | 36,461 / 2,652 / 2,803 |
| test 集攻击类别 | 只有 Syn（515 条），BENIGN 2,288 条 |

数据来源与校验：

- 官方入口：[CIC-IDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html)、[CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html)。
- 官方下载页要求填写注册表；本次从 Hugging Face 的非官方镜像 `bencorn/CICIDS2017` 和 `bencorn/CICDDoS2019` 下载对应压缩包。
- CICIDS2017 `GeneratedLabelledFlows.zip`：271 MB，SHA-256 `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`。
- CIC-DDoS2019 `CSV-03-11.zip`：876 MB，SHA-256 `a81d8ce59a819d13e6bfea4e4812d6d144d0572b6d2c42d8e0c0a8cf1c26c263`。
- 论文引用应写原始 UNB 数据和论文来源，镜像只作为下载渠道记录。

---

## 3. 评估口径

### 3.1 源模型与目标数据

- 在 CICIDS2017 上按原脚本重新训练 7 类 HeteroGAT / XGBoost，保存模型权重。
- **CIC-DDoS2019 不参与源模型的训练、调参或特征选择**。源模型只在 CICIDS2017 的 train/val 上训练和选阈值。
- 对外部数据使用原训练集的 `scaler_7class.npz`，没有用目标数据重新标准化。
- 源模型的 7 类输出转成二分类攻击概率：`p_attack = 1 - P(Normal)`；外部标签只要求区分 Normal/BENIGN 和任意 DDoS。
- 外部数据中的 `NaN/Inf` 在标准化后按 0（即源训练均值）处理；非有限数值占比约 0.0129%。

### 3.2 两种外部评估集合

1. **全部 131 个混合窗口**：源模型完全没有在 CIC-DDoS2019 上训练，因此所有窗口都可作为外部评估样本；该集合包含全部 7 个攻击族。默认阈值 0.5，同时报告阈值无关的 AUROC/AP。
2. **时间留出 test（21 个窗口）**：按时间顺序 70/15/15 切分，在目标 val 上选 F1 最优阈值后再在 test 报告。注意该 test 的攻击全部属于 Syn 族，不能代表全部 DDoS 家族。
3. **目标域内基线**：仅用目标 train 窗口训练一个二分类 XGBoost，目标 val 选阈值，目标 test 报告，用来判断该数据和 76 维特征是否本身可学。

指标：AUROC、Average Precision、Accuracy、Balanced Accuracy、Attack Precision/Recall/F1、False Positive Rate。因为攻击占比高/低变化很大，**不能只看 Accuracy**。

---

## 4. 结果

### 4.1 目标域内基线：数据集本身可学

CIC-DDoS2019 train→test（default threshold 0.5）：

| 模型 | AUROC | AP | Accuracy | Balanced Acc | Attack Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| 目标域内 XGBoost | **0.9999** | **0.9995** | **0.9975** | **0.9940** | **0.9883** | 0.0004 |

因此外部测试掉点不能归因于“数据不可用”或“特征列未对齐”。

补充同 split 的目标域内 HeteroGAT（二分类、seed 42）作为瓶颈诊断：AUROC=0.9892、AP=0.9453；默认阈值 0.5 时 Recall=0.0019；目标 val 选阈值 0.0179 后 Accuracy=0.9219、Macro-F1=0.8456、Attack Recall=0.5961、FPR=0.0048，仍明显低于目标域内 XGBoost。训练损失曾达到约 1.6e6，提示上述异常特征对 GAT 的数值稳定性影响尤其大；下一步应先处理异常值，再重新评估这个目标域 GAT 基线。

### 4.2 全部 131 个外部窗口（default 0.5，无目标训练）

| 模型 | AUROC | AP | Accuracy | Balanced Acc | Attack Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| GAT（plain） | 0.6657 | 0.8375 | 0.6405 | 0.7114 | 0.4248 | 0.0021 |
| GAT（weighted） | 0.0775 | 0.5923 | 0.3656 | 0.4814 | 0.0132 | 0.0503 |
| XGBoost（plain） | 0.6661 | 0.7049 | 0.3892 | 0.5097 | 0.0224 | 0.0029 |
| XGBoost（weighted） | 0.6749 | 0.7010 | 0.3885 | 0.5088 | 0.0226 | 0.0051 |

AUROC/AP 与阈值无关；总体看，四个模型的跨数据集排序能力都远低于源域内水平（源测试集二分类 AUROC：GAT plain 0.9970、XGBoost plain 0.9990）。

### 4.3 时间留出 test：只有 Syn 族

| 模型 | AUROC | AP | Recall@0.5 | FPR@0.5 | 目标 val 选阈值 | Recall@选定阈值 | FPR@选定阈值 | Attack F1@选定阈值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GAT（plain） | 0.8140 | 0.5435 | 0.0000 | 0.0013 | 0.0001 | 0.7146 | 0.0883 | 0.6783 |
| GAT（weighted） | 0.8193 | 0.4403 | 0.3398 | 0.0594 | 0.0099 | 0.7786 | 0.2159 | 0.5688 |
| XGBoost（plain） | **0.9692** | **0.9076** | 0.4718 | 0.0000 | 0.0004 | 0.8854 | 0.0642 | 0.8157 |
| XGBoost（weighted） | 0.9667 | 0.8948 | 0.4796 | 0.0048 | 0.0009 | 0.9398 | 0.0892 | 0.8047 |

这里可以确认：**对 Syn 族的后段流量，XGBoost 的排序能力较好；但是攻击类全部为 Syn，且默认阈值下 recall 偏低。不能把它写成“在新数据集上整体 Accuracy 很高”。**

### 4.4 分攻击族看模型到底学到了什么

全部 131 个窗口、default 0.5 时，各族的“被判为攻击的比例”：

| 标签/攻击族 | flow 数 | GAT plain | XGBoost plain |
|---|---:|---:|---:|
| BENIGN（误报率） | 15,774 | 0.21% | 0.29% |
| LDAP | 310 | 0.0% | 1.3% |
| MSSQL | 5,160 | 4.8% | 0.4% |
| NetBIOS | 51 | 0.0% | 5.9% |
| Portmap | 1,073 | 0.0% | 1.0% |
| Syn | 3,271 | 0.0% | 15.0% |
| UDP | 14,404 | **75.4%** | 0.1% |
| UDPLag | 1,873 | 0.0% | 2.4% |

这说明跨数据集结果不是“平均地差”，而是**极度依赖攻击族和数据集特征签名**：GAT(plain) 主要只抓 UDP，XGBoost 在 Syn 上较好但在多数其他族接近 0。阈值调整也无法修复排序能力（AUROC 不变）。

补充数据质量核对：全部 131 个窗口中，有 **884 条攻击 flow**（都在 target train 的 3 个窗口）出现 `min_seg_size_forward`、`Fwd Header Length` 等特征异常负值（例如 -1,062,718,972），按源训练集标准化后绝对值可达 1.7e8。它们很可能是数据生成/整数溢出造成的脏值，不属于正常分布。时间留出 test 不包含这些行，因此 4.3 的 test 结果不受影响。作为敏感性检查，排除这 884 条后全部窗口的 AUROC 为：GAT plain 0.6540、GAT weighted 0.0788、XGBoost plain 0.6669、XGBoost weighted 0.6771，仍然很差，整体结论不变；但正式实验应在清洗阶段对这类不可能值做明确处理并记录。

### 4.5 原七类结果的复现检查

数据和窗口数量完全复现，但**模型指标没有逐位复现**。本机单次重训结果与原 `results/seven_class_comparison.csv` 的对比（详见 `results/cicids2017_reproduction_check.csv`）：

| 模型 | 原记录 Accuracy | 原记录 Macro-F1 | 本机重训 Accuracy | 本机重训 Macro-F1 |
|---|---:|---:|---:|---:|
| GAT plain | 0.9224 | 0.8276 | 0.8788 | 0.6784 |
| GAT weighted | 0.8613 | 0.6177 | 0.9224 | 0.7716 |
| XGBoost plain | 0.9519 | 0.9257 | 0.9534 | 0.9378 |
| XGBoost weighted | 0.9568 | 0.9328 | 0.9545 | 0.9264 |

这次重训使用的数据和窗口数完全一致。补跑同一组 seeds `[42, 2027, 3407]` 后：

| 模型 | 原记录 Macro-F1（mean±std） | 本机重跑 Macro-F1（mean±std） |
|---|---:|---:|
| GAT plain | 0.7814 ± 0.0731 | 0.7417 ± 0.0581 |
| XGBoost plain | 0.9284 ± 0.0051 | 0.9359 ± 0.0021 |
| XGBoost weighted | 0.9300 ± 0.0024 | 0.9325 ± 0.0088 |

详见 `results/cicids2017_seeds_reproduction_check.csv`。数据、窗口和切分完全复现；方向和结论（GAT 低于 XGBoost、GAT 种子间波动更大、XGBoost 加权与否接近）也复现，但**数值没有逐位复现**，可能是 CPU 架构/数值实现或原记录所用运行环境不同造成的。seed 42 在两次本机运行中都是 GAT plain 0.6784，说明同机可重复，但这不等于与原机器逐位一致。**不要把本机重训值写回原结果表；论文引用前应写明环境并保留多种子结果。**

---

## 5. 对下一步的意义

1. 目前最诚实的论文叙事仍然成立：**异构图结构在本数据集内有效，但跨数据集直接迁移弱**；CIC-DDoS2019 进一步支持“泛化性是限制，不是 SOTA 证据”。
2. 若要用 CIC-DDoS2019 做外部验证，下一步应：
   - 下载 01-12 训练日/or 其他日期，按攻击族做留出，保证 test 覆盖多个攻击族；
   - 比较目标域内 GAT/XGBoost 与源域迁移，必要时做少量目标域微调；
   - 用目标域 self-training/domain adaptation 做对照，不能把 test 标签拿来选特征或阈值。
3. 虚拟机模拟实验只能作为**端到端演示/案例**：如果直接拿 CICIDS2017 模型做零样本识别，结果很可能同样出现明显掉点；应先把它定位为“验证跨实验床泛化”，再决定是否需要目标域重新训练。
