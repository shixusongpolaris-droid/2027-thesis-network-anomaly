# CTU-13 跨家族 Botnet 检测 pilot

日期：2026-12-25  
前置：`docs/28-多C2数据集调研.md`

## 1. 目的与切分

用 CTU-13 做“训练已知 Botnet 家族、测试未见家族”的 pilot，检验当前 flow–host–service 异构图框架能否在**多 C2、多 campaign** 上泛化。

从带 IP/时间/标签的 Kaggle `dhoogla/ctu13` v2 original CSV 中抽取 1 分钟窗口。窗口条件：`Botnet≥10`、`benign(Background+Normal)≥20`、总 flow≤15,000。

**按家族分组切分**（不是随机窗口切分）：

| split | 场景 | 家族 | 窗口 | flows | Botnet |
|---|---|---|---:|---:|---:|
| train | 1,9 (Neris)、3,4 (Rbot)、13 (Virut) | Neris/Rbot/Virut | 300 | 1,365,352 | 83,834（6.14%） |
| val | 2 (Neris)、10,11 (Rbot)、5 (Virut) | 已知家族 | 121 | 692,017 | 49,381（7.14%） |
| test | 6 (Menti)、8 (Murlo)、12 (NsisAy)、7 (Sogou) | **4 个未见家族** | 312 | 1,069,012 | 11,712（1.10%） |

train 的每个场景随机取 60 个窗口；val 的 2-Neris 取 60 个，其余全取；test 使用所有合格窗口。

## 2. 特征与图

- 原 CTU-13 binetflow 只有 15 个字段，不是 76 维 CICFlowMeter；
- 构造 **58 维 flow 特征**：13 个数值/派生特征（dur、packets、bytes、rates、平均包长、src byte ratio、TOS 等）+ 45 个类别 one-hot（proto、dir、state 的 top 类别）；
- 构图：flow–host（SrcAddr/DstAddr）与 flow–service（Dport/Proto）；host 节点只有 degree 类特征（不输入 IP 字符串）；service 节点是端口/协议/degree；
- 另加 23 个与主实验同类的**因果跨窗口时序特征**（在场景内计算，避免跨场景污染）；temporal GAT 输入 58+23=81 维；
- 3 seeds：42/2027/3407；默认阈值 0.5；另记录 val 上选出的 F1 阈值，但因 test 与 val 的 Botnet 先验从 7.14% 降到 1.10%，阈值迁移很差（val 阈值在 test 上 FPR 0.045–0.074、F1 0.20–0.30）。**主结果使用默认 0.5 阈值，不在 test 上调阈值。**

## 3. 结果

### 整体 test（未见家族）

| 模型 | AUROC | AP | Attack F1 | Attack Recall | FPR |
|---|---:|---:|---:|---:|---:|
| **时序 GAT 3-seed 集成** | **0.9654** | **0.8205** | **0.8038** | 0.8040 | **0.0022** |
| 静态 GAT 3-seed 集成 | 0.9071 | 0.6718 | 0.6399 | 0.8105 | 0.0080 |
| XGBoost 3-seed 集成 | 0.9420 | 0.6817 | 0.5621 | 0.7836 | 0.0111 |

单 seed 均值：

- 时序 GAT：AUROC 0.9593±0.0056、AP 0.8194±0.0014、F1 0.7675±0.0686；
- 静态 GAT：AUROC 0.9116±0.0208、AP 0.6668±0.0785、F1 0.5809±0.0564；
- XGBoost：AUROC 0.9420、AP 0.6817、F1 0.5621。

这是目前**第一个正向信号**：在未见家族上，时序 GAT 的 AUROC/AP/F1 高于 XGB；时序特征相对静态 GAT 也有明显提升（AUROC 0.9071→0.9654，AP 0.6718→0.8205）。

### 逐家族（时序 GAT 集成）

| 未见家族 | test 窗口 | Botnet | AUROC | AP | Recall@0.5 | FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Menti | 121 | 4,626 | 1.0000 | 0.9958 | 0.9918 | 0.0012 |
| Murlo | 161 | 4,970 | 0.9925 | 0.9729 | 0.9716 | 0.0040 |
| NsisAy | 29 | 2,067 | 0.8136 | 0.0442 | **0.0000** | 0.0005 |
| Sogou | 1 | 49 | 0.9909 | 0.3715 | **0.0000** | 0.0000 |

所以结论不是“跨家族泛化已经解决”：

- Menti / Murlo 几乎满分；
- NsisAy 的排序 AUROC 0.81，但默认阈值下完全检不出；Sogou 只有 1 个窗口/49 条，AP 0.37、默认阈值 recall 0；
- 整体 0.965 的 AUROC 被 Menti/Murlo 主导，不能掩盖两个家族失败。

## 4. Shortcut 审计

- 如果直接把 `SrcAddr` 放进去：train Botnet 源 IP 集合在 test 上 `recall 0.9991、FPR 0、precision 1.0`（11,701/11,712）；
- 因此 **IP 身份绝对不能作为特征**；我们的 GAT/XGB 输入不含 IP 字符串，host 节点只有 degree 类特征；但复现时要用此规则做审计；
- 端口规则较弱：train Botnet 端口集合在 test 上 recall 0.4497、FPR 0.6476，不是简单端口捷径；不过 C2 端口仍可能带来域偏移，后续需做去端口/去 IP 对照。

## 5. 初步判断与下一步

- CTU-13 值得继续：它确实提供了多 C2/多家族验证场景，而且时序 GAT 在未见家族上比 XGB 有优势；但优势不是全部家族，且数据是 2011 年、只有 15 个原始字段，不能直接和 76 维 CICIDS2017 主结果混为一谈。
- 先不把这组结果当“主结果”；它是 **pilot**，需要：
  1. 用全部合格窗口/更多 seeds 复核；
  2. 单独分析 NsisAy/Sogou 为什么失败（阈值、家族/端口/主机特征差异）；
  3. 做 IP/端口 shortcut 对照和更公平的 baseline；
  4. 再决定是否作为“多 campaign Botnet 泛化”章节。
- CESNET-CC25 已完整下载（27 个 C2、32 个样本），但它是实验室 Botnet vs ISP benign 的分离采集，且 Botnet 只有 2 个源 IP；更适合作为下一阶段的多 C2 外部验证，而不是马上替换 CTU-13。

## 6. 文件

- 脚本：`_scan_ctu13.py`、`_prepare_ctu13_pilot.py`、`_build_ctu13_pilot_graphs.py`、`_build_ctu13_pilot_temporal.py`、`_train_ctu13_pilot_gat.py`、`_train_ctu13_pilot_xgb.py`
- 结果：`results/ctu13_pilot_gat_runs.csv`、`results/ctu13_pilot_gat_ensemble.csv`、`results/ctu13_pilot_xgb_runs.csv`、`results/ctu13_pilot_per_family.csv`、`results/ctu13_pilot_shortcut_audit.csv`、`results/ctu13_pilot_window_split.csv`、`results/ctu13_pilot_gat_metrics.json`、`results/ctu13_pilot_xgb_metrics.json`
