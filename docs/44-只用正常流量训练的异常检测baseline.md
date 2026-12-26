# 只用正常流量训练的异常检测 baseline

日期：2026-12-26  
目标：不依赖目标机器的攻击标签；只用正常流量训练/校准，测试时再出现攻击流量。

## 1. 设置

- 每个 campaign 的 99 维向量：76 个 CICIDS2017 顺序 flow 特征 + 23 个因果时序特征；
- **训练只使用 Normal flow**；攻击 flow 只在测试时出现，不参与训练、不作为负样本、不参与阈值选择；
- 两种“正常数据”来源：
  - **固定来源**：用 c1+c2 的 Normal（1,879 条）训练，测 c3/c4/c5；
  - **留一 campaign**：对每个 campaign，用其余 4 个 campaign 的 Normal 训练，测被留出的 campaign；
- 两种无监督异常分数：
  1. **IsolationForest**（300 棵树，3 seeds 平均）；
  2. **Autoencoder**（99→64→32→64→99，MSE 重构误差，3 seeds 平均）；
- 阈值：目标 campaign 的 Normal 分数的 99% / 95% 分位（只用目标正常流量校准；不用攻击标签）；
- 评价：AUROC、AP、目标正常 FPR=1% 下的攻击 Recall。

## 2. 固定来源：c1+c2 Normal 训练 → c3/c4/c5

| 测试 | 模型 | AUROC | AP | Recall@目标FPR1% |
|---|---|---:|---:|---:|
| c3 | IsolationForest | 0.9987 | 0.9993 | 0.9998 |
| c3 | **Autoencoder** | **1.0000** | **1.0000** | **1.0000** |
| c4 | IsolationForest | 0.9974 | 0.9985 | 0.9967 |
| c4 | **Autoencoder** | **1.0000** | **1.0000** | **1.0000** |
| c5 | IsolationForest | 0.9997 | 0.9997 | 1.0000 |
| c5 | **Autoencoder** | **1.0000** | **1.0000** | **1.0000** |

## 3. 留一 campaign：其余 Normal 训练

| 留出测试 | Autoencoder AUROC | Autoencoder Recall@FPR1% | IsolationForest AUROC | IsolationForest Recall@FPR1% |
|---|---:|---:|---:|---:|
| c1（hping SYN DoS） | **1.000** | **1.000** | 0.949 | 0.257 |
| c2（ab HTTP flood） | **0.9991** | **1.000** | 0.986 | 0.259 |
| c3（ab HTTP flood） | **1.000** | **1.000** | 0.999 | 0.9998 |
| c4（ab HTTP flood） | **1.000** | **1.000** | 0.991 | 0.412 |
| c5（Slowloris） | **1.000** | **1.000** | 0.999 | 1.000 |

## 4. 这说明了什么

- **只用正常流量训练，确实可以检测出 VM 上的攻击**；Autoencoder 在固定来源和留一 campaign 下都到 AUROC≈1、目标 FPR 1% 时 Recall≈1；
- 这意味着不需要先对目标机器发起攻击、也不需要目标机器的攻击标签；只需要正常流量训练模型，并在目标机器上收集一段正常流量做阈值校准；
- 这是一个比“先打目标机 → 标注 → 监督二分类”更接近你原始目标的结果。

## 5. 必须说清楚的边界

- 这是 flow 级 99 维特征（含 23 维时序特征）的异常检测，**还没有把异构图 GAT 接进来**；下一步可以把图的 embedding/图重构误差作为异常分数；
- 目标 campaign 的 normal 用于阈值校准；如果完全不给目标正常流量，阈值不可校准，零样本异常检测还没验证；
- 这还是同一套 lab、同一套正常流量脚本；还没有换新的正常背景/新的攻击工具验证；
- Autoencoder 在 c1–c5 上都太完美，要警惕“正常流量特征高度规律、攻击差异极大”导致的过易；需要用新背景/新工具确认，不能直接写成真实网络泛化；
- 测试分布中，c2/c3/c4 的攻击占多数，c1 也是；AUROC/AP 仍然按不平衡数据看；我们用目标 FPR 固定下的 Recall 作为可操作指标。

## 6. 文件

- 脚本：`lab/benign_anomaly_baseline.py`、`lab/benign_anomaly_loco.py`
- 结果：
  - `results/benign_anomaly_metrics.json`
  - `results/benign_anomaly_loco_metrics.json`
