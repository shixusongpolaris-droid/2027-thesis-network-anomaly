# 第二层：只用 CICIDS2017 Normal 训练的异常检测

日期：2026-12-26  
目标：严格按用户设想——外部数据集只看正常流量 → 冻结 → VM 只给正常流量定阈值 → 测攻击。

## 1. 设置

- 训练数据：**只取 CICIDS2017 train 的 Normal flow**（258,347 条中抽样 30,000 条），**没有任何 VM 数据**；
- 固定 99 维：CICIDS2017 的 76 flow + 23 temporal；
- 模型：Autoencoder（99→64→32→64→99，MSE 重构误差）和 IsolationForest；
- 3 seeds（42/2027/3407）概率/分数平均；
- 冻结模型后，只用目标 VM campaign 的 **Normal** 分数 99% / 95% 分位作为阈值；
- 目标 VM 的攻击 flow **不参与训练、不参与阈值、不参与模型选择**，只用于最后计算 AUROC/AP/Recall；
- 先测 c1–c5（每个 campaign 单独用自己的 Normal 定阈值）。

## 2. 结果

### Autoencoder

| 测试 | AUROC | AP | Recall@目标FPR1% | Recall@目标FPR5% |
|---|---:|---:|---:|---:|
| c1（hping SYN DoS） | **0.9958** | **0.9998** | **0.9958** | **0.9958** |
| c2（ab HTTP flood） | 0.3156 | 0.7222 | 0.2123 | 0.2123 |
| c3（ab HTTP flood） | 0.2668 | 0.7280 | 0.2123 | 0.2123 |
| c4（ab HTTP flood） | 0.3242 | 0.7214 | 0.2104 | 0.2104 |
| c5（Slowloris） | **0.9890** | **0.9847** | **0.9922** | **0.9922** |

### IsolationForest

| 测试 | AUROC | Recall@目标FPR1% |
|---|---:|---:|
| c1 | 0.004 | 0.004 |
| c2 | 0.787 | 0.787 |
| c3 | 0.786 | 0.786 |
| c4 | 0.787 | 0.787 |
| c5 | 0.112 | 0.112 |

## 3. 结论

**第二层只部分成功，不是全面成功。**

- CICIDS2017 Normal 训练的 Autoencoder 能检出：
  - c1 的 hping3 SYN DoS（AUROC 0.996，Recall 0.996）；
  - c5 的 Slowloris（AUROC 0.989，Recall 0.992）；
- 但 **c2/c3/c4 的 ab HTTP flood 失败**：AUROC 0.27–0.32（低于随机），Recall 0.21；
  - 也就是说在 CICIDS 的 Normal 模型看来，VM 的 ab 攻击反而比 VM 的 Normal 更像“正常”；
- IsolationForest 结果不稳定，不采用。

原因仍然是**源域 Normal 与目标 VM Normal 的分布差异**：
- hping SYN 和 Slowloris 的流量形态离 CICIDS Normal 很远，能检出；
- ab HTTP flood 与 CICIDS 的 Normal HTTP 比较接近，同时 VM 的 Normal 又和 CICIDS Normal 不同，导致源训练 AE 的排序在 ab 上反转。

## 4. 离“可用”还差什么

现在只是：

> CICIDS2017 Normal → 冻结 → VM Normal 阈值 → 检测；对 hping/Slowloris 有效，对 ab HTTP flood 失败。

下一步若要达到“第二层就很好了”，可试：

1. **外部 Normal + 目标 Normal 一起训练 AE / 微调**（仍然不用任何攻击标签）；
2. **Normal 数据的域适应**：用目标 Normal 做特征分布对齐（不是用攻击）；
3. **换正常背景/攻击工具**再验证，避免只在现有 c1–c5 上判断；
4. 如果仍不行，说明只用外部 Normal 的异常检测也受域偏移限制，应回到少量目标 Normal 训练（docs/44）或少量标注（docs/39）。

## 5. 文件

- 脚本：`lab/cicids_normal_anomaly.py`
- 结果：`results/cicids_normal_anomaly_metrics.json`
