# 第二层改进：CICIDS Normal + 目标 Normal 的异常检测

日期：2026-12-26  
目标：继续不用攻击标签；解决 docs/45 中“只用 CICIDS Normal 对 ab HTTP 失败”的问题。

## 1. 设置

- 对每个目标 campaign：
  - 目标 Normal 按 **70% / 30%** 分为 train / calibration；
  - 训练集 = **CICIDS2017 train Normal 30,000 条** + **目标 Normal train**；
  - 目标 Normal calibration **不参与训练**，只用于定异常阈值（99%/95% 分位）；
  - 目标攻击 flow **完全不参与训练和阈值**，只用于评估；
- 特征：99 维（76 flow + 23 temporal）；
- 模型：Autoencoder（99→64→32→64→99；MSE 重构误差；3 seeds 平均；80 epochs）；
- 没有任何攻击标签。

## 2. 结果

| 测试 | 目标 Normal train / cal | AUROC | AP | Recall@目标FPR1% | Recall@目标FPR5% |
|---|---:|---:|---:|---:|---:|
| c1（hping SYN DoS） | 142 / 62 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| c2（ab HTTP flood） | 1,172 / 503 | **0.9991** | **0.9994** | **1.0000** | **1.0000** |
| c3（ab HTTP flood） | 1,061 / 455 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| c4（ab HTTP flood） | 1,187 / 509 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| c5（Slowloris） | 1,135 / 487 | **0.9999** | **0.9999** | **1.0000** | **1.0000** |

## 3. 对比 docs/45

- 只用 CICIDS Normal 时：
  - c1 AUROC 0.996、c5 0.989；
  - **c2/c3/c4 ab HTTP 失败：AUROC 0.27–0.32，Recall 0.21**。
- 加入目标 Normal 训练（仍然没有任何攻击标签）后：
  - c1/c2/c3/c4/c5 全部 AUROC ≥ 0.9991、Recall@FPR1% = 1.0；
  - 目标 Normal 的 calibration 部分是留出的，阈值没有在训练 Normal 上过拟合。

这说明：**CICIDS Normal 负责提供通用的“正常先验”，目标 Normal 负责把源域正常分布拉回目标域**；两者结合后，异常检测在现有 VM 数据上基本全对。

## 4. 边界

- 仍然只是同一套 VM lab、同一套正常流量脚本、现有攻击工具；
- 仍未做新的正常背景 / 新攻击工具 campaign；
- Autoencoder 打分这么高说明当前场景“正常/异常”差异很大，不代表真实网络；
- 目标 Normal 的 70% 用于训练、30% 留出校准；这符合“可以给大量正常流量”的前提，但如果目标机器完全不给正常流量，仍然不成立；
- 下一步应该做：**新正常背景 + 新攻击工具** 的 campaign，验证这种“外部正常 + 目标正常”的 AE 是否还能检出。

## 5. 文件

- 脚本：`lab/cicids_plus_target_normal_ae.py`
- 结果：`results/cicids_plus_target_normal_ae_metrics.json`
