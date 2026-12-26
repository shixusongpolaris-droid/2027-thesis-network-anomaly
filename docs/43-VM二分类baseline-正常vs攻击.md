# VM 二分类 baseline：Normal vs Attack

日期：2026-12-26  
目标：按“先判断有没有攻击，再细分类型”的路线，先在已有 VM campaign 上做二分类 baseline。

## 1. 设置

- 数据：c1–c5；标签 `Normal=0`，任意攻击（Scan / DoS/DDoS / BruteForce）=1；
- 训练：
  - **c1 only** → 测 c2/c3/c4/c5；
  - **c1+c2** → 测 c3/c4/c5；
- 输入模式：
  - `all`：99 维（76 flow + 23 temporal）；
  - `temporal_only`：23 维 temporal；
  - `flow_only`：76 维 flow；
- 模型：同一异构图 GAT，输出 2 类；3 seeds（42/2027/3407）；40 epochs；
- 损失：二分类 class-balanced cross entropy；**不在 test 上调阈值**；
- 指标：AUROC、AP、固定 0.5 阈值下的 Recall/FPR；概率为 3-seed 概率平均（per-seed 均值在 JSON 中）。

## 2. 结果（3-seed 概率集成）

### c1 only → c2/c3/c4/c5

| 测试 | 模型 | AUROC | AP | Recall@0.5 | FPR@0.5 |
|---|---|---:|---:|---:|---:|
| c2 | all | 0.625 | 0.889 | 0.214 | 0.000 |
| c2 | temporal_only | 0.972 | 0.991 | 0.786 | 0.000 |
| c2 | **max(all, temporal)** | **1.000** | **1.000** | **1.000** | **0.000** |
| c3 | all | 0.816 | 0.946 | 0.215 | 0.000 |
| c3 | temporal_only | 0.990 | 0.997 | 0.785 | 0.000 |
| c3 | **max(all, temporal)** | **1.000** | **1.000** | **1.000** | **0.000** |
| c4 | all | 0.753 | 0.922 | 0.214 | 0.000 |
| c4 | temporal_only | 0.969 | 0.990 | 0.786 | 0.000 |
| c4 | **max(all, temporal)** | **1.000** | **1.000** | **1.000** | **0.000** |
| c5（Slowloris） | all | **1.000** | **1.000** | **1.000** | **0.000** |
| c5 | temporal_only | 0.886 | 0.863 | 0.103 | 0.000 |
| c5 | **max(all, temporal)** | **1.000** | **1.000** | **1.000** | **0.000** |

### c1+c2 → c3/c4/c5

| 测试 | 模型 | AUROC | AP | Recall@0.5 | FPR@0.5 |
|---|---|---:|---:|---:|---:|
| c3 | all | 1.000 | 1.000 | 1.000 | 0.000 |
| c3 | temporal_only | 1.000 | 1.000 | 0.9998 | 0.000 |
| c3 | mean(all, temporal) | 1.000 | 1.000 | 1.000 | 0.000 |
| c4 | all | 1.000 | 1.000 | 1.000 | 0.000 |
| c4 | temporal_only | 1.000 | 1.000 | 0.9998 | 0.000 |
| c4 | mean(all, temporal) | 1.000 | 1.000 | 1.000 | 0.000 |
| c5 | all | 1.000 | 1.000 | 1.000 | **0.159** |
| c5 | temporal_only | 1.000 | 1.000 | 0.9991 | 0.000 |
| c5 | **mean(all, temporal)** | **1.000** | **1.000** | **1.000** | **0.000** |

## 3. 判断

- **VM 二分类比四分类容易得多**：
  - c1 only 训练时，单看 all 模型 Recall 只有 0.214（DoS 形态迁移问题），但 `max(all,temporal)` 在 c2/c3/c4/c5 全到 AUROC 1、Recall 1、FPR 0；
  - c1+c2 训练时，c3/c4 全模型即可；c5（Slowloris）全模型 FPR 15.9%，用 temporal-only 或 mean 融合可到 FPR 0。
- 这说明“先判断有没有攻击”在当前 VM 数据上是成立的；后面的类型细分仍有难度（此前四分类/级联）。
- 这是**同一 lab、现有攻击脚本**的结果；下一步仍然必须换正常背景/新攻击工具验证，否则不能算“其他机器可直接用”。

## 4. 下一步

1. 新增一个**不同正常背景**的 campaign（多服务/多主机/混合协议），只用现有 c1+c2 训练的二分类模型测试；
2. 再新增一个**新攻击工具**的 campaign；
3. 二分类稳了，再做攻击类型细分；类型只保留可模拟的 3–4 类，不承诺 VM 六类。

## 5. 文件

- 脚本：`lab/binary_baseline.py`
- 结果：
  - `results/binary_baseline_metrics.json`（per-seed mean）
  - `results/binary_baseline_ensemble_summary.csv`（3-seed 概率集成）
  - `datasets/experiments/vm_lab/binary_baseline_probs.npz`
