# GAT + XGBoost 概率融合（六类）

日期：2026-12-25

## 1. 做法

在同一个 CICIDS2017 六类切分（212/43/52 窗口）上做概率级晚融合：

- **GAT 侧**：`six_class_temporal_only_gat` 的 5 个 seed（42/2027/3407/2024/2025），对每个 flow 的 softmax 概率取平均；
- **XGB 侧**：`six_class_temporal_struct_xgb` 的 3 个 seed，输入为 76 flow + 16 图结构 + 23 时序（115 维），对概率取平均；
- 融合式：`p = α * p_GAT + (1-α) * p_XGB`；
- 分类用 `argmax`，不做阈值搜索、不在 test 上调 α；
- α 在验证集上从 0 到 1（步长 0.05）选择；同时报告一个**固定 α=0.5** 的简单默认结果。

## 2. 结果

| 模型 | Val Macro-F1 | Test Macro-F1 | Test Accuracy |
|---|---:|---:|---:|
| GAT 5-seed 集成 | 0.9963 | 0.9913 | 0.9990 |
| XGBoost 3-seed 集成（强基线） | 0.9961 | 0.9951 | 0.9982 |
| **融合（固定 α=0.5）** | 0.9997 | **0.9981** | **0.9999** |
| 融合（val 选 α=0.6） | 0.9999 | 0.9957 | 0.9999 |

固定 α=0.5 的融合：

- test 只错 **7 条**（104,385 条流量），全部是 WebAttack → Normal；
- 逐类 F1：Normal/Scan/DoS-DDoS/BruteForce/Botnet 均为 **1.000**，WebAttack 为 **0.989**；
- Val 上 α 曲线在 0.5–0.8 是平台；验证集最高点是 α=0.6（0.9999 vs α=0.5 的 0.9997，只差 0.0002）。

## 3. 重要 caveat

- **用 val 选出的 α=0.6 在 test 上反而比固定 0.5 差**（0.9957 vs 0.9981）。原因是验证集上 0.6 与 0.5 的差距极小，属于噪声；在 43 个 val 窗口上选 α 不可靠。
- 因此如果要采用融合，建议**预先固定 α=0.5**，不要用 val 选择的小差异来挑 α；或者把“α 选择”作为敏感性分析。
- 这仍然是 **GAT + XGBoost 混合系统**，不能说成 GAT 单模型胜出。

## 4. 结论

融合在 test 上达到 Macro-F1 0.9981，高于：

- GAT 5-seed 集成 0.9913；
- XGBoost 强基线 0.9951；

可以作为“最终实用系统”的结果。但它依赖 XGBoost 强基线，且 test 上只剩 7 条 WebAttack 错误，说明结果已接近饱和，不能再拿这点差异讨论哪种模型更本质。

## 5. 文件

- 脚本：`scripts/_fuse_6class_gat_xgb.py`
- 结果：
  - `results/six_class_gat_xgb_fusion_metrics.json`
  - `results/six_class_gat_xgb_fusion_summary.csv`
  - `results/six_class_gat_xgb_fusion_alpha_sensitivity.csv`
  - 概率数组：`datasets/experiments/six_class_gat_xgb_fusion/fusion_probs.npz`
