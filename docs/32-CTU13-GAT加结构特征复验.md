# CTU-13：把同样的 16 个结构特征也加给 GAT

日期：2026-12-25  
前置：`docs/31-CTU13图结构强基线.md`

## 1. 做了什么

把 XGBoost 强基线使用的同一批 16 个窗口内图结构特征（degree、unique neighbor 数、窗口规模、degree 比等）先按 train 标准化，再追加到 GAT 的 flow 输入：

- 原始静态 GAT：58 维 → GAT+结构：74 维；
- 原始时序 GAT：81 维 → GAT+结构+时序：97 维；
- 3 seeds（42/2027/3407）；其他训练设置与之前完全一致。

## 2. 结果（未见家族 test，3-seed 集成）

| 模型 | 输入 | AUROC | AP | F1 | Recall | FPR |
|---|---|---:|---:|---:|---:|---:|
| 静态 GAT（原版） | 58 flow | 0.9071 | 0.6718 | 0.6399 | 0.8105 | 0.0080 |
| **静态 GAT + 结构** | 58 flow + 16 struct | 0.9251 | **0.4238** | 0.7087 | 0.7592 | 0.0042 |
| **时序 GAT（原版）** | 58 flow + 23 temporal | **0.9654** | **0.8205** | **0.8038** | 0.8040 | **0.0022** |
| 时序 GAT + 结构 | 58 flow + 16 struct + 23 temporal | 0.9203 | 0.7074 | 0.5739 | 0.7920 | 0.0107 |
| XGBoost + 结构 + 时序（强基线） | 58 flow + 16 struct + 23 temporal | 0.9412 | 0.8328 | **0.8755** | 0.7954 | **0.0002** |

## 3. 结论

**给 GAT 加同样的 16 个结构特征没有帮助，反而明显变差：**

- 时序 GAT：AUROC 0.9654→0.9203，AP 0.8205→0.7074，F1 0.8038→0.5739，FPR 0.0022→0.0107；
- 静态 GAT：F1 0.6399→0.7087，但 AP 0.6718→0.4238，说明只是把阈值往保守方向推，排序/查准能力下降；
- 训练验证集 AUC 很高（0.99+），但测试明显下降，表现出对训练家族结构统计的过拟合；
- 追加后仍不如 `XGBoost + 结构 + 时序`（F1 0.8755、AP 0.8328、FPR 0.0002）。

因此：

1. “GAT 加同样的结构特征就能反超”不成立；
2. 在当前 CTU-13 pilot 上，最强的是 `XGBoost + 图结构 + 时序`（F1/AP/FPR），时序 GAT 只在 AUROC 上领先；
3. 不建议继续给 GAT 堆手工结构特征；CTU-13 这组应作为“边界/强基线对照”记录，而不是“GAT 完胜 XGB”的证据。

## 4. 文件

- 脚本：`_train_ctu13_pilot_gat_struct.py`
- 结果：`results/ctu13_pilot_gat_struct_runs.csv`、`results/ctu13_pilot_gat_struct_ensemble.csv`、`results/ctu13_pilot_gat_struct_metrics.json`、`results/ctu13_pilot_gat_struct_per_family.csv`
