# CICIDS Normal 到底有没有用？——目标 Normal-only 消融

日期：2026-12-28 13:56  
问题：用户质疑“v2.1 的性能可能只是目标 Normal 在起作用，CICIDS Normal 未必有用”。此前只有 CICIDS-only 失败、CICIDS+target 成功的对照，**没有做过 target-only**；本文件补上。

## 1. 做法

- 对 v2.1 冻结模型做单变量消融：**训练集只保留目标 Normal 70%**，完全去掉 CICIDS Normal 30,000；
- 其他全部不变：
  - 同样的 99 维特征；
  - 同样的 AE 99→64→32→64→99，3 seeds；
  - 同样的目标 Normal 30% calibration 99% 分位阈值；
  - 同样的 v2.1 规则：`(n≥40 & full_frac≥.05 & high_count≥6) or n>2×max_normal_window_flows`；
  - 同样只跳过首窗 warm-up；
- 与冻结 v2.1（CICIDS Normal + target Normal）逐数据集对比。

## 2. 结果

| 数据集 | 仅目标 Normal | 冻结 v2.1（CICIDS+目标） | 差异 |
|---|---:|---:|---|
| c6 | **2/0/1/2** | 3/0/0/2 | 目标-only 漏 20:50 Brute |
| c7 | 3/0/0/3 | 3/0/0/3 | 相同 |
| c8 | 3/0/0/1 | 3/0/0/1 | 相同 |
| victim2 | 3/0/0/2 | 3/0/0/2 | 相同 |
| victim3 | 3/0/0/3 | 3/0/0/3 | 相同 |
| victim4 | 3/0/0/2 | 3/0/0/2 | 相同 |
| victim5 | 3/0/0/2 | 3/0/0/2 | 相同 |
| victim6 | 3/0/0/2 | 3/0/0/2 | 相同 |
| victim7 | 3/0/0/1 | 3/0/0/1 | 相同 |
| **合计** | **26 TP / 0 FP / 1 FN / 18 TN** | **27 TP / 0 FP / 0 FN / 18 TN** | 差 1 个攻击窗 |

## 3. 具体差异

- 只有 c6 的 **20:50 BruteForce**（73 flow，17 条攻击）变化：
  - target-only：`full_frac=0.0`、`high_count=0` → 漏；
  - full（带 CICIDS Normal）：`full_frac=.1096`、`high_count=8` → 检出；
- c6 其他两个攻击窗、以及其余 8 个数据集全部一致；
- victim7 还有一个反方向的现象：
  - full v2.1 的 warm-up 13:35 正常窗 `high_count=6`（不跳过会误报）；
  - target-only 的 13:35 正常窗 `full_frac=.0256`、`high_count=2`（不跳过也不报）。

## 4. 结论

**用户的怀疑基本成立：**

1. 在现有实验里，**主要性能来自目标 Normal**；只用目标 Normal 的 AE 已经能 26/27 攻击窗口、0 误报；
2. **CICIDS Normal 的可见贡献只有 1 个 c6 Brute 窗口**，不能据此说“CICIDS Normal 是必要的”；
3. 之前“CICIDS Normal 提供通用先验”的说法，证据不足；目前只能说“可能有边际帮助，尤其在极小 Brute 上”；
4. 仍然要注意：
   - target-only 依然使用 **CICIDS 训练集的 flow/temporal 标准化统计量**（`scaler_6class.npz`、T μ/σ）；严格“完全不用 CICIDS”还需要 normal-only scaler 的对照；
   - 只做了一次消融；c6 只是 1 个 17 条 flow 的 Brute；结论不能过度外推；
   - CICIDS-only 之前确实失败（c2–c4 ab AUROC .27–.32；docs/45），所以现状是：
     - CICIDS-only：不足；
     - target-only：几乎够；
     - both：多救 1 个 c6 Brute 窗。
5. 论文/中期应如实写 **3-way 消融**：
   - CICIDS-only → 失败；
   - target-only → 26/27；
   - CICIDS+target → 27/27；
   - “外部 Normal 有用”这个结论要弱化为“边际帮助，非必要”；主要贡献是目标正常基线。

## 5. 影响

- 不影响冻结的 v2.1（没改模型/规则）；
- 但影响论文叙事：不能把 CICIDS Normal 说成关键组件；需要补充“target-only”作为主要消融；
- 下一阶段外部数据训练多分类时，必须更重视 **目标域 Normal/目标域数据**，不能假设 CICIDS 直接迁就有效。

## 6. 文件

- 脚本：`lab/ablation_cicids_normal_v21.py`
- 结果：`results/ablation_cicids_normal_v21.json`
