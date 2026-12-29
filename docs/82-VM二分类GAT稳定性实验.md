# VM 二分类 GAT 稳定性实验：10-seed 压力测试与集成稳健性

日期：2026-12-29  
代码：`lab/vm_binary_gnn.py`（新增 `--save-seed-probs`）、`lab/vm_binary_stability_analysis.py`  
结果：`results/vm_binary_stability/stability_full_10seed.json`、`results/vm_binary_stability/stability_analysis.json`、`results/vm_binary_stability/probs_full.npz`（逐 seed 概率）

## 0. 结论

**单个 seed 的 full-budget GAT 确实不稳定；部署层用多 seed 概率集成可以消除这个问题。**

- full budget 跑 10 个 seed（42 / 2027 / 3407 / 2024 / 2025 / 1 / 7 / 123 / 999 / 31337）：
  - **9/10 完美**：AUROC 1.0、AP 1.0、Recall@train-calibrated 1% 1.0、36 窗 3/0/0/33；
  - **仅 seed 2027 崩塌**：AUROC 0.5288、AP 0.8068、Recall@train 1% 0.0042、36 窗 1/0/2/33（只检出 Brute，漏 Scan/DoS 两个攻击窗）；
  - full-budget 单 seed 崩塌率 **1/10 = 10%**。
- **所有集成都稳**：
  - 原始 3 seeds（42/2027/3407）：AUROC 1.0、Recall 1.0、36 窗 3/0/0/33；
  - 5 seeds（加 2024/2025）：同样全 1.0、3/0/0/33；
  - 去掉失败 seed 的 9 seeds、以及全部 10 seeds：同样全 1.0、3/0/0/33；
  - **10 个 seed 的全部 C(10,3)=120 个 3-seed 组合、C(10,4)=210 个 4-seed 组合，没有一个坏组合**（每个组合 AUROC=1.0、窗口 recall=1.0、FP=0）。
- 均值 vs 中位数聚合：两者在 3/5/10-seed 上都全部通过；FPR 有 0–0.9% 的小差异，不影响窗口级 0 FP。**默认用均值即可。**

**定位**：这是**系统级缓解**（部署不依赖单个 seed），不是把 seed 2027 的优化问题修好了；单 seed 仍有约 10% 崩塌风险。原有 5% / 1% budget 的 3 个 seed 本来全部正常，本轮只对 full budget 做了 10-seed 压力测试。

## 1. 协议

- 数据 / 模型 / 超参完全沿用 [docs/75](75-vm-binary-gnn.md)：训练 20 个 capture（199 窗 / 58,303 flow），victim8 36 窗 / 5,825 flow；2 层 `HeteroConv/GATConv`（hidden 32、heads 4、lr 3e-3、wd 1e-4、dropout 0.3）；30 epochs；sqrt-inverse 二分类类别权重；target-normal 99 维标准化；victim8 不参与训练、scaler、类别权重、阈值校准或 seed 选择。
- 只跑 **full budget**（崩塌发生在该 budget）；`--no-mlp --no-extra` 跳过 MLP/XGB/LogReg 基线，只训练 GAT 10 次。
- 新增 `--save-seed-probs` 仅用于保存逐 seed 的 train/test `p_attack`，便于做集成组合分析；原训练/评估逻辑未改。
- 原始 3 个 seed 的数值与 docs/75 完全一致（42 AUROC 1.0、2027 AUROC 0.5288、3407 AUROC 1.0），确认复跑可复现。
- 所有分析在 victim8 上仅做评估；没有用 victim8 选 seed / 调参 / 早停。

## 2. Full-budget 10-seed 逐 seed 结果

| seed | AUROC | AP | Recall@train 1% | victim8 FPR@train thr | 36 窗 TP/FP/FN/TN | 判定 |
|---:|---:|---:|---:|---:|---|---|
| 42 | 1.0000 | 1.0000 | 1.0000 | 0.0090 | 3/0/0/33 | 正常 |
| **2027** | **0.5288** | **0.8068** | **0.0042** | 0.0084 | **1/0/2/33** | **崩塌** |
| 3407 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 正常 |
| 2024 | 1.0000 | 1.0000 | 1.0000 | 0.0090 | 3/0/0/33 | 正常 |
| 2025 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 正常 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 正常 |
| 7 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 正常 |
| 123 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 正常 |
| 999 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 正常 |
| 31337 | 1.0000 | 1.0000 | 1.0000 | 0.0090 | 3/0/0/33 | 正常 |

- 崩塌定义：victim8 flow-level AUROC < 0.9；实际 seed 2027 的 AUROC 只有 0.5288，接近随机，且窗口主规则 1/0/2/33。
- 正常 seed 的 AUROC/AP/Recall 全部 1.0；窗口全部 3/0/0/33；victim8 FPR 最多 0.90%（16/1,785，全部是攻击窗内背景 normal，窗口级仍 0 FP）。
- 每个 seed 训练约 31–35 s。

## 3. 集成稳健性

（主规则：flow 阈值 = 训练 Normal 流 p_attack 的 1% 分位；窗口 = 窗内 max p_attack，阈值 = 训练全正常窗 max 分数的 1% 分位；`all_victim8_36` 为 36 窗。）

| 集成 | 聚合 | AUROC | AP | Recall@train 1% | victim8 FPR | 36 窗 TP/FP/FN/TN |
|---|---|---:|---:|---:|---:|---|
| 原始 3 seeds（42/2027/3407） | mean | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 |
| 原始 3 seeds | median | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 |
| 5 seeds（+2024/2025） | mean | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 |
| 5 seeds | median | 1.0000 | 1.0000 | 1.0000 | 0.0090 | 3/0/0/33 |
| 9 seeds（去掉 2027） | mean | 1.0000 | 1.0000 | 1.0000 | 0.0090 | 3/0/0/33 |
| 9 seeds | median | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 |
| 全部 10 seeds | mean | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 |
| 全部 10 seeds | median | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 |

组合分析（10 个 seed 中任选，mean 聚合、flow+window 同时检查）：

| 组合 | 组合数 | 坏组合（AUROC<0.95 或 Recall<0.8 或窗口漏报/误报） | 最小 AUROC | 最小窗口 recall | 最大窗口 FP |
|---|---:|---:|---:|---:|---:|
| 3-seed | 120 | **0** | 1.0000 | 1.0000 | 0 |
| 4-seed | 210 | **0** | 1.0000 | 1.0000 | 0 |

**含义**：虽然单 seed 会有 10% 概率崩塌，但在这个 full-budget victim8 上，只要至少做 3-seed 概率平均，一个坏 seed 会被另外两个好 seed 压住，集成仍然完美。阈值在集成上仍然只用训练数据校准。

## 4. 边界与解释

1. **没有“修掉”坏 seed**：seed 2027 仍是坏的；10-seed 集成能通过是因为 9 个好 seed 的冗余。若某个部署里 2/3 或 3/5 的 seed 同时崩塌，集成未必稳。需要单 seed 稳定时，应该继续研究训练稳定性（如训练内 held-out validation 选 checkpoint、重试/重启 seed、梯度裁剪等），不能用 victim8 选 seed。
2. **只压测了 full budget**：5% / 1% budget 原有 3 seeds 全部正常，本轮没有做 10-seed 压测；因此“崩塌率 10%”是 full-budget 下的估计，不是所有 budget 的统一估计。
3. **基线并非都稳？** docs/75 中 XGBoost-99、LogReg-99、MLP-99 在 3 seeds 的 flow 指标全部 1.0；未观察到崩塌（但只跑了 3 seeds，也没有 10-seed 压测）。若部署必须单模型，XGBoost/LogReg/MLP-99 比单 seed GAT 更稳；代价是失去 GAT 的图结构/temporal 交互。
4. **任务性质不变**：VM 二分类仍是**有监督/少样本**（使用 target attack labels），不是 normal-only 异常检测；victim8 只有 36 窗 / 3 个 attack 窗 / 17 条 Brute flow，结果受实验床限制。
5. **实际部署建议**：VM 二分类用 **≥3 seed 概率平均**，不要把单个 GAT seed 作为唯一检测器；可选 5 seeds 进一步降低风险。报告时主结果写 3-seed ensemble，稳定性证据引用本 10-seed 压测。
6. **和四分类 GAT 的关系**：VM 四分类（docs/73/77）3 seeds 全部 1.0、没有观察到单 seed 崩塌；本问题只出现在二分类 full budget。二分类和四分类是不同任务，不能把本结论直接套到四分类或 CICIDS。

## 5. 复现

```bash
.venv/bin/python lab/vm_binary_gnn.py --budgets full \
  --seeds 42 2027 3407 2024 2025 1 7 123 999 31337 \
  --epochs 30 --no-mlp --no-extra \
  --save-seed-probs results/vm_binary_stability/probs \
  --out results/vm_binary_stability/stability_full_10seed.json
.venv/bin/python lab/vm_binary_stability_analysis.py
```

输出：
- `results/vm_binary_stability/stability_full_10seed.json`：完整 10-seed 结果与 10-seed 集成指标；
- `results/vm_binary_stability/probs_full.npz`：逐 seed 的 train/test `p_attack`；
- `results/vm_binary_stability/stability_analysis.json`：逐 seed 判定、3/5/9/10-seed 集成、120 triples / 210 quartets 统计。
