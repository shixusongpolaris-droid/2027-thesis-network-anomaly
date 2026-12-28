# 路线 1：时序异构图 GNN 异常检测 pilot（负结果）

日期：2026-12-28 14:04–14:11  
目标：按论题“时序异构图神经网络”补异常检测 GNN 主方法，尝试替换/增强 v2.1 AE；不改冻结 AE。

## 1. 试了什么

以 victim4 / victim7（新机器）为目标，目标 Normal 前 7 窗训练、后 4 窗校准；v2.1 窗口聚合规则不变；不使用目标攻击标签。

1. **目标 Normal-only HeteroGAT 图自编码器（GAE）**
   - 2 层 HeteroGAT → flow embedding → 线性 decoder 重构 99 维；
   - 训练时对 flow 特征随机 mask 25%；
   - 3 seeds（42/2027/3407）。
2. **GAE + CICIDS Normal 图预训练**
   - 212 个 CICIDS train 图、258,347 条 normal flow；每 epoch 采 16 图，只对 normal 节点算 reconstruction loss；
   - 再联合目标 Normal 图。
3. **GAE 全 mask 版本**
   - 训练/推理把 flow 输入全部置 0，只让 host/service 图上下文重构 flow。
4. **CICIDS temporal GAT embedding + 目标 Normal one-class**
   - 用已训练的时序异构图 GAT（CICIDS 六分类）提取 32 维 flow embedding；
   - 目标 Normal 做均值/协方差/类概率基线，异常分数 = Euclidean / Mahalanobis / 1−P(Normal)。
5. **GNN embedding + 99 维特征 hybrid AE**
   - 131 维输入（99 + 32），只用目标 Normal 训练 AE；v2.1 规则。

## 2. 结果（窗口级，跳过首窗 warm-up）

| 方法 | victim4 | victim7 | 说明 |
|---|---:|---:|---|
| 冻结 AE v2.1（参考） | **3/0/0/2** | **3/0/0/1** | 3/3；Brute 由 AE 检出 |
| GAE target-normal only | 2/0/1/1 | 2/0/1/1 | 漏 Brute；Scan/DoS 靠 n 规则 |
| GAE + CICIDS Normal pretrain | 2/0/1/1 | 2/0/1/1 | 漏 Brute；warm-up 正常窗未误报 |
| GAE 全 mask（仅图上下文） | 2/0/1/1 | 2/0/1/1 | 漏 Brute；图上下文对 brute 不敏感 |
| GAT embedding Mahalanobis | 2/0/1/1 | 2/0/1/1 | 漏 Brute；Scan/DoS 靠 n 规则 |
| GAT embedding Euclidean | 2/1/1/0 | 2/0/1/1 | 正常窗 10:50 误报 |
| GAT embedding 1−P(Normal) | 2/1/1/0 | 2/0/1/1 | 正常窗 10:50 误报 |
| GNN embedding + AE hybrid | 3/1/0/1 | 2/0/1/1 | victim4 多一个 FP；无改善 |

## 3. 结论

- **GNN 异常检测 pilot 没有成功**：
  - 只有 Scan/DoS 被检出，而且大多还是靠 `n > 2×max_normal` 的窗口规模规则，不是 GNN 分数本身；
  - **Brute 17 条 flow 全部漏检**；GNN 的重构/embedding 把极小攻击平滑掉了；
  - Pre-trained CICIDS GAT embedding 的 one-class 也不行，且有正常窗误报；
  - hybrid 没有超过 AE。
- 目前**不能把 GNN 异常检测作为主方法**；冻结的 AE v2.1 仍是唯一 3/3、0 FP 的异常检测结果。
- GNN 的强项仍然是 **attack type recognition**（CICIDS 六分类 temporal hetero GAT 已经完成；VM 少样本 GAT 级联也有旧结果）。

## 4. Fallback 建议

1. **保留论题主线**：
   - 时序异构图 GNN → 攻击类型识别；
   - 正常基线 AE v2.1 → 异常检测门控；
   - 论文题目可表述“基于时序异构图神经网络的流量异常检测与攻击类型识别”，在方法章节说明 GNN 主要用于类型识别、AE 作为无监督异常检测 baseline/gate（但这是折中，和“GNN 做异常检测”不完全一致）。
2. **GNN 多分类立即做**（更容易出成果）：
   - CICIDS 六分类：已有；
   - VM 四分类（Normal/Scan/Brute/DoS）：5%/1% 目标标签 few-shot；之前 GAT 级联 5% 标签 0.9998；
   - 这是“时序异构图 GNN”的直接成果，能保证毕业设计有 GNN 主结果。
3. 如果坚持“GNN 异常检测”作为题目核心：
   - 需要换更合适的 GNN 异常设计（例如带目标监督锚点的图异常检测、graph-level 结构异常、边重构）；
   - 或接受监督/少样本 GNN 异常检测（用少量目标标签），但这不再是 normal-only；
   - 风险高，需要额外时间；现有证据不乐观。

## 5. 文件

- `lab/gnn_anomaly_pilot.py`（GAE 目标-only）
- `lab/gnn_anomaly_pilot2.py`（CICIDS Normal 预训练）
- `lab/gnn_anomaly_pilot3.py`（全 mask）
- `lab/gnn_embedding_anomaly.py`（预训练 GAT embedding one-class）
- `lab/gnn_ae_hybrid.py`（embedding+AE hybrid）
- `results/gnn_anomaly_pilot*.json`、`gnn_embedding_anomaly.json`、`gnn_ae_hybrid.json`
