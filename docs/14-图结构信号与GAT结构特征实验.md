# 图结构信号与 GAT 结构特征实验

日期：2026-12-24  
问题：直觉上 Scan、DDoS、Botnet 的图形状不同，为什么当前 GAT 没有超过 XGBoost？

相关脚本：

- `scripts/_graph_structure_probe.py`
- `scripts/_graph_structure_probe_ablate.py`
- `scripts/_train_7class_struct_gat.py`

相关结果：

- `results/cicids2017_graph_structure_probe.csv`
- `results/cicids2017_graph_structure_gat.csv`

---

## 1. 先直接回答

**“不同攻击有不同的图形状”这个判断是对的，而且在这份数据里信号非常强。**
问题不是图里没信号，而是**当前 GAT 没把这些结构信号有效地用起来**。

---

## 2. 只用图结构能分到多好？

从每个窗口的边来构造 16 个结构特征（不使用任何 76 维 flow 特征）：

- 一个 flow 作为源/目的时的 host degree、service degree；
- 每个源 host 的 unique destination / unique service 数；
- 每个目的 host 的 unique source / unique service 数；
- 每个 service 的 unique source / unique destination 数；
- 窗口内 flow 数 N、host 数 H、service 数 S 及其 log1p；
- source/destination 度的比值。

用与七类 GAT 完全相同的 train/val/test 窗口切分，训练一个 XGBoost，测试集结果：

| 结构特征组 | 特征数 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| 只用窗口大小（N/H/S） | 3 | 0.6348 | 0.1990 |
| 只用 degree 类特征 | 7 | 0.8826 | 0.7919 |
| 只用 unique-neighbor 类特征 | 6 | 0.8279 | 0.6803 |
| degree + unique，不含窗口大小 | 13 | 0.9785 | 0.9750 |
| 全部结构特征 | 16 | **0.9853** | **0.9827** |

结论：**图结构本身含有非常强的攻击类型信号**。即便去掉 N/H/S 这三个窗口级总数，仍然有 Macro-F1=0.9750。这不太可能是“没有形状信息”，也不是简单只看窗口大小。

---

## 3. 把结构特征加到 GAT 后

保持原 GAT 架构、seed 42、同样的 train/val/test 和早停逻辑不变，只把 16 个标准化后的结构特征拼到 flow 节点输入末尾（76 → 92 维）：

| 模型 | 输入 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| GAT plain（原基线，seed 42） | 76 flow | 0.8788 | 0.6784 |
| GAT + 结构特征（seed 42） | 76 flow + 16 结构 | **0.9572** | **0.8804** |
| XGBoost（原基线） | 76 flow | 0.9534 | 0.9378 |
| XGBoost + 结构特征（seed 42） | 76 flow + 16 结构 | **0.9855** | **0.9878** |

GAT 的 Macro-F1 从 0.6784 提高到 0.8804（+0.2020），说明当前 GAT 的问题至少有相当一部分是**没有把显式的图结构描述喂给模型/没学到**，而不是异构图方向本身错误。

但也必须如实说：加了同样结构特征后，XGBoost 仍达到 Macro-F1 0.9878，GAT 仍是 0.8804。**“结构有优势”和“当前 GAT 超过 XGBoost”是两件事。**

---

## 4. 为什么原 GAT 没利用到？

当前构图/模型的节点特征较少：

- host 节点只有 2 维：`log1p(hdeg)`、`hdeg`；
- service 节点只有 3 维：端口、协议、`log1p(sdeg)`；
- flow 节点是 76 维流量统计本身；
- 模型只有 2 层、32 维 hidden、4 heads，并且是 flow 节点的节点分类。

因此，“一个源 host 连了多少个不同目的 host/port”“某个 service 的被多少源访问”这些在本实验里最有判别力的统计量，**原模型没有直接作为特征给出**。GAT 的两层消息传递能否从邻居学出来，受训练、容量和消息聚合方式限制；而我们的结构探针证明，单靠这些统计量 XGBoost 就能到 0.98 左右。

另外，GAT 的类别间差异也很大：加结构特征后 DoS F1 从 0.03 提升到 0.79、DDoS 从 0.80 到 0.94，但 Botnet 仍只有 0.66；结构特征虽然提升了整体，但稀有类还没解决。这是下一步该看的地方，而不是简单说“GAT 不行”。

---

## 5. 这个结果的边界

- 目前只有 **seed 42 单次**结果；必须补 3 seeds 均值±std 才算主结果。
- 结构特征是从整个窗口的图算出来的，评估时和原实验一样使用“混合窗口”口径；若要部署到真实流，要避免依赖只有离线才能知道的全窗口统计，或明确这是准在线窗口级检测。
- 结构探针的 0.98 不代表未来跨数据集也高；它首先证明**在 CICIDS2017 内部，拓扑是极强的信息源**。
- 下一步应做：
  1. 结构增强版 GAT 的 3 seeds 稳定性；
  2. 逐类特征组消融（degree / unique / window）并剔除可能的数据集捷径；
  3. 看结构特征能否帮助 CIC-DDoS2019 迁移与 VM 模拟案例图；
  4. 再决定是否把结构特征同时加到 host/service 节点，或把它作为 GAT 的残差输入。
