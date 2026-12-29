# 主 GAT 决策层校准实验（CICIDS2017 六分类，val-only）

日期：2026-12-29  
代码：`lab/tune_main_gat_decision.py`  
结果：`results/main_gat_decision_tuning.json`  
概率缓存（不随仓库提交）：`datasets/experiments/six_class_decision_tuning/per_seed_probs.npz`

## 1. 目的

主模型（时序异构图 GAT）在 CICIDS2017 六分类上：

- 5-seed 单模型 Macro-F1 **0.9630±0.0163**，5-seed 集成 **0.9913**；
- 5-seed 单模型 Macro OvR AUROC 已 **0.999976**，排序能力接近饱和；
- 弱项是阈值化后的 Macro-F1，尤其 Botnet（单模型均值 F1 **0.8506±0.1149**）和 WebAttack（**0.9347±0.0593**）。

此前架构/训练侧尝试（focal loss、时序边、time-expanded 图、host 结构增强、GAT+XGB/edge 融合）均未超过现主模型，因此本轮不改架构、不重训，只在**决策层**做校准：加载 5 个已发布 checkpoint 的 val/test 概率，在 val 上选择类别 logit 偏置，再在 test 上评估。

## 2. 协议

- 模型：`scripts/_train_6class_temporal_gat.py` 对应的 2 层 HeteroConv/GATConv（hidden=32、heads=4、dropout=0.3）；5 个 seed = 42 / 2027 / 3407 / 2024 / 2025；
- 数据：307 窗（212 train / 43 val / 52 test）；val 192,857 flow，test 104,385 flow；类别数（test）：Normal 59,164、Scan 11,033、DoS/DDoS 31,091、BruteForce 2,543、WebAttack 316、Botnet 238；
- 复算校验：5 个 checkpoint 的概率与既有 `fusion_probs.npz` 的 GAT 概率最大绝对差为 0，baseline 与既有 `six_class_temporal_gat_runs.csv` 一致；
- 三种决策规则：
  1. **prior_power**：`logit_c + α·(-log train_prior_c)`，单参数 α，在 val 上选；
  2. **coordinate_bias**：`b_Normal=0`，对另 5 类做坐标上升（步长 0.1，范围 [-1.5, 1.5]），以 val 集成 Macro-F1 为目标；
  3. **botnet_bias**：只给 Botnet 加 `-δ`（其余类偏置为 0），δ∈[0,4.5]（步长 0.05），以 **val 上 5 个单模型 Macro-F1 的均值**为目标选择；该规则是在看到 coordinate_bias 的 CV 不稳、并观察错误结构后提出的**探索性单参数校准**。
- 内部稳健性：把 val 按 **窗口** 分层切成两折（A/B，各约 21/22 窗），在 A 上调参、B 上评估，反之亦然；test 不参与选择。
- 不重训，不改变模型参数；偏置等价于在推理时对指定类别 logit 做固定平移。

## 3. 结果

### 3.1 主表

| 方法 | val 5-seed Macro-F1 | val 集成 Macro-F1 | test 5-seed Macro-F1 | test 集成 Macro-F1 | test 集成 Acc |
|---|---:|---:|---:|---:|---:|
| baseline（argmax） | 0.9641±0.0325 | 0.9963 | **0.9630±0.0163** | **0.9913** | 0.99903 |
| prior_power（α=0） | — | 0.9963 | 0.9630±0.0163 | 0.9913 | 0.99903 |
| coordinate_bias | — | 0.9998 | 0.9776±0.0154 | 0.9975 | 0.9998 |
| **botnet_bias（δ=3.8）** | **0.9888±0.0147** | **0.9993** | **0.9861±0.0097** | **0.99931** | **0.99924** |

- prior_power 在 val 上选出 α=0：即“提升稀有类先验”在 val 上无益，test 完全不变；
- coordinate_bias 在 test 上也有提升，但内部 CV 不稳（见 3.3），且偏置向量为 `[0, -1.5, -0.3, -1.5, 0, -1.5]`（把 Scan/DoS/Brute/Botnet 都往下压），解释性差；
- botnet_bias 的 δ=3.8 由 val 5-seed 均值选出，是**单参数**；test 上 5-seed 均值提升 **+2.31pp**、集成提升 **+0.79pp**，标准差从 0.0163 降到 0.0097。

### 3.2 逐类 F1（test）

| 类 | baseline 5-seed 均值 | botnet_bias 5-seed 均值 | baseline 集成 | botnet_bias 集成 |
|---|---:|---:|---:|---:|
| Normal | 0.9982 | 0.9989 | 0.9991 | 0.9993 |
| Scan | 0.9947 | 0.9945 | 0.9967 | 0.9966 |
| DoS/DDoS | 0.9998 | 0.9998 | 0.9999 | 0.9999 |
| BruteForce | 0.9998 | 0.9998 | 1.0000 | 1.0000 |
| WebAttack | 0.9347 | 0.9347 | 1.0000 | 1.0000 |
| **Botnet** | **0.8506** | **0.9888** | **0.9520** | **1.0000** |

- 提升集中在 **Botnet**：单模型均值 F1 0.8506→0.9888，方差也大幅下降；WebAttack 单模型均值不变（0.9347），仍是最弱类；
- 5 个 seed 的 test Macro-F1（baseline → botnet_bias）：
  - 42：0.9805 → 0.9897
  - 2027：0.9667 → 0.9938
  - 3407：0.9747 → 0.9837
  - 2024：0.9411 → 0.9930
  - 2025：0.9519 → 0.9703
- test 集成混淆矩阵（δ=3.8）：Normal 误报为 Scan 75、DoS 4，其余全对；Botnet 238/238 全对，Normal→Botnet 从 24 降到 0。

### 3.3 两折窗口 CV

| 折 | 方法 | 调参折选出的参数 | 评估折 baseline 集成 | 评估折 tuned 集成 | 评估折 baseline 5-seed 均值 | 评估折 tuned 5-seed 均值 |
|---|---|---|---:|---:|---:|---:|
| A→B | coordinate_bias | `b=[0,-1.5,0,0,0,0]` | 0.9945 | 0.9950 | — | — |
| B→A | coordinate_bias | `b=[0,-1.5,-1.5,-1.5,0,-1.5]` | 0.9995 | **0.9638** | — | — |
| A→B | **botnet_bias** | δ=2.65 | 0.9945 | **0.9991** | 0.9747 | **0.9925** |
| B→A | **botnet_bias** | δ=3.80 | 0.9995 | **0.9995** | 0.9514 | **0.9849** |

- coordinate_bias 在 B→A 一折上明显过拟合：调参折选出的偏置使评估折集成 Macro-F1 从 0.9995 跌到 0.9638；A→B 只微涨 0.0005。**方向不一致、波动大**；
- botnet_bias 在两折上都提升评估折 5-seed 均值（+1.78pp / +3.35pp），集成两折不退化（0.9945→0.9991、0.9995→0.9995），是更稳的选择；
- 注意 A 折本身 baseline 已很高（集成 0.9995、5-seed 0.9514），B 折 baseline 较弱（集成 0.9945、5-seed 0.9747），两折难度不同；这说明 val 很小（43 窗），单参数也不能完全避免分布差异。

## 4. 解释：为什么是 Botnet 偏置

baseline 的错误几乎全部是 **Normal 被误报为攻击**：

- val 混淆矩阵：Normal→Botnet 8 条，Normal→Scan 59、DoS 8、Brute 2；攻击类无漏报；
- test 混淆矩阵：Normal→Botnet 24 条，Normal→Scan 73、DoS 4；攻击类无漏报。

也就是说，模型对 Botnet 的排序本身没有丢（val/test 的 Botnet 召回都是 1.0），但在阈值化时把少量 Normal 高置信地分到了 Botnet，导致 Botnet precision 低、F1 被拉低。Botnet 训练样本极少（712 flows，测试 238 flows），这种小类阈值不稳定很常见。

给 Botnet logit 减 δ，等于**要求更高的 Botnet 置信度才预测 Botnet**；δ=3.8 时 val/test 的 Botnet 召回仍保持 1.0，但 Normal→Botnet 误报被清掉，因此 Macro-F1 提升。这不是新架构或新特征，只是**类先验/阈值校准**。

## 5. 边界与诚实结论

- **不是模型能力提升**：没有增加新信息，也没有改变 GAT 的表示或排序能力；本质是后验决策阈值调整，应和默认 argmax 并列报告，而不是当作“新模型”；
- **探索性**：botnet_bias 是在观察到坐标偏置 CV 不稳、并查看错误结构后提出的单参数规则；虽然 δ 由 val 5-seed 均值选出、test 仅做最终评估，但并非预注册的确认性实验。需要在独立划分、其他 seed 集合或外部数据上复验；
- **测试样本很小**：test 只有 52 窗，其中 Botnet 238 flow；val 也只有 43 窗、220 Botnet flow。δ=3.8 较大，换数据/换阈值定义后未必合适；若新数据 Botnet 先验或攻击模式变化，可能损伤 Botnet 召回；
- **WebAttack 未改善**：单模型 WebAttack F1 均值仍为 0.9347，仍是最弱类。Botnet 偏置没有解决 WebAttack 的 seed 波动（0.8446–0.9922）；
- **已有架构尝试没有翻案**：focal、时间图、host 结构、融合均未超过当前主模型；本轮不把它们重新包装为改进；
- **建议定位**：论文中可把“Botnet 单参数 logit 校准（val 选出 δ=3.8）”作为**部署/决策层分析**或鲁棒性/校准小节的探索性结果，主结果仍用默认 argmax 的 5-seed 0.9630±0.0163 与集成 0.9913；若报告校准版，应同时报告默认版和 CV 两折结果，不宣称“超过 XGBoost”或“新 SOTA”。

## 6. 复现

```bash
.venv/bin/python lab/tune_main_gat_decision.py
```

脚本读取 `datasets/experiments/six_class_temporal_only_gat/gat_seed*.pt`（5 个主 GAT checkpoint），输出 `results/main_gat_decision_tuning.json`，并把 per-seed 概率缓存到 `datasets/experiments/six_class_decision_tuning/per_seed_probs.npz`（`.gitignore` 忽略）。
