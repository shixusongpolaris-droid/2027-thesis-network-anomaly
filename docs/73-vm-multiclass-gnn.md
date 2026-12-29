# VM 四分类：时序异构图 GAT（victim8 留出目标）

日期：2026-12-28 16:04–16:12（训练 + 评估；CPU 4 线程，全流程 453.2 s）  
状态：**baseline 已实现并完成 3 seeds × 3 label budgets**；不改冻结 AE/VGAE，不改 README/HANDOVER/docs 55–72，不碰 VM。  
新增：`lab/vm_multiclass_gnn.py`、`results/vm_multiclass_gnn.json`、`docs/73-vm-multiclass-gnn.md`（即本文）。

---

## 0. 结论先行

1. **数据切分**：训练 c6/c7/c8 + victim2–victim7 共 20 个 labeled capture、199 个 1-min 窗、58,303 条 flow；测试 victim8 `normal_ext` + `attack` 共 36 窗、5,825 条 flow。victim8 的标签、flow、host/service 统计完全不进入训练、类别权重和标准化（代码里有断言）。
2. **主结果（3-seed 概率平均，victim8 合并 flow 级，4 类）**：

| label budget | 标注 attack flow | Macro-F1 | Accuracy | Normal recall | Scan recall | DoS recall | Brute recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 44,407 / 44,407 | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 5% | 2,220 / 44,407 | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 1% | 446 / 44,407 | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

   - 三个 budget 下 3 个 seed 的单模型也全部是 1.0000（std=0）。
   - 三个 budget 的 victim8 混淆矩阵相同（行=true，列=pred；顺序 Normal/Scan/DoS-DDoS/BruteForce）：

```
[[1785,    0,    0,  0],
 [   0, 1024,    0,  0],
 [   0,    0, 2999,  0],
 [   0,    0,    0, 17]]
```

3. **这是天花板结果，不能据此说“GNN 是必需的”**：同数据、同 mask、同特征的 99 维 MLP（无图）在 full-label 也达到 Macro-F1 **0.9998**（3 seeds 均值 0.9975 ± 0.0033）；只用 76 维 flow（无 temporal、无图）的 MLP 为 **0.9775**。GAT 的可见优势主要出现在 **1% 攻击标签时的 BruteForce**：GAT 17/17 全对；MLP-99 的 3 seeds 为 0.9412/0.7647/0.9412（ensemble 0.9412）；MLP-76 只有 0.5294（9/17）。在 full-label 下，大部分可分性已经存在于单 flow 特征里。
4. **没有观察到 victim8 域差失败**：`normal_ext` 1,493 条 normal flow **0 误报**；attack capture 内 292 条背景 normal flow **0 误报**；合计 1,785 条 normal recall 1.0；4,040 条攻击 flow 全部正确。窗口级 attack-priority 聚合 36/36 窗正确、0 误报；naive majority 也是 36/36 窗正确，但 macro-F1=0.75——Brute 窗（17 Brute / 54 Normal）的 flow 多数是 Normal，被多数票归为 Normal，这是聚合口径问题，不是分类错误。
5. **诚实限定**：victim8 只是同一实验室内换了一台 victim 主机（新 IP），攻击工具、日期（2026-12-28）和正常背景与训练集高度相近；只有 3 个攻击窗、17 条 Brute flow、1 个留出目标；没有跨天、跨环境、未知攻击。full-label 下任务已接近线性可分，GAT 的 1.0000 没有余量体现图结构价值。**本结果不能证明开放世界泛化，不替代冻结 AE 异常检测，也不与 CICIDS 六分类或旧级联结果直接比较。**

---

## 1. 数据与切分

### 1.1 训练集（20 个文件）

| 来源 | 文件 | 窗 | flow | Normal | Scan | DoS/DDoS | BruteForce |
|---|---:|---:|---:|---:|---:|---:|---:|
| c6 | c6 | 6 | 5,130 | 266 | 1,024 | 3,823 | 17 |
| c7 | c7 | 7 | 1,425 | 280 | 1,024 | 104 | 17 |
| c8 | c8 | 5 | 5,446 | 1,219 | 1,024 | 3,186 | 17 |
| victim2 | normal + attack | 17 | 1,991 | 846 | 1,024 | 104 | 17 |
| victim3 | normal + attack | 18 | 7,612 | 3,181 | 612 | 3,802 | 17 |
| victim4 | normal + normal_ext + attack + attack_ab | 54 | 11,440 | 2,559 | 2,048 | 6,799 | 34 |
| victim5 | normal + attack | 17 | 5,392 | 550 | 1,024 | 3,801 | 17 |
| victim6 | normal + attack + attack_ext | 23 | 7,269 | 1,280 | 2,048 | 3,907 | 34 |
| victim7 | normal + normal_ext + attack + attack_ab | 52 | 12,598 | 3,715 | 2,048 | 6,801 | 34 |
| **合计** | **20** | **199** | **58,303** | **13,896** | **11,876** | **32,327** | **204** |

- 类别占比：DoS/DDoS 55.4%、Normal 23.8%、Scan 20.4%、BruteForce 0.35%。
- 每个窗口只含一种攻击类型（建图前已单独核验：训练/测试均无混合攻击类型窗）。
- 使用了所有已存在的 victim2–victim7 labeled 文件；victim4/7 的 `normal_ext`、`attack_ab` 与 victim6 的 `attack_ext` 也纳入训练。它们与各自 base 文件的时间段不重叠（已核验）。

### 1.2 测试集（victim8，只用于评估）

| capture | 窗 | flow | Normal | Scan | DoS/DDoS | BruteForce |
|---|---:|---:|---:|---:|---:|---:|
| `new_machine8_normal_ext` | 30 | 1,493 | 1,493 | 0 | 0 | 0 |
| `new_machine8_attack` | 6 | 4,332 | 292 | 1,024 | 2,999 | 17 |
| **合计** | **36** | **5,825** | **1,785** | **1,024** | **2,999** | **17** |

victim8 attack capture 的窗口构成（`window_1min` 为 2026-12-28）：

| 窗口 | Normal | Scan | DoS/DDoS | BruteForce | 说明 |
|---|---:|---:|---:|---:|---|
| 15:31 | 46 | 0 | 0 | 0 | 纯正常（warm-up 窗，仍计入评估） |
| 15:32 | 42 | 0 | 0 | 0 | 纯正常 |
| 15:33 | 54 | 1,024 | 0 | 0 | Scan |
| 15:34 | 54 | 0 | 0 | 17 | BruteForce |
| 15:35 | 42 | 0 | 2,999 | 0 | DoS/DDoS |
| 15:36 | 54 | 0 | 0 | 0 | 纯正常 |

- 与异常检测协议不同：分类任务每窗都有监督标签，因此**没有跳过攻击首窗**；15:31 作为 normal 窗参与评估。
- victim8 的 `y` 只在 `evaluate_all()` 里用于指标和混淆矩阵；训练、类别权重、scaler 均不读取。
- **"留出目标"而非严格预注册盲测**：本 baseline 没有像 docs/71 那样的独立预注册文档，且运行前 victim8 的 capture 和标签已存在。训练配置在正式跑之前固定（见 §3），没有在 victim8 上做超参搜索或 early stopping。

---

## 2. 图、特征与标准化

### 2.1 每窗异构图

| 节点类型 | 维度 | 特征 |
|---|---:|---|
| `flow` | 99 | 76 个 `MODEL_FEATURES`（CICFlowMeter 原始值）+ 23 个 causal temporal 特征 |
| `host` | 8 | `out_cnt/N, in_cnt/N, log1p(out_cnt), log1p(in_cnt), n_out_services, n_in_services, is_source, is_sink`；**IP 只用于建边，不作为特征** |
| `service` | 2 | `log1p(dst_port), protocol`；key = `dst_port|protocol` |

边（canonical，另有反向边只用于消息传递）：

- `flow -> src_host`、`flow -> dst_host`（各 N 条）
- `flow -> service`（N 条）
- `host -> host talks_to`（去重后的 src_host→dst_host 对）
- 跑 `ToUndirected()` 后共 8 种有向边类型（4 个 canonical + 4 个 reverse），供 `HeteroConv` 使用。

### 2.2 23 维 temporal 特征的实际口径

- 23 列即 `TCOLS`：`ss/ds/sd/sh` 的 prev15/prev60 count、windows、last_gap、streak、gap_cv、ds_prev15_extra_sum；顺序与 `vgae_anomaly_proto.py`、`analyze_campaign.py` 一致。
- **预测 CSV 里的这 23 列已经被抓包管线用 CICIDS 训练统计量标准化过**（`analyze_campaign.py` 中 `T = clip((T-mu)/sd, -20, 20)` 后写回 CSV；数值全是负的 z-score）。因此本脚本把它们当作已处理好的连续特征，与 76 维 raw flow 拼成 99 维后，统一做 **target-normal z-score**；**不再做第二次 log1p**。
  - 注：`vgae_anomaly_proto.py` 的 `window_flow_features()` 对 CSV 中已标准化的 temporal 列又做了 `log1p(maximum(t, 0))`（负值会变成 0）。本脚本没有复用该 helper；这是有意的口径差异，避免把历史计数特征全部置零。VGAE 的旧结果仍按旧脚本原样保留，未修改。
- "temporal" 指 flow 节点上的 23 维因果历史特征 + 逐个 1-min 窗建图；**没有跨窗 RNN/GRU 状态**。模型结构与 CICIDS 时序 GAT 同类（`HeteroConv/GATConv` 2 层）。

### 2.3 标准化：target-normal only（不用 CICIDS scaler）

| 项目 | 取值 |
|---|---|
| flow 节点 | 用训练 capture 的全部 normal flow（`y==0`，13,896 条）逐维均值/标准差 |
| host / service 节点 | 用训练中所有纯正常窗口（163 窗）的 host/service 节点统计量 |
| victim8 | 完全不参与 fit |
| clip | 标准化后 `clip(±8)` |
| 常数维 | 训练 normal 中 `sd<1e-8` 的维保留单位尺度；flow 8 维、host 0 维、service 1 维 |
| 未使用 CICIDS scaler | 主结果不使用 `scaler_6class.npz`；它是 CICIDS 域/含攻击 flow 拟合的，docs/65 的域感知方案建议 VM 用目标 Normal 统计量；docs/72 也把旧 scaler 的混合统计列为混淆项 |

**为什么不用 CICIDS scaler**：本实验目标是 VM 四类监督 baseline，按 docs/65 §4.4 的"按域标准化"用目标 Normal 统计量；CICIDS→VM 零样本/域适应不在本 baseline 范围内（docs/41/65 已表明直接零样本迁移失败）。因此本结果**不能**与 CICIDS 六分类 GAT 的绝对数值直接比较。

### 2.4 类别不平衡

- 训练标签权重：`w_c ∝ 1/sqrt(n_c)`，按**已标注**训练 flow 计数计算，归一化到均值 1，用于 weighted CrossEntropy。
- 全量标签下 BruteForce 仅 204 条（0.35%），DoS/DDoS 32,327 条；权重让 BruteForce 获得更高损失权重，但不重采样/不删除多数类 flow。

---

## 3. 模型、训练与 label budgets

### 3.1 时序异构图 GAT

- 2 层 `HeteroConv`：每层对 8 种边类型各一个 `GATConv`（`add_self_loops=False`，dropout 0.2）；第一层 4 heads × 32 hidden，第二层 1 head × 32 hidden；ELU + 层间 dropout 0.3；最后 `Linear(32, 4)` 只对 `flow` 节点分类。
- 参数 143,524；`aggr="sum"`；Adam lr=3e-3，weight decay=1e-4；30 epochs；batch = 1 个窗口（逐窗训练，每 epoch 打乱 199 个窗）；CPU 4 线程。
- 3 seeds：42 / 2027 / 3407；主指标用 3-seed softmax 概率平均（ensemble），同时报告每个 seed。
- 训练时对每个窗口用该窗的 labeled mask 计算 loss；无 labeled flow 的窗口跳过（本数据每个窗都有 normal 标签，所以实际都会参与）。

### 3.2 MLP baselines（同数据、同 mask、同 seed、同权重方案）

| 名称 | 输入 | 结构 | 训练 |
|---|---|---|---|
| `mlp_99` | 99 维（76 flow + 23 temporal），target-normal 标准化 | 99→128→64→4，ReLU + dropout 0.2 | 全批量 100 epochs，Adam lr=1e-3，wd=1e-4 |
| `mlp_76_flow_only` | 76 维 raw flow 的标准化（无 temporal、无图） | 同上，输入 76 | 同上 |

`mlp_99` 与 GAT 使用完全相同的 99 维输入，差异在于图结构以及训练轮数/网络结构；`mlp_76_flow_only` 同时去掉 temporal 和图。

### 3.3 Label budgets

| budget | 规则 | 标注 Normal | 标注 Scan | 标注 DoS/DDoS | 标注 BruteForce | 标注 attack 合计 | attack 标注比例 |
|---|---|---:|---:|---:|---:|---:|---:|
| full | 全部训练 flow | 13,896 | 11,876 | 32,327 | 204 | 44,407 | 100% |
| 5% | normal 全标；attack 每类分层随机 5% | 13,896 | 594 | 1,616 | 10 | 2,220 | 5.00% |
| 1% | normal 全标；attack 每类分层随机 1% | 13,896 | 119 | 323 | 4 | 446 | 1.00% |

- Normal 标签在三个 budget 下都全部可用（任务要求）；attack 标签按类别分层无放回抽样；**每个 attack 类至少保留 4 条**（沿用 `lab/cascade_label_budget.py` 的下限约定；1% × 204 条 BruteForce 理论期望约 2 条，故实际 Brute 标注为 4 条 ≈ 1.96%）。
- 抽样随机种子：`12345 + int(round(frac*1000))`（5%: 12395；1%: 12355）；**同一 budget 下 3 个模型 seed 共用同一 mask**，不同 budget 的 mask 独立、不嵌套。
- Unlabeled attack flow **仍保留在图里**（以及 MLP 输入中），只是不参与 loss；这是 transductive 半监督口径，不是"把未标注 flow 从数据中删掉"的 inductive 口径。
- 1% 时总标注 flow 14,342 / 58,303（24.6%），5% 时 16,116 / 58,303（27.6%）。

---

## 4. 结果

### 4.1 victim8 flow 级主结果（合并 normal_ext + attack，5,825 flow）

所有数字来自 `results/vm_multiclass_gnn.json` 的 ensemble（3 seeds 概率平均）。

**主表：3 seeds ensemble**

| budget | 模型 | Macro-F1 | Accuracy | Normal recall | Scan recall | DoS recall | Brute recall |
|---|---|---:|---:|---:|---:|---:|---:|
| full | **GAT temporal hetero** | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| full | MLP-99 | 0.9998 | 0.9998 | 1.0000 | 0.9990 | 1.0000 | 1.0000 |
| full | MLP-76 flow-only | 0.9775 | 0.9983 | 0.9961 | 0.9980 | 1.0000 | 0.9412 |
| 5% | **GAT temporal hetero** | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 5% | MLP-99 | 0.9920 | 0.9995 | 1.0000 | 0.9980 | 1.0000 | 0.9412 |
| 5% | MLP-76 flow-only | 0.9779 | 0.9990 | 0.9983 | 0.9980 | 1.0000 | 0.9412 |
| 1% | **GAT temporal hetero** | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 1% | MLP-99 | 0.9920 | 0.9995 | 1.0000 | 0.9980 | 1.0000 | 0.9412 |
| 1% | MLP-76 flow-only | 0.9157 | 0.9981 | 0.9994 | 0.9980 | 1.0000 | 0.5294 |

**GAT 3-seed 分布**：所有 budget 下每个 seed 的 Macro-F1 / Accuracy 都是 1.0000，mean 1.0000 ± 0.0000。

**MLP 3-seed 分布（Macro-F1）**：

| 模型 | full | 5% | 1% |
|---|---|---|---|
| MLP-99 | 0.9998 / 0.9998 / 0.9928，mean 0.9975 ± 0.0033 | 0.9920 / 0.9920 / 0.9848，mean 0.9896 ± 0.0034 | 0.9920 / 0.9661 / 0.9920，mean 0.9834 ± 0.0122 |
| MLP-76 flow-only | 0.9842 / 0.9774 / 0.9775，mean 0.9797 ± 0.0032 | 0.9780 / 0.9779 / 0.9779，mean 0.9780 ± 0.0001 | 0.9157 / 0.9157 / 0.9277，mean 0.9197 ± 0.0056 |

几个具体错误（帮助理解"差一点"差在哪）：

- MLP-99 full-label：seed 3407 有 1 条 Normal 误判为 BruteForce（该 seed Macro-F1 0.9928）；ensemble 里剩下的唯一错误是 1 条 Scan→DoS（`[[1785,0,0,0],[0,1023,1,0],[0,0,2999,0],[0,0,0,17]]`）。
- MLP-99 1%：seed 2027 的 BruteForce recall 只有 13/17=0.7647（1 条 Brute→Normal、3 条 Brute→DoS，共 4 条错）；另外 2 条 Scan→DoS。这是 1.0000 vs 0.9920 的主要来源。
- MLP-76 1%：8 条 BruteForce→Normal、9 条 BruteForce→Brute（即 9/17 正确），另有 1 条 Normal→Brute、2 条 Scan→DoS；ensemble 的 Brute recall 0.5294。

**GAT 的 victim8 混淆矩阵（full / 5% / 1% 相同）**：

```
             pred Normal  Scan  DoS  Brute
true Normal           1785     0    0      0
     Scan                0  1024    0      0
     DoS/DDoS            0     0 2999      0
     BruteForce          0     0    0     17
```

**GAT 每类 precision / recall / F1（full / 5% / 1% 相同）**：

| 类 | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| Normal | 1.0000 | 1.0000 | 1.0000 | 1,785 |
| Scan | 1.0000 | 1.0000 | 1.0000 | 1,024 |
| DoS/DDoS | 1.0000 | 1.0000 | 1.0000 | 2,999 |
| BruteForce | 1.0000 | 1.0000 | 1.0000 | 17 |

### 4.2 分片结果（GAT，三个 budget 相同）

| 分片 | n | Accuracy | Macro-F1 | 说明 |
|---|---:|---:|---:|---|
| victim8_normal_ext | 1,493 | 1.0000 | 0.2500* | 全 Normal；1,493/1,493 预测 Normal，0 误报 |
| victim8_attack（全部 flow） | 4,332 | 1.0000 | 1.0000 | 含 292 条背景 Normal + 4,040 条攻击 |
| attack capture 内背景 Normal | 292 | 1.0000 | 0.2500* | 292/292 预测 Normal |
| attack flow only（3 类：Scan/DoS/Brute） | 4,040 | 1.0000 | 1.0000 | 3 类混淆矩阵 `[[1024,0,0],[0,2999,0],[0,0,17]]` |
| 合并 Normal（normal_ext + 背景） | 1,785 | 1.0000 | — | 0 条误报 |

\* 只含 Normal 一个类时，sklearn 在 labels=[0,1,2,3] 上算出的 Macro-F1 恒为 0.25（其余类无支持）；该行应看 Accuracy / 误报数，不要看 Macro-F1。

- `normal_ext_false_alarm`: n_normal_flows=1,493，n_predicted_attack=0，flow_false_alarm_rate=0.0。
- 三个 budget 下上述分片数字完全一致。

### 4.3 窗口级结果

窗口级有两种聚合（原因见 §4.3 表后说明）：

| 聚合 | 模型 | 窗口数 | 正常窗 | 攻击窗 | Accuracy | Macro-F1 | 正常窗误报 |
|---|---|---:|---:|---:|---:|---:|---:|
| attack_priority | GAT（全部 budget） | 36 | 33 | 3 | 1.0000 | 1.0000 | 0 |
| majority_all_flows | GAT（全部 budget） | 36 | 34 | 2 | 1.0000 | 0.7500 | 0 |
| attack_priority | MLP-99（全部 budget） | 36 | 33 | 3 | 1.0000 | 1.0000 | 0 |
| attack_priority | MLP-76 full | 36 | 33 | 3 | 0.8889 | 0.8172 | 4 |
| attack_priority | MLP-76 5% | 36 | 33 | 3 | 0.9444 | 0.8255 | 2 |
| attack_priority | MLP-76 1% | 36 | 33 | 3 | 1.0000 | 1.0000 | 0 |

GAT 的 3 个攻击窗（attack-priority；全 budget 一致）：

| 窗口 | 真实类型（真实 flow 计数） | 预测窗口类型 | 窗口 flow 准确率 | naive 多数票（真实→预测） |
|---|---|---|---:|---|
| 15:33 | Scan（1,024 Scan + 54 Normal） | Scan | 1.0000 | Scan → Scan |
| 15:34 | BruteForce（17 Brute + 54 Normal） | BruteForce | 1.0000 | **Normal → Normal** |
| 15:35 | DoS/DDoS（2,999 DoS + 42 Normal） | DoS/DDoS | 1.0000 | DoS/DDoS → DoS/DDoS |

两种聚合的定义：

- `majority_all_flows`：窗口真值 = 全部 flow 的多数类；窗口预测 = 全部 flow 预测的多数类。**它会把"攻击是少数 flow"的窗口归为 Normal**：15:34 的 17 条 Brute 被 54 条 Normal 淹没，窗口真值多数类 = Normal，所以该窗不出现在攻击窗列表里；因此 Macro-F1=0.75（Brute 类无支持）。这是多数票聚合的固有限制，不是 GAT 分错了 flow。
- `attack_priority`：窗口真值 = 若含任何真实攻击 flow 则取攻击类的多数，否则 Normal；窗口预测 = 若任何 flow 被判为攻击则取预测攻击 flow 的多数，否则 Normal。15:34 因此被正确判为 BruteForce。这个口径对少数攻击更敏感，但也更宽松（只要窗口里有一条攻击预测就会把整窗算 attack），因此**不能替代 flow 级指标**；MLP-76 在 full/5% 的窗口误报就是被个别 flow 误报放大成整窗误报的。

### 4.4 少样本对比与结论

- **GAT**：full / 5% / 1% 三个 budget、3 seeds 全部 1.0000。
- **MLP-99**：full 0.9998 → 5% 0.9920 → 1% 0.9920（ensemble）；单 seed 在 1% 最低到 0.9661，主要是 BruteForce recall 0.7647；说明即使有 99 维强特征，少数类在极少标签下还是会出现 seed 敏感。
- **MLP-76**：full 0.9775 → 5% 0.9779 → 1% 0.9157；1% 时 BruteForce recall 0.5294（8/17 漏成 Normal），说明 temporal 特征和/或图结构对稀有类别有可见帮助。
- **结论的边界**：在 full-label 下 MLP-99 已到 0.9998，GAT 的 1.0000 只比它多修 1 条 Scan 错分；GAT 的相对优势只在"1% 攻击标签 + 稀有 BruteForce"这一格子上明显，且只有 1 个留出目标、17 条 Brute 测试 flow。不能据此宣称 GAT 在 VM 四分类上稳健优于 MLP；更准确的表述是：**在这个近饱和的 VM 四分类任务上，时序异构图 GAT 达到 ceiling；在极少标签下对稀有类更稳，但证据强度有限。**

---

## 5. 诚实讨论：域差、失败与局限

### 5.1 域差与失败

- **没有观察到失败**：victim8 是新的 victim 主机（新 IP），但 GAT 在 1,785 条 normal 上 0 误报、4,040 条攻击上 0 漏/错，3 seeds 全一致。
- **为什么不能把它当成"跨域泛化成功"**：
  1. 同一实验室、同一天（14:49–15:36）、同一套攻击脚本和正常背景；victim8 只是换主机 IP/MAC；
  2. 训练里包含 victim4/7 同日 14:48–15:30 的 `normal_ext` / `attack_ab`，与 victim8 capture 在时间上相邻；虽然 host 不同、无共享 flow，但环境/工具高度同源；
  3. 只有 3 个攻击窗（Scan/DoS/Brute 各 1 窗）和 17 条 Brute flow；victim8 的 normal_ext 也只有 30 窗；
  4. 四个类都在训练里出现过，没有 unknown/新攻击类型；没有跨天、跨网络拓扑、跨工具版本。
- **CICIDS→VM 域差未在本实验测试**：本 baseline 完全在 VM 域内用目标标签训练；CICIDS 预训练/零样本/域适应不在范围内（docs/41/65 已有负结果；CICIDS 六分类是另一条线）。

### 5.2 方法与评估局限

1. **天花板效应**：full-label 的 MLP-99=0.9998 和 MLP-76=0.9775 说明该任务在 99 维 flow 特征上已非常容易；GAT 的 1.0000 没有统计空间展示图的价值。只有 1% BruteForce 这一格有区分度。
2. **单留出目标**：victim8 一个 target；没有第二个 target 复验，也没有 leave-one-victim-out 交叉验证。5%/1% 的数字在 victim8 上也是 1.0000，不能排除"换一个 target 就掉"的可能。
3. **标签预算的实现**：normal 全标（13,896 条）而 attack 只标 1%/5%；这是任务设定的"normal labels available"口径。1% 时 BruteForce 有 4 条标签（floor），不是严格的 1% × 204 ≈ 2 条；mask 在 5%/1% 间不嵌套。Unlabeled attack flow 仍留在图中，属于 transductive 半监督，不是 inductive。
4. **时间建模口径**："temporal" 依赖 CSV 里 23 维 causal history 特征（由抓包管线逐窗计算），本模型没有跨窗隐藏状态、没有 RNN/Transformer；图是逐窗独立的。若论文要强调"时序图神经网络"，需明确这是"flow 级时序特征 + 窗口异构图"，不是序列图模型。
5. **无阈值/校准/拒识**：直接用 softmax argmax；没有 unknown 拒识、置信度校准（ECE）、开放集评估。高置信度的错误在本测试里没有出现，但不代表部署时可靠。
6. **窗口级指标口径**：naive majority 对少数类攻击不友好；attack-priority 更敏感但宽松（MLP-76 full 的 4 个窗口误报来自个别 flow 误报）。本文同时报告两者，避免只挑好看的口径。
7. **标准化选择**：target-normal 统计量只用训练 normal flow；未与 CICIDS scaler 做对照消融，因此本结果不能直接与旧 CICIDS GAT / `cascade_label_budget` 的数值比（旧结果训练集、测试集、scaler 都不同）。旧结果 5% 标签在 c2/c3 上 0.9996–0.9998（docs/52、`results/cascade_label_budget_metrics.json`），本结果 victim8 1.0000 的差异不能归因于模型更好。
8. **类别不平衡处理**：sqrt-inverse 权重 + 1% 时 4 条 Brute 标签；没有做 balanced sampler、focal loss 或对 Brute 的过采样消融；权重方案来自旧 cascade 脚本，未在 victim8 上调。
9. **随机性**：GAT 3 seeds 均为 1.0000，无法估计 seed 方差（std=0）；MLP 的 seed 方差可见（1% MLP-99 std 0.0122）。GAT 的零方差可能部分是任务饱和，而非模型稳定性的证明。
10. **超参未系统搜索**：epochs=30、hidden=32、heads=4、lr=3e-3、dropout 0.3 是直接沿用的常见配置；没有做 epochs/hidden/dropout 扫描。只跑了一个配置 + 3 seeds。

### 5.3 与冻结 AE / VGAE 的关系

- 本实验不修改、不重训、不覆盖冻结 AE v2.1 或 docs/68 的 VGAE 产物；异常检测与多分类是两条独立线（任务要求）。
- 这里的四分类是监督分类器，不能替代 AE 门控；若要上线，需要另行设计门控+分类级联（docs/64/65 的方向），但那不在本次 baseline 范围。
- 本 baseline 没有使用攻击标签以外的新数据，也没有触碰 VM。

---

## 6. 复现

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
.venv/bin/python lab/vm_multiclass_gnn.py \
  --epochs 30 --seeds 42 2027 3407 --budgets full 5% 1% \
  --out results/vm_multiclass_gnn.json
```

- 环境：Python 3.12.16，PyTorch 2.15.0，PyTorch Geometric 2.8.1，NumPy 2.3.5，pandas 3.0.1，macOS arm64，CPU 4 线程。
- 总耗时 453.2 s（9 次 GAT 训练，每次 43.8–47.4 s；MLP 训练很快；含建图/评估）。
- 冒烟：`--epochs 2 --seeds 42 --budgets full --out /tmp/...` 可快速验证流程（约 12 s）。
- 结果 JSON：`results/vm_multiclass_gnn.json`（约 469 KB）包含：
  - `data.train.files` / `data.test.files`：逐文件 flow/窗/类别计数；
  - `data.scaler`：target-normal 口径与常数维计数；
  - `models.<budget>.labeled_counts` / `attack_flow_labeled_fraction`；
  - 每个模型的 `seeds`（逐 seed Macro-F1/accuracy/分片/窗口指标/训练秒数）、`seed_summary`、`ensemble`（flow-level 分片、误报、窗口级两种聚合、混淆矩阵、每个测试窗的计数）；
  - `victim8_headline`：每个 budget 的 GAT/MLP 汇总表。
- 运行前校验：训练/测试无多攻击类型窗；victim8 不在训练 capture；scaler 只用训练数据；测试标签不进入训练路径。

---

## 7. 文件

| 文件 | 说明 |
|---|---|
| `lab/vm_multiclass_gnn.py` | 数据加载、异构图构建、target-normal scaler、2 层 HeteroConv/GATConv、MLP baselines、label budget、victim8 评估、JSON 输出 |
| `results/vm_multiclass_gnn.json` | 全部指标/混淆矩阵/窗口级明细/逐 seed 结果 |
| `docs/73-vm-multiclass-gnn.md` | 本文 |

未修改：冻结 AE、VGAE、CICIDS 六分类文件、README、HANDOVER、docs 55–72、VM。

> **2026-12-28 23:04 补充**：多目标稳健性见 [docs/77](77-VM四分类leave-one-victim-out.md)。在 victim4/5/6/7 四折 leave-one-victim-out（victim8 始终不参与训练）中，GAT full 标签四折 Macro-F1 全 1.0000，1% 标签均值 0.9991±0.0016、四折 BruteForce recall 全 1.0；同条件 MLP-99 1% 均值 0.9443±0.0644（victim6 最低 0.8426），MLP-76 0.8121±0.0835；full 标签 MLP-99 仍 0.9981±0.0019。结论：victim8 上 1% 稀有类优势可在其他目标复现，但仍同一 lab/day、victim2/3 未 held-out。

> **2026-12-29 09:32 补充 XGBoost-99 基线**：[docs/78](78-VM四分类XGBoost基线.md)。victim8：GAT full/5%/1% 都 1.0000；XGBoost-99 = 1.0000 / 0.9920 / 0.9920（Brute recall 0.9412）；MLP-99 = 0.9998 / 0.9920 / 0.9920。LOVO：full GAT 与 XGBoost 都 1.0000；1% GAT 0.9991±0.0016、XGBoost 0.9979±0.0033、MLP-99 0.9443、MLP-76 0.8121。GAT 仍是总体最好，但相对 XGBoost 的优势非常小（1% 均值 +0.0012；victim4 1% XGBoost 1.0 > GAT 0.9963，victim6 1% GAT 1.0 > XGBoost 0.9922）；相对 MLP-99/76 的优势更明显。不能写“GAT 稳定优于 XGBoost”。
