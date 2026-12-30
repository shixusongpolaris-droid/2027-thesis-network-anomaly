# M4-B §6.1 结构对照方案（structure_plan）

- **run_id**: `m4b_20261230_1930`
- **生成时间**: 2026-12-30 19:30（Asia/Shanghai）
- **任务依据**: [117 号任务书 §6.1](../../../docs/117-DeepSeek任务书-M4B架构实验与跨窗口时序设计.md)、[P2 工作指南 §7](../../../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)、[architecture.yaml](../../../configs/p2/architecture.yaml)
- **状态**: **仅完成结构方案、答辩用图、接口/合成图检查**。未训练、未调度任何新实验、未改 M3/M4-A/冻结文件；本轮新增训练 **0 次**。
- **证据**: [structure_checks.json](structure/structure_checks.json)（90/90 检查通过）、[run_structure_checks.py](structure/run_structure_checks.py)、[test_m4b_structure.py](../../../tests/p2/test_m4b_structure.py)、[architecture_diagram.svg](structure/architecture_diagram.svg) / [PNG](structure/architecture_diagram.png) / [Mermaid 源](structure/architecture_diagram.mmd)

> **结论一句话**：`G1_no_graph`、`G1`、`G2a`、`G2b` 已有可运行实现并通过接口/合成检查；**同构 GAT、删除服务节点/关联边的对照尚未实现**（后者仅有“模型可接受无服务输入”的接口探针）；所有关于图分支增量、分关系收益、方向拆分/容量、服务拓扑、同构比较的结论都必须等训练后才能给出。

## 0. 结论摘要

1. **G1 vs G1_no_graph（已实现，可训练）**：两者参数名/形状完全一致（47 张量、注册 **91,109**，public_5class/D=99/C=5）。`G1_no_graph` 的 8 个 `GATConv` 模块全部构造但**前向调用 0 次**；图分支 41 个张量、**87,680** 个注册参数梯度为空/零；仅流路径与分类头参与梯度，**活跃参数 3,429**（`flow_encoder` 3,200 + LayerNorm 64 + classifier 165）。同权重下：G1 全隔离图与 `G1_no_graph` 输出最大差 **0.0**；G1 在多邻居图上输出与 `G1_no_graph` 最大差 **1.3609**；G1 全图活跃参数 **57,445**（流 3,200 + 图分支 54,016 + 头 229）。这证明“同头、关闭图分支、无图分支梯度”的接口语义成立，**不证明**图分支有收益。
2. **异构图 GAT vs 同构 GAT（未实现，仅设计）**：当前 `models.py` 的 `VARIANTS` 与 `architecture.yaml` 均无 homogeneous 入口，`build_model` 对 `homogeneous`、`G1_homogeneous` 等名称全部报 `ValueError: unknown architecture`。方案要求保留相同节点、邻接与有向边；维度对齐、类型标识、共享注意力/共享 softmax、参数差与容量差均须在实现时记录。**不给出未实测的参数量**。
3. **G1 vs 删除服务节点/关联边（对照未实现；仅接口探针）**：G1 前向可接受 `service` 形状 `[0,3]` 且服务关系边为空 `[2,0]` 的输入，`flow` 仍是 **99 维**（7×99，与基准逐位相同）。合成探针中 C4 式“服务属性标准化后置零、节点/边保留”仍保留 7 条 flow→service 边，与“删除服务节点/边”的 logits 最大差 **0.8737**；G1 在这两种输入上的活跃参数分别为 **56,549**（C4 置零）与 **39,525**（删除服务），注册均为 91,109。**C4 置零不是去服务对照的替代**。当前无命名变体、无建图模式/缓存视图、无运行入口；旧 `lab/vgae_ablation_hetero.py`（VGAE）与 `scripts/_activity_repair_lib.py`（旧 G0）中的 no_service 均不是本对照。
4. **G1 vs G2a vs G2b（已实现，可训练）**：G2 的源/目的角色由 `graph.py` 从原始流端点数组 `src_idx`/`dst_idx` 构造（非单调主机索引、A→A 保留两角色均验证）；打乱关系边列顺序与打乱 legacy 边列顺序后 G2a/G2b logits 最大差均为 **0.0**；缺失/重复反向边被 `ValueError` 拒绝，模型不修改输入。G1→G2a 为**关系拆分**（注册同为 91,109；但 G2a 每流每角色仅 1 条入边，softmax 恒 1，合成图活跃参数 **39,461**，显著低于 G1 的 57,445）；G2a→G2b 为**解除源/目的参数共享**（注册 +43,200 → **134,309**，活跃 **56,901**）。两者不能混为一个“容量”因素解释。
5. **训练预算**：本轮 117 明确不追加 G2、同构图、关闭图分支、去服务、时序训练；若下一批执行四个对照，新增运行数为 **30 次**（`G1_no_graph` +6、同构图 +6、去服务 +6、G2a +6、G2b +6；G1 的 6 次已在 M4-B 的 12 次矩阵内）。本文件只列成本，**不排期、不运行**。
6. **检查规模**：既有 `tests/p2/test_models.py` **29** 项、`tests/p2/test_graph.py` **6** 项、新增 `tests/p2/test_m4b_structure.py` **11** 项，共 **46** 项全部 exit 0；runner 记录 **90/90** 项标量检查通过。新增检查与 runner 标量探针均为 CPU/float32 合成图；既有 `test_models.py` 基线包含只读旧 activity 权重（`results/activity_clock/activity/temporal_*.pt`）的 G0 兼容性测试；均不读取 M3/M4-A 训练产物。

## 1. 范围、固定输入与共同预算

### 1.1 固定输入（所有对照一致）

- **C4 输入**：`flow` 为 **99 维** = 76 维基础流特征 + 23 维预计算历史统计，**只拼接一次**；`host` 为 `[log1p(degree), degree]`（2 维）；`service` 为 `[log1p(port), protocol, log1p(degree)]`（3 维）。host/service 按训练折标准化；C4 将标准化后的 service 属性置零，**服务节点、身份键、边和历史均保留**。
- **历史信息入口**：23 维历史统计已在 flow 输入内，按 `avail_window` 预生成；G1/G2 在窗口间**没有可学习状态**；本轮不做跨窗口记忆（另见 temporal 交付）。
- **图结构**：flow/host/service 三种节点；G0/G1 使用 legacy 四关系（flow→to→host、host→rev_to→flow、flow→to→service、service→rev_to→flow）；G2 使用 roles 六关系（源/目的主机各自正向+反向，服务正向+反向）。每条反向边由 `graph.py` 提供恰好一次，模型只校验、不添加/去重。
- **评分与折**：沿用 M3/M4-B 冻结的公开集 2 折（fold_a 159 图 / 227,699 监督流；fold_b 142 图 / 476,493 监督流）、种子 42/2027/3407、固定五类顺序 `Normal, Scan, DoS/DDoS, BruteForce, WebAttack`。**本轮不重跑评分、不使用任何新指标。**

### 1.2 共同训练预算（仅方案，不在本轮执行）

- 同 C4 输入、同评分键、同 M3/M4-B 训练配方（CPU、float32、4 线程、Adam lr=0.005、wd=1e-4、最多 61 轮、耐心 6、固定五类 Macro-F1 早停规则）。
- 每个新对照 **2 折 × 3 种子 = 6 次**；公平配对按同折同种子比较。
- 本轮依据 117 号任务书只做接口与合成图检查；**不训练、不新增运行目录**。

## 2. 对照矩阵（117 §6.1）

> 表中“注册”= `unique_parameter_report()` 的唯一可训练参数量（public_5class/D=99/C=5）；“活跃”= 在合成多邻居图上 backward 后梯度 L2 范数 > 1e-12 的参数 numel 之和（模型 seed 42、图 seed 41；仅表示该探针图的接口行为，不是有效容量或性能）。G0/G1a 作为参照列出。

| 对照 | 回答的问题 | 隔离因素 / 实现方式 | 参数量（注册 / 活跃） | 额外运行（若下批） | 状态 |
|---|---|---|---:|---:|---|
| **G1 vs G1_no_graph** | 相同分类头下，图分支的增量是什么？ | 流输入、流编码器、LayerNorm、分类头完全相同；`graph_branch=False` 使 `g≡0`、图编码器不执行。验证无图分支梯度且流路径仍有梯度。 | G1：91,109 / **57,445**；G1_no_graph：91,109 / **3,429** | +6（G1 的 6 次已在 M4-B） | **已实现+接口/合成检查**；未训练 |
| **异构 GAT（G1）vs 同构 GAT** | 分关系建模（每关系独立参数/注意力/softmax）是否有益？ | 保留相同 flow/host/service 节点、相同有向邻接（反向边一次）；维度对齐到共同宽度并保留类型标识；共享单套注意力/全局 softmax；其余流残差、LayerNorm、分类头与 G1 相同。 | **未实现，无实测值**；结构上 G1 有 8 个 per-relation `GATConv`，同构仅每层 1 个共享 `GATConv` + 对齐/类型参数；容量差须实测并作为解释的一部分。 | +6（实现后） | **未实现（仅设计草案）** |
| **G1 vs 删除服务节点及关联边** | 服务拓扑（节点+边）是否有贡献？ | 删除 service 节点与 flow↔service 边，**保留 flow 的 99 维输入**（含 23 维历史；不得用 C5-no-service-history 代替），host 特征不变；仅比较拓扑。C4 只把属性置零、保留节点/边，不能替代。 | 对照**未实现**；G1 注册 91,109 不变。接口探针活跃：C4 置零 56,549 / 删除服务 39,525。若实现为“移除 4 个 service GATConv 模块”的变体，注册将减少 43,456（结构推导为 47,653），须实现后实测；若仅空边保留模块，GATConv bias 仍可能进入输出。 | +6（实现后） | **未实现对照**；仅有模型输入接口探针 |
| **G1 / G2a / G2b** | 区分源与目的（关系拆分）与解除方向参数共享（容量）各有什么影响？ | G1→G2a：仅拆 host 关系为 src/dst 两种角色、方向内共享参数、正反向独立、每关系独立 softmax；流路径/头不变。G2a→G2b：仅解除 src/dst 共享（每层 4 个独立主机方向 conv）。角色必须从原始流端点构造，不能按边存储顺序推断。 | G1：91,109 / 57,445；G2a：91,109 / 39,461；G2b：134,309 / 56,901 | G2a +6、G2b +6（G1 已在 M4-B） | **已实现+接口/合成检查**；未训练 |

**合计新增运行**：若下批全部执行，`G1_no_graph` 6 + 同构图 6 + 去服务 6 + G2a 6 + G2b 6 = **30 次**；本轮新增 **0 次**。G3（门控）仍为 `gated_not_run`、G4（关系均值+重连）仍为 `deferred_formal_experiment`，不在本表也不在本轮预算内。

## 3. 实际参数量与梯度活跃参数量

### 3.1 六个已实现变体（public_5class D=99 C=5）

| 变体 | 注册唯一可训练 | 张量数 | 活跃参数量 | 流编码器（注册/活跃） | 图编码器+投影（注册/活跃） | 头/归一化（注册/活跃） | GATConv 前向调用 |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0（参照） | 86,821 | 42 | 40,357 | 0 / 0 | 86,656 / 40,192 | 165 / 165 | 8 |
| G1a（参照） | 87,909 | 45 | 54,245 | 0 / 0 | 87,680 / 54,016 | 229 / 229 | 8 |
| **G1** | **91,109** | 47 | **57,445** | 3,200 / 3,200 | 87,680 / 54,016 | 229 / 229 | 8 |
| **G1_no_graph** | **91,109** | 47 | **3,429** | 3,200 / 3,200 | 87,680 / **0** | 229 / 229 | **0** |
| **G2a** | **91,109** | 47 | **39,461** | 3,200 / 3,200 | 87,680 / 36,032 | 229 / 229 | 12 |
| **G2b** | **134,309** | 67 | **56,901** | 3,200 / 3,200 | 130,880 / 53,472 | 229 / 229 | 12 |

- 注册增量：G1a−G0 = **+1,088**；G1−G1a = **+3,200**；G1−G0 = **+4,288**；G2a−G1 = **0**；G2b−G2a = **+43,200**（参数 fp32 +172,800 B；Adam 状态 +345,600 B；合计 +518,400 B）。
- 其它配置的实测注册参数量（与既有 `test_models.py` 一致）：VM 4 类 D=99 → G0 86,788 / G1a 87,876 / G1 与 G1_no_graph 与 G2a 91,076 / G2b 134,276；public D=76 → G0 75,045 / G1a 76,133 / G1 与 G1_no_graph 与 G2a 78,597 / G2b 115,909。完整逐配置表在 [structure_checks.json](structure/structure_checks.json) 的 `parameter_registry`。
- **“活跃”是合成探针定义**：`grad is not None` 且有限、L2 范数 > 1e-12。它依赖图结构和初始化；对真实数据窗口，某些当前“死”的注意力目标参数可能因多邻居而活跃，反之亦然。**G1_no_graph 的 3,429 是结构性结果**（图分支完全不执行），不随图变化。
- **构造了但未参与梯度的参数是真实存在的**：六个变体都因目标端变换/未使用的第二层 host/service 输出/单入边 softmax 等出现 0 或 None 梯度。特别是 G2 的“每流每角色 1 条入边 → 每关系 softmax 恒 1”，使 G2a/G2b 的一层反向关系与二层目标侧参数大量失效（G2a 39,461 / 91,109；G2b 56,901 / 134,309）。这不是训练性能结论，但**必须在训练入口按张量记录梯度**，并在解释 G2 结果时报告实际活跃参数量。

### 3.2 参数量证据文件与计算方式

- 注册参数量：`unique_parameter_report()`（`named_parameters(remove_duplicate=False)` 检查无别名；`alias_groups=[]`），每变体逐张量形状与 numel 在 JSON 的 `gradient_activity.*.parameters`。
- 活跃参数量：合成多邻居图（7 流、3 主机、3 服务；每条流有主机与服务入边，多主机多邻居）上，`model.train()`、`zero_grad(set_to_none=True)`、交叉熵反向；逐参数记录 `grad_norm` 与 `active`。
- 探针命令（exit 0，90/90 检查通过）：
  ```bash
  .venv/bin/python -B results/p2/m4b_20261230_1930/structure/run_structure_checks.py
  ```

## 4. 各对照详细说明

### 4.1 G1 vs G1_no_graph —— 图分支在相同分类头下的增量

**问题**：固定 C4 流输入、流编码器、LayerNorm 与分类头，只关闭图分支，模型能记住多少流特征之外的信息？

**实现与隔离**：

- 两者使用同一个 `G1Model` 类；`G1_no_graph` 仅将 `graph_branch=False`，注册参数名/形状与 G1 逐项相同（47 张量，91,109）。
- 前向中不调用 `_graph_forward`，直接令 `h_graph = 0`、`graph_proj = 0`，`fused = h_flow`，再走同一 LayerNorm + classifier。
- 因此流输入、分类头、归一化、参数形状与初始化均一致；唯一变化是图分支是否执行。

**合成检查证据**（[structure_checks.json](structure/structure_checks.json) `g1_no_graph_control`）：

| 检查 | 实测 |
|---|---|
| 参数名/形状与 G1 相同 | `True`（47/47 张量） |
| 构造的 GATConv 模块数 / 前向调用次数 | 8 / **0** |
| `debug.graph_branch_enabled` | `False` |
| `h_graph`、`graph_proj` 是否全零 | `True` / `True` |
| `fused == h_flow` | `True` |
| 流路径手动计算最大绝对差 | **0.0** |
| 图分支活跃参数 / 注册参数 | **0** / **87,680** |
| 流+头活跃参数 | **3,429**（6 个张量） |
| G1 全图活跃参数（对照） | **57,445**（图分支 54,016 + 流 3,200 + 头 229） |
| 同权重下 G1（全隔离图）vs G1_no_graph 最大绝对差 | **0.0** |
| 同权重下 G1（多邻居图）vs G1_no_graph 最大绝对差 | **1.3609** |
| 空窗、单流、A→A、全隔离、非有限值 | 既有套件与新增套件均覆盖并通过 |

**结论边界**：上述只证明接口与梯度隔离语义。**不能据此声称图分支有贡献**；需要训练 G1 与 G1_no_graph（同折同种子配对）后比较 Macro-F1、最差折/类召回等。注意 `G1_no_graph` 仍注册 47 个张量；训练入口若用全部参数建优化器，图分支参数有 `None` 梯度（Adam 跳过），但必须在日志中同时记录注册/活跃参数量，避免把 91,109 当作实际更新参数。额外运行：**+6 次**（2 折 × 3 种子；G1 已在 M4-B）。

### 4.2 异构 GAT vs 同构 GAT —— 分关系建模是否有益

**问题**：在节点、邻接、输入和训练预算相同的前提下，把 flow/host/service 与多种关系合并成一个同构 GAT（一套注意力/参数/softmax），效果是否变差？这检验“分关系建模”本身。

**当前状态**：**未实现（interface/implementation gap）**。`architecture.yaml` 的 `architectures` 无 homogeneous 键；`models.VARIANTS` 无对应项；`build_model(config, {"architecture": "homogeneous"/"G1_homogeneous"/...})` 全部抛 `ValueError: unknown architecture`。没有可直接运行的同构模型、配置或测试，故**无实测参数量**。

**待评审设计草案（实现前须冻结）**：

1. **节点与邻接保持一致**：保留 N 个 flow、H 个 host、S 个 service 节点以及全部有向边（每种关系的正向与反向边各恰好一次）。将三类节点映射到统一节点空间（如 flow `0..N-1`、host `N..N+H-1`、service `N+H..N+H+S-1`），把所有关系边合并为一张同构边集，不丢边、不重加反向边。
2. **维度对齐**：flow 保持 99 维；host `[H,2]` 与 service `[S,3]` 不能直接与 99 维混合。推荐使用按节点类型独立的线性投影（host 2→99、service 3→99；flow 可为恒等或 99→99）把三者对齐到共同宽度 99；也可采用零填充，但**零填充本身不携带类型信息**，必须额外保留类型标识。
3. **保留类型标识**：必须记录是否使用类型嵌入（learned type embedding）、类型 one-hot 或类型条件输入。推荐“类型投影 + 可学习类型嵌入（或 one-hot 类型标识）”加入对齐后的节点特征；否则同构模型无法区分“流节点”和“主机节点”，对照将混淆“类型信息缺失”与“注意力共享”。
4. **共享注意力方式**：同构模型每层只有一个共享 `GATConv`，所有关系类型与方向共享同一套 `att_src/att_dst/lin_*`；每个目标节点对**全部入边**做一次全局 softmax（而非 G1 的每关系独立 softmax 再求和）。这一点必须与 G1 的“每关系独立 GATConv + 独立 softmax + 关系输出求和”一起记录；否则无法判断收益来自“关系拆分”还是“归一化粒度”。
5. **其余结构保持不变**：与 G1 相同的 2 层、hidden=32、heads=4/1、dropout 0.3、attention dropout 0.2、无自环、流路径 `ELU(Linear(99,32))`、`LayerNorm(32)`、`Linear(32,5)`、无入边置零策略；否则不是同预算的干净比较。
6. **参数量与容量差**：结构上 G1 图编码器有 **8 个** per-relation `GATConv`（4 关系 × 2 层，注册 86,656，另 `graph_proj` 1,024）；同构模型只有每层 **1 个**共享 `GATConv`（共 2 个）+ 维度对齐/类型参数。若保持相同隐藏宽度，注册参数量预计显著低于 G1，**容量差会与“关系拆分”混杂**；必须实现后通过 `unique_parameter_report` 实测注册/活跃参数量，并记录是否另设容量匹配版本（如加宽共享层或其他容量控制）。**本方案不给出未实测的数字，也不把结构差异当作性能证据。**

**额外运行**：实现并通过同样的小图/反向边/角色/孤立流/梯度/参数检查后，**+6 次**（2 折 × 3 种子）。当前 0 次。

### 4.3 G1 vs 删除服务节点及关联边 —— 服务拓扑是否有贡献

**问题**：C4 已经把 service 属性置零，但服务节点和服务边仍然存在。把服务节点及 flow↔service 边一并删除后，G1 的性能是否变化？这检验“服务拓扑”而非“服务属性值”的贡献。

**为什么 C4 不能替代**：

- C4 的“服务属性置零”发生在标准化之后：`service_x` 全零，但 `service` 节点仍存在，`flow→service` 与 `service→flow` 边仍存在，服务节点的度/连接关系仍然参与第一层目标端注意力与两层消息传递；因此仍然有结构性消息沿服务边进入图路径。
- 合成探针（7 流、3 主机、3 服务）：C4 式置零保留 3 个服务节点、7 条 flow→service 边；删除服务则为 0 个服务节点、0 条服务边、flow 仍为 `[7,99]` 且与基准逐位相同。G1 在二者上的 logits 最大差 **0.8737**（`C4 置零 vs 删除`）；基础图 vs C4 置零最大差 0.0640；基础图 vs 删除最大差 0.8825。
- 因此“属性置零”与“拓扑删除”是不同干预；C4 结果不能推断删除服务节点/边的结果。

**当前状态**：**没有作为对照实现**。

- `architecture.yaml` / `models.VARIANTS` 中没有 `G1_no_service`、`G1_service_removed` 等变体；`build_model` 对 `G1_no_service`、`G1_no_service_nodes`、`service_removed`、`no_service`、`G1_remove_service` 全部拒绝（`unknown architecture`）。
- `graph.py` 的 `build_window_graph` 始终构造 service 节点与关系；没有“去服务”建图模式/缓存视图，也没有 M4-B 运行入口。
- 仅有的能力是**模型输入接口**：`G1` 前向接受 `x_dict["service"]` 形状 `[0,3]`、服务关系为空 `[2,0]` 的输入并输出有限 `[N,5]` logits（合成探针通过）；这只能说明模型代码可消费这种输入，不等于完成了对照。

**合成探针实测**（[structure_checks.json](structure/structure_checks.json) `service_removal_interface_probe`）：

| 输入 | 服务节点 | flow→service 边 | flow 形状 | G1 logits | G1 活跃参数（同模型） |
|---|---:|---:|---|---:|---:|
| 基准 | 3 | 7 | `[7,99]` | 有限 `[7,5]` | 57,445 |
| C4 式：service 属性置零（节点/边保留） | 3 | 7 | `[7,99]` | 有限 `[7,5]` | 56,549 |
| 删除服务节点与关联边 | 0 | 0 | `[7,99]`（逐位同基准） | 有限 `[7,5]` | 39,525 |

**实现该对照前必须补齐**：

1. 在图构建/缓存层增加“删除 service 节点与 flow↔service 边”的视图（两折、三种子一致；不得改变 flow 的 99 维特征、监督掩码、键、顺序和评分口径；不要用 C5-no-service-history 替代，后者删除 15 维历史列而不是服务拓扑）。
2. 保持 host 特征 `[log1p(degree), degree]` 的计算口径不变；P2 host 仅有度特征，不含 service-count 列，因此不存在旧 VGAE 中 host 的 service 计数泄漏列；实现时仍须核对。
3. 明确模型实现方式并记录：
   - 方案 A（仅数据视图）：仍用 G1 四关系模型，但服务关系边为空；注册参数仍 91,109。注意 `GATConv` 的 bias 仍会加到节点输出（探针中 `service_reverse.bias` 仍有非零梯度），因此不是“完全无服务参数”的干净对照。
   - 方案 B（移除 service 关系模块的变体）：从 G1 中去掉 4 个 service 关系 `GATConv`；按参数形状结构推导，它们合计 **43,456** 参数（一层 2×13,440 + 二层 2×8,288；来自实际 shape，JSON `service_removal_interface_probe.remove_service_variant_structural_note`），注册将从 91,109 降为 **47,653**（须实现后实测并核对）；此时容量差也需报告，不能把差异全部归因于服务拓扑。
4. **不要**把旧候选/旧代码当作本对照：`lab/vgae_ablation_hetero.py` 的 `no_service` 是 normal-only VGAE（不同模型族、host 8 维 / service 2 维）；`scripts/_activity_repair_lib.py` 的 `service_mode=no_service_edge` 是旧 G0 activity HeteroGAT helper，不是 G1，也不在 M4-B 协议上。

**额外运行**：实现并完成小图/梯度/参数检查后 **+6 次**。当前 0 次。

### 4.4 G1 / G2a / G2b —— 区分源与目的、解除参数共享

**问题**：把“源主机”和“目的主机”从共享关系拆开后，模型是否能分别建模方向角色？再把源/目的参数共享解除，增量来自哪里？两者必须分开解释：**G1→G2a 是关系拆分/归一化结构变化；G2a→G2b 是参数独立/容量变化。**

**角色语义（从原始端点，而不是边存储顺序）**：

- `scripts/p2/graph.py` 中 `role_edge_index("to_src_host")` 直接取 `src_idx`，`to_dst_host` 直接取 `dst_idx`，`to_service` 直接取 `svc_idx`；`src_idx`/`dst_idx` 由原始 flow 的 `src`/`dst` 字符串映射到主机索引。`legacy_host_edge_index()` 只是把源角色边与目的角色边拼接，**不是**角色来源。
- 合成检查使用主机索引非单调的 4 条流（源索引 `[1,0,2,0]`、目的索引 `[0,2,2,0]`、服务索引 `[3,0,1,2]`），其中第 4 条为 A→A：`to_src_host` 目标严格等于 `src_idx`，`to_dst_host` 目标严格等于 `dst_idx`，`to_service` 目标严格等于 `svc_idx`；A→A 的源/目的两角色都保留（均指向 host 0）。
- 边数：role 六关系各 4 条正向、4 条反向；反向是正向的精确转置副本（每条恰好一次）。G2a/G2b 前向不修改输入边张量。
- 存储顺序无关性：独立打乱每个 role 关系的边列顺序，G2a/G2b logits 最大差 **0.0**；打乱 legacy 四关系边列顺序并与 roles 一起传入，G2a/G2b logits 最大差 **0.0**（legacy 仅用于多重集交叉校验）。
- 反向边校验：删除任一反向关系 → `ValueError: missing required edge relation ...`；重复反向边 → `ValueError: reverse edge mismatch ...`；模型从不自动补边/去重。若同时提供 legacy 与 roles，而 role 并集与 legacy 不匹配，→ `ValueError: G2 source/destination role edges do not recombine ...`。
- **边界**：模型校验能检查每流源/目的计数、反向对称和（可选）legacy 并集，但**仅凭 role 边无法恢复真实端点**；若源/目的目标被整体互换且并集不变，模型前向无法识别。因此端点到角色的正确性由 `graph.py` 构造层保证（本次已验证构造接口），训练/评估必须使用同一构造器，不能从缓存边顺序猜角色。这在方案和后续审计中须明确记录。

**关系拆分 vs 容量**：

| 对比 | 变化 | 注册参数 | 合成活跃参数 | 解释 |
|---|---|---:|---:|---|
| G1 → G2a | host 关系拆成 src/dst；方向内共享参数；正反向独立；每关系独立 softmax；其他一致 | 91,109 → 91,109（**0**） | 57,445 → **39,461**（−17,984） | 只改变关系拆分与归一化；不是容量变化 |
| G2a → G2b | 解除源/目的共享：每层 4 个独立主机方向 conv；其他一致 | 91,109 → **134,309**（**+43,200**） | 39,461 → **56,901**（+17,440） | 只改变参数独立/容量；但活跃增量远小于注册增量 |

**关键观察（接口层面，不是性能结论）**：

- G2a/G2b 的每流每个 role 关系恰好 1 条入边，因此每关系 softmax 恒为 1；一层反向关系只作为二层注意力目标、二层 host/service 输出不进入 flow 分类，导致大量参数梯度为 None/零。G2a 活跃 39,461/91,109；G2b 56,901/134,309。合成多邻居图下，一层 `host_reverse`/`service_reverse`、二层 `host_forward`/`service_forward` 及二层反向 `lin_dst` 均不活跃；G2b 同样模式。
- 因此 G1 vs G2a 并非“容量匹配的注意力对比”：虽然注册相同，但活跃参数与归一化行为都变了；G2a vs G2b 也不是纯容量对照（+43,200 注册但仅 +17,440 活跃）。训练后解释结果时必须同时报告注册/活跃参数量、每关系输出范数和退化参数，不能宣称“方向拆分收益=注意力收益”或“独立参数收益=容量收益”。
- 训练入口如按全部参数建优化器，G2a 的共享模块不能重复登记（`check_optimizer_no_duplicate_parameters` 需通过）；`G2a` 的 `host_forward`/`host_reverse` 以同一模块调用两次实现源/目的共享，`alias_groups=[]`。这些既有约束已在 `test_models.py` 覆盖，新增检查再次核对。

**额外运行**：G2a +6、G2b +6（G1 的 6 次已在 M4-B 12 次矩阵内）。当前 0 次。

## 5. 接口与合成检查记录

### 5.1 命令与退出码

均从仓库根目录执行，CPU/float32，无训练：

| 命令 | 退出码 | 测试数 | 结果 | 日志 |
|---|---:|---:|---|---|
| `.venv/bin/python -B tests/p2/test_models.py -v` | 0 | 29 | OK | [test_models_output.txt](structure/test_models_output.txt) |
| `.venv/bin/python -B tests/p2/test_graph.py -v` | 0 | 6 | OK | [test_graph_output.txt](structure/test_graph_output.txt) |
| `.venv/bin/python -B tests/p2/test_m4b_structure.py -v` | 0 | 11 | OK | [test_m4b_structure_output.txt](structure/test_m4b_structure_output.txt) |
| `.venv/bin/python -B results/p2/m4b_20261230_1930/structure/run_structure_checks.py` | 0 | 90/90 checks | ok | [structure_checks.json](structure/structure_checks.json) |

说明：新增测试文件仅使用 unittest（项目 venv 无 pytest）；runner 通过 subprocess 复跑上述三套 unittest 并额外重复全部标量探针，JSON 中同时记录命令、退出码、耗时、测试数、环境、文件 SHA-256、逐参数梯度与所有检查项。

### 5.2 新增 `tests/p2/test_m4b_structure.py` 覆盖（11 项）

1. `test_actual_parameter_counts_public_vm_and_d76`：public D99、VM D99、public D76 三组配置 × 6 变体的实际注册参数量/张量数/无别名/字节数。
2. `test_variant_contract_matches_architecture_config`：G1_no_graph 的 `graph_branch=False`、`flow_path=True` 与 YAML 一致；G2a/G2b 共享/独立方向标志；G3/G4 状态。
3. `test_same_head_no_graph_execution_and_flow_only_output`：G1_no_graph 与 G1 参数形状一致；GATConv 前向调用 0；`graph_branch_enabled=False`；`graph_proj/h_graph` 全零；流路径手动一致；同权重隔离图等于 G1、全图不等；分类头/流输入保持。
4. `test_no_graph_branch_gradients_and_exact_active_parameters`：G1_no_graph 活跃参数恰为 3,429（6 张量）；41 个图分支张量（87,680 参数）全部 None/零梯度；G1 注册 91,109。
5. `test_flow_and_graph_branches_both_receive_gradients`：G1 活跃 57,445；流路径 3,200、图分支 54,016、头 229；两路关键张量梯度非零有限。
6. `test_isolated_flow_zeroes_graph_branch_and_preserves_flow_path`：G1/G2a/G2b 孤立流 `graph_proj=0`、`fused=h_flow`、手动流路径一致、其余流图分支非零；全隔离图退化为流路径；G1_no_graph 全零。
7. `test_role_relations_come_from_raw_endpoints_not_edge_order`：非单调主机索引、A→A 双角色；role 边目标 = 原始端点；反向边恰一次；role 边列打乱不变；legacy 打乱并与 roles 合并输出不变。
8. `test_reverse_relations_are_validated_not_added`：G1/G2a/G2b 缺失反向、重复反向均 `ValueError`；输入边不被修改；关系名与 `graph.py` 一致。
9. `test_g2a_g2b_same_structure_and_registered_vs_active_parameters`：G1/G2a/G2b 注册与活跃计数；G2 共享/独立结构、单入边 softmax=1 导致的死参数清单；G2b +43,200 注册、+17,440 活跃。
10. `test_g1_service_removed_input_interface_and_c4_zero_attrs_not_substitute`：G1 接受无服务节点/边输入，flow 仍 99 维；C4 置零与删除服务 logits 差异 >1e-4；C4 保留服务节点/边。
11. `test_homogeneous_and_service_removal_controls_are_not_implemented`：架构/变体登记表无 homogeneous、no_service 键；`build_model` 对相关名称抛 `unknown architecture`；G3/G4 状态保持 gated/deferred。

### 5.3 这些检查证明了什么 / 没证明什么

**已证明（接口与合成语义）**：

- 六个已实现变体的构造、参数量、前向形状/有限性、反向边校验、节点重编号/合批不变性等继续通过既有测试；新增检查覆盖 G1_no_graph 同头对照、G1 两路梯度、孤立流、G2 角色来自端点与边序无关性、服务输入接口探针、未实现对照的拒绝。
- 明确记录“注册参数量”和“合成图梯度活跃参数量”的差别，以及 G2 拆分导致的退化参数；这是后续训练解释的必要基线，不是性能结论。

**未证明（必须等训练/独立验证）**：

- 图分支在 G1 中是否带来 Macro-F1/召回收益；G1_no_graph 的接口一致性不能替代配对训练比较。
- 分关系建模（异构 vs 同构）、方向拆分（G1 vs G2a）、解除共享（G2a vs G2b）、服务拓扑（G1 vs 去服务）是否有收益；同构与去服务对照尚未实现，连接口对照都未成立。
- 任何真实窗口上的活跃参数量、优化轨迹、早停行为、泛化或线上性能；合成图的 3,429/57,445/39,461/56,901 等数字不能写成真实训练结果。
- 服务属性置零（C4）与删除服务拓扑的性能比较；本方案只有合成 logits 差异证明二者不等价，不能推断性能差异方向或大小。

## 6. 答辩用图

![M4-B 结构对照总览：G1 残差异构 GAT（公开集五分类，C4 输入）](structure/architecture_diagram.png)

- 矢量版：[architecture_diagram.svg](structure/architecture_diagram.svg)；Mermaid 源：[architecture_diagram.mmd](structure/architecture_diagram.mmd)。PNG 由 SVG 使用系统 `qlmanage` 渲染后按内容裁剪（无额外重型依赖）。
- 图例约定：蓝=flow 节点，绿=host 节点，橙=service 节点；红色 C4 框标出“服务属性标准化后置零、节点与边保留”的位置；黄色“历史信息入口”框标出 23 维预计算历史；绿色实线框=已实现+接口/合成检查；灰色虚线=未实现；琥珀色=仅接口；红色=待训练验证。
- 图的读法（答辩口径）：① 输入层先说明 C4 改的是属性值，服务拓扑仍在；② 图分支为 G1/G2 的残差提供 `g`，无入边流显式置零；③ 对照卡片只说明接口事实与参数事实，任何“有用/无用”的判断都指向“待训练验证”，不把接口检查说成实验结论。

## 7. 实现缺口与下一批建议（不排期、不执行）

| 缺口 | 需要补的内容 | 状态/依赖 |
|---|---|---|
| 同构 GAT 对照 | 冻结上述设计（节点统一、类型对齐/类型标识、共享注意力/全局 softmax）；新增模型变体/配置/测试/参数与活跃参数记录/运行入口；补容量差记录 | **未实现**；实现并通过小图检查后才可排 6 次运行 |
| 去服务节点/边对照 | 图构建/缓存去服务视图（保留 99 维 flow 与 23 维历史）；明确模型方案 A/B 并记录参数量与容量差；测试/运行入口 | **未实现对照**；仅 G1 模型输入探针通过；实现后 6 次运行 |
| G1_no_graph | 已实现；建议在训练入口同时记录注册/活跃参数量与图分支梯度为空 | 可训练；6 次（若下批） |
| G2a / G2b | 已实现；训练时记录关系输出范数、死参数梯度、源/目的角色构造来源；解释时区分关系拆分与容量/参数独立 | 可训练；各 6 次（若下批） |

**若下一批只追加一组（建议，不构成本轮授权）**：优先 `G1_no_graph`（+6 次）。理由是它实现已就绪、同头同流输入、接口/梯度隔离已验证，能直接回答“相同分类头下图分支增量”；同构图与去服务对照需先补实现，G2a/G2b 训练成本更高且涉及退化梯度解释。最终是否追加、追加哪些，由 lead/用户结合 117 与 M4-B 训练结果决定。

## 8. 证据边界与写入边界

- 本交付**没有训练任何模型**，没有读取/修改 M3、M4-A 运行目录与冻结清单，没有动 `arch/`、`temporal/` 或其他 agent 文件，没有写 `docs/118`。
- 所有合成数字（logits 差、活跃参数、调用次数等）均来自 `structure_checks.json`；命令、退出码、耗时、环境、代码/配置 SHA-256 一并保存在该 JSON。
- 既有测试基线：`test_models.py` 29 项与 `test_graph.py` 6 项未修改并全部通过；新增测试 11 项全部通过。若后续修改 `models.py`/`graph.py`/`architecture.yaml`，必须重跑本方案中的 runner 与测试，并重新生成 JSON/图（当前清单哈希已记录在 JSON 的 `provenance.file_hashes`）。
- 本方案不构成任何性能/泛化/线上可用性声明；G3/G4 及跨窗口时序均不在本文件结论范围。
