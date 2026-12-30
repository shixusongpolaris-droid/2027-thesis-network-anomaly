# P2 首轮架构交付报告：G0 / G1a / G1 / G1_no_graph / G2a / G2b

- **run_id**: `arch_20261230_1001`
- **生成时间**: 2026-12-30 10:11（Asia/Shanghai）
- **依据**: [P2 工作指南](../../../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)（2026-12-30 09:52，187 行，SHA-256 `a4926a5b…e20a9`）§3、§4D、§5–§7；[protocol.yaml](../../../configs/p2/protocol.yaml)；[architecture.yaml](../../../configs/p2/architecture.yaml)。
- **状态**: 首轮模型代码、配置、小图单测、旧权重兼容与实测摘要**已完成**。**未做 M3/M4 训练**；G3 为 `gated_not_run`，G4 为 `deferred_formal_experiment`。本报告不提供任何真实数据准确率、Macro-F1、泛化或 M4 比较结论。
- **机器可读汇总**: [summary.json](summary.json)、[manifest.json](manifest.json)、[parameter_shapes.json](parameter_shapes.json)、[g0_compat_real_windows.json](g0_compat_real_windows.json)、[test_output.txt](test_output.txt)、[reproduce.sh](reproduce.sh)。
- **预登记**: [preregistration.json](preregistration.json) 写于 **2026-12-30T10:01:14+08:00**，早于任何比较运行；[snapshots/](snapshots/) 保存 protocol/architecture/features/guide/label_mapping 与当时 graph.py 的快照。

## 1. 结论摘要

1. **代码与配置**：实现 `build_model(config, metadata)` 与 `forward(x_dict, edge_index_dict)`，返回 `[N, C]` 原始 logits；`debug=True` 额外返回分支张量。交付 G0、G1a、G1、G1 关闭图分支同头对照（`G1_no_graph`）、G2a、G2b 六个变体；G3/G4 未作为活跃候选实现，已记录门控/延后原因。
2. **G0 旧权重兼容**：`results/activity_clock/activity/temporal_{42,2027,3407}.pt` 均以 `strict=True` 加载，状态字典 42 个张量、名称集合与旧实现完全一致，参数量 **86,821** 与旧 `HeteroGAT` 相同。对**同一输入**逐流比较：
   - 合成图（3 种子 × micro/多邻居共 6 次、30 条流）：最大绝对误差 **0.0**，类别翻转 **0**，逐位相等；
   - 真实活动图代表性窗口（12 窗 × 3 种子 = 36 次、**147,561** 条流）：最大绝对误差 **0.0**，类别翻转 **0**，逐位相等；
   - 真实测试集全部 106 窗（种子 42、**280,401** 条流）：最大绝对误差 **0.0**，类别翻转 **0**，逐位相等。
   预登记容差为 float32 `atol=1e-6, rtol=1e-5`，全部通过。
3. **G1a/G1**：G1a = G0 `h_graph` → 无偏置 `Linear(32,32)` → `LayerNorm(32)` → 分类头；G1 = G1a 的图分支加 `ELU(Linear(D,32)(x_flow))` 残差后再归一化。无入边流（隔离流）图分支被显式置零，流路径保留；`G1_no_graph` 同头对照关闭整条图分支（`g=0`），参数形状与 G1 相同但图编码器不执行、无梯度。
4. **G2a/G2b**：主机关系按原始端点拆成源/目的角色；G2a 的两种 flow→host 关系共享一套参数、两种 host→flow 关系共享另一套（正反向独立、按关系各自 softmax、输出求和），服务关系独立；G2b 解除源/目的共享。G2b 相比 G2a 增加 **+43,200** 个唯一可训练参数（+172,800 B fp32；Adam 状态 +345,600 B；合计 +518,400 B）。无 CUDA，显存未测；CPU RSS 差异在噪声内（见 §5.6）。
5. **数值行为与边界**：随机/逆序节点重编号与“两窗合批再拆开”在全部 6 个变体上逐流 logits 最大误差 ≤ **4.17e-7**（预登记 `atol=1e-5, rtol=1e-5`）；空窗返回 `[0,C]` 且 `cross_entropy_loss` 返回 `None`；单流、A→A 单流、隔离流、空关系（无服务边/无主机边/节点移除/全空）、非有限输入（显式 `ValueError`）均覆盖。
6. **重要观察（待 M4 验证，不是训练结论）**：G2 拆分后每条角色关系对每个流只有 1 条入边，flow 目标侧 softmax 恒为 1，导致第 1 层反向关系与第 2 层未使用输出对损失无梯度（实测梯度为 0/None）；G2a 的图分支范数与 G1 不同（micro 上 `h_graph` L2 17.84 vs 6.98）。详见 §5.8 与 §6。
7. **未解决/限制**：未训练、未比较 M4；GATConv 目标端变换 `lin_dst` 在标准 GAT 中常因 softmax 平移不变性而梯度为 0/近 0（旧 G0 第 2 层 host/service 目标输出本来就未被分类头使用）；CPU 内存近似；旧真实图兼容覆盖“代表窗口全种子 + 全测试集种子 42”，未穷尽所有 split×seed。详见 §6。

## 2. 交付文件与写入边界

| 路径 | 内容 |
|---|---|
| [scripts/p2/models.py](../../../scripts/p2/models.py) | 模型实现（G0/G1a/G1/G1_no_graph/G2a/G2b、`build_model`、严格图校验、`cross_entropy_loss`、参数统计辅助） |
| [scripts/p2/synthetic_graph.py](../../../scripts/p2/synthetic_graph.py) | 独立于 graph.py 的小图/变换助手（micro、多邻居、单流、空图、隔离流、空关系、重编号、合批） |
| [configs/p2/architecture.yaml](../../../configs/p2/architecture.yaml) | 架构配置、关系契约、类别顺序、预登记容差、G3/G4 门控、旧权重兼容与测试命令 |
| [tests/p2/test_models.py](../../../tests/p2/test_models.py) | 29 个 unittest 用例（兼容、前向、不变性、梯度、参数、边界、graph.py 集成） |
| `results/p2/arch_20261230_1001/` | 本报告、manifest、summary、参数形状、旧图兼容明细、测试输出、复现脚本 |

未修改：`scripts/p2/build_stream.py`、`scripts/p2/graph.py`、`scripts/p2/audit_*.py`、`configs/p2/features.yaml`、`configs/p2/protocol.yaml`、`configs/p2/experiments.yaml`、其他 `tests/p2/test_*.py`、任何 P0/P1 代码/数据/权重/结果、任何在线服务。未做 git commit/push。

> 说明：`snapshots/graph.py` 是 10:01:13 预登记时的版本（SHA-256 `e99770c1…`）。graph.py 所有者随后在 10:01:51 对齐了 legacy 服务关系名（当前 SHA-256 `94cb28c2…`，`legacy` 服务键为 `flow→to→service` / `service→rev_to→flow`，`roles` 服务键为 `flow→to_service→service` / `service→rev_to_service→flow`）。模型、测试与 10:11 实测均针对**当前** graph.py 运行并通过；正式关系名以当前 graph.py 为准。

## 3. 接口与实现

### 3.1 工厂、前向与输入

- `build_model(config, metadata)`：`config` 可为 `configs/p2/architecture.yaml` 路径或映射（也可传扁平覆盖，如 `{"architecture": "G1", "debug": true}`）；`metadata` 为 `{architecture, dataset, flow_dim, [host_dim=2], [service_dim=3], [node_dims], [num_classes], [class_names], [label_mapping], [edge_types]}`。变体可由 `config["architecture"]` 或 `metadata["architecture"]` 选择。`dataset` 默认 `public_5class`；VM 用 `vm_4class` 单独配置四分类头。
- `forward(x_dict, edge_index_dict)` 返回 `[N,C]` 原始 logits（未做 softmax）；`forward(..., debug=True)` 或 config `debug: true`（或 `model.debug=True`）返回含 `logits` 与分支张量的 dict。训练循环调用默认前向时仍得到张量。
- 输入：`flow [N,D]`（默认 D=99，即 76 基础 + 23 历史**只拼接一次**；特征消融可传 D=76；D 由 metadata/config 读取）、`host [H,2] = [log1p(degree), degree]`、`service [S,3] = [log1p(port), protocol, log1p(degree)]`；host/service 按训练折标准化在上游完成。模型不做缺失值填补/标准化；IP 索引不得作为连续特征。
- Debug 分支键：
  - G0：`logits, h_graph`；
  - G1a：`logits, h_graph, graph_proj, normalized`；
  - G1 / G1_no_graph / G2a / G2b：`logits, h_graph, h_flow, incoming_mask, graph_proj, fused, normalized, graph_branch_enabled`；G2 另含 `relation_outputs = {"layer1": {关系: 张量}, "layer2": {...}}`（每关系 GATConv 输出，未求和，用于范数/方向诊断）。
- 类别顺序：公开集每次构建都从 `datasets/CICIDS2017_clean/label_mapping.csv` 的 `label7` 首次出现顺序重新推导并断言为 `["Normal","Scan","DoS/DDoS","BruteForce","WebAttack"]`；配置/元数据不一致会 `ValueError`。VM 四分类头独立配置为 `["Normal","Scan","DoS/DDoS","BruteForce"]`，测试核对 `lab/vm_multiclass_gnn.py` 的 `CLASSES`，并验证 public/VM 互不串用。
- `cross_entropy_loss(logits, targets, weight=None)`：空窗返回 `None`（训练循环应跳过损失/优化步），非空直接 `F.cross_entropy`，不做隐式加权。

### 3.2 逐变体定义

| 变体 | 定义 | 唯一可训练参数量 (public C=5, D=99) |
|---|---|---:|
| **G0** | 原结构：`HeteroConv(aggr=sum)` 每关系 `GATConv`；第 1 层 4 头×32 拼接(128)，ELU，dropout 0.3；第 2 层 1 头×32，ELU，取流表示 `h_graph`；注意力 dropout 0.2、`add_self_loops=False`；`lin: Linear(32,C)`。保留旧参数名（`conv1/conv2/lin`、`convs.<flow___to___host>` 等）与旧 `load_state_dict` 方式；lazy `in_channels=(-1,-1)`。`h_graph` 直接进分类头。 | **86,821**（42 张量） |
| **G1a** | G0 `h_graph` → 无偏置 `Linear(32,32)` → `LayerNorm(32, eps=1e-5)` → `Linear(32,C)`。投影/归一化对照；无流编码器。图编码器与 G0 同构同参数名，可加载旧 G0 `conv1/conv2` 权重（实测 `h_graph` 与 G0 一致）。 | **87,909**（45） |
| **G1** | G1a + `f = ELU(Linear(D,32)(x_flow))`；`g = graph_proj(h_graph)`，无入边流的 `g` 显式置 0；`LayerNorm(f+g)` → 分类头。 | **91,109**（47） |
| **G1_no_graph** | G1 的同头对照：`graph_branch=False`，图编码器不执行，`g=0` 对所有流，`f` 路径保留；参数形状与 G1 完全相同（91,109）。 | **91,109**（47） |
| **G2a** | 在 G1 基础上把主机关系拆为源/目的：`flow→to_src_host→host`、`flow→to_dst_host→host` 共用一套 GATConv 参数；`host→rev_to_src_host→flow`、`host→rev_to_dst_host→flow` 共用另一套；正反向独立；每关系单独调用 GATConv（各自 softmax）后输出求和；服务关系 `to_service/rev_to_service` 独立。流路径与残差、无入边置零同 G1。 | **91,109**（47） |
| **G2b** | 解除 G2a 源/目的共享：每层四个独立主机方向 GATConv + 两个独立服务 GATConv；其余同 G2a。 | **134,309**（67；+43,200） |
| G3 | 仅当开发集显示流路径与图路径互补错误时启用拼接/门控比较；**本轮未实现为活跃候选**。 | — |
| G4 | 正式实验结构对照（关系均值聚合 + 度保持重连）；**本轮未执行完整训练比较**。 | — |

### 3.3 边索引、反向边与角色校验（模型前向严格执行，不修改输入）

- 所有边必须 `torch.int64`、形状 `[2,E]`、`row0=源`、`row1=目标`；与 `flow` 同设备；索引在节点数范围内。
- 关系必须齐全且**已包含反向边恰好一次**：G0/G1 使用 `LEGACY_RELATIONS`（与 graph.py 一致）：`flow→to→host`、`flow→to→service`、`host→rev_to→flow`、`service→rev_to→flow`；G2 使用 `ROLE_RELATIONS`：`flow→to_src_host→host`、`host→rev_to_src_host→flow`、`flow→to_dst_host→host`、`host→rev_to_dst_host→flow`、`flow→to_service→service`、`service→rev_to_service→flow`。
- 反向校验：对每条正向关系，反向边取反后的 `(src,dst)` 多重集必须与正向完全一致；缺失反向、只重复反向、双向同时重复都会被拒绝（测试覆盖）。模型**从不**调用 `ToUndirected`、不添加/对称化/去重边、不修改输入字典或张量。
- 角色计数：G0/G1 每个流的 `flow→host` 出边必须为 0 或 2（源+目的；A→A 贡献两条同端点边），`flow→service` 为 0 或 1；G2 每个流的源角色/目的角色计数必须相等且各为 0 或 1（A→A 两种角色都保留），服务 0/1。A→A 若只保留一种角色会被拒绝。
- 当 G2 输入同时携带 legacy 共享关系时，额外校验“源角色 ∪ 目的角色”与 legacy `flow→host` 多重集一致（防止按缓存边顺序猜角色）；服务同理。仅传 roles 时无法从边本身恢复原始 IP，这由 graph.py 的端点角色构造与端到端测试保证。
- 非有限输入：`x_dict` 任一节点类型含 NaN/Inf 立即 `ValueError`（fail fast，不做静默填补）。
- 隔离流判定：G1/G2 以入边（host→flow、service→flow 及 G2 三个反向关系）计算 `incoming_mask`；无入边流的 `graph_proj` 显式置 0，`fused=h_flow`，经 `LayerNorm` 后走分类头；G1a（纯图对照）不置零。

## 4. 预登记与复现命令

- 预登记文件 [preregistration.json](preregistration.json) 于 **2026-12-30T10:01:14+08:00** 写入（早于测试与旧权重比较），登记：
  - G0 vs 旧实现：float32 CPU，`atol=1e-6, rtol=1e-5`，报告 max abs error、类别翻转；
  - 节点重编号 / 合批拆分：float32 CPU，`atol=1e-5, rtol=1e-5`；
  - 非有限值 fail fast；空窗 `[0,C]` 并跳过损失；
  - P1 20 分钟短测结束（10:10 左右）前只做小合成测试，旧真实图比较推迟到 10:11 之后并确认 `lab/live15_service.py` 已退出。
- 实际执行命令与退出码（本 run）：
  1. `.venv/bin/python -B tests/p2/test_models.py -v` → **exit 0**，`Ran 29 tests in 2.753s`，`OK`；输出见 [test_output.txt](test_output.txt)。等价命令 `.venv/bin/python -B -m unittest discover -s tests/p2 -p 'test_models.py'` 亦通过（exit 0）。
  2. `.venv/bin/python -B results/p2/arch_20261230_1001/run_checks.py --out results/p2/arch_20261230_1001 --real-graphs` → **exit 0**（10:11:10 启动，10:11:31 完成，19.04s；其中 10:11:14 在确认 P1 服务已退出后加载真实旧图）。输出 `summary.json`、`parameter_shapes.json`、`g0_compat_real_windows.json`、`test_output.txt`。
  3. `.venv/bin/python -B results/p2/arch_20261230_1001/manifest.py` → 生成 [manifest.json](manifest.json)（exit 0）。
  4. `results/p2/arch_20261230_1001/reproduce.sh results/p2/arch_20261230_1013_reprotest` → **exit 0**（10:12:58–10:13:19，19.37s）：在全新临时目录复跑 29 项单测（OK）、全部合成/真实图检查与旧权重比较（G0 代表窗口 36 次/147,561 流与测试集 106 窗/280,401 流均 max abs=0.0、翻转 0、逐位相等）、并生成新目录 manifest（`status=complete failures=0`）。为保持本轮只保留一个正式 run 目录，该临时复现目录在验证后已删除；`reproduce.sh` 可按需再次运行。
- 复现命令（写入**新的** run 目录，拒绝覆盖已有目录）：
  ```bash
  results/p2/arch_20261230_1001/reproduce.sh results/p2/arch_<new_run_id>
  ```
  脚本会复制 protocol/config 快照与预登记、运行单测与全部检查（含旧真实图比较）、生成新目录的 manifest；已在临时目录实测通过（见上）。

## 5. 实测结果

环境：macOS arm64，Python 3.12.16，torch 2.15.0，torch_geometric 2.8.1，numpy 2.3.5，pandas 3.0.1，sklearn 1.7.2，PyYAML 6.0.5；**CPU**（`torch.cuda.is_available()=False`）；float32；模型随机初始化种子 0，旧权重种子 42/2027/3407。

### 5.1 单元测试（29 项，全部通过）

覆盖：公开类别顺序从原始 label mapping 推导并断言、VM 四分类独立头、配置路径/扁平/调试开关、G3/G4 不可构建与容差核对、metadata 边类型断言；micro 3 流/2 主机/2 服务与边计数/A→A 双角色/按原始端点构造角色；六变体前向形状与 debug 分支；G1a 仅图投影+LayerNorm 对照、G1 手算、G1_no_graph 同头对照、隔离流图分支置零且流路径保留；G2a/G2b 共享/独立参数与优化器无重复、G2 消息方向（逐关系输出目标端集合）、G2 角色与 legacy 一致性交叉校验；反向边缺失/重复/类型/形状/越界/角色不匹配拒绝且不修改输入；空窗返回 `[0,C]` 且损失跳过、单流与 A→A 单流、空关系与全隔离；非有限值拒绝；节点重编号（随机与逆序）与合批拆分不变性；G0 旧权重 strict 加载与逐流一致性；G1a 加载旧 conv 权重后 `h_graph` 与 G0 一致；flow/graph 两路有效梯度与 G2 单入边退化观察；三组数据配置（public D=99、VM D=99、public D=76）参数计数与优化器唯一性；graph.py 真实构造 micro 图端到端（关系名、边计数、角色、空窗）与独立合成图一致性。

### 5.2 Micro 图与关系计数

三条流 `A→B`、`B→A`、`A→A`；前两条同服务（`80|6`），第三条另一服务（`22|6`）。节点：流 3、主机 2（A、B）、服务 2（`22|6`、`80|6`）；角色索引 `src=[0,1,0]`、`dst=[1,0,0]`、`svc=[1,1,0]`。

| 关系 | 正向边数 | 反向边数 | 说明 |
|---|---:|---:|---|
| G0/G1 legacy `flow→to→host` / `host→rev_to→flow` | 6 | 6 | 每流 2 条（源+目的）；A→A 两条均指向主机 A |
| G0/G1 legacy `flow→to→service` / `service→rev_to→flow` | 3 | 3 | 每流 1 条 |
| G2 `flow→to_src_host→host` / `host→rev_to_src_host→flow` | 3 | 3 | 源端点为 A、B、A |
| G2 `flow→to_dst_host→host` / `host→rev_to_dst_host→flow` | 3 | 3 | 目的端点为 B、A、A |
| G2 `flow→to_service→service` / `service→rev_to_service→flow` | 3 | 3 | 每流 1 条 |
| 全变体输出 | — | — | `[3,5]`，有限；G2 关系输出层 1 目标形状 host `[2,128]`、service `[2,128]`、flow `[3,128]`；层 2 对应 `[·,32]` |

A→A（流 2）在 G2 roles 中 `to_src_host` 与 `to_dst_host` 各有一条 `(2,0)` 边；legacy 中对应两条 `(2,0)`。graph.py 真实构造的 micro 图与独立合成图在节点/角色数组、边计数、前向 logits 上一致（容差 `atol=1e-6`）。

### 5.3 参数量、参数形状与优化器唯一性

唯一可训练参数量（`unique_parameter_report`；表中为实际计数，与旧模型比较一致）：

| 数据/宽度 | G0 | G1a | G1 | G1_no_graph | G2a | G2b |
|---|---:|---:|---:|---:|---:|---:|
| public 5 类, D=99 | 86,821 | 87,909 | 91,109 | 91,109 | 91,109 | 134,309 |
| VM 4 类, D=99 | 86,788 | 87,876 | 91,076 | 91,076 | 91,076 | 134,276 |
| public 5 类, D=76 | 75,045 | 76,133 | 78,597 | 78,597 | 78,597 | 115,909 |
| 参数张量数 | 42 | 45 | 47 | 47 | 47 | 67 |

- 增量：G1a−G0 = **+1,088**（32×32 无偏置投影 1,024 + LayerNorm 64；旧 `lin` 165 与分类头 165 互换）；G1−G0 = **+4,288**（G1a 增量 + 流编码器 99×32+32=3,200）；G2a = G1（图编码器同形状，0 增量）；G2b−G2a = **+43,200**（第 1 层独立 `host_forward` 13,312 + `host_reverse` 13,312；第 2 层独立 `host_forward` 8,288 + `host_reverse` 8,288；合计 43,200）。
- G2b 内存增量（精确字节）：参数 +172,800 B（43,200×4）；Adam 一阶+二阶状态 +345,600 B；合计 +518,400 B（约 506 KiB）。CPU RSS 实测见 §5.6。
- 共享参数引用：G2a 的 `conv1.host_forward`/`conv2.host_forward` 分别对 src、dst 各调用一次（同一模块，非重复注册），`host_reverse` 同理；`state_dict` 无别名键；`alias_groups=[]`；`Adam(model.parameters())` 的参数 id 唯一且等于唯一可训练张量数（6 变体 × 3 组配置均通过）。G2b 的 `host_forward_src/dst`、`host_reverse_src/dst` 权重张量互不相同。
- 每层形状（public D=99；完整逐张量清单见 [parameter_shapes.json](parameter_shapes.json)）：
  - G0/G1a/G1 图编码器：`conv1` 每关系 `lin_src/lin_dst`：`flow→host` (128,99)/(128,2)，`flow→service` (128,99)/(128,3)，`host→flow` (128,2)/(128,99)，`service→flow` (128,3)/(128,99)；`att_src/att_dst` `(1,4,32)`；`bias (128,)`。`conv2` 每关系 `lin_src/lin_dst (32,128)`、`att (1,1,32)`、`bias (32,)`。
  - G0 `lin.weight (5,32)`、`lin.bias (5,)`；G1a/G1/G2 `graph_proj.weight (32,32)`（无 bias）、`norm.weight/bias (32,)`、`classifier.weight (5,32)`、`classifier.bias (5,)`；G1/G1_no_graph/G2 另 `flow_encoder.weight (32,99)`、`flow_encoder.bias (32,)`。
  - G2a/G2b 图编码器：`conv1` 的 `host_forward`(或 `_src/_dst`) `lin_src (128,99)`、`lin_dst (128,2)`，`host_reverse` `lin_src (128,2)`、`lin_dst (128,99)`；`service_forward` `lin_src (128,99)`、`lin_dst (128,3)`；`service_reverse` `lin_src (128,3)`、`lin_dst (128,99)`；`att (1,4,32)`、`bias (128,)`；`conv2` 对应 `(32,128)`、`att (1,1,32)`、`bias (32,)`。

### 5.4 不变性与梯度

- 节点重编号（多邻居 7 流图，随机排列与逆序；eval、float32）：全部变体逐流 logits 最大绝对误差（预登记 `atol=1e-5, rtol=1e-5`）：

| 变体 | 随机重编号 max abs | 逆序重编号 max abs | 两窗合批拆分 max abs（窗1/窗2） |
|---|---:|---:|---:|
| G0 | 1.490e-8 | 1.118e-7 | 8.941e-8 / 1.192e-7 |
| G1a | 3.576e-7 | 2.682e-7 | 3.576e-7 / 1.490e-7 |
| G1 | 1.192e-7 | 2.384e-7 | 4.172e-7 / 2.384e-7 |
| G1_no_graph | 0.0 | 1.192e-7 | 3.576e-7 / 4.172e-7 |
| G2a | 1.192e-7 | 1.788e-7 | 3.576e-7 / 3.576e-7 |
| G2b | 2.384e-7 | 2.384e-7 | 3.576e-7 / 2.980e-7 |

  全部 `allclose=True`；最大误差 4.17e-7，远低于容差。合并空窗不改变非空窗 logits。
- 梯度（多邻居 7 流、7 条流均有入边；种子 42；交叉熵取 `argmax` 无关的确定性标签，仅用于梯度检查，不用于训练）：

| 变体 | flow 编码器权重梯度范数 | 图有效路径梯度范数（抽样） | graph_proj 梯度 | 分类头梯度 |
|---|---:|---|---:|---:|
| G0 | — | conv1 `flow→host.lin_src` 1.227；conv1 `flow→service.lin_src` 1.980；conv2 `host→flow.lin_src` 0.897；conv2 `service→flow.lin_src` 1.297 | — | `lin` 1.649 |
| G1a | — | conv1 1.199 / 1.786；conv2 0.905 / 1.346 | 2.208 | 1.882 |
| G1 | 2.5996 | conv1 0.924 / 1.862；conv2 0.665 / 1.273 | 1.391 | 2.223 |
| G1_no_graph | 3.4757 | 图编码器全部梯度 None（未执行） | None | 2.185 |
| G2a | 1.7222 | host_forward.lin_src 1.658；host_forward.lin_dst 0.068；service_forward.lin_src 1.663；conv2 host_reverse.lin_src 1.183；conv2 service_reverse.lin_src 1.140 | 1.382 | 1.784 |
| G2b | 1.3736 | host_forward_src/dst.lin_src 1.101/1.159；service_forward 0.722；conv2 host_reverse_src/dst 0.851/0.887；service_reverse 0.480 | 1.165 | 1.651 |

  结论：G1/G2a/G2b 的流路径与图路径都获得有限非零梯度；G1a 图路径有梯度；G1_no_graph 流路径有梯度而图编码器无梯度；G0 图路径与分类头有梯度。G2 单入边退化观察见 §5.8。

### 5.5 G0 旧权重兼容（strict 加载 + 逐流比较）

- 旧权重文件 `results/activity_clock/activity/temporal_{42,2027,3407}.pt`：每个 42 个张量；新 G0 `load_state_dict(strict=True)` 无缺失/多余键；与旧 `HeteroGAT` 键集合一致；参数量均为 86,821。关键旧键（如 `conv1.convs.<flow___to___host>.lin_src.weight`、`conv2.convs.<host___rev_to___flow>.lin_dst.weight`、`lin.bias`）一致。
- 同设备（CPU）、同精度（float32）、eval 模式、**同一输入张量与同一旧边序**：

| 比较集合 | 权重种子 | 窗口/比较数 | 流数 | 最大绝对误差 | 最大相对误差 | 类别翻转 | allclose（1e-6/1e-5） | 逐位相等 |
|---|---|---|---:|---:|---:|---:|---|---|
| 合成 micro + 多邻居 | 42, 2027, 3407 | 6 | 30 | 0.0 | 0.0 | 0 | 是 | 是 |
| 真实活动图代表窗口（train/val/test 各按流数取 4 个分位，含最大窗） | 42, 2027, 3407 | 36（12 窗×3 种子） | 147,561 | 0.0 | 0.0 | 0 | 是 | 是 |
| 真实测试集全部窗口 | 42 | 106 | 280,401 | 0.0 | 0.0 | 0 | 是 | 是 |

  代表窗口（流数）：train 327 / 937 / 1,627 / 11,205；val 274 / 1,318 / 4,669 / 14,895；test 234 / 825 / 1,688 / 11,188。逐窗明细见 [g0_compat_real_windows.json](g0_compat_real_windows.json)。**无未解决的 G0 兼容性问题**；真实图全部通过新 G0 的严格边校验（反向对称、每流 2 主机边/1 服务边）。
- G1a 可加载旧 G0 `conv1/conv2` 子集（`strict=False`，仅缺新增投影/归一化/分类头）；与加载同一旧权重的 G0 相比，`h_graph` 最大绝对差 0.0（测试用例 `test_g1a_is_hgraph_projection_layer_norm_control`）。

### 5.6 微型推理时间与峰值内存（CPU；非训练性能结论）

- 推理时延（`torch.set_num_threads(1)`，eval，float32，median；micro=3 流，small=256 流/24 主机/5 服务）：

| 变体 | micro 中位 ms（200 次） | small 中位 ms（50 次） |
|---|---:|---:|
| G0 | 0.3958 | 0.7701 |
| G1a | 0.3917 | 0.7621 |
| G1 | 0.3944 | 0.7976 |
| G1_no_graph | 0.0539 | 0.1082 |
| G2a | 0.5610 | 0.9763 |
| G2b | 0.5585 | 0.9827 |

- 峰值内存：每个变体独立子进程；导入后基线约 406–407 MB（PyTorch 库占主导）；在 256 流合成图上做一次 eval 前向 + 一次 train 前向/反向后的 `ru_maxrss` 高水位相对导入基线增量：

| 变体 | 导入后基线 RSS (B) | 模型+eval 后 RSS (B) | 一步 train 后峰值 RSS (B) | 相对导入增量 (B) |
|---|---:|---:|---:|---:|
| G0 | 406,421,504 | 410,124,288 | 415,678,464 | 9,256,960 |
| G1a | 405,913,600 | 409,681,920 | 415,432,704 | 9,519,104 |
| G1 | 406,437,888 | 410,238,976 | 416,104,448 | 9,666,560 |
| G1_no_graph | 406,274,048 | 408,764,416 | 413,057,024 | 6,782,976 |
| G2a | 406,372,352 | 410,255,360 | 416,366,592 | 9,994,240 |
| G2b | 407,109,632 | 411,009,024 | 417,071,104 | 9,961,472 |

  - G2b−G2a：参数 +172,800 B、Adam 状态 +345,600 B（精确）；一步 train 后 RSS 差 +704,512 B；峰值增量差 −32,768 B（RSS 高水位受分配器/进程噪声影响，不能据此判断显存）。**无 CUDA 设备，未测 GPU 显存**。
  - 该内存/时延仅用于首轮资源成本粗估，不是 M4 训练成本或吞吐结论。

### 5.7 空窗、单流、隔离流、空关系与非有限值（测试实测）

| 场景 | 结果 |
|---|---|
| 空窗（0 流/0 主机/0 服务，全部边 `[2,0]`） | 六变体返回 `[0,5]`（VM 为 `[0,4]`）；debug 分支形状 `[0,32]`、`incoming_mask [0]`；`cross_entropy_loss` 返回 `None`；G2 关系输出形状 `[0,128]`/`[0,32]` |
| 单流 A→B 与 A→A | 均返回 `[1,5]`；legacy 主机边 2/2、服务 1/1；G2 源/目的/服务各 1/1；A→A 源与目的边均指向同一主机；图分支非零（G1/G2a/G2b） |
| 隔离流（多邻居图中移除某流全部边，保留主机/服务节点） | G1/G2a/G2b：`incoming_mask[isolated]=False`、`graph_proj[isolated]=0`、`fused=h_flow`，logits 等于 `classifier(LayerNorm(h_flow))`（手算）；其余流仍有非零图分支；G1a 不置零（纯图对照）；G1_no_graph 全零 |
| 空关系：删服务边（保留/移除服务节点）、删主机边（保留/移除主机节点）、全删边、全删节点 | 六变体均返回有限 `[3,5]`；全删边/节点时 G1/G2 图分支范数为 0 并等于流路径手算；G0 在无节点/无边时仍有限（偏置路径）；G1a 有限 |
| 非有限输入（flow/host/service 的 NaN、±Inf） | 六变体均 `ValueError`，消息含节点类型；不修改输入 |
| 非法边：缺反向、只重复反向、双向重复、int32、转置形状、越界、G2 缺角色反向、G2 源/目的计数不等、G2 源角色重复、G2 角色与 legacy 不一致 | 均 `ValueError`；模型不添加反向边、不修改 `x_dict`/`edge_index_dict` |
| 全隔离图 G1 vs G1_no_graph | 同权重下 G1 在全部流无入边时 logits 与 G1_no_graph 一致（`atol=1e-6`） |

### 5.8 G2 关系范数与单入边注意力退化观察

- micro 图（eval、种子 0、随机初始化）每关系输出平均 L2 范数（未求和、按目标节点平均；层 1 宽度 128、层 2 宽度 32；仅作消息尺度诊断，不是训练结果）：

| 关系 | G2a L1 | G2a L2 | G2b L1 | G2b L2 |
|---|---:|---:|---:|---:|
| `flow→to_src_host→host` | 8.463 | 6.343 | 8.463 | 7.575 |
| `flow→to_dst_host→host` | 8.572 | 6.343 | 8.539 | 7.596 |
| `host→rev_to_src_host→flow` | 5.024 | 6.169 | 4.944 | 5.823 |
| `host→rev_to_dst_host→flow` | 5.024 | 6.169 | 5.345 | 5.871 |
| `flow→to_service→service` | 9.177 | 7.803 | 8.359 | 6.938 |
| `service→rev_to_service→flow` | 10.635 | 4.974 | 10.185 | 4.436 |

  同种子 micro 图的分支总 L2：G1 `h_graph` 6.98、`graph_proj` 4.12；G2a `h_graph` 17.84、`graph_proj` 10.08；G2b `h_graph` 13.91、`graph_proj` 7.69。拆分关系后消息尺度明显变化（约 2.5 倍），与指南 §7.2 的预期一致；M4 需记录范数并评估“源/目的消息取平均”的敏感性实验。

- **结构性观察（已用梯度与小图方向测试验证）**：真实窗口中每个流恰有一条源主机边、一条目的主机边、一条服务边；按关系拆分并各自 softmax 后，每个 flow 在每条反向/服务关系下只有 1 条入边，softmax 恒为 1。因此：
  - 第 1 层 `host_reverse`/`service_reverse` 的输出只进入第 2 层 flow 目标的注意力（其目标项在单边 softmax 中为常数），**对 logits 无贡献**，梯度为 0；第 2 层 `host_forward`/`service_forward` 的输出本就不被分类头使用（与旧 G0 第 2 层未使用 host/service 目标输出相同），梯度为 None；
  - G2 有效图路径为：第 1 层 `flow→host/service`（主机/服务目标端有多个流入边，注意力非退化）→ 第 2 层 `host/service→flow` 的消息路径（`lin_src`），再加偏置；`conv1.host_forward.lin_src`、`conv1.host_forward.lin_dst`、`conv1.service_forward.lin_src`、`conv2.host_reverse.lin_src`、`conv2.service_reverse.lin_src`、`graph_proj`、`flow_encoder` 均有非零梯度（实测见 §5.4）。
  - 这不是实现的 bug，而是 §7.2 关系拆分与“每关系单独 softmax”的直接结果；它可能削弱 G2 相对 G1 的表达能力。**M4 应在训练前关注**，并考虑指南提到的“源/目的消息取平均”敏感性实验；本轮不修改设计、不据此做性能判断。
- 另：标准 GATConv 的目标端变换 `lin_dst` 在注意力中只贡献对同一目标所有入边相同的项，softmax 平移不变使其梯度常为 0/近 0（LeakyReLU 符号分区可带来很小梯度）。因此“主机与服务原始输入参与第一层目标端注意力”在实现中成立，但其可训练梯度有限；旧 G0 的 `conv2` host/service 目标输出也无梯度（旧模型固有）。测试因此断言有效消息路径参数梯度，而非 `lin_dst`。这些是 M4 分析应注意的既有性质。

## 6. 未解决/限制与后续

**未解决或需后续确认**

1. **G2 单入边注意力退化与消息尺度变化**（§5.8）：需 M4 用开发集验证 G2a/G2b 是否相对 G1 有稳定收益、是否应改用源/目的消息平均或回到 G1；本轮保留失败/负结果记录机制，不宣称 G2 更优。
2. **GATConv 目标端变换梯度退化**：旧 G0 与新变体都存在；是否影响“原始主机/服务参与目标注意力”的假设需在 M4 通过结构对照（G4 均值聚合/重连）检验，而不是仅凭本接口测试下结论。
3. **旧真实图兼容覆盖范围**：seed 42 覆盖 test 全部 106 窗（280,401 流）；seed 2027/3407 覆盖 12 个代表窗口（147,561 流比较含 3 种子，共 36 次）。未穷尽所有 split×seed；如需完全穷尽可在后续用同一脚本加 `--full-splits train,val,test`（成本低，实测加载/比较很快）。
4. **VM 四分类**：分类头已独立配置并测试（C=4），但 VM 图关系模式、特征宽度与类别映射仍待 M1/M3 确认；未做 VM 训练/评估。
5. **CPU-only 内存**：RSS 为近似高水位；无 GPU 显存测量；参数/Adam 字节为精确值。
6. **graph.py 角色构造信任边界**：模型校验计数/反向/一致性，但不能从边反推原始 IP；角色正确性由 graph.py 的端点数组与端到端测试保证。当前 graph.py 关系名已由所有者确认稳定；预登记快照为对齐前版本（见 §2 说明）。
7. **类别权重/选模**：本轮未训练；M3 需核对旧运行类别权重（旧基线 plain CE）、顺序与 `macro_f1_fixed5` 选模参数后再跑 M4。

**明确未做（按指南/任务边界）**

- 未做 M3 稳定性训练（C0–C5）与 M4 正式比较；未使用任何测试集调参；未改线上服务/VM/网页；未做 Git commit/push。
- G3 仅在开发集显示流/图分支互补错误时启用；G4 保留为正式实验结构对照。两者均未作为首轮候选实现/训练。

**M3/M4 建议下一步**

1. 等 M1/M2 验收与用户授权后，M3 先冻结训练配方：Adam lr=0.005、wd=1e-4、最多 61 轮、耐心 6、plain CE 直接接收 raw logits（空窗跳过）、每图一次优化；空窗按 `cross_entropy_loss` 返回 `None` 跳过。核对旧运行类别权重与选模规则。
2. M4 在同一数据/切分/种子/预算下比较 G0、G1a、G1、G1_no_graph、G2a、G2b（外加无图强基线），记录逐类召回/F1、Macro-F1、最差种子、整类漏检、参数量与推理成本；用本报告参数计数与 G0 兼容性作为起点。
3. 重点监控：G2 退化关系是否真的学习到东西（除死参数外仅 `flow→host` 层 1 目标注意力与层 2 消息路径）；各关系输出范数/消息尺度；G1 无邻居流比例；G1_no_graph 对照的增益；G0 旧权重/接口回放一致性在训练后仍保持。
4. G3 仅在开发集观察到流/图分支互补错误时再立项；G4 按正式实验设计做均值聚合/度保持重连对照，不在首轮预跑。

## 7. 复现与哈希

- 复现（新目录，不覆盖）：`results/p2/arch_20261230_1001/reproduce.sh results/p2/arch_<new_run_id>`；或手动执行 §4 的两条命令并 `manifest.py --run-dir <new>`。
- 关键文件 SHA-256（完整列表见 [manifest.json](manifest.json) 的 `artifacts` 与 `hashes`）：
  - `scripts/p2/models.py`: `b22a6f04ca3b65613a894b30432ac2cf7ecf09ed31b09e155b73e78ef90a0866`
  - `scripts/p2/synthetic_graph.py`: `f87fd1633e4eb14915a2f9cdf9a78b8c152b9d4b5c3e64d3d363c64f8d35f010`
  - `configs/p2/architecture.yaml`: `52fcb74052077a3a16b87e8f54565bb29506ef4d123d593e157c2594a0d3a15a`
  - `tests/p2/test_models.py`: `535fd1f27c89d31b1ea1fbbe5da32e3a3abedeb7352c1a25919cc594ff2b0a38`
  - `scripts/p2/graph.py`（当前）: `94cb28c27728e5904a790b7ef511081983d9a45c3473a903daf2fefde00270c0`
  - `configs/p2/protocol.yaml`: `eab8abcfa0724390e776807cb706d9b2f0190f9ec088da87f75a3fda12eba80c`
  - 指南: `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`
  - 旧测试集权重 `temporal_42.pt`: `ec2074d2fa6d03f80a2084d3aeb1c52478b99238a72e10cc5d25f26049f00a7d`
  - 旧图 `graphs.pt`: `4c507fae5a3f044f21861de763024d151d3b4026fec015fed5dfdc7a6b12a96c`
- 所有实测数值均可从 [summary.json](summary.json)、[parameter_shapes.json](parameter_shapes.json)、[g0_compat_real_windows.json](g0_compat_real_windows.json) 与 [test_output.txt](test_output.txt) 重算/核对；本报告未手工摘录未经工具输出的数值。
