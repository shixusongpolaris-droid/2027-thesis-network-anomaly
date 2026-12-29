# VM 二分类：时序异构图 GAT（victim8 留出，少样本攻击标签）

日期：2026-12-28 首轮约 21:04–21:09（336.7 s）；**扩展 XGBoost-99 / LogReg-99 同条件 baseline 后统一重跑**约 21:27–21:33（349.9 s；CPU 4 线程，含 9 次 GAT + 18 次 MLP + 9 次 XGB + 9 次 LogReg 训练）。  
状态：**已实现并完成 3 seeds × 3 label budgets；本轮扩展 XGBoost-99 / LogReg-99**；新增 `lab/vm_binary_gnn.py`、`results/vm_binary_gnn.json`、`docs/75-vm-binary-gnn.md`（本文）。  
> **2026-12-29 补充稳定性实验（docs/82）**：full budget 扩到 10 个 seed：9/10 完美、仅 seed 2027 崩塌（AUROC 0.5288、窗口 1/0/2/33）；3/5/9/10-seed 集成全部 AUROC 1.0、36 窗 3/0/0/33；全部 120 个 3-seed 组合、210 个 4-seed 组合均通过。单 seed GAT 仍有约 10% 崩塌风险，部署需用多 seed 集成；5%/1% budget 未做 10-seed 压测。

子代理实现时未修改：冻结 AE/VGAE、`lab/vm_multiclass_gnn.py`、CICIDS 六分类、docs 55–74；未碰 VM。README/HANDOVER 由 lead 在集成时更新。

---

## 0. 结论先行

**任务定位（必须明确）**：本实验是**有监督 / 少样本二分类**（Normal vs Attack），**使用 target attack labels**；**不是** normal-only 异常检测，**不是**零样本，也不修改或替代冻结的 AE v2.1 / VGAE。主模型是 2 层 `HeteroConv/GATConv` 时序异构图 GAT；MLP-99 / MLP-76 / XGBoost-99 / LogReg-99 只作为 baseline；AE/VGAE 仍是 normal-only 异常检测主线。

1. **数据切分**：训练与多分类完全相同——c6/c7/c8 + victim2–victim7 共 20 个 labeled prediction 文件、199 个 1-min 窗、58,303 条 flow（13,896 Normal / 44,407 Attack）。测试为 victim8 `normal_ext` + `attack`，共 36 窗、5,825 条 flow（1,785 Normal / 4,040 Attack；3 个攻击窗 = Scan 1,024 + BruteForce 17 + DoS/DDoS 2,999）。victim8 不进入训练、类别权重、scaler 或阈值校准（代码内有断言）。
2. **主结果（3-seed 概率平均，victim8 合并 flow 级）**：

| label budget | 标注 attack flow | AUROC | AP | Recall@victim8-FPR1%（oracle 诊断） | Recall@train-calibrated 1% | victim8 FPR@train threshold | Scan / DoS / Brute recall |
|---|---:|---:|---:|---:|---:|---:|---|
| full | 44,407 / 44,407 | **1.0000** | **1.0000** | **1.0000**（FPR 0.84%） | **1.0000** | 0.0000 | 1.0000 / 1.0000 / 1.0000 |
| 5% | 2,220 / 44,407 | **1.0000** | **1.0000** | **1.0000**（FPR 0.90%） | **1.0000** | 0.0000 | 1.0000 / 1.0000 / 1.0000 |
| 1% | 444 / 44,407 | **1.0000** | **1.0000** | **1.0000**（FPR 0.90%） | **1.0000** | 0.00896（16/1,785） | 1.0000 / 1.0000 / 1.0000 |

   - 1% budget 的 16 个 flow 级 FP **全部是 15:35 DoS 窗内的背景 Normal flow**（292 条中 16 条）；30 个 `normal_ext` 窗 0 FP。该窗本身是攻击窗，因此窗口级仍 0 FP。
   - 分数间隔很大：GAT ensemble 的 victim8 Attack 最低分 full/5%/1% = 0.6667 / 0.9860 / 0.9631，Normal 最高分 = 0.01408 / 0.00101 / 0.01142。
3. **窗口级（attack-priority / any-attack 真值；TP/FP/FN/TN）**：

| budget | 主规则 `window_max`（全部 36 窗） | 主规则（AE/VGAE 共享 5 窗） | OR 规则 `any_flow`（36 窗） | OR 规则（共享 5 窗） | 均值规则（36 窗） |
|---|---|---|---|---|---|
| full | **3/0/0/33** | **3/0/0/2** | **3/0/0/33** | **3/0/0/2** | 2/0/1/33 |
| 5% | **3/0/0/33** | **3/0/0/2** | **3/0/0/33** | **3/0/0/2** | 3/0/0/33 |
| 1% | **3/0/0/33** | **3/0/0/2** | **3/0/0/33** | **3/0/0/2** | 3/0/0/33 |

   全部 36 窗 = 33 个正常窗（30 `normal_ext` + attack capture 内 3 个正常窗）+ 3 个攻击窗。共享 5 窗 = attack capture 15:32–15:36（3 攻击 + 2 正常；AE/VGAE 协议跳过 15:31 warm-up）。
4. **baseline 对比与“天花板”**：同数据 / 同 mask / 同 seed / 同类别权重的 **MLP-99 在三个 budget 也全部 AUROC 1.0000、AP 1.0000、Recall@train-calibrated 1% = 1.0000**；MLP-76 为 AUROC 0.999993–0.999996、AP 0.999997–0.999998、Recall 0.99975（Brute 16/17，三个 budget 都漏 1 条 Brute）。可见差异只在窗口 OR 规则：GAT 三个 budget 都是 0 个 FP 窗，MLP-99 为 1/3/4 个（5% 与 1% 含 `normal_ext` 误报窗）、MLP-76 为 4/4/3 个（均含 `normal_ext` 误报窗）。**flow 级 AUROC/AP 上 GAT 没有优势，任务是近饱和的；GAT 的少量可见优势不足以证明图结构必要。**
5. **必须如实报告的 seed 不稳定**：full budget 下 **seed 2027 失败**（AUROC 0.5288、AP 0.8068、Recall@train 1% = 0.0042；只识别出 Brute，Scan/DoS 几乎全漏；窗口主规则 1/0/2/33）。3-seed ensemble 的 1.0000 依赖 seed 42 与 3407。5% 与 1% 各 seed 均 AUROC 1.0000、主规则 3/0/0/33。9 次 GAT seed 运行中 8 次 perfect、1 次失败；**没有在 victim8 上重训、换 seed 或调参来“修掉”失败 seed**。
6. **与 normal-only AE/VGAE 的关系**：在 AE/VGAE 报告的共享 5 窗上，冻结 AE v2.1 ext 为 3/0/0/2，VGAE 主分数 `struct` 为 3/0/0/2（但 15:31 warm-up 会被 VGAE 3/3 seeds 报警；AE/VGAE 都跳过该窗）。本二分类 GAT 在共享 5 窗上也是 3/0/0/2（三个 budget、两种主窗口规则）；把 15:31 计入时是 **3/0/0/3**（正确 TN）；全部 36 窗为 3/0/0/33。**不是同条件对比**：本模型用了 target attack labels，且评估覆盖 `normal_ext`；AE/VGAE 只用正常数据、不报告 flow 级 AUROC/AP。不能据此说“GAT 优于 AE/VGAE”。
7. **一句话**：时序异构图 GAT 在 VM 二分类上达到 ceiling，且 **1% 攻击标签（444 条）仍保持完美召回**；但 MLP-99、XGBoost-99、LogReg-99 同样 ceiling（LogReg 甚至完美），full budget 的 GAT 还有 1/3 seed 崩塌，因此该结果证明的是“少样本二分类这条线可行且阈值可控”，而不是“GNN 优于 MLP/XGBoost/LogReg”或“可替代 normal-only 异常检测”。

**本轮扩展：XGBoost-99 / LogReg-99 同条件 baseline（详见 §6.4）**

- `xgb_99`（XGBoost 3.1.1，`binary:logistic`，200 rounds，max_depth 6，eta 0.1，subsample 0.8，colsample_bytree 0.8，min_child_weight 1，reg_lambda 1.0，tree_method hist，nthread 4，seed=seed；sample_weight = 同款 sqrt-inverse 二分类权重）：三个 budget 的 ensemble AUROC/AP/Recall@train-cal 1% 都是 **1.0000**；victim8 FPR@train 三个 budget 都是 **0.112%（2/1,785）**；per-type Scan/DoS/Brute 都是 1.0000；主窗口规则 36 窗 full **3/1/0/32**、5% **3/0/0/33**、1% **3/0/0/33**；OR 规则 36 窗三个 budget 都是 **3/2/0/31**（FP 窗 = 15:31 与 `normal_ext` 14:49）。
- `logreg_99`（scikit-learn 1.7.2，L2 LogisticRegression，lbfgs，C=1.0，max_iter=2000，random_state=seed；同款 sample_weight）：三个 budget 的 ensemble AUROC/AP/Recall@train-cal 1% 都是 **1.0000**；victim8 FPR@train full **1.793%（32/1,785：9 `normal_ext` + 23 背景）**、5% **0.840%（15/1,785：12 + 3）**、1% **0.616%（11/1,785：6 + 5）**；per-type 都是 1.0000；主窗口规则 36 窗三个 budget 都是 **3/0/0/33**；OR 规则 36 窗 full **3/7/0/26**、5% **3/6/0/27**、1% **3/6/0/27**。
- **含义**：flow 级四个模型（GAT、MLP-99、XGBoost-99、LogReg-99）全部 AUROC=AP=1.0000、Recall=1.0000；连线性 LogReg 也完美，说明该 99 维 target-normal 标准化特征下任务已近线性可分，**GAT 在 flow 级没有优势**。GAT 仅在窗口级误报数上更低（主规则：full 0 FP vs XGB 1 FP，其余 0；OR 规则：GAT 0 FP vs XGB 2 FP、LogReg 6–7 FP、MLP-99 1–4 FP、MLP-76 3–4 FP）；但 full budget GAT 有 1/3 seed 崩塌，而 XGB/LogReg 三个 seed 的 flow 指标全部 1.0，且 1% budget GAT 的 victim8 FPR（0.896%）高于 XGB（0.112%）。因此 **“GAT 优于 XGBoost/LogReg”不成立**；最多只能说 GAT 在 OR 窗口聚合的 FP 控制上占优，但证据很弱（1 个 target、3 个攻击窗、36 个窗），且被 seed 不稳定削弱。
- **条件差异提醒**：XGB/LogReg 与 MLP 一样训练只用 labeled rows；GAT 额外利用未标注 attack flow 的图结构（transductive）。因此 GAT 的少量窗口 FP 优势也可能来自额外的未标注图信息，而不是“GAT 架构本身更强”。

---

## 1. 任务口径与和其他线的关系

| 项目 | 本实验（docs/75） | 冻结 AE v2.1 / VGAE（docs/68/71） | VM 四分类（docs/73） |
|---|---|---|---|
| 任务 | **有监督/少样本二分类** Normal vs Attack | normal-only 异常检测（只用正常数据） | 有监督四分类 Normal/Scan/DoS/Brute |
| 是否用 attack labels | **是**：full / 5% / 1% 训练攻击 flow | 否 | 是（按类型分层 + 每类 floor 4） |
| 输出 | flow `p_attack`、全局/窗口阈值 | 窗口异常分数 + 阈值 | 4 类 flow 概率 |
| 训练数据 | c6–c8 + victim2–victim7 的 labeled captures | 目标正常窗（+ 可选 CICIDS 纯正常预训练） | 同左训练集 |
| victim8 评估 | 全部 36 窗 / 5,825 flow | attack capture 15:32–15:36 五窗 | 全部 36 窗 / 5,825 flow |
| 定位 | **新增监督/少样本二分类线** | 冻结的异常检测线 | 攻击类型识别线 |

- 与 CICIDS 六分类、旧 VM 级联/零样本结果**不可直接比较**：训练域、评估集、scaler、任务都不同。
- 本实验**没有**用 attack labels 训练 AE/VGAE，也**没有**改冻结 ANOMALY 产物；`normal_only_anomaly_reference` 只是读取既有 JSON 做参考。
- 主模型始终是 temporal heterogeneous GAT；MLP-99 / MLP-76 / XGBoost-99 / LogReg-99 只作为 baseline 出现；最终主模型家族仍是异构图 GAT / VGAE。四个 baseline 与 GAT 使用同一 99 维 X、mask、seeds、类别权重、阈值和 `evaluate_scores()`；XGB/LogReg 与 MLP 只训练 labeled rows，GAT 额外利用未标注 attack flow 的图（transductive）。
- **不是 normal-only anomaly detection**：本实验显式使用 target attack labels；即使 1% budget 只有 444 条 attack flow，也属于 few-shot supervised，而不是 one-class / unsupervised。

---

## 2. 数据与切分

### 2.1 训练集（20 个文件，与多分类相同）

| 来源 | 文件 | 窗 | flow | Normal | Attack |
|---|---|---:|---:|---:|---:|
| c6 | c6 | 6 | 5,130 | 266 | 4,864 |
| c7 | c7 | 7 | 1,425 | 280 | 1,145 |
| c8 | c8 | 5 | 5,446 | 1,219 | 4,227 |
| victim2 | normal + attack | 17 | 1,991 | 846 | 1,145 |
| victim3 | normal + attack | 18 | 7,612 | 3,181 | 4,431 |
| victim4 | normal + normal_ext + attack + attack_ab | 54 | 11,440 | 2,559 | 8,881 |
| victim5 | normal + attack | 17 | 5,392 | 550 | 4,842 |
| victim6 | normal + attack + attack_ext | 23 | 7,269 | 1,280 | 5,989 |
| victim7 | normal + normal_ext + attack + attack_ab | 52 | 12,598 | 3,715 | 8,883 |
| **合计** | **20 个文件** | **199** | **58,303** | **13,896** | **44,407** |

- 与 `lab/vm_multiclass_gnn.py` 的 `TRAIN_FILES` 完全一致；攻击类型原始组成为 Scan 11,876、DoS/DDoS 32,327、BruteForce 204（二分类标签把它们合并为 Attack；**二分类损失不使用类型标签**）。
- 每个 1-min 窗只有一种攻击类型（沿用多分类已核验的结论；训练/测试均未混合）。

### 2.2 测试集（victim8，仅用于评估）

| capture | 窗 | flow | Normal | Scan | DoS/DDoS | BruteForce |
|---|---:|---:|---:|---:|---:|---:|
| `new_machine8_normal_ext` | 30 | 1,493 | 1,493 | 0 | 0 | 0 |
| `new_machine8_attack` | 6 | 4,332 | 292 | 1,024 | 2,999 | 17 |
| **合计** | **36** | **5,825** | **1,785** | **1,024** | **2,999** | **17** |

attack capture 的逐窗构成：

| 窗口 | Normal | Scan | DoS/DDoS | BruteForce | 二分类真值 |
|---|---:|---:|---:|---:|---|
| 15:31 | 46 | 0 | 0 | 0 | Normal（warm-up 窗；本实验计入评估） |
| 15:32 | 42 | 0 | 0 | 0 | Normal |
| 15:33 | 54 | 1,024 | 0 | 0 | Attack（Scan） |
| 15:34 | 54 | 0 | 0 | 17 | Attack（Brute） |
| 15:35 | 42 | 0 | 2,999 | 0 | Attack（DoS） |
| 15:36 | 54 | 0 | 0 | 0 | Normal |

- **victim8 是留出目标，不是严格预注册盲测**：与多分类相同，victim8 的 capture/标签在运行前已存在；本实验没有像 docs/71 那样单独预注册，配置在运行前固定（沿用多分类配置），没有在 victim8 上做超参搜索、early stopping 或阈值选择。
- victim8 的 `y` 只在 `evaluate_scores()` 中用于指标、阈值诊断和误差分析；训练、类别权重、scaler、主阈值均不读取。
- 代码断言：`victim8` 不在训练 raw graph；`normal_ext` 正好 1,493 flow、`attack` 正好 4,332 flow；`normal_ext` 无攻击标签；scaler 只在 `train_raw` 上 fit。

---

## 3. Label budgets 与样本权重

| budget | mask seed | 标注 Normal | 标注 Attack | 其中 Scan | 其中 DoS | 其中 Brute | 总标注 flow | attack 标注比例 | 图中未标注 attack flow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 12345 | 13,896 | 44,407 | 11,876 | 32,327 | 204 | 58,303 / 58,303 | 100% | 0 |
| 5% | 12395 | 13,896 | 2,220 | 621 | 1,594 | 5 | 16,116 / 58,303 | 4.9992% | 42,187 |
| 1% | 12355 | 13,896 | 444 | 123 | 319 | 2 | 14,340 / 58,303 | 0.99984% | 43,963 |

- **规则**：Normal 标签全部可用；Attack 标签在**全部 44,407 条训练 attack flow 上均匀随机**抽取（无按类型分层、无 per-type floor）。这是 lead 任务对二分类线的指定口径，**有别于**多分类的“每个 attack 类分层抽样 + 每类至少 4 条”。
- 因此 5% 只有 5 条 Brute 标签、1% 只有 2 条 Brute 标签；但二分类不要求区分攻击类型，Brute 检测只依赖“是否 Attack”。类型只用于**评估** per-type recall。
- 抽样种子：`12345 + round(frac*1000)`；同一 budget 下 3 个模型 seed 共用同一 mask；5% 与 1% mask 不嵌套；只做了一次抽样，没有估计“标签子集选择”的方差。
- **未标注 attack flow 仍保留在图中**（以及 MLP 输入中），只是不参与 loss。这是 **transductive 半监督**口径；不是“把未标注 flow 删掉”的 inductive 口径。
- **类别权重**：从已标注训练 flow 计数的 binary sqrt-inverse frequency，归一化到均值 1，用于 weighted CrossEntropy：

| budget | Normal 权重 | Attack 权重 |
|---|---:|---:|
| full | 1.2825 | 0.7175 |
| 5% | 0.5711 | 1.4289 |
| 1% | 0.3033 | 1.6967 |

  full 时 Attack 占 76%，所以 Normal 权重更高；5%/1% 时 Attack 标签少，Attack 权重升高。

---

## 4. 图、特征、标准化与模型

### 4.1 每窗异构图（直接复用多分类 / VGAE 约定）

| 节点类型 | 维度 | 特征 |
|---|---:|---|
| `flow` | 99 | 76 个 `MODEL_FEATURES`（CICFlowMeter raw）+ 23 个 causal temporal 列 `TCOLS` |
| `host` | 8 | `out_cnt/N, in_cnt/N, log1p(out_cnt), log1p(in_cnt), n_out_services, n_in_services, is_source, is_sink`；**IP 只用于建边，不作为特征** |
| `service` | 2 | `log1p(dst_port), protocol`；key = `dst_port|protocol` |

- 边：`flow->src_host`、`flow->dst_host`、`flow->service`、`host->host talks_to`；`ToUndirected()` 后共 7 种有向边类型（`host_talks_to` 是对称自关系，没有额外 reverse）。
- 训练 199 张图（其中 163 张为**全正常窗**，用于窗口阈值校准），测试 36 张图；每张图 = 一个 1-min 窗。
- 23 列 temporal 特征沿用 CSV 中已按 CICIDS 训练统计量标准化的值，与 76 维 raw flow 拼接成 99 维后统一做 target-normal z-score（**不再做第二次 log1p**）。这与多分类一致；`vgae_anomaly_proto.py` 的旧 `window_flow_features()` 会再做 log1p 的处理方式不同，旧 VGAE 结果未改。
- “temporal” 指 flow 节点上的 23 维因果历史特征 + 逐窗建图；**没有跨窗 RNN/GRU 隐藏状态**，图在窗口间独立。

### 4.2 标准化（target-normal only，不用 CICIDS scaler）

- flow：训练集中全部 Normal flow（13,896 条）逐维 mean/std；host/service：训练中全部 163 个纯正常窗口的节点统计量。
- victim8 完全不参与 fit；标准化后 `clip(±8)`；常数维保留单位尺度：flow 8 维、host 0 维、service 1 维。
- 明确**不使用** `scaler_6class.npz`（CICIDS 域/含攻击 flow 的 scaler）；旧 CICIDS→VM 零样本/域适应不在本实验范围。
- 因此本结果不能与 CICIDS 六分类 GAT 的绝对数值直接比较。

### 4.3 模型与训练配置

| 模型 | 结构 | 关键配置 |
|---|---|---|
| **GAT temporal hetero（主）** | 2 层 `HeteroConv`（每层对 7 种边类型各一个 `GATConv`，`add_self_loops=False`，dropout 0.2）；第 1 层 4 heads × 32，第 2 层 1 head × 32；ELU + 层间 dropout 0.3；`Linear(32, 2)` 仅对 flow 节点分类 | 143,458 参数；Adam lr=3e-3、wd=1e-4；30 epochs；batch=1 窗；每 epoch 打乱窗口；权重 `sqrt-inverse`；seeds 42/2027/3407 |
| `mlp_99`（**baseline only**） | 99→128→64→2，ReLU + dropout 0.2 | Adam lr=1e-3、wd=1e-4；100 epochs 全批量；同 mask/权重/seed |
| `mlp_76_flow_only`（**baseline only**） | 输入仅 76 维 raw flow（无 temporal、无图），其余同上 | 同上 |
| `xgb_99`（**baseline only**） | XGBoost `binary:logistic`，无图，输入 99 维 X | 200 rounds；max_depth 6、eta 0.1、subsample 0.8、colsample_bytree 0.8、min_child_weight 1、reg_lambda 1.0、tree_method hist、nthread 4、seed=seed；DMatrix 逐样本 `weight = sqrt-inverse 类别权重`；XGBoost 3.1.1；与 `scripts/_train_6class_temporal_xgb.py` 同超参（仅 objective/eval_metric 改二分类） |
| `logreg_99`（**baseline only**） | L2 LogisticRegression，无图，输入 99 维 X | solver lbfgs、C=1.0、max_iter=2000、random_state=seed；`sample_weight = sqrt-inverse 类别权重`；scikit-learn 1.7.2；三个 budget 的 n_iter = 16/24/27（均收敛） |

- GAT/MLP/XGB-99/LogReg-99 均使用**完全相同的 99 维标准化输入**（MLP-76 另去掉 23 维 temporal 和图）、相同 mask / seeds / 类别权重 / 阈值 / `evaluate_scores()`；与多分类的实现/超参一致，**没有在 victim8 上调参**。XGB/LogReg 在训练时只使用 labeled rows（与 MLP 相同）；未标注 attack flow 仅在 GAT 的图消息传递中可用（transductive）。
- GAT 与 MLP 训练轮数不同（30 vs 100）是多分类实验遗留的设定，**没有为二分类调平**；XGB 固定 200 rounds、LogReg 固定 max_iter=2000，均只作 baseline，没有把它们的训练预算调到与 GAT 相同。
- 环境：XGBoost 3.1.1 import 在 macOS 需要 bundled libomp（`.tools/libomp/23.1.8/lib` 在 `DYLD_LIBRARY_PATH`）；脚本在 xgboost import 失败时会自动带该路径 re-exec（JSON `environment.xgboost_libomp` 有记录），可用 `--no-extra` 跳过 XGB/LogReg。
- seeds 42 / 2027 / 3407；主指标用 **3-seed 概率平均**（ensemble；GAT/MLP 为 softmax，XGB/LogReg 为预测概率），同时报告每个 seed 的分布与失败情况。
- 模型与图定义直接从 `lab/vm_multiclass_gnn.py` 导入（`TemporalHeteroGAT`、`FlowMLP`、`TargetNormalScaler`、`build_graphs`、`masks_per_graph`），保证与多分类/VGAE 的图约定不会漂移；二分类只改输出头为 2 类、mask 与损失。

---

## 5. 阈值与评估协议

### 5.1 Flow 级阈值（~1% FPR）

- 主阈值（**deployable**）：对每个 model seed/ensemble，取训练 Normal flow 上的 `p_attack` 降序第 `k` 大，`k = max(1, floor(0.01 × n_train_normal))`；目标训练 Normal **in-sample** FPR ≈ 1%。**完全不使用 victim8**。
- **没有使用独立验证集**（因此没有 validation threshold；训练数据保持与多分类完全一致）。in-sample 阈值可能偏乐观，所以同时报告 victim8 上的实际 FPR。
- 另报告 **test-oracle `Recall@FPR1%`**：在 victim8 Normal flow 上取 1% FPR 阈值后计算的 recall。它只用于**诊断排序质量**，**不是可部署阈值**，没有用于选模型/调参/选 budget。
- 阈值都是 per-budget、per-seed/ensemble 的；**ensemble 的阈值取自 ensemble 在训练 Normal 上的分数**，不是各 seed 阈值的平均。
- `xgb_99` / `logreg_99` 与 GAT/MLP 调用完全相同的 `evaluate_scores()`：flow 阈值同样只从训练 Normal flows 取，窗口阈值同样只从 163 个训练正常窗取；victim8 oracle 阈值只作为诊断。它们的阈值和所有指标在 JSON `models.<budget>.models.<model>.seeds/ensemble` 中逐 seed 给出。

GAT ensemble 的阈值与 victim8 实际 FPR：

| budget | flow train 阈值 | 训练 Normal 实际 FPR | victim8 实际 FPR@train 阈值 | victim8 oracle 阈值 | oracle victim8 FPR |
|---|---:|---:|---:|---:|---:|
| full | 0.02553724 | 0.9787% | **0.0000**（0/1,785） | 0.01407540 | 0.8403%（15/1,785） |
| 5% | 0.00128083 | 0.9355% | **0.0000**（0/1,785） | 0.00100953 | 0.8964%（16/1,785） |
| 1% | 0.00663538 | 0.4102% | **0.00896**（16/1,785） | 0.01141668 | 0.8964%（16/1,785） |

> 1% budget 的 16 个 FP 全在 15:35 DoS 窗的 292 条背景 Normal flow 中；`normal_ext` 1,493 条 0 FP。即 flow 级 FPR 0.90%，但窗口级仍 0 FP（该窗真值为 Attack）。这体现了“flow FPR ≈1%”与“窗口 FPR”不是同一个量。

### 5.2 窗口级聚合与阈值

- **窗口真值 = any-attack / attack-priority**：窗口内只要存在至少一条真实攻击 flow 即为 Attack，否则 Normal。33 个正常窗、3 个攻击窗。
- 三种规则（都在 36 窗、attack capture 6 窗、**AE/VGAE 共享 5 窗**、`normal_ext` 30 窗上分别统计）：

| 规则 | 窗口分数 | 阈值 |
|---|---|---|
| **`window_max_train_calibrated`（主）** | `max` flow `p_attack` | 训练 163 个全正常窗上同一分数的降序第 `k` 大，`k=max(1,floor(0.01×163))=1`，即训练正常窗 max 的 99 分位；训练窗 FPR 0.61%（1/163） |
| `any_flow_above_flow_threshold`（OR 规则） | 任一 flow ≥ flow 级训练阈值即报警（等价于 `max p_attack >= flow 阈值`） | 复用 5.1 的 flow 阈值 |
| `window_mean_train_calibrated` | `mean` flow `p_attack` | 训练 163 个全正常窗上 mean 分数的同一 99 分位规则 |

- 主规则阈值（GAT ensemble）：full `0.333293`、5% `0.000365949`、1% `4.8118e-6`；mean 规则阈值：full `0.333293`、5% `0.000152558`、1% `2.5071e-6`。
- 主规则阈值在 full 时等于 0.333293，与 seed 2027 把某个训练正常窗几乎全判为 Attack（训练 Normal max=0.999879，3-seed 平均后 0.999879/3=0.333293）一致；这同时抬高了 max 和 mean 阈值。**这直接导致 full 时 mean 规则漏掉 Brute 窗**（15:34 的 mean 只有 0.239 < 0.333），而 max 规则仍能靠 0.9985 的 max 抓到。这是阈值校准对坏 seed 敏感的实例，不是 victim8 调参。
- 共享 5 窗指 attack capture 的 **15:32–15:36**，与 AE/VGAE 报告窗口一致；本实验额外评估 30 个 `normal_ext` 窗和 15:31 warm-up 窗。**没有在 victim8 上选规则/选 budget**；三种规则全部报告。

---

## 6. 结果

### 6.1 GAT flow 级主结果（3-seed ensemble，victim8 合并 5,825 flow）

| budget | 标注 attack | AUROC | AP | Recall@victim8-FPR1%（oracle） | oracle FPR | Recall@train-cal 1% | victim8 FPR@train | normal_ext FPR | attack 背景 Normal FPR | Scan / DoS / Brute recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full | 44,407 | 1.0000 | 1.0000 | 1.0000 | 0.8403% | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 / 1.0000 / 1.0000 |
| 5% | 2,220 | 1.0000 | 1.0000 | 1.0000 | 0.8964% | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 / 1.0000 / 1.0000 |
| 1% | 444 | 1.0000 | 1.0000 | 1.0000 | 0.8964% | 1.0000 | 0.00896 | 0.0000 | 0.05479（16/292） | 1.0000 / 1.0000 / 1.0000 |

- oracle 阈值下三个 budget 的 TP/FP/FN/TN（victim8）：full 4040/15/0/1770，5% 4040/16/0/1769，1% 4040/16/0/1769。
- 主阈值（train-calibrated）下：full 4040/0/0/1785，5% 4040/0/0/1785，1% 4040/16/0/1769。
- 1% budget 的 16 个 FP 全部在 15:35 DoS 窗的背景 Normal 中，不是 `normal_ext`；`normal_ext` 三个 budget 都是 0 FP。

### 6.2 GAT 每 seed 结果（含 full budget 的 seed 2027 失败）

| budget | seed | AUROC | AP | Recall@train-cal 1% | victim8 FPR@train | 窗口主规则（36 窗） | 共享 5 窗主规则 |
|---|---:|---:|---:|---:|---:|---|---|
| full | 42 | 1.0000 | 1.0000 | 1.0000 | 0.00896（16 背景 Normal） | 3/0/0/33 | 3/0/0/2 |
| full | **2027** | **0.5288** | **0.8068** | **0.0042** | 0.00840（15 背景 Normal） | **1/0/2/33** | **1/0/2/2** |
| full | 3407 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 3/0/0/2 |
| 5% | 42 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 3/0/0/2 |
| 5% | 2027 | 1.0000 | 1.0000 | 1.0000 | 0.00896（16 背景 Normal） | 3/0/0/33 | 3/0/0/2 |
| 5% | 3407 | 1.0000 | 1.0000 | 1.0000 | 0.00896（16 背景 Normal） | 3/0/0/33 | 3/0/0/2 |
| 1% | 42 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 3/0/0/33 | 3/0/0/2 |
| 1% | 2027 | 1.0000 | 1.0000 | 1.0000 | 0.00896（16 背景 Normal） | 3/0/0/33 | 3/0/0/2 |
| 1% | 3407 | 1.0000 | 1.0000 | 1.0000 | 0.00896（16 背景 Normal） | 3/0/0/33 | 3/0/0/2 |

- **full budget seed 2027 具体发生了什么**：victim8 Attack 平均 `p_attack=0.0042`，Scan/DoS 的 per-type recall 都是 0.0，Scan/DoS 的 `max` 分数都是 0.0；只有 17 条 Brute 被识别（Brute recall 1.0，平均 p≈0.9999）。victim8 Normal 平均 0.000355、max 0.0422；训练 Normal max 达 0.999879。它主要学会了“Normal vs Brute”，几乎把 Scan/DoS 当作 Normal；AUROC 0.5288 接近随机排序。窗口主规则只抓到 15:34 Brute（1/0/2/33）；mean 规则 0/0/3/33。**窗口 OR 规则看起来多抓到 15:35 DoS（2/0/1/33），但这是假象**：15:35 的 2,999 条 DoS flow 分数全为 0，窗内 15 条被判 Attack 的 flow 全是背景 Normal（`n_pred_attack_normal_flows=15`），OR 规则是因为 Normal 误报才把该窗“判对”。这正说明 OR 聚合的窗口 TP 可能来自 flow FP，不能单独作为检测能力证据；主规则 `window_max_train_calibrated` 在该 seed 上正确只报 Brute。
- **ensemble 是 3-seed 概率平均**：两个 perfect seed 的排序 + 一个近零 seed 不会破坏平均分数的排序（单调变换），所以 ensemble AUROC 仍 1.0；但这不能说明 seed 稳定。**必须同时看单 seed**：9 次 GAT seed 中 8 次 AUROC=1.0，1 次（full seed 2027）失败；5%/1% 的 6 次全部 perfect。没有证据表明失败只发生在 full budget 是系统性的；5%/1% 全过、full 反倒 1/3 失败，这是单次初始化/优化的非单调现象，3 个 seed 不足以估计方差。
- **没有因为看到 seed 2027 失败而重训/挑 seed/换超参**：victim8 只用于评估；主指标保持与多分类一致的 3-seed ensemble，单 seed 分布如实报告。
- 3-seed mean ± std（AUROC）：full = **0.8429 ± 0.2221**，5% = 1.0000 ± 0，1% = 1.0000 ± 0；AP：full = 0.9356 ± 0.0911，5%/1% = 1.0000 ± 0；Recall@train-cal 1%：full = 0.6681 ± 0.4694，5%/1% = 1.0 ± 0。这些均值/方差本身也说明 full budget 的 ensemble 1.0000 不代表每个 seed 稳定。

### 6.3 窗口级明细与 36 窗 / 共享 5 窗 / 6 窗

GAT ensemble（主规则 `window_max_train_calibrated`；三个 budget 的窗口决策相同）：

| 子集 | 窗数（正常/攻击） | TP | FP | FN | TN | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 全部 victim8 36 窗 | 33 / 3 | 3 | **0** | **0** | 33 | 30 `normal_ext` + attack capture 6 窗 |
| attack capture 全部 6 窗 | 3 / 3 | 3 | **0** | 0 | 3 | 含 15:31；三个 budget 均 3/0/0/3 |
| AE/VGAE 共享 5 窗 | 2 / 3 | 3 | **0** | 0 | 2 | 15:32–15:36；与冻结 AE/VGAE 口径可比 |
| `normal_ext` 30 窗 | 30 / 0 | — | **0** | — | 30 | 0 误报窗 |

- OR 规则 `any_flow_above_flow_threshold` 在三个 budget 上也是 3/0/0/33（36 窗）、3/0/0/2（共享 5 窗）；GAT 的 flow 级 1% 阈值下没有任何正常窗被 OR 放大成 FP 窗。
- mean 规则：full 为 2/0/1/33（漏 15:34 Brute 窗；共享 5 窗 2/0/1/2），5%/1% 为 3/0/0/33（共享 3/0/0/2）。
- GAT 攻击窗逐窗（ensemble，各 budget 的 `max` / `mean`，以及决策）：

| 窗口 | 真值 | full max / mean | 5% max / mean | 1% max / mean | 决策（主规则 / OR / mean） |
|---|---|---|---:|---:|---|
| 15:33 | Scan（1,024） | 0.6667 / 0.6333 | 1.0000 / 0.9499 | 1.0000 / 0.9499 | TP / TP / TP（full mean 规则 TP） |
| 15:34 | Brute（17） | 0.9985 / 0.2391 | 0.9860 / 0.2361 | 0.9915 / 0.2374 | TP / TP / **full 时 mean 规则 FN** |
| 15:35 | DoS（2,999） | 0.6667 / 0.6575 | 1.0000 / 0.9862 | 0.99996 / 0.9862 | TP / TP / TP（1% 时 16 条背景 Normal 被 flow 阈值判 Attack，但窗仍 TP） |

- 正常窗全部 `max` 低于主阈值；`normal_ext` 30 窗在所有 budget、所有规则下 0 FP。
- 窗口级统计只有 3 个攻击窗、33 个正常窗，分辨率很粗：1 个 FP 窗就是约 3% 的窗口 FPR；3/0/0/33 不应单独作为强泛化证据。

### 6.4 同条件 baseline 对比：MLP-99 / MLP-76 / XGBoost-99 / LogReg-99（只作 baseline）

四个 baseline 与主模型 GAT 使用相同的 99 维 target-normal 标准化 X（MLP-76 仅 76 维）、相同的 binary attack-label mask（Normal 全标 + Attack full/5%/1%）、相同 seeds 42/2027/3407、相同 sqrt-inverse 类别权重（逐样本 `sample_weight`）和相同的 `evaluate_scores()` / 阈值 / 窗口规则。XGB/LogReg 训练只用 labeled rows（与 MLP 相同）；GAT 额外利用未标注 attack flow 的图结构（transductive）。没有在 victim8 上调任何超参或阈值。

**Flow 级（3-seed ensemble；victim8 合并 5,825 flow）**：

| budget | 模型 | AUROC | AP | Recall@train-cal 1% | victim8 FPR@train | victim8 oracle FPR | Scan / DoS / Brute recall |
|---|---|---:|---:|---:|---:|---:|---|
| full | **GAT（主）** | **1.0000** | **1.0000** | **1.0000** | 0.0000 | 0.8403% | 1.0000 / 1.0000 / 1.0000 |
| full | MLP-99 | 1.0000 | 1.0000 | 1.0000 | 0.002241 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |
| full | MLP-76 | 0.999996 | 0.999998 | 0.999752 | 0.003922 | 0.9524% | 1.0000 / 1.0000 / **0.9412** |
| full | **XGBoost-99** | **1.0000** | **1.0000** | **1.0000** | 0.001120 | 0.8403% | 1.0000 / 1.0000 / 1.0000 |
| full | **LogReg-99** | **1.0000** | **1.0000** | **1.0000** | 0.017927 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |
| 5% | **GAT（主）** | **1.0000** | **1.0000** | **1.0000** | 0.0000 | 0.8964% | 1.0000 / 1.0000 / 1.0000 |
| 5% | MLP-99 | 1.0000 | 1.0000 | 1.0000 | 0.005042 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |
| 5% | MLP-76 | 0.999996 | 0.999998 | 0.999752 | 0.003922 | 0.9524% | 1.0000 / 1.0000 / **0.9412** |
| 5% | **XGBoost-99** | **1.0000** | **1.0000** | **1.0000** | 0.001120 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |
| 5% | **LogReg-99** | **1.0000** | **1.0000** | **1.0000** | 0.008403 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |
| 1% | **GAT（主）** | **1.0000** | **1.0000** | **1.0000** | 0.008964 | 0.8964% | 1.0000 / 1.0000 / 1.0000 |
| 1% | MLP-99 | 1.0000 | 1.0000 | 1.0000 | 0.008964 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |
| 1% | MLP-76 | 0.999993 | 0.999997 | 0.999752 | 0.003361 | 0.9524% | 1.0000 / 1.0000 / **0.9412** |
| 1% | **XGBoost-99** | **1.0000** | **1.0000** | **1.0000** | 0.001120 | 0.8964% | 1.0000 / 1.0000 / 1.0000 |
| 1% | **LogReg-99** | **1.0000** | **1.0000** | **1.0000** | 0.006162 | 0.9524% | 1.0000 / 1.0000 / 1.0000 |

**窗口级（36 窗 / 共享 5 窗；主规则 vs OR 规则；TP/FP/FN/TN）**：

| budget | 模型 | 主规则 36 窗 | OR 规则 36 窗 | 主规则共享 5 窗 | OR 规则共享 5 窗 |
|---|---|---|---|---|---|
| full | **GAT** | **3/0/0/33** | **3/0/0/33** | 3/0/0/2 | **3/0/0/2** |
| full | MLP-99 | 3/0/0/33 | 3/1/0/32 | 3/0/0/2 | 3/1/0/1 |
| full | MLP-76 | 3/0/0/33 | 3/4/0/29 | 3/0/0/2 | 3/1/0/1 |
| full | **XGBoost-99** | **3/1/0/32** | 3/2/0/31 | 3/0/0/2 | 3/0/0/2 |
| full | **LogReg-99** | **3/0/0/33** | 3/7/0/26 | 3/0/0/2 | 3/2/0/0 |
| 5% | **GAT** | **3/0/0/33** | **3/0/0/33** | 3/0/0/2 | **3/0/0/2** |
| 5% | MLP-99 | 3/0/0/33 | 3/3/0/30 | 3/0/0/2 | 3/1/0/1 |
| 5% | MLP-76 | 3/0/0/33 | 3/4/0/29 | 3/0/0/2 | 3/1/0/1 |
| 5% | **XGBoost-99** | **3/0/0/33** | 3/2/0/31 | 3/0/0/2 | 3/0/0/2 |
| 5% | **LogReg-99** | **3/0/0/33** | 3/6/0/27 | 3/0/0/2 | 3/1/0/1 |
| 1% | **GAT** | **3/0/0/33** | **3/0/0/33** | 3/0/0/2 | **3/0/0/2** |
| 1% | MLP-99 | 3/0/0/33 | 3/4/0/29 | 3/0/0/2 | 3/1/0/1 |
| 1% | MLP-76 | 3/0/0/33 | 3/3/0/30 | 3/0/0/2 | 3/1/0/1 |
| 1% | **XGBoost-99** | **3/0/0/33** | 3/2/0/31 | 3/0/0/2 | 3/0/0/2 |
| 1% | **LogReg-99** | **3/0/0/33** | 3/6/0/27 | 3/0/0/2 | 3/2/0/0 |

**新 baseline 的逐 seed 稳定性**（列表顺序 = seeds 42/2027/3407；GAT 逐 seed 见 §6.2）：

| budget | 模型 | seed AUROC | seed AP | seed Recall@train-cal 1% | seed victim8 FPR@train | seed 主规则 36 窗 | seed OR 36 窗 FP 窗数 |
|---|---|---|---|---|---|---|---|
| full | XGBoost-99 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 0.112% / 0.112% / 0.112% | 3/2/0/31；3/1/0/32；3/0/0/33 | 2 / 2 / 2 |
| full | LogReg-99 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1.793% / 1.793% / 1.793% | 3/0/0/33 ×3 | 7 / 7 / 7 |
| 5% | XGBoost-99 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 0.112% / 0.112% / 0.112% | 3/0/0/33 ×3 | 2 / 2 / 2 |
| 5% | LogReg-99 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 0.840% / 0.840% / 0.840% | 3/0/0/33 ×3 | 6 / 6 / 6 |
| 1% | XGBoost-99 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 0.112% / 0.224% / 0.112% | 3/0/0/33 ×3 | 2 / 2 / 2 |
| 1% | LogReg-99 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 0.616% / 0.616% / 0.616% | 3/0/0/33 ×3 | 6 / 6 / 6 |

- **seed 稳定性**：XGBoost-99 三个 budget 的 9 次 seed flow AUROC/AP/Recall 全部 1.0000；victim8 FPR 在 full/5% 全部 0.112%（2/1,785），1% 的 seed2027 为 0.224%（4/1,785）、另两个 seed 0.112%；full 的主规则 FP 窗数逐 seed 为 2/1/0，ensemble 为 1。LogReg-99 三个 budget 的 9 次 seed 结果**完全相同**（确定性凸优化；n_iter=16/24/27，均收敛），无 seed 方差。两者都没有任何 flow 级崩塌；相比之下 GAT full seed 2027 崩塌（AUROC 0.5288、Recall 0.0042），MLP-99/MLP-76 也没有 flow 级崩塌。**full budget 的 seed 2027 失败是 GAT 该次运行特有的优化不稳定，不是任务本身不可学。**
- **OR 规则误报窗来源**：XGBoost-99 三个 budget 都是 15:31 与 `normal_ext` 14:49（2 个 FP 窗；full 的主规则 FP 窗也是 14:49）；LogReg-99 full 为 15:31、15:32、15:36、`normal_ext` 14:49/14:50/14:51/15:18（7 个），5% 为 15:31、15:36、`normal_ext` 14:49/14:50/15:13/15:18（6 个），1% 为 15:31、15:32、15:36、`normal_ext` 14:49/14:50/14:51（6 个）；MLP-99 full = 15:36，5% = 15:31、15:36、`normal_ext` 14:49，1% = 15:36、`normal_ext` 14:51/14:52/14:54；MLP-76 full/5% = 15:31、15:36、`normal_ext` 14:49/15:15，1% = 15:36、`normal_ext` 15:15/15:18。GAT 在相同 OR 规则下三个 budget 均 0 个 FP 窗，共享 5 窗也都是 0 FP。
- **victim8 FPR@train 1% 阈值对比**：GAT 0.00% / 0.00% / 0.896%；MLP-99 0.224% / 0.504% / 0.896%；MLP-76 0.392% / 0.392% / 0.336%；XGBoost-99 0.112% / 0.112% / 0.112%；LogReg-99 1.793% / 0.840% / 0.616%。**GAT 在 full/5% 为 0（低于 XGB 的 0.112%），但 1% budget 的 victim8 FPR 高于 XGB（0.896% vs 0.112%）**；LogReg full 的 1.793% 超过 1% 目标（阈值是 in-sample 校准，不能保证 victim8 正好 1%）。GAT 在 1% 的 16 个 FP 全落在 15:35 DoS 攻击窗内，所以没产生新 FP 窗；XGB 的 2 个 FP 落在 15:31 与 `normal_ext` 14:49 两个正常窗，因此产生 2 个 OR FP 窗——**窗口 FP 数不仅取决于 flow FPR 大小，还取决于 FP 落在哪个窗**。
- **GAT 是否仍优于 XGBoost / LogReg？** **Flow 级：不优于**——GAT、MLP-99、XGBoost-99、LogReg-99 的 AUROC/AP/Recall 全部 1.0000，连线性 LogReg 都完美，说明 99 维 target-normal 标准化特征下任务已近线性可分；GAT 没有可测的 flow 级优势。**窗口级：只有很弱的 FP 优势**——主规则下 GAT 为 0 FP，XGB full 为 1 FP、其余模型/预算 0 FP；OR 规则下 GAT 为 0 FP，XGB 为 2 FP，LogReg 为 6–7 FP，MLP-99 为 1–4 FP，MLP-76 为 3–4 FP。但该优势只有 1 个 target、3 个攻击窗、36 个正常/攻击窗，且 GAT full budget 有 1/3 seed 崩塌、1% budget FPR 高于 XGB，因此**不能据此宣称 GAT 优于 XGBoost/LogReg/MLP**；最多只能说 GAT 在窗口 OR 聚合下 FP 窗数最少，而这可能来自其额外的未标注图信息（transductive）或架构，现有实验无法区分。
- baseline 只作 baseline，没有把 MLP/XGBoost/LogReg 作为最终主模型；最终主模型仍是 temporal heterogeneous GAT。

### 6.5 GAT ensemble 阈值敏感性（训练 Normal 上目标 FPR 扫描）

| budget | 目标 train FPR | 阈值 | victim8 实际 FPR | victim8 Recall | Scan / DoS / Brute recall |
|---|---:|---:|---:|---:|---|
| full | 0.5% | 0.263277 | 0.0000 | 1.0000 | 1 / 1 / 1 |
| full | 1% | 0.025537 | 0.0000 | 1.0000 | 1 / 1 / 1 |
| full | 2% | 0.000595 | 0.0084 | 1.0000 | 1 / 1 / 1 |
| full | 5% | 2.81e-5 | 0.0196 | 1.0000 | 1 / 1 / 1 |
| 5% | 0.5% | 0.161070 | 0.0000 | 1.0000 | 1 / 1 / 1 |
| 5% | 1% | 0.001281 | 0.0000 | 1.0000 | 1 / 1 / 1 |
| 5% | 2% | 0.000366 | 0.0090 | 1.0000 | 1 / 1 / 1 |
| 5% | 5% | 1.56e-6 | 0.0090 | 1.0000 | 1 / 1 / 1 |
| 1% | 0.5% | 0.006635 | 0.0090 | 1.0000 | 1 / 1 / 1 |
| 1% | 1% | 0.006635 | 0.0090 | 1.0000 | 1 / 1 / 1 |
| 1% | 2% | 0.005379 | 0.0090 | 1.0000 | 1 / 1 / 1 |
| 1% | 5% | 1.11e-5 | 0.0174 | 1.0000 | 1 / 1 / 1 |

- 所有 budget、所有阈值目标下 victim8 Recall 都保持 1.0；1% budget 在 0.5%–2% 目标时 victim8 FPR 都是 0.90%（16 条背景 Normal 同分并列），5% 目标时升到 1.74%。说明排序本身很稳，阈值主要影响 FP 数量；但不要用这些敏感性结果在 victim8 上反选阈值。
- 注意 1% budget 的 0.5% 与 1% 阈值相同（均为 0.00663538），是因为 k=69 与 k=138 落在同一分档；不是错误，也不影响结论。
- XGBoost-99 / LogReg-99 与 GAT 使用同一阈值流程；本轮未对它们单独重复本敏感性表，其阈值与各操作点见 JSON（`models.<budget>.models.xgb_99/logreg_99.ensemble.threshold_sensitivity_flow`）。

### 6.6 与 normal-only AE v2.1 / VGAE 的对照（只读引用）

| 方法 | 是否需要 attack 标签 | 训练/校准 | 评估窗口 | TP/FP/FN/TN |
|---|---|---|---|---|
| 冻结 AE v2.1 ext（`results/ae_v21_ext_eval.json`） | 否（normal-only） | 仅正常数据 | 15:32–15:36（5 窗） | **3/0/0/2** |
| 冻结 VGAE 主分数 `struct`（`results/vgae_anomaly_ext.json`） | 否（normal-only） | 目标正常窗 20 train / 10 cal | 15:32–15:36（5 窗） | **3/0/0/2** |
| VGAE 若把 15:31 warm-up 计入 | 否 | 同上 | 15:31–15:36（6 窗） | 3/1/0/2（15:31 被 3/3 seeds 报警；协议本身跳过） |
| **本二分类 GAT（full/5%/1%）** | **是** | 全部训练 captures 的正常 + attack 标签子集 | **共享 5 窗** | **3/0/0/2**（三个 budget、两种主窗口规则） |
| **本二分类 GAT（full/5%/1%）** | **是** | 同上 | attack capture 6 窗（含 15:31） | **3/0/0/3** |
| **本二分类 GAT（full/5%/1%）** | **是** | 同上 | 全部 36 窗 | **3/0/0/33**（含 30 `normal_ext` 正常窗） |

- AE/VGAE 的 2 个 TN 只来自 attack capture 的 15:32 与 15:36；它们的 30 个 `normal_ext` 窗用于训练/校准，**没有**作为 TN 报告。本实验把 30 个 `normal_ext` 窗也作为独立正常窗评估（0 FP）。
- 可比性限制：① 本模型用了 victim8 的 attack labels（虽然是留出目标，训练只用其他 capture 的标签），AE/VGAE 完全不用 attack labels；② 本模型评估全部 36 窗，AE/VGAE 评估 5 窗；③ VGAE 的 `struct` 是 dev 上事后选定、victim8 冻结的分数（其 `full`、`feat`、`KL` 消融并非全部通过）；④ AE/VGAE 不报告 flow 级 AUROC/AP，因此无法在 flow 级做数值对比。
- 结论仅限：**在共享 5 窗上，本监督二分类与冻结 normal-only 线都达到 3/0/0/2；本模型在 36 窗上无窗口 FP，并把 15:31 正确判为 Normal。** 不能说“本模型优于 AE/VGAE”，也不能用本结果替代异常检测门控；两条线是互补关系，不是替代关系。

---

## 7. 失败、局限与诚实讨论

1. **任务性质**：本实验是有监督/少样本二分类，**用了 target attack labels**；不是 normal-only 异常检测，不是零样本，不是未知攻击检测。1% budget 仍有 444 条 attack 标签（含 2 条 Brute），与 AE/VGAE 的无攻击标签设定不同。不能把本结果当成“无监督异常检测成功”。
2. **天花板效应（加入 XGB/LogReg 后更强）**：MLP-99、XGBoost-99、LogReg-99 在三个 budget 的 AUROC/AP/Recall 全部 1.0000；MLP-76 AUROC≈0.99999、AP≈0.999998、只漏 1 条 Brute。GAT 在 flow 级没有可测优势；可见差异只剩窗口 FP 窗数（主规则/OR 规则）和 1% budget 的 victim8 FPR（XGB 更低）。多分类的 MLP-99 也有 0.9998 Macro-F1；现在连线性 LogReg 都在二分类三个 budget 上完美，说明该 VM 数据/特征下任务已近线性可分。**本实验不足以证明图结构或 GAT 必要，也不能说 GAT 优于 XGBoost/LogReg/MLP。**
3. **Seed 不稳定（最重要）**：full budget 的 GAT seed 2027 崩塌（AUROC 0.5288、Recall 0.0042、只识别 Brute）；3-seed ensemble 的 1.0 掩盖了它。GAT 5%/1% 的 6 次 seed 全部 perfect；只跑了 3 个 seed，不能估计真实失败率；这个非单调现象（full 反而失败）提示训练稳定性对初始化/优化路径敏感。**对照**：XGBoost-99 三个 budget 的 9 次 seed flow AUROC/AP/Recall 全部 1.0（victim8 FPR 仅 1% budget seed2027 从 0.112% 变为 0.224%），LogReg-99 的 9 次 seed 结果完全相同，MLP-99/MLP-76 也没有 flow 级崩塌；因此 full budget 的 seed 2027 失败是 GAT 该次运行特有的优化不稳定，不是任务本身不可学。没有在 victim8 上重训/换 seed/调参来修复，这是正确的评测纪律，但也意味着“GAT 在 full budget 稳定”的说法不成立。
4. **阈值校准是 in-sample、没有独立验证集**：主 flow/窗口阈值在训练 Normal 上选取，目标 1% FPR，但训练 Normal 只有 13,896 flow / 163 正常窗；1% 窗口目标退化为“取训练正常窗最大值”，对离群窗极敏感（full 时被 seed 2027 的 outlier 抬到 0.333）。victim8 实际 FPR：GAT full 0、5% 0、1% 0.896%；XGBoost-99 0.112%/0.112%/0.112%；LogReg-99 1.793%/0.840%/0.616%；MLP-99 0.224%/0.504%/0.896%。**LogReg full 的 1.793% 超过 1% 目标，说明 in-sample 训练阈值不保证 victim8 正好 1%**；GAT/XGB 低于 1% 也只是观测结果，不是验证集保证。下一步应使用独立正常验证窗/更稳健分位数（而非 max）或更多正常窗；不能用 victim8 调阈值。
5. **窗口级证据薄弱且 OR 聚合有假阳性/假 TP 风险**：只有 3 个攻击窗、33 个正常窗；1 个 FP 窗 ≈ 3% 窗口 FPR；`window_max` 规则很保守，所有模型/大多 budget 在 36 窗都是 3/0/0/33，区分度低（例外：XGB full 为 3/1/0/32）；OR 规则更敏感但会把 flow FP 放大为窗 FP：XGB 只有 2 个 flow FP（0.112%）却落在 15:31 与 `normal_ext` 14:49，产生 2 个 OR FP 窗；LogReg full 32 个 flow FP 产生 7 个 OR FP 窗（共享 5 窗 3/2/0/0）；MLP 的误报窗见 §6.4。GAT 在 1% 时 16 条 DoS 背景 Normal FP 未产生新 FP 窗，只因为它们在攻击窗内。mean 规则在 full 时漏 Brute。**更严重的是 OR 规则可能“靠背景 Normal 的误报”把攻击窗判对**：full seed 2027 的 15:35 DoS 窗即如此（2,999 条 DoS 全是 0 分，15 条背景 Normal 触发 OR）。因此窗口 TP 必须结合 flow 级 per-type recall 与 npred 组成解读；三种规则全部报告，避免只挑有利口径。
6. **数据/域局限**：所有数据来自同一实验室、同一天（2026-12-28）、同一套攻击脚本/正常背景；victim8 只是新 victim 主机/IP。没有跨天、跨网络拓扑、跨工具、未知攻击类型；二分类合并了 Scan/DoS/Brute，类型只在评估使用。CICIDS→VM 域差不在本实验范围。
7. **1% 时 Brute 只有 2 条标签、5% 只有 5 条标签**：二分类不要求识别攻击类型，但仍影响可解释性；没有 per-type floor（与多分类不同），也没有做“如果 4 条 Brute 标签会怎样”的敏感性实验。标签子集只采样一次，未估计 mask 抽样方差，5%/1% 不嵌套。
8. **Transductive 口径**：未标注 attack flow 仍在图中参与消息传递，属于半监督/直推式；不是“未标注 flow 从图和输入中完全移除”的归纳式设置。1% 时图中有 43,963 条未标注 attack flow；结果不能直接外推到“没有未标注攻击流量的部署环境”。
9. **模型/训练局限**：GAT 超参直接沿用多分类（30 epochs、hidden 32、heads 4、lr 3e-3、dropout 0.3），没有为二分类扫描；没有 early stopping、没有概率校准/ECE、没有 unknown 拒识、没有 focal loss/重采样；GAT 与 MLP 的训练预算不同（30 vs 100 epochs）；XGBoost 固定 200 rounds、LogReg 固定 max_iter=2000（实际 n_iter 16/24/27），均只作 baseline。XGB/LogReg 超参沿用项目既有 temporal XGBoost / 常规 LogReg 设定，未在 victim8 上调；3 seeds 太少。
10. **“temporal” 口径**：23 维 causal history 特征 + 逐分钟图；没有跨窗 RNN/Transformer/动态图，不能称为序列图模型；图在窗口间独立。
11. **与 AE/VGAE 对比不是头对头**：见 §6.6；AE/VGAE 未报告 flow 级 AUROC/AP，窗口数只有 5；VGAE `struct` 事后选择；本实验评估 36 窗且用了 attack 标签。不能据此宣称 GAT 优于 AE/VGAE，也不能替换冻结异常检测线。
12. **无预注册**：victim8 capture 在运行前已存在；配置运行前固定但没有像 docs/71 那样的独立预注册文档；因此“盲测”严格性弱于 VGAE 的 victim8 流程。所有结果应视为留出目标评估。
13. **监督条件差异**：XGBoost-99 / LogReg-99 / MLP 训练只用 labeled rows（Normal 全标 + Attack full/5%/1%）；GAT 虽然 loss 也只在 labeled nodes 上，但未标注 attack flow 仍参与图消息传递（transductive），1% 时有 43,963 条。因此 GAT 的少量窗口 FP 优势可能与额外未标注图信息有关，不能全部归因于 “GAT 架构”。XGB/LogReg 与 GAT 的输入特征维度相同，但信息集并不完全相同；这一点在把 GAT 与线性/树模型比较时必须声明。
14. **与既有结果的一致性验证**：本轮统一重跑后，现有 GAT/MLP 的 `models.<budget>.models.*`（除 wall-clock `train_seconds` / `train_seconds_per_seed`）与 `victim8_headline` 相对 commit `28ce4b4` 的 JSON **逐字段完全一致**；`config`、`data`、`normal_only_anomaly_reference` 也一致。新增仅有 `xgb_99` / `logreg_99`、`environment.xgboost` / `environment.scikit_learn` / `environment.xgboost_libomp`、`task_framing.baselines_only` 与 `summary_notes`。victim8 未参与任何训练/调参/阈值选择。

---

## 8. 复现

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
DYLD_LIBRARY_PATH="$PWD/.tools/libomp/23.1.8/lib" .venv/bin/python lab/vm_binary_gnn.py \
  --epochs 30 --seeds 42 2027 3407 --budgets full 5% 1% \
  --out results/vm_binary_gnn.json
```

- 环境：Python 3.12.16，PyTorch 2.15.0，PyTorch Geometric 2.8.1，NumPy 2.3.5，pandas 3.0.1，XGBoost 3.1.1，scikit-learn 1.7.2，macOS arm64，CPU 4 线程。
- XGBoost 3.1.1 在 macOS 需要 bundled libomp：上面命令显式设置 `DYLD_LIBRARY_PATH`；若省略，脚本在 xgboost import 失败时会自动带 `.tools/libomp/23.1.8/lib` re-exec（`environment.xgboost_libomp` 记录）。`--no-extra` 可跳过 XGB/LogReg baseline。
- 总耗时 349.9 s（9 次 GAT 训练每次约 33.8–36.3 s；18 次 MLP 约 0.8–3.2 s/次；9 次 XGB 约 0.1 s/次；9 次 LogReg <0.1 s/次；含加载/建图/评估）。
- 冒烟：`DYLD_LIBRARY_PATH="$PWD/.tools/libomp/23.1.8/lib" .venv/bin/python lab/vm_binary_gnn.py --epochs 2 --seeds 42 --budgets full --no-mlp --no-extra --out /tmp/vm_binary_smoke.json`（GAT only，约 3.5 s）；不传 `--no-extra` 时冒烟也会跑 XGB/LogReg。
- 结果 JSON：`results/vm_binary_gnn.json`（约 3.0 MB）包含：
  - `task_framing`：明确 supervised/few-shot binary、使用 attack labels、不是 normal-only、baselines_only = MLP-99/MLP-76/XGBoost-99/LogReg-99；
  - `config`、`data`（训练/测试逐文件计数、binary counts、scaler、graphs）、`normal_only_anomaly_reference`；
  - `models.<budget>.labeled_counts` / `labeled_by_attack_type` / `unlabeled_attack_flows_in_graph`；
  - 每个模型（`gat_temporal_hetero`、`mlp_99`、`mlp_76_flow_only`、`xgb_99`、`logreg_99`）的 `seeds`（逐 seed 的阈值、flow/window 指标、score stats、class weights；LogReg 还有 `n_iter`）、`seed_summary`、`ensemble`；
  - `ensemble.flow_level`（ranking、train-calibrated 操作点、victim8 oracle 操作点、0.5 操作点、分片 FPR、per-type recall）、`window_level`（rows + 4 个子集 × 3 规则计数/FP 窗/FN 窗）、`threshold_sensitivity_flow`；
  - `victim8_headline.<budget>`：GAT/MLP/XGBoost/LogReg 的 main 汇总；
  - `summary_notes`。
- 运行前校验/断言：victim8 不在训练 capture；`normal_ext` 1,493 flow、`attack` 4,332 flow；`normal_ext` 无攻击标签；scaler 只用训练数据；阈值只从训练 Normal / 训练正常窗计算；oracle 阈值只在评估函数中作为诊断计算，不参与训练/模型选择。
- 对比验证：本轮新 JSON 中现有 GAT/MLP 的 `models`（除 `train_seconds`/`train_seconds_per_seed`）与 `victim8_headline` 和 commit `28ce4b4` 的 JSON 逐字段一致；`config`/`data`/`normal_only_anomaly_reference` 一致。

---

## 9. 文件

| 文件 | 说明 |
|---|---|
| `lab/vm_binary_gnn.py` | 二分类数据加载、binary mask、类权重、复用多分类图/模型 primitives、GAT/MLP/XGBoost-99/LogReg-99 训练、阈值校准、victim8 flow/window 评估、AE/VGAE 只读参考、JSON 输出 |
| `results/vm_binary_gnn.json` | 全部指标、逐 seed 结果、阈值、窗口明细、阈值敏感性、AE/VGAE 对照、XGBoost/LogReg baseline |
| `docs/75-vm-binary-gnn.md` | 本文 |

子代理实现时未修改：冻结 AE、VGAE、`lab/vm_multiclass_gnn.py`、CICIDS 六分类、docs 55–74、VM。README/HANDOVER 由 lead 在集成时更新。
