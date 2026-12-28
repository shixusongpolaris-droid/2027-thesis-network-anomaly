# 路线 1 续：正常流量异构图 VGAE 原型（结构重构可用，等权特征/KL 不行）

日期：2026-12-28 14:18–14:27（约 9 分钟墙钟；实现 + 3 seeds × 2 victims 共约 68 秒 CPU）  
状态：**原型 / 事后消融结论，不是预注册的最终方法**；不改冻结 AE v2.1，不改 docs/55–67。

## 0. 一句话结论

在 victim4 / victim7 上，按与冻结 AE v2.1 相同的窗口协议（前 7 正常窗训练、后 4 正常窗校准、攻击文件首窗 warm-up 跳过、3 seeds），

- **异构图结构重构图级分数（structure-only）**：victim4 **3/0/0/2**、victim7 **3/0/0/1**，3/3 seeds 全部一致，**不依赖 n 规则**，与冻结 AE v2.1 持平；
- 预先声明的**等权 feature+structure+KL** 图级分数：victim4 **2/0/1/2**、victim7 **2/0/1/1**，**漏 Brute 17 条 flow**；
- feature-only、KL-only、graph embedding one-class 都漏 Brute；Brute 能被结构分数抓到，主要来自**新增源主机节点**（攻击者 IP 作为新的 source host 出现）造成的 `flow_from_host` 重构误差，而不是 flow 特征重构；
- warm-up 首窗结构分数也会报警（victim4 3/3 seeds，victim7 2/3 seeds），**warm-up 跳过仍然必需**，没有解决 docs/64 §2.2 的问题。

> 重要限定：本实验只有 2 个目标、9 个被计入的评估窗口（6 攻击 + 3 正常）和 4 个校准窗；从多个消融里事后选中 structure-only，存在选择偏差。下面的数字只能说明“结构重构这条线在这两个目标上可行”，不能直接宣称替代 AE v2.1。

## 1. 数据与评估协议

数据：`datasets/experiments/vm_lab/new_machine{4,7}_{normal,attack}_predictions.csv`，与 docs/64/67 一致。

- 每条 flow：99 维 = 76 个 CICFlowMeter 特征（`MODEL_FEATURES`）+ 23 个因果历史时序特征（`ss/ds/sd/sh`，对 count/windows/extra_sum/streak 做 `log1p`）；
- 每窗口一张异构图；窗口内 `y`（0 Normal / 1 Scan / 2 DoS/DDDoS / 3 BruteForce）**只在评估时使用**，训练、标准化、阈值都不使用；
- 正常文件：11 窗 → 前 7 窗训练（victim4 331 flows；victim7 474 flows），后 4 窗校准；
- 攻击文件：victim4 6 窗、victim7 5 窗 → **首窗跳过（warm-up）**，其余评估：

| 目标 | 训练正常窗 | 校准正常窗 | 攻击文件评估窗（跳过首窗后） |
|---|---|---|---|
| victim4 | 10:34–10:40 | 10:41–10:44 | 10:46 Normal(TN)、10:47 Scan、10:48 Brute、10:49 DoS、10:50 Normal(TN) |
| victim7 | 13:24–13:30 | 13:31–13:34 | 13:36 Scan、13:37 Brute、13:38 DoS、13:39 Normal(TN) |

- 冻结 AE v2.1 参考（同协议）：victim4 **3/0/0/2**、victim7 **3/0/0/1**；
- 本文所有图级判决：`alert = score > threshold`，threshold = 4 个校准窗图级分数的**最大值**；**不使用** `n > 2*max_normal`、`high_count` 或任何窗口规模规则。

### 1.1 为什么阈值用校准 max 而不是 99 分位

校准只有 4 个图级分数。`np.quantile(cal, 0.99)` 会略小于 max，导致分数最高的那个校准窗本身被判为异常（1/4 校准窗 FP），不符合“校准窗不应报警”的常识。因此主阈值用 `max(cal_scores)`（校准窗 0 报警 by construction），并在 §3.3 报告 `max*1.05`、`mean+2sd`、`mean+3sd`、`q99` 的敏感性。`q99` 仅作对照，不用于主结果。

## 2. 图设计（IP 只做拓扑，不做特征）

每窗口构建 `HeteroData` 风格的异构图 **flow / host / service** 三类节点；不把原始 IP 字符串或 IP 数值作为特征。

| 节点类型 | 数量（正常/攻击） | 特征 | 说明 |
|---|---|---|---|
| flow | 45–57 正常；66–83 Brute；1077–1100 Scan；3045–3071 DoS | 99 维 | 76 flow + 23 temporal；目标正常训练窗 only 标准化，`clip(±8)`；训练窗内常数维保留单位尺度、不丢弃 |
| host | 2（正常）；3（攻击，除非首窗） | 8 维结构特征：`out_cnt/N, in_cnt/N, log1p(out_cnt), log1p(in_cnt), n_out_services, n_in_services, is_source, is_sink` | IP 只用于建边；特征全部是拓扑计数/角色，不含 IP 值 |
| service | 4 正常；4 Brute/DoS；1026 Scan | 2 维：`log1p(dst_port), protocol` | 以 `dst_port/protocol` 去重；服务节点是端口/协议身份，不是原始 IP |

边（canonical relations；反向边只用于消息传递，不做重构）：

| 关系 | 含义 | 结构损失权重 | 正常窗边数 / Brute / Scan / DoS 示例 |
|---|---|---:|---|
| `flow_from_host` | flow → 源主机 | 0.15 | 45–57 / 66 / 1077 / 3045 |
| `flow_to_host` | flow → 目的主机 | 0.15 | 45–57 / 66 / 1077 / 3045 |
| `flow_uses` | flow → 服务（port/proto） | 0.50 | 45–57 / 66 / 1077 / 3045 |
| `host_talks_to` | 源主机 → 目的主机（去重） | 0.20 | 1 / 2 / 2 / 2 |

说明：host 的结构特征（度数、服务数）在 edge drop 时没有重算，仍然反映完整图；因此结构分数部分利用了度信息。这是拓扑特征的使用，不是 IP 特征，但意味着结构重构并非 degree-blind。本原型没有做“在损坏图上重算 host 特征”的消融，见 §5。

## 3. 模型、损失与图级评分

### 3.1 模型

- 输入线性投影 → hidden 64；
- 2 层自定义异构图消息传递：每层对每个有向关系做 relation-specific 线性变换 + 目标节点均值聚合 + self linear + LayerNorm + ELU + 残差；8 个有向边类型（4 正 + 4 反）；
- VGAE posterior：每个节点类型有 `mu`、`logstd` 头，latent **24**，训练时重参数化，推理用 `mu`；
- 特征解码器：每类节点 `latent → hidden → 原维度` 的 MLP；
- 结构解码器：每个 canonical relation 一个双线性点积 `logit(u,v) = ((W_r z_u) · z_v)/sqrt(24) + b_r`。

### 3.2 训练目标与损坏

对 7 个训练窗全批量训练 200 epochs，Adam `lr=3e-3, wd=1e-4`，梯度裁剪 5.0，seeds **42 / 2027 / 3407**。

```
loss = [MSE_flow + 0.25*MSE_host + 0.25*MSE_service]
     + Σ_r w_r * 0.5*(BCE_pos_r + BCE_neg_r)
     + 0.10 * mean_{node type}(KL(q || N(0,I)))
```

- 负边采样：训练每个正边采 1 个负边；评分每个正边采 2 个负边（固定 score seed 12345，确定性）；
- 损坏（每 epoch 随机）：
  - **node feature masking**：随机 20% flow 节点整条特征置 0，host/service 10%；再随机 15% 特征维置 0；
  - **edge drop**：每个 relation 随机丢 20% 边（至少保留 1 条），反向边随之生成；结构重构目标仍是完整原图；
- 特征标准化只用目标正常训练 7 窗（不是 CICIDS scaler，也没有用 CICIDS 攻击数据）；因此与冻结 AE 的归一化不完全相同，见 §5。

### 3.3 图级评分与消融

推理时不做 mask/edge drop，用完整图、posterior mean；对每个图计算：

- `feat`：`MSE_flow + 0.25*MSE_host + 0.25*MSE_service`（全图平均）；
- `struct`：`0.15*BCE(flow_from_host) + 0.15*BCE(flow_to_host) + 0.50*BCE(flow_uses) + 0.20*BCE(host_talks_to)`；每个 BCE = 0.5*(正边 BCE + 2 倍负采样 BCE 的均值)；
- `kl`：三类节点 KL 均值的平均；
- `emb`：flow 节点 `mu` 的均值图嵌入 → 在 7 个训练图嵌入上拟合对角高斯 → 图级马氏距离（one-class）。

`feat` / `struct` / `kl` 用**训练 7 窗**的均值和标准差做 z-score 后组合；`full = (z_feat + z_struct + z_kl)/3`。  
**工作分数（working score）**：`struct`（z_struct），即只使用结构重构分量；这是消融后选出的，不是预注册的 equal-weight full。

## 4. 结果

### 4.1 主结果与消融（窗口级 TP/FP/FN/TN；评估窗 5 / 4；3 seeds）

| 方法 | victim4 | victim7 | 说明 |
|---|---:|---:|---|
| 冻结 AE v2.1（参考） | **3/0/0/2** | **3/0/0/1** | 含 n 规则；同协议 |
| **异构图 VGAE 结构重构分数（working）** | **3/0/0/2**（seeds ×3） | **3/0/0/1**（seeds ×3） | 无 n 规则；全部 seed 一致 |
| 等权 `feat+struct+KL`（预声明 full） | 2/0/1/2（seeds ×3） | 2/0/1/1（seeds ×3） | 全部漏 Brute |
| feature-only | 2/0/1/2（seeds ×3） | 2/0/1/1（seeds ×3） | 漏 Brute |
| KL-only | 0/0/3/2 | 0/0/3/1 | 3 个攻击全漏；KL 校准漂移 |
| graph embedding one-class（`emb`） | 2/0/1/2 | 2/0/1/1 | 全部漏 Brute；v4 seed42 仅 DoS 1 TP（Scan 也漏）；其余 2 TP |

seeds 明细（structure-only）：victim4 seed 42/2027/3407 = 3/0/0/2、3/0/0/2、3/0/0/2；victim7 = 3/0/0/1、3/0/0/1、3/0/0/1。  
full：victim4 三 seed 均 2/0/1/2；victim7 三 seed 均 2/0/1/1。

### 4.2 结构分量的逐关系消融（多数投票，3 seeds）

| structure 关系 | victim4 | victim7 | 观察 |
|---|---:|---:|---|
| `flow_from_host` only | 3/0/0/2 | 3/0/0/1 | v7 seed42 在正常窗 13:39 有 1 FP（单关系不稳） |
| `flow_uses` only | 3/0/0/2 | 2/0/1/1 | 对 Scan 强，对 Brute 弱 |
| `flow_to_host` only | 2/0/1/2 | 2/0/1/1 | 对 DoS 强，对 Brute 弱 |
| `host_talks_to` only | 2/0/1/2 | 3/0/0/1 | 很不稳（v7 seed3407 0 TP；v4 seed2027 1 FP） |
| **加权 `struct`（0.15/0.15/0.50/0.20）** | **3/0/0/2** | **3/0/0/1** | 3/3 seeds 稳定，作为工作分数 |

结论：单看 `flow_uses` 或 `flow_to_host` 都不足以抓 Brute；`struct` 的综合提升来自多个关系（尤其 `flow_from_host`）共同作用。

### 4.3 阈值敏感性（structure-only）

| 阈值规则 | victim4（3 seeds） | victim7（3 seeds） |
|---|---|---|
| `max(cal)`（主） | 3/0/0/2 ×3 | 3/0/0/1 ×3 |
| `max(cal)*1.05` | 3/0/0/2 ×3 | 3/0/0/1 ×3 |
| `mean(cal)+2sd` | 3/0/0/2 ×3 | 3/0/0/1 ×3 |
| `mean(cal)+3sd` | 3/0/0/2 ×3 | 3/0/0/1 ×3 |
| `q99(cal)`（会报 1 个校准窗） | 3/0/0/2 ×3 | 3/0/0/1 ×3 |

原始 `struct` 校准 max 与攻击值（3 seeds 平均，仅作尺度参考；实际阈值按 seed 单独算）：

- victim4：cal 窗 `struct ≈ 0.114–0.129 / 0.105–0.130 / 0.118–0.137`；Brute **0.294**、Scan **1.027**、DoS **0.786**；
- victim7：cal 窗 `struct ≈ 0.114–0.134 / 0.125–0.165 / 0.130–0.166`；Brute **0.262**、Scan **0.813**、DoS **0.782**。

### 4.4 逐窗诊断（3 seeds 平均；z_struct 按 seed 分别标准化）

victim4：

| 时间 | n | host/service | 真值 | raw feat | raw struct | raw KL | z_struct | struct alert（3 seeds） |
|---|---:|---|---|---:|---:|---:|---:|---|
| 10:45 | 48 | 2 / 6 | 正常（warm-up，跳过） | 0.217 | 0.1483 | 5.07 | 3.26 | T/T/T |
| 10:46 | 45 | 2 / 4 | 正常 | 0.051 | 0.0917 | 4.65 | −0.45 | F/F/F |
| 10:47 | 1077 | 3 / 1026 | Scan | 6.519 | 1.0267 | 7.43 | 61.54 | T/T/T |
| 10:48 | 66 | 3 / 4 | Brute | 0.219 | 0.2942 | 5.00 | 13.31 | T/T/T |
| 10:49 | 3045 | 3 / 4 | DoS | 5.195 | 0.7863 | 4.91 | 46.88 | T/T/T |
| 10:50 | 57 | 2 / 4 | 正常 | 0.093 | 0.0906 | 4.61 | −0.53 | F/F/F |

victim7：

| 时间 | n | host/service | 真值 | raw feat | raw struct | raw KL | z_struct | struct alert（3 seeds） |
|---|---:|---|---|---:|---:|---:|---:|---|
| 13:35 | 78 | 2 / 6 | 正常（warm-up，跳过） | 0.207 | 0.1772 | 4.96 | 3.79 | T/F/T |
| 13:36 | 1100 | 3 / 1026 | Scan | 6.402 | 0.8129 | 6.93 | 39.55 | T/T/T |
| 13:37 | 83 | 3 / 4 | Brute | 0.222 | 0.2623 | 4.57 | 8.86 | T/T/T |
| 13:38 | 3071 | 3 / 4 | DoS | 5.180 | 0.7824 | 4.82 | 36.15 | T/T/T |
| 13:39 | 76 | 2 / 4 | 正常 | 0.067 | 0.0879 | 4.38 | −0.50 | F/F/F |

### 4.5 warm-up 首窗

如果不像 v2.1 那样跳过攻击文件首窗（阈值仍用 4 个正常校准窗）：

- victim4 10:45：structure-only 3/3 seeds 报警 → 计入后为 **3 TP / 1 FP / 0 FN / 2 TN**；
- victim7 13:35：structure-only 2/3 seeds 报警（seed 2027 不报）→ 多数投票为 **3/1/0/1**（seed 2027 单 seed 仍 3/0/0/1）。

首窗含 2 个源主机/6 个 service（临时端口 38482/38486、51372/51374），它本身是正常但拓扑瞬态，结构分数会把它当异常。等权 full 分数在首窗不报警（z_full 2.0–2.65）。因此：**structure-only 和 AE v2.1 一样依赖首窗 warm-up 跳过；本原型没有解决 warm-up 问题**。

### 4.6 为什么是结构分数工作、feature/KL 不工作

- **Brute 的 flow 特征几乎正常**：raw `feat` Brute 0.219（v4）/ 0.222（v7），而 **校准正常窗** raw feat 跨 seeds 可达 0.413–0.713（v4）/ 0.386–0.502（v7）；Brute 的 flow 重构误差甚至低于部分校准正常窗。“正常窗内 17 条 Brute flow”在平均 MSE 上被淹没。
- **Brute 的结构变化很强**：`flow_from_host` 原始 BCE 从正常 0.022–0.024 升到 Brute **1.12（v4）/ 0.98（v7）**；`flow_uses` 只从 0.16 升到 0.24（v4）/ 0.15 升到 0.20（v7）；`host_talks_to` 很小且不稳。新增攻击源主机 `192.168.64.3` 只作为 source 连到 port 22，形成新的 host 角色；`flow_from_host` 对这个“正常训练从未见过的源主机角色”非常敏感，带动加权 `struct` 分数升高。
- **Scan**：`flow_uses` 0.16→1.54（v4）/ 0.15→1.11（v7），同时 service 数从 4 增到 1026，feature/struct 都强。
- **DoS**：`flow_to_host` 0.02→1.87（v4）/ 1.75（v7），`flow_from_host` 1.3 左右；feature 也强（raw feat 5.2–6.5 vs 校准 ≤0.7）。
- **KL-only 失败**：KL 在训练图约 4.8，但在校准正常窗 raw KL 达 6.9–10.2（z 10–20），阈值被校准窗抬到很高；Brute raw KL 约 4.6–5.0，全部低于阈值。KL 可作为正则项，但不能单独做图级分数。
- **等权 full 失败的原因**：z 标准化用训练图统计，feature/KL 校准 z 达到约 6–11 / 10–20，等权平均的阈值被抬高；Brute 只有结构 z 很高（8–18），被 feature（1.6–3.8）和 KL（−0.3–2.2）的低 z 稀释。离线事后检查（未写入 JSON）把分量改用校准窗统计标准化：等权 full 在 v4 可 3/0/0/2，但在 v7 只有 seed42 能抓 Brute（2/0/1/1 ×2 seeds），仍不稳。**因此结构分量是唯一在 3 seeds × 2 victims 上全部一致的图级信号**。

## 5. 失败与局限（必须如实写入论文/中期）

1. **不是端到端图级 VGAE 的全面成功**：训练用了 feature + structure + KL 三项损失，但最终工作分数只用 structure；等权 full 漏 Brute。这是消融后选择（post hoc），不是预注册结论；同一批评估窗上比较了 5+ 个变体，存在选择偏差。
2. **Brute 的检测依赖“新增源主机”这一特定拓扑**：攻击来自新 IP `192.168.64.3`，所以 `flow_from_host` 异常大。若 Brute 从已有源主机发起（不新增 host），或攻击流量很小且端口分布接近正常，结构分数可能漏检；本实验没有这种反例。这不是“识别 brute-force 语义”，只是识别新 host/新服务结构。
3. **warm-up 首窗仍会误报**：structure-only 在 victim4 10:45 全 seeds、victim7 13:35 2/3 seeds 报警；必须像 v2.1 一样跳过首窗。结构分数没有解决冷启动/瞬态拓扑问题。
4. **样本极小**：2 个 victim、每个 7 训练窗 + 4 校准窗 + 4–5 评估窗（9 个被计入窗口，6 个攻击窗 = 2 Scan + 2 Brute + 2 DoS）；阈值是 4 个校准图分数的 max，方差大、过拟合校准窗；不能给出可靠 FPR/置信区间。没有在 c6/c7/c8、victim2/3/5/6 或新盲测上验证。
5. **单关系不稳**：`flow_from_host` 单独在 v7 seed42 的 13:39 有 FP；`host_talks_to` 单独极不稳定（v7 seed3407 0 TP、v4 seed2027 1 FP）；只有加权 `struct` 在 3 seeds 上稳定。关系权重（0.15/0.15/0.50/0.20）和损失权重是人工先验，未做嵌套验证。
6. **host 结构特征 + edge drop 的方法学 caveat**：host 特征的度/服务数在 edge drop 时未重算，仍来自完整图；因此 structure score 不是完全 degree-blind。后续应做“在损坏图上重算 host 特征”或去掉度特征，并和简单图统计基线（源主机数、service 数、最大 service degree/熵、端口 22 占比）对比，确认 VGAE 的增益不是简单规则。
7. **归一化与特征**：99 维用目标训练窗 only 标准化，12 个训练常数维保留单位尺度（未做丢维/缩放消融）；与冻结 AE 的 CICIDS 99 维 scaler 不同；未做 normal-only CICIDS 预训练（CICIDS 图只有 76 维且 307 窗全含攻击，做 normal-only 子图需过滤 flow 节点并对齐 23 维 temporal，时间盒内未做）。
8. **KL 不稳定**：KL-only 0 TP；KL 项在训练中权 0.10，但校准窗 KL 显著高于训练窗，说明 posterior 对窗口分布漂移敏感。没有调 KL 权重/退火。
9. **没有 n 规则 / 没有与 AE 融合**：结构分数自身在这 2 个目标上达标；但没有验证与 flow 特征/AE 的互补性。AE v2.1 靠 flow 级 high_count 抓 Brute，结构分数靠新 host 拓扑抓 Brute；两者可能互补，也可能 FP 叠加，需另测。
10. **“时序异构图”只体现在窗口内图 + 23 维历史特征**，没有跨窗口动态图/时序边；论文主线若强调时序图，仍需补跨窗建模。

## 6. 下一步（按优先级）

1. **先做盲测/预注册**：把 structure-only 作为预注册分数，在未见过的正常/攻击 capture（victim8/9，或至少 20–30 分钟正常基线）上重跑；评估窗数仍然很少，应补更多窗口和正常主机。
2. **结构分数的基线对照与消融**：
   - 去掉 host 度特征 / 在损坏图上重算 host 特征；
   - 与简单图统计（源主机数、service 数、service degree 熵、port 22 占比、`host_talks_to` 边数）做单变量/逻辑回归基线；
   - 度保持重连（degree-preserving rewiring）或窗口内 shuffle 作为 null，检验结构重构是否真的超过统计量；
   - 每种 relation 单独阈值 vs 联合阈值，看是否可提高稳健性。
3. **补 CICIDS normal-only 预训练**：从 307 个 CICIDS 图中只保留 `y==Normal` 的 flow 节点（或抽 normal 子图），补齐 99 维（23 维 temporal 从 `temporal_features.pkl` 按窗口对齐），做 normal-only 预训练 + 目标 normal 微调，比较校准窗 feature/KL 漂移是否缓解。
4. **解决 Brute/局部异常的结构信号**：加入 service-degree / host-role 分布特征、端口 22 占比、每个源主机的 service 数；或把 structure score 与冻结 AE v2.1 的 flow high_count 作为双分支融合（OR/加权），并在更多正常窗上测 FP 叠加。
5. **校准改进**：更多正常校准窗（≥10 窗）；用 normal-only 的 leave-one-window-out 选阈值；避免单个校准窗 max 主导；对结构分数做 per-relation 稳健聚合（median/trimmed）。
6. **与攻击类型识别衔接**：结构分数可作为告警 triage 特征；攻击类型仍由现有时序异构图 GAT 多分类负责；不要用本原型的 structure-only 替换冻结 AE v2.1，除非盲测通过。

## 7. 复现与文件

新增/修改文件（仅这些；未改 README/HANDOVER/docs55–67/冻结 AE）：

- `lab/vgae_anomaly_proto.py`：完整实现（建图、VGAE、mask/edge drop/负采样、结构/特征/KL/embedding 评分、校准、3 seeds、smoke test、消融输出）；
- `docs/68-vgae-prototype-notes.md`：本文档；
- 结果 JSON（scratch）：`/tmp/vgae_anomaly_proto.json`（含每个 seed 的阈值、校准分数、逐窗 raw feat/struct/kl、逐关系结构分数、各变体 TP/FP/FN/TN、warm-up 行）；
- 运行日志（scratch）：`/tmp/vgae_run3.log`。

复现命令（CPU，约 68 秒）：

```bash
.venv/bin/python lab/vgae_anomaly_proto.py --smoke
.venv/bin/python lab/vgae_anomaly_proto.py --epochs 200 --out /tmp/vgae_anomaly_proto.json
```

实现参数（固定，未调参）：`hidden=64, latent=24, layers=2, epochs=200, lr=3e-3, wd=1e-4, node_mask=0.20, feat_mask=0.15, edge_drop=0.20, kl_weight=0.10, neg_k_train=1, neg_k_score=2, score_seed=12345, seeds=[42,2027,3407]`；关系权重 `0.15/0.15/0.50/0.20`；分量权重 `feat=1/3, struct=1/3, kl=1/3`（full 消融）；主阈值 `max(4 cal scores)`。

### 7.1 复现时需注意

- 脚本会读取 `results/v21_highcount_eval.json` 与 `results/new_machine7_validation.json` 作为 AE v2.1 参考；若这两个文件被改动，主表 baseline 会随之变化；
- `baseline_ae_v21` 中 victim7 的行来自 `new_machine7_validation.json` 的 windows（去掉 warmup）；victim4 来自 `v21_highcount_eval.json` 的 `new_machine4`；
- 结果 JSON 在 `/tmp`，重跑会覆盖；如需纳入仓库正式结果目录，请由 lead 决定是否复制到 `results/`（本任务按约定未写 `results/`）。
