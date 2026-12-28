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

---

## 8. 30-min 扩展正常基线、多 campaign 与 victim8 盲测（2026-12-28 15:19–15:39）

状态：**最终版**。本轮完成：target-only primary（victim4/victim7 = base + attack_ab；victim8 = 盲测，仅 `new_machine8_attack`）；CICIDS pure-normal pretrain 可选消融（victim4/7，base+ab，单独 JSON）；简单计数基线；matched AE v2.1 @30min 参考（由队友生成，已嵌入 JSON）。`attack_slow` campaign 在写入时仍不存在；victim8 的 `_attack_ab` 也不存在。victim8 **未用于调参**，只按 docs/71 预注册配置跑了一次。

本节是 30-min 开发/盲测结果，**不覆盖** §1–§7 的 10-min 历史结果（后者保留为开发历史）。数据：`new_machine{4,7,8}_normal_ext_predictions.csv`、`new_machine{4,7}_attack{,_ab}_predictions.csv`、`new_machine8_attack_predictions.csv`；结果：`results/vgae_anomaly_ext.json`、`results/vgae_anomaly_ext_cicids_pretrain.json`；脚本：`lab/vgae_anomaly_proto.py`。

### 8.1 实现改动

- **完整 datetime key**（`YYYY-MM-DD HH:MM`），不再用 `HH:MM`；campaign 独立命名空间。
- **正常窗切分**：ext 默认 `train=20 / cal=10`（chronological，不 shuffle；scaler 只用 train normal 拟合）；`--min-normal-flows` 默认 ext=20，过滤不完整窗；实际切分、丢弃窗写入 JSON。
- **数据校验**：ext 要求 ≥24 窗、跨度 ≥20 min、总 flow ≥300，拒绝 partial/旧 10-min 文件。
- **多 campaign**：自动发现 `new_machine{v}_attack*_predictions.csv`；**每个 campaign 首窗独立 warm-up 跳过**；per-campaign + pooled 计数；`campaigns_expected_missing` 记录缺失 campaign。
- **primary = `struct`**（docs/71 预注册；**dev 阶段事后选出**，因为 10-min 预声明 equal-weight `full` 漏 Brute）；`full`/`feat`/`kl`/`emb`/per-relation 全部保留为消融。
- **阈值**：每 seed 各自 `max(calibration graph scores)`；cal 内告警 0；`q99/max*1.05/mean+2sd/mean+3sd` 做敏感性。
- **简单基线**（同 max(cal) 阈值规则，避免“图分数用 cal、基线用 train”的不公平）：
  - `n > max_cal n`、`n_hosts > max_cal hosts`、`n_src_hosts > max_cal src_hosts`、`n_services > max_cal services`；
  - 另报 train 阈值版 `n > max_train n`、`n > 2*max_train n`、`hosts/src_hosts/services > max_train`。
- **新增指标**：per-attack window recall、3-seed 均值 AUC/AP、raw/z margin、Spearman/Pearson 与 n/hosts/src_hosts/services 的相关、per-campaign warm-up 票数、config SHA256 + git commit。
- **CICIDS pure-normal pretraining（默认关）**：`--cicids-pretrain`；只加载 `cicids2017_normal_only_graphs.pt` 的 **train split 1,353 张纯正常图**（无标签）；`x` 已用 CICIDS train-normal scaler 标准化，**不重标定、不重拟合 FeatureScaler**；每 epoch 抽 16 图、每图最多 64 flow 诱导子图（VM 规模匹配），30 epochs，随后 warm-start target 200 epochs；每 target seed 独立 pretrain。复用 `lab/build_cicids_normal_only_graphs.py::graph_to_vgae_dict`。

### 8.2 数据、split 与 campaign（本次实际）

| 目标 | normal_ext 原始窗 | 过滤 | 实际用窗 | train | cal | 评估 campaign | 缺失 |
|---|---:|---|---:|---:|---:|---|---|
| victim4 | 31（14:48 仅 1 flow，partial） | drop 14:48（<20 flow） | 30（14:49–15:18） | 14:49–15:08（20） | 15:09–15:18（10） | `new_machine4_attack`（旧 10-min）、`new_machine4_attack_ab`（15:19–15:24） | `_attack_slow` |
| victim7 | 30（14:49–15:18） | 无 | 30 | 14:49–15:08（20） | 15:09–15:18（10） | `new_machine7_attack`、`new_machine7_attack_ab`（15:25–15:30） | `_attack_slow` |
| victim8（盲测） | 30（14:49–15:18） | 无 | 30 | 14:49–15:08（20） | 15:09–15:18（10） | `new_machine8_attack`（15:31–15:36） | `_attack_ab`、`_attack_slow` |

- 评估窗：victim4 10 窗（4 正常 padding + 6 攻击），victim7 9 窗（3 正常 + 6 攻击），victim8 5 窗（2 正常 + 3 攻击）。所有结果已排除每 campaign 首窗 warm-up。
- cal max：victim4 `n=57, hosts=2, src_hosts=1, services=4`；victim7 `n=76, hosts=2, src_hosts=1, services=4`；victim8 `n=54, hosts=2, src_hosts=1, services=4`。
- train max n：victim4 57、victim7 77、victim8 56；train max hosts 均 2、src_hosts 均 2、services 5/6/6。
- attack_ab 归属：victim4 15:19 pre-normal（warm-up）、15:20 normal、15:21 Scan(1076)、15:22 Brute(62)、15:23 ab-DoS(3856)、15:24 normal；victim7 对应 15:25 warm-up、15:26 normal、15:27 Scan(1094)、15:28 Brute(84)、15:29 ab-DoS(3877)、15:30 normal；victim8 15:31 warm-up normal(46)、15:32 normal(42)、15:33 Scan(1078)、15:34 Brute(71)、15:35 hping3(3041)、15:36 normal(54)。
- victim8 盲测：仅使用与 dev 相同的 target-only 配置（hidden=64, latent=24, layers=2, 200 epochs, 3 seeds, 阈值 max(cal), 每 campaign 首窗跳过）；未查看其攻击标签做任何选择，未跑 pretrain（pretrain 不是预注册 primary）。

### 8.3 主结果（target-only，structure-only primary，3 seeds）

| 目标 | structure-only pooled | 每 seed | per-attack recall（Scan / Brute / DoS） | AUROC / AP | AE v2.1 @30min 参考 | 简单 max-cal 计数基线 |
|---|---:|---|---|---:|---:|---|
| victim4（base+ab） | **6/0/0/4** | 42/2027/3407 均 6/0/0/4 | 2/2、2/2、2/2 = 1.0 | 1.0 / 1.0 | 6/4/0/0 | n/hosts/src_hosts 均 6/0/0/4 |
| victim7（base+ab） | **6/0/0/3** | 42/2027/3407 均 6/0/0/3 | 2/2、2/2、2/2 = 1.0 | 1.0 / 1.0 | 6/2/0/1 | n/hosts/src_hosts 均 6/0/0/3 |
| **victim8（盲测）** | **3/0/0/2** | 42/2027/3407 均 3/0/0/2 | 1/1、1/1、1/1 = 1.0 | 1.0 / 1.0 | 3/0/0/2 | n/hosts/src_hosts 均 3/0/0/2 |

- structure-only 在三个目标、所有 3 seeds 上都是 0 FP / 0 FN；victim8 盲测一次通过 docs/71 的“3/3 攻击窗 + 0 误报 + 3 seeds 一致”指标门槛。
- AE v2.1 @30min（来源 `datasets/experiments/vm_lab/ae_v21_ext_eval.json`，队友按同 30-min 20/10 配方重训，非本脚本重算）在 victim4/victim7 出现正常 padding 误报（6/4/0/0、6/2/0/1），victim8 为 3/0/0/2。**structure-only 在 v4/v7 的 FP 上优于 matched AE**，但见 §8.4：简单计数基线与 structure-only 完全相同。
- 每攻击窗 z margin（`score_struct − thr`，3 seeds 均值）：victim4 10:48(Brute) +10.73、10:49 +24.68、15:22(Brute) +11.78、15:23(ab-DoS) +8.04；victim7 13:37(Brute) +8.68、13:38 +21.71、15:28(Brute) +8.52、15:29(ab-DoS) +6.60；victim8 15:34(Brute) +9.70、15:35(hping3) +17.66。正常窗 z margin 约 −0.3 到 −1.1。
- raw margin（raw struct − max cal raw struct）：victim4 Brute +0.177/+0.193、Scan +0.841/+0.849、DoS +0.402/+0.131；victim7 Brute +0.163/+0.160、Scan +0.783/+0.827、DoS +0.404/+0.124；victim8 Brute +0.211、Scan +0.649、hping3 +0.390。cal raw struct 上限约 0.092–0.103（v4）/0.097–0.103（v7）/0.098–0.100（v8）；raw margin 在 ab-DoS 与 Brute 上较薄（0.12–0.21），但仍稳定高于 0。

### 8.4 简单计数基线（同 max(cal) 阈值，最关键的诚实对照）

| 基线（alert = 统计量 > 阈值） | victim4 | victim7 | victim8（盲测） | 说明 |
|---|---:|---:|---:|---|
| `n > max_cal n` | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | Brute n=66/83/71 > cal max 57/76/54；正常 padding 恰好不严格大于（57/76/54），0 FP |
| `n_hosts > max_cal hosts` | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | 攻击 H=3 vs 正常 padding H=2 |
| `n_src_hosts > max_cal src_hosts` | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | 攻击 src_hosts=2（新增攻击源）vs 正常 1 |
| `n_services > max_cal services` | 2/0/4/4 | 2/0/4/3 | 1/0/2/2 | 只抓 Scan；Brute/DoS 的 S=4 |
| `n > max_train n` | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | train max n=57/77/56；Brute 66/83/71 也超过 |
| `n > 2*max_train n` | 4/0/2/4 | 4/0/2/3 | 2/0/1/2 | 漏 Brute |
| `hosts > max_train hosts` | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | train max H 均 2 |
| `src_hosts > max_train src_hosts` | 0/0/6/4 | 0/0/6/3 | 0/0/3/2 | train 首窗有 2 个 source；cal 阈值才为 1 |
| `services > max_train services` | 2/0/4/4 | 2/0/4/3 | 1/0/2/2 | train max S=5/6/6 |

**结论（必须先看）**：在 victim4/victim7 的 base+ab 两个 campaign 和 victim8 盲测上，**简单 `n > max_cal n`、`n_hosts > max_cal hosts`、`n_src_hosts > max_cal src_hosts` 与 structure-only 的计数完全相同**（6/0/0/4、6/0/0/3、3/0/0/2）。Brute 窗 n=66/83/71 都略高于 cal max 57/76/54；且攻击新增源主机使 H 2→3、src_hosts 1→2（victim8 也是 2 个 source：victim+attacker）。  
- 分数与图统计量高度相关（Spearman，3 seeds 均值 score_struct vs）：victim4 n=0.687、hosts=0.853、services=0.696；victim7 n=0.644、hosts=0.822；victim8 n=0.800、hosts=0.866（每目标仅 9/10/5 个评估窗，描述性）。  
- 因此 docs/70 dev gate 的“**Brute 被 graph score 独立检出，不能由 n-only 解释**”在三个目标上 **均不成立**；docs/71 的盲测指标门槛虽满足，但**没有证明 VGAE 结构分数超过简单计数规则**。这是本次实验最重要的负结果/限定，不能省略。

### 8.5 消融与 per-relation（majority pooled；3 seeds）

| 变体 | victim4 | victim7 | victim8（盲测） | 备注 |
|---|---:|---:|---:|---|
| **struct（primary）** | **6/0/0/4**（×3） | **6/0/0/3**（×3） | **3/0/0/2**（×3） | 三个目标全 seed 一致 |
| full（equal feat+struct+KL） | 6/0/0/4（×3） | 3/0/3/3（seed2027 为 6/0/0/3） | 3/0/0/2（×3） | v7 不稳；不做 primary |
| feat only | 4/0/2/4（seed42 5/0/1/4） | 3/0/3/3（×3） | 2/0/1/2（×3） | 仍漏 Brute/DoS |
| KL only | 2/0/4/4（×3） | 2/0/4/3（×3） | 1/0/2/2（×3） | 不可用 |
| graph embedding one-class | 5/0/1/4 | 4/0/2/3 | 3/0/0/2 | 漏 Brute 等 |
| `rel_flow_from_host` only | 6/0/0/4（seed42 有 4 FP） | 6/0/0/3（seed3407 有 1 FP） | 3/0/0/2 | 单关系不稳 |
| `rel_flow_to_host` only | 4/0/2/4 | 3/0/3/3 | 2/0/1/2 | 抓 Scan/DoS，漏 Brute |
| `rel_flow_uses` only | 5/0/1/4 | 5/0/1/3 | 3/0/0/2 | 对 Brute 弱 |
| `rel_host_talks_to` only | 6/4/0/0 | 5/3/1/0 | 2/0/1/2 | 严重误报正常 padding 窗；不可用 |

- 3-seed 均值 AUROC（小样本，仅描述）：struct 三个目标均 1.0；full v4/v8 1.0、v7 1.0；feat 1.0；KL v4 0.667/v7 0.833/v8 1.0；emb 1.0。
- **CICIDS pure-normal pretrain（可选，单独结果文件）**：victim4/7 base+ab，3 seeds；struct 仍 **6/0/0/4** 与 **6/0/0/3**（×3），full v4 6/0/0/4 / v7 4/0/2/3，feat v4 5/0/1/4 / v7 3/0/3/3，KL 仍 2 TP，emb 5 TP / 4 TP；warm-up 仍 3/3 seeds 告警；简单 max-cal 计数基线仍完全相同。**pretrain 没有改变 primary 计数与“简单基线可解释”的结论**；victim8 未跑 pretrain（非预注册 primary，保持盲测干净）。
- 与 10-min 的差异：30-min 校准窗 10 个后，victim4 的 `full` 变成 6/0/0/4；但 victim7 的 `full` 仍不稳（3/0/3/3，且 seed 间不一致），structure-only 仍是唯一在三目标、3 seeds 上全部一致的图分数。

### 8.6 逐窗分数与 margin（3 seeds 平均；raw struct 为均值；alert 列表为 3 seeds 顺序 42/2027/3407）

victim4（base=`new_machine4_attack`，ab=`new_machine4_attack_ab`）：

| campaign | 时间 | n | H | srcH | S | 真值 | raw struct | z_struct | raw margin | struct alert |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| base | 10:45 | 48 | 2 | 2 | 6 | 正常（warm-up，跳过） | 0.2148 | 7.41 | +0.1168 | T/T/T |
| base | 10:46 | 45 | 2 | 1 | 4 | 正常 | 0.0886 | 0.29 | −0.0093 | F/F/F |
| base | 10:47 | 1077 | 3 | 2 | 1026 | Scan | 0.9388 | 55.62 | +0.8408 | T/T/T |
| base | 10:48 | 66 | 3 | 2 | 4 | Brute | 0.2747 | 11.59 | +0.1768 | T/T/T |
| base | 10:49 | 3045 | 3 | 2 | 4 | DoS | 0.5002 | 25.53 | +0.4022 | T/T/T |
| base | 10:50 | 57 | 2 | 1 | 4 | 正常 | 0.0889 | 0.31 | −0.0091 | F/F/F |
| ab | 15:19 | 25 | 2 | 2 | 6 | 正常（warm-up，跳过） | 0.2130 | 7.22 | +0.1150 | T/T/T |
| ab | 15:20 | 50 | 2 | 1 | 4 | 正常 | 0.0866 | 0.16 | −0.0114 | F/F/F |
| ab | 15:21 | 1076 | 3 | 2 | 1026 | Scan | 0.9470 | 55.99 | +0.8490 | T/T/T |
| ab | 15:22 | 62 | 3 | 2 | 4 | Brute | 0.2913 | 12.64 | +0.1933 | T/T/T |
| ab | 15:23 | 3856 | 3 | 2 | 4 | ab-DoS | 0.2294 | 8.90 | +0.1314 | T/T/T |
| ab | 15:24 | 45 | 2 | 1 | 4 | 正常 | 0.0898 | 0.36 | −0.0082 | F/F/F |

victim7（base=`new_machine7_attack`，ab=`new_machine7_attack_ab`）：

| campaign | 时间 | n | H | srcH | S | 真值 | raw struct | z_struct | raw margin | struct alert |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| base | 13:35 | 78 | 2 | 2 | 6 | 正常（warm-up，跳过） | 0.1686 | 4.75 | +0.0689 | T/T/T |
| base | 13:36 | 1100 | 3 | 2 | 1026 | Scan | 0.8828 | 43.03 | +0.7831 | T/T/T |
| base | 13:37 | 83 | 3 | 2 | 4 | Brute | 0.2628 | 9.86 | +0.1631 | T/T/T |
| base | 13:38 | 3071 | 3 | 2 | 4 | DoS | 0.5035 | 22.90 | +0.4038 | T/T/T |
| base | 13:39 | 76 | 2 | 1 | 4 | 正常 | 0.0815 | 0.22 | −0.0182 | F/F/F |
| ab | 15:25 | 63 | 2 | 2 | 6 | 正常（warm-up，跳过） | 0.1569 | 4.13 | +0.0572 | T/T/T |
| ab | 15:26 | 76 | 2 | 1 | 4 | 正常 | 0.0809 | 0.20 | −0.0188 | F/F/F |
| ab | 15:27 | 1094 | 3 | 2 | 1026 | Scan | 0.9268 | 45.00 | +0.8271 | T/T/T |
| ab | 15:28 | 84 | 3 | 2 | 4 | Brute | 0.2599 | 9.71 | +0.1602 | T/T/T |
| ab | 15:29 | 3877 | 3 | 2 | 4 | ab-DoS | 0.2233 | 7.78 | +0.1236 | T/T/T |
| ab | 15:30 | 76 | 2 | 1 | 4 | 正常 | 0.0821 | 0.26 | −0.0176 | F/F/F |

victim8 盲测（`new_machine8_attack`）：

| 时间 | n | H | srcH | S | 真值 | raw struct | z_struct | raw margin | struct alert |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| 15:31 | 46 | 2 | 2 | 6 | 正常（warm-up，跳过） | 0.2080 | 5.29 | +0.1088 | T/T/T |
| 15:32 | 42 | 2 | 1 | 4 | 正常 | 0.0929 | 0.25 | −0.0063 | F/F/F |
| 15:33 | 1078 | 3 | 2 | 1026 | Scan | 0.7482 | 30.79 | +0.6490 | T/T/T |
| 15:34 | 71 | 3 | 2 | 4 | Brute | 0.3098 | 10.22 | +0.2106 | T/T/T |
| 15:35 | 3041 | 3 | 2 | 4 | hping3 DoS | 0.4892 | 18.18 | +0.3900 | T/T/T |
| 15:36 | 54 | 2 | 1 | 4 | 正常 | 0.0878 | 0.00 | −0.0114 | F/F/F |

### 8.7 warm-up：所有 campaign 首窗都告警，跳过仍必需

- structure-only 在**每个 campaign 的首窗均 3/3 seeds 告警**：victim4 10:45、15:19；victim7 13:35、15:25；victim8 15:31。首窗均为 2 个 source、6 个 service（两个临时端口）的 pre-normal 窗，raw struct 0.157–0.215，远高于 cal 上限 0.092–0.103。
- 若不跳过首窗，计数变为：victim4 **6/2/0/4**、victim7 **6/2/0/3**、victim8 **3/1/0/2**。因此每 campaign 1 窗 warm-up 跳过仍然必需；30-min 基线没有解决 warm-up 问题，也未解决 docs/64 §2.2 的冷启动限制。
- 注意：AE v2.1 @30min 参考的 FP（v4 4、v7 2）中，包含 padding 窗（如 10:46/10:50、13:39/15:30），不只是 warm-up；结构分数在这些正常 padding 窗上 0 FP（warm-up 跳过除外）。

### 8.8 结论 / go-no-go

1. **指标上**：structure-only 在 victim4（6/0/0/4）、victim7（6/0/0/3）、victim8 盲测（3/0/0/2）全部 **0 FP / 0 FN，3 seeds 一致**，per-attack recall 全部 1.0（含 17-flow Brute）；在 v4/v7 上 FP 少于 matched AE v2.1 @30min（6/4/0/0、6/2/0/1）；victim8 与 AE 一样 3/0/0/2。盲测只跑一次、未调参。
2. **但增量有效性不成立（最关键负结果）**：同 max(cal) 阈值下，**只用一个计数规则** `n > max_cal n`、`n_hosts > max_cal hosts` 或 `n_src_hosts > max_cal src_hosts`，在三个目标上都得到与 structure-only **完全相同的 TP/FP/FN/TN**（6/0/0/4、6/0/0/3、3/0/0/2）。Brute 的 n=66/83/71 都略高于 cal max 57/76/54；新增源主机/服务是主要结构信号。Spearman(struct, n_hosts)=0.85/0.82/0.87。
3. **按 docs/70 的 dev gate**（“Brute 不能由 n-only/窗口规模解释”）以及 docs/71 的“另报简单图统计基线防止把规则误当 GNN 贡献”：**当前应判为不通过**。docs/71 的盲测指标门槛满足，但这不足以把 VGAE 异常检测报告为“超过简单规则的 GNN 新方法”；只能报告为“在 3 个目标上达到与简单计数规则相同的结构新颖性检测结果，FP 少于 matched AE v2.1，且盲测未调参”。
4. **其他限制**：`attack_slow` 未生成；victim8 只有 base campaign（3 攻击窗）；AE 参考由队友按 30-min 配方重算（`ae_v21_ext_eval.json`），本脚本未重算 AE；`full` 在 victim7 不稳（3/0/3/3），`feat`/`KL`/`emb`/单关系均不够稳；host 特征在 edge drop 时仍用完整图度数；简单基线中 `services > max_cal` 只抓 Scan，说明并非所有计数都行，但 n/hosts/src_hosts 三个已经足够解释当前结果。
5. **建议**：按 docs/70 fallback 处理——主线用“时序异构图 GNN 攻击类型识别 + 冻结 AE v2.1 异常门控”；VGAE structure-only 作为**结构新颖性检测/补充结果**报告，并如实写明与简单 n/host-count 基线同分。若还要继续 VGAE，必须先构造 n 与 host/service 计数都与正常窗重叠的盲测（例如同源/低速攻击、正常背景也有多源主机），并采用 matched simple-baseline gate；否则不应再迭代/上调权重来“超过”基线。不要因 victim8 指标通过而忽略简单基线的同分事实。

### 8.9 文件与复现

- `lab/vgae_anomaly_proto.py`：ext 20/10、min-flow 过滤、完整 datetime、多 campaign、简单计数基线、CICIDS pretrain、per-attack recall/AUC/margin/correlation、partial data guard；
- `results/vgae_anomaly_ext.json`：target-only primary，victims 4/7/8；v4/v7 base+ab，v8 盲测 base；含 `ae_v21_ext_reference`、`blind_victim8`、`campaigns_expected_missing`、per-seed 行、cal 分数、raw/z margin、基线计数、config hash；
- `results/vgae_anomaly_ext_cicids_pretrain.json`：CICIDS pure-normal pretrain 可选消融（v4/v7 base+ab，单独文件）；
- `docs/68-vgae-prototype-notes.md`：本节；
- 运行（v4/v7 可并行、v8 单独；本次实际运行：v4 15:31:47–15:33:10、v7 15:33:13–15:34:41、v8 15:37:34–15:38:59；pretrain v4/v7 并行约 15:34–15:37）：

```bash
.venv/bin/python lab/vgae_anomaly_proto.py --protocol ext --victims victim4 victim7 \
  --out results/vgae_anomaly_ext.json
.venv/bin/python lab/vgae_anomaly_proto.py --protocol ext --victims victim8 \
  --out /tmp/ext_v8.json   # frozen blind run; merged into results/vgae_anomaly_ext.json
.venv/bin/python lab/vgae_anomaly_proto.py --protocol ext --victims victim4 victim7 \
  --cicids-pretrain --out results/vgae_anomaly_ext_cicids_pretrain.json
```

- 本次 JSON 中 `campaigns_expected_missing`：v4/v7 为 `new_machine{4,7}_attack_slow`；v8 为 `new_machine8_attack_ab`、`new_machine8_attack_slow`（尚未生成）。`attack_slow` / victim8 `_attack_ab` 出现后自动发现，无需改代码；但在那之前结论仅限当前 base+ab/base 数据。
- 本轮未改 README/HANDOVER/docs55–67；victim8 未用于任何选择/调参；CICIDS pretrain 只在 v4/v7 跑，未用于 victim8。

---

## 9. 异质性消融：full hetero vs homogeneous / no_service / no_host（2026-12-28 15:48–15:51）

状态：**target-only 消融完成**，与 §8 同一 30-min ext 协议；`victim4/victim7` = base+ab，`victim8` = 盲测 base；3 seeds（42/2027/3407），200 epochs，无 CICIDS pretrain，`victim8` 未用于任何选择/调参。新脚本 `lab/vgae_ablation_hetero.py`（imports `vgae_anomaly_proto`），结果 `results/vgae_ablation_hetero.json`。full hetero 与简单计数基线直接引用 `results/vgae_anomaly_ext.json`（同配置、同 split、同阈值规则），不重复训练。

### 9.1 变体与实现

| 变体 | 节点类型与特征 | 关系（canonical）与结构权重 | 说明 |
|---|---|---|---|
| **full hetero（reference）** | flow 99；host 8（纯结构计数，无 IP）；service 2 | flow_from_host 0.15、flow_to_host 0.15、flow_uses 0.50、host_talks_to 0.20 | §8 主结果，同 hidden=64/latent=24/2 层 |
| **homogeneous** | 单一 `node` 类型，全部 99 维：flow 原生 99；host 8 维 **zero-pad 到 99**；service 2 维 **zero-pad 到 99** | 全部关系折叠为单一 `edge` 类型（flow→host 源/目的、flow→service、host→host 合并）；权重 1.0 | 单一结构解码器；特征损失对全部节点等权 MSE；节点 mask/edge drop 与原型相同；无原始 IP 特征 |
| **no_service** | 去掉 service 节点；保留 flow 99 + host 8 | flow_from_host 0.30、flow_to_host 0.30、host_talks_to 0.40（原 0.15/0.15/0.20 按和 0.5 归一化） | 去掉 flow→service 边；**host 的 n_out_services/n_in_services 两列置 0**，避免 service 信息经 host 特征泄漏；特征损失 flow + 0.25 host |
| **no_host** | 去掉 host 节点；保留 flow 99 + service 2 | 仅 flow_uses 1.0 | 去掉 flow→host 与 host→host 边；特征损失 flow + 0.25 service |

- 所有变体均用同一 `GenericVGAE` 容量：hidden=64、latent=24、2 层关系感知消息传递、同一 Adam（lr=3e-3, wd=1e-4）、200 epochs、node_mask=0.20、feat_mask=0.15、edge_drop=0.20、KL 权重 0.10、负采样 train k=1 / score k=2。
- 阈值：每 seed `max(cal structure scores)`（raw 分数量纲，严格大于；cal 内 0 告警）；每 campaign 首窗跳过；**无 n 规则**。
- **caveat**：99 维 flow 特征包含 23 维 causal temporal（`ss/ds/sd/sh`），因此 no_service/no_host 只移除**图侧**的 service/host 节点与边，不会移除 flow 特征里已有的 host/service 历史计数；homogeneous 的 host 特征仍含 host 的度数/服务数（这是保留的拓扑特征，不是原始 IP）。

### 9.2 结果（窗口级 TP/FP/FN/TN；3 seeds；`[ ]` 内为逐 seed）

| 变体 | victim4（base+ab） | victim7（base+ab） | victim8（盲测） | per-attack recall（v4 / v7 / v8） |
|---|---:|---:|---:|---|
| **full hetero（primary）** | **6/0/0/4** `[6/0/0/4 ×3]` | **6/0/0/3** `[6/0/0/3 ×3]` | **3/0/0/2** `[3/0/0/2 ×3]` | Scan 1.0 / Brute 1.0 / DoS 1.0 全部 1.0 |
| **homogeneous** | 5/0/1/4 `[6/0/0/4, 4/0/2/4, 5/0/1/4]` | 5/0/1/3 `[3/0/3/3, 5/0/1/3, 5/0/1/3]` | **3/0/0/2** `[3/0/0/2, 2/0/1/2, 3/0/0/2]` | Scan 1.0/1.0/1.0；Brute 1.0/1.0/1.0；**DoS 0.5 / 0.5 / 1.0**（v8 仅多数票） |
| **no_service** | 6/4/0/0 `[6/4/0/0, 6/0/0/4, 6/4/0/0]` | 6/1/0/2 `[6/3/0/0, 6/0/0/3, 6/1/0/2]` | **3/0/0/2** `[3/0/0/2, 3/1/0/1, 3/0/0/2]` | Scan 1.0 / Brute 1.0 / DoS 1.0 全 1.0（但 v4/v7 有 FP） |
| **no_host** | 5/0/1/4 `[5/0/1/4, 6/0/0/4, 5/0/1/4]` | 5/0/1/3 `[5/0/1/3 ×3]` | **3/0/0/2** `[3/0/0/2, 3/0/0/2, 3/1/0/1]` | Scan 1.0/1.0/1.0；Brute 1.0/1.0/1.0；**DoS 0.5 / 0.5 / 1.0**（v8 仅多数票） |
| **simple `n > max_cal n`** | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | 全部 1.0 |
| **simple `n_hosts > max_cal`** | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | 全部 1.0 |
| **simple `n_src_hosts > max_cal`** | **6/0/0/4** | **6/0/0/3** | **3/0/0/2** | 全部 1.0 |
| AE v2.1 @30min（参考） | 6/4/0/0 | 6/2/0/1 | 3/0/0/2 | — |

- 3-seed 均值 AUROC：full hetero 1.0/1.0/1.0；homogeneous 1.0/**0.833**/1.0；no_service 1.0/1.0/1.0；no_host 1.0/**0.833**/1.0（v7 因 ab-DoS 漏检；评估窗仅 10/9/5 个，描述性）。
- full hetero 与简单 `n` / `n_hosts` / `n_src_hosts` 三个 max-cal 基线在三个目标上**计数完全相同**；没有变体超过简单计数基线。homogeneous/no_service/no_host 在 victim8 的**多数票**上也达到 3/0/0/2，但逐 seed 不完全一致（见下）。

### 9.3 失败窗与 margin（找差异来源）

- **homogeneous**：
  - victim4 漏 `attack_ab` 15:23 ab-DoS（struct 0.283 vs thr 0.113，mar +0.170，**票数 1/3**）；victim4 逐 seed 15:22 ab-Brute 在 seed2027 mar −0.008、15:23 ab-DoS 在 seed2027/3407 mar −0.068/−0.015。
  - victim7 漏 `attack_ab` 15:29 ab-DoS（struct 0.074 vs thr 0.112，mar −0.038，**票数 0/3**）；v7 两个 Brute 窗（13:37、15:28）在若干 seed mar 略负（−0.015/−0.012），靠多数票过关。
  - victim8 盲测：多数票 3/0/0/2，但 **seed2027 漏 Brute 15:34**（mar −0.011）；即 2/3 seeds 满分。homogeneous **通过了 blind 多数票指标，但未达到 3/3 seed 一致**。
  - 观察：统一边类型后，ab-DoS（15:23/15:29，n≈3856）和 Brute 的 margin 明显变薄；homogeneous 仍能抓 Scan/常规 DoS/Brute（多数票），但不能稳定覆盖全部攻击窗。
- **no_service**：
  - 所有攻击窗 TP（含 Brute），但正常 padding 窗出现 FP：v4 10:46、10:50、15:20、15:24（mar 仅 +0.0004–+0.0015，票数 2/3）；v7 13:39（mar +0.0034，票数 2/3）；v8 seed2027 15:32（mar +0.00015）。阈值很小（0.0088–0.044），正常窗与 cal 窗分数差极薄。
  - 说明去除 service 节点/边后，host/flow 结构分数对正常窗的判别边界不稳，FP 比 full hetero 多。
- **no_host**：
  - victim4/victim7 均漏 `attack_ab` 15:23/15:29 ab-DoS（v4 struct 0.101 vs thr 0.142，mar −0.041，票数 1/3；v7 struct 0.098 vs thr 0.136，mar −0.038，票数 0/3）；其余 Scan/Brute/常规 DoS 可检出。
  - victim8 多数票 3/0/0/2，但 seed3407 在正常窗 15:36 有 FP（mar +0.0093）。
  - 说明 flow→service 单关系对 ab-DoS 的结构变化不够敏感，且 FPs 稳定性不如 full hetero。
- **full hetero**：所有 3 个目标的 base+ab/base 攻击窗 3/3 seeds 全中、正常 padding 0 FP；Brute raw margin 0.16–0.21、ab-DoS raw margin 0.12–0.13，均明显大于 0。
- **warm-up**：所有变体在 campaign 首窗仍会告警：v4 两 campaign 各 3/3；v7 homogeneous/no_service 2/3、no_host 3/3；v8 三个变体均 3/3。首窗跳过仍然必需（与 §8.7 一致）。

### 9.4 结论：hetero 是否胜出？是否胜过简单基线？

1. **full hetero 相对三个图消融有优势（dev 更明显）**：
   - victim4/victim7 上 full hetero 是唯一 0 FP / 0 FN 且 3 seeds 一致的图模型；homogeneous 与 no_host 都漏 ab-DoS（DoS recall 0.5），no_service 虽全中但有 4/1 个正常 padding FP。
   - victim8 盲测上三个消融的**多数票**都为 3/0/0/2，但 full hetero 是 3/3 seeds 一致；homogeneous/no_service/no_host 各有一个 seed 出现漏检或 FP。也就是说，hetero 在 seed 稳健性上优于消融，但差异主要体现在 dev 和少数 seed 上。
2. **异质性未被证明是必要的**：**homogeneous 在 victim8 盲测多数票上同样通过 3/0/0/2**（且 Scan、Brute、DoS 多数票 recall 均 1.0）。因此不能声称“必须使用异构图”；只能说在本 dev 设置下 full hetero 比 homogeneous/no_service/no_host 更稳（尤其 ab-DoS 与正常窗 FP 控制），盲测多数票不能区分。
3. **没有任何图变体超过简单计数基线**：full hetero 与 `n > max_cal n`、`n_hosts > max_cal`、`n_src_hosts > max_cal` 在三个目标上计数完全相同（6/0/0/4、6/0/0/3、3/0/0/2）；homogeneous/no_service/no_host 在 dev 上更差，在 victim8 多数票上也仅打平。即：**hetero 相对图消融的微弱优势，不等于相对简单规则的优势**；简单计数基线仍是当前数据上的天花板。
4. **建议**：异质性消融可以作为“full hetero 比去掉 host/service/异质性更稳定”的辅助证据写入论文/中期，但必须同时报告：(a) homogeneous 盲测多数票通过；(b) 简单 n/hosts/src_hosts 规则与 full hetero 同分；(c) 当前无 `attack_slow`、victim8 仅 3 个攻击窗、暴力/DoS 的 n 与 host 数均与正常有微小但可利用的差异。若按 docs/70 的 dev gate（Brute 独立于 n-only）执行，结论仍是 no-go；主线建议维持 GNN 攻击类型识别 + 冻结 AE v2.1 门控，VGAE 作为结构新颖性/异质性消融结果。

### 9.5 文件与复现

- `lab/vgae_ablation_hetero.py`：调用 `lab/vgae_anomaly_proto.py` 的建图/特征工具，新增 generic VGAE、homogeneous 折叠、no_service/no_host 图改造、3 seeds 训练/阈值/计数/recall/AUC/warm-up，输出含 full hetero 与简单基线的 reference。
- `results/vgae_ablation_hetero.json`：本消融全部结果（`victims.<v>.modes.{homogeneous,no_service,no_host}`，逐 seed/逐窗/逐关系分数、warm-up、`summary` 对照表；`reference.full_hetero`、`reference.simple_baselines`、`ae_v21_ext_reference`）。
- `docs/68-vgae-prototype-notes.md`：§9 本文；§8 为 30-min 主结果与 victim8 盲测，未改。
- 复现（三个目标可并行；本次 15:47:57–15:50:31 三进程并行，约 2.5 min）：

```bash
.venv/bin/python lab/vgae_ablation_hetero.py --victims victim4 victim7 victim8 \
  --out results/vgae_ablation_hetero.json
```

- 本次 `campaigns`：v4/v7 = base+ab；v8 = base（`_attack_ab`/`_attack_slow` 尚未生成）。CICIDS pretrain 未用于本消融；victim8 未调参；未改 README/HANDOVER/docs55–67。

---

## 10. 多主机正常背景下的“打破简单基线”实验：victim6（2026-12-28 16:36–16:40）

状态：**victim6 多主机实验完成**；使用 `new_machine6_normal_ext` + **仅** `new_machine6_multi_attack`（旧单主机 `new_machine6_attack` / `new_machine6_attack_ext` 不加载）；协议与 §8/§9 相同（20 train / 10 cal、每 campaign 首窗跳过、threshold=max(cal)、无 n 规则、3 seeds、200 epochs、target-only 无 pretrain、未在 victim6 上调参）。脚本 `lab/vgae_multihost_ablation.py`；结果 `results/vgae_multihost_ablation.json`。

### 10.1 数据实际情况与口径

- `new_machine6_normal_ext`：31 窗 / 4,444 flow（15:59–16:29）。**实际仅 2 个 benign source host**：normal6 `192.168.64.14` + lab-attacker `192.168.64.3`（benign HTTP/iperf）；normal4/7/8 loops 因 sed 目标错误未出现在 capture 中（不是 5 个 source hosts）。train source 集 = cal source 集 = `{192.168.64.14, 192.168.64.3}`；train hosts = `{.13, .14, .3}`。
- 过滤：`--min-normal-flows 60` 丢弃首窗 **15:59（51 flow，3 source、7 service 的 partial/启动窗）**；剩 30 窗 → **train 16:00–16:19（20） / cal 16:20–16:29（10）**；scaler 仅用 train。
- `new_machine6_multi_attack`（6 窗）：**16:30 warm-up n=58**；16:31 normal n=134；16:32 Scan n=1192（1,099 攻击 flow）；16:33 **Scan 3 + Brute 81** n=149；16:34 DoS hping3 n=3111（3,033 攻击 flow）；**16:35 残留 DoS 7 flow** n=156（数据标签 `y=2`，因此按 docs/70 口径 16:35 是**攻击窗**，不是正常 padding）。
- 攻击 source 全为 `.3`（Scan 1099、Brute 84、DoS 3033、16:35 残留 7）；攻击窗 `n_src_hosts=2`、`n_hosts=3`、`n_new_src_hosts=0` —— 与正常背景完全相同。**16:35 的标签与 lead 描述的 “16:35 normal” 不一致；本文主结果按数据标签（4 个攻击窗 + 16:31 一个正常 padding），同时给出 16:35 视为正常 padding 的敏感性（§10.4）。**

### 10.2 简单基线（max(cal) 阈值；alert = 严格大于）

阈值与结果（主口径：16:35 为攻击窗）：

| 简单基线 | cal max / 阈值 | 攻击窗命中 | 主口径 TP/FP/FN/TN | 16:35 视为正常（敏感性） |
|---|---:|---|---:|---:|
| `n`（flow 数） | 170 | 16:32(1192)、16:34(3111)；漏 16:33(149)、16:35(156) | **2/0/2/1** | 2/0/1/2 |
| `n_hosts` | 3 | 全部 H=3，不漏不增 | **0/0/4/1** | 0/0/3/2 |
| `n_src_hosts` | 2 | 全部 src=2 | **0/0/4/1** | 0/0/3/2 |
| `n_new_src_hosts`（train source 参照） | 0 | 全部 0 | **0/0/4/1** | 0/0/3/2 |
| `n_new_src_hosts_allnormal` | 0 | 全部 0 | **0/0/4/1** | 0/0/3/2 |
| `n_new_hosts` | 0 | 全部 0 | **0/0/4/1** | 0/0/3/2 |
| `n_services` | 4 | 16:32(1026)；其余 S=4 | **1/0/3/1** | 1/0/2/2 |
| `port22_flows` | 9 | 16:33(23，含 17 条 hydra SSH)；16:32=9 不严格大于 | **1/0/3/1** | 1/0/2/2 |
| `port22_share` | 0.053333 | 16:33(0.154)；其余约 0.003–0.052 | **1/0/3/1** | 1/0/2/2 |

- **host / 新源主机基线全部失效**：benign `.3` 已在正常背景中，攻击无需新增 host/source；`n_hosts=3`、`n_src_hosts=2`、`n_new_src_hosts=0` 在所有评估窗不变。
- **没有任何单一简单基线覆盖全部攻击类型**：`n` 抓 Scan+常规 DoS（2 TP）但漏 Brute 与 16:35 残留；`n_services` 只抓 Scan；`port22` 只抓 16:33（Brute，同时该窗还有 3 条 Scan）；host/新源 0 TP。最大简单基线 TP=2。

### 10.3 图模型消融结果（主口径：数据标签，16:35 为攻击窗）

| 变体 | 主口径 majority（逐 seed） | per-attack recall（Scan / Brute / DoS） | 16:35 视为正常 majority（逐 seed） |
|---|---|---|---|
| **full hetero** | **3/0/1/1** `[3/0/1/1, 3/0/1/1, 2/0/2/1]` | Scan 1.0；Brute 1.0；DoS 0.5 | **3/0/0/2** `[3/0/0/2, 3/0/0/2, 2/0/1/2]` |
| **homogeneous** | 2/0/2/1 `[2/0/2/1 ×3]` | Scan 0.5；Brute **0.0**；DoS 0.5 | 1/1/2/1 `[1/1/2/1 ×3]` |
| **no_service** | 2/0/2/1 `[0/0/4/1, 3/1/1/0, 2/0/2/1]` | Scan 0.5；Brute **0.0**；DoS 0.5 | 2/0/1/2 `[0/0/3/2, 3/1/0/1, 2/0/1/2]` |
| **no_host** | 3/0/1/1 `[3/1/1/0, 3/0/1/1, 3/0/1/1]` | Scan 1.0；Brute 1.0；DoS 0.5 | 3/0/0/2 `[3/1/0/1, 3/0/0/2, 3/0/0/2]` |
| 简单 `n` | 2/0/2/1 | Scan 0.5；Brute 0.0；DoS 0.5 | 2/0/1/2 |
| 简单 `n_hosts` / `n_src_hosts` / `n_new_src_hosts` | 0/0/4/1 | 全 0 | 0/0/3/2 |
| 简单 `n_services` / `port22` | 1/0/3/1 | Scan 0.5 / Brute 1.0 | 1/0/2/2 |

**full hetero 逐窗**（3 seeds 平均 struct / 各 seed margin / 票数）：

| 时间 | n | 真值 | 3-seed 平均 struct | 阈值（seed 均值） | margins（42 / 2027 / 3407） | 票数 | 警报 |
|---|---:|---|---:|---:|---|---:|---|
| 16:31 | 134 | 正常 | 0.1615 | 0.1641 | −0.0026 / −0.0140 / −0.0177 | 0 | 否（**margin 很薄**） |
| 16:32 | 1192 | Scan | 0.5521 | 0.1641 | +0.3879 / +1.0948 / +0.4361 | 3 | 是 |
| 16:33 | 149 | Scan 3 + Brute 81 | 0.1758 | 0.1641 | **+0.0117 / +0.0039 / −0.0001** | **2** | 是（seed3407 漏，差 0.0001） |
| 16:34 | 3111 | DoS | 0.3959 | 0.1641 | +0.2318 / +0.1663 / +0.2386 | 3 | 是 |
| 16:35 | 156 | DoS 残留 7 | 0.1599 | 0.1641 | −0.0042 / −0.0190 / −0.0208 | 0 | 否（漏） |

- **full hetero 抓到了 Scan、Brute、16:34 DoS，0 FP**；per-seed [3/0/1/1, 3/0/1/1, 2/0/2/1]。唯一 TP 缺失是 16:35 的 7-flow 残留 DoS；若按 lead 口径把它当正常 padding，则 majority **3/0/0/2**（seed42/2027 3/0/0/2，seed3407 2/0/1/2）。
- **homogeneous 明确更差**：抓 16:32 与 16:35，但漏 **16:33 Brute**（margins −0.067/−0.055/−0.041）与 **16:34 主 DoS**（−0.071/−0.095/−0.118）；Brute recall 0.0；16:35 反而报警。16:35 视为正常时 homogeneous 为 1/1/2/1。统一节点/边后，Brute 与 DoS 的结构信号被抹平。
- **no_service 不稳定**：逐 seed 0/0/4/1、3/1/1/0（16:31 正常窗 FP margin +0.008）、2/0/2/1；阈值附近 margin 仅 ±0.02；没有稳定抓住 Brute。
- **no_host 很接近 full hetero**：主口径 majority 同为 3/0/1/1，但 seed42 在 16:31 正常窗有 FP（margin +0.0131，票数 1/3）；16:35 视为正常时 majority 3/0/0/2（seed42 3/1/0/1）。其 16:33 Brute margins 为 +0.046/+0.015/+0.006，比 full hetero 的 +0.0117/+0.0039/−0.0001 更宽，但以正常窗 FP 为代价。full hetero 与 no_host 的差距是**seed 稳定性/FP 控制**，不是大幅 TP 差异。
- warm-up：所有模式 16:30 均 3/3 seeds 告警；首窗跳过仍然必需。

### 10.4 结论（是否打破了简单基线？）

1. **host / 新源主机基线确实被打破**：`n_hosts`、`n_src_hosts`、`n_new_src_hosts`、`n_new_hosts` 全部 0 TP（H=3、src=2、new_src=0 在所有评估窗不变）；`n_services`/`port22` 各自只能抓一类攻击。
2. **full hetero 相对简单基线有增量（本次实验的核心正信号）**：主口径 full hetero **3/0/1/1**，高于任何单一简单基线（最高 `n` 2/0/2/1、`port22`/`n_services` 1/0/3/1、host/新源 0/0/4/1）；它同时检出 **Scan + Brute + 16:34 DoS**，而 `n` 漏 Brute、`port22` 漏 Scan/DoS、`n_services` 漏 Brute/DoS、host/新源全漏。16:35 视为正常时 full hetero 3/0/0/2，`n` 2/0/1/2，homogeneous 1/1/2/1，no_service 2/0/1/2，no_host 3/0/0/2。**没有单一简单基线能在同时抓住 Brute 与 Scan/DoS 的同时保持 0 FP。**
3. **异质性相对 homogeneous/no_service 有明确优势**：homogeneous 完全漏 Brute 且漏 16:34 主 DoS（Brute recall 0.0，DoS 0.5）；no_service 逐 seed 不稳定并有正常窗 FP；full hetero 三个攻击类型都能抓（主口径 Brute/Scan 1.0，DoS 0.5）。**但 no_host 几乎追平**（主口径 majority 同为 3/0/1/1、16:35-normal 同为 3/0/0/2；只多 seed42 的一次正常窗 FP，且 Brute margins 更宽），因此不能说“必须 full hetero”；更准确是：**去掉 host 会损失正常窗稳定性/FP 控制，去掉 service 或异质性会漏 Brute 与主 DoS**。
4. **重要保留/薄边界**：
   - full hetero 的 Brute margin 很薄（+0.0117/+0.0039/−0.0001；seed3407 漏，靠 2/3 多数票）；16:31 正常窗 margin 也很薄（−0.0026/−0.0140/−0.0177）；阈值/正常化稍有漂移就可能 FP/FN。**不是稳健的大 margin 胜出**；
   - 16:35 有 7 条残留 DoS flow，数据标签为攻击，full hetero 漏；如果按 lead 口径视为正常 padding 则 full hetero 3/0/0/2；无论哪种口径，full hetero 的 TP 都高于任何单一简单基线；
   - 评估窗仅 5 个（4 攻击 + 1 正常 padding；或 3 攻击 + 2 正常），victim6 单一目标/单一 campaign；old single-host campaigns 被按要求排除；未在 victim6 调参；
   - `n` 仍能抓 Scan+DoS（2 TP）；若任务只关心这两类，`n` 足够；增量主要在 **Brute**（17→81 flow，n=149<正常 max 170）以及同时覆盖三类攻击。
5. **建议**：可作为“多主机正常背景、host/新源基线失效时 full hetero 相对简单基线有增量”的**首个正证据**写入中期/论文，但应同时报告：no_host 近似持平、Brute/正常 margin 很薄、16:35 标签口径、5 个评估窗、单一 victim6；下一步应换新目标/新 multi-host 正常背景（确认 benign attacker 已在 source 集）重复 2–3 个 campaign，并预先冻结 16:35 的 afterglow 处理规则，验证 Brute 的薄 margin 是否可复现。不要仅凭本次结果把 VGAE 提升为唯一主异常检测器；冻结 AE v2.1 与 GNN 类型识别主线仍保留。

### 10.5 文件与复现

- `lab/vgae_multihost_ablation.py`：显式 campaign 加载（只 `new_machine6_multi_attack`）、min-flow 过滤（victim6 用 60 丢弃 15:59 partial）、full hetero + homogeneous/no_service/no_host、简单基线（n/n_hosts/n_src_hosts/n_new_src_hosts/n_new_hosts/n_services/port22_flows/port22_share）、阈值 max(cal)、3 seeds；
- `results/vgae_multihost_ablation.json`：全部逐窗/逐 seed 结果与 `sensitivity_16_35_as_normal`；
- `docs/68-vgae-prototype-notes.md`：§10 本文；§8/§9 未改；
- 复现（本次 16:36:27–16:40:18，约 3 min 50 s）：

```bash
.venv/bin/python lab/vgae_multihost_ablation.py \
  --victim victim6 --normal-tag new_machine6_normal_ext \
  --campaigns new_machine6_multi_attack --min-normal-flows 60 \
  --epochs 200 --seeds 42 2027 3407 \
  --out results/vgae_multihost_ablation.json
```

- 未改 README/HANDOVER/docs55–67；未使用旧单主机 victim6 campaigns；victim8 未参与本轮。

---

## 11. 多主机复现实验：victim7（2026-12-28 17:20–17:25）

状态：**victim7 多主机复现完成**；仅使用 `new_machine7_multi_normal_predictions.csv` 与 `new_machine7_multi_attack_predictions.csv`（旧单主机 `new_machine7_attack*` 全部不加载）；与 §10 完全相同的冻结配置/协议：20 train / 10 cal、首窗跳过、threshold=max(cal)、无 n 规则、3 seeds、200 epochs、target-only 无 pretrain、未调参。脚本复用 `lab/vgae_multihost_ablation.py`；结果 `results/vgae_multihost_victim7.json`。

### 11.1 数据与 split

- `new_machine7_multi_normal`：31 窗 / 10,077 flow（16:43–17:13）；benign source = `.10/.14/.16/.18/.3`（5 个，攻击者 `.3` 已在正常背景）；首窗 16:43 含 6 source（含 `.15` 11 flow）与 11 service 的启动瞬态。
- 过滤：`--min-normal-flows 60` 丢弃末窗 **17:13（48 flow）**；剩 30 窗 → **train 16:43–17:02（20） / cal 17:03–17:12（10）**；scaler 仅用 train。train/cal 的 source 集（含首窗瞬态 `.15`）= `{.10, .14, .15, .16, .18, .3}`；攻击 source = `{.10, .14, .16, .18, .3}`。
- `new_machine7_multi_attack`（6 窗）：**17:14 warm-up n=221**；17:15 normal n=336；17:16 Scan n=1314（1,052 攻击 flow）；17:17 **Scan 7 + Brute 45** n=362；17:18 DoS n=3309（3,006 攻击 flow）；17:19 normal n=343。攻击 source 全为 `.3`。
- 评估窗：17:15、17:19 正常（2 TN 候选）+ 17:16、17:17、17:18 攻击（3 个），共 5 窗。攻击窗 `n_new_src_hosts=0`、`n_src_hosts=5`、`n_hosts=6`，与正常背景相同；**host / 新源主机基线全部失效**。

### 11.2 简单基线（max(cal) 阈值，严格大于）

| 简单基线 | 阈值（cal max） | 攻击窗命中 | TP/FP/FN/TN | per-attack recall |
|---|---:|---|---:|---|
| **`n`（flow 数）** | **355** | **17:16(1314)、17:17(362，>355 仅 7 条)、17:18(3309)** | **3/0/0/2** | **Scan 1.0 / Brute 1.0 / DoS 1.0** |
| `n_hosts` | 6 | 全部 H=6 | 0/0/3/2 | 全 0 |
| `n_src_hosts` | 5 | 全部 src=5 | 0/0/3/2 | 全 0 |
| `n_new_src_hosts`（train 参照） | 0 | 全部 0 | 0/0/3/2 | 全 0 |
| `n_new_src_hosts_allnormal` | 0 | 全部 0 | 0/0/3/2 | 全 0 |
| `n_new_hosts` | 0 | 全部 0 | 0/0/3/2 | 全 0 |
| `n_services` | 4 | 17:16(1026) | 1/0/2/2 | Scan 0.5；Brute/DoS 0 |
| `port22_flows` | 31 | 17:17(47) | 1/0/2/2 | Brute 1.0；Scan 0.5；DoS 0 |
| `port22_share` | 0.090032 | 17:17(0.1298)；**17:19 normal(0.090379) 误报** | 1/1/2/1 | Brute 1.0；Scan 0.5；DoS 0 |

- **关键差异（vs victim6）**：victim7 的 Brute 窗 `n=362`，**仅比 cal max n=355 高 7 条**，因此简单 `n` 规则把 Scan、Brute、DoS 全抓了（3/0/0/2）；victim6 的 Brute 窗 n=149 低于 cal max 170，`n` 漏 Brute。**victim6 中“full hetero 的 TP 高于简单 n”的增量在 victim7 没有复现：`n` 与 full hetero 的多数票计数完全相同（3/0/0/2）。**
- `n_hosts` / `n_src_hosts` / `n_new_src_hosts` / `n_new_hosts` 仍全部 0 TP（benign `.3` 已在正常背景）；`n_services`、`port22_flows` 各只抓一类；`port22_share` 还多 1 个正常窗 FP（17:19，margin +0.00035）。

### 11.3 图模型消融（3 seeds，threshold=max(cal)）

| 变体 | majority（逐 seed） | per-attack recall（Scan / Brute / DoS） | 备注 |
|---|---|---|---|
| **full hetero** | **3/0/0/2** `[3/0/0/2, 2/0/1/2, 3/0/0/2]` | **1.0 / 1.0 / 1.0** | AUC 1.0；2/3 seeds 满分，seed2027 漏 17:17 |
| homogeneous | 2/0/1/2 `[2/0/1/2 ×3]` | 0.5 / **0.0** / 1.0 | 漏 17:17（Brute+Scan）；AUC 0.667 |
| no_service | 2/0/1/2 `[2/0/1/2, 3/1/0/1, 2/0/1/2]` | 0.5 / **0.0** / 1.0 | seed2027 在正常 17:19 有 FP；seed 间不稳 |
| no_host | 3/0/0/2 `[3/1/0/1, 3/0/0/2, 3/0/0/2]` | **1.0 / 1.0 / 1.0** | seed42 在正常 17:15 有 FP（margin +0.0003）；Brute 3/3 seeds 命中 |
| simple `n` | **3/0/0/2** | 1.0 / 1.0 / 1.0 | 确定性规则；17:17 margin 仅 +7 flow |

**full hetero 逐窗**（3 seeds 平均 struct / per-seed margin / 票数）：

| 时间 | n | 真值 | 3-seed 平均 struct | 阈值（3 seed 均值） | per-seed margin（42 / 2027 / 3407） | 票数 | 警报 |
|---|---:|---|---:|---:|---|---:|---|
| 17:14 | 221 | warm-up，跳过 | — | — | — | 3/3 | 是（跳过） |
| 17:15 | 336 | 正常 | 0.1634 | 0.1722 | −0.0055 / −0.0090 / −0.0049 | 0 | 否（margin 很薄） |
| 17:16 | 1314 | Scan | 0.6401 | 0.1722 | +0.4712 / +0.7026 / +0.4188 | 3 | 是 |
| 17:17 | 362 | Scan 7 + Brute 45 | 0.1695 | 0.1722 | **+0.0006 / −0.0044 / +0.0012** | **2** | 是（seed2027 漏；margin 极薄） |
| 17:18 | 3309 | DoS | 0.4692 | 0.1722 | +0.3002 / +0.2607 / +0.2632 | 3 | 是 |
| 17:19 | 343 | 正常 | 0.1641 | 0.1722 | −0.0049 / −0.0102 / −0.0091 | 0 | 否（margin 很薄） |

- full hetero 的 17:17 Brute 窗 margin 仅 +0.0006（seed2027 −0.0044，靠 2/3 多数票）；正常窗 margin −0.005 左右，边界极薄。
- 表中阈值为 3 seed 均值；实际每 seed 阈值分别为 0.1689 / 0.1767 / 0.1710，margin 按各 seed 自己的阈值分别计算后列出。
- homogeneous 与 no_service 都漏 **17:17（Brute+Scan）**，Brute recall 0.0；full hetero 在多数票上仍优于二者。
- no_host 在 victim7 上反而**所有 3 seeds 都抓到 17:17 Brute**（margins +0.0102/+0.0039/+0.0011；票数 3），但 seed42 在正常 17:15 报 FP（+0.0003）；多数票计数与 full hetero 相同（3/0/0/2）。**full hetero vs no_host 仍是 FP/seed 稳定性 vs Brute 逐 seed recall 的取舍，没有明显赢家。**
- warm-up：所有四个模式 17:14 均 3/3 告警；首窗跳过仍必需。

### 11.4 结论：victim6 结果复现了吗？

1. **复现了的部分**：
   - host / 新源主机基线在 victim7 上同样全失效（`n_hosts`、`n_src_hosts`、`n_new_src_hosts`、`n_new_hosts` 全部 0 TP；benign `.3` 已在 source 集）；
   - `n_services` 只抓 Scan、`port22` 只抓 Brute、`port22_share` 还带 1 个正常窗 FP；
   - **full hetero 的多数票 3/0/0/2、Scan/Brute/DoS 全 1.0、0 FP**；homogeneous 与 no_service 均漏 17:17（Brute+Scan，2/0/1/2，Brute recall 0.0）→ **full hetero 相对 homogeneous/no_service 的优势复现**；
   - no_host 再次接近 full hetero（多数票同为 3/0/0/2），并再次以正常窗 FP 为代价（victim7 seed42 17:15）；full hetero 0 FP，但 Brute seed 票 2/3 vs no_host 3/3。
2. **没有复现的部分（关键）**：
   - **victim6 的“full hetero 3 TP > 简单 n 2 TP”没有复现**。victim7 的 Brute 窗 n=362 **恰好高于** cal max n=355（+7 flow），简单 `n` 规则得到 **3/0/0/2**，与 full hetero 多数票完全相同，而且是确定性的（full hetero 只有 2/3 seeds 满分，17:17 margin 仅 +0.0006）。
   - 因此 victim6 中 full hetero 高于简单 `n` 的增量，依赖于“Brute 窗 n 低于正常 cal max”这一数据条件（victim6: 149<170）；在 victim7 中该条件不成立，增量消失。**不能说 full hetero 稳定超过简单 n 规则。**
3. **复现后的整体判断**：
   - 多主机实验**支持**：host/新源基线失效；full hetero 优于 homogeneous/no_service 与 `n_services`/`port22`/host 类单统计基线；
   - 多主机实验**不支持**：full hetero 稳定优于简单 `n`；对 no_host 无明确优势；
   - **victim6 的正信号是脆弱的**：仅当攻击窗 n 不高于正常 max 时 full hetero 才显示相对 `n` 的增量；victim7 中 Brute n=362>355，`n` 直接打平。两轮合计仍只有 2 个 victim、每轮 3–4 个攻击窗、正常 margin 与 Brute margin 均 <0.01，不能形成稳健的“GNN 超过简单基线”结论。
   - 建议：若论文/中期要主张多主机增量，需预先构造 **n 与 host/service/port22 计数均不越界** 的攻击（例如把 Brute 流量压低/分散到不增加 n 的方式，或选正常 n 更高的背景），并预注册 afterglow 处理；当前证据只足以作为“有限、条件性的正信号”，不足以推翻“简单计数基线仍是 ceiling”的总体结论。主线仍建议 GNN 攻击类型识别 + 冻结 AE v2.1 门控。

### 11.5 文件与复现

- `results/vgae_multihost_victim7.json`：victim7 多主机全部结果（逐窗/逐 seed、简单基线阈值与 rows、per-type recall、AUC、warm-up、reference sets）。
- `lab/vgae_multihost_ablation.py`：复用同一脚本，参数 `--victim victim7 --normal-tag new_machine7_multi_normal --campaigns new_machine7_multi_attack --min-normal-flows 60 --out results/vgae_multihost_victim7.json`；旧单主机 `new_machine7_attack*` 未加载。
- `docs/68-vgae-prototype-notes.md`：§11 本文；§8–§10 未改。
- 复现（本次 17:20:38–17:25:42，约 5 min 4 s）：

```bash
.venv/bin/python lab/vgae_multihost_ablation.py \
  --victim victim7 --normal-tag new_machine7_multi_normal \
  --campaigns new_machine7_multi_attack --min-normal-flows 60 \
  --epochs 200 --seeds 42 2027 3407 \
  --out results/vgae_multihost_victim7.json
```

- 未改 README/HANDOVER/docs55–67；未使用旧单主机 victim7 campaigns；未在 victim7 上调参。
