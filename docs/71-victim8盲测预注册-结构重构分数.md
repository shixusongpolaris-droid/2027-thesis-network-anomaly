# victim8 盲测预注册：VGAE structure-only 图级分数

日期：2026-12-28 14:30（在 victim8 正常 capture 尚未完成、攻击尚未开始时写）  
目的：按 docs/70 的盲测原则，先把结构重构分数固定下来，再看 victim8 结果；不在 victim8 上调参。

## 1. 数据（预注册）

- victim8 `192.168.64.17` / normal8 `192.168.64.18`，新 MAC `.63/.64`；
- 30 分钟纯正常基线：`new_machine8_normal_ext`（约 14:29–14:59）；
  - 前 20 窗训练、后 10 窗校准（chronological，不随机打乱）；
- 攻击：`new_machine8_attack`（hping3 SYN DoS，约 15:00 后）；如时间允许再加 `new_machine8_attack_ab`；
  - 每个攻击 capture 的**第一个窗口**作为 warm-up，不进评估；
  - attack labels 只用于评估。
- 不使用目标攻击标签、不使用 CICIDS 攻击标签；无 n 规则、无 high_count 规则。

## 2. 预注册的主分数

- **primary = structure-only**：VGAE 结构重构加权分数：
  `struct = 0.15*BCE(flow_from_host) + 0.15*BCE(flow_to_host) + 0.50*BCE(flow_uses) + 0.20*BCE(host_talks_to)`
  - 每个 BCE = 0.5*(正边 BCE + 2×负采样边 BCE 的均值)；
  - 0.15/0.15/0.50/0.20 为 docs/68 的**dev 选定**权重；本文件只做预注册，不声称 pre-selected before dev。
- **阈值**：每 seed 用自己的 `max(calibration graph scores)`（10 个校准窗）；`alert = score > threshold`。
- **seed**：42 / 2027 / 3407；报告每 seed 与多数投票。
- 3 seeds 的模型配置与 docs/68 相同：hidden=64, latent=24, layers=2, epochs=200, lr=3e-3, wd=1e-4, node_mask=0.20, feat_mask=0.15, edge_drop=0.20, kl_weight=0.10, neg_k_train=1, neg_k_score=2, score_seed=12345。
- 目标 Normal 训练窗标准化；不将原始 IP 作为特征；host/service 特征是拓扑统计。

## 3. 通过标准（go/no-go）

- **dev 复验**（victim4/victim7 30min ext + 新 attack）：
  - 30min 正常图 20 train/10 cal；
  - structure-only 在每个目标上 0 FP、0 FN（至少 3/3 攻击窗，含 Brute）；
  - 不靠 n 规则/窗口规模规则；
- **blind victim8**：
  - 固定上述配置，不在 victim8 上改权重/阈值/模型；
  - 若 victim8 满足 3/3 攻击窗 + 0 误报（或至少不差于 AE v2.1）→ GNN 异常检测有资格进入主结果；
  - 若 victim8 失败，不调参复用 victim8；换 victim9 或回到 fallback（GNN 类型识别 + AE 门控）。
- 同时跑 **AE v2.1 同数据 30min recipe** 作为对照（需要重新按 20/10 正常窗训练/校准）；若只用旧 10min 结果，要标注不可直接比较。
- 另报简单图统计基线（源主机数、service 数、最大 service degree/熵、端口 22 占比）防止把规则误当 GNN 贡献。

## 4. 风险

- structure-only 是 dev 事后选出的；本预注册只能保证**victim8 不被用来调参**，不能消除选择偏差；
- 30min 正常仍只有 30 个图；10 个校准窗的 max 阈值有噪声；
- warm-up 首窗结构分数会报（docs/68）；仍依赖 1 窗 warm-up；
- 如果 victim8 通过，仍需更多目标/更多正常窗才可称稳健。
