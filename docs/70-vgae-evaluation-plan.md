# 路线1：graph-level normal-only VGAE 评估计划（victim4/7 开发，victim8 盲测）

日期：2026-12-28  
状态：待执行。不修改冻结的 AE v2.1（`anomaly-v2.1-frozen`）。  
范围：用 `lab/vgae_anomaly_proto.py` 的 graph-level VGAE，在 victim4/victim7 的 30 分钟正常基线上开发与消融，在 victim8 上盲测；对照冻结 AE v2.1 与 docs/67 的 GAE pilot。本文只定义评估口径，不是结果报告。

## 0. 现状（先看，避免重复旧坑）

| 方法（10-min 数据） | victim4 TP/FP/FN/TN | victim7 TP/FP/FN/TN | 备注 |
|---|---:|---:|---|
| 冻结 AE v2.1 | 3/0/0/2 | 3/0/0/1 | 99 维 flow AE；跳首窗 |
| GAE target-only / +CICIDS / full-mask | 2/0/1/1 | 2/0/1/1 | docs/67；均漏 Brute |
| VGAE 原型 full（预声明等权 feat+struct+KL） | 2/0/1/2 | 2/0/1/1 | 漏 Brute |
| VGAE 原型 struct（原型 `working_score`） | 3/0/0/2 | 3/0/0/1 | 抓到 Brute；warm-up 正常窗会告警 |
| VGAE 原型 KL 单独 | 0/0/3/2 | 0/0/3/1 | 不可用 |

- 原型口径：200 epochs、seeds 42/2027/3407、7 train/4 cal、阈值=`max(4 个 cal 窗口分数)`、训练时 mask+edge drop；结果在 `/tmp/vgae_anomaly_proto.json`（临时），**尚未在 30-min 基线上复跑**。
- `full` 是代码里预声明的等权组合，`struct` 被原型设为 `working_score`；两者在 dev 上结论不同——**victim8 前必须正式选定并冻结 primary**，不能把 dev 选择当作预注册结论。`struct` 还会报 warm-up 正常窗：v4 10:45=3.56>2.08，v7 13:35=3.59>2.38。
- 数据：victim4/7 正常各 11 个 1-min 窗（10 分钟）；攻击采集 6/5 窗，跳首窗后各 3 个攻击窗（Scan 1024、Brute 17、DoS 3000 flow）+ 2/1 个正常 padding 窗。30-min 扩展采集中（`lab/run_normal_extended.py`）。CICIDS2017 有 1,934 个纯正常窗但尚未建图（docs/69）。
- 实现提醒：`vgae_anomaly_proto.py` 当前硬编码 `TRAIN_WINDOWS=7`、`CAL_WINDOWS=4`、断言 11 窗、只读单个 attack CSV、window key 只有 `HH:MM`；30-min + 多 campaign 前先改。

## 1. 数据划分与防泄漏

**正常图（train / calibration）**

- [ ] 主实验用 30-min 扩展正常 capture（目标每机约 29–30 个完整 1-min 窗）；旧 10-min 只作历史对照，**不**与新 30-min 拼接（除非证明两段不重叠；即便合并也只作 sensitivity，防止同一前缀窗重复计入）。
- [ ] 首窗（冷启动/可能不完整）与末窗（不完整）处理写死；建议都不进 train/cal；若保留，AE 与 VGAE 必须完全同窗。
- [ ] 按时间顺序切：train≈前 2/3（约 20 窗），cal≈后 1/3（约 9 窗）；**不随机打乱**。cal 只用于定阈值，不参与训练/选模。
- [ ] flow/host/service 的 scaler 只用 train normal 拟合；不用 cal、不用 attack capture、不用其它 victim；clip 固定（原型 ±8）。
- [ ] 23 维因果历史特征依赖过去 15/60 分钟：核对 30-min 扩展起点是否预热；与 AE/v2.1 同口径。若前 15–60 分钟是冷启动，不事后挑窗。
- [ ] split（路径、完整窗口时间、flow 数、n、哈希）写入配置；AE 与 VGAE 共用同一窗口列表。

**攻击窗（只作评估）**

- [ ] 攻击 capture 中所有窗（含 pre/post 正常 padding）都是评估窗；首个 warm-up 窗单列、不进混淆矩阵。
- [ ] 绝不把 attack capture 里的正常 padding 窗、或其它 victim 的窗，混入 train/cal。
- [ ] 多 campaign 时每个 campaign 各自跳首窗；用完整 datetime 作 key，不用 `HH:MM`。

**不泄漏红线**

- [ ] 攻击标签（`y`/`label`/`y4`）、attacker IP、schedule 不进入：训练损失、早停、scaler、阈值、maxn、图构造/剪枝、特征/分量选择、阈值规则选择。
- [ ] 测试图不得按标签删除 attacker host/service；新 host/service 作为节点出现是部署现实。
- [ ] victim8 的 normal 只用于该机训练/校准（per-victim 正常基线设定，允许）；victim8 的攻击标签和攻击窗在盲测前不得用于任何选择。
- [ ] victim4/7 攻击窗只用于 dev 选择与报告；主模型权重仍只用正常图训练。

## 2. 图级标签（只在评估时生成）

- 窗口 `w` 为异常 ⇔ 窗内存在任一 `y!=0` 的 flow；正常窗 = 无攻击 flow。标签由 flow 级标签聚合，不从分数/n 推断。
- 类型映射：`y=1 Scan`、`y=2 DoS/DDoS`、`y=3 BruteForce`（当前数据）。当前每窗恰 1 类；若多类同窗，per-type recall 对该窗计入每个出现类型，另报 single-type-only 子集。规则先写死。
- 负样本 = attack capture 的 pre/post 正常 padding 窗（如 v4 10:46/10:50、v7 13:39），不是训练数据。train/cal 只能来自正常 capture。
- warm-up：每个 attack campaign 第 1 窗不计入 TP/FP/FN/TN，但单独报其分数与是否告警。采集时攻击前留 1–2 min 正常 padding，保证 warm-up 是正常窗、不会吃掉攻击首窗；攻击后再留 1–2 min 正常窗看 afterglow。
- 窗长固定 1-min、不重叠。不得为了"凑攻击窗"改成 3-min 或重切；更多攻击窗靠更多 campaign/重复。完整 datetime 对齐 pcap、schedule、flow 标签（跨时区/跨日要核）。

## 3. 指标（主/次分明，先写死）

**主指标（按 victim、按 campaign、pooled 都报）**

| 指标 | 定义 | 要求 |
|---|---|---|
| Window TP/FP/FN/TN | TP=攻击窗告警；FP=正常窗告警；FN=攻击窗不告警；TN=正常窗不告警 | 排除 warm-up；v4/v7/v8、每 campaign、pooled 都报；同时报每窗 n 与分数 |
| Per-attack window recall | 被报的攻击窗 / 该类型攻击窗；Scan、BruteForce、DoS/DDoS 分别算 | **Brute 是重点**（17 flow）；100% 才算解决 docs/67 的漏检 |
| Graph-level AUROC / AP | 以预注册主分数 S(w) 排序，窗级二分类；AP 基线=攻击窗占比 | 每 seed 报，再报 3-seed 汇总；每机 3–6 个正窗时只作描述，附全部窗分数/排名，不用 0.99 vs 1.0 声称显著 |
| 分数 margin | 每个攻击/正常窗 S(w)、阈值、S(w)-阈值 | 说明"边界很薄"风险，尤其 Brute 与 warm-up |

**主分数与告警的预注册**

- D1 结束前在 `full` / `struct` / 其它明确组合中选定唯一 primary S(w)，victim8 前冻结；其余分量只作 ablation。
- 阈值规则先固定：建议 `thr = max(cal window scores)`（原型口径，cal 内 0 告警）；`q99 / max×1.05 / mean+2sd / mean+3sd` 只作敏感性报告，不用于最终判定。30-min 后 cal 变多、阈值会变，不能沿用 10-min 阈值。
- 3 seeds（42/2027/3407）聚合固定：多数票（原型）或 3-seed 平均分数（v2.1 风格）；两者都报，但判定只用预注册的一种；不选 seed。
- 分量及 per-relation（flow_from_host、flow_to_host、flow_uses、host_talks_to）分别报 counts/AUROC；KL 单独已 0 TP（10-min），保留为 ablation。

**必须同时报的对照**

- **n-only / size baseline**：只用窗口 flow 数 n 的规则（如 n>max_normal_n、n>2×maxn，maxn 用 30-min train 重算）给同样 counts；报 S(w) 与 n 的相关性。Scan/DoS 的 n 是正常 10–50 倍，AUROC 高可能只是规模；**Brute 窗 n=66/83，与正常同量级**，是检验"图分数有增量"的关键窗。
- **冻结 AE v2.1**：
  - 原冻结结果（10-min 目标基线）：v4 3/0/0/2，v7 3/0/0/1，同窗口列表并排（历史参照）。
  - 必须补 **AE-v2.1-recipe @30min**：CICIDS Normal 30,000 + 目标 Normal 30-min train 窗、99 维、3 seeds、同 split、同 cal 99% 分位、同 v2.1 规则，`max_normal_window_flows` 按 30-min train 重算。
  - 最好补 **target-only AE @30min**（与 VGAE 同为 target-only；docs/66 表明冻结配方的主要贡献来自目标 Normal）。
  - 原型 `baseline_ae_v21` 现在读的是 10-min 结果；30-min 对比必须换成同 split 的重跑值，否则不可比。
- **flow-level 诊断（次）**：若可得节点/flow 分数，报 flow 级 AUROC/AP 与 Brute flow recall@阈值；只用于解释"图分数是否把 17 条 Brute 淹没"。

## 4. 基线与消融（一次只改一个因素；主配置先冻结）

| ID | 运行 | 回答什么 |
|---|---|---|
| B0 | 冻结 AE v2.1 + 上节 30-min 重跑 | 参考/门控 |
| B1 | flow-level masked AE/GAE（无图/无边，99 维，target 30-min） | 去掉结构还剩多少 |
| B2 | graph GAE（docs/67，target-only，30-min） | 去掉变分/结构重构还剩多少 |
| B3 | **graph VGAE（主）** | 主方法 |
| S1 | feature-only vs +structure：VGAE 去边 / 随机重连（保持度）/ flow-only 图 | 结构是否有贡献，排除"只是节点特征" |
| S2 | mask：node_mask/feat_mask {0, 0.20/0.15, 更高}；训练加、打分不加 | 去噪目标是否有效 |
| S3 | edge drop：{0, 0.20, 0.40}（训练加、打分不加） | 边鲁棒性 |
| S4 | negative sampling：k {1,2,4}、全对 BCE、edge loss 权重 / KL β | 结构重构目标是否稳 |
| S5 | target-only vs CICIDS-normal pretrain | 外部正常先验是否有边际收益（docs/66：现有证据只有 c6 一个 Brute 窗） |
| S6 | 构图 A/B：主构图（flow+host+service、host_talks_to、`dst_port\|protocol`、host 仅结构特征）vs 去掉 host_talks_to / service 只按端口 / flow+host 无 service | 哪种图结构必要 |
| S7 | 归一化 A/B：target-normal train scaler（主）vs 旧 CICIDS scaler（含攻击流统计，docs/64 §2.7） | 排除归一化混淆；AE/VGAE 必须同口径 |

- 原型超参（10-min）：hidden 64、latent 24、2 层、node_mask 0.20、feat_mask 0.15、edge_drop 0.20、KL 权重 0.10、200 epochs、lr 3e-3、3 seeds。30-min 上先沿用；若要改，只在 dev 小范围改并记录全部试验，victim8 前冻结。
- CICIDS-normal pretrain：**现有 307 个 CICIDS 图全部含攻击**（docs/69），pilot2 只在攻击图上"只对 normal 节点算 loss"，攻击节点仍参与消息传递；这不能叫 pure-normal 预训练。优先用 CICIDS2017 的 1,934 个纯正常窗另建纯正常图（时间盒内建不完就跳过，或明确标注 mixed-graph normal-node-loss）。CICIDS 正常图中位 725 flow/窗 vs VM 35–76；若 pretrain，需下采样/规模匹配，否则多一个域差异混淆。
- 所有消融只报"预注册主配置 + 单变量"；不要报完一圈挑最好的当主结果。结构分量胜出不等于整图 VGAE 胜出：当前 full 漏 Brute，必须把 full 的结果一起报。

## 5. 盲测协议（victim8，一次机会）

**出手前（全部完成才允许看 victim8 攻击数据）**

1. 所有调参只在 victim4/7 上做；30-min dev 完成后，选定唯一 primary score、阈值规则、seeds/聚合、超参、构图、normal split、多 campaign/warm-up 规则、n-only 对照；写入 config、记录 Git commit 与 hash。
2. victim8 准备：新机器（同 UTM、同 clone Debian 镜像、同抓包过滤/特征提取），先采 30-min 纯正常；记录正常背景（flow/窗、host/service 数、时段）与 victim4/7 的差异。
3. victim8 normal 用于本机 train/cal、拟合 scaler、算阈值；**攻击开始前**把阈值、模型、配置 hash 保存——阈值在攻击前固定。
4. 攻击采集：每个 campaign 先 1–2 min 正常 padding，再 Scan/Brute/DoS（顺序可换），最后留 1–2 min 正常；至少 2 个 campaign（或 2 个不同日期/背景），否则标注"n=3 攻击窗、统计功效有限"。标签由 schedule+flow 生成，先封存。
5. 先保存所有窗分数与告警（完整 datetime、每 seed、主分数/分量），再打开攻击标签；用预注册脚本一次评估。
6. **禁止**：看 victim8 后改主分数/阈值规则/超参/构图/跳窗；失败就报告失败；victim8 若被用于再调参，它就不再是盲测，盲测需换新 victim9。
7. 若 primary=`struct` 是从 `full` 在 victim4/7 上改选，必须写明"dev-selected, frozen before victim8"，同时保留 full 的 dev 结果。

## 6. Go/No-Go 与时间盒

**前置 gate（不满足，结果不成立）**

- [ ] 30-min 正常扩展到位，split/窗口清单/哈希冻结；同 split AE 与 n-only 对照已跑；无泄漏；primary 已预注册；原型硬编码（7/4、11 窗、`HH:MM`、单 attack CSV）已改。

**Dev gate（victim4+7，30-min 正常 + 扩展攻击窗；不过不跑盲测）**

- [ ] primary：FN=0、FP=0；per-attack window recall 100%（Scan/Brute/DoS 分别）。
- [ ] 3 seeds 判定一致（或多数票 3/3）；每个攻击/正常窗的分数与 margin 已报。
- [ ] Brute 被 graph score 独立检出（n 与正常同量级，不能由 n-only 解释）；只检出 Scan/DoS 不算过。
- [ ] graph-level AUROC/AP ≥ 同 split AE；若二者都满分，报 margin 与正常窗 FP 对比，不声称"超过"除非有差异。
- [ ] 30-min 正常窗：cal 内按阈值 0 告警（注明是 in-sample），若有独立 normal held-out 也 0 FP；warm-up 跳过后无 FP；warm-up 若会告警要如实报。
- [ ] 任一不满足 → no-go，停止 VGAE 迭代走 fallback；**不要为了过 gate 事后选分量/阈值/seed**。

**Blind gate（victim8，一次性）**

- [ ] primary：0 FN、0 FP；per-attack recall 100%（含 Brute）；3 seeds 一致；AUROC/AP ≥ 同 split AE；无配置变更。
- [ ] 通过 → 可报告为 GNN 异常检测结果（新版本单独冻结；不覆盖 `anomaly-v2.1-frozen`，不改 v2.1 规则）。若仅与 AE 打平（都 0 FN/0 FP）→ 作为补充结果/持平结论，不替换门控。
- [ ] 任一失败 → no-go；保留失败结果，不改阈值重跑 victim8。

**时间盒（从 30-min 数据到位起，总上限约 2 个工作日）**

| 段 | 内容 | 出口 |
|---|---|---|
| D0（~0.5 天） | 数据验收、split、预注册、matched AE/n-only | 配置冻结 |
| D1（~1 天） | VGAE dev + 主配置 + 小范围单变量消融 | 过 dev gate 或 no-go |
| D2（~0.5–1 天） | victim8 正常→阈值→攻击→盲评 | go/no-go 结论 |
| 结束 | 通过则补结果；不通过则 fallback | 不再调 VGAE |

**Fallback（现在就写死）**

- dev 或 blind no-go → 停止 VGAE/GAE 迭代；保留 docs/67 负结果并如实写本次结果；主线转 **temporal hetero GNN 攻击类型识别**（CICIDS 六分类 + VM 四类 few-shot 5%/1% 目标标签）+ **冻结 AE v2.1 异常门控**。
- 若改用监督/少样本 GNN 做异常检测，不要称为 normal-only；那是另一条方法线，需单独定义与报告。
- 不因盲测失败修改阈值/协议/窗规则；不牺牲现有冻结 v2.1 的 27 TP/0 FP 叙事。

## 7. 常见坑（逐条核对）

- **7 张正常图太少**：10-min 只有 11 窗；原 pilot/VGAE 原型前 7 训练、后 4 校准，等于 7 张训练图，方差大。30-min → 约 30 窗（约 20/9），仍远少于 CICIDS；报 3 seeds 方差、不选 seed；不要用旧 10-min 前缀重复凑窗。即使 30-min，graph-level 有效样本仍小，结论限定在 pilot。
- **CICIDS 图全含攻击**：`window_graphs_6class` 307 窗全含攻击；pilot2 只是 normal-node loss，攻击节点仍参与消息传递，旧 CICIDS scaler 也含各类攻击 flow（docs/64 §2.7）。纯正常 1,934 窗尚未建图（docs/69）。不要把 mixed-graph 写成 normal-only pretrain；要 pretrain 就先建纯正常图；CICIDS 正常图比 VM 大一个数量级，需下采样。
- **Brute 只有 17 条 flow**：每窗恰好 17/66–83；图级 mean/MSE 会把它平滑掉。10-min 里 full 漏 Brute、struct 抓到；必须报 Brute 单独 recall、每窗分数，并确认不是靠 n（Brute n 与正常同量级）。若可得 flow 级分数，也报 17 条 Brute 的 recall。
- **1-min 窗**：Scan 窗 n=1077、DoS n=3045，Brute n=66/83；攻击从 :02 开始，边界窗含正常+攻击；不要重切窗长来"造"更多攻击窗；更多攻击窗=更多 campaign。多 campaign 用完整 datetime key（原型 `HH:MM` 会覆盖/冲突）。首尾半窗统一处理。
- **warm-up**：每个 attack campaign 首窗是正常 padding，冻结规则只跳首窗；10-min 原型 struct 在 v4 10:45、v7 13:35 都会告警（高于阈值），不跳就是 FP；跳多于 1 窗曾导致漏检（docs/64 v3b）。warm-up 不计混淆矩阵但要透明报出；正常 30-min 扩展首窗冷启动也需固定口径。
- **假阳性**：当前每机只有 2/1 个攻击采集负窗、4 个 cal 窗；`thr=max(cal)` 是"cal 内 0 告警"的保守规则，不代表独立 FPR；30-min 扩到约 9 个 cal 窗仍少。报每窗分数/阈值 margin、正常扩展窗、padding 负窗；注意 10:50/13:39 的 afterglow（23 维历史特征）和正常新 host/service 触发 struct；victim6 高正常流量曾让 v2.1 失败，victim8 背景要单列。
- **事后选分数/阈值/seed**：full 漏 Brute 而 struct 抓到，KL 0 TP；`struct` 是 dev 上的选择，不是预注册结果。D1 前冻结 primary；所有分量/阈值敏感性都报；不要用 victim8 结果反推规则。
- **规模/结构捷径**：Scan/DoS 的 n 是正常 10–50 倍，AUROC/召回可能只反映窗口大小；报 n-only baseline、S–n 相关、n 匹配的 Brute 窗。host 特征目前是结构计数（非 IP），别让图分数只依赖 n 或新节点数；若新 host 就高分，正常新主机也会误报，要报告这一限制。
- **实现细节**：原型当前硬编码 7/4、断言 11 窗、只读单个 attack CSV、window key 只有 `HH:MM`，需改成 30-min split + 多 campaign（完整 datetime）+ 每 campaign warm-up；分量 z-score 用 train 分数统计，约 20 图时 std 可能很小（现下限 1e-4），检查并固定；训练加 mask/edge drop、打分不加；负采样 train k=1 vs scoring k=2 固定并报；KL 校准统计易受 logstd 影响，单独不可用已证。

## 8. 产物与记录

- 预注册运行配置（窗口清单、split、primary、阈值规则、seeds/聚合、超参、图 schema、归一化、git commit/hash）。
- 每个 victim 的 per-window 结果：timestamp、n、n_hosts、n_services、attack、attack_types、warmup、各分量/主分数、阈值、告警、3 seeds；cal 分数与阈值；warm-up 行。
- 汇总：TP/FP/FN/TN（按 victim/campaign/pooled）、per-attack recall、AUROC/AP、n-only 与 matched AE 对照、消融表。
- 本文件只定义评估口径；结果另写入 `results/`（JSON）与后续实验文档。不修改冻结 v2.1、不改 README/HANDOVER。

参考：docs/64（v2.1 冻结）、docs/65（下一阶段）、docs/66（CICIDS Normal 消融）、docs/67（GAE pilot 负结果）、docs/69（数据盘点）、`lab/gnn_anomaly_pilot.py`、`lab/ablation_cicids_normal_v21.py`、`lab/vgae_anomaly_proto.py`。

## 9. 补充：简单图统计基线（10-min victim4/victim7，2026-12-28）

**问题**：docs/68 的 VGAE structure-only 是否只是简单图统计？Brute 检出是否只是“新增源主机”这类 n/host 规则？

**做法**：`lab/graph_stat_baselines.py`；结果 `results/graph_stat_baselines.json`（含每个窗口全部统计值、阈值、逐类 recall、warm-up 诊断、逐窗明细）。只读现有 10-min `new_machine{4,7}_{normal,attack}_predictions.csv`，不碰 VM、不读 30-min 扩展，不改 docs/68/69/71。

**协议**：与 docs/68 相同：正常 11 窗=前 7 train+后 4 cal；攻击首窗 warm-up 跳过；每窗 1-min、不重叠；阈值=`max(cal)`（主；q99 匹配列表相同，唯一计数差异是不匹配的 `port22_count` 在 v4 多 1 FP），严格 `>`；无 seed（确定性统计）；攻击标签只用于评估。统计量：n、源/目的/全部 host 数、service 数、host pair 数、max service degree/share、port22 count/share、host/service entropy，以及 7 个训练正常窗的 new-host/new-service 计数。

**主结果（upper-tail、max(cal)、严格 >；格式 TP/FP/FN/TN；S/B/D=Scan/Brute/DoS 窗 recall）**

| 统计量 | v4 counts | v4 S/B/D | v7 counts | v7 S/B/D | 说明 |
|---|---:|---|---:|---|---|
| n | 3/1/0/1 | 1/1/1 | 3/0/0/1 | 1/1/1 | v4 FP=10:50（57>53）；v7 warm-up 78>76 会报 |
| n_src_hosts | 3/0/0/2 | 1/1/1 | 3/0/0/1 | 1/1/1 | 阈值=1；攻击窗=2；warm-up 也=2，会报 |
| n_dst_hosts | 0/0/3/2 | 0/0/0 | 0/0/3/1 | 0/0/0 | cal=1、攻击=1，无信号 |
| n_hosts | 3/0/0/2 | 1/1/1 | 3/0/0/1 | 1/1/1 | cal=2、攻击=3；warm-up=2 不报；**匹配** |
| n_services | 1/0/2/2 | 1/0/0 | 1/0/2/1 | 1/0/0 | 仅 Scan（1026 vs 4）；warm-up=6 会报 |
| max_service_degree | 3/1/0/1 | 1/1/1 | 2/0/1/1 | 1/0/1 | 不稳（v4 10:50 FP；v7 漏 Brute） |
| max_service_share | 1/0/2/2 | 0/0/1 | 1/0/2/1 | 0/0/1 | 仅 DoS（0.990/0.986）；双侧规则 v4 3/0/0/2、v7 3/0/0/1（匹配，但 warm-up 会报） |
| port22_share | 1/0/2/2 | 0/1/0 | 1/0/2/1 | 0/1/0 | 仅 Brute（0.333/0.277 vs 阈值 0.158/0.087） |
| host_entropy | 3/0/0/2 | 1/1/1 | 3/0/0/1 | 1/1/1 | 阈值=0.693；攻击=0.732–0.978；warm-up=0.693 不报；**匹配** |
| service_entropy | 2/1/1/1 | 1/1/0 | 2/0/1/1 | 1/1/0 | 抓 Scan+Brute；v4 FP=10:50（1.298>1.292）；warm-up 会报；双侧 v4 3/1/0/1、v7 3/0/0/1 |
| n_new_src_hosts / n_new_hosts | 3/0/0/2 | 1/1/1 | 3/0/0/1 | 1/1/1 | 训练正常 profile；攻击=1；warm-up=0 不报；**匹配** |
| n_new_services | 1/0/2/2 | 1/0/0 | 1/0/2/1 | 1/0/0 | 仅 Scan；warm-up=2 会报 |

其他匹配项：`n_host_pairs`（upper；warm-up 会报）、`host_entropy` 双侧、`max_service_share` 双侧。

**攻击采集逐窗值（供核对；warm-up 不计分）**

| 目标/时间 | 真值 | n | src hosts | hosts | svc | max svc share | p22 share | host ent | svc ent | new src |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 10:45 | Normal(warm-up) | 48 | 2 | 2 | 6 | .333 | .125 | .693 | 1.452 | 0 |
| v4 10:46 | Normal | 45 | 1 | 2 | 4 | .356 | .111 | .693 | 1.287 | 0 |
| v4 10:47 | Scan | 1077 | 2 | 3 | 1026 | .019 | .007 | .791 | 6.843 | 1 |
| v4 10:48 | Brute | 66 | 2 | 3 | 4 | .333 | .333 | .978 | 1.351 | 1 |
| v4 10:49 | DoS | 3045 | 2 | 3 | 4 | .990 | .002 | .732 | .063 | 1 |
| v4 10:50 | Normal | 57 | 1 | 2 | 4 | .351 | .123 | .693 | 1.298 | 0 |
| v7 13:35 | Normal(warm-up) | 78 | 2 | 2 | 6 | .385 | .077 | .693 | 1.307 | 0 |
| v7 13:36 | Scan | 1100 | 2 | 3 | 1026 | .028 | .006 | .819 | 6.780 | 1 |
| v7 13:37 | Brute | 83 | 2 | 3 | 4 | .313 | .277 | .947 | 1.308 | 1 |
| v7 13:38 | DoS | 3071 | 2 | 3 | 4 | .986 | .002 | .748 | .086 | 1 |
| v7 13:39 | Normal | 76 | 1 | 2 | 4 | .395 | .079 | .693 | 1.201 | 0 |

cal 窗范围（4 窗）：v4 n=19–53、v7 n=46–76；两机 cal 的 src=1、hosts=2、svc=4、new_src=0、host_entropy 均为 .693；service_entropy v4 1.264–1.292、v7 1.182–1.212。

**n-only 规则（严格 >，除标注；S/B/D 两机相同）**

| 规则 | 阈值 v4/v7 | v4 | v7 | S/B/D | 说明 |
|---|---|---:|---:|---|---|
| n > max(cal) | 53 / 76 | 3/1/0/1 | 3/0/0/1 | 1/1/1 | v4 FP=10:50；q99 同计数 |
| n > max(train)（=v2.1 `max_normal_window_flows`） | 57 / 76 | 3/0/0/2 | 3/0/0/1 | 1/1/1 | **匹配**；依赖严格 >；正常 padding 窗 n 正好=57/76 |
| n > 1.05×max(train) | 59.85 / 79.8 | 3/0/0/2 | 3/0/0/1 | 1/1/1 | 仍匹配；Brute 余量：v4 66、v7 83 |
| n > 2×max(train)（v2.1 size-only） | 114 / 152 | 2/0/1/2 | 2/0/1/1 | 1/0/1 | 漏 Brute |
| n >= max(train)（tie 敏感性） | 57 / 76 | 3/1/0/1 | 3/1/0/0 | 1/1/1 | 两个 padding 正常窗都误报 |

**结论**

1. **在这 10-min 数据上，structure-only 没有展示出超过简单图统计的增量。** 与 VGAE structure-only（docs/68：v4 3/0/0/2、v7 3/0/0/1）以及 AE v2.1（同计数）完全一致的简单统计包括：`n_src_hosts`、`n_hosts`、`n_host_pairs`、`n_new_src_hosts`、`n_new_hosts`、`host_entropy`（upper/max-cal）；`max_service_share`、`host_entropy`（two-sided）；n-only 的 `n > max(train)`、`n > 1.05×max(train)`、`n > max(all normal)`。Brute 的检出机制（新源主机）正是 `n_new_src_hosts`/`n_hosts` 直接刻画的，不需要图自编码器。
2. **warm-up 上简单统计不更差。** structure-only 会报 warm-up（v4 3/3 seeds、v7 2/3 seeds，docs/68）；`n_hosts`、`host_entropy`、`n_new_src_hosts`/`n_new_hosts` 匹配评估窗且不报 warm-up，只有 `n_src_hosts`、`n_host_pairs` 等会报。因此“结构分数能抓 Brute”并非 VGAE 独有，且 warm-up 也没有优势。
3. **n-only 也很强，但要小心阈值口径。** `n > max(train)` 已能 3/0/0/2 与 3/0/0/1，与 struct/AE 持平；缺点是完全依赖严格 `>`——正常 padding 窗恰好等于训练 max（57/76），`>=` 就两机各多 1 FP；v7 Brute 83 距 76 仅 +9.2%。v2.1 的 `2×max` 才会漏 Brute。docs/68 说“不使用 n 规则”在实现上成立，但这不构成“超出 n”的证据。
4. **单看某类统计并不够**：`n_services`/`n_new_services` 只抓 Scan；`port22_share` 只抓 Brute；`max_service_share` upper 只抓 DoS；`service_entropy` 抓 Scan+Brute 但 v4 有 1 FP；`max_service_degree` 不稳。能全中的是 host 计数/新 host/ host 熵这类“拓扑是否有新 host”的统计，以及 n 的敏感阈值。

**限定（必须如实写）**：这是 2 个目标、6 个攻击窗、3 个正常 padding 窗、每机 4 个 cal 窗上的探索性比较（15 个统计 × 2 阈值规则，其中 4 个统计另做双侧），不是预注册、不是盲测；cal 正常窗本身很“干净且退化”（源/目的各 1 个、service 恒 4、无新 host），所以 host 计数规则才会如此干净。新 host 优势依赖攻击者使用新源 IP、正常背景 host 集合稳定；若攻击复用已有 host、或 30-min 正常基线出现新的良性 host/service，这些简单规则会 FP 或失效。**不改冻结 AE v2.1，也不应据此替换它**；victim8 盲测若只报 structure-only 的 TP/FP，无法证明图结构建模的增量，必须同窗并列报这些简单基线（若未列入 docs/71 预注册，只能作为预注册后 exploratory 分析并明确标注）。
