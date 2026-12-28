# 数据集评估：路线1（正常图-only VGAE）与 VM 四分类还需要找新数据集吗？

日期：2026-12-28  
范围：只读盘点本地数据与已有文档（docs/11、22、25、28、29、43、64、65、66、67），不碰 VM、不改既有文档。  
结论先行：**现在不需要找新的外部数据集；先把本地已有的正常窗口用起来，把 VM 正常基线和 Brute 攻击样本补足。**

---

## 0. 四句话结论

1. **路线1（正常图-only VGAE / AutoGraphAD-like）不需要新数据集。** CICIDS2017 本地就有 **1,934 个全正常 1-min 窗口、169.5 万条正常 flow**，只是此前只把 307 个“混合攻击窗口”建成了图，正常图还没建；CICIDS2018-improved 本地还有 **6,290 个全正常分钟、4,304 万条正常 flow** 作为第二来源。
2. **VM 目标域的正常图仍然太少，但缺的是“采集时长”而不是“数据集”。** 现在 9 个 campaign 合计只有 **93 个纯正常窗口 / 6,693 条纯正常 flow**，单机最少 2 个（c8）、最多 15 个（victim3）；30 分钟扩展后单机 30 个窗口，才刚够做小规模 graph-level 训练。正在采集的 victim4/victim7 30 分钟扩展就是正确方向。
3. **VM 四分类不缺外部数据集，缺的是目标域 BruteForce 样本和正常背景。** 当前 9 个 campaign 每类攻击各只有 **9 个窗口**：Scan 8,804 flow、**BruteForce 只有 153 flow（每窗 17 条）**、DoS 20,924 flow；CICIDS2017 与已在本地的 CICIDS2018-improved 已覆盖 Normal/Scan/Brute/DoS 标签空间，但跨数据集零样本已多次失败（docs/38、41），加新外部数据集不能替代 VM 自己采数据。
4. **如果将来只允许再加一个外部数据集，选 UNSW-NB15**，但它只对路线1（与 AutoGraphAD 可比的公开基准）有意义，对 VM 四分类无帮助（无 BruteForce、特征体系不同、图只有约 49 个主机）；而且 UNSW 官网研究站点当前停服到 **2027-01-04**，今天拿不到，不应作为今天/明天的依赖。

---

## 1. 本地数据盘点（实测）

所有数字均由 `datasets/` 现有文件统计得到；VM 数字来自 `datasets/experiments/vm_lab/*_predictions.csv`，CICIDS 数字来自 `datasets/CICIDS2017_clean/` 与 `datasets/experiments/cicids2018_improved/minute_label_counts.csv`。

### 1.1 VM 9 个 campaign

映射：`victim2` = `new_machine_*`（无编号），`victimN` = `new_machineN_*`（N=3..7），`c6/c7/c8` = `lab_campaign{6,7,8}_predictions.csv`。

| campaign | 总窗口 | 纯正常窗口 | 纯正常 flow | 全部正常 flow | 攻击 flow | 纯正常窗 flow/窗（中位） |
|---|---:|---:|---:|---:|---:|---:|
| c6 | 6 | 3 | 110 | 266 | 4,864 | 48 |
| c7 | 7 | 4 | 130 | 280 | 1,145 | 37 |
| c8 | 5 | 2 | 480 | 1,219 | 4,227 | 240 |
| victim2 | 17 | 14 | 678 | 846 | 1,145 | 49 |
| victim3 | 18 | 15 | 2,556 | 3,181 | 4,431 | 208 |
| victim4 | 17 | 14 | 647 | 794 | 4,041 | 47 |
| victim5 | 17 | 14 | 445 | 550 | 4,842 | 35 |
| victim6 | 17 | 14 | 761 | 933 | 1,145 | 61 |
| victim7 | 16 | 13 | 886 | 1,099 | 4,041 | 76 |
| **合计** | **120** | **93** | **6,693** | **9,168** | **29,881** | — |

- “纯正常窗口” = 该 1-min 窗口内没有任何攻击标签 flow（`y != 0` 为空）。
- victim2–victim7 各有一段独立的 **10 分钟正常基线**（11 个 1-min 窗口，含首尾边界窗）；c6/c7/c8 没有单独正常基线，纯正常窗口是攻击采集首尾的空窗（各 2–4 个）。
- 也就是说：**单机可用于正常图训练的正常窗口只有 2–15 个**；冻结 v2.1 每个目标只用前 7 窗训练 + 后 4 窗校准（docs/64），对 graph-level 训练而言等于只有 7 张正常图。

### 1.2 VM 攻击类型分布（四分类现状）

| 类别 | 窗口数 | flow 数 | 每窗 flow | 覆盖 campaign |
|---|---:|---:|---|---:|
| Normal（纯正常窗） | 93 | 6,693 | 2–288 | 9/9 |
| Scan | 9 | 8,804 | 612–1,024 | 9/9 |
| BruteForce | 9 | **153** | **17** | 9/9 |
| DoS/DDoS | 9 | 20,924 | 104–3,823 | 9/9 |

- 每个 campaign 恰好 1 个 Scan 窗 + 1 个 Brute 窗 + 1 个 DoS 窗，共 27 个攻击窗口；总窗口 120。
- **BruteForce 是最大短板**：9 个窗口合计 153 条 flow，且每窗都恰好 17 条；不是模型能“学出类型”的样本量，更不适合再切 train/val/test。
- Scan 的 612 flow 来自 victim3（其余 1,024）；DoS 形态差异大（hping3 SYN / ab HTTP / 小流量 104 条），跨形态迁移已有失败记录（docs/38、39）。

### 1.3 CICIDS2017（本地，76 维 + IP/端口/时间）

- 全部 1-min 窗口 **2,454** 个；**全正常窗口 1,934 个（1,694,593 条正常 flow）**；其中 flow≥20 的 1,926 个、≥40 的 1,916 个。
- 含攻击的混合窗口 520 个；按原规则（攻击≥20、正常≥20、总 flow≤15,000）选出 **307** 个；现有 `window_graphs_6class` / `window_graphs_7class` 正是这 307 个（train/val/test = 212/43/52），**全部含攻击，没有纯正常图**。
- 纯正常窗口规模：中位数 **725 flow/窗**（min 1，max 4,983）；≤100 flow 的仅 59 个，≤200 flow 的 216 个。VM 纯正常窗中位数 35–76（victim3/c8 约 200–240），**CICIDS 正常图比 VM 大一个数量级**。
- 按天（全正常窗口/flow）：07-03 487/529,884；07-04 361/279,822；07-05 423/338,450；07-06 390/332,810；07-07 273/213,627。
- 四类粗标签 flow 数：Normal 2,272,895；DoS 252,660 + DDoS 128,027 = 380,687；Scan 158,930；BruteForce 13,835（另有 Botnet 1,966、WebAttack 2,180、Other 47）。
- 关键事实：**缺的不是正常数据，而是“把 1,934 个正常窗口建成图”这一步**。现有建图脚本只筛了混合窗口；`friday_features.csv.gz` 当前不在 `datasets/experiments`，重建正常图需要直接从 `datasets/CICIDS2017_clean/*.csv.gz` 读 76 维 + `Source IP/Destination IP/Destination Port/Protocol/Timestamp`，并令 `service_key = dst_port|protocol`。

### 1.4 CICIDS2018-improved（本地，已解压，76/76 特征可映射）

- 10 个日文件、**63,195,145 条 flow**、25 个原始标签；已扫描出分钟级标签计数（`datasets/experiments/cicids2018_improved/`）。
- **纯正常分钟 6,290 个（43,044,492 条正常 flow）**；其中 normal≥20 flow 的 5,393 个（43,039,545 条）；≤100 flow 的 1,649 个、≤200 flow 的 1,957 个；中位数 8,862 flow/窗（双峰：大量低流量分钟 + 大量高流量分钟）。
- 按原混合窗口规则（正常≥20、攻击≥20、总 flow≤15,000）可选出 **813 个混合窗**。
- 四类粗标签 flow 数：Normal 59,353,486；DoS-DDoS 3,215,276；**BruteForce 393,071**（其中 SSH-BruteForce 94,197；FTP-BruteForce 只以 “Attempted” 出现，298,874；若不算 Attempted 则 Brute 为 94,197）；Scan 89,374（`Infiltration - NMAP Portscan`）；另有 Botnet 143,183、WebAttack 438、Other 317。
- 特征兼容性：81 个数值列中 **76/76 可映射**到 CICIDS2017（`results/cicids2018_improved_feature_mapping.csv`），另有 5 个额外列（Fwd/Bwd RST Flags、ICMP Code/Type、Total TCP Flow Time）；标签含 “- Attempted” 变体需明确映射。详见 docs/25。
- 注意：docs/25–27 已指出该数据集 Botnet 存在目的端口 8080 / C2 IP 捷径；但**纯正常图训练和 Normal/Scan/Brute/DoS 四分类不依赖 Botnet**，该捷径不直接污染这两条线。仍应在论文里说明这是 2018 实验床、与 2017/VM 不同域。

### 1.5 CIC-DDoS2019（本地，76 维，仅 DDoS）

- 03-11：499 个分钟、19,881,726 flow（BENIGN 52,561，攻击 19,829,165）；**纯正常分钟只有 1 个（16 flow）**，纯正常 flow≥20 的 0 个。
- 01-12：480 个分钟、50,063,112 flow（BENIGN 56,863，攻击 50,006,249）；**纯正常分钟 0 个**。
- 结论：**不能作为正常图训练/正常图评测来源**。BENIGN flow 都夹在攻击分钟里，无法组成“纯正常窗口图”；标签只有 DDoS 家族，没有 Scan/Brute/普通 DoS。保留其现有用途（flow 级跨天/跨数据集负结果，docs/11、21）即可，不要为路线1再投入。

### 1.6 其他本地数据（不推荐用于当前两条路线）

| 数据 | 本地状态 | 规模/特征 | 为什么当前不用 |
|---|---|---|---|
| CTU-13 | 已下载（Kaggle 原始 binetflow + 13 场景） | ~10.6M flow、15 个 NetFlow 字段、Botnet ~262k、7 家族、多 C2 | 只有 Botnet/Normal；无 Scan/Brute/DoS；特征非 76 维，需独立 58+23 维流程；pilot 已是边界结果（docs/29） |
| CESNET-CC25 | 已完整下载（111GB） | benign 194,150,746 IP flow + botnet 160,745；27 C2；32 样本 | 仅 Botnet/Benign；botnet 只有 2 个源 IP；采集环境不同；83GB benign 需重做特征；与四分类/正常图特征不兼容 |
| BH-KSU23 | 已下载（321MB） | 468,575 flow、76 维、7 种 C2 框架、Benign 258,684 / Malicious 209,891 | **无 Src/Dst IP、无 Timestamp**，不能构图、不能按时间切；标签只有二分类 |
| CICIDS2018-improved Botnet 子集 | 已有图（`cicids2018_improved_botnet`） | 317 混合窗 | 只用于 Botnet；端口/C2 捷径已审计（docs/25–27）；与当前路线无关 |

---

## 2. 路线1：graph-level 正常-only VGAE 需要什么？

### 2.1 先澄清 AutoGraphAD 的“graph-level”

AutoGraphAD（arXiv:2511.17113，代码 github.com/georgeani/AutoGraphAD）事实口径：

- 用 **UNSW-NB15**，按 **180 秒非重叠窗口**构图；节点是 **IP 节点 + connection 节点**（没有 service 节点），**无向异构图**；
- “0% contamination” = 训练集删除所有含攻击的图（即纯正常图训练）；按 70/20/10 划分；额外测 3.36%/5.76% 污染；
- 编码器/解码器为 GraphSAGE；**异常分数打在 connection（flow）节点上**，再按阈值判异常；0% 污染下 UNSW-NB15 上 Accuracy 97.69%、F1 84.23%、Recall 87.98%。

所以严格说，AutoGraphAD 不是“整窗一个分数的 graph-level 分类器”，而是“**用纯正常图训练的图自编码器，输出 flow 级异常分数**”。如果路线1要做“整窗一个异常分数”的真正 graph-level 评测，需要自己加图级聚合/图级头，不能把 AutoGraphAD 的 F1 当成同一任务的可比基线；如果路线1做 AutoGraphAD-like 的 flow 级打分 + 窗口聚合，那 docs/67 的 GAE pilot 已经覆盖了其中一种形态（但那是目标 Normal-only、7 张训练图，且漏 Brute）。

### 2.2 数据量够不够（路线1）

| 资源 | 现在 | 扩展后 | 对 graph-level 正常-only 训练/评测的判断 |
|---|---|---|---|
| VM 纯正常窗口图 | 93 个 / 6,693 flow；单机 2–15 个 | victim4/victim7 各 +30min → +60 窗；9 个都扩 30–60min → 363–633 窗（约 2.6万–4.6万 flow，按当前 ~72 flow/纯正常窗估算） | **现在严重不足**（尤其 c7=4、c8=2、c6=3；v2.1 只拿 7 窗训练）；扩展后单机 30–60 张图仍偏少，但可做小模型/跨机 pooling；这是目标域结论的必要条件 |
| CICIDS2017 纯正常窗口图 | 1,934 个 / 169.5 万 flow（未建图） | 已足够；可按 70/15/15 时间切分（约 1,353/290/291） | **量足够**，适合作为源域正常图训练 + 源域内正常/攻击评测；但图规模比 VM 大一个数量级（中位 725 vs 35–76），建议每窗下采样 50–100 flow 构造 VM 规模子图（1,934 窗 × 多子图 → 数千张） |
| CICIDS2017 含攻击窗口图 | 307 个（现有 6/7 类图集） | 已有，无需重建 | 作为 graph-level 攻击图评测集；注意攻击占比中位 9.5%（范围 0.9%–97.4%），且都是混合窗；307 个中 52 个是原 test split，直接沿用需固定协议 |
| CICIDS2018-improved 纯正常图 | 6,290 分钟 / 4,304 万 flow（未建图；需从 34GB CSV 抽取） | 可作为第二源域/外部正常基准；≤200 flow 的 1,957 个窗更接近 VM 规模 | 量足够，但与 VM 仍是不同实验床；建议作为“第二个源域”而非 VM 替代 |
| VM 攻击窗口图 | 27 个（Scan/Brute/DoS 各 9） | 更多 campaign 可增加；每个 campaign 仍只 +3 个攻击窗 | **严重不足**：graph-level AUROC/召回在 27 个图上方差极大；Brute 只有 9 个窗/153 flow，graph-level 评测几乎无统计功效 |

**直接回答：**

- 补充：写本文时（14:23）仓库新增 `lab/vgae_anomaly_proto.py`（注释写明面向 docs/68）：victim4/victim7、前 7 个正常窗训练 + 后 4 个校准、输出 graph-level 三分量分数（特征重构 + 结构重构 + KL）。它正是路线1的 graph-level 变体，但数据上仍只用到 **7 张/机的训练图**；30min 扩展完成后应把每机约 30 张正常图按时间切成 train/val/cal 重跑，而不是继续用 7 张。
- **现有 VM 正常 + CICIDS 正常 flow 是否足够？** 分两层：
  - 作为“源域正常图训练 + 方法可行性/源域评测”：**CICIDS2017 正常图（1,934 窗）足够**，今天就能建；
  - 作为“在 VM 目标域声称正常-only graph-level 检测有效”：**不够**，CICIDS 正常图不能替代 VM 正常图（docs/45：CICIDS-only AE 在 VM 上失败；docs/66：CICIDS Normal 对目标窗口的边际贡献只有 1 个 c6 Brute 窗；docs/41：目标 Normal 归一化/CORAL 也没救回零样本）。必须把 VM 正常基线延长到 30–60 分钟并保留为独立训练/评测图。
- **新增 UNSW-NB15 能否解决？** 能解决“公开基准复现/方法对比”的问题，**不能解决 VM 目标域问题**；且它自带 49 维 NetFlow/NFStream 特征与 49 主机图，接不进当前 76+23 维/flow-host-service 图，需要另写一套管线。当前时间下不值得。
- **CIC-DDoS2019 能否当正常图来源？** 不能：03-11 仅 1 个纯正常分钟（16 flow）、01-12 为 0；且只有 DDoS 类。
- **CTU-13 呢？** 只有 Botnet/Normal 且特征不同，和路线1的“网络流量正常图”目标不对齐；已有 pilot，不再投入。

### 2.3 路线1的具体风险（与数据集无关，但决定“值不值得”）

- docs/67 已证：目标 Normal-only GAE 在 victim4/victim7 漏 Brute；图级重构会把 17 条 Brute flow 平滑掉。**换成 graph-level 整窗分数不会自动产生 Brute 信号**：Brute 窗约 65–73 条 flow，其中 17 条攻击，窗口图整体与正常窗差异很小。
- 现有 27 个攻击窗里 9 个 DoS、9 个 Scan 的图结构差异明显，容易“看起来有效”；Brute 才是真难点。必须同时报告 per-class 窗口召回，不能只报总体 AUROC。
- A 口径（AutoGraphAD-like）与 B 口径（整窗 graph-level）不要混写；论文统一一种，或作为两个变体分别报告。
- 窗口长度：VM 是 1-min；AutoGraphAD 是 180s。直接对比需统一窗口或明确标注不可直接比。

---

## 3. 路线2：VM 四分类（Normal/Scan/BruteForce/DoS-DDoS）需要新数据吗？

### 3.1 当前瓶颈是“类内样本”，不是“数据集数量”

- 9 个 campaign、27 个攻击窗口，每类恰好 9 个窗；Brute 仅 153 flow（每窗 17 条），Scan/DoS 每窗数百到数千。
- 任何外部数据集都改变不了“目标域 Brute 只有 9 个窗”这个事实；跨数据集迁移到 VM 的零样本失败已反复验证（docs/38：CICIDS→VM 全预测 Normal；docs/41：target-normal 归一化/CORAL 未解决；docs/65 已把“外部训练→VM”列为需对照的失败基线）。
- 之前 VM 域内训练/少样本结果（docs/38、39、52 等）显示：**同一攻击脚本、同一背景时**，Scan/Brute/DoS 可分，5% 标签级联 Macro-F1 0.9996–0.9998、1% 约 0.846–0.930；但这是域内/同脚本，不能外推到跨环境。c6 上 1% 攻击标签 + MLP 的 Brute F1 0.902 也仍依赖 c6 自身窗口。真正的提升路径是增加**目标域**的 Brute 形态/正常背景。

### 3.2 外部数据对四分类的兼容性

| 数据集 | Normal/Scan/Brute/DoS 四类覆盖 | 特征兼容 | 结论 |
|---|---|---|---|
| VM（本地 9 campaign） | ✅ 四类都有，但 Brute 只有 153 flow/9 窗 | 原生 76+23 | **唯一能支撑目标域结论的来源**；优先加采 |
| CICIDS2017（本地） | ✅ Normal/Scan/Brute（FTP/SSH Patator）/DoS+DDoS | ✅ 76 维 | 可作预训练/辅助/跨域对照；零样本到 VM 已失败，不能替代 VM |
| CICIDS2018-improved（本地） | ✅ Normal/Scan（NMAP）/Brute（SSH/FTP）/DoS+DDoS | ✅ 76/76 映射（+5 列） | 比 CICIDS2017 更大的辅助/第二源域；无需下载；**首选“再加一个源域”** |
| CIC-DDoS2019（本地） | ❌ 只有 DDoS，无 Scan/Brute；纯正常窗≈0 | ✅ 76 维 | 对四分类无用；仅 DDoS 二分类/跨天边界 |
| UNSW-NB15（未下载） | ⚠️ 有 DoS、Reconnaissance≈Scan；**无 BruteForce**，其余为 Exploits/Generic/Fuzzers 等 | ❌ 49 维，非 CICFlowMeter；NFStream 重抽 | 对四分类无帮助；不要为此下载 |
| CTU-13（本地） | ❌ 只有 Botnet/Normal | ❌ 15 维 NetFlow | 不用于四分类 |
| ToN-IoT（未下载） | ⚠️ 有 DoS/DDoS、Scanning、Password（≈Brute）等 10 类 | ❌ 43 维 NetFlow（NF-ToN-IoT-v2） | 标签可勉强映射，但需 2.47GB 下载 + NetFlow 管线 + 域迁移验证；性价比低，不做 |
| BoT-IoT（未下载） | ❌ 仅 DDoS/DoS/Recon/Theft；无 Brute；正常仅约 479 条（5% 子集口径） | ❌ Argus/43 维 | 没有正常基线、不能训练正常-only，也不适合四分类；不做 |

> 说明：CICIDS2018-improved 的四类计数含 “- Attempted” 映射（Brute 393,071；不含 Attempted 则 SSH 94,197）；论文中需写明 Attempted 是否计入。

### 3.3 那么四分类该补什么数据？

按性价比排序：

1. **延长的 VM 正常背景（30–60 分钟/台，多台）**：给正常类更多窗口/图形状，也降低“阈值/窗口统计量不稳定”（docs/64 §2.6）。成本：每台 30–60 分钟挂机 + 提取；收益：直接、可写进论文。
2. **更多 VM 攻击 campaign，且专门加强 Brute**：每个现有脚本只有 17 条 Brute flow/窗；需要换工具/参数/目标（hydra/medusa，SSH/FTP/HTTP，多用户/多目标并发、拉长尝试时间）让 Brute 窗内 flow 数上来，并覆盖不同正常背景；10 个新 campaign 也只增加约 170 条 Brute flow，**必须改攻击脚本强度**，不能只重复现有 5 分钟脚本。
3. **CICIDS2017 + CICIDS2018-improved 做辅助/预训练**：已有，0 下载成本；CICIDS2017 有 13,835 条 Brute、158,930 Scan、380,687 DoS/DDoS；CICIDS2018-improved 有 393,071 Brute、89,374 Scan、321.5 万 DoS/DDoS。用于“外部辅助→VM 微调”或“多源训练→VM 测试”，但必须保留“零样本失败”的对照。
4. **不新增外部数据集**：UNSW/CTU/ToN/BoT 均不匹配四类；CIC-DDoS2019 无 Scan/Brute 且无正常窗。

---

## 4. 候选数据集总表（含“值得下载吗”）

| 数据集 | 本地？ | 体量/特征 | 纯正常窗口 ≈ 正常图训练资源 | 标签空间 | 路线1（正常图 VGAE） | VM 四分类 | 下载/准备成本 | 建议 |
|---|---|---|---|---|---|---|---|---|
| VM 现有 9 campaign | ✅ | 120 窗；76+23；29,881 攻击 flow | 93 窗 / 6,693 flow；单机 2–15 | Normal/Scan/Brute/DoS | **必须**（目标域）；量偏少→延长正常基线 | **必须**；Brute 太少→加采 | 0（已本地）；30–60min/台采集 | 立刻做 |
| CICIDS2017 | ✅ | 2.83M flow；76 维；293MB gz | **1,934 窗 / 1.69M flow**（未建图）；规模中位 725，需下采样匹配 VM | Normal/Scan/Brute/DoS-DDoS + Web/Botnet | **高**：源域正常图训练 + 源域内评测（307 混合窗） | 中：辅助/预训练；零样本失败 | 0 下载；建正常图约 0.5 天 | 今天做 |
| CICIDS2018-improved | ✅ | 63.2M flow；34GB 解压；76/76 映射 | **6,290 纯正常分钟 / 43.0M flow**；5,393 窗 ≥20 flow；≤200 flow 有 1,957 窗 | Normal/Scan/Brute/DoS-DDoS + Botnet/Web/Infiltration | **中高**：第二源域/外部正常基准（但需重建图） | **中高**：第二源域；需处理 Attempted 映射与域差异 | 0 下载；抽 76 维 + 建图约 1–2 天 | 路线1首选第二源域；不必今天 |
| CIC-DDoS2019 | ✅ | 03-11 19.9M + 01-12 50.1M flow；76 维 | **纯正常窗≈0**（03-11 仅 1 分钟/16 flow；01-12 为 0） | 仅 DDoS 家族 + BENIGN | 低：不能做纯正常图训练 | 低：无 Scan/Brute | 0 下载（已本地） | 不投入；保留现有负结果 |
| UNSW-NB15 | ❌ | 2.54M flow、4 CSV（约 0.6GB）；49 维；9 类攻击；约 49 主机（旧审计口径） | 正常约 200 万 flow；180s 窗约 1.3 万槽位，纯正常图数千量级（需下载后统计） | Normal + Fuzzers/Analysis/Backdoors/DoS/Exploits/Generic/Recon/Shellcode/Worms；**无 Brute** | **中**：AutoGraphAD 同款公开基准，但特征/图 schema 不同，需新管线（1–2 天） | **低**：无 Brute，49 维不兼容 | 官网停服至 2027-01-04；镜像需核验版本；新管线 1–2 天 | **仅当需要 AutoGraphAD 可比基准时再加**；今天不做 |
| CTU-13 | ✅ | ~10.6M flow；15 NetFlow 字段；7 Botnet 家族 | 有大量 background，但非 76 维、无纯正常“网络图”口径 | Botnet/Normal | 低（不同任务/特征） | 低（无四类） | 已有 pilot 流程 | 不扩展 |
| ToN-IoT | ❌ | 全量 21.98M flow；NF-ToN-IoT-v2 16.94M flow、43 NetFlow 维、约 2.47GB CSV | Normal 有，但需按 NetFlow 口径统计 | Normal + 10 类（DDoS/DoS/Scanning/Password/…） | 低中：可做另一个外部正常-only 基准，但特征/图全重做 | 中低：标签可映射但需全新技术管线 | 下载 2.47GB + 处理 1–2 天+ | 不做；除非导师明确要求 IoT/多源基准 |
| BoT-IoT | ❌ | 72M 记录/69.3GB pcap/16.7GB flow CSV；5% 子集 3.66M、43 维 | 正常仅约 479 条（5% 子集）；**无正常基线** | DDoS/DoS/Recon/Theft + Normal | 不可用（正常极少） | 低（无 Brute、无正常） | 下载 16.7GB + 处理 2–3 天 | 不下载 |
| （附）BH-KSU23 | ✅ | 468,575 flow；76 维；无 IP/时间 | 无图 | Benign/Malicious | 不可用（不能构图） | 不可用 | — | 仅作 flow 级外部对照时考虑 |
| （附）CESNET-CC25 | ✅ | 194M benign + 160,745 botnet IP flow；111GB | 有 benign 但 83GB、特征不同 | Botnet/Benign | 低（采集环境不同、仅 Botnet） | 低 | 已有 | 不扩展 |

**许可证/合规要点**：CICIDS2017、CIC-DDoS2019 来自 UNB，学术研究免费但需引用并遵守官方条款；CICIDS2018-improved 为 Distrinet 公开数据集（Liu et al., IEEE CNS 2022）；UNSW-NB15 / ToN-IoT / BoT-IoT 均声明学术研究免费（商业用途需联系作者/遵守条款）；本地已下载数据的使用以各自 README/论文引用为准。本论文为学术用途，均可使用，但**不要声称镜像来源为官方**。

---

## 5. 最终建议

### 5.1 结论一：现在不需要找新数据集（“no new dataset needed now”）

理由按重要性：

1. **路线1不缺“正常流量”**：CICIDS2017 有 1,934 个纯正常 1-min 窗口（169.5 万 flow），CICIDS2018-improved 有 6,290 个纯正常分钟（4,304 万 flow）；只是尚未建成正常图。今天就可以用本地数据跑出“正常-only 图自编码器”的源域结果，无需任何下载。
2. **目标域瓶颈只能靠 VM 数据解决**：VM 单机现有 2–15 个纯正常窗；v2.1 只用其中前 7 窗训练、后 4 窗校准（docs/64）。CICIDS 正常图再多也不能替代目标 Normal（docs/45、66）；跨数据集/跨实验床失败已是既成事实（docs/11、38、41）。30–60 分钟正常基线扩展（victim4/victim7 已在跑）比下载任何新数据集都更直接。
3. **四分类瓶颈是目标域 Brute 样本，不是数据集**：9 个 Brute 窗/153 flow 是硬约束；UNSW 无 Brute、CIC-DDoS2019 无 Scan/Brute、CTU/BoT 无四类；ToN 标签勉强可映射但 NetFlow 特征 + 2.47GB 下载 + 新管线，换不来目标域泛化。CICIDS2017/2018-improved 已覆盖四类标签且已在本地，外部数据能做的它们都能做。
4. **时间成本**：现在是 12-28，毕业设计收尾期；每新增一个外部数据集≈1–3 天新管线 + 一天实验 + 写作/答辩解释，且大概率重复“跨数据集掉点”的负结果；收益远低于直接做本地正常图 + VM 扩展。

### 5.2 如果只能再加一个外部数据集：UNSW-NB15（可选、延后）

**适用条件**：只有当导师/评审明确要求“在公开图异常检测基准（AutoGraphAD/Anomal-E 同款 UNSW-NB15）上汇报”，或本地正常图结果完全无法支撑路线1时，才值得加。

**收益**：

- 与 AutoGraphAD 同数据集，可做“正常-only 图自编码器”在公开基准上的对照（AutoGraphAD 0% 污染 F1 84.23% 是现成参照）；
- 纯正常图数量为数千量级（按 2.54M flow / 27 天 / 180s 窗估算，需下载后统计），远多于 VM，能支撑 graph-level 训练；
- 学术免费、体量小（4 个 CSV，约 0.6GB）。

**代价/限制**：

- 特征不兼容：49 维（NetFlow/NFStream/Argus 风格）vs 当前 76 维 CICFlowMeter；要另写 flow 抽取/映射/图构建/标准化，约 1–2 天；
- 图 schema 不同：只有 IP + connection 节点，无 service 节点；只有约 49 个唯一主机（旧审计口径），图结构表达有限；
- 标签空间不匹配 VM 四类：无 BruteForce；Reconnaissance≈Scan、DoS 可对应，其余类别无法映射；**只能服务路线1，不能服务四分类**；
- 下载时点：UNSW 研究站点当前 503，页面公告 2026-12-18 至 2027-01-04 停服；Kaggle/HuggingFace 镜像可用但需核验版本/许可，今天不应依赖；
- 与 VM 目标域的域差异仍在：即使 UNSW 结果好，也不能直接说“VM 上有效”。

**时点**：先做完“CICIDS2017 纯正常图 + VM 扩展正常基线”的路线1 pilot（见 §6）；若结果仍为负且时间≥1 周，再考虑 UNSW。

### 5.3 比“加数据集”更值得的替代：CICIDS2018-improved（已本地）

如果目标是“论文里多一个数据集/多一个域”，**优先用已在本地、76/76 特征可映射、四类标签齐全的 CICIDS2018-improved**，而不是下载 UNSW/ToN/BoT：

- 路线1：6,290 个纯正常分钟可抽 5,393 个 ≥20 flow 的正常窗；≤200 flow 的 1,957 个窗接近 VM 规模；可作第二源域；
- 四分类：Normal 59.35M、Scan 89,374、Brute 393,071（含 Attempted；不含则 94,197）、DoS/DDoS 3.215M；可与 CICIDS2017 组成双源外部训练，再在 VM 上做域适应/少样本；
- 成本：0 下载；只需从 34GB CSV 抽 76 维、建图；可先选 2–3 天/少量窗口（如 1,000 个正常窗 + 813 个混合窗）做子集，1 天内可跑通子集。
- 注意：2018 是独立实验床（与 2017/VM 都不同）；Botnet 有端口 8080/C2 捷径（docs/25–27），只做正常图/四类时不使用 Botnet 标签。

---

## 6. 今天能做什么 vs 不能做什么

### 6.1 今天（12-28 下午/晚上）可完成，且不需要新数据集

| 事项 | 数据 | 预计时间 | 产出 |
|---|---|---|---|
| 接收 victim4/victim7 的 30min 扩展正常抓包（14:18 启动，约 14:48 完成；截至 14:22 仍在采集）并切窗口 | `vm_lab/*normal_ext*`（正在写） | 完成后 10–20 分钟 | 各 +30 纯正常窗；9 个 campaign 的纯正常窗从 93 → 约 153 |
| 建 CICIDS2017 纯正常图集 | 1,934 个全正常 1-min 窗（`attack_flows==0`）；76 维 + IP/端口/协议/时间；可选加 23 维 temporal（现有 `temporal_features.pkl` 只覆盖 307 混合窗，需要重算） | 写脚本 30–60 分钟 + 运行 10–30 分钟 | `cicids2017_normal_graphs.pt`（1,934 图 / 1.69M flow）；可按 70/15/15 时间切；建议额外抽 50–100 flow/窗的 VM 规模子图 |
| 跑正常-only 图自编码器 pilot | 上表 + 307 混合攻击窗 + VM 93/27 窗 | 2–4 小时（CPU 视规模） | 源域 interior：正常 vs 307 混合窗 AUROC/AP；外部：VM 27 攻击 vs 93 正常；per-class 窗口召回；与 docs/67 GAE 对比 |
| 启动其余 VM 的 30–60min 正常扩展 | VM（不能由本子代理碰；由 lead/其他代理执行） | 每台挂机 30–60 分钟（可并行） | 目标域正常图到 363–633 窗（若 9 台都扩） |

**今天不要做**：下载 UNSW-NB15（官网停服；且要新管线）、ToN-IoT（2.47GB + NetFlow 管线）、BoT-IoT（16.7GB、无正常基线）、再下 CIC-DDoS2019 新日期（无纯正常窗、只有 DDoS）。

### 6.2 1–2 天可做（若时间允许）

1. CICIDS2018-improved 子集：抽纯正常窗（先 1,000 个）+ 813 个混合窗的 76 维，建图；作为第二源域跑路线1外部对照；
2. CICIDS2017 + CICIDS2018-improved → VM 四分类辅助训练/域适应对照（保留零样本失败基线作为对照）；
3. 加采 5–10 个 VM campaign，**改造 Brute 脚本**（多用户/多目标/更长尝试，让每窗 Brute flow 从 17 提升到数百；否则 10 个 campaign 也只有 170 条）；
4. 若要路线1真正 graph-level：设计整窗分数（图级池化/重构误差聚合）并在 VM 扩展正常图 + 27 攻击窗上做严格 per-class 评测。

### 6.3 不建议/不可今天做

- UNSW-NB15、ToN-IoT：新特征体系 + 新图 schema + 下载/核验 ≥1–2 天，且不能解决 VM 域问题；等路线1本地 pilot 结果再决定。
- BoT-IoT：无正常基线，直接排除。
- 继续在 CIC-DDoS2019/CTU-13 上扩展：前者无纯正常窗、仅 DDoS；后者仅 Botnet 且特征不同。

---

## 7. 复现口径与文件索引

**统计命令（在仓库根目录）**：

```bash
# VM：窗口 / 纯正常窗 / 四类计数
.venv/bin/python - <<'PY'
import pandas as pd
lab = 'datasets/experiments/vm_lab/'
files = {'c6': ['lab_campaign6_predictions.csv'], 'c7': ['lab_campaign7_predictions.csv'],
         'c8': ['lab_campaign8_predictions.csv'],
         'victim2': ['new_machine_normal_predictions.csv', 'new_machine_attack_predictions.csv'],
         'victim3': ['new_machine3_normal_predictions.csv', 'new_machine3_attack_predictions.csv'],
         'victim4': ['new_machine4_normal_predictions.csv', 'new_machine4_attack_predictions.csv'],
         'victim5': ['new_machine5_normal_predictions.csv', 'new_machine5_attack_predictions.csv'],
         'victim6': ['new_machine6_normal_predictions.csv', 'new_machine6_attack_predictions.csv'],
         'victim7': ['new_machine7_normal_predictions.csv', 'new_machine7_attack_predictions.csv']}
for tag, fs in files.items():
    d = pd.concat([pd.read_csv(lab + f, usecols=['window_1min', 'label']) for f in fs])
    g = d.groupby('window_1min').label.value_counts().unstack(fill_value=0)
    pure = g[(g.drop(columns=['Normal'], errors='ignore').sum(axis=1) == 0)]
    print(tag, 'windows', len(g), 'pureN', len(pure), 'flows', d.label.value_counts().to_dict())
PY

# CICIDS2017：全正常 1-min 窗口
.venv/bin/python - <<'PY'
import pandas as pd
w = pd.read_csv('datasets/CICIDS2017_clean/windows_1min.csv')
pure = w[w.attack_flows == 0]
print('pure windows', len(pure), 'flows', int(pure.flows.sum()),
      '>=20', int((pure.flows >= 20).sum()), '>=40', int((pure.flows >= 40).sum()))
PY

# CICIDS2018-improved：纯正常分钟与四类 flow 计数
.venv/bin/python - <<'PY'
import pandas as pd
d = pd.read_csv('datasets/experiments/cicids2018_improved/minute_label_counts.csv')
g = d.groupby('minute').agg(n=('n', 'sum'))
atk = d[d.label != 'BENIGN'].groupby('minute').n.sum().reindex(g.index).fillna(0)
pure = g[atk == 0]
print('pure-normal minutes', len(pure), 'flows', int(pure.n.sum()),
      '>=20', int((pure.n >= 20).sum()))
def m(l):
    l = l.replace(' - Attempted', '')
    return {'BENIGN': 'Normal', 'Infiltration - NMAP Portscan': 'Scan'}.get(
        l, 'BruteForce' if l in ('SSH-BruteForce', 'FTP-BruteForce') else
        'DoS-DDoS' if l.startswith(('DoS ', 'DDoS')) else 'Other')
print(d.assign(c=d.label.map(m)).groupby('c').n.sum().to_dict())
PY

# CIC-DDoS2019：纯正常分钟
.venv/bin/python - <<'PY'
import pandas as pd
for p in ['datasets/raw/CIC-DDoS2019/minute_counts_03-11_dedup.csv',
          'datasets/experiments/cicddos2019_0112/minute_counts_raw.csv']:
    d = pd.read_csv(p); pure = d[d.attack == 0]
    print(p, 'pure minutes', len(pure), 'pure flows', int(pure.flows.sum()))
PY
```

**相关文件**：

- VM 预测/窗口：`datasets/experiments/vm_lab/*_predictions.csv`、`*_window_metrics.csv`；冻结评估 `results/v21_highcount_eval.json`；扩展采集脚本 `lab/run_normal_extended.py`（14:18 起运行 victim4/victim7 各 30min）；路线1 graph-level 原型 `lab/vgae_anomaly_proto.py`（写本文时新增，尚未见结果）。
- CICIDS2017：`datasets/CICIDS2017_clean/`（`clean_summary.json`、`windows_1min.csv`、8 个 `*.csv.gz`）；现有混合图 `datasets/experiments/window_graphs_6class/`（307 窗）；建图参考 `scripts/_build_window_graphs.py`。
- CICIDS2018-improved：`datasets/raw/CICIDS2018_improved/extracted/`（10 个 CSV，34GB）；`datasets/experiments/cicids2018_improved/minute_label_counts.csv`、`day_label_summary.csv`；特征映射 `results/cicids2018_improved_feature_mapping.csv`；说明 docs/25。
- CIC-DDoS2019：`datasets/raw/CIC-DDoS2019/`、`datasets/experiments/cicddos2019_0112/`；结论 docs/11、21。
- 其他：docs/02c（UNSW/NSL 审计，旧版本）、docs/28（多 C2 调研）、docs/29（CTU-13 pilot）、docs/38/39（VM 域内/标签效率）、docs/41（零样本失败）、docs/43（二分类 baseline）、docs/45/46（CICIDS-only 与联合正常训练）、docs/64（v2.1 冻结）、docs/65（下一阶段计划）、docs/66（Normal 消融）、docs/67（GNN 异常 pilot 负结果）。

**外部事实来源**：

- AutoGraphAD: <https://arxiv.org/html/2511.17113v3>（180s 窗、IP+connection 节点、0/3.36/5.76% 污染、0% 下 UNSW-NB15 F1 84.23%）；代码 <https://github.com/georgeani/AutoGraphAD>
- UNSW-NB15 官方: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>（2,540,044 记录、4 CSV、9 类攻击、学术免费；当前站点 503/停服公告）
- ToN-IoT 官方: <https://research.unsw.edu.au/projects/toniot-datasets>；NF-ToN-IoT-v2 规模/43 特征/2.47GB 见 arXiv:2101.11315
- BoT-IoT 官方: <https://research.unsw.edu.au/projects/bot-iot-dataset>（pcap 69.3GB、>72M 记录、flow CSV 16.7GB）
- CICIDS2017: <https://www.unb.ca/cic/datasets/ids-2017.html>；CIC-DDoS2019: <https://www.unb.ca/cic/datasets/ddos-2019.html>
- CICIDS2018-improved: <https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html>（Liu et al., IEEE CNS 2022）
- CTU-13: <https://www.stratosphereips.org/datasets-ctu13>

---

## 8. 需要 lead 决策的点

1. 路线1的评测口径要定为 **A（AutoGraphAD-like flow 级打分 + 窗口聚合）** 还是 **B（整窗 graph-level 单分数）**？两者对数据和模型头的要求不同，A 可复用现有 307 混合窗 + 1,934 正常窗，B 需要额外图级头/聚合；不要把两者混成一个“GNN 异常检测”。
2. 是否接受“路线1只在 CICIDS2017/2018 源域内做正常-only 图异常 + VM 只做外部/目标域小样本验证”的叙事？若必须“VM 上正常-only 图级有效”，则**必须**延长 VM 正常基线（≥30–60min，建议多台）并增加 Brute 攻击窗；这比换/加数据集更关键。
3. 四分类是否愿意把 CICIDS2017/CICIDS2018-improved 做辅助源域、以 VM 扩展 campaign 为主？若愿意，今天不需要任何外部下载；若导师坚持“必须新公开数据集”，唯一候选是 UNSW-NB15，但需接受它只服务路线1、且最早 2027-01-04 才能从官网获取（镜像需核验）。

---

*本文只做评估与建议，未改动任何数据、模型、README/HANDOVER 或 docs/55–67。*
