# 2027 届本科毕设：时序异构图网络流量异常检测

**题目**：基于时序异构图神经网络的网络流量异常检测与攻击类型识别研究  
**学生**：史栩菘（F23016227）  
**专业**：数据科学与大数据技术  
**开题答辩**：2026-12-02  
**当前日期**：2026-12-29

---

## 0. 一句话状态

开题答辩已完成。导师反馈：**“异构一定要在项目中体现出来。”**  
目前已有异构图数据、HeteroGAT/GraphSAGE、异构 vs 同构消融、时序消融、4 类/7 类实验、跨数据集与 CICIDS2018 验证；下一步重点是把“异构”从概念变成**代码、图表、消融、案例图**四类可检查产物。

**2026-12-24 补充**：已在本机重新下载并校验 CICIDS2017，恢复原数据、7 类图与重训流程；完成 CIC-DDoS2019 外部验证。全部 131 个外部窗口上 AUROC 约 0.666–0.675，跨数据集泛化仍弱；详见 [CIC-DDoS2019 外部验证](docs/11-CICDDoS2019外部验证.md)。

**图结构探针**：16 个图拓扑统计特征单独用 XGBoost 即可达到 Macro-F1 0.9827；把同样特征加入 GAT（76→92 维 flow 输入，seed42）后 Macro-F1 从 0.6784 升到 0.8804，但仍低于加结构特征后的 XGBoost 0.9878。详见 [图结构信号与 GAT 结构特征实验](docs/14-图结构信号与GAT结构特征实验.md)。

**六类合并（2026-12-24）**：CICIDS2017 的 flow CSV 无法从源 IP 区分 DoS/DDoS，已将两类合并为 `DoS/DDoS` 并按原切分重训。3 seeds 结果：GAT plain Macro-F1 **0.8443±0.0146**、Accuracy 0.9813±0.0072；XGBoost plain **0.9548±0.0069**、XGBoost weighted **0.9550±0.0010**。原七类结果保留作对照。详见 [DoS/DDoS 合并六类实验](docs/16-DoS_DDoS合并六类实验.md)。

**六类结构增强**：把 16 个图结构特征加入 GAT 后，3 seeds Macro-F1 0.8750±0.0728（方差偏大）；3 seed 概率集成达到 **0.9337**，但 XGBoost + 同结构特征为 **0.989 左右**，GAT 仍落后。详见 [六类结构增强与集成实验](docs/17-六类结构增强与集成实验.md)。

**时序持续性（2026-12-24）**：补上因果跨窗口 host–service 重复访问、活跃窗口数、last gap、streak 等 23 个时序特征后，六类 GAT 的 3-seed 静态基线 Macro-F1 0.8443±0.0146、Accuracy 0.9813±0.0072；时序版 **5 seeds Macro-F1 0.9630±0.0163**、Accuracy 0.9977±0.0011、Botnet F1 0.8506±0.1149；5-seed 概率集成为 **0.9913**。同特征 XGBoost 单模型 0.9883；XGBoost+时序+结构 0.9937（GAT 集成与 XGB 单模型不可直接横比）。最初 3 seeds 的 0.9740 偏乐观；追加 seeds 后均值下降。注意这是热启动结果，不等于冷启动泛化。详见 [时序持续性特征实验](docs/18-时序持续性特征实验.md)。

**冷启动检查**：52/52 个 test 窗口都带有时序历史，当前切分无法做真正的冷启动测试；把 5-seed 时序 GAT 的时序特征改成无历史输入后，Macro-F1 0.9913→0.4217，证明它强依赖历史。真正无历史时应用静态六类 GAT（0.8443），不能把 0.4217 当作冷启动最优值。结果见 [six_class_temporal_coldstart_metrics.csv](results/six_class_temporal_coldstart_metrics.csv)。

**严格活动留出（2026-12-24）**：按时间间隔切成互不重叠的 episode，Botnet 只有 1 个 episode 被排除，其余 4 类 + Normal：train/val/test = 136/43/105 窗口。静态 GAT Macro-F1 0.5896±0.1357，时序 GAT 0.6980±0.0319，仍远低于原切分的 0.9630。但被留出的 episode 同时换了攻击子类型（FTP vs SSH、DDoS vs 慢速 DoS、XSS vs Web-BruteForce），因此这是“跨活动 + 跨子类型”的分布外测试，不能纯归因于时序失败。详见 [严格活动留出实验](docs/20-严格活动留出实验.md)。

**方案 B 跨天零样本（2026-12-24）**：CICIDS2018 处理后 CSV 无 IP，不能构图；改用 CIC-DDoS2019 用 **03-11 训练、01-12 未见日测试**（284 窗口 / 114,944 flow，含 6 个源训练未见攻击族）。目标日 Normal/Attack 二分类：静态 GAT AUROC **0.9990±0.0008**、Recall 0.9805±0.0072、FPR 0.0032；时序 GAT AUROC 0.9992±0.0005、Recall 0.9847、FPR 0.0069，**时序特征无增益**。3-seed 静态集成 AUROC 0.99977。目标日 first10 AUROC 0.9931。说明同实验床跨日二分类已饱和，但不等于跨环境或攻击类型泛化。详见 [方案B跨天泛化实验](docs/21-方案B跨天泛化实验.md)。

**跨天攻击类型 / 开放集（2026-12-25，负结果）**：把目标日 4 个名称对应的族当“已知族”、6 个新族当 unknown。已知攻击族 Macro-F1：GAT 静态 0.004、GAT 时序 0.001、XGBoost 静态 0.015、XGBoost 时序 0.083；`open-attack` AUROC：GAT 0.34/0.26，XGBoost 0.70/0.43。目标日 in-domain 诊断 macro-F1 也只有 0.423。**跨天类型识别与开放集未解决，GAT 仍低于 XGBoost**；`DrDoS_*` 与源域同名族是否同一口径本身也需审计。详见 [跨天攻击类型与开放集实验](docs/23-跨天攻击类型与开放集实验.md)。

**六类异构消融（2026-12-25）**：在最终 99 维时序 GAT、3 seeds、同协议下：full hetero **Macro-F1 0.9740±0.0069**；homogeneous 0.8172±0.0710；shared_params 0.9084±0.0224；no_host 0.7068；no_service 0.7552；flow-only MLP 0.6603。异构图结构、host/service 两类关系、类型特定参数和消息传递都有贡献。详见 [六类异构消融实验](docs/24-六类异构消融实验.md)。

**AUC 补充（2026-12-25）**：六类测试集 macro OvR AUROC：时序 GAT 5 seeds **0.999976±0.000034**（集成 0.999999），时序 XGBoost 3 seeds 0.999858±0.000095（集成 0.999841）。GAT 的 AUC 已经更高且接近饱和，不是弱项；目标是 AUC 时无需再优化，差距在阈值化 Macro-F1/Precision（尤其 Botnet 误报）。详见 docs/18 末尾。

**外部数据候选（2026-12-25）**：**Improved CSE-CIC-IDS2018**（CNS 2022）已下载、解压并核对：63,195,145 行/10 日，保留 IP/端口/时间/标签，修正原版标签；`Friday-02-03` 为纯 Botnet+Normal 日，按原规则可选出 **317 个 Botnet 混合窗口 / 3,726,150 flow（Botnet 126,073）**。300k 样本显示 Botnet Ares 为 10 个内部源 IP→1 个 C2:8080。详见 [外部数据集候选](docs/25-外部数据集候选-CICIDS2018-improved.md)。

**2018 Botnet 训练与端口捷径（2026-12-25）**：在 317 窗口上训练 3-seed 时序 GAT，test AUROC 1.0、默认 F1 1.0；但审计发现 **Botnet 126,073 条 100% 是目的端口 8080/TCP，BENIGN 仅 48 条用 8080**。单一规则 `dst_port==8080` 在 test 上 Recall 1.0、FPR 2e-6、F1 0.99997；不给端口时 XGBoost(76 特征) 也有 AUC 0.992。故这个“完美结果”几乎全是端口捷径，**不能作为异构图/主模型证据**；详见 [2018Botnet训练与端口捷径审计](docs/26-2018Botnet训练与端口捷径审计.md)。

**隐藏端口复训（2026-12-25）**：删除 service 节点及端口相关时序特征后，时序 GAT 3-seed test AUROC 0.999998、F1 0.99963；但全部 Botnet 只去往唯一 C2 IP `18.219.211.138`，BENIGN 去往该 IP 为 **0**，`dst_ip==C2` 规则三份切分均完美。端口隐藏后仍是 C2 IP 捷径；详见 [隐藏端口后仍存在C2-IP捷径](docs/27-隐藏端口后仍存在C2-IP捷径.md)。

**多 C2 数据集调研（2026-12-25）**：没有找到“76 维特征 + IP + 时间 + 多 C2”合一的数据集。已实际验证 **CTU-13**：13 个场景、7 个 Botnet 家族、约 10.6M 双向 flow、有 IP/时间，但只有 15 个 NetFlow 字段；**BH-KSU23**：76 维 CICFlowMeter 特征、7 个 C2 框架，但 CSV 无 IP/时间；**CESNET-CC25**：已完整下载并校验，32 个样本、6 个家族、27 个 C2 IP、160,745 条 Botnet flow + 194M benign flow，但 benign 83GB 解压、特征体系不同。详见 [多C2数据集调研](docs/28-多C2数据集调研.md)。

**CTU-13 跨家族 pilot（2026-12-25）**：训练 Neris/Rbot/Virut，测试 Menti/Murlo/NsisAy/Sogou 4 个未见家族（300/121/312 窗口）。时序 GAT 集成 test AUROC **0.9654**、AP 0.8205、F1 0.8038；高于 XGB（0.9420/0.6817/0.5621）和静态 GAT（0.9071/0.6718/0.6399）。但仅 Menti/Murlo 成功，NsisAy/Sogou 默认阈值 recall 0；raw SrcAddr 规则可几乎完美（IP 不能入特征）。详见 [CTU13跨家族pilot实验](docs/29-CTU13跨家族pilot实验.md)。

**CTU-13 失败家族诊断（2026-12-25）**：NsisAy 用其他家族训练时 AUC 0.8136、AP 0.0442、oracle F1 0.0976；但把 NsisAy 自己按时间切分，XGB 可达 AUC 0.9956、最佳 F1 0.91。说明不是标签噪声或阈值问题，而是跨家族行为差异（训练集 95% 是 Menti 25 端口 spam / Murlo 135 端口扫描，NsisAy 是 UDP/P2P/Web）。Sogou 只有 1 窗口/49 条，样本不足。详见 [CTU13失败家族诊断](docs/30-CTU13失败家族诊断.md)。

**CTU-13 图结构强基线（2026-12-25）**：给 XGBoost 补 16 个窗口内图结构特征后，`XGBoost+图结构+时序` test **AUROC 0.9412、AP 0.8328、F1 0.8755、FPR 0.0002**；时序 GAT 为 AUROC 0.9654、AP 0.8205、F1 0.8038、FPR 0.0022。GAT 排序更强，但 XGBoost 在 F1/AP/误报上更好；不能再说“完全打败 XGBoost”。详见 [CTU13图结构强基线](docs/31-CTU13图结构强基线.md)。

**真·时序异构图第一版（2026-12-25）**：在 CICIDS2017 六类上，把前一窗口的 flow/host/service 与当前窗口合并成时间扩展异构图（前窗 flow 无标签，共享 host/service 身份）。**只加前 1 窗**时，Macro-F1 从静态 0.8443 提升到 **0.9159±0.0376**；但仍低于手工 23 维时序特征的 **0.9740**（3-seed）；两者拼接为 0.9465±0.0431；K=2 为 0.8943、K=3（seed42）为 0.8656。时间图有信号，但当前“整窗拼接”设计不够好；距中期 2027-03-10 还有 76 天，计划 2027-01-22 前做一轮 host/service 记忆/GRU 的改进，否则按 go/no-go 收口。详见 [真时序异构图第一版pilot](docs/34-真时序异构图第一版pilot.md)。

**真时序异构图第二轮 / go-no-go（2026-12-25）**：第二轮显式时序边（仅前窗 host/service 副本，不含前窗 flow）3-seed Macro-F1 **0.9079±0.0170**，加 23 时序特征 seed42 仅 0.9187；仍未超过手工时序特征 **0.9740**。提前判定 No-Go：**不把真时序图版本保留为论文主模型**，主模型继续用现有 CICIDS2017 六类时序 GAT；两版时间图作为方法探索/边界结果。中期 2027-03-10 前剩余 75 天回到主线收尾。详见 [真时序异构图第二轮与go/no-go结论](docs/35-真时序异构图第二轮与go-no-go结论.md)。

**GAT + XGBoost 概率融合（2026-12-25）**：GAT 5-seed 集成（test 0.9913）与 XGBoost 强基线 3-seed 集成（test 0.9951）做概率晚融合。**固定 α=0.5** 的融合 test Macro-F1 **0.9981**、Accuracy **0.9999**，仅 7 条错误（全是 WebAttack→Normal）；val 选 α=0.6 得 0.9957（val 上 0.5/0.6 只差 0.0002，α 选择不稳）。这是 GAT+XGB 混合系统，不是 GAT 单模型胜出；采用时建议固定 0.5。详见 [GAT与XGBoost概率融合](docs/36-GAT与XGBoost概率融合.md)。

**VM 实验床首轮（2026-12-25）**：UTM 5.0.9 + Debian 11 ARM64，搭好 `lab-victim`(.2)/`lab-attacker`(.3)/`lab-normal`(.4) 三台 VM；完成 5 分钟 Normal→Scan→BruteForce→DoS 攻击 campaign、靶机 tcpdump 抓包 3.3MB、cicflowmeter 提取 4,244 条 flow、重算 23 时序特征并送静态/时序 GAT 集成。**工程链路跑通，但 CICIDS2017 模型零样本直接测 VM 全判 Normal（accuracy 0.048，Macro-F1 0.023，AUROC 0.46–0.48）**；另有实现发现：cicflowmeter 0.1.6 错用 IP flags 当 TCP flags、schedule 时区差 8 小时，均已修复。详见 [VM实验床首轮](docs/37-VM实验床首轮-端到端跑通但零样本识别失败.md)。

**VM 实验床第二轮（2026-12-25 22:13–22:43）**：重跑 HTTP-flood DoS 的 campaign2 + 完全留出的 campaign3（各约 6,500 条 flow）；**CICIDS2017 零样本仍全判 Normal**。改为 VM 域内训练：campaign1→campaign2 的 Macro-F1 **0.617**（Scan/BruteForce 正确，DoS 因 hping SYN→ab HTTP 形态不同而全漏报）；**campaign1+campaign2→campaign3 的时序 GAT 达到 Accuracy 1.000、Macro-F1 1.000（3 seeds 均为 1.0）**（静态 GAT 0.611，DoS 全漏）。说明“VM 域内训练+新会话测试”能成功，但不是跨数据集泛化；攻击形态变化仍失败。详见 [VM实验床第二轮](docs/38-VM实验床第二轮-域内训练成功.md)。

**Web 报警看板（宿主机版，campaign8 回放，2026-12-26 21:12；已被 VM 内 Tk 前台取代）**：新增本地 Web 前台 `web/` 与 `lab/serve_dashboard.py`；`http://127.0.0.1:8765/` 回放 campaign8，进入 Scan/DoS/Brute 窗口时红色告警 + 声音 + 告警列表。当前是回放模式，实时流式检测待接。详见 [Web报警看板-campaign8回放](docs/48-Web报警看板-campaign8回放.md)。

**新正常背景/新攻击工具验证（campaign6–8，2026-12-26 21:06）**：换新背景（HTTP80+8080+iperf3）后，旧 ab flood 检出从 1.0 掉到 Recall 0.213（AUROC 0.882，DoS 类 0.001）；同背景换成新工具 slowhttptest 慢 POST，AUROC 0.9983、Recall 0.992；去掉 iperf3 只留 HTTP80+8080 后 ab 恢复 1.0。结论：新攻击工具不是主要障碍，**正常背景中的 bulk 流量是主要迁移难点**；docs/46 的乐观结论只适用于老正常背景。详见 [新正常背景与新攻击工具验证](docs/47-新正常背景与新攻击工具验证-campaign6-7-8.md)。

**第二层改进：CICIDS Normal + 目标 Normal 联合 AE（2026-12-26 20:38）**：训练= CICIDS2017 Normal 30,000 + 目标 Normal 70%；目标 Normal 留出 30% 只做阈值；目标攻击只用评估。AE 在 c1–c5 全部 AUROC **0.9991–1.000**、Recall@目标FPR1% **1.0**（c1 1.0、c2 0.9991、c3/c4 1.0、c5 0.9999）。解决了 docs/45 中 ab HTTP 失败的问题；仍无攻击标签。接下去需新正常背景/新攻击工具验证。详见 [第二层改进](docs/46-第二层改进-CICIDS与目标正常流量联合训练的异常检测.md)。

**第二层：只用 CICIDS2017 Normal 的异常检测（2026-12-26 20:31）**：严格只用 CICIDS2017 train 的 30,000 条 Normal 训练 Autoencoder/IsolationForest；冻结后只用目标 VM 的 Normal 分数定阈值。结果**部分成功**：c1 hping SYN DoS（AUROC 0.996、Recall 0.996）和 c5 Slowloris（0.989、0.992）能检出；c2/c3/c4 的 ab HTTP flood 失败（AUROC 0.27–0.32、Recall 0.21）。若要达到“外部 Normal→VM 可用”，下一步需用目标 Normal 做训练/对齐，仍不使用攻击标签。详见 [第二层-只用CICIDS正常流量训练的异常检测](docs/45-第二层-只用CICIDS正常流量训练的异常检测.md)。

**只用正常流量的异常检测 baseline（2026-12-26 20:22）**：不依赖目标攻击标签，只用 Normal 流量训练 IsolationForest / Autoencoder（99 维）并用目标正常流量分数分位定阈值。固定 c1+c2 正常训练 → c3/c4/c5：Autoencoder AUROC 1.0、AP 1.0、目标 FPR1% 时 Recall 1.0；留一 campaign 训练下 Autoencoder 五个 campaign 均 AUROC≈1、Recall≈1（IsolationForest 较弱）。这是更接近“新机器只需正常流量”的可行路线；尚需接图模型、换正常背景/新攻击工具验证。详见 [只用正常流量训练的异常检测baseline](docs/44-只用正常流量训练的异常检测baseline.md)。

**VM 二分类 baseline（2026-12-26 20:15）**：按“先判断有没有攻击、再细分类型”的路线，现有 c1–c5 重标为 Normal/Attack。c1 训练时单 all 模型对 ab DoS 的 Recall 仅 0.214，但 `max(all, temporal)` 在 c2/c3/c4/c5 全到 AUROC 1、Recall 1、FPR 0；c1+c2 训练时 c3/c4 全对，c5 用 temporal-only 或 mean 融合 FPR 0。结论：VM 二分类成立，下一步做新正常背景/新攻击工具验证，再做类型细分。详见 [VM二分类baseline](docs/43-VM二分类baseline-正常vs攻击.md)。

**模型优化阶段结论（2026-12-26 01:00）**：推荐 VM 域内使用“temporal-only DoS 专家 + 全 99 维通用分类器”的级联；5% campaign1 标注（215 条 flow）即可在 c2–c5 达 0.9986–0.9996；CICIDS 零样本、target norm、CORAL 均未解决，不能写成零样本泛化。详见 [模型优化阶段结论与下一步](docs/42-模型优化阶段结论与下一步.md)。

**零样本目标域归一化尝试（2026-12-26 00:19–00:20）**：用目标 campaign 的无标签 flow/temporal 统计重新标准化后，CICIDS2017 模型仍无法正确分类 campaign2 的攻击；campaign5 Slowloris 可检出 120/120 但 258 条 Normal 误报，static AUROC 反而从 0.938 降到 0.844。结论：不是干净的零样本解，不改用。详见 [零样本目标域归一化尝试](docs/41-零样本目标域归一化尝试.md)。另外试了无监督 CORAL 协方差对齐，campaign2/5 的时序 GAT 仍只有 Macro-F1 0.072/0.123，也失败。

**级联新攻击形态验证（2026-12-26 00:06–00:18）**：新增 campaign4（ab HTTP flood 复现）与 campaign5（Slowloris 慢 HTTP DoS）。c1 训练的级联在 c4 **0.9998**、c5 **0.9998** Macro-F1；全 99 维模型 c4 0.617、c5 0.555（Slowloris 120 条全误判 BruteForce）；temporal-only 在 c5 DoS F1=1.0 但 Scan F1=0；零样本 c4/c5 仍全判 Normal。详见 [级联独立验证](docs/40-级联跨攻击形态独立验证-campaign4与Slowloris.md)。

**VM 模型优化（2026-12-25 23:12–23:43）**：只做模型、不采新数据。①标签效率：campaign1+2 全图保留（transductive），只标注 1%（111 条 flow）时从头训练也能在 campaign3 到 1.0；5–10% 的预训练微调约 0.988；说明标签不是瓶颈。②跨攻击形态：全 99 维模型从 hping SYN→ab HTTP 时 DoS F1=0；temporal-only 能跨形态识别 DoS 但 Scan 不稳定；**级联模型（temporal-only DoS 专家 + 全特征通用分类器）**在 campaign2/3 均 **0.9998 Macro-F1**，反向 ab→hping 为 0.968（全特征仅 0.573）。仍是 VM 域内/跨攻击形态优化，不是零样本泛化。详见 [模型优化](docs/39-模型优化-标签效率与跨攻击形态级联.md)。

**GAT + 结构特征复验（2026-12-25）**：把同样的 16 个结构特征加给 GAT 后反而变差：时序 GAT AUROC 0.9654→0.9203、AP 0.8205→0.7074、F1 0.8038→0.5739；静态 GAT F1 0.6399→0.7087 但 AP 0.6718→0.4238。训练验证集很高、测试下降，属于对训练家族结构统计的过拟合；仍不如 XGBoost+结构+时序。详见 [CTU13-GAT加结构特征复验](docs/32-CTU13-GAT加结构特征复验.md)。

**加结构特征失败原因（2026-12-25）**：结构特征跨家族明显偏移（`dst_unique_src` 训练均值 494.5，test 家族 135.8–282.1；`dst_over_src_deg` 486.8→127.7–273.6），且与标签的相关在 test 上变弱或变号。GAT 的消息传递已包含部分结构信息，再加大手工统计既冗余又放大训练家族特有拓扑；XGBoost 反而更会用这些表格统计。详见 [CTU13加结构特征失败原因分析](docs/33-CTU13加结构特征失败原因分析.md)。

**收尾路线（2026-12-24 会商）**：与子代理 `thesis-co-planner` 会商后，论文定位为“从同活动准在线到跨天冷启动：能力边界与评测协议”。最高优先级缺口是**跨天攻击类型识别 + 新族开放集**，其次为**六类异构消融**、**5-seed 对齐/窗口级 bootstrap CI**、论文正文与图表。详细优先级、口径、答辩问题与禁用表述见 [毕业设计完成路线](docs/22-毕业设计完成路线.md)。

> **换电脑/交接**：先看 [HANDOVER.md](HANDOVER.md)。仓库只含文档、结果表和脚本，不含原始数据/大图/模型。  
> **运行脚本**：先看 [scripts/README.md](scripts/README.md)，换机器后需要改脚本顶部路径。

---

## 1. 导师意见与整改

原文见：[开题答辩意见与整改计划](docs/01-开题答辩意见与整改计划.md)

核心整改：

1. 论文/PPT 增加**异构图表**：节点类型、边类型、特征、标签；
2. 代码说明 `HeteroData` + `HeteroConv` + 多 edge type；
3. 实验补**异构 vs 同构**、**边类型消融**、**类型特定参数 vs 共享参数**；
4. 案例图：Scan 星形扇出、DDoS 扇入、Botnet 周期外联；
5. 答辩时 30 秒能说清“异构体现在哪”。

验收标准：论文有图表、代码有实现、实验有消融、答辩能讲清。

---

## 2. 数据位置

当前实际可用路径（macOS 本机；旧 Windows 路径是交接前的历史记录）：

| 数据 | 当前路径 | 说明 |
|---|---|---|
| CICIDS2017 原始 CSV | `datasets/raw/CICIDS2017/extracted/TrafficLabelling/` | 8 个 CSV；下载记录见 docs/11、docs/12 |
| CICIDS2017 清洗版 | `datasets/CICIDS2017_clean/` | 8 个 `.csv.gz`、2,830,540 条 flow |
| CIC-DDoS2019 | `datasets/raw/CIC-DDoS2019/` | 03-11 / 01-12；跨天实验见 docs/21 |
| 实验结果与图 | `datasets/experiments/` | 六类图、时序特征、跨天图、指标与模型；不进 Git |
| CICIDS2018 | 本机无原始文件 | 只用过历史验证文件做多源口径核查；其 Hugging Face 处理后 CSV 无 IP，不能构图 |
| UNSW-NB15 / NSL-KDD | 本机无原始文件 | 早先环境的 in-domain 结果，仅作历史对照，不进当前主线 |

> 说明：本仓库**不包含原始数据和大图文件**（CICIDS2018 4GB、seven_window_graphs.pt 300MB 等），只保留汇总、文档和小的结果表。  
> 如果数据已移动到其他目录，以本文件记录为准并同步修改路径。

---

## 3. 数据集总览

| 数据集 | 角色 | 规模 | 字段 | 标签 |
|---|---|---:|---:|---|
| CICIDS2017 | 主实验 | 2,830,540 flow | 93 列（清洗版，76 特征） | Normal + 6 类攻击 + Other |
| UNSW-NB15 | 独立验证 | 2,059,415 flow | 50 列 | normal + 9 类攻击 |
| NSL-KDD | 传统基线 | 125,973 / 22,544 | 43 列 | 23/38 个标签 |
| CSE-CIC-IDS2018 | DDoS 多源性验证 | 7,948,748 flow | 84 列 | Benign + DDoS |

> 说明：UNSW-NB15、NSL-KDD、CICIDS2018 是早先环境的历史验证/口径核查，当前本机没有原始数据；当前可复现主线是 CICIDS2017 与 CIC-DDoS2019。不要把它们与当前主结果放在同一张“跨数据集验证”表里。

CICIDS2017 清洗后标签：

| 标签 | 数量 |
|---|---:|
| Normal | 2,272,895 |
| DoS | 252,660 |
| Scan | 158,930 |
| DDoS | 128,027 |
| BruteForce | 13,835 |
| WebAttack | 2,180 |
| Botnet | 1,966 |
| Other | 47 |

---

## 4. 实验进度与关键结果

完整记录：[实验记录](docs/03-实验记录.md)  
总报告：[实验总报告](docs/04-实验总报告.md)

| 轮次 | 内容 | 关键结果 |
|---|---|---|
| R0 | 数据质量检查 | 2,830,743 有效 flow；288,602 空行；8 个数据坑 |
| R1 | 数据清洗 | 去重后 2,830,540；1 分钟窗口 2,454 |
| R2 | 周五 XGBoost 基线 | 二分类 AUC 0.9989；4 类 Macro-F1 0.8191；随机切分 0.9581（虚高） |
| R3 | 单窗口 GNN | SAGE/GAT F1 约 0.95；XGBoost 0.9993 |
| R4 | 多窗口二分类 | 校准阈值后 SAGE 0.917、XGBoost 0.921 |
| R5 | 4 类窗口实验 | GAT 0.9733；无类别权重 0.9843；XGBoost 0.9912 |
| R6 | 结构消融 | 异构 0.968 vs 同构 0.754；去 host 0.855；去 service 0.917 |
| R7 | 时序消融 | 静态 0.810 → 时序 0.874（+6.4） |
| R8 | 跨数据集 | CICIDS→UNSW AUC 0.548；UNSW→CICIDS 0.287；负迁移 |
| R9 | 外部验证 | UNSW AUC 0.9982；NSL 二分类 0.9676 |
| R10 | 7 类全周实验 | GAT 0.8276；XGBoost 0.9328；DoS/DDoS 混淆严重 |
| R11 | 7 类 3 seeds | GAT 0.7814±0.0731；XGBoost 加权 0.9300±0.0024 |
| R12 | GAT embedding 融合 | seed42 0.9563；3 seeds 均值 0.8912（不稳定） |
| R13 | 层次分类 + DoS/DDoS 专家 | 0.8940，低于 flat 0.9300；stage3 全判 DDoS |
| R14 | CICIDS2018 多源性验证 | DDoS 10 源 → 1 目的；CICIDS2017 flow CSV 只见单网关源（官方称 3 台攻击机，可能被 NAT 折叠）；CIC-DDoS2019 03-11/01-12 CSV 也都只有两端 IP |
| R15 | CIC-DDoS2019 外部验证 | 同 76 特征、131 个混合窗口；全部窗口 AUROC GAT 0.666 / XGB 0.666；时间留出 Syn-only XGB 0.969；目标域内 XGB 0.9999，目标域内 GAT 0.989；跨数据集泛化仍弱 |
| R16 | 图结构信号诊断 | 16 个拓扑统计特征单独 XGBoost Macro-F1 0.9827；GAT 加结构特征 0.6784→0.8804（seed42），结构信号强但 GAT 仍未达到结构 XGBoost 0.9878 |
| R17 | DoS/DDoS 合并六类实验 | 3 seeds：GAT plain 0.8443±0.0146、XGB plain 0.9548±0.0069、XGB weighted 0.9550±0.0010；GAT Accuracy 高但 Botnet F1 仅 0.377 |
| R18 | 六类结构增强与集成 | GAT 加 16 结构特征 0.8750±0.0728；3 seed 集成 0.9337；同特征 XGB 约 0.989，GAT 仍低于强基线，Botnet 仍是瓶颈 |
| R19 | 时序持续性特征 | GAT + 23 个因果时序特征（5 seeds）：Macro-F1 0.9630±0.0163、Accuracy 0.9977、Botnet 0.851；5seed 集成 0.9913；同特征 XGB 0.9883；叠加 16 结构特征反而 0.9074 |
| R20 | 结构入节点 / Focal 负结果 | 时序 GAT + host/service 结构特征 0.9418±0.0381；时序 GAT + Focal γ=2 0.9449±0.0311；都低于时序 GAT 的 0.9630，未采用 |
| R21 | 冷启动边界检查 | 52/52 个 test 窗口都有时序历史；5seed 时序 GAT 在无历史输入下 0.9913→0.4217（分布外，不是重训冷启动模型）；无历史应回退静态 GAT 0.8443；真正冷启动仍待新活动留出验证 |
| R22 | 严格活动留出 | 排除仅一个 episode 的 Botnet，4 类 + Normal，按 episode 留出：静态 0.5896±0.1357、时序 0.6980±0.0319；留出 episode 同时换子类型，属跨活动+跨子类型分布外测试 |
| R23 | 方案 B 跨天零样本 | CIC-DDoS2019 03-11→01-12 二分类：静态 GAT AUROC 0.9990±0.0008 / Recall 0.9805 / FPR 0.0032；时序无增益；目标日含 6 个源未见攻击族但只验证了 Normal/Attack 检出 |
| R24 | 跨天类型/开放集 | 4 已知族+6 新族：known-attack Macro-F1 GAT 时序 0.001、XGB 时序 0.083；open-attack AUROC GAT 0.26–0.34、XGB 0.43–0.70；in-domain 目标 macro-F1 0.423；类型/开放集泛化失败 |
| R25 | 六类异构消融 | 3 seeds：full hetero 0.9740±0.0069、homogeneous 0.8172±0.0710、shared_params 0.9084±0.0224、no_host 0.7068、no_service 0.7552、MLP 0.6603；异构图/两类关系/类型特定参数均有贡献 |

### 2026-12-28 最新补充（最终主模型统一为异构图 GNN）

**口径**：CICIDS 六分类、VM 四分类、VM few-shot 二分类的主模型都是时序异构图 GAT；only-normal 异常检测线用异构图 VGAE。MLP、普通 AE v2.1、`n`/host-count 规则只作 baseline 或消融，不作最终主模型。

- **CICIDS2017 六分类（主结果）**：时序异构图 GAT 5-seed Macro-F1 **0.9630±0.0163**、5-seed 集成 **0.9913**；异构消融 full hetero **0.9740**，homogeneous 0.8172、no_host 0.7068、no_service 0.7552。详见 [docs/18](docs/18-时序持续性特征实验.md)、[docs/24](docs/24-六类异构消融实验.md)。
- **VM 四分类（victim8 留出）**：36 窗 / 5,825 flow；full / 5% / 1% 攻击标签三档 Macro-F1 均为 **1.0000**、四类 Recall 1.0。但 MLP-99 full 也达 0.9998；GAT 唯一可见优势在 1% 标签的稀有类 Brute（0.941–1.0 vs MLP-76 0.529）。同 lab/day、3 个攻击窗、17 条 Brute，非 open-world。详见 [docs/73](docs/73-vm-multiclass-gnn.md)。
- **VM 四分类 leave-one-victim-out（2026-12-28 23:04）**：victim4/5/6/7 四折；victim8 始终不参与训练/scaler/标签 mask。full 标签 GAT 四折 Macro-F1 全 **1.0000**；1% 标签 **0.9991±0.0016**，四折 BruteForce recall 全 **1.0**。同条件 MLP-99 1% 为 **0.9443±0.0644**（victim6 最低 0.8426，Brute recall 0.9412；victim4 0.9348，Brute recall 0.5882），MLP-76 为 **0.8121±0.0835**；full 标签 MLP-99 仍 0.9981±0.0019。结论：victim8 上“1% 稀有类 Brute”的优势在 4 个其他目标上可复现；但 full 下 MLP-99 仍接近 ceiling，仍同 lab/day，victim2/3 未做 held-out。详见 [docs/77](docs/77-VM四分类leave-one-victim-out.md)。
- **VM 四分类 XGBoost-99 基线（2026-12-29 09:32）**：同 99 维 target-normal 特征、同 mask、同 seeds 补上 XGBoost。victim8：GAT full/5%/1% 均 1.0000；XGBoost-99 = **1.0000 / 0.9920 / 0.9920**（Brute recall 0.9412）；MLP-99 = 0.9998/0.9920/0.9920。LOVO：full GAT 与 XGBoost 都 **1.0000**；1% GAT **0.9991±0.0016**、XGBoost **0.9979±0.0033**、MLP-99 0.9443、MLP-76 0.8121；XGBoost 的 1% Brute recall 仅 victim6 为 0.9412。**GAT 仍是总体最好，但相对 XGBoost 的优势非常小且不单调**（1% 均值 +0.0012；victim4 1% XGBoost 1.0 > GAT 0.9963，victim6 1% GAT 1.0 > XGBoost 0.9922，victim7 打平）；相对 MLP-99/76 的优势更明显。不能写“GAT 稳定优于 XGBoost”。详见 [docs/78](docs/78-VM四分类XGBoost基线.md)。
- **VM few-shot 二分类（victim8 留出，新增）**：Normal vs Attack，用 **full / 5% / 1% 目标攻击标签**（Normal 全可用；1% 仅 444 条 Attack 标签），**不是 normal-only 异常检测**。主模型 GAT 的 3-seed 集成三档 **AUROC 1.0000、AP 1.0000、Recall@train-calibrated 1% = 1.0000**；1% 时 victim8 FPR 0.896%（16/1,785，全部是 DoS 窗内背景 Normal，30 个 `normal_ext` 窗 0 FP）。窗口主规则三档均 **3/0/0/33**（3 攻击窗、33 正常窗）。**同条件基线与 caveat**：MLP-99、XGBoost-99、LogReg-99 三档也是 AUROC/AP/Recall 1.0000（XGB victim8 FPR 0.112%）；GAT 仅在 OR 窗口 FP 上更少（0 vs XGB 2、LogReg 6–7、MLP-99 1–4、MLP-76 3–4），不能宣称 GAT 优于 XGB/MLP；full budget 的 GAT seed 2027 崩塌（AUROC 0.5288，只抓到 Brute），3-seed AUROC 均值 0.8429±0.2221，而 XGB/LogReg/MLP 无崩塌。详见 [docs/75](docs/75-vm-binary-gnn.md)。
- **多主机 VGAE 复验（条件性结果）**：victim6 良性基线含 normal6 + 良性 attacker `.3`，host/new-source 规则全失效，full hetero **3/0/1/1** vs 简单 `n` 2/0/2/1；victim7 复验 full hetero **3/0/0/2**，但简单 `n` 也 **3/0/0/2**；两 victim 上 homogeneous/no_service 均漏 Brute，no_host 接近打平。结论：异构图相对同构/缺关系可复现地更好；相对简单 `n` 的增益不稳健；margin 很薄。详见 [docs/68 §10–11](docs/68-vgae-prototype-notes.md)。
- **交互式 Web 看板 + 四分类实时流水线（2026-12-28 22:40 最终版）**：**Mac 网页为主**（`http://127.0.0.1:8765/`），实时 monitor 在 host 上拉取 victim8 每分钟 pcap 并做 3-seed full-label 时序异构图 GAT 推理，写本机 `multiclass_live_state.json`；同时把 state scp 到 victim8，保留 VM 镜像（`http://192.168.64.17:8765/` + Firefox ESR；当前 VM 镜像/Firefox 已停以释放资源，可重启）。支持**实时监测 / 留出测试 / 回放**三模式，自动轮询（实时 2s、测试 10s）+ 手动刷新 + 预算/范围/类型筛选 + 行点击详情 + 回放播放/步进/速度 + 告警跳转；旧 AE 回放移到 `/anomaly.html`。回放校验与离线六窗**完全一致**（Normal→Normal→Scan→Brute→DoS→Normal）。最新 live campaign（22:34–22:38）四窗全部预测正确：Normal 56 / Scan 1,080 / BruteForce 62 / DoS/DDoS 3,056 flow；Mac 网页从 0 窗自动更新到 4 窗，攻击时红色实时告警，结束后变琥珀色历史快照。**边界**：22:28 轮曾因 tcpdump 1 秒轮转把 DoS 切进 Brute 窗口，现已加 `--attack-delay 2`；这是**有目标攻击标签的 full-label 监督实时演示**，不是 normal-only；1 分钟级窗口延迟；推理仍在 host。详见 [docs/76](docs/76-四分类Web看板与实时流水线.md)。
- **前台**：victim8 的旧 Tk 四分类看板仍在；victim6/7/8 的 DPMS/light-locker 已修；normal8 密码框是无 autologin 的后端机正常现象。2026-12-28 21:25 用户允许后已重启全部 11 台 VM；复启时 victim4/5/6/7/8 与旧 lab-victim 上的 XFCE “Log out debian” 弹窗已用 Esc 关闭，victim8 看板可见。详见 [docs/74](docs/74-VM四分类前台与VM前台状态排查.md)。

### 2026-12-29 复现与创新路线（进行中）

- **目标转向**：先复现 E-GraphSAGE / Anomal-E / AutoGraphAD 的方法论，再在边级图上做服务感知、少样本与自监督创新；原 CICIDS/VM 主模型与结论不变。路线与全部细节见 [docs/79](docs/79-复现路线与创新设计.md)。
- **E-GraphSAGE 复现**：NF-UNSW-NB15-v2 10% 分层样本（239,027 flow）二分类 Weighted-F1 **0.9949**、Attack Recall 0.9975、FAR 0.53%；多分类 Weighted-F1 0.9829、Macro-F1 0.4932。同划分 XGBoost 二分类 Weighted-F1 0.9967、多分类 Macro-F1 0.6207，**GNN 没有稳定胜出**；NF-ToN-IoT 复现未对齐（binary Acc 0.9803 vs 论文 99.69%），已记为复现差距。
- **Anomal-E 复现**：NF-UNSW 0% 污染、IP 节点 + StandardScaler；DGI 100 epochs 后 PCA/IForest Macro-F1 **0.9250**、Accuracy 0.9867、Attack Recall 1.0、FAR 1.38%（test-tuned 超参、30k fit 子集）。重要发现：按公开 notebook 的 L2 行归一化 DGI 会塌缩（loss 卡在 2·ln2），StandardScaler 才能收敛。
- **CICIDS 边级迁移与创新原型**：host-IP 边级图很弱（Macro-F1 0.437）；host:port 才保留 flow 身份（0.762±0.030）。3-seed 严格消融：仅+23 时序 0.636；+edge residual + 类别平衡 0.843；**+service-aware 边特征 0.857±0.007（最佳 Macro）**；完整 99 维版 0.832±0.040、但 Accuracy 0.973/Weighted 0.975、稀有类 Recall 全 1.0。**仍低于 flow-node GAT 的 0.9740**。Anomal-E 式 DGI 预训练未提升 Macro-F1（0.868 vs 0.888），记为负结果；GAT+edge 融合也无增量（0.9912 vs 0.9913）。
- **VM 边级迁移（victim8 + LOVO）**：同配置直接迁移到 VM 四分类，victim8 不参与训练/scaler；victim8 full **1.0000**、1% **0.9998±0.0002**、BruteForce Recall 1.0、窗口准确率 1.0、normal_ext 误报 0。LOVO 四折（victim4/5/6/7；victim8 始终不参与训练）full **1.0000±0.0001**、1% **0.9994±0.0005**、四折 Brute Recall 全 1.0、窗口准确率 0.9984±0.0028。1% 标签与 GAT（0.9991±0.0016）打平，高于 XGBoost-99（0.9979±0.0033）、MLP-99（0.9443）、MLP-76（0.8121）。边界：同 lab/day、victim7 1% 有 1 个窗口误报、1% 不是 normal-only。
- **VM 76 维对照**：去掉 23 维时序后，victim8 full 0.9999、1% **0.9946±0.0036**、Brute Recall 1.0/0.9412/0.9412；明显低于 99 维完整版（1% 0.9998、Brute 全 1.0）。结论：CICIDS 上 Macro 最高的 76 维配置不能直接外推到 VM；VM 1% Brute 稳定性依赖时序特征，因此 CICIDS 边级分支用 76 维、VM 少样本分支用 99 维。
- **AutoGraphAD（官方 checkpoint + 官方预处理图，三档污染 CPU 推理复现）**：此前 FigShare 下载失败是**网络/WAF 原因**；打开系统代理后已下载官方 v2 的 0% / 3.5% / 5.7% 三档 checkpoint 与 val/test（MD5 均与 FigShare API 一致）。用官方 `create_vgae_for_loading` 加载、官方 `get_vgae_elbo` 打分、上游 README 参数（0%：α=0.1,β=0.5,γ=0.1,MSE,pct95；3.5%：α=1.0,β=0.1,γ=1.0,noMSE,pct95；5.7%：α=0.5,β=0.1,γ=0.5,MSE,pct95），connection 节点级 test：**0% Acc 0.9751 / F1 0.8221 / Recall 0.8410；3.5% 0.9708 / 0.7804 / 0.7824；5.7% 0.9747 / 0.8112 / 0.8163**。论文 Table 1 为 0.9769/0.8423/0.8798、0.9767/0.8403/0.8767、0.9760/0.8336/0.8642：**Accuracy 接近（差 0.13–0.59pp）但 F1/Recall 低 2–9pp，不能宣称逐格复现**。324 组官方网格显示：0% 若用 test 标签选最优可达 0.8483 F1、接近论文，但 3.5%/5.7% 即使 test 选参仍低；README 写 5.7% 为 10 Draws 而释放 checkpoint `sampling_rate=5`，释放资产可能与论文运行不完全一致。**未从零训练**（0% train 259MB 下载在 206MB 超时），也未重跑原始 parquet 构图。代码 `lab/repro_autographad_official.py`、`lab/repro_autographad_official_grid.py`；结果 `results/repro_autographad_official_{0pct,35pct,57pct}.json` 与 `results/repro_autographad_official_grid_{0pct,35pct,57pct}.json`；checkpoint 在 `results/autographad_assets/`。
- **AutoGraphAD 的方法级代理（早期补充）**：原数据不可得阶段新增 `ip_connection` VGAE 模式（flow=connection、host=IP、仅 con↔IP 边、结构分数）。3-seed 多数票：victim4 **6/0/0/4**、victim7 **6/0/0/3**、victim8 **3/0/0/2**；每个目标有 1 个 seed 正常窗误报，简单 `n` 规则同分，warm-up 仍告警。该代理保留作方法迁移对照，不替代官方数据上的推理复现。
- **主 GAT 决策层校准（val-only，不重训）**：加载 5 个主 GAT checkpoint 的 val/test 概率，在 val 上比较先验校准、全类坐标偏置、以及单参数 Botnet logit 偏置；test 仅最终评估。**单参数 Botnet 偏置 δ=3.8（由 val 5-seed 均值选出）** 将 test 5-seed 单模型 Macro-F1 从 **0.9630±0.0163** 提到 **0.9861±0.0097**、5-seed 集成从 **0.9913** 提到 **0.99931**；Botnet 单模型均值 F1 0.8506→0.9888，WebAttack 仍 0.9347。两折窗口 CV 均提升（5-seed 均值 +1.78pp / +3.35pp），集成不退化；全类坐标偏置 test 也涨（0.9776/0.9975）但 CV 一折崩到 0.9638，故不推荐。**边界**：这是决策阈值校准，不是新架构/新能力；Botnet 测试仅 238 flow，δ=3.8 较大，属探索性结果，需独立划分/外部数据复验；论文应并列报告默认 argmax 与校准版。详见 [docs/80](docs/80-主GAT决策层校准实验.md)。
- **边级服务感知模型轻量超参搜索（负结果）**：固定 service-aware + edge residual + class-balanced CE 76 维，只搜 hidden/dropout/lr 共 7 个单因素配置；筛选只在 seed 42 的 val 上做（`--skip-test`，不碰 test）。仅 lr=2e-3 略高于 base（val 0.8671 vs 0.8610），3-seed 正式确认后 test Macro-F1 **0.8581±0.0288**（0.8755/0.8174/0.8813）vs 基线 **0.8567±0.0071**（0.8604/0.8468/0.8629）：均值仅 +0.14pp、方差放大 4 倍，且 WebAttack/Botnet 单模型均值下降。**保留原配置 hidden=128 / dropout=0.2 / lr=1e-3**；结论：边级模型的收益来自设计（残差、类别平衡、服务语义），不是继续调参，CICIDS 主模型仍是 flow-node GAT。详见 [docs/81](docs/81-边级服务感知模型轻量超参搜索.md)。
- **VM 二分类 GAT 稳定性实验（10-seed 压测）**：full budget 10 seeds 中 **9/10 完美**，仅 seed 2027 崩塌（AUROC 0.5288、窗口 1/0/2/33）；**3/5/9/10-seed 概率集成全部 AUROC 1.0、36 窗 3/0/0/33**，120 个 3-seed / 210 个 4-seed 组合全部通过。结论：单 seed GAT 仍有约 10% 崩塌风险，但部署用 ≥3-seed 集成即可稳住；这是系统级缓解，不是修好了坏 seed。详见 [docs/82](docs/82-VM二分类GAT稳定性实验.md)。
- **各条线结果与模型对比总览**：[docs/83](docs/83-各条研究线结果与模型对比总览.md) 汇总 CICIDS 主模型、边级服务感知、VM 四分类、VM 二分类、normal-only 与复现/外部线的走向、最终最好模型和比较对象。
- **victim8 一键自动演示脚本**：`lab/auto_attack_victim8.py`。在 VS Code 中打开并 Run（无参数）默认执行完整 live 演示：检查 3 台 VM SSH → 确保 Mac 看板 8765 → 启动抓包/monitor/normal 背景 → 自动攻击 v8 一次（Normal→Scan→BruteForce→DoS/DDoS，约 4 分钟）→ 打印四窗结果。支持 `--dry-run`（只预演）、`--tail-normal`（5 窗）、`--start-vms`（VM 未开则启动）、`--mode attack-only --kind scan|bruteforce|dos|all`（只攻击、不启动抓包/monitor）。
- **victim8 攻击控制台（Web，8766）**：`http://127.0.0.1:8766/`；后端 `lab/attack_console.py`、页面 `lab/attack_console.html`。专门控制对 v8 的攻击：一键完整演示（Normal→Scan→Brute→DoS）；**单个攻击演示** Scan/BruteForce/DoS（各为 Normal+攻击 2 窗约 2 分钟，含抓包+monitor+看板联动）；只发全部/单个攻击（不启动抓包/monitor）；停止当前任务；实时显示看板/VM/campaign 状态、窗口结果和日志。与检测看板 8765 独立并互跳；只绑定 localhost。详见 [docs/84](docs/84-victim8攻击控制台.md)。
- **victim8 常驻实时监听 + 流量拓扑页（2026-12-29 下午）**：`lab/victim8_realtime_service.py` 常驻后台：victim8 持续 60s 轮转抓包、Mac 连续窗口推理（模型/窗口不变，不用 plan_label、不用预录历史）、自动告警；8765 新增 [实时拓扑页](http://127.0.0.1:8765/topology.html)：中心 victim8，外围 attacker/normal8 等 IP，实时流量蓝/灰边 + 窗口预测攻击边（Scan 黄、BruteForce 红、DoS 紫），红色告警条与最近告警/窗口列表自动更新。实测常驻自动检出 Normal→Normal→**Scan 1080→BruteForce 62→DoS 3056** 三攻击窗，告警约窗口结束后 3–12 秒写入。常驻运行时 8766 的“完整演示/单演示”按钮禁用，“只发送攻击”按钮只发攻击、由常驻服务检测；停止任务会同时停常驻监听。仍为 60 秒窗口级检测（不是逐包实时）。详见 [docs/85](docs/85-victim8常驻实时监听与拓扑页.md)。
- **8765 看板信息架构调整（2026-12-29 15:20）**：主看板顶部标签改为 **实时检测 / 最近回放 / 离线评估**。实时检测改读常驻服务 `web/data/realtime_state.json`（旧版会停在 14:44 的演示状态）；同时兼容旧 `multiclass_live_state.json`，常驻停止后旧演示仍可显示。最近回放改读当前生效实时状态的最近窗口（常驻最多 48 窗），支持播放/步进/速度与预测攻击跳转，不再回放 12-28 的静态留出测试；无人工标签，只展示模型预测。原“留出测试”保留并改名“离线评估”，页面顶部说明它是 36 窗/5,825 flow 的离线留出评估、不是实时。Chrome CDP 已验证：实时 18 窗、回放点 15:08 显示告警、播放/下一步、离线评估 6 行。详见 [docs/86](docs/86-8765看板信息架构调整-实时检测与最近回放.md)。
- **项目整体迁移（2026-12-29 16:23）**：按用户要求将整个毕业设计项目（约 199 GB，含 `.git`、`datasets/`、`.venv/`、`results/` 等全部内容）移动到 `/Users/polaris/项目/2027-thesis-network-anomaly`。用户写的 `/polaris/项目` 在本机不存在，实际新建目录为 `~/项目`（`/Users/polaris/项目`），因此保留项目名作为子目录。迁移前先归档了漏检 Brute 的实时状态/日志/原始 flow 到 `results/realtime_archive_20261229/`；迁移后修复 `.venv` 绝对路径（python 符号链接、pyvenv.cfg、脚本 shebang），并从新路径重启 8765/8766/常驻监听，16:25 首个新窗口 Normal 45 正常。旧路径已移除。详见 [docs/87](docs/87-毕业设计项目整体迁移到用户项目目录.md)。
- **助手交接文档（2026-12-29 16:33）**：新增根目录 [ASSISTANT_HANDOFF.md](ASSISTANT_HANDOFF.md)，集中记录迁移后路径、当前运行服务与健康检查/启停命令、近期工作、模型与数据摘要、已知问题（窗口漂移、Brute 漏检、单标签混合攻击、告警文案误导、前端待美化）、未完成任务和下一步计划；因 DeepSeek 服务器波动，供以后续接助手快速恢复上下文。
- **独立评审 + 冷启动/短窗实验 + 15 秒影子接入（2026-12-29 17:01–17:24，17:33 核对提交）**：新增 [docs/88 评审](docs/88-本科毕业设计综合评审与优化建议.md)（85/100）、[docs/89 冷启动与短窗](docs/89-冷启动适配与短窗口实验.md)、[docs/90 影子接入](docs/90-victim8短窗影子接入.md)、[docs/91 优化总表与验收计划](docs/91-毕业设计优化总表与验收计划.md)。离线结果：CICIDS 重启自适应集成 0.9585（直接重启 0.8403）；VM 60/30/15 秒时序集成 0.9982/0.9991/1.0000，固定后移 7 秒时 Brute 片段召回 0%/36%/81.82%。`lab/shadow15.py`（pid 16094，只读、不触发正式告警）已接入 8765 顶部“最新批次对照”，但结果仍随 60 秒文件轮转，15 秒在线即时要等 P0 的 A3 改造。17:17–17:20 顺序攻击复测主模型未再漏 Brute（17:18 Brute 17 flow），15 秒影子记录 Brute 9/8/8；旧 15:19 漏检归因未分离，按 docs/91 A6 受控复盘。详见 [ASSISTANT_HANDOFF.md](ASSISTANT_HANDOFF.md) §4.5/§7。

---

## 5. 当前结论（2026-12-28 更新，口径以 docs/18、24、68、73、75 为准）

### 支持（必须带限定）

1. **六类同活动准在线（warm-start）**：3-seed 静态 GAT 0.8443；5-seed 时序 GAT 0.9630±0.0163，集成 0.9913；Botnet 0.851。限定：test 紧邻同类 val，同子类型在 train 中出现，52/52 个 test 窗口有历史。
2. **时序特征确实是主要增益来源**：但它是挂在 flow 上的 23 个因果跨窗口统计特征，不是“时序边”；早期 4 类单 seed 的 +6.4 不能当最终六类结论。
3. **数据、图与工程流程可复现**：清洗/构图/GAT/XGBoost/外部验证跑通，检查记录见 docs/12。
4. **跨天二分类**：CIC-DDoS2019 03-11→01-12，静态 GAT AUROC 0.9990、源 val 阈值下 Recall 0.9805/FPR 0.0032；目标日 6 个源未见攻击族能被检出为 Attack。限定见 docs/21。

### 不支持 / 不能这样写

1. **不能说冷启动**：0.9630/0.9913 是 warm-start；无历史输入 0.4217 是分布外诊断，不是重训冷启动模型；严格活动留出 0.6980 还混有子类型变化。
2. **不能说 GNN 超过 XGBoost**：同特征 XGB 单模型 0.9883 > GAT 5-seed 均值 0.9630；GAT 集成 0.9913 与 XGB 单模型不可比；XGB+时序+结构 0.9937 最高。
3. **不能说跨天 0.999 是跨环境或攻击类型泛化**：这是同一实验床、预筛混合窗口、flow 级 Normal/Attack 二分类；跨数据集 AUROC 仍约 0.666–0.675；目标日新攻击族只验证了“检出”，没有验证“命名类型”。
4. **不能说已有多源 DDoS 模型**：CICIDS2018 只做过 10 源→1 目的口径核查；CICIDS2017/CIC-DDoS2019 flow CSV 的源 IP 被折叠，完整说明见 docs/15。
5. **不能把旧 7 类/4 类/in-domain 结果当主证据**：7 类、UNSW/NSL、融合、层次分类等只在附录作历史对照。
6. **不是完整实时系统**，当前是离线/准在线、窗口预筛的评测。
7. **异构图结构贡献已在最终六类协议上补齐**：full hetero 0.9740 vs homogeneous 0.8172 / no_host 0.7068 / no_service 0.7552（docs/24）；但 VM 异常检测中 VGAE 相对简单 `n` 规则的增益未稳健复现（docs/68 §10–11），不能把 VGAE 写成稳健主创新。

---

## 6. 仓库结构

```text
.
├─ README.md
├─ HANDOVER.md                # 换电脑/交接说明
├─ requirements.txt           # Python 依赖
├─ scripts/                   # 70 个 Python 脚本（含外部验证、六类合并、时序特征和路径配置）
├─ lab/                      # VM 实验床运行与分析脚本（run_campaign.py / analyze_campaign.py）
├─ docs/
│  ├─ 01-开题答辩意见与整改计划.md
│  ├─ 02-数据质量检查报告.md
│  ├─ 02b-GeneratedLabelledFlows_审计.md
│  ├─ 02c-数据集适配性审计.md
│  ├─ 03-实验记录.md
│  ├─ 04-实验总报告.md
│  ├─ 05-CICIDS2018验证.md
│  ├─ 06-开题报告_含参考文献.pptx
│  ├─ 07-开题答辩逐页讲稿与含义说明.docx
│  ├─ 08-开题答辩补充材料_数据集与攻击类型说明.docx
│  ├─ 09-毕设工作清单.xlsx
│  ├─ 10-开题报告_史栩菘_正式.docx
│  ├─ 11-CICDDoS2019外部验证.md
│  ├─ 12-本机数据恢复与运行记录.md
│  ├─ 13-隔离虚拟机实验床方案.md
│  ├─ 14-图结构信号与GAT结构特征实验.md
│  ├─ 15-DoS与DDoS命名及源IP口径核对.md
│  ├─ 16-DoS_DDoS合并六类实验.md
│  ├─ 17-六类结构增强与集成实验.md
│  ├─ 18-时序持续性特征实验.md
│  ├─ 19-结构入节点与长尾损失实验.md
│  ├─ 20-严格活动留出实验.md
│  ├─ 21-方案B跨天泛化实验.md
│  ├─ 22-毕业设计完成路线.md
│  ├─ 23-跨天攻击类型与开放集实验.md
│  ├─ 24-六类异构消融实验.md
│  ├─ 25-外部数据集候选-CICIDS2018-improved.md
│  ├─ 26-2018Botnet训练与端口捷径审计.md
│  ├─ 27-隐藏端口后仍存在C2-IP捷径.md
│  ├─ 28-多C2数据集调研.md
│  ├─ 29-CTU13跨家族pilot实验.md
│  ├─ 30-CTU13失败家族诊断.md
│  ├─ 31-CTU13图结构强基线.md
│  ├─ 32-CTU13-GAT加结构特征复验.md
│  ├─ 33-CTU13加结构特征失败原因分析.md
│  ├─ 34-真时序异构图第一版pilot.md
│  ├─ 35-真时序异构图第二轮与go-no-go结论.md
│  ├─ 36-GAT与XGBoost概率融合.md
│  ├─ 37-VM实验床首轮-端到端跑通但零样本识别失败.md
│  ├─ 38-VM实验床第二轮-域内训练成功.md
│  ├─ 39-模型优化-标签效率与跨攻击形态级联.md
│  ├─ 40-级联跨攻击形态独立验证-campaign4与Slowloris.md
│  ├─ 41-零样本目标域归一化尝试.md
│  ├─ 42-模型优化阶段结论与下一步.md
│  ├─ 43-VM二分类baseline-正常vs攻击.md
│  ├─ 44-只用正常流量训练的异常检测baseline.md
│  ├─ 45-第二层-只用CICIDS正常流量训练的异常检测.md
│  ├─ 46-第二层改进-CICIDS与目标正常流量联合训练的异常检测.md
│  ├─ 47-新正常背景与新攻击工具验证-campaign6-7-8.md
│  ├─ 48-Web报警看板-campaign8回放.md
│  ├─ 49-VM内原生Tk报警前台.md
│  ├─ 50-实时检测live_campaign9-抓包到告警.md
│  ├─ 51-实时攻击演示-campaign10-abDoS.md
│  ├─ 52-c6批量正常背景三方向对比-加正常-去吞吐-少量标签.md
│  ├─ 53-新机器独立验证-victim2-normal2.md
│  ├─ 54-新机器第二轮验证-victim3-afterglow误报.md
│  ├─ 55-afterglow修复-当前窗口聚合规则候选.md
│  ├─ 56-新机器盲测-victim4-候选规则通过.md
│  ├─ 57-实时候选规则验证-高计数修正候选v2.md
│  ├─ 58-新机器盲测-victim5-v2通过但正常窗流量偏低.md
│  ├─ 59-v3告警后截断历史-离线因果回放失败.md
│  ├─ 60-VM看到密码页原因-light-locker锁屏修复.md
│  ├─ 61-新机器盲测-victim6-高正常流量-v2失败.md
│  ├─ 62-VM时间显示21点多-时区PST与旧clone看板状态.md
│  ├─ 63-新机器盲测-victim7-v2.1通过但边界很窄.md
│  ├─ 64-异常检测冻结-v2.1-未解决问题清单.md
│  ├─ 65-下一阶段-外部数据训练与VM多分类-数据统一计划.md
│  ├─ 66-CICIDS-Normal贡献消融-目标Normal几乎独自完成.md
│  ├─ 67-路线1-GNN异常检测pilot-负结果.md
│  ├─ 68-vgae-prototype-notes.md
│  ├─ 69-dataset-assessment.md
│  ├─ 70-vgae-evaluation-plan.md
│  ├─ 71-victim8盲测预注册-结构重构分数.md
│  ├─ 72-cicids-normal-only-graphs.md
│  ├─ 73-vm-multiclass-gnn.md
│  ├─ 74-VM四分类前台与VM前台状态排查.md
│  ├─ 75-vm-binary-gnn.md
│  ├─ 76-四分类Web看板与实时流水线.md
│  ├─ 77-VM四分类leave-one-victim-out.md
│  └─ 78-VM四分类XGBoost基线.md
├─ results/
│  ├─ friday_model_comparison.csv
│  ├─ seven_class_comparison.csv
│  ├─ seven_class_seed_summary.csv
│  ├─ ablation_comparison.csv
│  ├─ temporal_comparison.csv
│  ├─ hierarchical_summary.csv
│  ├─ cross_dataset_all.csv
│  ├─ external_validation_comparison.csv
│  ├─ cicids2018_ddos_windows_1min.csv
│  ├─ cicddos2019_transfer_metrics.csv
│  ├─ cicddos2019_subtype_recall.csv
│  ├─ cicddos2019_in_domain_gnn.csv
│  ├─ ddos_source_ip_audit.csv
│  ├─ cicids2017_reproduction_check.csv
│  ├─ cicids2017_seeds_reproduction_check.csv
│  ├─ cicids2017_graph_structure_probe.csv
│  ├─ cicids2017_graph_structure_gat.csv
│  ├─ seven_class_merged_dos_ddos_posthoc.csv
│  ├─ six_class_comparison.csv
│  ├─ six_class_seed_summary.csv
│  ├─ six_class_seed_runs.csv
│  ├─ six_class_struct_gat_runs.csv
│  ├─ six_class_struct_gat_seed_summary.csv
│  ├─ six_class_struct_xgb.csv
│  ├─ six_class_gat_ensemble.csv
│  ├─ six_class_temporal_gat_runs.csv
│  ├─ six_class_temporal_gat_seed_summary.csv
│  ├─ six_class_temporal_auroc.csv
│  ├─ six_class_temporal_struct_gat_runs.csv
│  ├─ six_class_temporal_struct_gat_summary.csv
│  ├─ six_class_temporal_xgb.csv
│  ├─ six_class_temporal_gat_ensemble.csv
│  ├─ six_class_temporal_hoststruct_gat_runs.csv
│  ├─ six_class_temporal_hoststruct_gat_summary.csv
│  ├─ six_class_temporal_focal_gat_runs.csv
│  ├─ six_class_temporal_focal_gat_summary.csv
│  ├─ six_class_temporal_coldstart_metrics.csv
│  ├─ activity_holdout_split.csv
│  ├─ activity_holdout_runs.csv
│  ├─ activity_holdout_summary.csv
│  ├─ activity_holdout_metrics.json
│  ├─ cicddos2019_crossday_summary.csv
│  ├─ cicddos2019_crossday_runs.csv
│  ├─ cicddos2019_crossday_target_subtype_recall.csv
│  ├─ cicddos2019_crossday_early_windows.csv
│  ├─ cicddos2019_crossday_metrics.json
│  ├─ cicddos2019_crossday_family_summary.csv
│  ├─ cicddos2019_crossday_family_runs.csv
│  ├─ cicddos2019_crossday_family_ensemble.csv
│  ├─ cicddos2019_crossday_family_metrics.json
│  ├─ cicddos2019_crossday_family_xgb_metrics.json
│  ├─ cicddos2019_crossday_family_indomain_diagnostic.json
│  ├─ cicddos2019_crossday_family_source_windows.csv
│  ├─ six_class_hetero_ablation_summary.csv
│  ├─ six_class_hetero_ablation_runs.csv
│  ├─ six_class_hetero_ablation_metrics.json
│  ├─ cicids2018_improved_feature_mapping.csv
│  ├─ cicids2018_improved_botnet_windows.csv
│  ├─ cicids2018_improved_day_label_summary.csv
│  ├─ cicids2018_improved_minute_label_counts.csv
│  ├─ cicids2018_botnet_gat_runs.csv
│  ├─ cicids2018_botnet_gat_ensemble.csv
│  ├─ cicids2018_botnet_port_audit.csv
│  ├─ cicids2018_botnet_window_split.csv
│  ├─ cicids2018_botnet_gat_metrics.json
│  ├─ cicids2018_botnet_gat_noport_runs.csv
│  ├─ cicids2018_botnet_gat_noport_ensemble.csv
│  ├─ cicids2018_botnet_gat_noport_metrics.json
│  ├─ cicids2018_botnet_ip_audit.csv
│  ├─ ctu13_pilot_gat_runs.csv
│  ├─ ctu13_pilot_gat_ensemble.csv
│  ├─ ctu13_pilot_gat_metrics.json
│  ├─ ctu13_pilot_xgb_runs.csv
│  ├─ ctu13_pilot_xgb_metrics.json
│  ├─ ctu13_pilot_per_family.csv
│  ├─ ctu13_pilot_shortcut_audit.csv
│  ├─ ctu13_pilot_window_split.csv
│  ├─ ctu13_pilot_family_failure_analysis.csv
│  ├─ ctu13_pilot_nsisay_label_diagnosis.csv
│  ├─ ctu13_pilot_nsisay_indomain.csv
│  ├─ ctu13_pilot_xgb_struct_runs.csv
│  ├─ ctu13_pilot_xgb_struct_ensemble.csv
│  ├─ ctu13_pilot_xgb_struct_metrics.json
│  ├─ ctu13_pilot_xgb_struct_per_family.csv
│  ├─ ctu13_pilot_gat_struct_runs.csv
│  ├─ ctu13_pilot_gat_struct_ensemble.csv
│  ├─ ctu13_pilot_gat_struct_metrics.json
│  ├─ ctu13_pilot_gat_struct_per_family.csv
│  ├─ ctu13_pilot_struct_shift.csv
│  ├─ ctu13_pilot_struct_correlation_shift.csv
│  ├─ six_class_timeexpanded_runs.csv
│  ├─ six_class_timeexpanded_temporal_gat_runs.csv
│  ├─ six_class_timeexpanded2_gat_runs.csv
│  ├─ six_class_timeexpanded3_gat_runs.csv
│  ├─ six_class_timeexpanded_summary.csv
│  ├─ six_class_temporal_edges_gat_runs.csv
│  ├─ six_class_temporal_edges_temporal_gat_runs.csv
│  ├─ six_class_gat_xgb_fusion_metrics.json
│  ├─ six_class_gat_xgb_fusion_summary.csv
│  ├─ six_class_gat_xgb_fusion_alpha_sensitivity.csv
│  ├─ vm_lab_campaign_metrics.json
│  ├─ vm_lab_campaign_window_metrics.csv
│  ├─ lab_campaign2_metrics.json
│  ├─ lab_campaign2_window_metrics.csv
│  ├─ lab_campaign3_metrics.json
│  ├─ lab_campaign3_window_metrics.csv
│  ├─ indomain_metrics_c1_to_c2.json
│  ├─ indomain_metrics_c1c2_to_c3.json
│  ├─ indomain_metrics_c1c2_to_c3_s2027.json
│  ├─ indomain_metrics_c1c2_to_c3_s3407.json
│  ├─ label_efficiency_summary.csv
│  ├─ label_efficiency_metrics.json
│  ├─ feature_subset_transfer.json
│  ├─ feature_group_transfer.json
│  ├─ cross_form_c1_to_c3.json
│  ├─ cross_form_c2_to_c1.json
│  ├─ cascade_metrics.json
│  ├─ cascade_metrics_reverse.json
│  ├─ cascade_label_budget_summary.csv
│  ├─ cascade_label_budget_metrics.json
│  ├─ label_efficiency_summary_permuted.csv
│  ├─ label_efficiency_metrics_permuted.json
│  ├─ inductive_label_efficiency.json
│  ├─ lab_campaign4_metrics.json
│  ├─ lab_campaign4_window_metrics.csv
│  ├─ lab_campaign5_metrics.json
│  ├─ lab_campaign5_window_metrics.csv
│  ├─ cross_form_c1_to_c4.json
│  ├─ cross_form_c1_to_c5.json
│  ├─ cascade_metrics_c4_c5.json
│  ├─ cascade_all_campaigns_summary.csv
│  ├─ cascade_label_budget_c45_summary.csv
│  ├─ cascade_label_budget_c45_metrics.json
│  ├─ lab_campaign2_tn_metrics.json
│  ├─ lab_campaign5_tn_metrics.json
│  ├─ binary_baseline_metrics.json
│  ├─ binary_baseline_ensemble_summary.csv
│  ├─ benign_anomaly_metrics.json
│  ├─ benign_anomaly_loco_metrics.json
│  ├─ cicids_normal_anomaly_metrics.json
│  ├─ cicids_plus_target_normal_ae_metrics.json
│  ├─ cicids_plus_target_normal_ae_c6_metrics.json
│  ├─ cicids_plus_target_normal_ae_c7_metrics.json
│  └─ cicids_plus_target_normal_ae_c8_metrics.json
└─ .gitignore
```

---

## 7. 下一步（2026-12-25 更新，详见 docs/22）

已完成（不再作为待办）：

- 跨天攻击类型 + 新族开放集：已执行，负结果（docs/23）；不再继续调；
- 六类异构消融：已执行，full hetero 0.9740 / homogeneous 0.8172 / shared 0.9084 / no_host 0.7068 / no_service 0.7552 / MLP 0.6603（docs/24）。

接下来：

1. **P1 评测公平性**：静态/XGB 补到 5 seeds 或全表标注 n；窗口级 cluster bootstrap CI；披露 host/service 标准化的轻微 transductive 问题。
2. **P0 论文正文与图表**：目前只有开题材料；需写正文并补 schema、案例图、特征示意、主结果/消融/跨天图。
3. **可选**：混合 GAT+XGBoost（若还有时间）；不再追跨天类型泛化。
4. **清理**：保持 README/HANDOVER 与本表一致；所有“零样本/跨天/冷启动”措辞按 docs/22 §5。

---

## 8. 备注

- 原始数据和大文件不放入仓库；
- 本仓库是“过程材料 + 结果汇总”，不是最终论文；
- 若数据路径变化，请更新第 2 节；
- 开题答辩反馈记录于 `docs/01-开题答辩意见与整改计划.md`。
