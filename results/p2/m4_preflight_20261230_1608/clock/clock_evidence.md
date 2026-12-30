# 114C §2.1｜CICIDS2017 时钟证据核验（M4 preflight，2026-12-30 16:08）

只读核验：未训练、未改 raw CSV、`strict_split_epochs.csv`、`m3_folds.csv`、M3 protocol/prepared/weights 或任何既有结果。脚本只写本目录。机器可读结果见 [clock_evidence.json](clock_evidence.json)，复现脚本 [verify_clock.py](verify_clock.py)，运行输出 [run_log.txt](run_log.txt)。

**命令与用时**：`.venv/bin/python -B results/p2/m4_preflight_20261230_1608/clock/verify_clock.py`。本机实测约 **4.2–4.5 s**（最近一次 4.47 s；含读取五份 raw CSV、两份同源辅助 CSV、四个图索引、OOF manifest、两个 val 图缓存）。这是本机本次脚本用时，不代表真实数据延迟。

## 结论

- 当前规则：五个 M3 会话中 raw `hour < 6` 的分钟 `+12h`，`08:xx–12:59` 保持不变；周五两个 Afternoon 文件全部是 raw `01:00–05:xx`。这是 **12 小时制无 AM/PM 标记**下的上午/下午消歧。
- 全网格 **735** 个平移窗 = 旧 284 窗映射中的 **99** 个平移窗 + 额外 **636** 窗。**636 是核验范围，不是 636 个错误**。
- 636 的构成：**630 个非目标 context 窗 + 6 个目标图窗**；6 个目标图窗承载 **469** 条 OOF 监督行（fold_a 304、fold_b 165）。636 个窗在 `strict_split_epochs.csv` 中全部 `scored=False`。
- 旧 99 个已映射平移窗承载 **304,508** 条 OOF 行（43.2422%）；额外 636 窗只承载 **469** 条（0.0666%）。
- 仓库内**没有 CICIDS2017 PCAP**；58 个真实 PCAP 全部是 VM lab/fixture，属不同来源。现有 raw 观测与日程/同源文件连续性**没有推翻**小时级时钟解释，但仍**不是逐包验证**。
- `audit_114/clock_check.py` 与 114B `timeline.py` 共用同一平移假设，**不能互相证明墙钟**；未用标签或模型成绩选择时钟规则。

**限制口径（固定表述）**：**schedule-supported, minute-start simulated, not packet-verified; no real second-level latency claim**（日程支持、分钟起点模拟、未经逐包验证；不作真实秒级延迟声明）。

## 1. 五份 raw CSV 的时间戳事实（L1，直接读取）

| 会话（文件） | 总行 | 非空 Timestamp | 空行 | raw 小时集合 | raw 范围 | 校正范围 | 唯一分钟 | 平移窗 |
|---|---:|---:|---:|---|---|---|---:|---:|
| Tue (`Tuesday-WorkingHours`) | 445,909 | 445,909 | 0 | 1–5, 8–12 | 01:00–12:59 | 08:53–17:00 | 488 | 241 |
| Wed (`Wednesday-workingHours`) | 692,703 | 692,703 | 0 | 1–5, 8–12 | 01:00–12:59 | 08:42–17:10 | 509 | 251 |
| ThuAM (`Thursday-WorkingHours-Morning-WebAttacks`) | 458,968 | 170,366 | 288,602 | 8–12 | 08:59–12:59 | 08:59–12:59 | 241 | 0 |
| FriPortScan (`Friday-…-Afternoon-PortScan`) | 286,467 | 286,467 | 0 | 1–3 | 01:00–03:29 | 13:00–15:29 | 150 | 150 |
| FriDDoS (`Friday-…-Afternoon-DDos`) | 225,745 | 225,745 | 0 | 3–5 | 03:30–05:02 | 15:30–17:02 | 93 | 93 |
| **合计** | **2,109,792** | **1,821,190** | **288,602** | — | — | — | **1,481** | **735** |

- 全部 1,821,190 条非空 Timestamp 均为 `%d/%m/%Y %H:%M` 分钟精度（正则核对，无秒）；每个文件只含一个日期。
- raw 分钟键在文件内唯一；同一分钟多行是正常流量（每分钟行数中位数 567–796）。raw 行序不是时钟：Tue 相邻倒退行 159,424、Wed 163,908（Fri/Thu 为 0）。
- raw 内部缺口：Tue `05:00→08:53` 缺 232 分钟；Wed `05:10→08:42` 缺 211 分钟；其余文件无内部缺口。
- `+12` 后每个会话的唯一分钟集合与 [strict_split_epochs.csv](../../../../results/p2/m2_strict_v2_20261230_1337/strict_split_epochs.csv) **逐窗相等**；排序后全部相邻差 1 分钟，校正后无缺口、无重复映射。
- `time_map.csv` 的 284 个映射窗与 `strict_split_epochs.scored=True` 的 284 窗**完全相同**；其中 99 个 `offset_hours=12`。

### 为什么 `hour<6 +12` 能恢复连续（12 小时制/午间回绕）

- Tue/Wed 文件同时含 `01:00–05:xx` 与 `08:xx–12:59`；`12:59` 与 `01:00` 都在文件内。按 12 小时制，`01:00–05:xx` 是下午 1–5 点，`+12` 后变为 `13:00–17:xx`，于是 `12:59 → 13:00` 相邻，`08:xx–17:xx` 内每一分钟齐全；raw 的 `05:xx→08:xx` 缺口消失（05:xx 变成 17:xx，成为当日结束，而不是日内空洞）。
- 同源但**不在 M3 五文件网格内**的文件也支持午间回绕（只读）：
  - Friday Morning raw `08:59–12:59` → Friday Afternoon PortScan raw 从 `01:00` 开始；raw 差 −719 分钟，`+12` 后为 `13:00`（`12:59→13:00`，相邻 1 分钟）。
  - Thursday Morning raw `08:59–12:59` → Thursday Afternoon raw `01:00–05:04`；`+12` 后 `13:00–17:04`，同样与上午衔接。
- Friday PortScan raw 末 `03:29` → DDoS raw 首 `03:30`；`+12` 后为 `15:29→15:30`（相邻），合并覆盖 `13:00–17:02`，无网格缺口。官方日程在 PortScan 结束（15:29）与 DDoS（15:56）之间有 27 分钟间隔，DDoS 文件前段 15:30–15:55 为 BENIGN，与之一致。

### 不平移的替代解释与证据冲突

- Tue `SSH-Patator` raw `02:09–03:11` 会被放到凌晨，且排在 `FTP-Patator`（`09:17–10:30`）之前；官方日程为 SSH 14:00–15:00 下午、FTP 上午。
- Friday Afternoon 的 PortScan/DDoS raw `01:00–05:02` 会早于同日 Friday Morning（`08:59–12:59`），与文件名“Afternoon”和官方下午日程冲突。
- Wed `Heartbleed` raw `03:12–03:32` 会被放到凌晨；官方日程为 15:12–15:32。
- Fri `DDoS` raw `03:56–04:16` 会被放到凌晨；官方 DDoS LOIT 为 15:56–16:16（[docs/15](../../../../docs/15-DoS与DDoS命名及源IP口径核对.md#L19)）。
- 整体平移所有文件也不成立：会把 Tue 上午 FTP 移到 21:17–22:30、Wed 上午 DoS 移到晚上；当前规则必须按 raw 小时（不是按文件）区分。

## 2. 官方日程 / 同源时段交叉核对（L2）

UNB/CIC 日程表来源：本地 [docs/97](../../../../docs/97-P0-2时序修正实验与DeepSeek修复交接.md#L18-L27)、[docs/15](../../../../docs/15-DoS与DDoS命名及源IP口径核对.md#L19) 与 lead 于 2026-12-30 对 https://www.unb.ca/cic/datasets/ids-2017.html 的读取：Tue FTP 09:20–10:20 / SSH 14:00–15:00；Wed slowloris 09:47–10:10、Slowhttptest 10:14–10:35、Hulk 10:43–11:00、GoldenEye 11:10–11:23、Heartbleed 15:12–15:32；Fri PortScan 13:55–15:29、DDoS 15:56–16:16。审计脚本侧的 Python 自动 fetch 超时，未保存本地页面快照；不能声称审计脚本独立下载了页面。CSV 标签时段来自**同一 CSV 的 Label 列**，只作日程一致性核对，不用于选择平移规则。

| 会话/攻击标签 | 行数 | raw 标签范围 | 校正后范围 | 日程 | 校正−日程（分） | 判定 |
|---|---:|---|---|---|---:|---|
| Tue FTP-Patator | 7,938 | 09:17–10:30 | 09:17–10:30 | 09:20–10:20 | −3 / +10 | 小时带一致，边界分钟差 |
| Tue SSH-Patator | 5,897 | 02:09–03:11 | 14:09–15:11 | 14:00–15:00 | +9 / +11 | 小时带一致；不解平移则错 |
| Wed DoS slowloris（主体） | 5,790* | 09:48–10:11* | 09:48–10:11 | 09:47–10:10 | +1 / +1 | 小时带一致；另有 6 条离群行 |
| Wed DoS Slowhttptest | 5,499 | 10:15–10:37 | 10:15–10:37 | 10:14–10:35 | +1 / +2 | 小时带一致 |
| Wed DoS Hulk | 231,073 | 10:43–11:07 | 10:43–11:07 | 10:43–11:00 | 0 / +7 | 小时带一致，边界分钟差 |
| Wed DoS GoldenEye | 10,293 | 11:10–11:19 | 11:10–11:19 | 11:10–11:23 | 0 / −4 | 小时带一致，边界分钟差 |
| Wed Heartbleed | 11 | 03:12–03:32 | **15:12–15:32** | 15:12–15:32 | 0 / 0 | 精确；不解平移则错 |
| Thu Web Attack – Brute Force / XSS / SQLi | 1,507 / 652 / 21 | 09:15–10:00 / 10:15–10:35 / 10:40–10:42 | 同 raw | 同 raw | 0 / 0 | 三条均精确 |
| Fri PortScan | 158,930 | 01:05–03:23 | 13:05–15:23 | 13:55–15:29 | −50 / −6 | 仅下午小时带；早段稀疏标签，**边界不精确** |
| Fri DDoS | 128,027 | 03:56–04:16 | **15:56–16:16** | 15:56–16:16 | 0 / 0 | 精确；不解平移则错 |

\* slowloris 共 5,796 行：主体 09:48–10:11；**6 条离群行**（5 条 raw 02:24–02:25 校正为 14:24–14:25，另 1 条 raw 09:01）均不在 OOF、也不在 strict exclusions。5 条早段行在 Wed 最后目标（11:20）之后，故无 target graph/history 影响；09:01 那行位于 Wed fold_a 目标窗口（09:48–10:37）之前，是候选 history/context 观测（非目标节点、非 OOF 行），其逐键历史特征影响本次未量化。这是**局部冲突**，不能归因于某一种时钟解释（两种解释都不匹配日程）。

PortScan 细节：raw 仅 27 个分钟带 PortScan 标签；≤01:54 共 8 行，≤02:50 共 372 行，02:51–02:56 集中 138,493 行（14:51 起为主体）。旧 284 窗活动选择从校正 13:55 开始，与官方日程对齐；但 raw CSV 确有 13:05 起的稀疏早期 PortScan 标签，故只能声称下午小时带支持，**不作分钟级精确对齐**。

## 3. 636 个额外平移窗的完整分解

定义：`shifted` = 校正后来自 raw `hour<6` 的网格窗（735）；`extra` = shifted 减去 `time_map` 旧 284 窗中的 99 个平移窗（735−99=636）。使用 [strict_split_epochs.csv](../../../../results/p2/m2_strict_v2_20261230_1337/strict_split_epochs.csv)、[m3_folds.csv](../../../../configs/p2/m3_folds.csv)、四个 [fold graph index](../../../../results/p2/m2_strict_v2_foldcache_20261230_1326/) 与 [oof_manifest.csv.gz](../../../../results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz)。

| 会话（文件） | fold | 额外窗 | 目标图窗 | 仅 context | 额外窗 OOF 行 | 旧 99 平移窗 OOF 行 |
|---|---|---:|---:|---:|---:|---:|
| Tue | fold_b | 178 | 1 | 177 | 45 | 73,170 |
| Wed | fold_b | 251 | 0 | 251 | 0 | 0 |
| FriPortScan | fold_a | 111 | 4 | 107 | 304 | 34,249 |
| FriPortScan | fold_b | 24 | 0 | 24 | 0 | 17,094 |
| FriDDoS | fold_b | 72 | 1 | 71 | 120 | 179,995 |
| **合计** | — | **636** | **6** | **630** | **469** | **304,508** |

- 636/636 在 `strict_split_epochs.csv` 中 `scored=False`（因为该列 284 个 True 恰为旧 284 窗）；**0 个额外窗是旧 `scored` 窗**。
- 但其中有 **6 个目标图窗**，含 **469 条 OOF 监督行**；窗口“未计分”不等于其目标图没有受监督行。6 窗属于 301 个目标图 = 284 个旧 scored 目标 + 17 个 `old_start_scored=False` 目标中的 6 个（其余 11 个未平移）。
- fold_a 合计 111 窗（4 目标 + 107 context，OOF 304）；fold_b 合计 525 窗（2 目标 + 523 context，OOF 165）。

### 6 个额外目标图窗（469 OOF 行）

| 校正窗 | raw 分钟 | fold | OOF 行 | n_flows / n_context / n_supervised | 图索引 | capture batch |
|---|---|---|---:|---|---|---|
| Tue 15:12 | 03:12 | fold_b | 45 | 689 / 644 / 45 | fold_b_val, fold_a_fit | — |
| FriPortScan 13:58 | 01:58 | fold_a | 73 | 846 / 773 / 73 | fold_a_val, fold_b_fit | cb07 |
| FriPortScan 14:52 | 02:52 | fold_a | 15 | 44,079 / 44,064 / 15 | fold_a_val, fold_b_fit | cb09 |
| FriPortScan 14:54 | 02:54 | fold_a | 82 | 35,949 / 35,867 / 82 | fold_a_val, fold_b_fit | cb09 |
| FriPortScan 15:24 | 03:24 | fold_a | 134 | 560 / 426 / 134 | fold_a_val, fold_b_fit | — |
| FriDDoS 16:17 | 04:17 | fold_b | 120 | 368 / 248 / 120 | fold_b_val, fold_a_fit | — |
| **合计** | — | fold_a 304 / fold_b 165 | **469** | — | — | — |

- 所有 301 个目标图都满足：own-fold `val` + other-fold `fit`，每个索引 `n_supervised` 唯一且等于该窗 OOF 行数；6 窗合计 45+73+15+82+134+120=469。
- 3 个额外目标窗的 `batch` 为空（Tue 15:12、FriPortScan 15:24、FriDDoS 16:17）：它们在 M1 capture-batch 范围之外，fold 由 M1 fold table 的“下一 scored 窗”前向填充继承；这是既有折表规则，不是时钟平移造成。

### 它们进入 target graph 还是 history？

- **6 个目标图窗**：进入目标图（作为监督节点，469 OOF 行）；每次均同时是该 fold 的 val 图、另一 fold 的 fit 图，并作为更晚目标窗的 history 候选（仅当位于更晚目标窗之前）。
- **630 个仅 context 窗**：不进入任何目标图节点，也不含 OOF 行；全部在网格内且 `n_visible>0`。按 session/fold 连续段与 reset 规则，其中 **221** 个位于同一 fold epoch 的更晚目标图之前（候选 history 输入；到最近更晚目标窗 1–69 分钟，中位 19 分钟）；**409** 个位于该 fold epoch 最后一个目标图之后，按 fold/session reset 规则**不能进入任何目标图 history**：Tue 108（15:13–17:00）、Wed 251（13:00–17:10，Wed 无更晚目标）、FriPortScan 5（15:25–15:29）、FriDDoS 45（16:18–17:02）。
- 因此“所有 636 都影响下游 history”需要收窄：**221 个 context 窗是候选 history 输入，409 个在最后一个目标之后；6 个目标窗另承担监督行**。本检查未重算 221 窗造成的具体特征差值（114B `timeline.py` 已按同一平移假设独立复算 23+8 维历史）；这不影响 636 的计数与目标图归属。

## 4. OOF 影响与连续计数 >60

### OOF 影响（704,192 条 canonical M3 OOF 行）

- 旧 99 个已映射平移窗：**304,508** 行，占 **43.2422%**；分解为 FriDDoS fold_b 179,995；FriPortScan fold_a 34,249、fold_b 17,094；Tue fold_b 73,170；Wed 0。
- 额外 636 窗：**469** 行，占 **0.0666%**；其中 6 目标窗 fold_a 304、fold_b 165；其余 630 context 窗 0 行。
- 全部 735 平移窗：**304,977** 行（43.3088%）；未平移窗：399,215 行。对比可见，绝大多数平移窗 OOF 影响来自旧 99 窗；636 主要扩大的是**核验范围**。

### 为什么连续计数可超过 60

- 114B §2.2 报告：704,192 条评分记录中 **71,303** 条至少一个 streak >60；Tue 48,895、Wed 22,408。本脚本从冻结 foldcache val 图（301 图、仅 `supervised` 节点）独立复核，结果**完全一致**：71,303 / 704,192（10.1255%）；Tue 48,895/164,192，Wed 22,408/250,156；其余会话 0。
- 实现依据 [scripts/p2/build_stream.py](../../../../scripts/p2/build_stream.py#L54)：`TCOLS` 含 `ss_streak`、`ds_streak`、`sd_streak`（下标 5/12/20）；`_history_values` 对 count 只保留最近 60 分钟（`cutoff60 = t - 60`，L178），但 streak 保存于状态 `st[4]`，连续活跃 `gap == 1` 时 `streak = last_streak + 1`（L204–205），`last6` 只保留最近 6 个时间用于 gap，但 streak 值本身**不被 60 步截断**（L227–229）。因此 15/60 分钟是部分统计的窗口，不代表“全部历史截在 60 步”；连续活跃 streak 可沿更长连续历史延伸。未使用未来数据。
- VM/live15 是另一条链路：保留最近 **60 个历史步长**（[docs/92](../../../../docs/92-15秒实时上线与验收记录.md#L9)），历史协议 `causal_history_steps60_v2`、60 步（[docs/104](../../../../docs/104-P1实施与验收记录.md#L68)）；15 秒会话达到 60 步、60 秒最多 19 步（[docs/108](../../../../docs/108-P2首轮M0-M2与G0-G2交付.md#L41)）。公开集 15/60 分钟累计与 VM 60 步截断必须分开表述。
- **冻结历史未修改**；未为“凑 60 步”改缓存或替换 M3 输入。

## 5. PCAP 与独立证据等级

- **CICIDS2017 PCAP：0 个。** raw 目录只有 8 个 `*_ISCX.csv` 与 `GeneratedLabelledFlows.zip`；zip 内也是 8 个 CSV、0 个 PCAP。项目内真实 `.pcap/.pcapng/.cap` 共 **58** 个：57 个在 `datasets/experiments/vm_lab/`（2026-12 私有实验床，不同来源），1 个为 `lab/fixtures/cicflowmeter_patch/sample.pcap`（fixture）。它们**不能**确认 CICIDS2017 墙钟或秒级时间。
- `results/audit_114/clock_check.py` 与 114B `timeline.py` 均以同一 `hour<6 +12h` 假设为前提：前者验证 raw 分钟→grid→index 的内部一致性，后者在此假设下复算历史与图；**二者不是相互独立的墙钟证据**。
- 旧 `time_map` 284 窗来自同一平移假设的活动选择，也不是独立墙钟证据。标签来自同一 CSV，只用于日程一致性交叉核对；**未用标签或模型分数选择规则**。

| 来源 | 支持 / 冲突 / 无法确认 | 等级与说明 |
|---|---|---|
| 五份 raw CSV 的 Timestamp 字符串、分钟集合、连续性 | **支持**（L1） | 1,821,190 条、1,481 分钟、分钟精度；`+12` 后与 grid 逐窗相等且无缺口 |
| raw Label 时段 vs UNB 日程 | **支持为主，局部冲突**（L2） | Heartbleed、DDoS 等精确；FTP/SSH/慢速 DoS 边界分钟差；slowloris 6 条离群、PortScan 早段稀疏 |
| 同源文件顺序/午间回绕（含 Friday Morning、Thu Afternoon 辅助文件） | **支持**（L2） | 上午文件 12:59 结束，下午文件 raw 01:00 开始；`+12` 后 13:00 相邻 |
| Friday PortScan→DDoS 边界 | **支持**（L1/L2） | raw 03:29→03:30 = 校正 15:29→15:30；与官方 15:29 结束、15:56 DDoS 的 benign 间隔一致 |
| UNB/CIC 官方日程原文 | **支持小时级，无法确认分钟/时区**（L2/L3） | 本地 docs/97、docs/15 与 lead 读取；本机 direct fetch 超时，无本地页面快照 |
| CICIDS2017 PCAP / 采集日志 | **无法确认**（L3） | 0 个 CICIDS PCAP；无 AM/PM、时区、秒级采集日志 |
| VM lab PCAP | **不能用于确认** | 不同来源/实验床，不能证明 CICIDS2017 真实时间 |
| audit_114 `clock_check.py`、114B `timeline.py` | **不能互证墙钟**（L3） | 共用平移假设；仅内部一致性/在假设下的历史复算 |
| docs/02、02b、03 的原始时间范围 | **冲突（若读作墙钟）**（L2） | 旧文档写 raw `2017-07-03 01:00:01 ~ 2017-07-07 12:59:00`；docs/93/94 已指出歧义，属陈旧描述而非独立证据 |
| 标签/模型成绩 | **不用于选时钟规则** | 标签来自同源 CSV 且有离群；模型成绩不参与 |

**会推翻当前解释的证据（本仓库均不存在）**：

1. 同源 CICIDS2017 逐包/流导出/传感器日志，带明确日期/AM-PM/时区，显示 raw `01:00–05:xx` 实际是上午而非下午。
2. 权威 UNB 采集日程/时区记录或每文件原始 capture 起止日志，与当前映射相反（例如 Tue SSH 在 02:00、Fri PortScan/DDoS 在凌晨）。
3. 另一独立 CICIDS2017 发布版本的行级墙钟映射（含秒/AM-PM）对相同记录给出与 `hour<6 +12` 不一致的时间。
4. 证据表明午间回绕不是 `12:59 → 01:00 PM`，而是其他日期/时钟重置，从而否定连续性论证。
5. 5 条早期 slowloris 或稀疏早期 PortScan 标签代表整个下午段而非局部异常（会要求重审边界，但不必然推翻小时级解释）。

**未知**：绝对墙钟/时区/DST；无同源 PCAP；真实秒级起止及原始分钟是向下取整/四舍五入/截断未知（`minute_start` 为模拟/最早起点假设）；官方日程边界分钟未在本机直接抓取；6 条 slowloris 离群行的来源未知；221 个候选 history context 窗的具体特征差值未在此复算（114B 已在同一假设下复算历史）。

**复现**：在项目根目录运行上面的命令；脚本只写本目录的 `clock_evidence.json`。原始输入、折叠表、prepared 与权重均只读，未修改；未启动训练、未提交 Git。
