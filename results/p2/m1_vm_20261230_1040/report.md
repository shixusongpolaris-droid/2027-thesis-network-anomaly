# P2 M1 VM 四分类数据审计报告

- **Run ID**: `20261230_1040`
- **生成时间**: 2026-12-30T10:16:12.989172+08:00（Asia/Shanghai）
- **工作目录**: `/Users/polaris/项目/2027-thesis-network-anomaly`
- **指南**: `docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md`，sha256 `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`，187 行（09:52 重写版，按 Lead 09:52 消息重读）
- **审计范围**: 只读；仅新增 `scripts/p2/audit_vm.py` 与本目录。未改数据集、P0/P1 结果、服务/VM、权重；未训练/推理新模型；未 git commit/push。
- **完成状态**: 完成；退出码 见 manifest；耗时约 NA 秒。

## 0. 结论摘要

- 清单：31 个四分类预测捕获单元（另有 2 个 target-normal 别名），合计 **115809** 条流、**344** 个自然分钟窗、**60** 个参考分钟事件（每类约 20 个，但同实验室/同工具/同事件结构）；31 个 raw CSV、33 个预测 CSV；31 个 PCAP 文件（30 个 base capture 有对应 PCAP，另含 `lab_test.pcap`），33 个 schedule JSON（30 个 base + 3 个 live；缺 `lab_campaign3_schedule.json` 与 `lab_campaign3.pcap`）。
- 独立终评：**blocked（缺少独立终评数据）**。victim8 已被反复用于原始 GNN/XGB 测试、短窗 15/30/60+phase7 测试、docs/94、shadow15/replay、P1_3/P1_4 测试及 P1 正常背景；victim7 用于短窗/P1 验证和 P1 阈值选择；多主机捕获已用于 VGAE 且含训练主机与 victim8 正常端 `.18`。所有标签为计划/分钟派生弱标签，无独立逐流真值；短窗自然对齐同组混合标签 0，但分钟级多主机捕获有 12 个边界/afterglow 混合组（见 §4.1/§5）；无未见服务、无独立未来攻击批次。
- 分组：分钟级通信组 22184 个，其中多流重复组 1903 个，覆盖 95528/115809 条流（82.49%），最大组 3827 条；victim8 分钟级重复组覆盖 4797/5825（82.35%）。同组多标签 12 组（{'new_machine6_multi_attack': 9, 'new_machine7_multi_attack': 3}，均为多主机捕获边界分钟）；短窗组 23788 个；docs/94 复算见下。
- 标签冲突：短窗弱标签相对原始预测/计划，反向流被标为攻击 96 条、.3 源在计划攻击段外被分钟扩展标为攻击 0 条、与参考标签不一致 0 条；短窗混合组 0 个、混合窗 81 个（其中含多个攻击类的窗 4 个，均在 phase7；其余为攻击窗内含正常背景流）。
- 复现：`docs/73` 的 199/58,303（训练）与 36/5,825（victim8 测试）与原始 split 复算一致；`docs/89` 的 victim8 15s 6073/143、30s 5946/72、60s 5886/36 与缓存复算一致；`docs/94` 组统计与 `docs/105` 30 分钟计数见第 4、6 节（逐项核对表 `docs_claims_check.csv`）。

## 1. 完成项、反例与未完成项

### 完成项
- 完整清单：预测/raw/pcap/schedule、short_window_v1 15/30/60 与 phase7、replay_dec29、live_campaign*、P1 当前/旧日志、docs/68/73/77/78/89/90/92/94/105/106/107A 与 P2 指南。
- 每类日期/捕获/活动/主机/协议/服务/标签来源/缺失/冲突/精确重复/近重复：`data_inventory.csv/json`、`class_inventory.csv`、`class_capture_inventory.csv`、`cache_inventory.csv`、`events_reference.csv`、`events_schedule.csv`。
- 分组：分钟级（capture+window+src+dst+service）、短窗级（capture+width+phase+window_start+src+dst+service）、事件级（参考分钟连续同类）、视图级（15/30/60/phase7/回放）。输出 `groups_minute.csv`、`groups_short_window.csv`、`group_members_*.csv`、`event_view_matrix.csv`、`split.csv`、`split_summary.json`。
- 泄漏检查：`leakage_checks.json`、`overlap_checks.csv`、`cache_overlap.csv`、`label_conflicts.csv/json`、`duplicates_summary.json`、`reuse_matrix.csv`。
- 独立终评可行性四张表：`feasibility.json/csv`；P1 日志只读清单：`p1_log_inventory.csv`。
- 旧版复算：`docs_claims_check.csv`、`docs94_reproduction.json`；未重新训练/推理，P1_3/P1_4 预测来自既有只读派生文件。

### 反例/已确认缺口
- `lab_campaign3` 无 schedule、无 PCAP，只有 raw+predictions；标签只能取自 prediction CSV，不能独立按计划重算（`has_schedule=false`）。
- 预测 CSV 规则（仅 attacker-src 在攻击段才标攻击）与短窗弱规则（攻击分钟内所有涉及 .3 的片段，含反向流）不一致，造成标签翻转；见 `label_conflicts.csv`。
- phase7 将 60s/30s 窗跨到两个事件分钟时，同一窗/同一通信组可出现不同标签或不同事件；见第 5 节和 `label_conflicts.csv`。
- 多主机捕获（`new_machine6_multi_attack`/`normal_ext`、`new_machine7_multi_attack`/`multi_normal`）含训练主机和 victim8 正常端 `.18`，且已用于 VGAE docs/68；不能视为未触碰。
- replay_dec29 的源 `/tmp/victim8_realtime/work/cap_*` 已不存在；只有派生 pcap/缓存，`verify.csv` 与 `scan_15` 部分重叠，且无独立标签。
- P1 当前/旧日志为正常背景、无攻击真值；不能报告攻击召回、准确率或首次检出时间。P1 0936 在 09:47 被用户请求提前停止（50/11 窗），不是完整 20m/8h。

### 未完成/阻塞（不得宣称）
- **独立终评是否可能用现有数据?** → `blocked`：缺少未参与任何选择的新采集批次/活动; victim8 已被反复使用; victim7 用于 P1 阈值; multi 已用于 VGAE; replay/P1 normal-only 无独立真值
- **每类是否有独立活动/服务/未来时间段?** → `blocked`：四张表均为 0 个 untouched 独立事件; 见 four_tables
- **同组内是否能区分不同类别?** → `unverified`：短窗/victim8 自然对齐同组同质；分钟级 multi6/multi7 有 12 个边界/afterglow 混合组，但为弱标签冲突而非独立真值；只能报告未验证
- **P1 日志能否提供攻击召回/首次检出?** → `blocked`：P1 当前/旧日志均为正常背景，无攻击真值；不能评价攻击召回/准确率/首次检出
- **15/60 秒缓存是否独立样本?** → `no`：同 PCAP 重切/提流，跨窗长/偏移共享原始观测；不可当作独立重复
- 同一通信组内混合标签的区分能力：**未验证（unverified）**；短窗自然对齐同组标签同质（混合组 0），分钟级 multi6/multi7 有 12 个边界/afterglow 混合组但属弱标签冲突；不能反推现实同服务流量总是同类。
- 独立终评不可用现有数据完成；M5 需等待新采集并预注册。

### 下一步
- P2 development: use short-window train/val (victim4-6/7) with group-aware splitting; treat victim8 as dev regression only
- pre-register independent collection (new victim9/new date/new service/new activity) and independent truth before M5
- for any P2 split, carry all 15/30/60/phase7/replay views of an event into one group; assert no cross-split group/event/natural-key overlap

## 2. 清单与类别覆盖

四分类预测捕获单元（不含 `_tn` 别名）：

| capture | host | date | flows | windows | Normal | Scan | DoS/DDoS | BruteForce | events | schedule | label source |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `lab_campaign2` | campaign0 | 2026-12-25 | 6536 | 7 | 1675 | 1024 | 3820 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `lab_campaign3` | campaign0 | 2026-12-25 | 6348 | 7 | 1516 | 1024 | 3791 | 17 | 3 | **NO** | prediction CSV labels; schedule missing |
| `lab_campaign4` | campaign0 | 2026-12-26 | 6564 | 7 | 1696 | 1024 | 3827 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `lab_campaign5` | campaign0 | 2026-12-26 | 2783 | 7 | 1622 | 1024 | 120 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `lab_campaign6` | campaign0 | 2026-12-26 | 5130 | 6 | 266 | 1024 | 3823 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `lab_campaign7` | campaign0 | 2026-12-26 | 1425 | 7 | 280 | 1024 | 104 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `lab_campaign8` | campaign0 | 2026-12-26 | 5446 | 5 | 1219 | 1024 | 3186 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `lab_campaign` | campaign0 | 2026-12-25 | 4244 | 7 | 204 | 1024 | 2999 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine3_attack` | victim3 | 2026-12-26 | 5521 | 7 | 1090 | 612 | 3802 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine3_normal` | victim3 | 2026-12-26 | 2091 | 11 | 2091 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine4_attack_ab` | victim4 | 2026-12-28 | 5114 | 6 | 274 | 1024 | 3799 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine4_attack` | victim4 | 2026-12-28 | 4338 | 6 | 297 | 1024 | 3000 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine4_normal_ext` | victim4 | 2026-12-28 | 1491 | 31 | 1491 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine4_normal` | victim4 | 2026-12-28 | 497 | 11 | 497 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine5_attack` | victim5 | 2026-12-28 | 5047 | 6 | 205 | 1024 | 3801 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine5_normal` | victim5 | 2026-12-28 | 345 | 11 | 345 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine6_attack_ext` | victim6 | 2026-12-28 | 5191 | 6 | 347 | 1024 | 3803 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine6_attack` | victim6 | 2026-12-28 | 1479 | 6 | 334 | 1024 | 104 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine6_multi_attack` | victim6 | 2026-12-28 | 4800 | 6 | 577 | 1102 | 3040 | 81 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine6_normal_ext` | victim6 | 2026-12-28 | 4444 | 31 | 4444 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine6_normal` | victim6 | 2026-12-28 | 599 | 11 | 599 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine7_attack_ab` | victim7 | 2026-12-28 | 5270 | 6 | 428 | 1024 | 3801 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine7_attack` | victim7 | 2026-12-28 | 4408 | 5 | 367 | 1024 | 3000 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine7_multi_attack` | victim7 | 2026-12-28 | 5885 | 6 | 1775 | 1059 | 3006 | 45 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine7_multi_normal` | victim7 | 2026-12-28 | 10077 | 31 | 10077 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine7_normal_ext` | victim7 | 2026-12-28 | 2188 | 30 | 2188 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine7_normal` | victim7 | 2026-12-28 | 732 | 11 | 732 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine8_attack` | victim8 | 2026-12-28 | 4332 | 6 | 292 | 1024 | 2999 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine8_normal_ext` | victim8 | 2026-12-28 | 1493 | 30 | 1493 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine_attack` | victim2 | 2026-12-26 | 1447 | 6 | 302 | 1024 | 104 | 17 | 3 | yes | prediction CSV labels; schedule available and recomputed |
| `new_machine_normal` | victim2 | 2026-12-26 | 544 | 11 | 544 | 0 | 0 | 0 | 0 | yes | prediction CSV labels; schedule available and recomputed |

按类汇总（仅 `prediction_capture` 单元；含同一 host 的多个 capture）：

| 类 | captures | flows | 参考事件 | hosts | dates | protocols | services(去重) | activities |
|---|---:|---:|---:|---|---|---|---:|---|
| Normal | 31 | 39267 | 0 | 192.168.64.1, 192.168.64.10, 192.168.64.11, 192.168.64.12, 192.168.64.13, 192.168.64.14, 192.168.64.15, 192.168.64.16, 192.168.64.17, 192.168.64.18, 192.168.64.2, 192.168.64.3, 192.168.64.4, 192.168.64.5, 192.168.64.6, 192.168.64.7, 192.168.64.8, 192.168.64.9 | 2026-12-25, 2026-12-26, 2026-12-28 | 17, 6 | 213 | normal=HTTP80+8080+iperf3_5201, normal=HTTP80+8080+iperf3_5201+ssh, normal=HTTP80_curl, normal=HTTP80_curl_x2, normal=multihost_HTTP80+8080+iperf3+ssh |
| Scan | 20 | 20181 | 20 | 192.168.64.11, 192.168.64.13, 192.168.64.15, 192.168.64.17, 192.168.64.2, 192.168.64.3, 192.168.64.5, 192.168.64.7, 192.168.64.9 | 2026-12-25, 2026-12-26, 2026-12-28 | 6 | 1026 | scan=nmap_sS(1-1024), scan=nmap_sT(1-1024) |
| DoS/DDoS | 20 | 55929 | 20 | 192.168.64.11, 192.168.64.13, 192.168.64.15, 192.168.64.17, 192.168.64.2, 192.168.64.3, 192.168.64.5, 192.168.64.7, 192.168.64.9 | 2026-12-25, 2026-12-26, 2026-12-28 | 6 | 3 | dos=ab_HTTP(4000/80), dos=hping3_SYN, dos=slowhttptest, dos=slowloris |
| BruteForce | 20 | 432 | 20 | 192.168.64.11, 192.168.64.13, 192.168.64.15, 192.168.64.17, 192.168.64.2, 192.168.64.3, 192.168.64.5, 192.168.64.7, 192.168.64.9 | 2026-12-25, 2026-12-26, 2026-12-28 | 6 | 4 | brute=hydra_ssh(50pw), brute=hydra_ssh(80pw) |

- 所有攻击捕获均为同一 5 分钟脚本结构（Normal→Scan→BruteForce→DoS/DDoS→Normal）；每捕获 3 个计划攻击段；Scan 除 `lab_campaign` 用 `nmap -sS` 外均为 `nmap -sT`；BruteForce 全部 `hydra` SSH/22；DoS/DDoS 混合 `hping3` SYN、`ab` HTTP flood、`slowloris`、`slowhttptest` 四种活动，故 DoS/DDoS 标签不是单一活动。
- 主机编号：`new_machine`=victim2 (.5/.6)，`new_machine3`=victim3 (.7/.8)，…，`new_machine8`=victim8 (.17/.18)；`new_machine4/5/6/7` 各自带 `_attack_ab`/`_attack_ext`/`_normal_ext`；`lab_campaign*` 为 lab host (.2/.4)。`new_machine4_attack_slow`、`new_machine7_attack_slow`、`new_machine8_attack_ab` 只有脚本、没有对应数据文件。
- **缺失/未使用来源**：c1-c5（`lab_campaign`..`lab_campaign5`）有四分类标签但不在原四分类训练 `TRAIN_FILES`（c6-c8+victim2-7）；`new_machine4_normal_ext`/`attack_ab`、`victim6_attack_ext`、`victim7_normal_ext`/`attack_ab` 在训练；`victim6_normal_ext`、`victim6_multi_attack`、`victim7_multi_attack`/`multi_normal` 不在四分类训练，已用于 VGAE docs/68；`new_machine8_attack`/`normal_ext` 仅测试角色（但已被反复使用）。
- `live_campaign*` 7 组：window 级 plan_label、无逐流四分类标签，未用于四分类训练；`replay_dec29` 2 段/6 缓存：无独立标签；P1 当前/旧日志：victim8 正常背景 only。

## 3. 切分语义

| 协议 | 训练 | 验证 | 测试 | 宽度/相位 | 备注 |
|---|---|---|---|---|---|
| 原始 GNN/XGB（docs/73/78） | c6-c8 + victim2-7（20 capture，199 窗/58303 流） | 无 | victim8 normal_ext+attack（36 窗/5825 流） | 分钟 | 无验证集；victim8 单目标 |
| 短窗/P1_4（docs/89） | victim4-6 attack+normal（51 窗/12305 流） | victim7 attack+normal（16/5140） | victim8 attack+normal_ext（36/5825） | 15/30/60s；phase7 仅 test victim8 | P1_4 训练 15/60 两个 width 的时序模型 |
| LOVO（docs/77/78） | c6-c8+其余 victim2-7（每折剔除 target） | — | victim4/5/6/7 各自全部 capture | 分钟 | victim8 永不参与；victim2/3 从不 held-out |
| P1_3（事件阈值） | victim4-6（shadow15 base） | victim7 attack+normal_ext | victim8 attack+normal_ext 自然/phase7 | 15s | 阈值在 victim7 选；victim8 被再次使用 |

短窗缓存复算（自然对齐，fragments/windows）：

| split | 15s | 30s | 60s |
|---|---:|---:|---:|
| train | 12732/190 | 12456/96 | 12374/51 |
| val | 5257/61 | 5193/31 | 5166/16 |
| test | 6073/143 | 5946/72 | 5886/36 |

phase7（victim8 test）：test_phase7_15s=6086/144；test_phase7_30s=5953/73；test_phase7_60s=5894/37

**关键判断**：原始 GNN/XGB 与短窗/P1_4 是两套不同的切分，不能互相替代。短窗/P1_4 的 host split 在 capture/host 级是干净的（无同一 capture/host 跨 train/val/test；15/30/60/phase7 同属一个 capture，因而同属一个 split）；但 **host 级重用**（victim8 反复测试、victim7 反复验证/阈值）使“留出主机”不是独立终评。原始 GNN 把 c1-c5 排除、victim2/3 始终在训练；LOVO 仅作诊断。多主机 capture 的端点包含其他主机（含 victim8 的 normal peer `.18`），“留出目标主机”不等于“所有端点未见”。

## 4. 重复组、同事件多窗与回放

### 4.1 同分钟同端点通信组
- 全部分钟级：22184 组，重复组 1903 个，组内多流片段覆盖 95528/115809（82.49%），最大组 3827 条；同组多标签 12 组，同组 `pred_temporal` 多预测 0 组（原始预测 CSV 中预测也几乎组内一致）。
  - 这 12 个混合组全部位于多主机捕获的事件边界分钟（{'new_machine6_multi_attack': 9, 'new_machine7_multi_attack': 3}），例如 multi6 16:32/16:33/16:35 与 multi7 17:17 的同一 `.3→victim` 服务组同时含 Scan/BruteForce 或 Normal/DoS 标签；它们是分钟边界/afterglow 带来的弱标签冲突，不是独立混合标签监督。短窗缓存（victim4-8 单主机）自然对齐同组混合标签为 0。
- victim8 分钟级：146 个重复组，覆盖 4797/5825（82.35%）。
- 组定义：`capture, window_1min, src_ip, dst_ip, service`（与 docs/94 一致）；这是**数据分组**，不是独立事件/独立流数量。

### 4.2 docs/94 短窗组统计复算（P1_3 只读派生流）

| view | fragments | groups | multi-flow groups | fragments in repeated groups | share | max group | mixed true-label groups | mixed pred groups | max prob range | macro-F1 | accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test_natural | 6073 | 1808 | 443 | 4708 | 77.52% | 2234 | 0 | 0 | 9.41e-14 | 1.0000 | 1.0000 |
| test_phase7 | 6086 | 1824 | 446 | 4708 | 77.36% | 2158 | 0 | 0 | 9.09e-13 | 0.9746 | 0.9990 |
| val | 6844 | 1818 | 482 | 5508 | 80.48% | 2376 | 0 | 0 | 3.02e-14 | 1.0000 | 1.0000 |

- 与 docs/94 预期逐项比较：20 项，匹配 20，不匹配 0；明细 `docs94_reproduction.json`。
- 这是对既有 P1_3 预测的重算，不是本次重新推理；预测组内近乎一致与 docs/94 一致。注意同组无混合真值，不能测试模型在同组混合标签下的区分能力。

### 4.3 同事件不同窗长/偏移（原始观测共享）

摘录（完整见 `cache_overlap.csv` / `event_view_matrix.csv`）：

| comparison | rows_a | rows_b | common natural keys | identical 76 rows | shared 5-tuple groups | overlapping-interval 5-tuple groups |
|---|---:|---:|---:|---:|---:|---:|
| new_machine4_attack:minute_pred_vs_15s_natural | 4338 | 4384 | 4338 | 730 | 4338 |  |
| new_machine4_attack:minute_pred_vs_60s_natural | 4338 | 4346 | 4338 | 730 | 4338 |  |
| new_machine4_normal:minute_pred_vs_15s_natural | 497 | 559 | 497 | 0 | 496 |  |
| new_machine4_normal:minute_pred_vs_60s_natural | 497 | 511 | 497 | 0 | 496 |  |
| new_machine5_attack:minute_pred_vs_15s_natural | 5047 | 5097 | 5047 | 505 | 5047 |  |
| new_machine5_attack:minute_pred_vs_60s_natural | 5047 | 5053 | 5047 | 505 | 5047 |  |
| new_machine5_normal:minute_pred_vs_15s_natural | 345 | 418 | 345 | 0 | 342 |  |
| new_machine5_normal:minute_pred_vs_60s_natural | 345 | 361 | 345 | 0 | 342 |  |
| new_machine6_attack:minute_pred_vs_15s_natural | 1479 | 1610 | 1479 | 403 | 1479 |  |
| new_machine6_attack:minute_pred_vs_60s_natural | 1479 | 1489 | 1479 | 403 | 1479 |  |
| new_machine6_normal:minute_pred_vs_15s_natural | 599 | 664 | 599 | 0 | 594 |  |
| new_machine6_normal:minute_pred_vs_60s_natural | 599 | 614 | 599 | 0 | 594 |  |
| new_machine7_attack:minute_pred_vs_15s_natural | 4408 | 4446 | 4408 | 243 | 4408 |  |
| new_machine7_attack:minute_pred_vs_60s_natural | 4408 | 4414 | 4408 | 243 | 4408 |  |
| new_machine7_normal:minute_pred_vs_15s_natural | 732 | 811 | 732 | 0 | 725 |  |
| new_machine7_normal:minute_pred_vs_60s_natural | 732 | 752 | 732 | 0 | 725 |  |
| new_machine8_attack:15s_natural_vs_30s_natural | 4379 | 4351 | 4351 | 4323 | 4347 | 4347 |
| new_machine8_attack:15s_natural_vs_60s_natural | 4379 | 4343 | 4343 | 4307 | 4339 | 4339 |
| new_machine8_attack:30s_natural_vs_60s_natural | 4351 | 4343 | 4343 | 4335 | 4339 | 4339 |
| new_machine8_attack:15s_natural_vs_15s_phase7 | 4379 | 4390 | 4351 | 4299 | 4356 | 4356 |
| new_machine8_attack:60s_natural_vs_60s_phase7 | 4343 | 4349 | 4335 | 4315 | 4333 | 4333 |
| new_machine8_attack:minute_pred_vs_15s_natural | 4332 | 4379 | 4332 | 641 | 4331 |  |
| new_machine8_attack:minute_pred_vs_60s_natural | 4332 | 4343 | 4332 | 641 | 4331 |  |
| new_machine8_normal_ext:minute_pred_vs_15s_natural | 1493 | 1694 | 1493 | 0 | 1459 |  |
| new_machine8_normal_ext:minute_pred_vs_60s_natural | 1493 | 1543 | 1493 | 0 | 1459 |  |

- 15/30/60 与 phase7 来自**同一 PCAP** 重新切包/提流，不是独立采集；`identical_76_rows` 是短流完全落在一个窗口内时直接相同的记录，`overlapping-interval 5-tuple groups` 是跨窗长共享原始观测的启发式证据（缓存无包级 ID，故标为启发式）。
- `event_view_matrix.csv` 按事件列出 15n/30n/60n/15p/30p/60p 的片段/窗计数：同一事件在多个视图出现，不得作为独立重复样本。
- 回放：`replay_dec29/scan.pcap`、`background.pcap` 由 `replay.py` 从 `/tmp/victim8_realtime/work/cap_0008..0010`、`cap_0036..0038` 复制；源文件已不存在。`verify.csv` 与 `scan_15.csv` 的重叠见 `cache_overlap.csv`；replay 段没有独立标签，`results/victim8_15s_passive_dec29.csv` 的 1024 Scan 是模型输出，不是真值。

### 4.4 精确重复与近重复

- 预测 CSV 内自然键重复为 0（各 capture）；`_tn` 是基 capture 的 target-normal 别名：
  - `lab_campaign2_tn` vs `lab_campaign2`：rows 6536/6536，共同自然键 6536，76 维特征完全相同 6536，不同 0；含 23 维历史的 99 维完全相同 0。
  - `lab_campaign5_tn` vs `lab_campaign5`：rows 2783/2783，共同自然键 2783，76 维特征完全相同 2783，不同 0；含 23 维历史的 99 维完全相同 2783。
- raw→prediction：31 个 capture，pred 115809 行，匹配 raw 115809 行，76 维完全相同 9017 行；raw 比 pred 多 96 行（主要是被 prepare_flows 过滤掉的非 victim/非实验主机流）。预测 CSV 是 raw 的过滤/标注视图，**不是独立观测**。
- 行为签名近重复：跨 capture 的 76 维行为签名重复组 2430 组，涉及 34343 行；主要是重复正常 HTTP/iperf 模式。**不得无依据删除正常重复流**；见第 7 节敏感性选项。
- 缓存内自然键重复为 0（见 `cache_inventory.csv`）；缓存跨视图相同行/共享 5-tuple 组见 4.3。

## 5. 标签来源、缺失与冲突

- 原始预测 CSV：`attacker .3 源 IP + 计划攻击段 -> 标签，否则 Normal`。对 30 个有 schedule 的 base capture 重算，标签不一致数：
  - 重算不一致 capture：无（0）；`lab_campaign3` schedule 缺失，无法重算。
  - 参考分钟事件 60 个；计划攻击段 57 个（19 个有 schedule 的攻击 capture × 3）；缺 `lab_campaign3` 的 3 个计划段，故 schedule 段比参考事件少 3。
- 短窗弱标签（`eval_vm_short_windows.capture`）：先取 reference `y>0` 的分钟标签，再把攻击分钟内**所有涉及 .3 的片段**（含反向流）标为该类，其余 Normal。因此：
  - 反向流（dst=.3）在短窗被标攻击，而原始预测/计划规则为 Normal：累计 96 条片段；
  - .3 源但时间落在计划攻击段之外（分钟扩展/边界）累计 0 条；
  - 与可匹配的 reference 行标签不一致 0 条（详见 `label_conflicts.csv` 的 42 个 cache 行）。

victim8 attack 缓存关键行（自然 15s / phase7 15/30/60s）：

| cache | weak normal/scan/dos/brute | weak attack reverse | .3 attack outside schedule | mismatches vs ref | mixed groups | mixed windows |
|---|---:|---:|---:|---:|---:|---:|
| 15s natural | 331/1024/2999/25 | 8 | 0 | 0 | 0 | 6 |
| 15s phase7 | 334/1024/2999/33 | 16 | 0 | 0 | 0 | 7 |
| 30s phase7 | 311/1024/2999/25 | 8 | 0 | 0 | 0 | 6 |
| 60s phase7 | 301/1024/2999/25 | 8 | 0 | 0 | 0 | 4 |

- 30/60s phase7 窗跨事件时，同一窗/组可出现两个攻击类（或攻击+正常）；15s phase7 docs/94 复算混合组为 0，但 30/60s 边界更宽，计数值以本表为准。
- 多主机捕获：`new_machine7_multi_normal`/`multi_attack` 含主机 .1/.10/.14/.15/.16/.18/.3；`.3` 在 normal_ext/multi_normal 中作为 benign 源出现，不能仅凭 `.3` 判攻击；`new_machine6_normal_ext` 也含 `.3`。
- 无独立逐流真值：所有标签来自手工 schedule/事件分钟；无包级/会话级独立注释。短窗缓存自然对齐同组 label 同质（混合组 0）；分钟级多主机捕获存在 12 个边界/afterglow 混合组（§4.1），但不足以作为独立混合标签验证。P1 日志无攻击真值。

## 6. P1 日志与 docs 交叉核对

P1 运行（只读快照）：

| run | category | full-log windows | block windows | block flows | block packets (by width) | block alerts | display receipts (block) | attack truth |
|---|---|---|---:|---|---:|---:|---|---|
| `live15_30m_20261230_0647` | old_30m_normal_background | {"15": 127, "60": 31} | {"15": 120, "60": 30} | {"15": 1695, "60": 1539} | {"15": 31662, "60": 31662} | 0 | {"15": 75, "60": 19} | none |
| `p1_v2_20m8h_20261230_0936` | partial_v2_run_stopped_early | {"15": 50, "60": 11} | {"15": 47, "60": 11} | {"15": 663, "60": 560} | {"15": 12311, "60": 11410} | 0 | {"15": 5, "60": 3} | none |
| `p1_v2_20m_20261230_0950` | current_v2_20m_normal_background | {"15": 83, "60": 20} | {"15": 80, "60": 20} | {"15": 1129, "60": 1028} | {"15": 21025, "60": 21025} | 0 | {} | none |
| `faults_20261230_0645` | synthetic_fault_regression |  |  |  |  |  |  | none |

- 旧 30m 日志覆盖 06:45:15–07:16:45（127/31 窗）；按协议验收块 06:46–07:16（120/30 窗）复算与 docs/105/106 对比见 `docs_claims_check.csv`；当前 20m（09:50–10:10）为正常背景 only；0936 运行在 09:47 提前停止，仅 50/11 窗（不是完整 20m/8h）。
- P1 日志只有模型预测/告警与包流计数，不能作为四分类真值；正常背景分母可报告，但不能与攻击召回混用。P1_3 使用 victim7 验证 + victim8 测试；P1_4 训练 victim4-6、验证 victim7、测试 victim8。

## 7. 泄漏检查与独立终评可行性

### 7.1 切分交叠断言
- PASS `original_train_test_capture_disjoint`：intersection=[]
- PASS `short_train_val_test_capture_disjoint`：train&val=[], train&test=[], val&test=[]
- PASS `short_host_disjoint`：train=['victim4', 'victim5', 'victim6'], val=['victim7'], test=['victim8']
- PASS `original_host_disjoint`：train=['campaign0', 'victim2', 'victim3', 'victim4', 'victim5', 'victim6', 'victim7'], test=['victim8']
- PASS `original_train_test_natural_key_overlap`：n_common_natural_keys=0
- PASS `original_train_test_event_overlap`：n_common_events=0
- PASS `short_window_no_capture_in_multiple_splits`：violations={}
- PASS `short_window_derived_views_same_split`：15/30/60 and phase7 caches are attached to one base capture; current short-window split assigns one capture to one split. Re-splitting by event/window must carry all widths/offsets together.

### 7.2 重用与共享观测
- victim8 host 已在 8 个实验上下文出现：original_gnn_test, xgb_test, short_window_test, docs94_group_audit, shadow15_replay_dec29, p1_3_test, p1_4_test, p1_live_normal_background。
- victim7 host 已在 8 个上下文出现：original_gnn_train, lovo_fold7_test, xgb_train, short_window_val, p1_3_val, p1_4_val, p1_threshold_selection, vgae_multihost_victim7；P1_3 阈值在 victim7 选。
- 15/30/60/phase7/replay 共享原始包观测；同 capture 的所有视图必须同组同折；`cache_overlap.csv` 记录 common natural keys / identical 76 rows / shared 5-tuple / overlapping intervals。
- 多主机捕获已用于 VGAE docs/68（victim6_multi_attack+normal_ext、victim7_multi_attack+multi_normal）；含训练主机和 victim8 正常端 `.18`。
- replay_dec29 来自 Dec-29 实时 cap，非新采集批次；无独立标签；`verify.csv` 与 scan_15 部分重叠。P1 当前/旧日志为 victim8 正常背景，无攻击真值。

### 7.3 四张表（独立终评可行性；每类 0 个 untouched 独立事件）

| 表 | 类 | 状态 | 参考事件总数 | 未触碰独立事件 | 候选/已观察 | 主要阻塞 |
|---|---|---|---:|---:|---|---|
| same_type_new_activity | Normal | blocked | 0 | 0 | 0（） | 同实验室/同工具/同 host，候选已被其他实验使用 |
| future_time | Normal | blocked | 0 | 0 | 0（） | 仅 Dec-28 16:31/17:15 multi；无 Dec-29/30 攻击标签 |
| unseen_host | Normal | blocked | 0 | 0 | LOVO 4-7 诊断；victim8 已反复 | victim8/victim7 已重复使用；victim2/3 从未 held-out |
| unseen_service | Normal | blocked | 0 | 0 | 0 | 无未见服务攻击；Brute=SSH/22，DoS=HTTP/80，Scan=1-1024 |
| same_type_new_activity | Scan | blocked | 20 | 0 | 7（lab_campaign, lab_campaign2, lab_campaign3, lab_campaign4, lab_campaign5, new_machine6_multi_attack, new_machine7_multi_attack） | 同实验室/同工具/同 host，候选已被其他实验使用 |
| future_time | Scan | blocked | 20 | 0 | 2（new_machine6_multi_attack, new_machine7_multi_attack） | 仅 Dec-28 16:31/17:15 multi；无 Dec-29/30 攻击标签 |
| unseen_host | Scan | blocked | 20 | 0 | LOVO 4-7 诊断；victim8 已反复 | victim8/victim7 已重复使用；victim2/3 从未 held-out |
| unseen_service | Scan | blocked | 20 | 0 | 0 | 无未见服务攻击；Brute=SSH/22，DoS=HTTP/80，Scan=1-1024 |
| same_type_new_activity | DoS/DDoS | blocked | 20 | 0 | 7（lab_campaign, lab_campaign2, lab_campaign3, lab_campaign4, lab_campaign5, new_machine6_multi_attack, new_machine7_multi_attack） | 同实验室/同工具/同 host，候选已被其他实验使用 |
| future_time | DoS/DDoS | blocked | 20 | 0 | 2（new_machine6_multi_attack, new_machine7_multi_attack） | 仅 Dec-28 16:31/17:15 multi；无 Dec-29/30 攻击标签 |
| unseen_host | DoS/DDoS | blocked | 20 | 0 | LOVO 4-7 诊断；victim8 已反复 | victim8/victim7 已重复使用；victim2/3 从未 held-out |
| unseen_service | DoS/DDoS | blocked | 20 | 0 | 0 | 无未见服务攻击；Brute=SSH/22，DoS=HTTP/80，Scan=1-1024 |
| same_type_new_activity | BruteForce | blocked | 20 | 0 | 7（lab_campaign, lab_campaign2, lab_campaign3, lab_campaign4, lab_campaign5, new_machine6_multi_attack, new_machine7_multi_attack） | 同实验室/同工具/同 host，候选已被其他实验使用 |
| future_time | BruteForce | blocked | 20 | 0 | 2（new_machine6_multi_attack, new_machine7_multi_attack） | 仅 Dec-28 16:31/17:15 multi；无 Dec-29/30 攻击标签 |
| unseen_host | BruteForce | blocked | 20 | 0 | LOVO 4-7 诊断；victim8 已反复 | victim8/victim7 已重复使用；victim2/3 从未 held-out |
| unseen_service | BruteForce | blocked | 20 | 0 | 0 | 无未见服务攻击；Brute=SSH/22，DoS=HTTP/80，Scan=1-1024 |

**必须重新采集/留出**：
- 新的独立采集批次（建议新 victim 主机，如 victim9；不同日期，最好不同实验室/网段）
- 每类至少多个独立事件（现有每类约 20 个事件但同一工具/同一实验室；BruteForce 仅 SSH/hydra，需新工具/服务/活动）
- 独立逐流真值或至少可审计的包级/会话级真值（不能仅靠分钟标签）
- 至少一个同组内混合标签事件或明确报告同组区分能力未验证
- 新服务目标（例如 FTP/21 BruteForce、其他端口/协议的 DoS）与未见正常服务背景
- 独立未来时间段（在冻结日之后采集）；不能拿 multi captures 或 replay/P1 normal-only 冒充
- 若保留 victim4-7 LOVO，只能作开发诊断；不能用 victim8 作为终评

### 7.4 事件级 vs 流级分组要求与 group-equal 指标
- P2：freeze grouping before training: capture batch, host, event, communication group, flow natural key; all derived widths/offsets/replays inherit group
- P2：split by independent activity/event or host/capture batch, never by random flow; all caches/fragments of one PCAP/event in one split
- P2：history isolation: reset at split/capture/session boundaries; warm-up only from training or past visible windows; no test labels in history/selection
- P2：report flow-level macro-F1 as primary (pre-registered), plus group-equal and event-equal secondary; if group has one label, group-equal is still not mixed-label evidence
- P2：per-class support across folds; missing class -> NA not 0; report seeds, worst seed, confusion, per-activity, per-host, per-service
- P1：report window-level, event-level and flow-level denominators separately; do not count repeated flows from one communication group/event as independent samples
- P1：event truth from contiguous labelled minutes (P1 convention); schedule events and reference-minute events are distinct objects; align explicitly
- P1：P1 live normal logs have no attack truth; cannot provide event recall/first-detection; only normal false alarms per effective normal hour
- P1：cross-window event merging (<=30s start gap, recovery after two non-trigger windows) must be frozen before final eval; event IDs are per run/session
- P1：missing/empty/error windows separate; empty not normal; display receipt missing != no alert
- group-equal：flow weight w_i = 1/n_group for each flow in its pre-declared communication group (minute/short-window group), or compute metric per group and average groups equally; report both flow-equal and group-equal.
- 事件等权：one weight per reference event (attack) or per normal observation segment; do not multiply by number of fragments/windows.
- 限制：with homogeneous groups this reduces dominance but cannot test within-group mixed-label discrimination; no substitute for independent event truth.

### 7.5 正常重复流敏感性选项（不无依据删除）
- 主分析保留全部正常流（部署基率真实）；同时报告按通信组等权/逆组大小加权、按事件等权、以及仅去重 exact duplicate 的敏感性；任何去重需预注册并报告前后样本数/类别支持，不能因为“重复”删除正常 HTTP/iperf 流。
- 若做去重：保留 exact natural-key 重复的 normal 流（当前为 0）；行为签名重复仅作为敏感性，不默认删除；训练/验证/测试同组同折。

## 8. docs 核对与反例清单

| check | source | match | recomputed | claim |
|---|---|---|---|---|
| docs73_original_split | docs/73 | yes | train 199 / 58303; test 36 / 5825 | train 199 windows / 58,303 flows; test 36 windows / 5,825 flows |
| docs73_test_class_counts | docs/73 | yes | 1785 / 1024 / 2999 / 17 | victim8 Normal 1785 / Scan 1024 / DoS 2999 / Brute 17 |
| docs89_victim8_counts | docs/89 | yes | {"15s": [6073, 143], "30s": [5946, 72], "60s": [5886, 36]} | victim8 15s 6073/143, 30s 5946/72, 60s 5886/36 (fragments/windows) |
| docs94_group_audit | docs/94 | yes | {"test_natural": {"fragments": 6073, "groups": 1808, "multi_flow_groups": 443, "fragments_in_repeated_groups": 4708, "repeated_group_fragment_share": 0.7752346451506669, "max_group_fragments": 2234, "groups_with_multiple_true_labels": 0, "groups_with_multiple_pred_classes": 0, "max_within_group_prob_range": 9.414691248821327e-14, "accuracy": 1.0, "macro_f1": 1.0, "captures": ["new_machine8_attack", "new_machine8_normal_ext"]}, "test_phase7": {"fragments": 6086, "groups": 1824, "multi_flow_groups": 446, "fragments_in_repeated_groups": 4708, "repeated_group_fragment_share": 0.7735787052251069, "max_group_fragments": 2158, "groups_with_multiple_true_labels": 0, "groups_with_multiple_pred_classes": 0, "max_within_group_prob_range": 9.0949470156117e-13, "accuracy": 0.9990141307919816, "macro_f1": 0.974631087063453, "captures": ["new_machine8_attack", "new_machine8_normal_ext"]}, "val": {"fragments": 6844, "groups": 1818, "multi_flow_groups": 482, "fragments_in_repeated_groups": 5508, "repeated_group_fragment_share": 0.8047925189947399, "max_group_fragments": 2376, "groups_with_multiple_true_labels": 0, "groups_with_multiple_pred_classes": 0, "max_within_group_prob_range": 3.019806626980426e-14, "accuracy": 1.0, "macro_f1": 1.0, "captures": ["new_machine7_attack", "new_machine7_normal_ext"]}} | 6073/1808, 4708 repeated (77.52%), max 2234; phase7 6086/1824, 4708 (77.36%), max 2158; 0 mixed labels/pred; macro 1.0 / 0.9746 |
| docs105_30m_counts | docs/105,106 | yes | records={"15": 120, "60": 30}; packets_by_width={"15": 31662, "60": 31662}; flows_by_width={"15": 1695, "60": 1539}; alerts=0; display={"15": 75, "60": 19}; full_log_records={"15": 127, "60": 31} | 30m: 120/30 windows, 31,662 packets, 1695/1539 flows, 0 alerts, display 75/120 and 19/30 |
| docs90_replay_scan | docs/90 | yes | scan windows=13; max Scan=1024; background attack preds=0 | shadow15 replay scan at 16:35:00 has 1024 Scan; background predicted Normal |
| docs92_5min_live | docs/92 | yes | rows=25; widths={"15": 20, "60": 5}; 15s_packets=2712; 60s_packets=2712; 15s_flows=149; alerts=0 | 5-minute live: 20 short/5 minute windows, 2712 packets/149 flows, 0 alerts |
| p1_current_20m | P1 v2 current | yes | block_records={"15": 80, "60": 20}; full_log_records={"15": 83, "60": 20}; expected 15=80/60=20; flows=2198; alerts=0 | 20m: 80/20 windows at 09:50-10:10, normal-only |
| p1_0936_partial | P1 v2 0936 | yes | records={"15": 50, "60": 11}; stop=user requested stop 8h long run to switch to P2 work list; before 20m block completed | run stopped early at 09:47; not a completed 20m/8h run |

## 9. 复现与文件

```bash
cd /Users/polaris/项目/2027-thesis-network-anomaly
.venv/bin/python -B scripts/p2/audit_vm.py --run-id 20261230_1040_recompute_$(date +%Y%m%d_%H%M%S)
```

- 主命令/退出码/耗时：`commands.json`、`manifest.json`；输入/输出哈希：`source_hashes.csv`、`hashes.sha256`；复现脚本：`reproduce.sh`。
- 主要表：`data_inventory.csv/json`、`class_inventory.csv`、`class_capture_inventory.csv`、`cache_inventory.csv`、`events_reference.csv`、`events_schedule.csv`、`event_view_matrix.csv`、`split.csv`、`split_summary.json`、`groups_minute.csv`、`groups_short_window.csv`、`group_members_minute.csv`、`group_members_short_window.csv`、`windows_short_window.csv`、`cache_overlap.csv`、`duplicates_exact.csv`、`near_duplicates.csv`、`duplicates_summary.json`、`label_conflicts.csv/json`、`leakage_checks.json`、`reuse_matrix.csv`、`feasibility.json/csv`、`p1_log_inventory.csv`、`docs94_reproduction.json`、`docs_claims_check.csv`、`docs_crosscheck.csv`、`source_hashes.csv`。

## 10. 限制与注意事项

- Read-only audit; no model training/rerun; shadow15/P1_3/P1_4 numbers are referenced/computed from stored derived files, not re-inferred.
- P1 logs were snapshotted after the 20-minute short test; current run may still be finalizing; log-derived counts are as of audit finish.
- P1 current/old logs are normal-only victim8 background and provide no attack truth.
- Labels in prediction CSVs are schedule-derived weak labels; short-window labels are minute-derived weak labels; no independent per-flow truth.
- Cross-width 5-tuple interval overlap is heuristic shared-observation evidence; no packet-level IDs in caches.
- Some source pcap/schedule artifacts are absent (lab_campaign3); those are marked unverified, not filled.
- Replay_dec29 source /tmp caps are absent; only derived pcaps/caches remain.
- 无独立终评数据：本报告只支持“可继续开发集分组交叉验证”，不支持“独立验证成功”。
- 原始流量和敏感 IP 留在本地，本目录未复制原始 PCAP/流表；仅记录哈希、路径与统计。
- 本报告中的 P1 当前运行计数为审计结束时的只读快照；若运行仍在收尾，以 `p1_log_inventory.csv` 与原始日志为准。

## 11. 指南版本
- P2 指南 `P2-DeepSeek架构重建与独立泛化验证工作指南.md`：sha256 `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`，187 行；本报告按 187 行版本（2026-12-30 09:52 重写）记录 M1 内容；§7 架构文件由 `p2-arch` 独占，本任务未修改。

