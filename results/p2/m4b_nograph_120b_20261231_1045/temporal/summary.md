# 119 §6 + 120B 时序准备（G1_no_graph）— 全 1,481 窗索引与轻量 last-seen 回放

**状态：120B 修订索引与轻量回放完成；原有 9 项合成测试 + 16 项 120B 回归测试全部通过；未训练任何 GRU/时序模型。**

本目录只交付可复核的时序索引、历史可用性/过期统计和状态语义测试。覆盖率只说明“目标窗外是否可能存在因果历史”，不证明 GRU 收益；全网格/截断回放一致只针对轻量 last-seen 历史与过期掩码，**不证明完整 GRU 输出等价**。

## 1. 时间假设

schedule-supported, minute-start simulated, not packet-verified: raw Timestamp is floored to the minute (raw hour<6 -> +12h); availability = start_minute + max(0, floor((max(0, Flow Duration) - 1) / 60,000,000)) minutes; there is no CICIDS2017 PCAP in the repository.

### 分母与“未训练”状态

- 分母：网格窗 **1,481**；目标窗 **301**；非目标观测窗 **1,179**（首目标前 + 目标间 **528**，尾部 **651**）；目标窗 (window, source host) 对 **28,932**；OOF 流 **704,192**；全网格 host-window 对 **111,910**。
- first_seen/expired/valid 的 OOF 分母均为 **704,192**；gap 桶的分母为有历史流 **687,562**（704,192 − 16,630），再单列 first_seen 16,630 后回到 704,192。
- **未训练：** 本工作流没有训练 GRU/G1/GAT，也没有任何时序性能指标；所有数字仅是索引、历史可用性与轻量 last-seen 回放证据。

## 2. 全 1,481 窗索引核对

- 行数 **1,481**；会话 **5**；连续段 **12**（每折 6）；状态重置边界 **12**（run_start=1, session_change=4, fold_change=7）；段末边界 **12**。
- 目标窗 **301**（fold_a 159 / fold_b 142）；非目标观测窗 **1179** = 首目标前 **517** + 目标间 **11** + 最后目标后 **651**；空窗 **1**（Tue 2017-07-04 08:53，段 8 第 0 窗）；观测窗 **1480**。
- 分区和：301 + 517 + 11 + 651 + 1 = 1,481。
- 目标位置：首目标 **12** / 中间目标 **277** / 末目标 **12** / 单目标段 **0**。
- 目标的前置非目标观测上下文：pre_first **12** 个目标（517 窗）、between **7** 个目标（11 窗）、none **282** 个目标（0 窗）；总计上下文窗 **528**。
- 301/301 目标窗有同段更早观测窗（最少 8；目标前上下文最少 0）；289/301 有更早目标窗。
- 目标窗观测 **837,374** = 监督 OOF **704,192** + context **133,182**；非目标观测 **983,117**；同段可用观测 **1,820,491**。
- 原始 CSV 行 2,109,792，非空 Timestamp 1,821,190；avail 越界 153，跨段 546。

## 2b. 120B 修订：非目标窗图上下文计数归零（120A §二.1）

- **原缺陷：** 原索引把非目标窗 `n_context` 置 0，却用全部观测计算首次出现数，导致 `n_context_recurrent_in_segment` 在 **1,129** 个非目标窗为负、合计 **−51,797**；首行为 −1,579（最小 −1,807）。原索引未作为序列模型输入。
- **修法：** 保持 `n_context` 的目标图含义；仅目标窗计算图内上下文首次/重复数，非目标窗三个图内上下文计数统一为 **0**。新增 `non_target_first` / `non_target_recurrent` 两列，非目标观测 **51,797 + 931,320 = 983,117** 守恒。**不截断负值**，所有数量字段逐窗非负且守恒。
- **修订后：** 负数行/单元 **0 / 0**；目标图上下文首次 775 + 重复 132,407 = 133,182（= 目标 `n_context`）。
- **与原索引对照：** 变更行 **1129**（恰为原负数行，改 2 列共 2258 个既有单元）；301/301 目标窗的两列上下文 **完全一致**，301/301 目标窗全部 60 个原始列一致；1,180 个非目标窗其余 58 列一致。原始 60 列顺序保留，新列追加为第 61–62 列。
- **独立审计对照：** `results/audit_120/index_comparison.csv` 的 1,481 行、7 个修正字段全部匹配；其 `observed_*` 两列复现原索引。
- **证据：** `negative_counts_before_after.json`、`changed_rows.csv`、`target_unchanged.csv`、`original_vs_rev_checks.json`、`real_data_verification.json`、`revision_verification.json`；原运行只读，原运行校验 261/261 仍通过。

## 3. 稳定源主机键验证（不使用每窗局部编号）

- 原始 `Source IP` 与 prepared source `host_keys[src_idx]`：301/301 目标窗源主机集合一致；**837,374/837,374** 条目标窗观测逐流一致（不一致 0）。
- 目标窗 (window, source host) 行 **28,932**；唯一源主机 **6,622**；同一窗内多局部编号的源主机 0。
- 同段重复出现 **16,896** 次，其中局部 host index 改变 **16,495** 次（**97.63%**），仅 401 次未变。故状态键必须是真实源主机身份（原始 Source IP），局部编号不可用作键。

## 4. 轻量 last-seen 回放：全网格 vs 每段末目标后停止

- 全网格路径：处理 **1,481** 窗，重置 12 次，空窗处理 1 个；写入 111,910 次（其中从零写入 37,291）；目标评估 301 窗 / 28,932 个 (目标窗, 源主机) 对。
- 截断路径：处理 **830** 窗（301 目标 + 528 前置/目标间非目标观测 + 1 空窗），跳过尾窗 **651** 个 / **500,147** 条观测 / **45,938** 次 host 写入；写入 65,972 次。
- 一致：目标窗 301/301、目标宿主对 **28,932/28,932**、OOF 流 **704,192/704,192**；history existence / gap / expired mask / valid mask / write_from_zero 不一致均为 0；两路径 first_seen/expired/valid 均为 16,630/1,510/686,052。
- 语义：先读后写；同窗写入不可见（gap 0 读零）；每个连续段起点重置（覆盖会话/fold 变化）；空窗只推进时钟、不写不伪造观测；gap 以含空窗的完整网格分钟计。

### 528 vs 1,179 的建议（含边界）

Full-grid and truncated-at-last-target last-seen replay agree on every target evaluation: 301/301 target windows, 28,932/28,932 (target window, source host) pairs, and 704,192/704,192 OOF flow outcomes (history existence, gap, expiry mask, read/write-from-zero). For the lightweight last-seen history path, future development sequences may therefore narrow non-target updates to the 528 pre-first + between observed windows (517 + 11), keep the 301 target windows and the empty clock-only window (830 processed windows), and skip the 651 tail windows (500,147 observations; not updating their host state) without changing any target history/expiry evaluation.

**边界：** This does NOT prove full GRU output equivalence. A learned GRU hidden state, non-linear updates, BPTT/training trajectory, any pooling/normalization, or later use of tail-window flows could still change target outputs. Retain the full-grid audit and require an explicit full-grid vs truncated model replay (weights fixed) before claiming GRU equivalence; do not narrow training sequences on the basis of this lightweight check alone.

## 5. 冷启动与过期（gap > 60）

- 总 OOF **704,192**：首次出现 **16,630**（2.36%），历史过期 **1,510**（0.21%），仍有可用历史 **686,052**（97.42%）。无可用状态 = 16,630 + 1,510 = **18,140**（2.58%）；首次出现率与无可用状态率分列，不能混用。
- target-host 级：28,932 对中 first_seen 8,281、expired 771、valid 19,880、write_from_zero 9,052。

### 按折与真实类别（OOF 流）

| fold | class | oof | first_seen | expired | valid | first_seen_share | expired_share | valid_share | no_usable_share |
|---|---|---|---|---|---|---|---|---|---|
| fold_a | Normal | 181904 | 8366 | 178 | 173360 | 4.60% | 0.10% | 95.30% | 4.70% |
| fold_a | Scan | 25099 | 0 | 0 | 25099 | 0.00% | 0.00% | 100.00% | 0.00% |
| fold_a | DoS/DDoS | 11286 | 0 | 0 | 11286 | 0.00% | 0.00% | 100.00% | 0.00% |
| fold_a | BruteForce | 7936 | 0 | 0 | 7936 | 0.00% | 0.00% | 100.00% | 0.00% |
| fold_a | WebAttack | 1474 | 0 | 0 | 1474 | 0.00% | 0.00% | 100.00% | 0.00% |
| fold_a | ALL | 227699 | 8366 | 178 | 219155 | 3.67% | 0.08% | 96.25% | 3.75% |
| fold_b | Normal | 165794 | 6204 | 1243 | 158347 | 3.74% | 0.75% | 95.51% | 4.49% |
| fold_b | Scan | 11170 | 70 | 0 | 11100 | 0.63% | 0.00% | 99.37% | 0.63% |
| fold_b | DoS/DDoS | 292989 | 1990 | 0 | 290999 | 0.68% | 0.00% | 99.32% | 0.68% |
| fold_b | BruteForce | 5897 | 0 | 89 | 5808 | 0.00% | 1.51% | 98.49% | 1.51% |
| fold_b | WebAttack | 643 | 0 | 0 | 643 | 0.00% | 0.00% | 100.00% | 0.00% |
| fold_b | ALL | 476493 | 8264 | 1332 | 466897 | 1.73% | 0.28% | 97.99% | 2.01% |
| ALL | ALL | 704192 | 16630 | 1510 | 686052 | 2.36% | 0.21% | 97.42% | 2.58% |

注：`first_seen_share`/`expired_share`/`valid_share`/`no_usable_share` 显示为百分比；`fold=ALL, class=ALL` 为总计。

### A 折冷启动攻击支持与 B 折 BruteForce/SSH 明细

- **A 折冷启动攻击支持 = 0**：fold_a first_seen 仅 Normal 8,366；Scan/DoS/DDoS/BruteForce/WebAttack first_seen 均为 0。A 折 expired 也只出现在 Normal（178），攻击类 0。
- B 折 first_seen：Normal 6,204、Scan 70、DoS/DDoS 1,990；BruteForce/WebAttack 为 0。B 折攻击类冷启动支持 2,060（Scan + DoS/DDoS）。
- B 折 BruteForce：OOF **5,897**，全部为 SSH-Patator；first_seen 0、expired **89**、valid 5,808。**89 条过期全部是 SSH-Patator**；B 折 FTP-Patator 为 0 条。A 折 BruteForce 为 FTP-Patator 7,936 条（expired 0、first_seen 0）。
- 因此不能从 A 折推断冷启动攻击召回；B 折 BruteForce 的 89 条过期支持也仅覆盖 SSH-Patator。

| fold | activity | oof | first_seen | expired | valid_memory |
|---|---|---|---|---|---|
| fold_a | FTP-Patator | 7936 | 0 | 0 | 7936 |
| fold_a | SSH-Patator | 0 | 0 | 0 | 0 |
| fold_b | FTP-Patator | 0 | 0 | 0 | 0 |
| fold_b | SSH-Patator | 5897 | 0 | 89 | 5808 |

### 间隔桶（gap 以完整网格窗计）

| fold | class | oof | first_seen | gap_1 | gap_2_5 | gap_6_15 | gap_16_60 | gap_61_plus | expired | valid | gap_60_exact | gap_61_exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fold_a | Normal | 181904 | 8366 | 157925 | 10853 | 2202 | 2380 | 178 | 178 | 173360 | 9 | 16 |
| fold_a | Scan | 25099 | 0 | 9139 | 30 | 15930 | 0 | 0 | 0 | 25099 | 0 | 0 |
| fold_a | DoS/DDoS | 11286 | 0 | 11066 | 0 | 0 | 220 | 0 | 0 | 11286 | 0 | 0 |
| fold_a | BruteForce | 7936 | 0 | 7877 | 59 | 0 | 0 | 0 | 0 | 7936 | 0 | 0 |
| fold_a | WebAttack | 1474 | 0 | 1474 | 0 | 0 | 0 | 0 | 0 | 1474 | 0 | 0 |
| fold_a | ALL | 227699 | 8366 | 187481 | 10942 | 18132 | 2600 | 178 | 178 | 219155 | 9 | 16 |
| fold_b | Normal | 165794 | 6204 | 146339 | 7999 | 2035 | 1974 | 1243 | 1243 | 158347 | 17 | 14 |
| fold_b | Scan | 11170 | 70 | 6099 | 5001 | 0 | 0 | 0 | 0 | 11100 | 0 | 0 |
| fold_b | DoS/DDoS | 292989 | 1990 | 290167 | 832 | 0 | 0 | 0 | 0 | 290999 | 0 | 0 |
| fold_b | BruteForce | 5897 | 0 | 5808 | 0 | 0 | 0 | 89 | 89 | 5808 | 0 | 0 |
| fold_b | WebAttack | 643 | 0 | 643 | 0 | 0 | 0 | 0 | 0 | 643 | 0 | 0 |
| fold_b | ALL | 476493 | 8264 | 449056 | 13832 | 2035 | 1974 | 1332 | 1332 | 466897 | 17 | 14 |
| ALL | ALL | 704192 | 16630 | 636537 | 24774 | 20167 | 4574 | 1510 | 1510 | 686052 | 26 | 30 |

- **gap == 60**：OOF 流 26 条，全部 valid（expired 0）；target-host 对 19 个，全部 valid。
- **gap == 61**：OOF 流 30 条，全部 expired（valid 0）；target-host 对 23 个，全部 expired。
- 规则：`gap > 60` 过期；`gap == 60` 可读/有效；`gap == 61` 过期。过期后读状态为 0，下一次写入从 0 开始（`write_from_zero=true`；轻量回放用 `write_prior_state=0` 记录，不模拟 GRU）。

## 6. 测试（原状态语义 9 项 + 120B 回归）

- `.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v`：**Ran 9 tests in 0.013s — exit 0, ok=True**（日志 `temporal/test_output.txt`）。
- `.venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v`：**Ran 16 tests in 0.337s — exit 0, ok=True**（日志 `temporal/test_120b_output.txt`）。
- 合计 **25** 项，全部通过 = **True**。
- 原有 9 项覆盖：gap=60 vs 61；先读后写/同窗更新不可见；session/fold/segment 重置；空窗推进时钟且不写；未来扰动不改变当前输出；局部编号变化不跨主机；离线顺序与逐窗执行一致；过期读零且下次写入从零；首次/有效/过期写入标志。
- 120B 回归覆盖：合成复现非目标 `n_context` 负值缺陷及修正；真实索引逐窗非负与守恒；`non_target_first`/`non_target_recurrent` 合计；目标窗与原索引一致；审计 120 期望值；冷启动/过期/gap 60–61/回放结果与原运行一致；重置与空窗语义。测试只证明计数与状态语义，不证明模型收益，也未训练 GRU。

## 7. 校验与复现入口

- 索引/回放检查：**198/198 通过**（index 95 + replay 103；含 120B 非负/守恒/原索引对照检查），逐项见 `coverage_checks.json`；审计 118 的 `cold.csv` 10 行 × 4 数值列与 `windows.csv` 12 段全部数值单元一致。
- 命令（项目根目录）：

```bash
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/build_temporal_index.py
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/replay_last_seen.py
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal.py -v
.venv/bin/python -B tests/p2/test_m4b_nograph_temporal_120b.py -v
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/verify_revision_120b.py
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/build_summary.py
.venv/bin/python -B results/p2/m4b_nograph_120b_20261231_1045/temporal/finalize_manifest.py
```

- 实际 stdout/exit code：`index_stdout.txt`/`index_exit_code.txt`、`replay_stdout.txt`/`replay_exit_code.txt`、`test_output.txt`/`test_exit_code.txt`、`test_120b_output.txt`/`test_120b_exit_code.txt`、`verification_stdout.txt`/`verification_exit_code.txt`、`summary_stdout.txt`/`summary_exit_code.txt`；`commands.json` 记录命令与退出码。
- 全部自有产物哈希见 `checksums.txt`；关键索引与脚本哈希也列于 `readme.md`。

## 8. 限制与“尚未训练”状态

- No GRU/model was trained; this index and its counts are history-availability evidence only, not GRU benefit.
- Time is schedule-supported, minute-start simulated, not packet-verified; no PCAP exists in the repository.
- Two folds share sessions, hosts and services; this is a two-fold development set only.
- First-seen (2.36%) and history-expired (0.21%) are reported separately; no-usable-state is their sum (~2.58%).
- fold_a has zero cold-start attack support; no cold-start attack recall can be inferred from fold_a.
- Target windows are the 301 strict-v2 prepared windows; non-target windows are not prepared graphs.
- 120B: non-target windows carry no graph context; their observations are counted only in non_target_first/non_target_recurrent. Target graph-context counts are unchanged from the original index.
- No GRU/model was trained; this is a last-seen availability replay, not a performance experiment.
- Agreement between full-grid and truncated paths is only for the lightweight last-seen semantics; it does not establish full GRU output equivalence.
- Coverage/history-availability does not imply GRU benefit; the 23-dim handcrafted history already exists.
- fold_a has zero cold-start attack support and zero expired attack support; A-fold cold-start attack recall is not estimable.
- B-fold BruteForce expired support is 89 SSH-Patator flows only; B FTP-Patator has no expired/first-seen support.
- The 60-window expiry rule is a proposed state rule (E=60), not a tuned/validated performance choice; M3's handcrafted 23-dim history uses a separate 5-minute timeout and is not changed here.
- Target windows are the 301 strict-v2 prepared targets; non-target windows are not prepared graphs; no graph/feature build was added.

**未训练声明：** No GRU/G1/GAT model was trained in this workstream. No temporal performance metric exists. Coverage counts only show how often causal history is available; they do not show GRU benefit. The full-grid vs truncated replay agreement is for the lightweight last-seen history/expiry masks only and does NOT prove full GRU output equivalence.
