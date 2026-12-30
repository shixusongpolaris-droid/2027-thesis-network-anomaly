# 117 §6.2 可学习跨窗口时序方案：可行性、最小原型、防泄漏、对照与合成测试

**状态（2026-12-30）：** 覆盖率可行性分析已完成（48/48 检查通过）；合成状态语义测试已完成（10/10 通过，exit 0）；**G1+GRU 原型仅为 proposed 设计，未训练任何模型，无时序性能结果**。本工作流未写 `docs/118`，未修改 M3/M4-A/冻结文件或运行目录，未触碰 `arch/`、`structure/`。

本文件是 §6.2 的研究设计与可行性交付，不是模型成果。所有覆盖率数字来自
[`temporal_coverage.csv`](temporal_coverage.csv) 与
[`temporal/coverage_summary.json`](temporal/coverage_summary.json)；合成测试来自
[`temporal/test_output.txt`](temporal/test_output.txt)。

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| 本轮性质 | 可行性分析 + 合成状态语义测试；**时序模型未训练**；设计为 proposed |
| 全网格 | **1,481** 分钟，5 会话，2 折；**12** 个连续段（每折 6） |
| 目标窗 | **301**（fold_a 159 / fold_b 142）；301/301 有监督流，301/301 有同段更早观测窗 |
| 观测窗 / 空窗 | **1,480** 观测 / **1** 空窗（Tue 2017-07-04 08:53，fold_a 段 8 的第 0 窗）；空窗率 0.0675% |
| 同段可用无标签观测 | **1,820,491**；canonical 五类 **1,820,455**；目标窗节点 **837,374** = 704,192 OOF + 133,182 context |
| 非目标观测窗 / flow | **1,179** 窗 / **983,117** 观测；目标前 517 窗、目标间 11 窗、最后目标后 651 窗 |
| host–window 复现率 | **80,728 / 111,910 = 72.14%** |
| flow 加权复现率 | **1,751,289 / 1,820,491 = 96.20%** |
| stable source-host 率 | **16,511 / 31,182 = 52.95%** 的 host–segment 对在段内 ≥2 窗出现 |
| OOF 冷启动 | **16,630 / 704,192 = 2.36%**（fold_a 8,366 = 3.67%；fold_b 8,264 = 1.73%） |
| gap（所有复现 host–window） | median 2，p90 44，max 390；>60 窗 **6,109 / 80,728 = 7.57%** |
| OOF 有历史 flow 的 gap | median 1，p90 1；≤60 窗 **686,052 / 687,562 = 99.78%**；>60 仅 1,510 |
| 稳定 host 键 | 原始 `Source IP` 与 prepared source `host_keys` **301/301** 一致；局部 host index 在 **16,495 / 16,896 = 97.63%** 的同段重复出现中改变 |
| 状态内存（32×float32/host） | fold_a 7,083 hosts → 906,624 B；fold_b 11,036 hosts → 1,412,608 B（未计键/时钟/激活） |
| 合成测试 | **10/10 OK，exit 0**（0.032 s）；只证明状态语义，不证明模型收益 |
| 未做 | 未训练 G1+GRU；未构建 1,179 个非目标窗的完整图/特征；无性能结果；未写 docs/118 |

**可行性判断：** 从数据可得性看，源主机在目标窗之前的同段出现是充分的（301/301 目标窗都有更早观测窗，最少 8 个、最多 291 个；flow 加权 96.20% 有同段历史），因此“按源主机索引的跨窗记忆”值得做一次**预注册的**对照实验。但这个可行性边界很硬：

1. 记忆只可能直接影响 **97.64%** 的 OOF 流；冷启动的 2.36% 几乎全是 Normal（14,570/16,630 = 87.61%），攻击类的冷启动支持极稀薄，cold-start 的五类 Macro-F1 在 fold_a 甚至不可计算。
2. 准备缓存只有 301 张目标图；**1,179 个非目标观测窗（983,117 条观测）不在缓存里**。这些窗贡献了目标历史暴露量的 77.1%（按窗次）与 53.8%（按 flow 次），并且 12 个段的第一个目标完全依赖它们建立预热。不能用目标图列表冒充自然时间序列。
3. host 级复现率只有 52.95%（host–segment 对），且折/段差异大（段级 host–window 复现率 45.87%–79.23%）。在稀疏攻击段，冷启动比例明显更高；不能只报总体而掩盖这一点。

---

## 1. 可行性分析

### 1.1 数据来源、时间假设与精确分母

**来源（全部只读）：**

| 用途 | 路径 | 说明 |
|---|---|---|
| 1,481 分钟网格与 fold | `configs/p2/m3_folds.csv` | 冻结 M3 折表；5 会话 × 分钟 |
| 可用观测（label-free） | `datasets/raw/CICIDS2017/extracted/TrafficLabelling/` 五份 CSV | 只读 `Source IP`、`Timestamp`、`Flow Duration`；不读 Label |
| 目标窗与监督流 | `results/p2/m3_20261230_1400/prepared/` 的 fold cache graph indexes 与 `oof_manifest.csv.gz` | 只用于识别“哪些窗是目标窗/哪些流监督”和冷启动切分 |
| 稳定 host 键核对 | `prepared/fold_fold_a_prepared.pkl` 的 `host_keys` / `src_idx` | 只读；301 张 prepared 图 |
| 分母交叉核对 | `results/p2/raw_labels_20261230_1058/` 与 `docs/115` | 1,820,455 五类可用流；11 out-of-scope；25 非规范重复 |

**时间假设（必须随结果引用）：** schedule-supported、**minute-start simulated**、**not packet-verified**；仓库没有 CICIDS2017 PCAP。时钟规则：raw hour < 6 → +12 h；其余不变。可用窗口（与 M4 预检评分、strict v2 `avail_window` 一致）：

```text
avail_window = start_minute + max(0, floor((max(0, Flow Duration) - 1) / 60,000,000)) minutes
```

即每条流被分配到其**完整结束后的第一个网格分钟**；不模拟窗口内部分流，不宣称秒级延迟。本文件的“可用观测”均指 start 与 avail_window 同处一个连续段，且都在冻结网格内的观测。原 `raw_labels` 审计的 1,821,190 条非空 Timestamp 观测中，153 条 avail 超出会话网格尾部，546 条 start/avail 跨连续段；二者均被排除（见 checks）。

**精确分母对账（全部实测，48/48 checks 通过）：**

| 步骤 | 数量 | 来源 / 说明 |
|---|---:|---|
| 原始 CSV 行（五份） | 2,109,792 | 含 ThuAM 288,602 条全空行 |
| 非空 Timestamp 观测 | 1,821,190 | 与 `raw_labels` 审计一致 |
| start 与 avail 均在网格 | 1,821,037 | 153 条 avail 超出会话尾 |
| start 与 avail 同连续段 | **1,820,491** | 排除 546 条跨段流 |
| canonical 五类 | **1,820,455** | 1,820,491 − 11 out-of-scope（Heartbleed）− 25 非规范重复副本；与 docs/115 一致 |
| 目标窗观测（原始） | **837,374** | 全部目标窗可用观测；与 prepared target nodes 相等 |
| 监督 OOF | **704,192** | fold_a 227,699 / fold_b 476,493 |
| 目标窗 context 节点 | **133,182** | 837,374 − 704,192；非监督但可更新记忆 |
| 非目标窗观测 | **983,117** | 1,820,491 − 837,374 |
| 空窗 | **1** | Tue 2017-07-04 08:53，fold_a，段 8 首窗；目标窗空窗 0 |
| 连续段 | **12** | 每折 6；FriPortScan 在会话内 fold 交替，产生 4 段 |

补充：36 条被 canonical 五类排除的行（11 out-of-scope + 25 重复）中，**6 条位于目标窗内**，已包含在 837,374 目标窗节点中（作为非监督/context 节点）；其余 30 条在非目标窗。若记忆回放采用“全部 label-free 可用观测”，回放宇宙为 1,820,491；若严格采用 canonical 五类，则为 1,820,455；差异仅这 36 条，建议做敏感性与主口径披露（见 §2）。**评分宇宙始终是 704,192 OOF 监督流，不因记忆回放宇宙而改变。**

### 1.2 按折 / 会话 / 连续段的覆盖率

定义（完整文本见 `temporal/coverage_summary.json`）：

- **连续段（continuous segment）**：同一会话且同一 fold 的最大连续分钟串。fold 变化、会话变化或分钟断点都切段；**状态在每个段边界清空**。本网格 12 段（见下表）。
- **可用观测**：同段、网格内、label-free 观测。
- **host–window 对**：某窗内出现的不同源主机（原始 `Source IP`）计数；同一窗内同一主机只算一对。
- **复现（recurrent）**：该源主机在同一连续段的**更早**观测窗中出现过；冷启动（cold）则从未出现。
- **flow 加权复现**：每条可用观测按其源主机在更早窗是否出现来归类。
- **stable source-host 率**：host–segment 对中，在段内出现于 ≥2 个观测窗的比例（host 级复现）。
- **gap**：当前窗在该段内的序号 − 同一主机上一次出现窗的序号；以完整网格分钟计，**包含空窗**。
- **无监督上下文窗**：非目标网格窗中至少有一条可用观测的窗。
- **OOF 冷启动**：OOF 监督流的源主机在该流所在窗之前、同段内没有出现；否则为 history-present。

**按折汇总（`temporal_coverage.csv` 中 granularity=fold/total）：**

| 组 | 网格 | 观测窗 | 空窗 | 目标窗 | 上下文观测窗 | 目标前上下文窗 | 可用观测 | OOF | OOF 冷启动 | 冷启动占比 | host–win 复现率 | flow 加权复现率 | stable host 率 | gap 中位 | gap p90 | gap>60 | 源主机数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold_a | 386 | 385 | 1 | 159 | 226 | 215 | 547,768 | 227,699 | 8,366 | 3.67% | 64.20% | 95.46% | 49.20% | 2 | 16 | 0.73% | 7,083 |
| fold_b | 1,095 | 1,095 | 0 | 142 | 953 | 302 | 1,272,723 | 476,493 | 8,264 | 1.73% | 75.56% | 96.52% | 55.32% | 2 | 61 | 10.07% | 11,036 |
| **total** | **1,481** | **1,480** | **1** | **301** | **1,179** | **517** | **1,820,491** | **704,192** | **16,630** | **2.36%** | **72.14%** | **96.20%** | **52.95%** | **2** | **44** | **7.57%** | **13,045** |

**按会话汇总（跨折合并；fold 间仍各自 reset）：**

| 会话 | 网格 | 观测窗 | 空窗 | 目标窗 | 上下文观测窗 | 目标前上下文窗 | 可用观测 | OOF | OOF 冷启动 | 冷启动占比 | host–win 复现率 | flow 加权复现率 | gap p90 | gap>60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FriDDoS | 93 | 93 | 0 | 22 | 71 | 26 | 225,745 | 180,115 | 2,875 | 1.60% | 65.06% | 96.84% | 19 | 1.04% |
| FriPortScan | 150 | 150 | 0 | 19 | 131 | 125 | 285,958 | 51,647 | 998 | 1.93% | 55.33% | 95.56% | 8 | 0.00% |
| ThuAM | 241 | 241 | 0 | 59 | 182 | 39 | 170,318 | 58,082 | 2,815 | 4.85% | 68.45% | 94.11% | 26 | 3.61% |
| Tue | 488 | 487 | 1 | 126 | 361 | 253 | 445,880 | 164,192 | 6,371 | 3.88% | 76.37% | 95.50% | 60 | 9.85% |
| Wed | 509 | 509 | 0 | 75 | 434 | 74 | 692,590 | 250,156 | 3,571 | 1.43% | 75.75% | 97.22% | 56 | 9.34% |

**按连续段汇总（12 段；`temporal_coverage.csv` 中 granularity=segment）：**

> 下表的 `seg_00…seg_11` 按覆盖脚本的展示顺序（会话字母序：FriDDoS → FriPortScan → ThuAM → Tue → Wed）编号，仅用于本表定位；**训练/验证回放按真实日期时间与 `target_order`（Tue → Wed → ThuAM → FriPortScan → FriDDoS）**，不按 `seg_*` 编号。`target_window_history.csv` 已给出每目标的真实 `target_order`。

| 段 | 会话 | fold | 网格 | 观测窗 | 空窗 | 目标窗 | 上下文观测窗 | 目标前上下文窗 | 可用观测 | OOF | OOF 冷启动 | 冷启动占比 | host–win 复现率 | flow 加权复现率 | gap 中位 | gap p90 | 目标前观测窗 min–max |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seg_00 | FriDDoS | fold_b | 93 | 93 | 0 | 22 | 71 | 26 | 225,745 | 180,115 | 2,875 | 1.60% | 65.06% | 96.84% | 2 | 19 | 26–47 |
| seg_01 | FriPortScan | fold_a | 61 | 61 | 0 | 6 | 55 | 55 | 43,613 | 4,857 | 180 | 3.71% | 60.82% | 93.26% | 1 | 11 | 55–60 |
| seg_02 | FriPortScan | fold_b | 15 | 15 | 0 | 2 | 13 | 13 | 13,484 | 1,947 | 208 | 10.68% | 45.87% | 88.61% | 1 | 3 | 13–14 |
| seg_03 | FriPortScan | fold_a | 41 | 41 | 0 | 5 | 36 | 35 | 174,161 | 17,376 | 72 | 0.41% | 59.09% | 98.10% | 2 | 10 | 35–40 |
| seg_04 | FriPortScan | fold_b | 14 | 14 | 0 | 3 | 11 | 11 | 24,917 | 15,147 | 320 | 2.11% | 48.94% | 89.93% | 1 | 5 | 11–13 |
| seg_05 | FriPortScan | fold_a | 19 | 19 | 0 | 3 | 16 | 11 | 29,783 | 12,320 | 218 | 1.77% | 47.44% | 91.97% | 1 | 5 | 11–13 |
| seg_06 | ThuAM | fold_a | 61 | 61 | 0 | 38 | 23 | 23 | 62,285 | 43,331 | 2,090 | 4.82% | 62.92% | 93.63% | 2 | 11 | 23–60 |
| seg_07 | ThuAM | fold_b | 180 | 180 | 0 | 21 | 159 | 16 | 108,033 | 14,751 | 725 | 4.91% | 71.11% | 94.38% | 2 | 35 | 16–36 |
| seg_08 | Tue | fold_a | 88 | 87 | 1 | 62 | 25 | 25 | 116,251 | 90,977 | 3,743 | 4.11% | 67.40% | 94.68% | 2 | 17 | 25–86 |
| seg_09 | Tue | fold_b | 400 | 400 | 0 | 64 | 336 | 228 | 329,629 | 73,215 | 2,628 | 3.59% | 79.23% | 95.78% | 2 | 77 | 228–291 |
| seg_10 | Wed | fold_a | 116 | 116 | 0 | 45 | 71 | 66 | 121,675 | 58,838 | 2,063 | 3.51% | 68.28% | 94.99% | 2 | 23 | 66–115 |
| seg_11 | Wed | fold_b | 393 | 393 | 0 | 30 | 363 | 8 | 570,915 | 191,318 | 1,508 | 0.79% | 78.21% | 97.69% | 2 | 70 | 8–42 |

> 目标前观测窗 min–max 为该段内各目标窗之前已观测窗数的最小/最大值；它不包含空窗（seg_08 的目标前空窗 1 已计入 `prior_grid_windows`，但 `prior_observed_windows` 少 1）。

### 1.3 主要发现

**(a) 目标窗都有历史，但 flow 级冷启动仍然存在，且几乎全是 Normal。**

- 301/301 目标窗有 ≥1 个更早观测窗；目标前观测窗数 mean 94.28、median 55、min 8、max 291。0 个目标窗是“全冷”的（无任何有历史 OOF flow）。
- 但按流计，OOF 冷启动 16,630/704,192 = **2.36%**（fold_a 3.67%、fold_b 1.73%）。冷启动流几乎全为 Normal：Normal 14,570（4.19%）、DoS/DDoS 1,990（0.65%）、Scan 70（0.19%）、BruteForce 0（0/13,833）、WebAttack 0（0/2,117）。冷启动流中 Normal 占 87.61%。
- 分折看：fold_a 冷启动只在 Normal（8,366）；fold_b 冷启动为 Normal 6,204 + DoS/DDoS 1,990 + Scan 70。**fold_a 的攻击类冷启动支持为 0；两个折的 BruteForce/WebAttack 冷启动支持都为 0。** 因此 cold-start 的五类 Macro-F1 在 fold_a 无定义、总体上也不可按固定五类计算；后续必须按类报告支持数，并把 cold-start 指标标为“仅在有支持类上可算”的诊断量，不能当作主指标。History-present 子集则五类均有支持（fold_a：Normal 173,538 / Scan 25,099 / DoS 11,286 / BF 7,936 / Web 1,474；fold_b：159,590 / 11,100 / 290,999 / 5,897 / 643）。

**(b) 复现率在 host 级与 flow 级差异很大，必须同时报分母。**

- host–window 复现 72.14%，但 stable host–segment 率仅 52.95%；flow 加权复现 96.20%。也就是说，多数流来自重复出现的主机，但 47.05% 的 host–segment 对在段内只出现于 1 个观测窗。
- 段间差异明显：host–window 复现率从 FriPortScan fold_b 45.87% 到 Tue fold_b 79.23%；flow 加权复现率从 88.61% 到 98.10%；OOF 冷启动占比从 0.41%（seg_03）到 10.68%（seg_02）。**总体 96.20% 不能代表稀疏段**；评测必须按 fold/段/类分别报告，并保留负结果。

**(c) gap 是长尾；状态过期阈值要区分“所有 host–window”与“OOF 历史 flow”。**

| 范围 | gap=1 | 2–5 | 6–15 | 16–60 | >60 | OOF 有历史 flow 的 gap≤60 |
|---|---:|---:|---:|---:|---:|---:|
| fold_a | 47.05% | 31.97% | 10.82% | 9.43% | 0.73% | 99.92% |
| fold_b | 42.06% | 26.28% | 9.11% | 12.47% | 10.07% | 99.72% |
| **total** | **43.40%** | **27.81%** | **9.57%** | **11.65%** | **7.57%** | **99.78%** |

所有复现 host–window 的 gap median 2、p90 44、max 390；7.57% 的复现对超过 60 窗。但 OOF 有历史 flow 的 gap 更集中在 1（median 1、p90 1，92.58% 为 gap=1）；超过 60 的只有 1,510/687,562 = 0.22%。这说明：如果按 60 窗过期，稀疏 host 的 host–window 对会大量重新冷启动，但对实际 OOF 监督流的影响很小（0.22%）。60 与 23 维手工历史的 60 分钟窗口、C5 的 `gap>5min` reset 口径一致；**本设计把它作为预注册初值，不按成绩调参**；后续可做 15/240 敏感性。

**(d) 无监督上下文窗是必要的，不是可选的。**

- 1,179 个非目标观测窗（983,117 条观测）位于 12 个段中；其中 517 在首目标之前、11 在目标之间（合计 528 个因果可用窗）、651 在最后目标之后（对该折目标不可用，但仍可用于完整序列回放/未来折）。**目标窗观测 837,374 只占可用观测的 45.99%。**
- 把 301 个目标窗按 `target_order` 拼成“序列”会丢失：28,377 个目标前观测窗次中的 21,869 个非目标窗次（77.1%）、32,103,604 个目标前 flow 次中的 17,259,371 个非目标 flow 次（53.8%）。12 个段的首个目标（每段 1 个）之前没有更早目标，只能靠非目标窗预热。
- 段内相邻目标对共 289 对：282 对间隔 1 分钟，5 对间隔 2 分钟，2 对间隔 4 分钟；此外 12 个段首目标之前的“上一目标”属于不同段/不同折，必须 reset。**相邻目标图不等于相邻自然分钟**；准备缓存只有目标图，不能直接当全时间序列用。

**(e) 空窗与分区断点必须分开处理。**

全网格仅 1 个空窗（Tue 08:53，段 8 首窗；目标窗空窗 0），空窗率 1/1,481 = 0.0675%（fold_a 1/386 = 0.26%，fold_b 0）。空窗应推进时钟、不更新、不虚构观测；分区断点（会话/fold/连续段）应清空状态与 last-seen。二者语义不同：空窗保留状态（可过期），断点丢弃状态。本网格空窗恰好是段首，空窗后紧跟观测；但设计必须对一般情形的“内部空窗”成立，合成测试覆盖了内部空窗。

**(f) 稳定 host 键必须用原始 Source IP，不能用每窗局部节点编号。**

- 原始 `Source IP` 与 prepared source `host_keys` 在 **301/301** 目标窗完全一致；目标图内 6,622 个不同源主机、28,932 个 target-window×source-host 行。
- 同一段内重复出现在目标窗的同一主机：16,896 个 host–window 行；其中局部 host index 与上一次相同仅 401 个，**改变 16,495 个（97.63%）**；同一窗内同一主机出现多个局部 index 的次数为 0（即窗内映射一致，但跨窗不稳定）。
- 因此记忆槽必须以 stable source-host key（原始 IP）索引；不得用 `src_idx`、节点排序位置或每窗局部编号。按主机维护 `host→slot` 映射，槽位顺序任意且不作为特征。

**(g) 准备缓存一致性验证（已实测）。**

- 目标窗 301 个；目标窗节点 837,374 = prepared target nodes 837,374；目标窗观测 = 704,192 OOF + 133,182 context；目标窗数按 fold 159/142，按会话 FriDDoS 22 / FriPortScan 19 / ThuAM 59 / Tue 126 / Wed 75。
- 原始目标窗 host 集与 prepared source host 集 301/301 相同；OOF 704,192 全部能匹配到可用观测（missing 0、fold mismatch 0、非目标 0）。这些是 `coverage_checks.json` 的 48 项检查的一部分。

### 1.4 上游数据缺口：若准备缓存只有目标图

准备缓存包含 301 张目标图、837,374 节点（含 133,182 context 节点）；这足以重放目标窗内部的流，但**不足**以按自然时间重放。需要在未来训练前补齐：

| 需要的数据/步骤 | 现状 | 必须做什么 |
|---|---|---|
| 1,179 个非目标观测窗的图与特征（983,117 条观测） | 不在 prepared 缓存中；prepared 只含 301 目标图 | 用 strict v2 同一套特征/图构建代码，从原始观测重建全部 1,481 分钟窗；至少覆盖 528 个目标前/目标间因果可用窗；不能只用目标图拼接 |
| 全网格时间索引与段/fold 映射 | fold 表 + 本文件 12 段定义已可复现 | 每窗 `(session, window_start, fold, segment_id, seg_index)`；空窗保留 |
| x76 流特征 + 23 维手工历史 | strict v2 构建器已有；prepared 只保存目标窗 | 为非目标窗生成同样的 x76（76 维）与 23 维因果历史；99 维条件需要 23 维，76 维条件不需要 |
| 标准化/词表 | M3 训练折 fit stats 可用于目标窗；不可对非目标窗重新拟合 | 用训练折 fit 的流/host/service 标准化统计与词表，非目标窗只做 transform；目标窗重建值需与 prepared 逐数组一致 |
| 图结构（host/service 节点、四类有向边、context） | 目标窗已有；非目标窗缺失 | 重建同一图构造；空窗产生空图；图中不引入标签 |
| 记忆键 | 原始 `Source IP` 已验证与 prepared source host 一致 | 每分区/段维护 `host_key→slot`；不能使用局部 `src_idx` |
| 跨段/跨会话排除 | 546 条跨段、153 条 avail 超网格已排除；36 条 canonical 排除中 6 条在目标窗、30 条在非目标窗 | 在非目标窗构建与记忆回放中保持同一 start/avail 同段规则；不要跨段补流 |
| 观测宇宙选择 | 1,820,491 label-free vs 1,820,455 canonical 五类 | 主设计建议 label-free 全部（含 context/out-of-scope/重复副本），因为记忆更新不使用标签；同时给 canonical 五类敏感性。评分仍为 704,192 |

**重要：** 不能把 301 个目标图按 `target_order` 当作连续分钟。若要最小化构建量，也至少要构建 12 个段内“到最后一个目标为止”的全部网格窗；本报告建议构建全部 1,481 窗并保留空窗，便于验证与未来扩展。目标窗重建后必须与 prepared 逐窗核对节点/边/特征；非目标窗的标签不可用于任何筛选、重置或特征。

---

## 2. 最小原型设计（proposed；未实现、未训练）

> 以下是待验证设计，不是模型结果。参数数目为解析估算；G1 结构以 `scripts/p2/models.py::G1Model` 为准。本轮只实现了合成状态语义模块 `temporal/host_memory.py` 与测试，未实现 torch 时序训练入口。

### 2.1 固定 G1 骨干与 32 维 per-source-host GRU 记忆

固定 G1（99 维或 76 维）为骨干；G1 现有定义为：

```text
h_flow_i = ELU(W_f x_i + b_f)                         # [N,32], x_i 为 76 或 99 维
h_graph  = G1 graph encoder (G0 GAT + graph_proj)      # [N,32]
g_i      = W_g h_graph_i (bias-free)                   # 无入边流显式置零
z_i      = LayerNorm(h_flow_i + g_i)
logits_i = W_c z_i + b_c
```

记忆分支（最小原型）：

```text
H_t[h] ∈ R^32,  H_0 = 0,  per stable source host h

read at window t (before any t update):
  m_i = H_{t-1}[src_i]   if h seen and 1 <= t - last_write(h) <= E
        = 0              otherwise (new / expired / invalid)
fusion (same residual style as G1's flow + graph):
  z_i = LayerNorm(h_flow_i + g_i + W_m m_i)
  logits_i = W_c z_i + b_c
  W_m = Linear(32,32, bias=False), proposed zero-init so the memory branch starts as a no-op
after all t logits are produced:
  for each source host h with at least one available flow in window t:
    \bar{h}_t(h) = mean_{i in A_t(h)} h_flow_i      # unlabeled flow representation
    H_t[h] = GRUCell(\bar{h}_t(h), H_{t-1}[h])      # one step per host per window
    last_write[h] = t; gap_log[h] = t - previous_last_write (None if first)
  hosts absent in t: H_t[h] = H_{t-1}[h], last_write unchanged
```

- **融合一致性**：记忆以与 G1 图分支相同的加和残差方式进入，加在 LayerNorm 之前；`W_m` 无偏置、提议零初始化。最小原型不引入门控/拼接，避免把“融合方式”混入记忆效应的首个对照；G3 门控留作后续。无入边流仍保留 `h_flow` 与记忆路径，`g_i=0`。
- **更新表示**：用 `h_flow_i`（ELU 后的 32 维流编码），不是 `z_i`、不是 logits；不用标签、监督掩码、预测、损失或错误。目标窗内所有可用流（含 context/out-of-scope/重复副本，主口径）均可进入均值；同一主机多个流**先取均值再更新一次**。若采用 canonical 五类敏感性，则只排除那 36 条；不按监督掩码筛更新。
- **读取语义**：读发生在该窗任何流/任何更新之前；读到的状态只来自更早窗（`last_write < t`）。同窗写入对同窗不可见（合成模块对 `gap<=0` 直接返回零并计数；训练实现应以“窗内先读后写”调用顺序保证）。
- **状态初值**：每个连续段首窗之前状态全零（`H=0`）；没有预训练的 memory embedding。
- **记录时间间隔**：每主机记录 `last_write`、本次 gap（首现为 None）、过期读/写次数；gap 进入日志用于覆盖率/冷却分析。最小原型**不把 gap 作为 GRU 输入特征**（只记录），避免额外容量/调参；后续可作为门控输入（需单列对照）。

### 2.2 预热、空窗、状态过期

| 情形 | 处理 |
|---|---|
| **预热（warmup）** | 每个段从零状态开始；第一窗只读零、结束写状态；第二窗起可读。没有独立“预热窗数”超参，也没有因冷启动跳过的目标。实际目标前观测窗 min 8、median 55；但新主机在其首现窗仍为冷启动。报告必须分开 cold-start 与 history-present（§4.2）。 |
| **空窗** | 网格时钟照常前进（`seg_index+1`）；不产生任何观测/图节点/主机槽；不更新任何主机；不 reset 段状态。若之后同主机再出现，gap 按含空窗的网格距离计算；`gap>E` 则按过期处理（读零、更新从零重启）。 |
| **状态过期（state expiry）** | 预注册初值 `E=60` 网格窗（1 小时）。`read`：若 `t-last_write > E` 返回零；`update`：若前一状态已过期则从零开始，否则用上一状态。`last_write/gap` 仍记录实际间隔。依据：60 与手工历史 60 分钟、C5 的 gap 口径一致；99.78% 的 OOF 历史 flow 在 60 内；>60 的 host–window 对占 7.57%（稀疏主机）。**E 不按性能调参**；敏感性 15/240 预注册。 |
| **空窗 vs 分区断点** | 空窗只推进时钟；分区断点（会话/fold/连续段/epoch/train→val）清空状态、last_write、gap 元数据；同名主机在新段必须冷启动。 |

### 2.3 截断 BPTT 长度、参数更新节奏、序列顺序

**序列顺序（固定，不可 shuffle）：**

- 每个 fold 的训练/验证分区由 6 个连续段组成；段内按分钟/`target_order` 递增；段顺序按会话日期时间（Tue → Wed → ThuAM → FriPortScan → FriDDoS）固定。**不沿用 M4-A 的随机打乱**；窗口在段内不可打乱（状态因果要求）。
- 训练时只回放训练折的 6 段；验证从零状态回放验证折自己的 6 段；训练→验证切换清空状态。每个训练 epoch 开始也清空全部状态与段起点。

**分块与截断（proposed）：**

- 以段首为起点，把网格切成固定 **16 窗 chunk**（`L=16`）。chunk 起点状态 detach（来自上一 chunk 末尾，带值不带梯度）；每段第一个 chunk 起点为零。
- **每个目标窗做一次优化器步**（保持 M3/M4-B 的 142/159 步每 epoch 节奏）：
  1. 对 chunk 内目标 t（按 `target_order`）：从 chunk 起点 detached 状态出发，按时间重放 `[chunk_start, t]` 的所有网格窗（含非目标窗，含梯度）；在 t 读记忆、融合、算该目标窗监督流的平均 CE；反传；Adam 更新一次；不保留计算图。
  2. 下一个目标仍从同一 chunk 起点的 detached 值重放（使用更新后的参数）。
  3. chunk 内所有目标处理完后，用当前参数无梯度地推进整个 chunk 的状态，得到下一 chunk 的 detached 起点。
- **BPTT 长度**：最多 16 个网格窗（目标在 chunk 内位置 p 时，梯度最多回传到 p 个先前的记忆写；p≤15）。目标在 chunk 首窗（p=0）时，读取的是 detached 状态，`W_m`/G1 分支有梯度，但 GRU 写路径没有来自该目标的梯度；这是截断偏差，需披露。每折有 9 个目标位于 chunk 首窗；有至少一个先前更新进入梯度的目标：训练 fold_b 133/142、训练 fold_a 150/159。
- **优化步数**：每 epoch 142 步（训练 fold_b）或 159 步（训练 fold_a），与 M3/M4-B“每张目标图一步”对齐。**epoch 定义**：遍历训练折 6 段一次；每 epoch 结束时验证（完整回放验证折）；验证指标为 704,192 口径相同的 pooled fixed-5 Macro-F1（本折验证目标窗）。
- **优化器/早停**：沿用 M3：Adam lr=0.005、wd=1e-4、CPU float32、4 threads、种子 42/2027/3407、最多 61 轮、patience 6、改善严格 >0.00001 才更新最佳轮、保留最早最佳轮。损失为目标窗监督流平均 CE（每个目标窗等权；chunk 内不做跨窗加权聚合，因为每目标一步）。**不使用验证标签更新记忆**；验证标签只用于损失/指标/早停。
- **计算量提示**：由于每个目标要从 chunk 起点重放，记忆条件每 epoch 需要约 1,450（训练 fold_b）+1,481（val）=2,931 或 1,594+1,481=3,075 次窗口前向，而静态条件约 142+159=301 次（约 10×）。这是估算，不是实测；未来训练前必须记录峰值内存/耗时并重新评估预算。**本轮没有实测训练成本。**

**为什么不用“每 chunk 一次优化器步”？** 那会把每 epoch 步数压到 14/15，静态对照也必须重训且与 M3/M4-B 脱钩。当前“每目标一步 + chunk 内重放”既保持因果/截断，又保留 M3 的优化节奏；代价是上述约 10× 前向计算与 chunk 首目标的 GRU 梯度偏差。两者都需在下一批预注册时明确。

### 2.4 参数与内存预算

解析参数（G1 的 flow encoder/graph projection/LN/分类头 + GRU；以模型实际 build 为准，训练前需打印核对）：

| 条件 | 流输入 | 手工历史 | 记忆 | 期望参数量 | 增量说明 |
|---|---:|---|---:|---:|---|
| G1-76 no-history | 76 | 无 | 无 | **90,373** | G1 99（91,109）− 23×32 = −736 |
| G1-99 manual history（=G1） | 99 | 23 维 | 无 | **91,109** | G0 86,821 + graph proj 1,024 + LN 64 + flow encoder 3,200 |
| G1-76 + memory | 76 | 无 | 32-d | **97,733** | 90,373 + GRUCell 6,336 + W_m 1,024 |
| G1-99 + memory | 99 | 23 维 | 32-d | **98,469** | 91,109 + 7,360 |
| 99+memory cleared every window | 99 | 23 维 | 32-d，每窗清零 | **98,469** | 与 99+mem 同参数；状态恒零 |
| 76+memory cleared（可选对称） | 76 | 无 | 32-d，每窗清零 | **97,733** | 与 76+mem 同参数；可选 |

- GRUCell(32,32) = 3×32×32×2 + 2×3×32 = 6,336；`W_m` bias-free Linear(32,32)=1,024；合计 7,360。若给 GRU 加 gap 输入（33 维）会再 +96；本设计只记录 gap，不加。
- **状态内存**：每 host 32×float32 = 128 B。整个折的源主机上界：fold_a 7,083 × 128 = 906,624 B（0.91 MB）；fold_b 11,036 × 128 = 1,412,608 B（1.41 MB）。加上主机键、`last_write`、gap/日志与槽位映射，仍 <~2 MB/分区；真正的显存/内存大头是每窗图前向与重放的激活，需在未来训练中实测。
- **优化器状态**：记忆新增参数 7,360 × 4 B × 2 动量 ≈ 59 KB；G1 主干的 Adam 状态按现有规模。CPU float32 即可，不需要 GPU。
- **状态重置实例**：每段状态字典独立；训练/验证各自从零；同一时间只保留当前段状态（或按段并行时各自隔离）。不得跨段共享状态张量。

### 2.5 实现计划与仍未验证的部分

**若下一批获准，建议实现顺序（本轮均未做）：**

1. **全网格数据层**：从原始五 CSV 构建 1,481 窗的 label-free 观测/特征/图；复用 strict v2 的 x76、23 维因果历史、host/service 标准化与图构造；目标窗 301 张逐节点/边/特征核对 prepared（837,374 节点、704,192 监督）；非目标窗 1,179 个观测窗（983,117 观测）补齐；空窗为空图。输出每窗 `(session, window_start, fold, segment_id, seg_index, source_key per flow)`。
2. **`HostGRUMemory`（torch 版）**：与合成模块相同的 read/update/reset/expiry API；每段 `host→slot` 表；`state` 形状 `[H,32]`；`last_write`/gap 记录；所有 reset 事件（session/fold/segment/epoch/train→val）写入 run 日志；每窗更新仅一次/主机，均值在窗末聚合。移植 `tests/p2/test_m4b_temporal.py` 的语义测试到 torch 版（不训练）。
3. **G1+memory 模型**：在 `G1Model` 加 `mem_proj`（bias-free），前向融合公式；`W_m` 零初始化；`memory` 作为显式输入/参数传入，不改变无记忆 G1 路径；核对参数量、G1 分支/记忆分支梯度、无入边流、空图/孤立流；强制 memory 关闭时与 G1 旧权重逐键一致（推理/初始化等价）。
4. **序列训练入口**：独立于 M3/M4-A 的新入口/协议；实现 chunk 重放、目标步、detach、状态日志、验证完整回放；记录每 epoch 实际 target_order、chunk 起止、状态 reset、gap 分布、峰值内存与耗时；先用 99+memory 与 99-static 做小规模 smoke（不当作正式结果），核对 99-static 与 M4-B G1 的等价性后再决定是否复用旧权重。
5. **预注册**：在训练前冻结协议快照、任务矩阵、代码/数据指纹、对照表、冷启动/历史子集指标分母与“未训练/失败”处理；首个训练批次前必须把本文件的 proposed 选择（L=16、E=60、W_m zero-init、固定 16 窗 chunk + 目标级重放、每目标一步）写入协议；不得看完成绩再改。

**仍未实现/未验证：**

- 没有真实 G1+GRU 模型、没有 torch 记忆实现、没有序列训练入口；本文件只是设计。
- 没有非目标窗的完整图/特征构建；无法从当前 prepared 缓存直接开始训练。
- 没有训练/验证指标；`L=16`、`E=60`、零初始化、固定 16 窗 chunk + 目标级重放都是 proposed 设计，未做任何性能或敏感性实验。
- 没有实测训练时间/峰值内存；约 10× 前向估算需要在实现后确认。
- chunk 首目标的 GRU 梯度截断偏差未评估；可能影响记忆分支学习，尤其是稀疏段。
- 记忆只看 source host；destination/service 跨窗记忆未实现；无跨段/跨折迁移；冷启动攻击支持极薄。
- 没有与 G1 的正式配对比较；不能写“记忆有效/无效”。

---

## 3. 防泄漏设计

| 风险/事件 | 规则 | 本轮证据或未来检查 |
|---|---|---|
| **未来观测** | 窗 t 只能读 `last_write < t` 的状态；窗 t 的所有流先读后写；`avail_window > t` 的流不属于 t；不使用未来窗的统计/归一化/图。 | 合成测试 `test_future_windows_do_not_change_current_output`：改动/截断未来窗，当前 read state 与 logits 逐位相同。可用窗口按 §1.1 公式；546 条跨段流排除；153 条 avail 超网格排除。 |
| **当前窗更新被同窗读取** | 读快照在更新前生成；更新在窗末、所有 logits 之后；同窗再次读返回零（`gap<=0` 阻断并计数）。 | `test_read_before_update_and_zero_init`；`test_current...` 由该测试与 `read` 的 `last_write >= t` 阻断共同证明。 |
| **局部编号串主机** | 记忆键为 stable source host（原始 Source IP）；局部 `src_idx` 只用于图 tensor，不入记忆键。 | `test_local_index_renumbering_does_not_cross_hosts`；覆盖验证显示局部 host index 在 97.63% 的重复出现中改变，host_keys 301/301 一致。 |
| **跨折/跨会话/跨段** | 会话、fold、连续段边界全部 reset：清空状态、last_write、gap 元数据；同名主机在新段读零。 | `test_same_host_across_fold_and_segment_cold_starts`；12 段由 fold 内切换产生；不得跨 FriPortScan 折边界或跨会话携带状态。 |
| **训练 epoch / train→val** | 每 epoch 开始 reset；验证从零状态只回放验证折自己的 6 段；验证不读训练状态；每段验证 replay 自己的无标签历史。 | 训练入口在 epoch/分段处调用 reset 并记录日志；合成测试验证段边界；`coverage` 以同段历史定义。 |
| **验证标签/指标** | 验证标签只用于 pooled fixed-5 Macro-F1 早停/检查点选择；不进入记忆更新、不改变特征/图/重置。早停只看验证指标，不按 OOF 重选。 | 更新 API 不接受标签；`test_labels_and_errors_do_not_affect_state`；记忆更新只依赖 `h_flow` 均值/主机键/时钟。 |
| **标签/预测/错误反馈** | 记忆更新不使用 `y`、`supervised`、预测、损失、错误、验证分数；即使预测错也同等更新；目标窗内 context/非监督流也参与更新（无标签筛选）。 | 更新接口仅 `window_index, host_to_reprs`；同测试证明改标签/预测/错误时 state/logits 逐位不变。 |
| **手工 23 维历史** | 99 维条件沿用 strict v2 的 23 维因果历史（只由过去可用窗生成；训练折 fit）；76 维条件完全不用手工历史。 | strict v2 已冻结；本报告只读复用；不在记忆中加入未来/标签。 |
| **空窗 vs 断点** | 空窗推进时钟、不写、不 reset；断点 reset 状态；`gap` 含空窗。 | `test_empty_window_creates_no_fabricated_observations`（空窗不产生主机/更新，且 gap 计 2）；`test_gap_logging_counts_empty_windows`。 |
| **目标图相邻≠自然分钟** | 序列由 1,481 分钟全网格驱动，不能按 301 目标列表拼接；非目标窗（1,179 个）必须回放；跨段/跨折 reset。 | 覆盖率：21,869/28,377 目标前窗次来自非目标窗；12 个段首目标无更早目标；289 相邻目标对中 7 对 gap>1；12 个段首必须 reset。 |
| **状态过期** | gap > 60 的读返回零；更新从零重启；记录实际 gap；不静默沿用过期状态。 | `test_state_expiry_boundary_and_restart_from_zero`：gap=4 可读，gap=5 过期并从零重启。 |
| **目标窗的上下文节点** | 目标图内 133,182 context 节点（含非监督/边界流）与监督流一样可更新记忆；更新不使用其标签/掩码。 | 目标窗 837,374 = 704,192 + 133,182；记忆更新只取 `h_flow`；主口径全部 label-free 观测。 |
| **网格/空窗与分区断点分离** | 空窗仅时间推进；分区断点才丢弃状态；不把两者混为“重置换状态”。 | 合成测试 + 全网格 1 空窗；12 段独立 reset。 |
| **数据构建不回填** | 非目标窗只做 transform（训练折 fit），不重新拟合；统计量不包含验证/未来；图构造不使用标签/预测。 | 未来实现需 preflight：目标窗重建逐数组等于 prepared；验证数值扰动不改变训练输入/拟合值。 |
| **训练/验证/测试边界** | 2 折开发集；无 sealed test；不按 OOF 调阈值；OOF 只作描述；不声称独立泛化。 | 沿用 M3/115 的边界；本交付只做开发集可行性。 |

**必须新增的运行时断言（未来训练前）：** 每窗 `read` 前状态版本号/`last_write < t`；窗内重复 host 更新报错；`reset` 事件 reason 记录；每段/折/epoch 状态清零计数；`target_order`、chunk 边界、实际窗口序列与计划逐窗比对；验证回放不得使用训练 state 的哈希/指针检查；99-static 与 M4-B G1 输入/权重等价性检查。合成测试只覆盖状态语义；不替代这些运行时检查。

---

## 4. 对照矩阵与冷启动/历史分母

### 4.1 对照矩阵（同一 G1 骨干；全部为 proposed，未训练）

| ID | 条件 | 流维度 | 手工 23 维 | 记忆 | 期望参数量 | 观测范围 | 优化器步数 | 旧权重可复用性 |
|---|---|---|---:|---|---:|---|---|---|
| C1 | 76 flow-only no-history | 76 | 无 | 无 | 90,373 | 目标图监督流；无状态 | 1 步/目标；142 或 159 步/epoch | 无 G1-76 旧权重；需新训 |
| C2 | 99 manual history（=G1） | 99 | 23 维 | 无 | 91,109 | 目标图监督流；无状态 | 1 步/目标；142 或 159 | **条件复用**：若预检证明与 M4-B G1 的 target_order/输入/前向逐目标等价，可只读复用 M4-B G1 权重；否则以同一序列管线重训 |
| C3 | 76 + memory | 76 | 无 | 32-d per source host | 97,733 | 目标图 + 1,179 个非目标观测窗（无标签历史）；1,481 窗全回放 | 1 步/目标；142 或 159 | 无旧权重；新训 |
| C4 | 99 + memory | 99 | 23 维 | 32-d per source host | 98,469 | 目标图 + 非目标无标签历史；全回放 | 1 步/目标；142 或 159 | 无记忆旧权重；新训。G1 主干可作为可选 warm-start 敏感性（非主表） |
| C5 | 99 + memory, cleared every window | 99 | 23 维 | 32-d，但每窗状态清零（读恒零） | 98,469 | 同 C4 序列管线；状态不跨窗 | 1 步/目标；142 或 159 | 无；新训。与 C4 同参数，隔离“状态使用” |
| C6（可选对称） | 76 + memory, cleared every window | 76 | 无 | 32-d，每窗清零 | 97,733 | 同 C3；状态恒零 | 1 步/目标；142 或 159 | 无；可选 |

- **同一骨干/同一图**：C1–C6 使用同一 G1 结构（76/99 仅流输入维度不同）、同一图构造、同一标准化、同一 target_order、同一 init 种子、同一损失/早停。无 memory 的条件不执行记忆读取/更新；cleared 条件执行记忆模块但每窗清零，保证参数量相同而状态不跨窗。
- **同一序列流程**：本方案保持“每目标 1 步”与 M3/M4-B 相同；但记忆条件额外回放非目标窗口（观测范围变化），静态对照必须在同一 loader/chunk/target_order 下复核。C1/C2 无状态，非目标窗不改变其梯度；仍需用同一 loader 记录窗口顺序/chunk/reset 日志，并做预检确认其逐目标更新与 M4-B G1（C2）一致。若不能证明等价，C2 也重训。C1 必须新训。
- **不能复用的旧权重**：M3 的 C4/G0 是 G0 架构（86,821），不是 G1（91,109），且输入/服务属性视图不同；不能当作本表 G1 静态对照。M3 的 C0-GAT76 是 G0-76，不是 G1-76；不能当作 C1。M4-A 的 M4A 是 C4×shuffle，G0；不复用。G1a 也不是 G1。记忆变体无任何旧权重；G1-99 仅按 C2 条件复用。
- **旧权重复用结论**：唯一有条件可复用的是 **C2 = M4-B 的 G1-99**（需通过 target_order、逐目标输入、模型前向、优化步/早停等价预检并记录最大概率差/类别翻转）；C1 无旧 G1-76；C3–C6 全部新训。G1 主干可用于 C4 的 warm-start 敏感性，但主比较建议从相同 init 起步；若 warm-start，必须单列并说明与 C2 的预算不对称，不能作为主表配对差值。
- **训练次数提示（不是本轮执行）**：5 个主条件 × 2 折 × 3 种子 = 30 次；若 C2 复用则 24 次新训；若加 C6 增加 6 次新训。是否进入下一批、预算与时间需由 lead/用户据 118 决定；本轮 0 次训练。

### 4.2 冷启动 vs history-present 的精确分母与报告口径

**OOF 监督流按 fold×class 的冷/热拆分（来自 `temporal/oof_cold_start_by_class.csv`）：**

| fold | class | OOF 支持 | history-present | cold-start | cold 占比 |
|---|---|---:|---:|---:|---:|
| fold_a | Normal | 181,904 | 173,538 | 8,366 | 4.60% |
| fold_a | Scan | 25,099 | 25,099 | 0 | 0.00% |
| fold_a | DoS/DDoS | 11,286 | 11,286 | 0 | 0.00% |
| fold_a | BruteForce | 7,936 | 7,936 | 0 | 0.00% |
| fold_a | WebAttack | 1,474 | 1,474 | 0 | 0.00% |
| fold_b | Normal | 165,794 | 159,590 | 6,204 | 3.74% |
| fold_b | Scan | 11,170 | 11,100 | 70 | 0.63% |
| fold_b | DoS/DDoS | 292,989 | 290,999 | 1,990 | 0.68% |
| fold_b | BruteForce | 5,897 | 5,897 | 0 | 0.00% |
| fold_b | WebAttack | 643 | 643 | 0 | 0.00% |
| **ALL** | **Normal** | **347,698** | **333,128** | **14,570** | **4.19%** |
| **ALL** | **Scan** | **36,269** | **36,199** | **70** | **0.19%** |
| **ALL** | **DoS/DDoS** | **304,275** | **302,285** | **1,990** | **0.65%** |
| **ALL** | **BruteForce** | **13,833** | **13,833** | **0** | **0.00%** |
| **ALL** | **WebAttack** | **2,117** | **2,117** | **0** | **0.00%** |
| **ALL** | **ALL** | **704,192** | **687,562** | **16,630** | **2.36%** |

- **主指标**：仍为 704,192 OOF 的 pooled fixed-5 Macro-F1（与 M3/M4-B 同口径），按折、按种子、按 fold 报告；不要用两折合并的成绩重新选检查点。主表不替换 M3 排名，不声称独立验证。
- **必须单列 two splits（按源主机是否有同段更早出现）**：
  - history-present：687,562 流（97.64%）；两个折五类均有支持，可算固定五类 Macro-F1 及逐类 recall/precision/F1，与总体同口径报告。
  - cold-start：16,630 流（2.36%）；fold_a 只有 Normal 有支持，fold_b Normal/DoS/Scan 有支持；**固定五类 Macro-F1 在 cold-start 上无定义**。报告时：cold-start 逐类支持/召回、在“有支持类”上的 macro 诊断值（并标明类集合），不得与五类主表混比；fold_a 的 cold-start 攻击类记 NA，不记 0。
  - 另按 fold×class 报告支持数；`BruteForce`/`WebAttack` 的 cold-start 支持为 0，因此不能对“冷启动攻击检测”作任何结论。冷启动流 87.61% 为 Normal；任何 cold-start 指标变化主要由 Normal 驱动。
  - 还建议按 `gap` 分桶（1、2–5、6–15、16–60、>60）报告 history-present 子集，以便观察过期阈值影响；>60 的 OOF 历史流仅 1,510 条，任何按该桶的结论都要给分母并标为探索性。
- **必须报告 guard 类与正常误判**：沿用 M3/115/116 口径（DoS/DDoS、BruteForce recall；Normal→攻击率；整类零召回），并分别对 overall、history-present、cold-start（有支持类）报告。不能用 pooled OOF 掩盖折级零召回（113 已示）。
- **配对比较**：同折、同种子配对；报告三种子均值、标准差、最差种子、逐折与逐类；预注册主比较（建议 C4−C2、C4−C5、C3−C1，以及 C4−C3 检查手工历史与记忆的交互）与方向一致性；任何子集指标冲突时保留负结果。统计推断仅作开发集描述，不宣称独立泛化。

### 4.3 旧权重与观察范围/优化步骤变化

- 本方案保持 M3/M4-B 的 **每目标 1 步、target_order 固定、早停/预算不变**；因此 C2（99 静态）在逐目标前向/反向等价的前提下可复用 M4-B G1 权重。复用前必须：
  1. 用重建的全网格序列 loader 在 301 个目标窗上逐窗核对 `flow_x`（99 维）、边、上下文节点、监督掩码、target_order 与 prepared/M4-B 逐数组一致；
  2. 加载 M4-B G1 权重，对每个目标窗逐流比较 logits/概率（容差按预注册，如 max abs ≤1e-5；类别翻转数记录）；
  3. 确认验证顺序/早停计算一致（target_order；pooled fixed-5 Macro-F1；每 epoch 一次验证）；
  4. 若任一不等价，C2 在序列管线下重训，不得把旧 G1 结果混入主表。
- 若观察范围变化（C3–C6 额外使用 1,179 个非目标观测窗的无标签历史），静态对照 C1/C2 必须仍在同一序列 loader、同一目标顺序、同一 chunk/reset 日志下复核；它们的梯度不受非目标窗影响，但**数据视图、顺序与统计口径必须一致**。不改变静态对照的训练预算/优化器定义；若实现中发现步数/观察范围不同，先停训并重报，不得事后调平。
- **不能复用**：M3 C4/G0（G0 86,821）、M4-A M4A（G0/C4 组合）、C0-GAT76（G0-76）、G1a（G1a 87,909，无 flow 残差）。这些只能作为外部参照/初始化检查，不作为本表静态对照。
- **G1 主干 warm-start**：C4（99+mem）可选加载 C2/G1 权重作为 G1 主干初始化，但主比较建议全部从相同种子/init 训练；若用 warm-start，必须把 C2 与 C4 的初始化/预算不对称单列，并增加“同 init 从零训练”的敏感性，不能只报 warm-start 提升。

---

## 5. 本轮可执行的合成状态语义测试

**实现文件：** [`temporal/host_memory.py`](temporal/host_memory.py)（纯 numpy；32 维 per-host GRU-like cell，固定随机权重；无训练、无 G1/GAT、无 torch）。**测试：** [`tests/p2/test_m4b_temporal.py`](../../../tests/p2/test_m4b_temporal.py)（unittest，可执行）。模块的 `update_window` 只接受 `host→representation`，不接受标签/预测/错误；`read` 对 `last_write >= window_index` 返回零并计数，保证同窗写不可读。合成 `SyntheticScorer` 仅用于观察 state 对输出的影响，不是模型结果。

**实际命令与结果：**

```bash
# from project root
.venv/bin/python -B tests/p2/test_m4b_temporal.py -v
# Ran 10 tests in 0.032s — OK — exit 0
```

输出保存在 [`temporal/test_output.txt`](temporal/test_output.txt)；退出码 [`temporal/test_exit_code.txt`](temporal/test_exit_code.txt)（`EXIT=0`）。

| # | 测试 | 证明的状态语义（对应 117 §6.2.5） |
|---|---|---|
| 1 | `test_read_before_update_and_zero_init` | 零初始化；窗内先读后写；同窗更新不可被同窗读；每主机一次更新用均值 |
| 2 | `test_future_windows_do_not_change_current_output` | 改动/截断未来窗不改变当前目标窗 read state/logits |
| 3 | `test_local_index_renumbering_does_not_cross_hosts` | 局部节点编号交换不串主机；记忆按 stable host key |
| 4 | `test_same_host_across_fold_and_segment_cold_starts` | 同名主机跨 fold、跨连续段必须冷启动；显式 reset 清空状态 |
| 5 | `test_empty_window_creates_no_fabricated_observations` | 空窗不产生观测/主机/更新；时钟推进；gap 计空窗；短过期后读零 |
| 6 | `test_offline_sequential_replay_equals_per_window_execution` | 离线按序回放 == 逐窗执行（含空窗、段 reset） |
| 7 | `test_state_expiry_boundary_and_restart_from_zero` | gap=expiry 可读；gap>expiry 读零；更新从零重启 |
| 8 | `test_one_update_per_host_using_mean_and_order_invariance` | 主机均值；窗内 flow 顺序不变；同窗二次更新被拒；倒序更新被拒 |
| 9 | `test_labels_and_errors_do_not_affect_state` | 标签/预测/错误变化不影响 state/logits |
| 10 | `test_gap_logging_counts_empty_windows` | gap 记录按网格窗计，含空窗；首现 gap 为 None |

**边界：** 测试只证明 `host_memory.py` 的状态语义符合设计；不证明 GRU/G1 的学习收益、不证明真实数据上的性能、不替代 future 训练 preflight。`GruCell` 是固定权重的前向单元，不是训练过的 GRU；合成序列由测试构造。通过数 10/10 不构成任何模型结论。

---

## 6. 完成度、限制与“尚未训练”状态

### 6.1 完成 vs 提议 vs 未做

| 项目 | 状态 | 证据 |
|---|---|---|
| 全网格/分段/覆盖率可行性 | **已完成** | `temporal_coverage.csv`（29 行）；`coverage_summary.json`；48/48 checks |
| 稳定 source-host 键验证与局部编号不稳定性 | **已完成** | 301/301 host 集一致；16,495/16,896（97.63%）局部 index 改变；checks |
| 上游数据缺口与需补数据清单 | **已完成（分析）** | §1.4；1,179 非目标窗/983,117 观测；21,869/28,377 窗次来自非目标 |
| 最小状态读写/重置语义（合成） | **已完成（合成）** | `host_memory.py` + 10/10 测试；exit 0 |
| 原型设计（G1+GRU、融合、BPTT、预算） | **proposed（未实现、未训练）** | §2；无 torch 实现/无权重/无性能 |
| 1,179 非目标窗的完整图/特征构建 | **未做** | 仅给出上游要求；不能从 prepared 缓存直接训练 |
| 时序正式训练/验证/早停/对照 | **未做（0 次训练）** | 无记忆权重、无时序预测、无指标 |
| 独立复核/118 报告 | **未做（按任务边界）** | 未写 `docs/118`；本工作流不改动复核材料 |
| M3/M4-A/冻结文件/其他 agent 文件 | **未修改** | 只读；仅新增本工作流文件 |

### 6.2 限制与禁止宣称

1. **可行性不是收益。** 覆盖率只说明“有历史可用/有多少”；不说明记忆能提升 Macro-F1 或降低漏检。本轮无性能结果。
2. **时间假设是模拟的。** 没有 CICIDS2017 PCAP；分钟起点可用性、小时级时钟消歧均为 schedule-supported；不能作真实秒级延迟/在线实时声明。
3. **冷启动攻击支持不足。** 冷启动流 2.36%，其中 87.61% 为 Normal；fold_a 冷启动攻击类支持为 0；BF/WebAttack 冷启动支持为 0。不能宣称“冷启动攻击检测”改善，不能计算无支持的固定五类 cold-start Macro-F1。
4. **宿主范围有限。** 记忆只按 source host；destination host、service、边级跨窗记忆未实现。不能外推到目的/服务行为。
5. **跨段/跨折不迁移。** 设计在每个会话/fold/连续段清空；同名主机在新段冷启动。不能声称跨场景/跨服务泛化。
6. **两折开发集共享会话/主机/服务。** 不是独立验证；不能声称独立泛化/线上可用；无 sealed test。
7. **准备缓存只有目标图。** 不能把目标图相邻当自然分钟；必须补 1,179 非目标窗；本报告未构建它们。目标窗 host/节点一致已验证，但非目标窗重建后还需再次等价检查。
8. **超参未调。** E=60、L=16、chunk 起点、W_m 零初始化、chunk-start-anchored 重放均为 proposed；未做敏感性/性能实验；chunk 首目标 GRU 梯度截断、约 10× 前向估算未实测。
9. **合成测试边界。** 只证明状态语义；不计模型收益；固定权重/合成序列不代表真实分布。
10. **弱标签/口径。** CICIDS2017 为流级弱标签；标签不进入记忆更新；评分仍按 M3/115 固定五类、监督掩码和 OOF 分母；不得按 OOF 重选、不得改阈值/排名。

### 6.3 “尚未训练”状态（必须显式保留）

> **本轮没有训练任何时序模型。** 没有 G1+GRU 权重、没有 memory 权重、没有时序 run、没有时序 OOF/验证指标、没有性能结论。`GruCell` 为固定权重前向单元；`host_memory.py` 是合成状态语义实现；`tests/p2/test_m4b_temporal.py` 只验证状态语义。`temporal_plan.md` 中的记忆/参数/BPTT/对照均为 proposed 设计。任何后续引用必须写成“计划/待验证”，不得写成“已实现模型收益”。

---

## 7. 复现与产物索引

**实际运行（project root）：**

```bash
.venv/bin/python -B results/p2/m4b_20261230_1930/temporal/temporal_coverage.py
# exit 0; checks_pass=48/48; elapsed_s=10.5
# stdout: temporal/coverage_stdout.txt; exit: temporal/coverage_exit_code.txt

.venv/bin/python -B tests/p2/test_m4b_temporal.py -v
# exit 0; Ran 10 tests in 0.032s; OK
# stdout: temporal/test_output.txt; exit: temporal/test_exit_code.txt
```

**本工作流新增文件（均只读依赖冻结材料）：**

- [`temporal_plan.md`](temporal_plan.md)（本文件，run-dir 顶层）
- [`temporal_coverage.csv`](temporal_coverage.csv)（29 行 × 66 列）
- [`temporal/temporal_coverage.py`](temporal/temporal_coverage.py)
- [`temporal/host_memory.py`](temporal/host_memory.py)
- [`temporal/coverage_summary.json`](temporal/coverage_summary.json)、[`temporal/coverage_checks.json`](temporal/coverage_checks.json)
- [`temporal/oof_cold_start_by_class.csv`](temporal/oof_cold_start_by_class.csv)、[`temporal/target_window_history.csv`](temporal/target_window_history.csv)、[`temporal/segment_context_windows.csv`](temporal/segment_context_windows.csv)
- [`temporal/coverage_stdout.txt`](temporal/coverage_stdout.txt)、[`temporal/coverage_exit_code.txt`](temporal/coverage_exit_code.txt)
- [`temporal/test_output.txt`](temporal/test_output.txt)、[`temporal/test_exit_code.txt`](temporal/test_exit_code.txt)、[`temporal/test_summary.json`](temporal/test_summary.json)、[`temporal/commands.json`](temporal/commands.json)
- [`temporal/readme.md`](temporal/readme.md)
- [`../../../tests/p2/test_m4b_temporal.py`](../../../tests/p2/test_m4b_temporal.py)

**冻结/只读引用（未修改）：** `configs/p2/m3_folds.csv`、`results/p2/m3_20261230_1400/prepared/`、`results/p2/m2_strict_v2_foldcache_20261230_1326/`、`results/p2/raw_labels_20261230_1058/`、`scripts/p2/models.py` 等。完整输入哈希见 `temporal/coverage_summary.json` 的 `input_sha256`（含五份原始 CSV、折表、OOF manifest、准备清单、raw_labels 审计文件与 `temporal_coverage.py`）。

**下一步建议（仅一个组合，供 118 决定；本文件不执行）：** 若获准下一批，优先做 `G1-99 manual history`（可条件复用）→ `G1-99+memory`（同一 target_order、同一每目标一步、L=16、E=60、W_m zero-init）+ `G1-99+memory cleared` 三者配对，先 2 折 × 1 种子（种子 42）做 smoke 并核对状态/内存/耗时，再补 2027/3407；同时把 76 静态/76+memory 留作后续。原因是先隔离“状态使用”的净效应，再评估无手工历史时的替代价值；预计新增训练次数与时间需在实现后按实测重新估算。这只是下一步建议，不是本轮结果。
