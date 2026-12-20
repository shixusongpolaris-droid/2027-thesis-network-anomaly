# CICIDS2017 GeneratedLabelledFlows 审计

审计对象：`D:\毕设材料\GeneratedLabelledFlows\TrafficLabelling\*.csv`  
审计时间：2026-11-12  
用途：判断这份带 IP/时间戳的 CICIDS2017 能否支撑“时序异构图 + 网络流量异常检测/攻击类型识别”

---

## 0. 结论

1. **这份数据可以建图。** 85 列，含 `Flow ID`、`Source IP`、`Source Port`、`Destination IP`、`Destination Port`、`Protocol`、`Timestamp`，不是之前那份只有 79 列流特征的 `MachineLearningCSV`。
2. **有效流量 2,830,743 条，覆盖 2017-07-03 至 2017-07-07 五个工作日。**
3. **主机规模足够做图实验。** 全量源 IP 17,005 个、目的 IP 19,112 个、并集 19,129 个；单日源/目的主机约 2,000–10,000 个。
4. **标签空间与之前设计一致。** BENIGN、DDoS、PortScan、DoS 四小类、FTP/SSH-Patator、Bot、WebAttack 三小类、Infiltration、Heartbleed 都在。
5. **可以支撑的方案 B。** 图主实验放回 CICIDS2017；UNSW-NB15 做跨数据集/补充；NSL-KDD 做旧数据 baseline。
6. **但有四个数据坑必须先处理：** WebAttacks 文件含 288,602 行空行；`Flow ID` 不是唯一行号；时间戳只到分钟；WebAttack 标签里的连接符是 `\x96`（en dash），不是普通短横线。

---

## 1. 文件与体量

| 文件 | 大小 | 原始行数 | 有效行数 | 说明 |
|---|---:|---:|---:|---|
| Friday-Afternoon-DDos | 91.6 MB | 225,745 | 225,745 | DDoS + BENIGN |
| Friday-Afternoon-PortScan | 97.2 MB | 286,467 | 286,467 | PortScan + BENIGN |
| Friday-Morning | 71.9 MB | 191,033 | 191,033 | Bot + BENIGN |
| Monday-WorkingHours | 256.2 MB | 529,918 | 529,918 | 全 BENIGN |
| Thursday-Afternoon-Infiltration | 103.7 MB | 288,602 | 288,602 | Infiltration 36 条 |
| Thursday-Morning-WebAttacks | 87.8 MB | 458,968 | 170,366 | 含 288,602 行空行 |
| Tuesday-WorkingHours | 166.6 MB | 445,909 | 445,909 | FTP/SSH-Patator |
| Wednesday-workingHours | 272.4 MB | 692,703 | 692,703 | DoS 四小类 + Heartbleed |
| **合计** | **约 1.15 GB** | **3,119,345** | **2,830,743** | 空行剔除后与 MachineLearningCSV 行数一致 |

- 压缩包：原下载路径为 `D:\Edge Download\GeneratedLabelledFlows.zip`（283,876,488 字节，约 270.7 MB）；如已移动，以实际位置为准。
- 解压目录（当前）：`D:\毕设材料\GeneratedLabelledFlows\TrafficLabelling\`。

### 1.1 WebAttacks 的空行问题

WebAttacks 原始 458,968 行，其中 **288,602 行是空行**（Label、Flow ID、Timestamp 全空），占 62.88%。  
剔除 `Label` 或 `Flow ID` 为空的行后为 170,366 行，与 MachineLearningCSV 的 WebAttacks 行数完全一致。  
**建模前必须 `dropna(subset=["Flow ID","Label"])`，否则空行会被当成一个巨大的“未知类”。**

---

## 2. 字段与图所需信息

### 2.1 关键字段

| 字段 | 示例 | 用途 |
|---|---|---|
| `Flow ID` | `192.168.10.3-192.168.10.50-389-33898-6` | 五元组字符串；**不保证唯一**，不能当行号 |
| `Source IP` | `192.168.10.50` | 源主机节点 |
| `Source Port` | `33898` | 源端口（部分为 0） |
| `Destination IP` | `192.168.10.3` | 目的主机节点 |
| `Destination Port` | `389` | 服务节点（端口 + 协议） |
| `Protocol` | `6` / `17` / `0` | 6=TCP，17=UDP，0 需确认（不要直接当 ICMP） |
| `Timestamp` | `6/7/2017 8:59` | **只到分钟**，不能做秒级时序 |
| `Label` | `BENIGN` / `DDoS` / `DoS Hulk` / `Web Attack \x96 XSS` | 流级标签 |

其余 78 列是 CICFlowMeter 统计特征（包长、IAT、flag、子流等），可作为 flow 节点特征。

### 2.2 主机规模

| 统计 | 数值 |
|---|---:|
| 全量源 IP 唯一数 | 17,005 |
| 全量目的 IP 唯一数 | 19,112 |
| 源/目的并集 | 19,129 |
| 单日源 IP 最大 | 8,239（Monday） |
| 单日目的 IP 最大 | 9,698（Monday） |

- IP 以 `192.168.10.x` 实验床地址为主，也含 `8.x`、`65.55.x`、`129.6.x` 等公网地址；论文中应写“CICIDS2017 实验床”，不要写“真实 ISP 网络”。
- 19k 主机、283 万 flow 的整图偏大；按 **1 分钟或 5 分钟窗口**切子图。按 5 分钟平均约 2,000 flow/窗，单窗约 2k flow 节点 + 数百 host/service 节点、6k 条边，PyG 可以跑。

### 2.3 时间范围

- 最小：`2017-07-03 01:00:01`
- 最大：`2017-07-07 12:59:00`
- 覆盖 5 天；时间戳只有分钟精度，适合“按天/小时/5 分钟窗口”的时序图，不适合秒级序列模型。
- 时区未在 CSV 中标注；按天划分不受影响，写论文时说明“使用数据原始时间戳，按天切分”。

---

## 3. 标签分布

### 3.1 原始细标签

| 标签 | 数量 | 占比 |
|---|---:|---:|
| BENIGN | 2,273,097 | 80.30% |
| DoS Hulk | 231,073 | 8.16% |
| PortScan | 158,930 | 5.61% |
| DDoS | 128,027 | 4.52% |
| DoS GoldenEye | 10,293 | 0.36% |
| FTP-Patator | 7,938 | 0.28% |
| SSH-Patator | 5,897 | 0.21% |
| DoS slowloris | 5,796 | 0.20% |
| DoS Slowhttptest | 5,499 | 0.19% |
| Bot | 1,966 | 0.07% |
| Web Attack – Brute Force | 1,507 | 0.05% |
| Web Attack – XSS | 652 | 0.02% |
| Infiltration | 36 | 0.001% |
| Web Attack – Sql Injection | 21 | 0.0007% |
| Heartbleed | 11 | 0.0004% |

### 3.2 映射到论文的 6 类攻击 + Normal

| 论文类别 | 由哪些原始标签合并 |
|---|---|
| Normal | BENIGN |
| Scan | PortScan |
| DoS | DoS Hulk、DoS GoldenEye、DoS slowloris、DoS Slowhttptest |
| DDoS | DDoS |
| BruteForce | FTP-Patator、SSH-Patator |
| WebAttack | Web Attack – Brute Force、XSS、Sql Injection |
| Botnet | Bot |
| Other / 案例 | Infiltration、Heartbleed（样本太少，不单独训练） |

- 合并后仍是长尾：WebAttack 2,180、Botnet 1,966、Other 47。
- 二分类：Normal 2,273,097 vs Attack 557,646（约 19.7% 攻击）。
- 多分类建议用 **层次分类**：先 Normal/Attack，再 6 类；稀有类用 class weight / focal loss，报告每类 Recall 与混淆矩阵。

---

## 4. 数据质量

| 项目 | 结果 | 处理 |
|---|---:|---|
| 空行（WebAttacks） | 288,602 | 建模前删除 |
| 完全重复行（清洗后） | 约 203 行（0.007%） | 去重；影响很小 |
| 空值（清洗后） | 1,358 个 | 数值列中位数/0 填充，类别列单独处理 |
| `Flow ID` 唯一性 | 远低于行数（如 DDoS 225,745 行只有 86,421 个唯一值） | 不把 `Flow ID` 当唯一键；用行号 + 时间 + 五元组 |
| WebAttack 标签连接符 | `\x96`（en dash） | 统一替换为 `-` 再映射 |
| `Protocol` | 6/17/0 | 6=TCP，17=UDP，0 需查 CICFlowMeter 定义后再映射 |
| 时间戳精度 | 分钟 | 按 1/5 分钟窗口切图，不做秒级模型 |

> 与之前的 `MachineLearningCSV` 相比，这份 CSV 的重复行少得多（203 vs 256,479），更适合做严格实验；之前的高重复主要来自 parquet 转换/合并，不应直接沿用“9% 重复”的结论。

---

## 5. 对“时序异构图”的具体落地

### 5.1 图结构

- **节点类型**：
  - `flow`：每条有效 flow 一个节点，标签 = 攻击类型；特征 = 78 维流统计。
  - `host`：源/目的 IP；特征 = 该主机在窗口内的流量统计（度、字节数、端口数、攻击历史等）。
  - `service`：`Destination Port + Protocol`；特征 = 端口号、协议、常见服务标记。
  - 可选 `window`：时间窗节点，用于跨窗口时序。
- **边类型**：
  - `flow -> src_host`
  - `flow -> dst_host`
  - `flow -> service`
  - `host -> host`（同窗共现，可选）
  - `flow -> next_window` / `window -> window`（时序边，可选）
- **标签落点**：flow 节点；host 节点不直接分类，避免“flow 标签硬转 host 标签”的伪标签问题。
- **时序**：按 1/5 分钟切窗，窗口内建异构图；窗口间用 GRU/Transformer 或时间边传递。

### 5.2 为什么这样能讲“图”的价值

- PortScan：一个源主机在短窗口内连大量目的主机/端口 → 源主机节点度、服务节点扇出显著。
- DDoS：大量源主机连同一目的 IP/端口 → 目的主机/服务节点扇入显著。
- Bot/C2：同一主机与固定远端的长连接、周期性连接 → 时序边和 host 节点统计。
- 这些结构在“每条 flow 独立”的表格模型里看不到，是图模型的理论卖点。

### 5.3 规模与可行性

- 全量 2.83M flow，整图不要一次性送入 PyG；按窗口采样。
- 5 分钟窗平均约 2,000 flow/窗；单窗节点约 2k–4k、边约 6k–12k，单卡/CPU 都能跑。
- 训练集/验证集/测试集按时间切分，但 **不能简单按“前三天训练、后两天测试”**：Bot 只在周五上午，DDoS/PortScan 在周五下午，WebAttack 在周四上午，前三天训练会缺类。建议先按时间切，再检查训练集类覆盖；缺失类用“时间分层采样”从对应攻击时段取一部分进训练，测试集保持时间上更晚的窗口。
- 跨数据集：CICIDS 训练 → UNSW 测试（只做 Normal/Attack 或粗类映射），验证域偏移。

---

## 6. 与 UNSW / NSL 的分工

| 用途 | CICIDS2017 GeneratedLabelledFlows | UNSW-NB15 | NSL-KDD |
|---|---|---|---|
| 图主实验 | ✅ 19k 主机、2.83M flow、6 类 | ✅ 但只有 49 主机、9 类 | ❌ 无 IP |
| 时序图 | ✅ 5 天、分钟级 | ✅ stime/ltime | ❌ |
| 攻击类型 | ✅ 6 类 + 稀有类 | ⚠️ 9 类，标签空间不同 | ❌ |
| 跨数据集 | ✅ 可作源域 | ✅ 可作目标域 | ⚠️ 只做二分类 |
| 推荐角色 | **图主实验 + 主结果** | **跨数据集/补充** | **旧数据 baseline** |

---

## 7. 下一步

1. 清洗：删 WebAttacks 空行、统一标签连接符、去重、处理 1,358 个空值。
2. 先做 **07-03 一天** 的 5 分钟窗口图，跑通 `flow-host-service` 异构图 + GraphSAGE/GAT + XGBoost 基线；确认 PyG 内存与单窗规模。
3. 再扩到 5 天，做二分类 → 6 类 → 消融（同构/异构、静态/时序、有/无 host 节点）→ 跨数据集。
4. 论文数据章节明确写：使用 `GeneratedLabelledFlows`（85 列，含 IP/Timestamp），不是 `MachineLearningCSV`；空行与去重处理写清楚。

---

## 8. 一句话

**这份 CICIDS2017 能支撑“时序异构图”主实验：19,129 个主机、2,830,743 条有效 flow、5 天、6 类攻击标签；先删 288,602 行空行、统一标签、按时间窗口建图即可。**
