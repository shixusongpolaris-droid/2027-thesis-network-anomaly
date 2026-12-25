# 外部数据集候选：Improved CSE-CIC-IDS2018

日期：2026-12-25

> 后续：已用该数据集训练 Botnet+Normal 模型（docs/26）。GAT 指标接近满分，但审计发现 100% Botnet 使用目的端口 8080/TCP、BENIGN 仅 48 条使用该端口；单端口规则即可几乎完美分类。因此该数据集不适合作为主模型/异构图优势证据。

## 1. 结论

目前找到的最匹配候选是 **Improved CSE-CIC-IDS2018**（Liu et al., IEEE CNS 2022）：

- 由原始 PCAP 用修正版 CICFlowMeter 重抽 flow，并修正了原版 CICIDS2018 的标签错误；
- **保留 `Src IP`、`Dst IP`、`Src Port`、`Dst Port`、`Protocol`、`Timestamp` 和 `Label`**，可构造 flow–host–service 异构图；
- 有大量 **Botnet Ares**（10 个内部源 IP → 同一个外网 C2:8080）和 BENIGN，也有 DoS/DDoS/BruteForce/Web/Infiltration；
- 比 CICIDS2017 的 1,966 条 Botnet 丰富得多；也比无 IP 的 `bencorn/CICIDS2018` 处理后 CSV 更适合本课题。

来源：

- 说明页：<https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html>
- 下载：<https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CSECICIDS2018_improved.zip>
- 论文：L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, “Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018”, IEEE CNS 2022, doi:10.1109/CNS56114.2022.9947235

## 2. 已核对的内容

从项目作者发布的 300,001 行样本（`ids_sample.parquet`，54 MB）确认了 schema：

- **91 列**：`Flow ID`、`Src IP`、`Src Port`、`Dst IP`、`Dst Port`、`Protocol`、`Timestamp`、`Label`、`Attempted Category`、`id` 等；
- 数值特征 **81 个**（与 CICIDS2017 的 76 维高度重合，但列名不同，另有 5 个额外列，见 §4）；
- 时间、标签、IP 都存在，格式为 `2018-03-02 18:58:42.051908`。

样本中的 Botnet：

| 项目 | 值 |
|---|---:|
| 样本行数 | 300,001 |
| `Botnet Ares` | 680 条 |
| 唯一源 IP | **10 个**（172.31.69.6/8/10/12/14/17/23/26/29/30） |
| 唯一目的 IP | **1 个**（18.219.211.138） |
| 目的端口 | 全部为 **8080** |
| 时间跨度 | 2018-03-02 14:21:39 – 19:53:39（样本中 254 个分钟） |
| BENIGN | 281,842 条 |

这正好是一个“多个内部受害主机 → 同一个外部 C2”的多源 Botnet 图形；比 CICIDS2017 的 Botnet（只有 1 条外网 C2，受害者少、流量仅 1,966 条）更适合检验异构图。

完整包：**`CSECICIDS2018_improved.zip` = 10,426,851,729 bytes**，已下载并解压为 10 个每日 CSV，约 36 GB。
样本只有 300k（约 0.5%），其中没有“单分钟 Botnet ≥20”的窗口，因此**需要完整包**才能按原窗口规则选混合窗口。

### 2.1 完整包核对（2026-12-25，已完成）

- 10 个每日 CSV，合计 **63,195,145 行**、25 个原始标签字符串（`BENIGN`、`Botnet Ares`、`Botnet Ares - Attempted`、DoS/DDoS、BruteForce、WebAttack、Infiltration 各组件等）；
- 每行 91 列，全部包含 `Src IP`/`Dst IP`/`Src Port`/`Dst Port`/`Protocol`/`Timestamp`/`Label`；
- **`Friday-02-03-2018.csv` 是纯 Botnet+Normal 日**：BENIGN 6,168,188 条、Botnet Ares 142,921 条、Botnet Ares - Attempted 262 条（当日无其他攻击标签）；
- 完整包核对了 IP 结构：Botnet Ares（含 Attempted）143,183 条全部只有 **10 个内部源 IP → 18.219.211.138:8080** 一个外网目的；
- Botnet Ares 活跃分钟 2018-03-02 14:13–19:54，共 342 个分钟；单分钟 Botnet 数最大 1,241，中位数 268；
- 按原窗口规则（BENIGN≥20、Botnet≥20、总 flow≤15,000）可选出 **317 个 Botnet/Normal 混合窗口**：
  - 总 flow **3,726,150**，其中 BENIGN 3,600,077、Botnet 126,073；
  - 窗口时间 14:14–19:54。
- `Friday-02-03` 的窗口数/流量远超 CICIDS2017（原六类 test 只有 4 个 Botnet 窗口/238 条）。
- 注：个别文件包含跨午夜/长流（如 `Friday-23` 有少量早先日期的长 flow），导致 565 个分钟在两个文件中出现少量记录；这属于长 flow，不是简单重复；Botnet 日窗口不受影响。

扫描结果：

- `results/cicids2018_improved_day_label_summary.csv`
- `results/cicids2018_improved_minute_label_counts.csv`
- `results/cicids2018_improved_botnet_windows.csv`

## 3. 其他候选的结论

| 候选 | 结论 |
|---|---|
| `bencorn/CICIDS2018` / `AhmedMahmoud165/CIC-IDS-2018` 的 TrafficForML CSV | **无 IP**（80 列），不能构图 |
| `iraklislf/cic-ids-2018-dataset` 的 per-attack parquet | Botnet.parquet 78 列，**无 IP、无时间**，不能构图 |
| 原始 CICIDS2018 CSV | 部分源/处理版本无 IP；原始 PCAP 每天 40 GB+，且原 label 有大量错误 |
| CICIDS2017 | 有 IP，但 Botnet 仅 1,966 条，窗口太少 |
| CIC-DDoS2019 | 有 IP，但只有 DDoS 类，无 Botnet |
| CTU-13 / Bot-IoT / IoT-23 | 有 Botnet/PCAP，但 NetFlow/特征体系和当前 76 维 CICFlowMeter 不同；要重新抽 flow，成本高 |

## 4. 特征兼容性

2018-improved 有 81 个数值特征，2017 有 76 个。已程序化核对：**76/76 全部可映射**，完整映射见
`results/cicids2018_improved_feature_mapping.csv`。主要改名如下：

- 大多数列只是改名，例如：
  - `Total Fwd Packets ↔ Total Fwd Packet`
  - `Total Backward Packets ↔ Total Bwd packets`
  - `Total Length of Fwd Packets ↔ Total Length of Fwd Packet`
  - `Min Packet Length ↔ Packet Length Min`
  - `Avg Fwd Segment Size ↔ Fwd Segment Size Avg`
  - `Fwd Avg Bytes/Bulk ↔ Fwd Bytes/Bulk Avg`
  - `Init_Win_bytes_forward ↔ FWD Init Win Bytes`
  - `act_data_pkt_fwd ↔ Fwd Act Data Pkts`
  - `min_seg_size_forward ↔ Fwd Seg Size Min`
- 2018-improved 额外有：`Fwd RST Flags`、`Bwd RST Flags`、`ICMP Code`、`ICMP Type`、`Total TCP Flow Time`；
- 2017 的 `CWE Flag Count` 很可能对应 2018 的 `CWR Flag Count`（改名/拼写），需要和 CICFlowMeter 版本核对；
- 需要决定是用 **共同 76 维**重新训练，还是用 81 维扩展并调整模型输入。

**不能直接把 2017 上训练的 GAT 套到 2018 上**：特征名称/取值范围/标签分布都需对齐；建议用 2018-improved 做：

1. **外部测试**：保持 2017 训练的模型，映射 76 维后做 zero-shot；
2. **预训练/微调**：在 2018 Botnet+Normal 上预训练，再在 2017/或目标数据上微调；
3. **辅助训练**：只取 `Botnet Ares` + `BENIGN` 做二分类预训练，看能否缓解 2017 Botnet 的精确率/样本少问题。

## 5. 下一步

- 完整包已下载/解压/扫描完毕，317 个 Botnet/Normal 窗口可用；
- 统一 76 维特征名和标签（`Attempted` 类别是否并入攻击需明确）；
- 写一个 `_prepare_cicids2018_improved.py`，产出 flow/host/service 图和时序特征；
- **外部测试集必须与 2017 分开**，不能把 2018 的测试窗口混进 2017 训练/调参。
