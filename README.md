# 2027 届本科毕设：时序异构图网络流量异常检测

**题目**：基于时序异构图神经网络的网络流量异常检测与攻击类型识别研究  
**学生**：史栩菘（F23016227）  
**专业**：数据科学与大数据技术  
**开题答辩**：2026-12-02  
**当前日期**：2026-12-20

---

## 0. 一句话状态

开题答辩已完成。导师反馈：**“异构一定要在项目中体现出来。”**  
目前已有异构图数据、HeteroGAT/GraphSAGE、异构 vs 同构消融、时序消融、4 类/7 类实验、跨数据集与 CICIDS2018 验证；下一步重点是把“异构”从概念变成**代码、图表、消融、案例图**四类可检查产物。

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

当前实际可用路径：

| 数据 | 当前路径 | 说明 |
|---|---|---|
| CICIDS2017 原始 CSV | `D:\毕设材料\GeneratedLabelledFlows\TrafficLabelling\` | 8 个 CSV，1,147.4 MB；2026-12-07 已移动到此 |
| CICIDS2017 清洗版 | `D:\工作区\datasets\CICIDS2017_clean\` | 8 个 `.csv.gz`、2,830,540 条 flow |
| CICIDS2018 验证 | `D:\工作区\datasets\CICIDS2018\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv` | 4.05 GB，带 Src/Dst IP |
| UNSW-NB15 | `D:\工作区\datasets\UNSW-NB15\UNSW_Flow.parquet` | 2,059,415 条 |
| NSL-KDD | `D:\工作区\datasets\NSL-KDD\` | KDDTrain+/KDDTest+ |
| 实验结果 | `D:\工作区\datasets\experiments\` | 各轮指标、图数据、模型 |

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
| R14 | CICIDS2018 多源性验证 | DDoS 10 源 → 1 目的；CICIDS2017 仅 1 源 |

---

## 5. 当前结论

### 正向

1. 数据、清洗、图构建、GNN、XGBoost、消融、外部验证全部跑通；
2. 异构结构有增益：异构 vs 同构约 +21 个点；
3. host/service 节点有贡献：去 host -11 个点、去 service -5 个点；
4. 时序边有增益：+6.4 个点；
5. 三个公开数据集都用上：CICIDS、UNSW、NSL；CICIDS2018 做 DDoS 多源验证。

### 反向 / 限制

1. GNN 没有超过 XGBoost：7 类 3 seeds 均值 0.781 vs 0.930；
2. Botnet/WebAttack/R2L/U2R 等稀有类仍难；
3. DoS/DDoS 在 CICIDS2017 中不可分：DDoS 只有 1 个源 IP；CICIDS2018 才是 10 源；
4. 跨数据集直接迁移失败，作为负迁移分析；
5. GAT embedding 融合、层次分类均未稳定提升；
6. 当前是离线/准在线检测，不是完整实时系统。

---

## 6. 仓库结构

```text
.
├─ README.md
├─ HANDOVER.md                # 换电脑/交接说明
├─ requirements.txt           # Python 依赖
├─ scripts/                   # 17 个实验脚本 + 运行顺序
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
│  └─ 10-开题报告_史栩菘_正式.docx
├─ results/
│  ├─ friday_model_comparison.csv
│  ├─ seven_class_comparison.csv
│  ├─ seven_class_seed_summary.csv
│  ├─ ablation_comparison.csv
│  ├─ temporal_comparison.csv
│  ├─ hierarchical_summary.csv
│  ├─ cross_dataset_all.csv
│  ├─ external_validation_comparison.csv
│  └─ cicids2018_ddos_windows_1min.csv
└─ .gitignore
```

---

## 7. 下一步（按导师意见）

1. **补异构图表 + 结构图**：节点/边类型、特征、标签；
2. **代码说明**：`HeteroData`、`edge_types`、`HeteroConv` 三处能指出；
3. **边类型消融**：只用 flow→host、只用 flow→service、两者都用；
4. **类型特定参数 vs 共享参数**；
5. **异构案例图**：Scan 扇出、DDoS 扇入、Botnet 周期外联；
6. 以上结果写进论文第 3/4 章，中期前完成。

---

## 8. 备注

- 原始数据和大文件不放入仓库；
- 本仓库是“过程材料 + 结果汇总”，不是最终论文；
- 若数据路径变化，请更新第 2 节；
- 开题答辩反馈记录于 `docs/01-开题答辩意见与整改计划.md`。
