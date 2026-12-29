> **最新状态（2026-12-29 17:35）**：用户要求后已关闭所有服务：8765 看板、8766 控制台、常驻实时监听、15 秒影子进程、3 台实验 UTM VM 均已停止，UTM 已退出，远程 tcpdump/normal 背景循环已清理，8765/8766 端口无监听。下次使用需按 [ASSISTANT_HANDOFF.md](ASSISTANT_HANDOFF.md) §2.1/§2.4 重新启动 UTM/VM 和服务。
> **最新状态（2026-12-29 17:33）**：新增 [docs/88](docs/88-本科毕业设计综合评审与优化建议.md)–[docs/91](docs/91-毕业设计优化总表与验收计划.md)、冷启动/短窗实验、15 秒影子进程（`lab/shadow15.py`，pid 16094，只读、不触发正式告警）和 8765“最新批次对照”面板；本批已核对并提交。17:17–17:20 顺序复测主模型 Scan 1080 / Brute 73 / DoS 3056，本次未漏 Brute；15 秒影子记录 Brute 9/8/8、Scan 1024、DoS 2366+634。后续按 docs/91 P0（A1–A8）→P1（B1–B7）→P2 执行，用户要求先理清方案、暂未开始。当前详细状态、命令和已知问题见 [ASSISTANT_HANDOFF.md](ASSISTANT_HANDOFF.md)。
> **最新交接入口（2026-12-29 16:33）**：因服务器波动，新增 [ASSISTANT_HANDOFF.md](ASSISTANT_HANDOFF.md)，包含迁移后路径 `/Users/polaris/项目/2027-thesis-network-anomaly`、当前进程/日志/健康检查与启停命令、近期改动、已知问题（窗口漂移、顺序攻击 Brute 漏检、单标签混合攻击、前端待美化、模型待优化/短窗）、归档证据位置和下一步计划。**续接时先读该文件。**
> **环境状态（2026-12-29 16:26 最新 · 项目已迁移）**：整个项目已迁移到 **`/Users/polaris/项目/2027-thesis-network-anomaly`**（约 199 GB；`/polaris/项目` 不存在，实际目录是 `~/项目`）。旧路径已移除；`.venv` 已修复并验证可用。迁移前归档了 15:18–15:21 顺序攻击漏检 Brute 的实时状态/日志/原始 flow 到 `results/realtime_archive_20261229/`。服务已从新路径重启：8765 看板（pid 93306）、8766 控制台（pid 93311）、常驻监听（pid 93314，16:25 开始新历史，首窗 16:25 Normal 45）；远程抓包已恢复。迁移后常驻历史从 0 重新累积。详见 [docs/87](docs/87-毕业设计项目整体迁移到用户项目目录.md)。此前 15:20 的环境状态已被本次迁移覆盖。
> **环境状态（2026-12-29 15:20 最新）**：3 台 VM 与常驻实时监听、8765、8766 均运行中。8765 主看板已调整为 **实时检测 / 最近回放 / 离线评估**：实时检测读 `web/data/realtime_state.json`（并兼容旧 `multiclass_live_state.json`），最近回放读最近常驻窗口，离线评估保留 36 窗留出测试并加用途说明。当前实测 15:15 最新窗为 Normal，共 18 窗；回放可点 15:08 混合攻击窗并显示“回放告警 · DoS/DDoS”。常驻采集窗口漂移（`tcpdump -G 60` 实际 60–66s）与混合攻击单标签限制仍待处理，详见 [docs/85](docs/85-victim8常驻实时监听与拓扑页.md)、[docs/86](docs/86-8765看板信息架构调整-实时检测与最近回放.md)。
> **环境状态（2026-12-29 15:02 最新）**：3 台 VM（lab-victim8 / lab-attacker / lab-normal8）started，UTM 运行中；Mac 检测看板 8765、攻击控制台 8766、**常驻实时监听服务 `lab/victim8_realtime_service.py`（含 victim8 持续 tcpdump 与 normal8 背景循环）均在运行**。常驻服务已实测自动检出：14:57 Normal 46、14:58 Normal 56、14:59 Scan 1080、15:00 BruteForce 62、15:01 DoS/DDoS 3056，三次攻击窗自动写告警；拓扑页 `http://127.0.0.1:8765/topology.html` 已渲染验证。停止服务：`pkill -f 'lab/victim8_realtime_service.py'`（会清理 tcpdump/normal loop）；或 8766 的“停止当前任务”。暂无开机自启（需手动启动或后续 launchd/systemd）。常驻运行时 8766 的完整/单演示按钮禁用，只发送攻击按钮可用。详见 [docs/85](docs/85-victim8常驻实时监听与拓扑页.md)。此前 09:42 的“全停”状态已被覆盖。
> **环境状态（2026-12-29 14:27 最新）**：3 台 VM（lab-victim8 / lab-attacker / lab-normal8）当前为 **started**，UTM 运行中；Mac 检测看板 `lab/serve_dashboard.py`（8765）和攻击控制台 `lab/attack_console.py`（8766，`http://127.0.0.1:8766/`）在运行；抓包/monitor/campaign 已结束、无残留。已跑通：完整演示 `live_multiclass_20261229_1417` 四窗 4/4（14:17 Normal 45、14:18 Scan 1,080、14:19 BruteForce 73、14:20 DoS/DDoS 3,044）；单演示 `live_multiclass_single_scan_20261229_1425` 两窗 2/2（14:25 Normal 45、14:26 Scan 1,080）。控制台支持完整演示 + 单个 Scan/BruteForce/DoS 演示（各含抓包+monitor，2 窗约 2 分钟）+ 只攻击 + 停止；详见 [docs/84](docs/84-victim8攻击控制台.md)。此前 09:42 的“全停”状态已被本次演示覆盖。
> **环境状态（2026-12-29 09:42）**：用户要求测试结束后关闭服务。3 台 VM（lab-victim8 / lab-attacker / lab-normal8）已停止，UTM 已退出，Mac Web 服务 `lab/serve_dashboard.py` 已停；无 monitor/抓包/normal loop/qemu 残留。下次使用前需要重新启动 VM/UTM、Web 服务和实时采集。**VM 四分类 XGBoost-99 基线已补完并提交**（docs/78）；09:40 的提醒任务已删除。
>
> **复现与创新路线（2026-12-29，第一轮收口；同日补 AutoGraphAD 官方推理复现）**：详见 [docs/79](docs/79-复现路线与创新设计.md)。已完成 E-GraphSAGE（NF-UNSW-NB15-v2 10% 样本，binary Weighted-F1 0.9949；同划分 XGBoost 0.9967）、Anomal-E（0% 污染，PCA/IForest Macro-F1 0.9250；L2 DGI 会塌缩，改为 StandardScaler）以及 **AutoGraphAD 三档污染（0%/3.5%/5.7%）官方 checkpoint + 官方预处理图 CPU 推理复现**：FigShare 下载失败是网络/WAF 原因，走代理 + Chrome 后已取得三档 checkpoint 与 val/test（MD5 校验一致）；README 参数下 test 节点级 Acc/F1/Recall 分别为 0.9751/0.8221/0.8410、0.9708/0.7804/0.7824、0.9747/0.8112/0.8163，低于论文 Table 1 的 F1 0.8423/0.8403/0.8336，**不能宣称逐格复现**；未从零训练（0% train 259MB 下载在 206MB 超时），原始 parquet 构图未重跑。另有早期 IP+connection VGAE 方法代理（VM victim4/7/8：6/0/0/4、6/0/0/3、3/0/0/2）保留作对照。创新：边级服务感知 + edge residual + 类别平衡；CICIDS 3-seed 最佳 76 维 service-aware Macro-F1 **0.857±0.007**（E-GraphSAGE 0.762，flow-node GAT 0.974），VM victim8 1% **0.9998±0.0002**、LOVO 四折 1% **0.9994±0.0005**、Brute Recall 全部 1.0（与 GAT 打平，高于 XGBoost/MLP）；CICIDS 双视图融合为负结果，DGI 预训练为负结果。最新提交见 git log（`4f9448a` / `1246ea8` / `4477b8a` 等）。**主 GAT 决策层校准（2026-12-29 下午）**：不重训，在 val 上选单参数 Botnet logit 偏置 δ=3.8，test 5-seed 单模型 Macro-F1 **0.9630±0.0163 → 0.9861±0.0097**、集成 **0.9913 → 0.99931**，Botnet F1 均值 0.8506→0.9888；两折窗口 CV 均提升，但全类坐标偏置 CV 不稳。该结果是决策阈值校准、非新架构，且 Botnet 测试仅 238 flow，属探索性，需独立复验；详见 [docs/80](docs/80-主GAT决策层校准实验.md)。**边级服务感知模型轻量超参搜索（2026-12-29 下午）**：7 个单因素配置在 seed 42 val 上筛选后，仅 lr=2e-3 进入 3-seed 确认；test Macro-F1 **0.8581±0.0288** vs 基线 **0.8567±0.0071**，无稳定提升且方差放大，保留 hidden=128/dropout=0.2/lr=1e-3；详见 [docs/81](docs/81-边级服务感知模型轻量超参搜索.md)。**VM 二分类 GAT 稳定性（2026-12-29）**：full budget 10-seed 压测 9/10 完美，仅 seed 2027 崩塌（AUROC 0.5288、窗口 1/0/2/33）；3/5/9/10-seed 集成全部 AUROC 1.0、36 窗 3/0/0/33，120 个 3-seed 组合全部通过；部署需用 ≥3-seed 集成，单 seed 仍不稳，详见 [docs/82](docs/82-VM二分类GAT稳定性实验.md)。各线结果与对比总览见 [docs/83](docs/83-各条研究线结果与模型对比总览.md)。所有 VM/Web 服务仍关闭，未启动。

# 交接文档：换电脑后如何继续

更新日期：2026-12-24
适用对象：史栩菘本人 / 后续接手的人  
仓库：https://github.com/shixusongpolaris-droid/2027-thesis-network-anomaly

> **2026-12-29 状态更新**：本文件仍保留早期交接说明。当前主线以 [README.md](README.md) 和 docs/18–78 为准；当前仓库有 70 个 `scripts/` 脚本、109 个 `lab/` 脚本、185 个结果文件、80 个 docs 条目。六类 + 时序 + 跨天 + 异构消融结果见 docs/18–21、23、24，收尾计划见 [docs/22](docs/22-毕业设计完成路线.md)，外部数据与 2018 Botnet 负结果见 docs/25–27，多 C2 数据集调研见 docs/28，CTU-13 跨家族 pilot/失败诊断/强基线/GAT+结构复验及原因见 docs/29–33，真时序异构图两版 pilot 与 No-Go 见 docs/34、35，GAT+XGBoost 融合见 docs/36，VM 实验床首轮/第二轮见 docs/37、38，**VM 模型优化见 docs/39、级联新攻击验证见 docs/40、零样本目标域归一化尝试见 docs/41、阶段结论见 docs/42、VM 二分类 baseline 见 docs/43、正常流量异常检测 baseline 见 docs/44、第二层 CICIDS Normal-only 见 docs/45、CICIDS+目标 Normal 见 docs/46、新背景/新工具验证见 docs/47、Web 报警看板见 docs/48、VM 内 Tk 报警前台见 docs/49、实时检测 live campaign9 见 docs/50、实时攻击演示 campaign10 见 docs/51、c6 三方向对比见 docs/52、新机器独立验证见 docs/53、第二轮复验见 docs/54、afterglow 候选修复见 docs/55、victim4 盲测见 docs/56、实时候选 live 验证/高计数 v2 见 docs/57、victim5 v2 盲测见 docs/58、v3 截断历史负结果见 docs/59、异常检测冻结见 docs/64、CICIDS Normal 贡献消融见 docs/66、VGAE 与多主机复验见 docs/68、评测计划见 docs/70、victim8 预注册见 docs/71、CICIDS 纯正常图见 docs/72、VM 四分类 GAT 见 docs/73、四分类前台/VM 状态见 docs/74、VM few-shot 二分类 GAT 见 docs/75、四分类 Web 看板与实时流水线见 docs/76、VM 四分类 LOVO 见 docs/77、四分类 XGBoost-99 基线见 docs/78**。中期 2027-03-10（剩约 72 天）。本文件里的旧 Windows 路径只是历史记录，当前 macOS 路径见 README 第 2 节。

---

## 0. 先看这一句

这个 GitHub 仓库保存的是：

> **文档 + 结果表 + 脚本 + 开题材料**

**不包含**原始数据、清洗后的数据、`.pt` 图数据和训练好的模型。  
换电脑后可以继续做，但需要把数据重新下载/拷贝，或按脚本重新生成。

---

## 1. 仓库里有什么、没有什么

### 有

| 目录/文件 | 内容 |
|---|---|
| `README.md` | 当前进度总汇总 |
| `docs/01` | 开题答辩意见与整改计划 |
| `docs/02` | 数据质量检查报告 |
| `docs/02b` | GeneratedLabelledFlows 完整审计 |
| `docs/02c` | 数据集适配性审计（历史结论 + 后续更新） |
| `docs/03` | 实验记录（R0—R14，历史版本） |
| `docs/04` | 实验总报告（历史版本） |
| `docs/05` | CICIDS2018 验证 |
| `docs/06` | 开题报告 PPT（含参考文献） |
| `docs/07` | 开题答辩逐页讲稿与含义说明 |
| `docs/08` | 开题答辩补充材料（数据集与攻击类型） |
| `docs/09` | 毕设工作清单 Excel |
| `docs/10` | 正式开题报告（五章结构，已填学生信息/目的/方案/提纲/15 篇文献/进度） |
| `docs/11`–`docs/22` | CIC-DDoS 外部验证、图结构、六类、时序、活动留出、跨天、收尾路线 |
| `scripts/` | 40 个实验/数据/评估脚本 |
| `results/` | 46 个结果表/指标文件 |
| `requirements.txt` | Python 依赖版本 |

### 没有（在本机，旧 Windows 交接记录）

| 内容 | 本机路径 | 大小 |
|---|---|---:|
| CICIDS2017 原始 CSV | `D:\毕设材料\GeneratedLabelledFlows\TrafficLabelling\` | 1,147.4 MB |
| CICIDS2017 清洗版 | `D:\工作区\datasets\CICIDS2017_clean\` | 约 276 MB |
| CICIDS2018 验证 CSV | `D:\工作区\datasets\CICIDS2018\Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv` | 4.05 GB |
| UNSW-NB15 | `D:\工作区\datasets\UNSW-NB15\UNSW_Flow.parquet` | 175.3 MB |
| NSL-KDD | `D:\工作区\datasets\NSL-KDD\` | 约 45 MB |
| 7 类图数据 | `D:\工作区\datasets\experiments\window_graphs_7class\seven_window_graphs.pt` | 约 290 MB |
| 周五特征 | `D:\工作区\datasets\experiments\friday_features.csv.gz` | 约 55 MB |
| 各轮指标 JSON/模型 | `D:\工作区\datasets\experiments\` | 小文件，未全部上传 |

> 这些大文件不建议直接塞进 Git。换电脑用移动硬盘/网盘拷贝，或按脚本重新生成。

---

## 2. 换电脑后的恢复步骤

### 2.1 安装基础环境

- Git
- Python 3.12（本机为 3.12.14）
- 建议 16 GB 以上内存；CPU 可以跑，GPU 可选
- 不需要 Anaconda；用 `venv` 即可

### 2.2 配置 GitHub SSH

```powershell
ssh-keygen -t ed25519 -C "your_email@example.com"
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

把公钥加到 GitHub：Settings → SSH and GPG keys → New SSH key。

测试：

```powershell
ssh -T git@github.com
```

### 2.3 克隆仓库

```powershell
cd D:\
git clone git@github.com:shixusongpolaris-droid/2027-thesis-network-anomaly.git
cd 2027-thesis-network-anomaly
```

### 2.4 安装 Python 依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 PyTorch 安装慢或版本不对，先单独装 CPU 版：

```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

验证：

```powershell
python -c "import torch, torch_geometric, xgboost, sklearn; print(torch.__version__, torch_geometric.__version__, xgboost.__version__)"
```

### 2.5 准备数据

两种方式：

#### 方式 A：从旧电脑拷贝（最快）

把旧电脑的以下目录整体拷到新电脑，保持目录结构：

```text
D:\毕设材料\GeneratedLabelledFlows\TrafficLabelling\
D:\工作区\datasets\CICIDS2017_clean\
D:\工作区\datasets\CICIDS2018\
D:\工作区\datasets\UNSW-NB15\
D:\工作区\datasets\NSL-KDD\
D:\工作区\datasets\experiments\
```

#### 方式 B：重新下载

| 数据 | 来源 |
|---|---|
| CICIDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html |
| CICIDS2018 | https://www.unb.ca/cic/datasets/ids-2018.html |
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| NSL-KDD | https://www.unb.ca/cic/datasets/nsl.html |

CICIDS2018 的 Tuesday 文件（带 IP）直链：

```text
https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20Algorithms/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv
```

注意文件名是 `Thuesday`（数据集原始拼写），不是 `Tuesday`。

---

## 3. 脚本怎么跑

先看：`scripts/README.md`

核心顺序：

```text
_clean_cicids.py
  → _build_window_graphs_4class.py / _build_7class.py
  → _friday_baseline.py
  → _train_window_gnn.py / _train_7class.py
  → _seven_class_seeds.py
  → _run_ablation.py / _temporal_ablation.py
  → _cross_dataset.py / _nsl_baseline.py
  → _check_cicids2018_ddos.py
```

**路径约定（2026-12-24 更新）：** 全部脚本已改为默认在仓库内 `datasets/` 下找数据/写实验结果，统一路径在 `scripts/_paths.py`。换电脑后把数据放到对应子目录即可，也可以用环境变量覆盖：

- `THESIS_DATA_ROOT`
- `CICIDS2017_RAW` / `CICIDS2017_CLEAN`
- `THESIS_EXPERIMENTS`
- `UNSW_PARQUET`
- `CICIDS2018_CSV`
- `NSL_KDD`

若数据准备在其他盘符，优先设置环境变量，不要逐个改脚本。当前 macOS 环境的复现步骤见 `docs/12-本机数据恢复与运行记录.md`。

---

## 4. 当前实验状态

完整记录：`docs/03-实验记录.md`

### 主结果

| 内容 | 结果 |
|---|---|
| CICIDS2017 清洗版 | 2,830,540 条 flow |
| 4 类 GAT | Macro-F1 0.9843（无类别权重） |
| 4 类 XGBoost | 0.9912 |
| 7 类 GAT（3 seeds） | 0.7814 ± 0.0731 |
| 7 类 XGBoost（加权） | 0.9300 ± 0.0024 |
| 异构 vs 同构 | 0.968 vs 0.754（约 +21 点） |
| 时序 vs 静态 | 0.874 vs 0.810（+6.4 点） |
| CICIDS→UNSW | AUC 0.548（负迁移） |
| CICIDS2018 DDoS | 10 源 IP → 1 目的 IP |

### 结论

- 图结构有价值，但端到端 GNN 不稳定；
- XGBoost 仍是最强基线；
- DoS/DDoS 在 CICIDS2017 不可分；
- 跨数据集直接迁移失败，作为限制与后续工作。

### 当前论文结构（五章）

1. 第 1 章 绪论
2. 第 2 章 相关理论与技术
3. 第 3 章 基于时序异构图的检测模型（数据预处理、节点/边、窗口、HeteroGAT/GraphSAGE、时序/多任务）
4. 第 4 章 实验与分析（二分类/七类、异构/同构、host/service、静态/时序、跨数据集、外部验证）
5. 第 5 章 总结与展望

正式开题报告：`docs/10-开题报告_史栩菘_正式.docx`

---

## 5. 导师整改待办（优先）

导师意见：**“异构一定要在项目中体现出来。”**

待办：

1. 补异构图表 + 结构图；
2. 在代码 README 中指出 `HeteroData`、`edge_types`、`HeteroConv`；
3. 补边类型消融（只用 flow→host / 只用 flow→service / 两者）；
4. 补“类型特定参数 vs 共享参数”；
5. 画 Scan 扇出、DDoS 扇入、Botnet 周期外联案例图；
6. 写进论文第 3/4 章。

详见：`docs/01-开题答辩意见与整改计划.md`

---

## 6. Git 工作流

```powershell
git status
git add .
git commit -m "说明这次改了什么"
git push
```

建议：

- 每次跑完实验，先把结果 CSV/图复制到 `results/`，再 commit；
- 大文件不要 `git add`；
- 如果误加了大文件：`git reset HEAD 文件名`，然后加到 `.gitignore`。

---

## 7. 常见问题

### Q1：只 clone 仓库，能直接跑吗？

不能直接跑完整实验。仓库有脚本，但没有数据和 `.pt` 文件；需要先准备数据，再按顺序跑。

### Q2：旧电脑的数据要不要全部拷？

至少拷：

- `CICIDS2017_clean`
- `CICIDS2018` 的 Tuesday CSV
- `UNSW-NB15/UNSW_Flow.parquet`
- `NSL-KDD`
- 如果需要复现图结果，再拷 `datasets/experiments/window_graphs_*`

### Q3：模型文件要不要拷？

不一定要。`scripts/` 可以重新训练；如果只想看结果，`results/` 和 `docs/` 已经够。

### Q4：GitHub 仓库是私有的吗？

是 Private。新电脑要先加 SSH key，否则 clone 会 404/权限失败。

### Q5：数据路径又变了怎么办？

改脚本顶部路径 + 更新 `README.md` 第 2 节 + commit/push。

---

## 8. 联系与来源

- 论文题目：基于时序异构图神经网络的网络流量异常检测与攻击类型识别研究
- 学生：史栩菘（F23016227）
- 学校：上海杉达学院
- 数据来源：CICIDS2017 / CSE-CIC-IDS2018 / UNSW-NB15 / NSL-KDD
- 引用要求：使用数据集时按各数据集页面要求引用
