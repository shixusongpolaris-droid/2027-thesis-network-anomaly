# CICIDS2017 纯正常 1-min 窗口异构图数据集（1,934 图 / 169.5 万 flow）

日期：2026-12-28  
状态：**数据集已建成并验证，未训练任何模型**；不改 docs/55–71、README、HANDOVER，不覆盖 `window_graphs_6class` / `window_graphs_7class`，不碰 VM。  
范围：只做两件事——把 CICIDS2017 的 1,934 个全正常 1-min 窗口建成 graph-level 异构图，并给出可复现的验证摘要。路线1（正常-only VGAE）的预训练数据由本文交付。

---

## 0. 结论先行

1. **已建成 1,934 张纯正常窗口图、1,694,593 条 normal flow**，与 docs/69 和 `windows_1min.csv` 逐窗一致；输出在 `datasets/experiments/cicids2017_normal_only_graphs/`（903 MB）。
2. **不能从现有 307 张混合图过滤得到**：307 张混合窗与 1,934 个纯正常窗**交集为 0**（现有图要求 `attack_flows≥20 & normal_flows≥20`），只能从 `datasets/CICIDS2017_clean/*.csv.gz` 重建。
3. 图口径与 `lab/vgae_anomaly_proto.py` 对齐：`flow` 99 维（76 CICFlowMeter + 23 causal temporal）、`host` 8 维结构特征、`service` 2 维；边为 flow→host（源/目的共 2N 条）和 flow→service（N 条），`HeteroData` 布局同 `six_window_graphs`。**VGAE 原型 `HeteroVGAE` 已实测可前向（3 张图 loss 有限）**，可直接做 normal-only 预训练。
4. 23 维 temporal **按原定义在完整时间线上重算**（原 `temporal_features.pkl` 只覆盖 307 个混合窗）：与现有 pkl 在 3 个混合窗（515 / 1,482 / 1,055 flow）逐值比对，**max abs diff = 0**。
5. 标准化按 VGAE 原型的 `FeatureScaler` 口径，**只用建议 train split（前 70% 正常窗，1,353 窗 / 1,215,769 flow）拟合、clip ±8**；没有复用含攻击流统计的旧 `scaler_6class.npz`（原因见 §2.4）。
6. 主要 caveat：CICIDS 正常图中位 **725 flow/窗**，比 VM 正常窗（35–76 flow）大一个数量级；做 VM-matched 预训练建议每窗下采样 50–100 flow（本数据集未下采样，保留全量）。详见 §6。

---

## 1. 数据核验（实测）

来源：`datasets/CICIDS2017_clean/*.csv.gz`（8 个日文件，`window_1min`、`Source IP`、`Destination IP`、`Destination Port`、`Protocol`、`is_attack` + 76 维特征）。

| 项目 | 数值 |
|---|---:|
| clean 总 flow（全部窗口） | 2,830,540 |
| 全部 1-min 窗口 | 2,454 |
| 含攻击的混合窗口 | 520 |
| **纯正常窗口（attack_flows==0）** | **1,934** |
| **纯正常 flow** | **1,694,593** |
| 窗口 flow 分布 | min 1 / p25 363 / median 725 / mean 876 / p90 1,730 / p99 3,309 / max 4,983 |
| flow≥20 / ≥40 / ≤100 / ≤200 的窗口 | 1,926 / 1,916 / 59 / 216 |

按天（纯正常窗口 / flow）：07-03 487 / 529,884；07-04 361 / 279,822；07-05 423 / 338,450；07-06 390 / 332,810；07-07 273 / 213,627。

核验方式：脚本从 8 个 clean CSV 重新聚合每窗 `flows/attack_flows/benign_flows`，与 `windows_1min.csv` **外连接逐窗比对**，2,454 窗全部一致；建图前又断言正常窗内 `is_attack==0`、flow 行数等于 `1,694,593`。

---

## 2. 建图口径

### 2.1 为什么重建而不是从旧图过滤

现有 `window_graphs_6class/six_window_graphs.pt` 的 307 窗是混合窗（`attack_flows≥20 & normal_flows≥20 & flows≤15000`），与纯正常窗集合交集 0（`summary.json → validation.existing_mixed_graphs`）。即使把混合窗里的 normal flow 过滤出来，窗口本身仍含攻击流量且只有 307 窗，不能叫 pure-normal。故从 clean 逐 flow CSV 重建。

### 2.2 节点 / 边 / 属性

| 节点类型 | 维度 | 特征 |
|---|---:|---|
| `flow` | 99 | 76 个 `MODEL_FEATURES`（CICFlowMeter 原始值）+ 23 个 causal temporal（18 个 count/windows/extra_sum/streak 列先 `log1p`） |
| `host` | 8 | `out_cnt/N, in_cnt/N, log1p(out_cnt), log1p(in_cnt), n_out_services, n_in_services, is_source, is_sink`；**IP 只做拓扑，不做特征** |
| `service` | 2 | `log1p(dst_port), protocol`；service key = `dst_port|protocol` |

边（`HeteroData` 存储，与 `six_window_graphs.pt` 相同）：

- `('flow','to','host')`：2N 条，前 N 条 = flow→源 host、后 N 条 = flow→目的 host；`ToUndirected` 生成 `('host','rev_to','flow')`（2N）；`flow.src_host` / `flow.dst_host` 也单独存了 long 索引。
- `('flow','to','service')`：N 条；反向 `('service','rev_to','flow')`（N）。
- `host_talks_to`：去重后的 `(src_host, dst_host)` 对，存为图属性（不是 edge type），共 392,026 条。
- 属性：`window`（完整 `YYYY-MM-DD HH:MM:SS` 字符串，无 HH:MM 冲突）、`n`/`n_flows`、`n_hosts`、`n_services`、`split`、`host_ips`、`service_keys`、`flow.src_host`、`flow.dst_host`、`host_talks_to`。
- **不存任何标签**：`flow.y` 不存在；每张图按构造 100% Normal。源域攻击评测请继续用现有 307 张混合图。

与 `six_window_graphs` 的差异（为直接喂 VGAE 原型）：flow 76→99 维；host 2→8 维；service 3→2 维；旧版兼容特征另存 `host.x_sixclass`（2 维）和 `service.x_sixclass`（3 维），按同一 train-normal 节点统计标准化、不 clip；`flow.x[:, :76]` 即 76 维标准化后的 flow 特征（clip ±8）。

### 2.3 23 维 causal temporal 特征

- 定义/顺序与 `scripts/_build_temporal_features.py`、`window_graphs_7class/temporal_features.pkl`、`vgae_anomaly_proto.TCOLS` **完全一致**（脚本运行时断言三者相等）：`ss/ds/sd/sh` 的 prev15/prev60 count、windows、last_gap、streak、gap_cv、ds_prev15_extra_sum，共 23 列；18 个 count/windows/extra_sum/streak 列做 `log1p`。
- 现有 pkl 只有 731,174 行（307 混合窗），不能直接给 1,934 正常窗用；脚本在 **完整 clean 时间线（2,830,540 flow）** 上重算 group 级历史特征，再只取纯正常窗的 flow。
- 一致性验证：取现有混合图第 0 / 153 / 306 张（窗 2017-07-04 02:09、2017-07-05 10:22、2017-07-07 10:51；515 / 1,482 / 1,055 flow），从现有图的 host/service 索引还原 flow key，与本脚本重算的 23 维逐值比较：**max abs diff = 0.0，3/3 完全一致**（`summary.json → validation.temporal_reuse_check`）。
- 注意：历史特征只依赖严格早于当前窗的活动；正常窗之前的攻击分钟会作为历史计数进入 temporal 特征（与原 pkl 口径一致，无标签泄漏）。这是 causal 口径，不是“删掉攻击分钟后的正常时间线”。

### 2.4 标准化（scaler）

- 口径同 `vgae_anomaly_proto.FeatureScaler`：每个节点类型分别按 train 节点做 z-score，`sd<1e-8` 视为 1（保留常数维、不丢），`clip(±8)`。含常数维 10 个（`Bwd PSH Flags`、`Fwd URG Flags`、`Bwd URG Flags`、`CWE Flag Count`、6 个 bulk 列）。
- **fit 只用建议 train split**：1,353 窗 / 1,215,769 flow（flow 节点）、train 窗的 host/service 节点；val/test 不参与 scaler。`scaler.npz` 保存 `flow_mu/sd`(99)、`host_mu/sd`(8)、`svc_mu/sd`(2)、`host6_*`、`svc6_*`、`clip`、`feat_dim`。
- **没有复用旧 `scaler_6class.npz`**：它由 307 个混合窗（含攻击 flow）拟合；docs/70 §4 S7 已把“旧 CICIDS scaler 含攻击流统计”列为归一化混淆项。temporal 特征定义/顺序已复用并逐值验证，混合窗 scaler 统计不进入纯正常预训练。
- 标准化与建议 split 绑定：`g.split` 存的是主 split；若改用其它 split，不要直接复用这些 x，应重跑脚本/重拟合。

---

## 3. 输出文件

目录：`datasets/experiments/cicids2017_normal_only_graphs/`

| 文件 | 大小 | 内容 |
|---|---:|---|
| `cicids2017_normal_only_graphs.pt` | 903 MB | `list[HeteroData]`，1,934 张，按完整 datetime 升序；`torch.load(..., weights_only=False)` |
| `scaler.npz` | 3.9 KB | flow/host/service + sixclass 兼容特征的 mu/sd、clip=8、feat_dim=99 |
| `window_split_normal.csv` | 93 KB | `window_1min, split, n_flows, n_hosts, n_services, day`（1,934 行） |
| `summary.json` | 19 KB | counts、schema、scaler、split suggestions、节点/边统计、validation、caveats、sha256 |

sha256（`summary.json → files.sha256`）：

- graphs.pt `33cbb7116a40c028371060d306decd1d16c03259373cf22cc6a6cb4ac8a8a8af`
- scaler.npz `2fd8fa8ce1621b40251c222dcfe2b172080030c1dd4f803704ba30c5df7661c5`
- window_split_normal.csv `20a8b6120ceba78933b1070d4dd96e16ea57fb57d7ab19a227e9d6e26525eb8d`

节点/边总量：flow 1,694,593；host 266,290；service 313,091；canonical flow→host 3,389,186（2N）；flow→service 1,694,593（N）；host_talks_to 392,026；含反向关系的 stored edge_index 合计 10,951,610。每图 host 中位 129（2–457）、service 中位 132（1–1,407）。

---

## 4. 拆分建议

主建议（`summary.json → split_suggestion.primary`，也是 `g.split` 和 scaler 所用）：

| split | 窗口 | flow | 覆盖日期 |
|---|---:|---:|---|
| train | 1,353 | 1,215,769 | 07-03(487)、07-04(361)、07-05(423)、07-06(82)；2017-07-03 01:00 → 07-06 02:22 |
| val | 290 | 260,485 | 07-06 整段 02:23 → 12:41 |
| test | 291 | 218,339 | 07-06 剩 18 窗 + 07-07 全部 273 窗；12:42 → 07-07 12:55 |

- 方法：按完整 datetime 排序后 70/15/15 连续切；**不是按天严格隔离**（val/test 都含 07-06 的窗），跨天泛化评测请用替代方案。
- 替代方案（仅数字建议，未落盘为额外 split 文件）：
  - `min_flows_ge20`：去掉 8 个 <20 flow 的窗，1,926 窗 / 1,694,544 flow，按 70/15/15 → 1,348 / 288 / 290 窗。
  - **day holdout**：train = 07-03..05（1,271 窗 / 1,148,156 flow），val = 07-06（390 / 332,810），test = 07-07（273 / 213,627）。
  - leave-one-day-out：按天 5 折（各天窗口数 487/361/423/390/273，规模不均）。
  - VM 规模匹配：**未落盘**；建议每窗抽 50–100 flow 构造小图（如每窗 5 张 64-flow 子图 ≈ 9,670 张），否则 CICIDS 图比 VM 大一个数量级。

---

## 5. 验证结果（`summary.json → validation`）

| 检查 | 结果 |
|---|---|
| 2,454 窗计数与 `windows_1min.csv` 逐窗一致 | ✅ |
| 纯正常窗数 / flow = 1,934 / 1,694,593 | ✅ |
| 所有建图 flow `is_attack==0`；无 NaN/Inf；76 维与 temporal 均有限 | ✅ |
| temporal 23 列名与旧 pkl / VGAE `TCOLS` 一致 | ✅ |
| 3 个混合窗 temporal 逐值复算 vs 旧 pkl | ✅ max abs diff 0.0 |
| 图形状/索引不变量（抽样含首/中/末/最小/最大；另冷加载抽 30 图） | ✅ N×99 / H×8 / S×2；2N、N 边；src_host/dst_host 与 edge_index 对齐；host_ips/service_keys 去重 |
| 冷加载 `.pt`（1,934 图） | ✅ 1.3 s；窗口顺序与 `windows_1min.csv` 完全一致；无 `y` 字段 |
| VGAE 原型 `HeteroVGAE.forward_loss`（不训练，随机初始化） | ✅ 1 flow（2017-07-04 08:53，loss 9.997）、725 flow（2017-07-05 11:31，5.929）、4,983 flow（2017-07-06 03:37，5.055）均有限 |

VGAE 直接使用（`graph_to_vgae_dict` 已写在建图脚本里，把 `HeteroData` 转成 `vgae_anomaly_proto` 的 dict：`x` 原样传入；`flow_from_host = flow→src_host`、`flow_to_host = flow→dst_host`、`flow_uses = flow→service`、`host_talks_to = 图属性`）：

```python
import sys, torch
sys.path.insert(0, "lab")
from build_cicids_normal_only_graphs import graph_to_vgae_dict

graphs = torch.load(
    "datasets/experiments/cicids2017_normal_only_graphs/cicids2017_normal_only_graphs.pt",
    weights_only=False,
)
g = graphs[0]                     # HeteroData, 99/8/2 dims
d = graph_to_vgae_dict(g)         # dict 布局，可直接喂 HeteroVGAE
# 注意：x 已用 train-normal scaler 标准化并 clip ±8；不要再套 FeatureScaler（会二次标准化）
```

---

## 6. 供路线1 VGAE 预训练使用（建议，不含训练）

- **可用性**：本数据集就是 pure-normal 源域图集，可直接给 `lab/vgae_anomaly_proto.py` 的 `HeteroVGAE` 做 normal-only 预训练（`IN_DIMS` 已对齐：99/8/2；4 条 canonical relation 可从属性还原）；流程见 docs/70 §4 S5。
- **规模匹配**：CICIDS 正常图中位 725 flow，VM 正常窗中位 35–76；直接整图预训练会混入“图规模/主机数”域差异。建议评估两档：全量图（1,934）与 50–100 flow/窗的下采样子图；后者需另写采样脚本（本次未产出）。
- **scaler 口径**：预训练用本数据集的 train-normal scaler；目标 VM 正常图仍按 docs/70 用各自 train normal 拟合（S7 的 target-normal 主口径）。不要用混合 CICIDS scaler。
- **评测**：本数据集无攻击标签；源域内“正常 vs 攻击”评测继续用现有 307 张混合图（`window_graphs_6class`）并沿用其固定 split；VM 攻击窗评测仍按 docs/70/71 协议。
- **不要把 CICIDS 正常预训练说成 VM 正常基线的替代**：docs/66/69 已显示目标 Normal 的贡献主要来自目标自身；CICIDS 只是源域先验。

---

## 7. 限制与坑（写论文时需保留）

1. **时间切分不是按天隔离**：主 split 的 val/test 都包含 07-06；跨天泛化用 day holdout / leave-one-day-out。
2. **temporal 历史含攻击分钟作为历史**：这是 causal 特征定义决定的（同原 pkl）；正常窗的 `ss/ds/sd` 计数在攻击刚结束后可能偏高。不是标签泄漏，但报告时应说明。
3. **小窗**：含 1-flow 窗；`n<20` 有 8 窗、`n≤100` 有 59 窗；VGAE 结构损失在 1-flow 图上也有定义（已前向验证），但图级分数方差大，可按 `g.n` 过滤。
4. **未下采样**：保留全量 1,694,593 flow；与 VM 规模差一个数量级（见 §6）。
5. **host 特征仍是结构计数**：度数、服务数在 edge drop 时未重算（与 VGAE 原型一致）；host 特征不含 IP 值，但结构分数并非 degree-blind。
6. **service = dst_port|protocol**：端口 0 / 协议 0 的流量也存在（如 `0|0`），属于 CICIDS 原始数据形态；未做端口归并。
7. **scaler 与 split 绑定**：x 是 train-only 标准化的产物；若改 split 需重跑建图脚本，不要直接复用。
8. **旧 scaler 未复用**：`scaler_6class.npz` 含攻击流统计；若要做 docs/70 S7 的 A/B，需要用本脚本另行生成/变换旧口径特征，不能把本数据集的 x 当作旧 scaler 结果。
9. **规模/域**：CICIDS2017 是 2017 实验床，VM 是本地 UTM 目标域；零样本迁移此前多次失败（docs/38/41），本数据集只解决“纯正常源域图缺失”，不保证 VM 收益。
10. **复现**：本机全量重建约 **44 s**（读 8 个 gz、2.83M flow；1,934 图、903 MB）。脚本 `lab/build_cicids_normal_only_graphs.py`；不训练模型、不读写 VM、不修改既有 307 图。

---

## 8. 复现

```bash
.venv/bin/python lab/build_cicids_normal_only_graphs.py            # 全量 1,934 窗，约 44 s
.venv/bin/python lab/build_cicids_normal_only_graphs.py --min-flows 20   # 可选：只保留 >=20 flow 的窗
```

输出目录 `datasets/experiments/cicids2017_normal_only_graphs/`；再次运行会覆盖本目录同名输出（不影响 `window_graphs_6class` / `window_graphs_7class`）。  
验证摘要以 `summary.json` 为准；若 sha256 因环境/序列化变化而不同，以 counts、temporal 复算 diff、图形状不变量与 VGAE 前向检查为准。
