# 真·时序异构图第一版 pilot（CICIDS2017 六类）

日期：2026-12-25  
中期：**2027-03-10**（距离 76 天）  
目标：把“前窗信息”真正放进图，而不是只靠 23 个手工时序特征。

## 1. 设计

**时间扩展异构图（time-expanded heterogeneous graph）**：

- 对每个当前窗口 t，把前段时间窗口（默认只取 t-1；gap≤5 分钟）的 flow 节点也加入同一张异构图；
- 同一 host/service 节点在两个窗口之间**共享身份**（host 用 IP、service 用 `port|protocol` 字符串匹配，取两窗口特征均值）；
- 当前窗口的 flow 节点有标签；前一窗口的 flow 节点 y=-1，仅作无标签上下文；
- 消息传递路径：前窗 flow → 共享 host/service ← 当前 flow；2 层 GAT 可以把前窗信息带到当前 flow；
- 训练损失只在当前窗口 flow 上计算；
- 仍用同一套 300/43/52 split；先不加 23 个手工时序特征（76 维 flow），另做一版 +23 时序特征。

## 2. 结果（CICIDS2017 六类 test，3 seeds：42/2027/3407）

### 2.1 第一版主结果（当前窗口 + 前 1 个窗口）

| 模型 | 输入 | Macro-F1（3-seed 均值±std） | Accuracy（约） |
|---|---:|---:|---:|
| 静态 GAT（基线） | 76 flow | 0.8443±0.0146 | 0.981 |
| **时间扩展 GAT K=1** | **76 flow + 前窗上下文** | **0.9159±0.0376** | 0.989–0.995 |
| 时间扩展 GAT K=1 + 23 时序特征 | 99 | 0.9465±0.0431 | 0.990–0.997 |
| 手工时序特征 GAT（基线） | 76 flow + 23 temporal | **0.9740±0.0069** | 0.998 |

seed 明细：

- 时间扩展 K=1：0.9180 / 0.8773 / 0.9523；
- 时间扩展 K=1+时序：0.9648 / 0.9774 / 0.8974；
- 手工时序 3 seeds：0.9805 / 0.9667 / 0.9747。

### 2.2 增加历史窗口

| 变体 | Macro-F1（3 seeds 或说明） |
|---|---:|
| 时间扩展 K=1 | 0.9159±0.0376 |
| 时间扩展 K=2（当前+前 2 窗） | 0.8943±0.0748 |
| 时间扩展 K=3（当前+前 3 窗） | 0.8656（仅 seed42） |

**K 不是越大越好**；K=2/3 的训练更不稳，且受“前窗无标签 flow 太多、噪声大”和 host/service 特征平均化影响。

## 3. 初步判断

1. **时间图上下文确实有用**：只加前 1 个窗口的图，Macro-F1 从静态 0.8443 提升到 0.9159（+0.072）；
2. **但还没有超过手工 23 维时序特征**（0.9740 3-seed / 0.9630 5-seed）；
3. 把两者直接拼接反而均值降到 0.9465，且不同 seed 波动大（0.897–0.977）；
4. 这说明“把上一窗口整张图拼进来”太粗：前窗所有 flow 都变成无标签上下文，可能稀释当前窗口；而且服务/主机特征做均值也不够合理。

## 4. 下一步（4 周 go/no-go，截止约 2027-01-22）

在 2027-01-22 前只做一轮更可控的改进：

1. **只保留前窗的 host/service 节点/记忆，不把前窗的所有 flow 塞进来**；
2. 或做 **host/service 级别的 GRU 记忆**：每个窗口先算 host/service 表示，再跨窗口更新；
3. 训练稳定性：统一 5 seeds，报告均值/方差，不用单 seed 结论；
4. 同步跑严格活动留出作为泛化检查。

**Go 条件**：相对手工时序特征 0.9740（3-seed）有可复现提升，或至少把时间图单独做到 ≥0.96 并且与手工特征互补。
**No-go**：如果新结构仍然低于 0.9630（5-seed 主结果），就把时间扩展图作为“尝试过但不如手工特征”的边界结果，不再消耗中期前时间。

## 5. 文件

- 脚本：
  - `_build_6class_timeexpanded_graphs.py`（K=1）
  - `_train_6class_timeexpanded_gat.py`（K=1，76 维）
  - `_train_6class_timeexpanded_temporal_gat.py`（K=1+23 时序）
  - `_build_6class_timeexpanded2_graphs.py`（K 可调，K=2/3）
  - `_train_6class_timeexpanded2_gat.py`（K=2）
  - `_train_6class_timeexpanded3_gat.py`（K=3，seed42 pilot）
- 结果：
  - `results/six_class_timeexpanded_runs.csv`
  - `results/six_class_timeexpanded_temporal_gat_runs.csv`
  - `results/six_class_timeexpanded2_gat_runs.csv`
  - `results/six_class_timeexpanded3_gat_runs.csv`
  - `results/six_class_timeexpanded_summary.csv`
