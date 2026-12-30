# M2 历史特征重建报告｜p2_history_20261230_1023

生成时间：2026-12-30T10:25:29+08:00（Asia/Shanghai）  
指南：[docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md](../docs/P2-DeepSeek架构重建与独立泛化验证工作指南.md)，187 行版本，SHA-256 `a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`  
协议：`results/p2/m2_history_20261230_1023/protocol.json`（工作前写入）；配置：`configs/p2/features.yaml`（`p2_history_fullgrid_v1`）  
范围：只做 P2-M2 历史特征重建、建图接口、自动化测试与差异量化；**无模型训练、无权重/阈值修改、无旧结果覆盖、无 live 服务改动、无 git commit/push**。

## 0. 结论摘要

- 在 5 个 CICIDS2017 采集会话上建立完整 1 分钟网格：**1,481 窗 / 1,821,165 流**；旧 selected-only 只覆盖 **284 窗 / 704,738 流**（窗 19.18%，流 38.70%）。未选中的 1,197 窗主要是正常交通。
- 状态：offline `{'nonempty': 1481}`，online `{'nonempty': 1480, 'pending_only': 1}`；空窗 offline 0 / online 0，pending_only 1，error 0，非法行 0。
- 可用时刻：离线完整流模式有 **305,218** 条流（16.76%）在开始窗截止时并未结束，其完整统计被回填到开始窗（已标记，非因果）；在线完整流模式有 **153** 条流在会话结束时仍未完成（pending，不回填），跨切分流 online 1,002 / offline 1,002。
- 同评分样本（704,738 流、284 窗、offline 全流）旧历史 vs 连续无标签历史：任何一列变化的流占比 **75.39%**；逐列最大变化比例 74.31%。完整逐列结果见 `old_vs_new_diff.csv/json`。
- 旧历史 vs 取消标签重置（仍 selected-only）：完全相同（0 变化）；这给出反例：在本冻结切分中每个 file×split 内 `dominant_6` 恒定，**仅移除 dominant_6 重置不改变特征**；标签的真正影响来自 selected-only 选窗和标签派生切分边界，以及全时段中 normal/attack 主导类切换。
- 全时段（1,481 窗）`full_label_reset` vs `full_nolabel`：逐列最大变化比例 63.50%，说明若在全网格上保留标签主导类重置会显著改变历史。
- 标签不变性：固定切分后置换 y，无标签特征哈希一致=True，284 个评分窗图指纹一致=True；旧式标签重置在 Tue 上确实改变=True（仅作反例/诊断）。
- 测试：M2 四个文件 `unittest` 共 **21** 项，pass=True（退出码 0）；真实数据 as-of（Tue 截断 vs 追加未来）pass=True；离线/流式逐键对齐 pass=True（整数完全相等，浮点 atol=1e-06）；旧历史复算最大绝对差 2.38e-07；图接口复算旧结构不匹配数 `{'hosts': 0, 'services': 0, 'flows': 0, 'legacy_host_edges': 0, 'legacy_service_edges': 0, 'role_counts': 0}`。

## 1. 实现与共享路径

- `scripts/p2/build_stream.py`：唯一历史实现 `FeatureStream`（读历史→计算特征→更新状态）。离线批量 `run_stream` 与流式 `replay_windows` 均调用同一 `FeatureStream`；训练缓存/回放/在线应复用同一实现。
- 23 维历史列与旧 `TCOLS` 同名同序；旧代码 `history_features` 语义已逐列对齐（合成测试与旧图复算均验证）。
- 归一化/填补/词表：历史列 log1p + z-score 仅在 **135 个 train 评分窗（201,720 流）** 上拟合；flow 76 沿用旧 train 拟合；全程不使用 val/test。另存 full train-epoch 拟合统计供 M3 若扩展到全网格训练时使用。
- `scripts/p2/graph.py`：从原始端点按源/目的角色建边，不猜测缓存边顺序；G0 共享 host 边为 [src;dst]，G2 使用独立 `to_src_host` / `to_dst_host` / `to_service` 关系；A→A 保留两种角色；空窗/孤立流/单流/自环有测试。
- 时钟：`raw clock hour < 6 -> +12h`（schedule-supported，非包级验证）；对 284 个评分窗精确复现 frozen `window_1min` 与 `offset_hours`，并复现旧图拓扑。

## 2. 全时间网格、阶段与覆盖率

| 会话 | 网格起 | 网格止 | 网格窗 | 评分窗 | 流(start) | 在线pending | 离线回填 | online状态 |
|---|---|---|---|---|---|---|---|---|
| Tue | 2017-07-04 08:53 | 2017-07-04 17:00 | 488 | 125 | 445,905 | 0 | 41,881 | {'nonempty': 487, 'pending_only': 1} |
| Wed | 2017-07-05 08:42 | 2017-07-05 17:10 | 509 | 65 | 692,686 | 0 | 195,637 | {'nonempty': 509} |
| ThuAM | 2017-07-06 08:59 | 2017-07-06 12:59 | 241 | 58 | 170,365 | 9 | 18,946 | {'nonempty': 241} |
| FriPortScan | 2017-07-07 13:00 | 2017-07-07 15:29 | 150 | 15 | 286,466 | 144 | 13,274 | {'nonempty': 150} |
| FriDDoS | 2017-07-07 15:30 | 2017-07-07 17:02 | 93 | 21 | 225,743 | 0 | 35,480 | {'nonempty': 93} |

全时段流量与窗口：1,821,165 流 / 1,481 窗；评分窗 284 / 704,738 流；未评分 1,197 窗 / 1,116,427 流。
旧 7-class 选窗规则（Normal≥20、attack≥20、total≤15000）在全网格上命中 284 窗；与 frozen manifest 交集 284，规则命中但 manifest 未选 0，manifest 选但规则未命中 0。旧选择标准是标签驱动的，不能用其样本构成评估模型收益。
空窗语义：`empty` 表示观测会话内该分钟可见流为 0；CICIDS2017 无逐分钟采集健康日志，因此不能严格区分真实无流与短暂采集缺口。本次 5 个会话网格内空窗为 0，该歧义未实际发生。会话外分钟（夜间/文件间）不物化，单独作为 capture_missing。

## 3. 可用时刻：离线全流 vs 在线部分流

- 定义：`flow_start`=纠正后起点；`flow_end = flow_start + Flow Duration(µs)`；`available_at = flow_end`；`window_cutoff = window_start + 1min`。
- 在线模式：`flow_end <= cutoff`（含等号）才可见；可见窗为第一个 cutoff ≥ flow_end 的窗并夹到 ≥ 开始窗。CICIDS2017 发布记录没有部分流快照，因此在线模式**只用完成流**，in-flight 流只计数/标 pending，不虚构前缀特征。
- 离线模式（同评分样本比较用）：按 `flow_start` 归窗，完整流统计在 `flow_end` 前用于开始窗；不满足 `flow_end <= cutoff` 的流被标记 `cross_window_offline/backfilled`，共 305,218 条（16.76%）。
- 在线 pending：会话结束仍未完成的流 153 条（0.01%）；在评分流中 online 可见 704,738 / pending 0。
- 跨切分：online 1,002 流，offline 1,002 流；M3 严格评分建议排除 `cross_split_*`（字段已提供，未静默删除）。
- 先读历史→预测→更新：当前窗不出现在自身历史中（首窗/重置窗全计数为 0、last_gap=61；测试覆盖）。

## 4. 76+23 列审计

- `feature_schema.json` 与 `feature_schema_flat.csv` 覆盖 76 个 flow 特征、23 个历史特征、host 2 维、service 3 维；逐列记录来源、键、单位、缺失（train/val/test/全部）、缺失策略、可用时刻。
- flow 76：来源 raw CICIDS2017 CSV；可用时刻为 flow_end（完整流记录；无部分流快照）；单位按 CICFlowMeter 约定（µs/bytes/packets/count/ratio 等，未逐包复核）；缺失按 train 中位数填补，缺失数已重算并与旧 fit_scope 对照。
- history 23：来源为同段内过去可见窗的同键聚合；键为 ss=(src,service)、ds=(dst,service)、sd=(src,dst)、sh=(src)；可用时刻 window_cutoff；无缺失，未见键默认 0（last_gap=61）；不使用标签。
- 详细缺失/常数/fallback 列见 `feature_schema_flat.csv`；flow 缺失总数：{'all_scored': 1906, 'train': 312, 'val': 1474, 'test': 120}。

## 5. 旧历史 vs 取消标签重置 vs 连续历史（同评分样本与全时段）

同评分样本：704,738 流 / 284 窗，offline 全流归窗，与旧图完全同一流集合。`old` 为旧 selected-only + file/dominant_6/split/gap>5 重置；`selected_nolabel_reset` 仅移除 dominant_6 重置；`full_nolabel` 为全网格连续无标签历史。

| raw 对比 | n流 | 变化列数 | 平均列变化率 | 最大列变化率 | Top列（变化流占比） |
|---|---|---|---|---|---|
| old_vs_selected_nolabel_reset | 704738 | 0 | 0.00% | 0.00% | ss_prev15_count=0.00%; ds_streak=0.00%; sh_prev15_windows=0.00% |
| old_vs_full_nolabel | 704738 | 23 | 40.65% | 74.31% | sh_prev60_windows=74.31%; ss_prev60_count=61.07%; ss_prev60_windows=61.07% |
| selected_nolabel_reset_vs_full_nolabel | 704738 | 23 | 40.65% | 74.31% | sh_prev60_windows=74.31%; ss_prev60_count=61.07%; ss_prev60_windows=61.07% |
| full_label_reset_vs_full_nolabel_same_scored | 704738 | 23 | 22.90% | 74.31% | sh_prev60_windows=74.31%; sh_prev15_windows=47.21%; ss_prev60_count=38.39% |

| 标准化对比（各自 train fit） | n流 | 变化列数 | 平均列变化率 | 最大列变化率 |
|---|---|---|---|---|
| old_std_vs_selected_nolabel_std | 704738 | 0 | 0.00% | 0.00% |
| old_std_vs_full_nolabel_std | 704738 | 23 | 100.00% | 100.00% |
| full_label_reset_std_vs_full_nolabel_std | 704738 | 23 | 100.00% | 100.00% |

全时段（1,481 窗 / 1,821,165 流）：`full_label_reset` vs `full_nolabel` 逐列最大变化率 63.50%，平均列变化率 20.95%；top: sh_prev60_windows=63.50%; sh_prev15_windows=39.46%; ss_prev60_count=36.14%。
在线可见重叠流（排除 pending）：offline vs online 逐列最大变化率 47.81%（n=1821012）；由于在线可见窗/样本不同，这是可用性口径差，不是模型增益。

**样本构成警告**：旧 284 窗只含 attack-dominant 窗；连续历史的全网格含 1,197 个未选窗（以 Normal 为主，且有非 5 类/低流量窗），并且 online 可见集合与 offline 不同。因此 M3 只能在**同一新协议重新训练**后比较，禁止把 `old_vs_new` 特征差异或样本变化当作模型提升；旧 0.6322 只作历史参照。

## 6. 标签无关验证

- 固定切分后置换 y（split manifest 不变）：无标签特征 full/online 哈希一致=True；284 个评分窗图指纹一致=True；y 哈希原=226493f89de9d0be… / 置换=ce9f806652f4b7dd…（确实改变）。
- 反例/诊断：旧式 `full_label_reset` 在 Tue 上随标签主导类变化而改变=True（说明标签重置本身不稳定；已从候选特征中剔除）。
- 在线建图、窗筛选、历史重置、特征计算均不接收 y；阈值不在 M2 范围且未改动。split 是冻结实验元数据，重置按冻结 split epoch 执行；标签变化不重算 split。

## 7. 测试与因果性证据

- 单元测试命令：`.venv/bin/python -B -m unittest tests.p2.test_asof tests.p2.test_split tests.p2.test_graph tests.p2.test_replay -v`，21 项，exit=0，passed=True；输出见 `test_output.txt`，汇总见 `asof_tests.json`。
- 覆盖：首窗/空窗/pending_only、读历史再更新、追加未来不改过去、跨界流无提前信息、固定切分改标签不变、split 重置、旧标签重置反例、细分段恢复=连续、离线/流式逐键对齐（整数精确/浮点 atol=1e-6 预算）、微图角色边数（A→B,B→A,A→A）、空窗/孤立流/自环、G0/G2 边关系。
- 真实数据 as-of（Tue 488 窗 / 445,905 流）：截断 vs 追加未来，offline 比较 107,211 流，int_mismatch=0，float_max=0.00e+00；online 比较 106,854 流，int_mismatch=0，float_max=0.00e+00；跨越截断的流 357 条在截断在线输出中可见 0、完整输出中可见 357；passed=True。
- 离线 vs 流式逐键对齐（Tue）：offline int_mismatch=0，float_max=0.00e+00；online int_mismatch=0，float_max=0.00e+00；passed=True。
- 旧历史复算：与 frozen activity_clock/activity 图 temporal 最大绝对差 2.38e-07（n=704,738，train fit n=201720，frozen n=201720）；旧拓扑/标签/切分对齐不匹配 `{'n_old_flows': 704738, 'n_full_scored_flows': 704738, 'key_set_equal': True, 'src_mismatch': 0, 'dst_mismatch': 0, 'service_mismatch': 0, 'y_mismatch': 0, 'split_mismatch': 0, 'window_mismatch': 0, 'passed': True}`。
- 图接口复算旧图：284 评分窗，hosts/services/flows/legacy边/role计数不匹配 `{'hosts': 0, 'services': 0, 'flows': 0, 'legacy_host_edges': 0, 'legacy_service_edges': 0, 'role_counts': 0}`，host/service 标准化最大差 9.54e-07/9.54e-07，passed=True。

## 8. 拟合范围与分母

- 主 temporal fit：201,720 流（135 train 评分窗）；old fit n=201,720；full train-epoch 备选 fit n=515,863（窗数 366，仅 train epoch）。
- 分母：评分流 704,738 / 评分窗 284；全网格流 1,821,165 / 窗 1,481；旧图流 704,738；旧 fit temporal_n 201,720。
- 未把 val/test 放入任何填补、标准化或词表；`fit_stats.npz` 保存各变体统计，`fit_scope.json` 记录范围与禁止项。

## 9. 反例、限制与未完成项

- **反例**：仅取消 `dominant_6` 重置在 selected-only 上可能零变化（本运行见上表）；标签影响主要来自选窗与全时段 normal/attack 切换；不能只改重置而忽略选窗。
- **无部分流快照**：CICIDS2017 不能提供在线前缀统计，online 模式把未完成流计入 pending 而非构造部分流；若上线提流器能输出部分流，需另建 mode 并重测。
- **时钟**：P0-2 clock 为 schedule-supported，未包级验证；本运行对 frozen 评分窗/旧图复算一致，但物理时区仍标未知。
- **空窗/采集缺口**：无逐分钟采集健康日志；本次 5 会话无空窗，但框架中的 `empty` 仅表示观测零流，不能证明真实无流。
- **跨切分流**：已标记，未静默删除；M3 需预注册 strict 规则（建议排除 `cross_split_online`），否则可能出现跨切分信息。
- **未训练模型**：没有重训、调参或测试模型；旧测试集已被反复查看，仅可作开发回归。无独立终评数据。
- **未完成**：M0/M1（由 lead/其他任务负责）、M3/M4 训练与配对、VM 移植均未执行；G3/G4 未启用。

## 10. M3 应消费的接口与约束

- 推荐主协议：`online_full_nolabel`（全网格、label-free、在线完成流可见、session/timeout/split 重置）；严格评分先排除 `cross_split_online` 与 `pending_online`；同一新协议重训所有基线，不直接沿用旧 0.6322 结论。
- 若 M3 采用 full-grid 训练（含未选 normal 窗），必须用 `full_train_epoch_alt_fit` 重拟合或按 M3 冻结训练折重拟；不能把 train scored-only 统计套到全网格。
- 若先做同评分样本的受控历史消融，使用 `full_nolabel`（offline 全流）与 `old` 对比；报告 full-timeline 结果，避免样本构成变化被当作模型收益。
- 图接口：`build_window_graph` 的 `legacy`/`roles` 关系名、角色数组与节点特征见 `graph_alignment.json` 与 `scripts/p2/graph.py`；G0 直接用 legacy，G2 用 roles（源/目的独立），禁止猜缓存边顺序。

## 11. 复现与哈希

```bash
# 复现到新的 run_id（拒绝覆盖已有目录）
bash results/p2/m2_history_20261230_1023/reproduce.sh <new_run_id>
# 等价直接命令
.venv/bin/python -B scripts/p2/build_stream.py --run-id <new_run_id> --config configs/p2/features.yaml
.venv/bin/python -B -m unittest tests.p2.test_asof tests.p2.test_split tests.p2.test_graph tests.p2.test_replay -v
```

- `manifest.json`：代码/配置/输入 SHA-256、环境、分母、命令、退出码、检查结果、限制；`checksums.txt`：所有产物 SHA-256（含 manifest）。
- 指南哈希：`a4926a5b2050bc12351a4d36e2924ed92fb49776e93d17fed1900c7139be20a9`；运行开始：2026-12-30T10:22:45+08:00；run_id：`20261230_1023`。
- 代码与数据原始路径和哈希见 manifest；本报告数字均可由 `old_vs_new_diff.csv`、`coverage_state.csv`、`asof_tests.json` 与原始缓存重算。

