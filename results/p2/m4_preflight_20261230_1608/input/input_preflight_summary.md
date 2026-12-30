# M4 预检：冻结 M3 基线、输入等价、训练顺序与内存负例（机器生成摘要）

- 运行目录：`results/p2/m4_preflight_20261230_1608/input/`；生成时间：2026-12-30T16:12:36+08:00；总用时：52.03s。
- 范围：114C §2.2 新候选输入/顺序一致性与负例；**不训练、不拟合模型、不重跑 M3、不修改冻结 M3 脚本/配置/协议/prepared/运行目录**。
- 本范围结论：**通过，无阻塞**。时钟解释、评分覆盖与可比性表由 115 的其他部分给出；本文件不代替 115 的整体结论，也不构成训练 GO。

## 1. 冻结 M3 基线（只读核验）

- `frozen_baseline.py` 共 **91/91** 项检查通过（失败 0）；负例后再次运行仍为 91/91 通过，`frozen_paths_and_hashes` 完全一致（**冻结文件在预检前后未变化**）。
- 运行目录校验：`checksums.txt` **449/449** 项哈希与大小全部匹配；`prepared_checksums.txt` **11/11** 匹配（含 2 个约 515 MB 的 prepared pkl）；`manifest.json`、`prepared_manifest.json`、协议、折表哈希均匹配，且与 16:01 基线快照一致。
- 7 个 M3 执行源码哈希（m3_train / m3_models / m3_features / m3_metrics / m3_common / m3_prepare / m3_folds）均与 M3 manifest、prepared manifest、配置记录一致：`m3_train.py` `52af8e4166d711be…`、`m3_models.py` `161f7f31bce8a8a2…`、`m3_features.py` `d1103e1ecc52a75b…` 等。
- 45 份 OOF 预测 parquet：**45/45** 哈希与 `checksums.txt` 一致，元数据均为 **704,192 行 / 16 列**（schema 一致），总大小 616,250,782 字节。
- 18 份复用参考权重（C0-GAT、C1-shuffle、C4-zero-service-attrs × 2 折 × 3 种子）：**18/18** 路径存在、哈希一致、非 Git-LFS 指针、为 torch zip 格式；总大小 6,531,354 字节。90 份 logs、90 份 results、90 份 per-run 预测、90 份 checkpoints 全部在清单内且哈希匹配；18 个参考 run 的 log/pred/checkpoint 哈希、日志行数、best epoch 与 run JSON 一致。
- 透明说明：`checksums.txt` 由 `m3_regenerate_checksums.py` 于 14:48 重生成（原始坏文件无备份，113 审计 WARN）；本次仅只读重算现有 449 项并全部通过，未改写任何冻结文件。

## 2. 新候选 M4-A 与下一批矩阵

- 新候选 ID：**`M4A-zero-service-attrs-shuffle`**；parent `C0-GAT`；`model=gat`、`input=full99`、`loss=ce`、`selector=pooled`、`training_order=shuffle`、`service_view=zero_attrs`；`folds=[fold_a, fold_b]`、`seeds=[42, 2027, 3407]`、**6 runs**。
- 单因素关系：vs C0 改变 `[training_order, service_view]`；vs C1-shuffle 仅 `[service_view]`；vs C4-zero-service-attrs 仅 `[training_order]`。即 M4-A 是 C1/C4 两因素的 2×2 缺失格：
  - `baseline × fixed = C0-GAT`；`baseline × shuffle = C1-shuffle`；`zero_attrs × fixed = C4-zero-service-attrs`；`zero_attrs × shuffle = M4A`。
- 下一批矩阵：仅 M4-A，首轮先跑 seed 42 两折（2 次，计入总数），回放核对后再跑其余 4 次（seed 2027/3407 × 两折）；复用 C0/C1/C4 的 18 份权重与 9 份 OOF（只读、不重训参考）；**M4-B 未启动**（预算待同协议异构对照确定，不沿用 42 次总数）。
- 新配置：`configs/p2/m4_preflight/m4a_preflight.yaml`（SHA-256 `4d8dd5f6c40ad15c3b10d6fcc2bbc22c037526171bb9185861a243c0de4cfac6`），JSON 镜像 `m4a_preflight.json`（SHA-256 `2ad8ef7c80e0ff1bc7305b6d2aad84af05a0d7c096821deb0f0b300a0bd2a34c`）。新代码仅在 `scripts/p2/m4_preflight/`（哈希见 `input_manifest.json`）。M3 冻结注册表未改（仍 15 候选，M4-A 不在 `CANDIDATE_BY_ID` 中）。

## 3. 无训练输入等价

- 比较范围：每折首/中/尾目标窗（fit、val 各 3 个）+ 延后可用图 181（共 **13** 个 spot 窗口）做逐数组精确比较；并对全部 **301 个唯一目标窗 × 2 折 = 602 个折-窗实例 × 4 候选 = 2,408 个 view** 计算逐窗 digest。
- `flow_x`：**2,408/2,408** 为 float32、99 维，且与 `[flow76_std(76), temporal_std(23)]` 逐元素完全相等；`flow76` 与 23 维 history 与 prepared 精确相等；`flow_x` 非有限值 0。
- 监督/标签/键：`supervised` 掩码、真实标签 `y`、`flow_keys`、activity/batch code 与 prepared 精确相等；4 候选间 0 差异。OOF 对齐（C0-GAT 的 val）：**704,192** 键（fold_a 227,699 / fold_b 476,493），missing/extra/label mismatch = **0/0/0**，类别支持与 OOF manifest 一致。
- 边与图结构：`edge_index`（4 个关系）、总边数、各关系边数、`host_x`、service 节点数、service keys、service 边、23 维 history 在 4 候选间完全一致；**M4-A 相对 C4 仅改变训练顺序（同为服务属性置零），相对 C1 仅改变 service_view**；4 候选的 flow/edge/history/labels 完全相同。
- service_x：C0/C1 等于 prepared baseline service_x；C4/M4A 为 `[S,3]` 全零；service 节点数、service keys digest、service 边、history 与 C4 相同（置零不删服务身份/连边/历史）。C4/M4A 的 `edges_digest`、`history23_digest`、`service_keys_digest`、`n_services` 均等于 C0（各 602/602 窗口）。
- 全窗口 digest 比较：**0 mismatch**（602 个折-窗实例 × 18 个核心字段 + service_x 规则）；核心输入指纹（不含 service_x）4 候选在每折/每 scope 相同；完整输入指纹 C0=C1、C4=M4A，baseline 与 zero_attrs 仅 service_x 不同：

| 折/scope | 窗数 | core 指纹(C0=C1=C4=M4A) | full 指纹(baseline) | full 指纹(zero_attrs) |
|---|---:|---|---|---|
| fold_a/fit | 142 | `ec56c610a58f45a1…` | `de84a26da9c842b8…` | `51233d688089b05a…` |
| fold_a/val | 159 | `157819c4e4c0e026…` | `b9069b6beb1cd0c0…` | `ddf5cc4cc2f8b02c…` |
| fold_b/fit | 159 | `d5fe1d3e411219fc…` | `d091dff03a42cfc7…` | `cbd787ea1144a3b5…` |
| fold_b/val | 142 | `a482cd9cf41d2207…` | `2b4dc3581ebf6724…` | `b8f1c9acac057bfc…` |

- 验证图顺序：**16/16** candidate-fold-scope 的 fit 与 val 均按 `target_order` 升序、等于 prepared 顺序，未被 shuffle。逐窗 digest 见 `window_digests.csv`（2,408 行）。

## 4. 训练顺序计划（M3 公式只读复现）

- 公式（只读复现自 `scripts/p2/m3_models.py::train_torch_candidate`，源码字符串存在性已校验）：`fixed → np.arange(n_train, dtype=np.int64)`；`shuffle → np.random.RandomState(seed*100000 + epoch).permutation(n_train)`；run 开始时 `random.seed / np.random.seed / torch.manual_seed` 重置。M3 `_prepare_items` 按 `target_order` 排序后，训练循环再按计划索引取图。
- 计划数：4 候选 × 2 折 × 3 种子 × 首 2 epoch = **48**。
- **48/48** 为完整置换（n 个唯一索引，覆盖 0..n-1，无重复/遗漏）；**48/48** 训练目标图集合与 canonical 相同（每轮不重不漏）；**48/48** 验证顺序 fixed。
- C1-shuffle 与 M4-A 首两轮：**12/12** 比较的 index-order 与 target-order digest 完全一致；C0 与 C4 fixed：12/12 一致；shuffle 与 fixed 不同：C1 12/12、M4-A 12/12。
- 历史冻结：**48/48** 计划的逐图 history digest 与 prepared 相同；**48/48** multiset digest 与 canonical 相同；24/24 fixed 的有序 history digest = canonical；24/24 shuffle 仅改变处理顺序（24/24 有序 digest 变化、0 个恒等置换），历史未重算。
- 逐位置计划与 digest 见 `order_plans.csv`（7,224 行）；摘要见 `input_checks.json` → `order_summary`。

## 5. 内存副本负例（CLI 退出码）

| 负例 | 注入 | 期望 exit | 实际 exit | 实际错误（或通过说明） | 结果 |
|---|---|---:|---:|---|---|
| delete_delayed_availability_graph | `drop_delayed_graph` | 非零 | 1 | C0-GAT/fold_a/fit: expected 142 graphs / n_supervised=train 476493, actual 141 graphs / 461888; support mismatch=-14605; missing expected target_order=[181] window_key=['Wed\|2017-07-05 10:56:00']; extra=[]; expected graph remains in fro... | PASS |
| swap_supervised_label | `swap_label` | 非零 | 1 | M4A-zero-service-attrs-shuffle/fold_a/fit target_order=181 window_key=Wed\|2017-07-05 10:56:00: label mismatch (2 nodes); first at flow key=('Wed', 243190) expected y=2 actual y=0 supervised=True | PASS |
| swap_supervised_row_key | `swap_key` | 非零 | 1 | M4A-zero-service-attrs-shuffle/fold_a/fit target_order=181 window_key=Wed\|2017-07-05 10:56:00: row key mismatch at position 0: expected key=('Wed', 243190) actual key=('Wed', 243317) (expected y at that position=2, actual y=2, supervise... | PASS |
| storage_order_only | `storage_order_reverse` | 0 | 0 | （通过，无错误；存储顺序恢复为 canonical） | PASS |
| validation_order_shuffled | `val_order_shuffled` | 非零 | 1 | C0-GAT/fold_a/val: validation order must be fixed (sorted by target_order) and not shuffled; expected 159 graphs, actual 159; first order mismatch at position 0: expected target_order=0 actual=278; set_equal=True | PASS |
| wrong_training_shuffle_seed | `wrong_shuffle_seed` | 非零 | 1 | training order mismatch: M4A-zero-service-attrs-shuffle/fold_a/seed=42/epoch=1: shuffle M3 formula np.random.RandomState(int(seed) * 100000 + int(epoch)).permutation(n_train) gives index_order_digest=937b77568bf8d20a..., planned index_or... | PASS |

- (a) 延后可用目标图：**fold_a fit target_order=181**（`Wed|2017-07-05 10:56:00`），原始 CSV 元数据按冻结 `correct_raw_time` + `compute_availability` 独立核验 **10,095** 条延后流（`avail_window > flow_start_window`，全部 `avail_window=目标窗`），与 `target_windows.csv` 的 `n_delayed=10,095` 完全一致；其中监督流 10,095 条。从内存副本删除该图后，检查报 expected 142 / actual 141、missing `[181]`、support mismatch `-14,605`（`n_supervised_train` 476,493 → 461,888），且 expected graph remains=yes。
- (b) 交换 M4A 图 181 的两个监督记录标签：报 label mismatch（2 节点；首个键 `('Wed', 243190)`）；交换两监督位置的 `flow_keys`：报 row key mismatch（位置 0）。类别支持计数可不变，检查仍以键→标签逐项比对失败。
- (c) 仅存储顺序：fit/val 图列表逆序后经 `build_view_pair` 按 `target_order` 恢复；exit 0，`window_digests.csv` 全部 **2,408** 行、21 列与 canonical 完全相同。
- (d) 验证顺序打乱：fold_a val 视图逆序；exit 1，首个位置 expected 0 / actual 278，明确报 validation order 必须 fixed 且未 shuffle。
- 额外顺序负例：M4-A 使用错误 shuffle 种子（`seed*100000+epoch+1`）；exit 1，报 training order mismatch 并给出 M3 公式/C1 digest 差异。
- 所有注入仅在内存副本/视图中；`negative_tests.json` 记录 expected、actual error、exit code；负例前后冻结基线哈希一致。

## 6. 复用范围与 113A/114B 回放证据

- 7 个 M3 代码哈希全部未变（含 `m3_models.py`、`m3_features.py`、`m3_train.py`、`m3_common.py`），**输入/模型入口未变化**；M4-A 复用 M3 `load_prepared_data` / `build_view_pair` / `graph_to_model_view`，未新建历史引擎、未改 M3 注册表。
- 因此 **113A/114B 的权重重放证据适用**：
  - 113A：加载 C4-zero-service-attrs、C0-GAT、C2-activity-equal 共 **18 份**冻结权重，调用项目模型与特征接口回放；逐键最大概率误差 **0.0**、类别翻转 **0**（`results/audit_113a/replay.txt`）。
  - 114B：5 个配置共 **30 份**权重只推理回放（C4-zero-service-attrs 见 `full.txt`；C0-GAT、C1-shuffle、C2-activity-equal、C0-MLP99 见 `compare.txt`）；704,192 条逐键匹配、类别翻转 0（`../毕设独立复核-114B/full.txt`、`compare.txt`）。
- 引用证据文件哈希：`113A replay.txt` `4111228ed890119b…`；`114B full.txt` `397d51fdfde04845…`；`114B compare.txt` `b40055105e41dfca…`。
- 若上述入口任一哈希变化，受影响折需先用旧权重复放；本次未变化，故无需新增回放。本预检自身不对 90 份权重重新推理（113A/114B 已覆盖目标类，本次核验路径/哈希/日志/元数据）。

## 7. 边界、冲突与未做

- 未训练、未拟合模型、未重跑 M3、未改冻结 M3 脚本/配置/协议/prepared/运行目录；未写 `docs/115`。只在 `scripts/p2/m4_preflight/`、`configs/p2/m4_preflight/` 新增文件，输出只在 `results/p2/m4_preflight_20261230_1608/input/`。
- 本摘要仅覆盖 114C §2.2 的输入/顺序/负例与 M3 冻结基线；时钟解释（任务 §2.1）与评分/可比性表（任务 §2.3、§3）由 115 其他部分给出，本文件不替其下结论。本范围**无阻塞**。
- 跨折说明：同一目标窗在两折分别用各自训练折统计量标准化（fold_a 用 fold_b 拟合，fold_b 用 fold_a 拟合），因此不要求跨折特征逐位相等；已验证两折目标窗集合互补、同一折 fit/val 不相交、共 301 个唯一窗。
- 延后流核验复用冻结时钟规则与原始 CSV，仅核验图 181，未重跑全量历史；历史冻结性由 prepared 哈希、逐窗 digest 与 M3 代码未变共同支持。
- 与现有记录无冲突；前次审计的 `checksums.txt` 重生成 WARN 仍保留为透明记录。

## 8. 复现命令与机器可读产物

```bash
.venv/bin/python -B scripts/p2/m4_preflight/run_preflight.py
# 等价分步：
.venv/bin/python -B scripts/p2/m4_preflight/frozen_baseline.py
.venv/bin/python -B scripts/p2/m4_preflight/input_checks.py
.venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --run-negative-tests
```

- 机器可读：`input_checks.json`、`order_plans.csv`、`window_digests.csv`、`delayed_flow_evidence.json`、`frozen_baseline.json`、`frozen_baseline_after.json`、`negative_tests.json`、`input_manifest.json`、`hashes.txt`。
- 复现命令记录于 `input_manifest.json`；所有新增配置/代码/输出哈希见 `input_manifest.json` 与 `hashes.txt`。
