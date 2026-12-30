# P2 strict v2 fold cache｜m2_strict_v2_foldcache_20261230_1326

生成时间：2026-12-30T13:25:10+08:00；feature_version `p2_history_fullgrid_strict_v2`；fold scheme `m3_2fold`。
**无模型训练；本目录为 M3 准备 fold-ready 目标窗图缓存，不构成 M3 结果。**

## 折分配与 OOF

M3 候选 2 折（batch-grouped，未冻结）：fold_a = cb01,03,05,07,09,11（holdout）；fold_b = cb02,04,06,08,10,12。
- 折表 1481 窗：fold_b=1095，fold_a=386。
- 评分隔离后 scored=704,192；OOF 受监督键 **704,192**（不重复 704,192；missing=0、extra=0、duplicate=0）。
- OOF supports：{'Normal': 347698, 'Scan': 36269, 'DoS/DDoS': 304275, 'BruteForce': 13833, 'WebAttack': 2117}；按折：{'fold_a': 227699, 'fold_b': 476493}。
- 旧冻结评分键因跨折/pending 排除丢失 **546** 条；原因：{'invalid_observation': 0, 'pending_online': 0, 'unavailable_no_availability_split': 0, 'cross_split_online': 546}；旧分区：{'train': 213, 'val': 333}；按折：{'fold_a': 251, 'fold_b': 295}。
- 与 v1 固定 3-split 严格键对账：v1 严格键 703,736；交集 **703,667**；v1 有而 OOF 无 **69**（按折 {'fold_a': 39, 'fold_b': 30}，旧分区 {'train': 69}）；OOF 有而 v1 无 **525**（旧分区 {'train': 525}，按折 {'fold_a': 525}）；相对旧冻结评分键丢失 **546**（旧分区 {'val': 333, 'train': 213}）。即 703,667 + 69 = 703,736，703,667 + 525 = 704,192，704,738 − 704,192 = 546。525 条为固定 3-split 下跨切分、m3 折内同折而被 v2 折隔离重新纳入的旧冻结评分键（全部旧 train 分区、fold_a）；69 条为 m3 折间仍跨折的旧键。
- 目标窗：all=301；fold_a: fit=142/aux=159，fold_b: fit=159/aux=142。

## 逐折拟合与图

- `fold_a`：fit 行 476,493；host n=22,049；service n=61,642；supervised train/val=476,493/227,699；payload graphs fit/aux=142/159。
- `fold_b`：fit 行 227,699；host n=31,511；service n=40,259；supervised train/val=227,699/476,493；payload graphs fit/aux=159/142。

## 缓存结构与用法（M3）

- `fold_<h>_graphs_fit.pkl` / `fold_<h>_graphs_val.pkl`：pickle 列表，每个元素为一个目标窗模型输入图：`window_key, session, window_start, epoch, scope, target_order, n_flows, n_hosts, n_services, flow_keys, y(int8; 上下文=-1), supervised(bool; 唯一损失/指标掩码), flow_x(N,99)=[flow76_std(76), temporal_std(23)], temporal_raw/temporal_std(23), flow76_raw/flow76_std(76), host_keys, service_keys, host_x(Nh,2), service_x(Ns,3), host_x_raw, service_x_raw, src_idx, dst_idx, svc_idx, edge_index(legacy: flow->host 2N 边[src;dst]+service N; 含反向), edge_index_roles(G2 角色关系), graph_fingerprint`。
- 标准化特征使用该折 train 分区的 fit 统计（temporal/flow76/host/service），与 `fold_<h>_fit_stats.npz` 一致；上下文节点含全部严格可见流（重复/无标签/未评分），仅 `supervised=True` 节点进入损失/指标；`flow_keys`/`y`/`supervised` 与 `fold_<h>_supervised_{train,val}.csv.gz` 对齐。
- `oof_supervised_manifest.csv.gz`：OOF 受监督节点清单（含 per-fold val 行，`fold` 列；字段与 canonical `prediction_key_manifest.csv.gz` 相同）。
- `fold_table.csv`：session/window_start/fold（覆盖 1481 网格窗）。`target_windows.csv`：每折目标窗清单。
- 复现：`.venv/bin/python -B scripts/p2/strict_v2_fold_cache.py --run-id <NEW_ID>`。

## 检查

| id | 结果 | 检查 | 期望 | 实际 |
|---|---|---|---|---|
| oof_v1_intersection | PASS | OOF vs v1 strict: intersection + v1 lost = v1 keys; intersection + extra kept = OOF keys | {"intersection": 703667, "v1_lost": 69, "extra_kept": 525, "v1_keys": 703736, "o | {"intersection": 703667, "v1_lost": 69, "extra_kept": 525, "v1_keys": 703736, "o |
| oof_lost_vs_frozen | PASS | OOF vs frozen old-scored keys: lost_vs_frozen = frozen - OOF (reconciliation 546) | 546 | 546 |
| oof_kept_eq_scored_after_isolation | PASS | OOF kept keys equal scored rows after fold isolation | 704192 | 704192 |
| oof_manifest_unique | PASS | OOF supervised manifest has one row per OOF key | {"rows": 704192, "unique": 704192} | {"rows": 704192, "unique": 704192} |
| oof_alignment | PASS | OOF manifest vs scored keys: missing/extra/duplicate | {"missing": 0, "extra": 0, "duplicate": 0} | {"missing": 0, "extra": 0, "duplicate": 0} |
| oof_lost_by_reason_sum | PASS | lost frozen-scored keys equal sum of lost-by-reason | 546 | 546 |
| n_folds | PASS | fold count | 2 | 2 |
| target_windows_fit_aux | PASS | per-fold target window counts fit+aux = all targets | {"fold_a": 301, "fold_b": 301} | {"fold_a": 301, "fold_b": 301} |
| supervision_alignment_zero | PASS | per-fold supervised-node alignment zeros | {"fold_a": {"missing": 0, "extra_supervised": 0, "duplicate": 0, "cross_partitio | {"fold_a": {"missing": 0, "extra_supervised": 0, "duplicate": 0, "cross_partitio |
| fit_rows_recomputed | PASS | per-fold fit rows distinct | true | true |
| payload_fold_fold_a | PASS | fold fold_a: payload graphs cover target windows and supervision sums | {"fit_graphs": 142, "aux_graphs": 159, "payload_fit_supervised": 476493, "payloa | {"fit_graphs": 142, "aux_graphs": 159, "payload_fit_supervised": 476493, "payloa |
| payload_fold_fold_b | PASS | fold fold_b: payload graphs cover target windows and supervision sums | {"fit_graphs": 159, "aux_graphs": 142, "payload_fit_supervised": 227699, "payloa | {"fit_graphs": 159, "aux_graphs": 142, "payload_fit_supervised": 227699, "payloa |
| v1_untouched | PASS | v1 1127/1135 checksums unchanged | true | {"1127": true, "1135": true} |
| no_training | PASS | no model training in fold cache | {"training_runs": 0} | {"training_runs": 0} |

