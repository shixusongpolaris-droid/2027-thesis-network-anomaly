# 脚本说明

这些脚本是毕设实验的“可复现入口”。原来的 Windows 版本使用 `D:\工作区` 等绝对路径。
2026-12-24 已把全部脚本改为默认使用仓库内 `datasets/`，统一路径在 `_paths.py` 中，可用环境变量覆盖（`THESIS_DATA_ROOT`、`CICIDS2017_RAW`、`CICIDS2017_CLEAN`、`THESIS_EXPERIMENTS`、`UNSW_PARQUET`、`CICIDS2018_CSV`、`NSL_KDD`）。

> 仓库里的脚本已移除本机 `_pylibs` 路径注入；运行前请先按 `requirements.txt` 安装依赖，或激活虚拟环境。

## 运行顺序

| 顺序 | 脚本 | 作用 | 主要输出 |
|---:|---|---|---|
| 1 | `_clean_cicids.py` | 清洗 CICIDS2017 原始 8 个 CSV | `CICIDS2017_clean/*.csv.gz`、`windows_1min.csv`、`clean_summary.json` |
| 2 | `_build_window_graphs_4class.py` | 建 4 类窗口图 | `window_graphs_4class/*.pt`、`window_split_4class.csv` |
| 3 | `_build_7class.py` | 建 7 类全周窗口图 | `window_graphs_7class/*.pt`、`window_split_7class.csv` |
| 4 | `_friday_baseline.py` | 周五 XGBoost 基线 + 图特征 | `friday_features.csv.gz`、周五指标 |
| 5 | `_train_window_gnn.py` | 多窗口二分类 GNN | `window_gnn/*` |
| 6 | `_train_window_gnn_4class.py` | 4 类窗口 GNN | `window_gnn_4class/*` |
| 7 | `_train_7class.py` | 7 类 GAT / XGBoost | `seven_class/*` |
| 8 | `_seven_class_seeds.py` | 7 类 3 seeds | `seven_class_seeds/*` |
| 9 | `_fusion_7class.py` | GAT embedding + XGBoost 融合 | `seven_class_fusion/*` |
| 10 | `_run_ablation.py` | 结构消融 | `ablation/*` |
| 11 | `_hierarchical_7class.py` | 层次分类 + DoS/DDoS 专家 | `hierarchical/*` |
| 12 | `_temporal_ablation.py` | 静态 vs 时序 | `temporal_ablation/*` |
| 13 | `_threshold_tuning.py` | 二分类阈值校准 | `window_gnn/window_threshold_*` |
| 14 | `_cross_dataset.py` | CICIDS → UNSW 跨数据集 | `cross_dataset/*` |
| 15 | `_nsl_baseline.py` | NSL-KDD 基线 | `external_validation/*` |
| 16 | `_check_cicids2018_ddos.py` | CICIDS2018 DDoS 多源性验证 | `cicids2018_validation/*` |
| 17 | `_prepare_cicddos2019.py` | CIC-DDoS2019 去重、选窗、70/15/15 时间切分 | `datasets/experiments/cicddos2019/*` |
| 18 | `_build_cicddos2019_graphs.py` | 复用 CICIDS2017 特征顺序/scaler 构建 2 类异构图 | `cicddos2019/window_graphs/*` |
| 19 | `_eval_cicddos2019_transfer.py` | 在 CIC-DDoS2019 上验证 CICIDS2017 训练模型 | `cicddos2019_transfer_metrics.*` |
| 20 | `_train_cicddos2019_gnn.py` | 目标域内二分类 HeteroGAT 基线（诊断） | `cicddos2019/gnn_in_domain/*` |
| 21 | `_graph_structure_probe.py` | 从图边构造 16 个结构特征并做 structure-only XGBoost | `graph_structure_features.pkl` |
| 22 | `_graph_structure_probe_ablate.py` | 分特征组检查图结构信号来源 | 终端输出 |
| 23 | `_train_7class_struct_gat.py` | 给 GAT 增加图结构特征后的七类探索 | `seven_class_struct_gat/*` |
| 24 | `_build_6class.py` | 由七类图合并 DoS/DDoS 为六类图 | `window_graphs_6class/*` |
| 25 | `_train_6class.py` | 六类 GAT / XGBoost 单次（seed 42） | `six_class/*` |
| 26 | `_six_class_seeds.py` | 六类 3 seeds | `six_class_seeds/*` |
| 27 | `_train_6class_struct_gat.py` | 六类 GAT + 16 个图结构特征，3 seeds | `six_class_struct_gat/*` |
| 28 | `_train_6class_struct_xgb.py` | 六类 XGBoost + 同结构特征对照 | `six_class_struct_xgb/*` |
| 29 | `_build_temporal_features.py` | 跨窗口 host-service 因果时序特征（23 维） | `window_graphs_7class/temporal_features.pkl` |
| 30 | `_train_6class_temporal_gat.py` | 六类 GAT + 时序特征；可选 `--with-struct` / `--with-host-struct` / `--focal`；`THESIS_SEEDS` 可指定种子 | `six_class_temporal_*_gat/*` |
| 31 | `_train_6class_temporal_xgb.py` | 同时序特征的 XGBoost 对照 | `six_class_temporal_*_xgb/*` |
| 32 | `_eval_6class_temporal_cold_start.py` | 真实历史 vs 无历史输入的冷启动代理评估 | `six_class_temporal_coldstart/*` |
| 33 | `_eval_activity_holdout.py` | 按 episode 严格活动留出（跨活动+跨子类型，排除 Botnet） | `activity_holdout/*` |
| 34 | `_scan_cicddos2019_0112.py` | 扫描 01-12 的标签/分钟计数，选混合窗口 | `cicddos2019_0112/*` |
| 35 | `_prepare_cicddos2019_0112.py` | 从 zip 抽取 01-12 选中窗口的 flow，去重并复核阈值 | `cicddos2019_0112/selected_flows.csv.gz` |
| 36 | `_build_cicddos2019_crossday.py` | 用 03-11 train 拟合 scaler，构建两天 flow/host/service 图 | `cicddos2019_crossday/crossday_window_graphs.pt` |
| 37 | `_build_cicddos2019_crossday_temporal.py` | 两天的因果时序特征（基于所选混合窗口） | `cicddos2019_crossday/temporal_features.pkl` |
| 38 | `_train_cicddos2019_crossday.py` | 03-11 训练，01-12 未见日零样本测试（静态 vs 时序 GAT） | `cicddos2019_crossday/gat_results/*` |
| 39 | `_train_cicddos2019_crossday_family.py` | 跨天 8 类族分类 + 新族开放集测试（GAT 静态/时序） | `cicddos2019_crossday/family_results/*` |
| 40 | `_train_cicddos2019_crossday_family_xgb.py` | 同任务 XGBoost 基线，同源域窗口划分与权重 | `cicddos2019_crossday/family_results_xgb/*` |
| 41 | `_diag_cicddos2019_family_indomain.py` | 目标日 11 类 in-domain 可学性诊断（XGBoost） | `.../family_results/target_indomain_xgb_diagnostic.json` |
| 42 | `_ablate_6class_hetero.py` | 最终六类时序 GAT 的异构图/边类型/共享参数/MLP 消融，3 seeds | `six_class_hetero_ablation/*` |
| 43 | `_scan_cicids2018_improved.py` | 扫描完整 improved CICIDS2018 的日/分钟标签计数与 Botnet 窗口可行性 | `cicids2018_improved/*` |
| 44 | `_prepare_cicids2018_botnet.py` | 抽取 2018 Friday-02-03 的 317 个 Botnet+Normal 窗口并按 76 维映射 | `cicids2018_improved_botnet/selected_flows.parquet` |
| 45 | `_build_cicids2018_botnet_graphs.py` | 构建 317 个 flow–host–service 图，按时间 70/15/15 | `cicids2018_improved_botnet/window_graphs.pt` |
| 46 | `_build_cicids2018_botnet_temporal.py` | 2018 Botnet 窗口的 23 个因果时序特征 | `cicids2018_improved_botnet/temporal_features.pkl` |
| 47 | `_train_cicids2018_botnet_gat.py` | 2018 Botnet+Normal 静态/时序 GAT 训练与审计 | `cicids2018_improved_botnet/gat_results/*` |
| 48 | `_train_cicids2018_botnet_gat_noport.py` | 端口隐藏版（无 service 节点/端口时序）GAT 复训与 C2 IP 审计 | `cicids2018_improved_botnet/gat_noport_results/*` |
| 49 | `_scan_ctu13.py` | CTU-13 13 个场景的分钟级 Botnet/Background/Normal 计数 | `CTU13/*` |
| 50 | `_prepare_ctu13_pilot.py` | CTU-13 跨家族切分并抽取 300/121/312 窗口的 flow | `CTU13_pilot/selected_flows.parquet` |
| 51 | `_build_ctu13_pilot_graphs.py` | CTU-13 pilot 58 维 flow 特征与 flow-host-service 图 | `CTU13_pilot/window_graphs.pt` |
| 52 | `_build_ctu13_pilot_temporal.py` | CTU-13 pilot 因果时序特征（场景内） | `CTU13_pilot/temporal_features.pkl` |
| 53 | `_train_ctu13_pilot_gat.py` | CTU-13 pilot 静态/时序 GAT，3 seeds | `CTU13_pilot/gat_results/*` |
| 54 | `_train_ctu13_pilot_xgb.py` | CTU-13 pilot XGBoost 基线，3 seeds | `CTU13_pilot/xgb_results/*` |
| 55 | `_build_ctu13_pilot_struct_features.py` | CTU-13 pilot 16 个窗口内图结构特征 | `CTU13_pilot/graph_structure_features.npy` |
| 56 | `_train_ctu13_pilot_xgb_struct.py` | CTU-13 图结构强基线：struct-only / flow+struct / +temporal | `CTU13_pilot/xgb_struct_results/*` |
| 57 | `_train_ctu13_pilot_gat_struct.py` | CTU-13 GAT 加同样 16 个结构特征的复验 | `CTU13_pilot/gat_struct_results/*` |
| 58 | `_build_6class_timeexpanded_graphs.py` | 六类时间扩展异构图（当前+前 1 窗，共享 host/service） | `timeexpanded_6class/*` |
| 59 | `_train_6class_timeexpanded_gat.py` | 时间扩展 GAT K=1（76 flow，前窗无标签上下文） | `six_class_timeexpanded_gat/*` |
| 60 | `_train_6class_timeexpanded_temporal_gat.py` | 时间扩展 GAT K=1 + 23 时序特征 | `six_class_timeexpanded_temporal_gat/*` |
| 61 | `_build_6class_timeexpanded2_graphs.py` | K 可调（K=2/3）时间扩展六类图 | `timeexpanded2_6class/*`、`timeexpanded3_6class/*` |
| 62 | `_train_6class_timeexpanded2_gat.py` | 时间扩展 GAT K=2，3 seeds | `six_class_timeexpanded2_gat/*` |
| 63 | `_train_6class_timeexpanded3_gat.py` | 时间扩展 GAT K=3，seed42 pilot | `six_class_timeexpanded3_gat/*` |
| 64 | `_build_6class_temporal_edges_graphs.py` | 显式时序边：前窗 host/service 副本→当前节点 | `temporal_edges_6class/*` |
| 65 | `_train_6class_temporal_edges_gat.py` | 显式时序边 GAT，3 seeds | `six_class_temporal_edges_gat/*` |
| 66 | `_train_6class_temporal_edges_temporal_gat.py` | 显式时序边 + 23 时序特征，seed42 pilot | `six_class_temporal_edges_temporal_gat/*` |
| 67 | `_fuse_6class_gat_xgb.py` | 时序 GAT 5-seed 与 XGBoost 强基线 3-seed 概率融合，val 选 α | `six_class_gat_xgb_fusion/*` |
| 68 | `_lab_flow_columns.py` | cicflowmeter 输出列 → CICIDS2017 76 特征顺序映射 | `lab/analyze_campaign.py` 使用 |

## 注意

- 先跑 1，再跑 2/3；后面的脚本依赖前面生成的数据。
- `_cross_dataset.py` 依赖 `CICIDS2017_clean` 和 `UNSW_Flow.parquet`。
- `_check_cicids2018_ddos.py` 依赖 4GB 的 CICIDS2018 CSV，运行前确认路径。
- 这些脚本是本机实验版本，不是生产级代码；换机器后先改路径，再用小数据跑通。
- 当前 macOS 环境中 XGBoost 需要 `DYLD_LIBRARY_PATH` 指向 `libomp`；完整的环境和数据路径见 `docs/12-本机数据恢复与运行记录.md`。
- `_train_7class_struct_gat.py` 依赖 `_graph_structure_probe.py` 生成的 `window_graphs_7class/graph_structure_features.pkl`。
- 六类实验需先运行 `_build_7class.py`，再跑 `_build_6class.py`；其余流程与七类相同。
- 时序实验须先运行 `_build_temporal_features.py`；正式主结果使用不带结构扩展和 Focal 的普通 CE。
