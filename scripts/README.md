# 脚本说明

这些脚本是毕设实验的“可复现入口”。它们是从本机 `D:\工作区` 复制过来的，**路径是 Windows 绝对路径**；换电脑后，先修改每个脚本顶部的 `BASE / SRC / OUT / P` 等变量。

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

## 注意

- 先跑 1，再跑 2/3；后面的脚本依赖前面生成的数据。
- `_cross_dataset.py` 依赖 `CICIDS2017_clean` 和 `UNSW_Flow.parquet`。
- `_check_cicids2018_ddos.py` 依赖 4GB 的 CICIDS2018 CSV，运行前确认路径。
- 这些脚本是本机实验版本，不是生产级代码；换机器后先改路径，再用小数据跑通。
