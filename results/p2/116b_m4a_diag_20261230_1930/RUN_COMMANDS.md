# 116B 复现命令（M4-A 勘误与分类诊断）

在项目根目录执行（只读冻结产物，只写本目录；不训练、不加载权重、不改 docs/116）：

```bash
.venv/bin/python -B results/p2/116b_m4a_diag_20261230_1930/diagnose.py
```

脚本读取：

- `results/p2/m4a_20261230_1640/`：6 个 per-run 预测、3 个 OOF 预测、6 个 result JSON、6 个逐轮日志、6 个检查点/顺序轨迹（仅哈希）、汇总 CSV/JSON；
- `results/p2/m3_20261230_1400/` 与 `configs/p2/m3_*.yaml/csv`：只读校验和/哈希复核；
- 文档 `docs/116`、`docs/117`、`docs/115`、`docs/113`（仅计算哈希/记录引用）；
- 若存在，外部 116A 复核目录 `../毕设复核-116A/` 的 `binary.csv`、`recomputed.csv`（逐项交叉核对，缺失则跳过）。

输出：`confusion_matrices.{csv,json}`、`binary_anomaly_table.{csv,json}`、`scan_probability_fold_b.{csv,json}`、`dos_activity_breakdown.csv`、`epoch_log_summary.csv`、`run_epoch_verification.csv`、`probability_availability.json`、`correction_evidence.json`、`verification.json`、`manifest.json`、`checksums.txt`。

- `verification.json` 逐项记录预期值/实测值/是否通过；任一项失败时脚本退出码为 1。
- `manifest.json` 记录输入/输出 SHA-256、环境、耗时；`checksums.txt` 覆盖除 `manifest.json` 与自身外的全部输出。
- 分析输出在给定输入下确定；`manifest.json` 含时间戳与实测耗时，故不纳入 `checksums.txt`。
