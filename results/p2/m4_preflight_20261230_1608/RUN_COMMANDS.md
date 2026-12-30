# M4 预检运行命令（114C / run m4_preflight_20261230_1608）

在项目根目录 `/Users/polaris/项目/2027-thesis-network-anomaly` 执行；均只读冻结材料，训练次数 0。

## 0. 114C 既有四程序（参考实现；若直接运行 quickcheck.py 会在 114C 目录新增时间戳目录）
.venv/bin/python -B ../毕设执行调整-114C/quickcheck.py
# 或逐一只读复跑（本轮结果在 existing_checks/）
.venv/bin/python -B results/audit_114/clock_check.py
.venv/bin/python -B results/audit_112/verify.py
.venv/bin/python -B results/audit_112/preflight.py
.venv/bin/python -B ../毕设独立复核-114B/timeline.py

## 1. M4-A 输入/顺序/负例 + 冻结基线
.venv/bin/python -B scripts/p2/m4_preflight/run_preflight.py
# 分步：
.venv/bin/python -B scripts/p2/m4_preflight/frozen_baseline.py
.venv/bin/python -B scripts/p2/m4_preflight/input_checks.py
.venv/bin/python -B scripts/p2/m4_preflight/input_checks.py --run-negative-tests

## 2. 时钟证据
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/clock/verify_clock.py

## 3. 评分/可比性表（不复跑 30 份模型推理）
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/verify_raw_scoring.py
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/verify_groups.py
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/build_comparability.py
.venv/bin/python -B results/p2/m4_preflight_20261230_1608/scoring/assemble_report.py

## 4. 独立复核（复核者范围）
.venv/bin/python -B results/audit_115/verify.py
