# 级联跨攻击形态独立验证：campaign4（ab 复现）与 campaign5（Slowloris）

日期：2026-12-26 00:06–00:18  
模型：沿用 docs/39 的级联——temporal-only 5-seed 集成先判 DoS，否则用全 99 维 5-seed 集成；两个分支都只用 campaign1（hping SYN DoS）训练。

## 1. 两次新增验证

### campaign4：ab HTTP flood 复现

- t0 00:06:02；Normal/Scan/BruteForce/ab HTTP flood；
- 6,564 条 flow：Normal 1,696、Scan 1,024、DoS/DDoS 3,827、BruteForce 17；
- 零样本（CICIDS 预训练）：static/temporal 都全判 Normal，Macro-F1 0.103；
- c1 训练的模型：
  - 全 99 维：Macro-F1 0.617（DoS F1=0）
  - temporal-only：0.692（DoS F1=1.0，Scan F1=0）
  - **级联：Accuracy 0.9998、Macro-F1 0.9998**（只有 1 条 Scan→Normal）。

### campaign5：Slowloris 慢速 HTTP DoS（新攻击形态）

- t0 00:12:02；Normal/Scan/BruteForce/Slowloris（120 个慢连接，约 45 秒）；
- 2,783 条 flow：Normal 1,622、Scan 1,024、DoS/DDoS 120、BruteForce 17；
- 零样本：static/temporal 都全判 Normal，Macro-F1 0.184；但 static 的 AUROC 0.938、temporal 的 AUROC 0.108（排序有信号，argmax 仍全 Normal）；
- c1 训练的模型：
  - 全 99 维：Accuracy 0.957、Macro-F1 0.555；**Slowloris 120 条全部被误判成 BruteForce**；
  - temporal-only：Accuracy 0.632、Macro-F1 0.690；DoS F1=1.0，但 Scan F1=0；
  - 简单 mean/max 融合：**0.9998**；
  - **级联：Accuracy 0.9996、Macro-F1 0.9998**（只有 1 条 Scan→Normal；Slowloris 120 条全对，BruteForce 17 条全对）。

## 2. 结论

- 级联不只对训练时见过的 hping7→ab 组合有效，对 **新 DoS 形态 Slowloris** 也有效：0.9998，远好于全特征的 0.555；
- 全特征模型把 Slowloris 误判为 BruteForce，说明“慢连接”在 flow 特征上可能像多次短请求；
- temporal-only 负责跨形态 DoS（hping/ab/Slowloris），全特征负责 Scan/Normal/BruteForce，这个分工在新 campaign 上再次成立；
- **标签预算也成立**：只用 campaign1 的 5%（215 条 flow）训练，级联在 c2/c3/c4 的 Macro-F1 都是 0.9996，在 Slowloris c5 为 0.9986；1%（48 条）为 0.846–0.930；50%/100% 为 0.9998/0.9996。
- 注意：Scan 与 BruteForce 的脚本与 campaign2/3 相同；不是跨全新攻击工具的全泛化；campaign5 DoS 只有 120 条 flow，样本小。

## 3. 文件

- 数据：`datasets/experiments/vm_lab/lab_campaign4.pcap`、`lab_campaign5.pcap`、各自 raw/prediction/schedule；
- 结果：
  - `results/lab_campaign4_metrics.json`、`results/lab_campaign5_metrics.json`
  - `results/cross_form_c1_to_c4.json`、`results/cross_form_c1_to_c5.json`
  - `results/cascade_metrics_c4_c5.json`
- 脚本：`lab/run_campaign4.py`、`lab/run_campaign5.py`、`lab/slowloris_lab.py`、`lab/cross_form_c4.py`、`lab/cross_form_c5.py`
