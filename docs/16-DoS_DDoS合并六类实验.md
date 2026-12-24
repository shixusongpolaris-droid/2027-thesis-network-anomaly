# DoS/DDoS 合并为六类后的正式实验

日期：2026-12-24  
依据：`docs/15-DoS与DDoS命名及源IP口径核对.md`（CICIDS2017 的 flow CSV 只能看到单网关源，无法从拓扑区分 DoS/DDoS）

相关脚本：

- `scripts/_build_6class.py`
- `scripts/_train_6class.py`
- `scripts/_six_class_seeds.py`

相关结果：

- `results/six_class_comparison.csv`（seed 42 单次）
- `results/six_class_seed_summary.csv`（3 seeds 均值±标准差）
- `results/six_class_seed_runs.csv`（逐 seed 明细）
- `results/seven_class_merged_dos_ddos_posthoc.csv`（旧七类模型概率合并的对照）

---

## 1. 合并口径

原七类：

`Normal, Scan, DoS, DDoS, BruteForce, WebAttack, Botnet`

新六类：

`Normal, Scan, DoS/DDoS, BruteForce, WebAttack, Botnet`

映射：

| 原标签 | 新标签 |
|---|---|
| Normal | Normal |
| Scan | Scan |
| DoS | DoS/DDoS |
| DDoS | DoS/DDoS |
| BruteForce | BruteForce |
| WebAttack | WebAttack |
| Botnet | Botnet |

其他东西都没有改：同一批 307 个窗口、212/43/52 切分、731,174 条 flow、76 维 flow 特征、同一套 host/service 构图、同一个 scaler、同一组 GAT 超参数和 seeds `[42, 2027, 3407]`。

合并后若按原始标签统计：

- train：DoS 59,716 + DDoS 88,460 = **148,176** 条 DoS/DDoS flow；
- val：DoSDDoS **125,008**；
- test：DoS/DDoS **31,091**（其中原 DoS 10,640、原 DDoS 20,451）。

---

## 2. 3 seeds 主表

| 模型 | Accuracy | Macro-F1 | Normal F1 | Scan F1 | DoS/DDoS F1 | BruteForce F1 | WebAttack F1 | Botnet F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GAT（plain） | **0.9813±0.0072** | 0.8443±0.0146 | 0.9852 | 0.9828 | **0.9868** | 0.9628 | 0.7708 | **0.3773** |
| XGBoost（plain） | 0.9502±0.0026 | 0.9548±0.0069 | 0.9584 | 0.9984 | 0.9100 | 0.9986 | 0.8856 | 0.9780 |
| XGBoost（weighted） | 0.9603±0.0005 | **0.9550±0.0010** | 0.9670 | 0.9986 | 0.9295 | 0.9988 | 0.8555 | 0.9805 |

逐 seed Macro-F1：

| seed | GAT plain | XGB plain | XGB weighted |
|---:|---:|---:|---:|
| 42 | 0.8367 | 0.9469 | 0.9549 |
| 2027 | 0.8611 | 0.9584 | 0.9541 |
| 3407 | 0.8350 | 0.9592 | 0.9560 |

---

## 3. 和七类结果对比

用本次本机重训的七类 3 seeds 和六类 3 seeds 对比：

| 模型 | 原七类 Macro-F1 | 合并六类 Macro-F1 | 原七类 Accuracy | 合并六类 Accuracy |
|---|---:|---:|---:|---:|
| GAT plain | 0.7417±0.0581 | **0.8443±0.0146** | 0.8886±0.0086 | **0.9813±0.0072** |
| XGBoost plain | 0.9359±0.0021 | **0.9548±0.0069** | 0.9516±0.0016 | 0.9502±0.0026 |

读法：

1. 合并 DoS/DDoS 后，GAT 的 Macro-F1 提高约 **+0.103**，方差也从 0.058 降到 0.015。
2. GAT 的 DoS/DDoS F1 达到 **0.9868**，但 Botnet F1 只有 **0.3773±0.2090**——合并只解决了标签不可辨识问题，没有解决长尾类；GAT 的 Macro-F1 仍低于 XGBoost。
3. GAT 的 Accuracy 高于 XGBoost，是因为它把 DoS/DDoS 大类学得更好；但 Accuracy 会被大类主导，论文主指标仍应看 Macro-F1。

作为对照，把原七类模型输出概率中的 DoS + DDoS 相加再 argmax（不重训），3 seeds 的 GAT Macro-F1 是 0.8402±0.0632；和真正六类重训的 0.8443±0.0146 很接近。这说明结论不是“事后合并概率”碰巧好，重训也没有把优势抹掉。

---

## 4. 结论与写作口径

- **主实验改用六类**：Normal、Scan、DoS/DDoS、BruteForce、WebAttack、Botnet。
- **七类结果放附录/历史记录**：保留与旧版结果、文献的对照，但注明 CICIDS2017 的 DoS/DDoS 在 flow 级源 IP 口径下不可辨识。
- **Do 与 DDoS 的区分**：不要再用 CICIDS2017 做这项比较；后续用 CSE-CIC-IDS2018（10 源→1 目的）或 VM 多源实验。
- **当前主要瓶颈**：GAT 对 Botnet 极不稳定（seed 间 F1 0.19–0.61），应做长尾类/训练稳定性优化；不能只凭 Accuracy 高就说 GAT 更强。
- GAT weighted 的单 seed 结果（Accuracy 0.8230、Macro-F1 0.7156）明显差于 plain，且未跑三 seeds，不作为主结果。
