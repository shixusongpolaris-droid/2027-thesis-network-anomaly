# VM 四分类 XGBoost-99 基线（victim8 + LOVO）

日期：2026-12-29 09:30–09:32（CPU 约 21 s）  
状态：**victim8 三档 + victim4/5/6/7 LOVO 四折全部完成**；XGBoost-99 与 GAT/MLP 使用完全相同的 target-normal 99 维特征、标签 mask、seeds 和 attack-priority 窗口评估。  
脚本：`lab/vm_multiclass_xgb.py`；结果：`results/vm_multiclass_xgb.json`。

---

## 0. 结论先行

补上 XGBoost 后，VM 四分类的基线明显变强了，结论需要更保守：

1. **victim8（单目标）**：
   - GAT：full / 5% / 1% Macro-F1 均 **1.0000**；
   - **XGBoost-99：1.0000 / 0.9920 / 0.9920**（5%/1% 的 Brute recall 为 0.9412）；
   - MLP-99：0.9998 / 0.9920 / 0.9920；MLP-76：0.9775 / 0.9779 / 0.9157。
   - 在 victim8 上，XGBoost-99 已追平 MLP-99；GAT 只在 5%/1% 标签上领先约 0.008 Macro-F1，full 标签三者都到 ceiling。
2. **LOVO 四折（victim4/5/6/7，victim8 始终不参与训练）**：
   - full：GAT **1.0000±0**，XGBoost **1.0000±0**，MLP-99 0.9981±0.0019，MLP-76 0.9874±0.0022；
   - 1%：GAT **0.9991±0.0016**，XGBoost **0.9979±0.0033**，MLP-99 0.9443±0.0644，MLP-76 0.8121±0.0835；
   - 1% Brute recall：GAT 四折全 1.0；XGBoost victim4/5/7 为 1.0、victim6 为 0.9412；MLP-99 最低 0.5882；MLP-76 在 victim4/7 为 0。
3. **因此**：
   - GAT 仍然是四分类里总体最好的模型；但它相对 **XGBoost** 的优势是**非常小且不单调**的：1% 均值只高 0.0012，full 完全打平；victim4 1% 还是 XGBoost 1.0 > GAT 0.9963，victim5 1% XGBoost 0.9993 < GAT 1.0，victim6 1% GAT 1.0 > XGBoost 0.9922；
   - GAT 相对 **MLP-99 / MLP-76** 在 1% 标签下仍有稳定优势；特别是 MLP-76，多折明显掉点；
   - 所以论文不能写“GAT 明显优于 XGBoost”；更准确是“**GAT 与 XGBoost 同处 ceiling，GAT 只在部分 target/预算有微弱优势；相对 MLP 基线优势更明显**”。

---

## 1. 协议

- 特征：与 GAT/MLP-99 相同，76 raw flow + 23 时序 → 99 维，target-normal z-score（只用训练数据拟合）；
- 标签预算：victim8 做 full / 5% / 1%；LOVO 做 full / 1%；Normal 全标，Attack 每类 5%/1% 且 floor 4；
- seeds：42 / 2027 / 3407；指标为 3-seed softmax 概率平均；
- XGBoost 参数（与项目已有 XGBoost 基线一致）：
  - `multi:softprob`、`num_class=4`、200 rounds；
  - `max_depth=6`、`eta=0.1`、`subsample=0.8`、`colsample_bytree=0.8`；
  - `min_child_weight=1`、`reg_lambda=1.0`、`tree_method=hist`、`nthread=4`；
- 样本权重：sqrt-inverse 类别权重（与 MLP/GAT 相同）；
- 评估：flow argmax → Macro-F1/Accuracy/四类 recall/F1/混淆矩阵；窗口 attack-priority 准确率；
- 无阈值调参；victim8 只用于最终评估；LOVO 每折剔除 target 全部 capture，victim8 永远不参与训练。

---

## 2. victim8 结果

| 标签预算 | 模型 | Macro-F1 | Accuracy | BruteForce recall | 窗口 attack-priority 准确率 |
|---|---|---:|---:|---:|---:|
| full | **GAT** | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| full | **XGBoost-99** | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| full | MLP-99 | 0.9998 | 0.9998 | 1.0000 | 1.0000 |
| full | MLP-76 | 0.9775 | 0.9983 | 0.9412 | — |
| 5% | **GAT** | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| 5% | **XGBoost-99** | 0.9920 | 0.9995 | 0.9412 | 1.0000 |
| 5% | MLP-99 | 0.9920 | 0.9995 | 0.9412 | — |
| 5% | MLP-76 | 0.9779 | 0.9983 | 0.9412 | — |
| 1% | **GAT** | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| 1% | **XGBoost-99** | 0.9920 | 0.9995 | 0.9412 | 1.0000 |
| 1% | MLP-99 | 0.9920 | 0.9995 | 0.9412 | — |
| 1% | MLP-76 | 0.9157 | 0.9981 | 0.5294 | — |

- XGBoost-99 三档都是 **3 seeds 同一结果**（`macro_f1_seed_std=0`）；窗口误报 0；
- 5%/1% 的 XGBoost 与 MLP-99 结果相同（0.9920 / 0.9995 / Brute 0.9412），GAT 在 5%/1% 高 0.008；
- 说明 victim8 在 full 标签下已完全 ceiling，在 5%/1% 下 GAT 与强表格基线只差很小。

---

## 3. LOVO 结果（victim4/5/6/7；victim8 不参与训练）

### 3.1 Macro-F1

| fold | full GAT | full XGB-99 | full MLP-99 | full MLP-76 | 1% GAT | 1% XGB-99 | 1% MLP-99 | 1% MLP-76 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| victim4 | 1.0000 | **1.0000** | 0.9963 | 0.9877 | 0.9963 | **1.0000** | 0.9348 | 0.7452 |
| victim5 | 1.0000 | **1.0000** | 1.0000 | 0.9893 | 1.0000 | 0.9993 | 0.9997 | 0.9499 |
| victim6 | 1.0000 | **1.0000** | 1.0000 | 0.9890 | **1.0000** | 0.9922 | 0.8426 | 0.8077 |
| victim7 | 1.0000 | **1.0000** | 0.9963 | 0.9838 | 1.0000 | **1.0000** | 1.0000 | 0.7457 |
| **均值 ± std** | **1.0000 ± 0** | **1.0000 ± 0** | 0.9981 ± 0.0019 | 0.9874 ± 0.0022 | **0.9991 ± 0.0016** | **0.9979 ± 0.0033** | 0.9443 ± 0.0644 | 0.8121 ± 0.0835 |

### 3.2 1% 标签下 BruteForce recall

| fold | GAT | XGBoost-99 | MLP-99 | MLP-76 |
|---|---:|---:|---:|---:|
| victim4 | **1.0000** | **1.0000** | 0.5882 | 0.0000 |
| victim5 | **1.0000** | **1.0000** | 1.0000 | 0.7059 |
| victim6 | **1.0000** | 0.9412 | 0.9412 | 0.6471 |
| victim7 | **1.0000** | **1.0000** | 1.0000 | 0.0000 |

### 3.3 窗口级（attack-priority）

- XGBoost-99：full 和 1% 四折窗口准确率都是 **1.0000**，正常窗误报 0；
- GAT：full 四折 1.0000；1% 除 victim4 为 0.9815（1 个正常窗误报）外都 1.0；
- MLP-99：1% victim6 0.9565，其余 1.0；full victim4/7 各 0.9815/0.9808；
- MLP-76：窗口准确率明显更低（full 0.6957–0.8704；1% 0.8846–1.0）。

### 3.4 逐 seed 稳定性

- XGBoost-99 1%：
  - victim4 1.0 / 1.0 / 1.0；victim5 0.9993 / 1.0 / 1.0；victim6 0.9922 ×3；victim7 1.0 ×3；
  - victim8 5%/1% 三个 seed 都是 0.9920；
- GAT 1%：
  - victim4 1.0 / 0.9963 / 0.9963；其余三折 9 次 seed 全 1.0；
- MLP-99 1%：
  - victim4 0.9406 / 0.9224 / 0.9289；victim6 0.8429 / 0.8426 / 0.8426；victim7 1.0 / 0.9842 / 0.9757；
- 三者中 GAT 和 XGBoost 都稳定；MLP-99 的 1% 方差大。

---

## 4. 如何解读

### 4.1 相对 XGBoost：GAT 的优势很小

- victim8：full 打平；5%/1% GAT 1.0 vs XGB 0.9920（Δ0.008）；
- LOVO：full 打平；1% GAT 0.9991 vs XGB 0.9979（Δ0.0012）；
- 逐折看甚至不是单调领先：victim4 1% XGB 1.0 > GAT 0.9963；victim5 1% GAT 1.0 > XGB 0.9993；victim6 1% GAT 1.0 > XGB 0.9922；victim7 1% 打平；
- 因而不能写“GAT 在四分类上稳定优于 XGBoost”。如果论文要写，最多是“GAT 与 XGBoost 同处 ceiling，GAT 在部分 target/预算上有微弱优势”。

### 4.2 相对 MLP：GAT 的优势仍在

- 1% 下 MLP-99 四折均值 0.9443（victim6 0.8426），MLP-76 0.8121（victim4/7 Brute recall 0）；
- GAT 在 1% 四折 Brute recall 全 1.0，Macro-F1 0.9963–1.0；
- 但 XGBoost 也把这些 MLP 基线大幅拉开（1% 0.9979），所以“GAT 比 MLP 好”不能直接归因于图结构；强表格模型也能做到。

### 4.3 对“异构图必要性”的影响

- CICIDS 六分类的异构消融仍是“异构图有用”的最强证据；
- VM 四分类补上 XGBoost 后，GAT 相对强基线只有很小优势；这条线更适合作为“**少样本稀有类可行 + 对 MLP 基线有稳定优势**”，而不是“GAT 架构必要性”的主证据；
- 如果论文要强调异构图必要性，应优先放 CICIDS 六分类消融，而不是 VM 四分类。

---

## 5. 边界

- 同 lab/day、同一套攻击工具；不是 open-world/跨环境；
- victim8 与 LOVO victim4/5/6/7 都包含少量 Brute（17–34 条）；1% 每类 floor 4；
- full 标签下 GAT/XGB/MLP-99 都接近 ceiling；任何模型差异都很小；
- XGBoost 仍用 target-normal 99 维特征，不是跨域零样本；
- 没有重新采集数据，没有使用 VM 做新 capture；本实验是离线 XGBoost 训练。

---

## 6. 复现

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
.venv/bin/python lab/vm_multiclass_xgb.py \
  --tasks victim8 lovo \
  --victim8-budgets full 5% 1% \
  --lovo-budgets full 1% \
  --folds 4 5 6 7 --seeds 42 2027 3407 \
  --out results/vm_multiclass_xgb.json
```

- XGBoost 需要仓库 `.tools/libomp/23.1.8/lib`；脚本在 import 失败时会自动带 `DYLD_LIBRARY_PATH` re-exec。
- 总耗时约 21.3 s（CPU 4 线程；3 seeds × 3 + 4 folds × 2 × 3 次训练）。
- 结果 JSON 包含 victim8 与 LOVO 的逐 seed/ensemble 结果、窗口明细、headline、对 GAT/MLP 的只读引用。

## 7. 文件

| 文件 | 说明 |
|---|---|
| `lab/vm_multiclass_xgb.py` | XGBoost-99 victim8 + LOVO 基线脚本 |
| `results/vm_multiclass_xgb.json` | 全部指标与引用 |
| `docs/78-VM四分类XGBoost基线.md` | 本文 |
| `docs/73-vm-multiclass-gnn.md` / `docs/77-VM四分类leave-one-victim-out.md` | 主实验与 LOVO，已加 XGBoost 对照说明 |
