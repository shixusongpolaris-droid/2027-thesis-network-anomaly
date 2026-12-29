# VM 四分类 leave-one-victim-out 稳健性实验

日期：2026-12-28 22:50–23:04（CPU 约 752 s）  
状态：**4 折完成（victim4/5/6/7）**；victim8 始终完全不参与训练、scaler、类别权重和 mask，保留为原始外部留出目标。  
脚本：`lab/vm_multiclass_lovo.py`；结果：`results/vm_multiclass_lovo.json`。

> **2026-12-29 补充 XGBoost-99 基线（docs/78）**：full 四折 GAT 和 XGBoost 都是 1.0000；1% 四折 GAT **0.9991±0.0016** vs XGBoost **0.9979±0.0033** vs MLP-99 0.9443±0.0644 vs MLP-76 0.8121±0.0835。逐折看，victim4 1% XGBoost 1.0 > GAT 0.9963，victim6 1% GAT 1.0 > XGBoost 0.9922，victim7 打平；XGBoost 的 Brute recall 仅 victim6 为 0.9412。**GAT 仍是总体最好的，但相对 XGBoost 只有非常小且不单调的优势；相对 MLP 基线优势更明显。** 详见 [docs/78](78-VM四分类XGBoost基线.md)。

---

## 0. 结论先行

1. **GAT 的 4 分类结果在四个不同的 held-out victim 上复现**：
   - full 标签：4 折 Macro-F1 全部 **1.0000**；
   - 1% 标签：4 折 Macro-F1 为 **0.9963 / 1.0000 / 1.0000 / 1.0000**，均值 **0.9991 ± 0.0016**；
   - 1% 标签下 **BruteForce recall 四折全部 1.0000**（每折 4 条 Brute 标注、17–34 条测试 Brute）。
2. **“1% 标签下 GAT 对稀有类 Brute 有优势”这次不是 victim8 特例**：
   - 1% 标签下 MLP-99 四折 Macro-F1 = 0.9348 / 0.9997 / 0.8426 / 1.0000，均值 **0.9443 ± 0.0644**；MLP-76 = 0.7452 / 0.9499 / 0.8077 / 0.7457，均值 **0.8121 ± 0.0835**；
   - 最明显的是 victim6 1%：GAT **1.0000** vs MLP-99 **0.8426**（MLP-99 有 100 条 DoS→Brute 误判、2 条 Brute→Normal）；victim4 1%：GAT **0.9963** vs MLP-99 **0.9348**（MLP-99 的 Brute recall 只有 0.5882）。
3. **但 full 标签下 MLP-99 仍然很强**：四折均值 0.9981 ± 0.0019（victim5/6 也是 1.0），所以不能写成“GNN 全面碾压 MLP”。GAT 的优势主要在 **1% 标签、稀有类 Brute、以及 victim4/7 的 full 标签**。
4. **结论仍然只在同一 lab/day/apparatus 内**：这不是 open-world、跨环境或跨工具泛化；victim2/3 没有做 held-out（数据量较小），只做了 victim4/5/6/7 四折。

---

## 1. 实验目的

原 VM 四分类只留出 victim8：

- 训练：c6/c7/c8 + victim2–victim7；
- 测试：victim8（36 窗 / 5,825 flow）；
- full/5%/1% 攻击标签均 Macro-F1 1.0；MLP-99 full 0.9998；1% 标签下 GAT Brute recall 0.941–1.0，MLP-76 只有 0.529。

问题是：**只有一个 held-out target**，无法判断“GAT 四分类好、1% 稀有类优势”是否只是 victim8 特例。本实验用 leave-one-victim-out 检查：

- 换 victim4/5/6/7 当测试目标，GAT 是否仍高？
- 1% 标签的 Brute 优势是否复现？
- MLP-99 / MLP-76 的差距是否复现？

### 无泄漏设计

- **victim8 永远不进任何 fold 的训练、scaler、类别权重或 mask**；原来的 victim8 留出结果不受影响。
- 对每个 fold target：
  - 该 victim 的**全部 capture**（normal、normal_ext、attack、attack_ab）从训练中剔除；
  - 训练 = c6/c7/c8 + victim2–victim7 中除 fold target 以外的全部 capture；
  - target-normal scaler 只用该 fold 的训练 victim 正常流量拟合；
  - 测试 = 该 fold target 的全部 capture。
- 3 seeds：42 / 2027 / 3407；30 epochs；hidden 32、heads 4、lr 3e-3、wd 1e-4、dropout 0.3；与主实验一致。
- 标签预算：**full** 与 **1%**（按已有协议：Normal 全标，Attack 每类 floor 4）；未做阈值调参，直接 flow argmax，窗口按 attack-priority 聚合。
- 基线：**MLP-99**（76 flow + 23 temporal）和 **MLP-76**（flow only），同数据、同 mask、同 seed。

---

## 2. 每折数据

| fold | 留出测试 | 训练窗 / flow | 测试窗 / flow | 测试 Normal/Scan/DoS/Brute | 1% 攻击标签（Brute） |
|---|---|---:|---:|---|---:|
| victim4 | victim4 全部 capture | 145 / 46,863 | 54 / 11,440 | 2,559 / 2,048 / 6,799 / 34 | 357（4） |
| victim5 | victim5 全部 capture | 182 / 52,911 | 17 / 5,392 | 550 / 1,024 / 3,801 / 17 | 398（4） |
| victim6 | victim6 全部 capture | 176 / 51,034 | 23 / 7,269 | 1,280 / 2,048 / 3,907 / 34 | 386（4） |
| victim7 | victim7 全部 capture | 147 / 45,705 | 52 / 12,598 | 3,715 / 2,048 / 6,801 / 34 | 357（4） |

注：训练集始终包含 c6/c7/c8；victim2/3 在所有四折中都在训练侧，没有被 held-out。每折测试 Brute 只有 17–34 条，且 1% 标签只给 4 条 Brute 标签；数字需按小样本看。

---

## 3. 结果

### 3.1 Flow 级 Macro-F1（3-seed 集成）

| fold | full GAT | full MLP-99 | full MLP-76 | 1% GAT | 1% MLP-99 | 1% MLP-76 |
|---|---:|---:|---:|---:|---:|---:|
| victim4 | **1.0000** | 0.9963 | 0.9877 | **0.9963** | 0.9348 | 0.7452 |
| victim5 | **1.0000** | 1.0000 | 0.9893 | **1.0000** | 0.9997 | 0.9499 |
| victim6 | **1.0000** | 1.0000 | 0.9890 | **1.0000** | 0.8426 | 0.8077 |
| victim7 | **1.0000** | 0.9963 | 0.9838 | **1.0000** | 1.0000 | 0.7457 |
| **4 折均值 ± std** | **1.0000 ± 0.0000** | 0.9981 ± 0.0019 | 0.9874 ± 0.0022 | **0.9991 ± 0.0016** | 0.9443 ± 0.0644 | 0.8121 ± 0.0835 |

观察：

- full 标签：GAT 四折全 1.0；MLP-99 也接近满分（0.9963–1.0），GAT 只在 victim4/victim7 有 0.0037 的小优势。
- 1% 标签：GAT 四折 0.9963–1.0，方差极小；MLP-99 掉到 0.8426–1.0，方差很大；MLP-76 为 0.7452–0.9499。
- 1% GAT 唯一的误差在 victim4：1 条 Normal 被判为 Brute（混淆矩阵 `[2558,0,0,1]`），没有漏任何攻击；所以 Macro-F1 0.9963、Brute recall 1.0。
- MLP-99 1% 的失败模式：
  - victim4：Brute recall 0.5882（34 条 Brute 只中 20 条，13 条判 DoS、1 条判 Normal）；
  - victim6：DoS recall 0.974（100 条 DoS→Brute），Brute recall 0.9412（2 条 Brute→Normal）；
  - victim5/7：接近/达到 1.0。

### 3.2 1% 标签下的稀有类 Brute recall

| fold | GAT | MLP-99 | MLP-76 |
|---|---:|---:|---:|
| victim4 | **1.0000** | 0.5882 | 0.0000 |
| victim5 | **1.0000** | 1.0000 | 0.7059 |
| victim6 | **1.0000** | 0.9412 | 0.6471 |
| victim7 | **1.0000** | 1.0000 | 0.0000 |

这四折里，GAT 的 1% 稀有类优势是稳定的；MLP-76 在 victim4/victim7 完全抓不到 Brute，在 victim5/6 也只有 0.71/0.65。  
但注意：每折只有 17–34 条 Brute 测试 flow；victim4 的 34 条里 MLP-99 错 14 条，就足以把 Macro-F1 拉低。

### 3.3 窗口级 attack-priority 准确率（3-seed 集成）

| fold | full GAT | full MLP-99 | full MLP-76 | 1% GAT | 1% MLP-99 | 1% MLP-76 |
|---|---:|---:|---:|---:|---:|---:|
| victim4 | **1.0000** | 0.9815 | 0.8704 | 0.9815 | 1.0000 | 0.9259 |
| victim5 | **1.0000** | 1.0000 | 0.7059 | 1.0000 | 1.0000 | 1.0000 |
| victim6 | **1.0000** | 1.0000 | 0.6957 | 1.0000 | 0.9565 | 0.9130 |
| victim7 | **1.0000** | 0.9808 | 0.8077 | 1.0000 | 1.0000 | 0.8846 |

- full 标签下 GAT 四折窗口准确率都是 1.0；MLP-99 在 victim4/7 各错 1 个正常窗；MLP-76 窗口误报较多（normal false alarm 5–10 个）。
- 1% 标签下 GAT 除 victim4 为 0.9815（1 个正常窗误报）外，其余三折都是 1.0；MLP-99 在 victim6 只有 0.9565；MLP-76 在 0.8846–0.9259（victim5 例外 1.0）。
- 窗口数量很小（17–54 窗），1 个窗口错误就是 2–6 个百分点；不要把窗口级差异夸大。

### 3.4 逐 seed 稳定性

- GAT：
  - full：四折、12 次 seed 全部 Macro-F1 1.0；
  - 1%：victim4 为 1.0 / 0.9963 / 0.9963，其余三折 9 次 seed 全部 1.0；没有 seed 崩塌。
- MLP-99：
  - 1% victim4 seeds 0.9406 / 0.9224 / 0.9289；
  - 1% victim6 seeds 0.8429 / 0.8426 / 0.8426；
  - 1% victim7 seeds 1.0 / 0.9842 / 0.9757；
  - 即 MLP-99 的 1% 结果本身波动大，集成 1.0 不能代表每个 seed。
- MLP-76：
  - 1% 在所有折叠都比 MLP-99 更差；victim4/7 的 Brute recall 为 0。

---

## 4. 解释

### 4.1 复现了什么

- **GAT 四分类多目标稳健性**：victim4/5/6/7 四个 held-out target 上 full 全 1.0，1% 均值 0.9991；说明 victim8 的 1.0 不是唯一目标偶然。
- **1% 标签下稀有类 Brute 优势**：四个 target 的 Brute recall 全是 1.0；MLP-76 在部分 target 完全漏 Brute，MLP-99 在 victim4/victim6 明显掉点。
- **窗口级 attack-priority 稳健**：GAT full 四折都 1.0；1% 除 victim4 为 0.9815（1 个正常窗误报）外其余三折 1.0；MLP-99/MLP-76 在部分 fold 有误报或误判。
- **“1% 标签 + rare class”是四分类线目前最像 GNN 增量证据的部分**：但仍然是同 lab/day、小样本；且 full 标签下 MLP-99 几乎满分。

### 4.2 没有证明什么

- 不是 open-world：目标 victim 仍在同一 lab、同一套攻击工具、同一正常背景生成方式；训练集里包含其他 victim 的同类攻击。
- 不是跨环境/跨数据集；不是新攻击类型。
- 不是“GNN 绝对必要”：full 标签下 MLP-99 四折平均 0.9981，victim5/6 也 1.0；GAT 的优势主要体现在 1% 标签的稀有类。
- **补上 XGBoost-99 后，强表格基线的威胁更大**：full 四折 XGBoost 也 1.0，1% 均值 0.9979 只比 GAT 0.9991 低 0.0012；GAT 相对 XGBoost 不是稳定优势（victim4 1% XGBoost 更高，victim6 1% GAT 更高，victim7 打平）。详见 [docs/78](78-VM四分类XGBoost基线.md)。
- victim2/3 没有 held-out（capture 较小）；victim8 仍是唯一真正外部留出的原始目标。四折 + victim8 共 5 个 target 的结论仍需要更大人群/更多采集才能说“泛化”。
- 1% 标签每类 floor 4；victim 的测试 Brute 只有 17–34 条，1 条变化就能带来明显百分比波动。

---

## 5. 与主结果 / 论文口径的关系

- docs/73 的 victim8 四分类结果（full/5%/1% Macro-F1 1.0）保持不变；
- docs/77 补充的是“多 target 稳健性”，不是替代 victim8；
- 论文中可以写：

> 在 4 个额外 held-out victim 上，full 标签 GAT 四分类 Macro-F1 均为 1.0000；1% 攻击标签下平均 Macro-F1 0.9991，BruteForce recall 均为 1.0；同条件 MLP-99 在 1% 标签下滑到 0.8426–1.0（均值 0.9443），MLP-76 为 0.7452–0.9499。该结果表明 victim8 上观察到的 1% 稀有类优势在其他目标上也能复现，但仍限定在同一实验床/同一天的真实流量。

同时必须保留的边界：

- full 标签下 MLP-99 很强（0.9981±0.0019），不能写“GNN 全面优于 MLP”；
- 目标仍是同 lab/day；victim2/3 未做 held-out；
- 1% 稀有类样本很少；
- 四分类的 job 主要目标仍是“攻击类型识别”，不是异常检测；normal-only 异常检测仍是 VGAE/AE 的边界章节。

---

## 6. 复现

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
.venv/bin/python lab/vm_multiclass_lovo.py \
  --folds 4 5 6 7 --budgets full 1% \
  --seeds 42 2027 3407 --epochs 30 \
  --out results/vm_multiclass_lovo.json
```

- 约 752 s（4 folds × 2 budgets × 3 seeds × GAT + MLP；CPU）。
- 结果 JSON 包括每折 train/test 数据、scaler、每 seed/ensemble 的 flow 级、窗口级、混淆矩阵、每折 headline 和四折 aggregate。
- 本实验**未使用 VM**，只用已有 `datasets/experiments/vm_lab/` 下的 capture CSV；无需重新采集。
