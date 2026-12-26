# 新机器第二轮验证：victim3 + normal3 —— 攻击全中，但正常窗口 afterglow 误报

日期：2026-12-26 22:57–23:15  
目的：独立复验 docs/53 的结论；换新 VM、新正常客户端、新正常背景（无 iperf，含 benign SSH）、换回 ab DoS。结果**没有通过严格的 0 误报标准**，先不冻结模型。

## 1. 新机器环境

- **lab-victim3**：新 MAC `12:5E:9D:E1:6B:53`，新 IP **192.168.64.7**，hostname `lab-victim3`；
- **lab-normal3**：新 MAC `12:5E:9D:E1:6B:54`，新 IP **192.168.64.8**；
- 正常背景：HTTP 80 + 8080 + **benign SSH**（normal3→victim3 每 3 轮一次）；
  - 与 victim2 的 iperf3 背景不同；无 iperf；
- 攻击：nmap Scan、hydra BruteForce、**ab HTTP flood**（与 victim2 的 slowhttptest 不同）；
- 旧 lab-victim/victim2 等停机；新 VM 均为 clone 自 lab-victim/lab-normal 镜像，同 UTM 网络。

## 2. 协议

1. 只采正常流量：10 分钟，11 个窗口，2,091 个 flow；
   - 22:57–23:03（7 窗，1,279 flow）训练；23:04–23:07（4 窗，812 flow）只做阈值校准；
2. 训练：CICIDS Normal 30,000 + victim3 Normal train 1,279；full 99 维 AE + temporal 23 维 AE；3 seeds；
3. 冻结（阈值来自目标 normal cal 99% 分位；没有攻击标签）：
   - full 阈值 0.0105732（cal FPR 1.11%）；
   - temporal 阈值 0.0024429（cal FPR 0%）；
4. 之后才攻击（23:09–23:14）：
   - 23:08 Normal（pre，49 flow，部分窗口）→ 23:09 Normal → 23:10 Scan（612 attack）→ 23:11 BruteForce（17 attack）→ 23:12 DoS ab（3,802 attack）→ 23:13 Normal → 23:14 Normal（末尾 4 flow，部分窗口）；
   - 攻击 5,521 flow。
5. 评估：窗口级 OR 融合；flow 级 OR；另训练 CICIDS-only baseline。

## 3. 结果

### 窗口级（包含首尾部分窗口）

| 窗口 | 阶段（仅核对） | 流量 | full 均值 | temporal 均值 | full 告警 | temporal 告警 | OR |
|---|---|---:|---:|---:|:---:|:---:|:---:|
| 23:08 | Normal（部分窗口） | 49 | 0.020004 | 0.000076 | **是** | 否 | **是（误报）** |
| 23:09 | Normal | 204 | 0.006203 | 0.000596 | 否 | 否 | 否 |
| 23:10 | **Scan** | 822 | 0.845523 | 0.000157 | **是** | 否 | **是** |
| 23:11 | **BruteForce** | 224 | 0.009158 | 0.002704 | 否 | **是** | **是** |
| 23:12 | **DoS（ab）** | 4,010 | 0.023547 | 0.043449 | **是** | **是** | **是** |
| 23:13 | Normal | 208 | 0.004455 | 0.004359 | 否 | **是** | **是（误报）** |
| 23:14 | Normal（末尾部分窗口） | 4 | 0.004387 | 0.003982 | 否 | **是** | **是（误报）** |

### 汇总

| 方法 | 窗口 TP/FP/FN/TN（全部窗口） | 仅完整窗口* TP/FP/FN/TN | flow OR Recall | Scan | DoS | Brute |
|---|---:|---:|---:|---:|---:|---:|
| target-normal adapt | 3/3/0/1 | **3/1/0/1** | 1.0 | 1.0 | 1.0 | 1.0 |
| CICIDS-only baseline | 3/3/0/1 | 3/2/0/0 | 1.0 | 1.0 | 1.0 | 1.0 |

\* 完整窗口 = 排除 23:08（pre-t0 49 flow）与 23:14（末尾 4 flow）两个边界窗口。

- **3/3 攻击窗口都检出**（flow 级 OR Recall 1.0，Scan/DoS/Brute 都是 1.0）；
- 但**正常窗口出现了误报**：
  - 23:08：部分窗口、full 均值 0.0200 > 0.01057；
  - 23:13、23:14：**temporal 分支 afterglow**，均值 0.00436 / 0.00398 > 0.00244，而 full 分支正常；
- 仅看完整窗口：OR 是 **3 TP / 1 FP / 0 FN / 1 TN**，未达到“0 误报”；
- CICIDS-only baseline 的 temporal 也有 afterglow（且更严重：3 个正常窗口都报），full 只报 1 个攻击窗口；OR 完整窗口 3 TP/2 FP；
- target-normal adaptation 比 CICIDS-only 在完整窗口上少 1 个 FP，但**仍没通过**。

## 4. 为什么误报：afterglow + 边界窗口

1. **temporal 特征带历史**：23:12 的 ab DoS 把 15/60 分钟历史里的 ds/ss 计数抬高；23:13、23:14 的 normal flow 虽然本身正常，但它们的 temporal-only 重构误差因**前一个攻击窗口**而升高 → temporal 分支报警；
2. **23:08 是 pre-t0 的部分窗口**（49 flow），full 均值偏高，导致 full 分支误报；这属于采集边界/warm-up 问题；
3. **23:14 只有 4 flow**，也是末尾边界窗口，均值不稳定；
4. 所以第二轮不是“检测不到攻击”，而是**攻击后正常窗口被 afterglow 误报**。这说明第一轮 victim2 的 0 FP 不稳健，**不能冻结模型**。

## 5. 下一步（先不冻结）

1. **先处理 afterglow**：
   - 研究 temporal-only 的 23 维里哪些历史 count 特征导致误报；
   - 试“temporal 历史衰减 / 当前窗口重置 / 攻击后清空历史”等；但都属于模型设计改动；
2. **明确评估边界**：正式验证应预热一轮，并只统计完整窗口，避免 23:08/23:14 这类边界噪声；但 23:13 是完整正常窗口，即使排除边界仍失败，必须解决；
3. **需要再找一台新机器（victim4）** 做第三轮验证；victim3 的结果已经用于诊断，不再是盲测；
4. 在 afterglow 修好前，**不冻结最终模型，不写“换机器 100% 可用”**；
5. 当前可如实写：
   - 第一轮新机器通过；
   - 第二轮攻击 3/3 检出，但正常窗口 afterglow 误报 → 未通过严格复验；
   - 这是比“第一轮成功”更有价值的发现。

## 6. 文件

- `lab/run_newmachine3_normal.py`、`lab/run_newmachine3_attack.py`、`lab/analyze_new_machine3.py`、`lab/new_machine3_eval.py`、`lab/normal10_loop.sh`
- `results/new_machine3_validation.json`
