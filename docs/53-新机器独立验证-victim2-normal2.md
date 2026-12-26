# 新机器独立验证：victim2 + normal2 + 新正常背景 + 新工具 slowhttptest

> 后续：docs/54 的第二台新机器（victim3）复验未通过严格 0 误报（afterglow 误报）；第一轮 0 FP 不稳健，先不冻结。见 [第二轮复验](54-新机器第二轮验证-victim3-afterglow误报.md)。

日期：2026-12-26 22:11–22:34  
目标：按 docs/52 的结论，做一次真正的“换机器”盲测：新 VM、新正常客户端、新正常背景、新攻击工具；只用目标正常流量训练/校准，攻击标签不参与训练和阈值。

## 1. 新机器环境

- **lab-victim2**：从 lab-victim 克隆的新 VM；新 MAC `12:5E:9D:E1:6B:51`，新 IP **192.168.64.5**，hostname `lab-victim2`；
- **lab-normal2**：从 lab-normal 克隆的新正常客户端；新 MAC `12:5E:9D:E1:6B:52`，新 IP **192.168.64.6**；
- 旧 lab-victim / lab-normal 停机，避免同 MAC/IP 冲突；
- 新正常背景：HTTP 80 + HTTP 8080 + iperf3 5201（`lab/normal9_loop.sh`）；
- 攻击仍来自 lab-attacker（192.168.64.3），但 DoS 使用**新工具 slowhttptest 慢 POST**；Scan=nmap，Brute=hydra；
- 所有新 VM 都是 clone 自原 lab 镜像，**不是不同物理网络/不同 OS**，是“同 lab 内的新 VM 实例”。

## 2. 协议

1. **只有正常流量**：在新 victim2 + normal2 上抓 10 分钟（22:11:30–22:21:30）；
   - 11 个 1 分钟窗口、544 个 flow；
   - 窗口 22:11–22:17（7 个）→ 训练；22:18–22:21（4 个）→ 只做阈值校准；
   - 攻击标签不存在于此阶段。
2. **训练并冻结**：
   - 训练 = CICIDS2017 Normal 30,000 + 新机器 Normal train 352；
   - full 99 维 AE + temporal-only 23 维 AE；各 3 seeds；
   - 阈值 = 新机器 calibration 192 个 normal flow 的 99% 分位；
   - 训练完成后**不再改模型/阈值/融合规则**。
3. **之后才发动攻击**（22:29–22:34）：
   - 22:28–22:29 Normal → 22:30 Scan → 22:31 BruteForce → 22:32 DoS（slowhttptest）→ 22:33 Normal；
   - 攻击 flow 只用于最后评估。
4. **评估**：窗口级 OR 融合；flow 级 OR 也报告；另训练 CICIDS-only baseline 作对照。

## 3. 结果

### 新机器攻击窗口（冻结后评估）

| 窗口 | 计划阶段（仅核对） | 流量 | full 均值 | temporal 均值 | full 告警 | temporal 告警 | **OR** |
|---|---|---:|---:|---:|:---:|:---:|:---:|
| 22:28 | Normal | 26 | 0.022306 | 0.000039 | 否 | 否 | 否 |
| 22:29 | Normal | 48 | 0.007708 | 0.000274 | 否 | 否 | 否 |
| 22:30 | **Scan** | 1,084 | 1.153613 | 0.000073 | **是** | 否 | **是** |
| 22:31 | **BruteForce** | 77 | 0.014449 | 0.004961 | 否 | **是** | **是** |
| 22:32 | **DoS（slowhttptest）** | 152 | 0.045238 | 0.013508 | **是** | **是** | **是** |
| 22:33 | Normal | 60 | 0.009707 | 0.000408 | 否 | 否 | 否 |

阈值：full 0.0396753（cal FPR 1.04%）；temporal 0.00149926（cal FPR 0%）。

### 汇总

| 方法 | 窗口 TP/FP/FN/TN | flow OR Recall | flow OR FPR（cal） | Scan | DoS | Brute |
|---|---:|---:|---:|---:|---:|---:|
| **CICIDS Normal + 新机器 Normal 70%（本文）** | **3/0/0/3** | **1.000** | 1.04% | 1.000 | 1.000 | 1.000 |
| CICIDS-only baseline | 2/2/1/1 | 0.1066 | 1.04% | 0.001 | 1.000 | 1.000 |

- full 单独：3 个攻击窗口只报 2 个（Brute 漏），3 个正常窗口 0 误报；
- temporal 单独：3 个攻击窗口报 2 个（Scan 漏），3 个正常 0 误报；
- **OR 融合：3/3 攻击窗口全中，3/3 正常窗口无误报；flow 级 OR 召回 1.0**；
- CICIDS-only：full 全漏；temporal 能抓 DoS/Brute 但 2 个正常窗口误报，OR 只有 2 TP / 2 FP；flow OR Recall 0.1066。

## 4. 结论

> **在我们能做到的最强“换机器”条件下：新 VM（新 MAC/IP）+ 新正常客户端 + 新正常背景（含 iperf3）+ 新 DoS 工具；只用该机器正常流量训练/校准；冻结后攻击 3/3 检出、正常 3/3 无误报。**
>
> 同时 CICIDS-only baseline 不行，说明**目标机器正常流量适应是必要的**；这不是零样本。

## 5. 边界 / 不能过度声称

- 新 VM 是 lab-victim 的 clone（同 OS/同服务配置），normal2 是 lab-normal clone；**同 UTM 共享网络**，不是不同物理网络/完全不同 OS；
- 正常训练只有 7 个窗口（352 flow），校准 4 个窗口（192 flow），攻击 3 个窗口；**小样本**，0 FP 不能保证长期；
- 只测了 1 次，攻击为编排的 benchmark；慢 POST 用了 slowhttptest；未覆盖 WebAttack/Botnet；
- 换更复杂正常背景/更多主机时，仍需再验证；c6 的 iperf3 正常背景在这里通过 OR 融合解决了，但 batch 单模型仍然会漏 ab。

## 6. 文件

- 编排：`lab/run_newmachine_normal.py`、`lab/run_newmachine_attack.py`、`lab/analyze_new_machine.py`
- 训练/评估：`lab/new_machine_eval.py`
- 新正常背景：`lab/normal9_loop.sh`
- 结果：`results/new_machine_validation.json`
- 新机器 pcap/features：`datasets/experiments/vm_lab/new_machine_normal.pcap`、`new_machine_attack.pcap`、`*_predictions.csv`（datasets 被 gitignore）
