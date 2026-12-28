# 新机器盲测：victim4 + normal4 —— afterglow 候选规则通过

> 后续：live 接入时在 11:13 正常窗口出现 1 次 full_frac=.0638 误报；提出 high_count>=4 的 v2 候选，见 [docs/57](57-实时候选规则验证-高计数修正候选v2.md)。v1 只在离线盲测通过，实时需要 v2 验证。

日期：2026-12-28 10:34–10:52  
目的：按 docs/55 预注册的候选规则，在全新 victim4 上做盲测；不改阈值/规则。

## 1. 新机器环境（victim4）

- **lab-victim4**：新 MAC `12:5E:9D:E1:6B:55`，新 IP **192.168.64.9**，hostname `lab-victim4`；
- **lab-normal4**：新 MAC `12:5E:9D:E1:6B:56`，新 IP **192.168.64.10**，hostname `lab-normal4`；
- 正常背景（新组合）：HTTP 80 + HTTP 8080 + **iperf3 5201** + **benign SSH**；
- 攻击：
  - Scan = nmap；
  - BruteForce = hydra；
  - DoS = **hping3 SYN flood**（新工具，`-S -p 80 -i u5000 -c 3000`）；
- 10 分钟正常流量：11 个窗口，497 flow；7 窗训练（331 flow）、4 窗校准（166 flow）；
- 攻击 capture：10:45–10:50，6 个窗口；其中 10:45 为 warm-up 跳过；10:46 正常；10:47 Scan；10:48 BruteForce；10:49 DoS hping3；10:50 正常。

## 2. 预注册规则（与 docs/55 完全一致）

- full 99 维 AE：CICIDS Normal 30,000 + victim4 Normal train 331；3 seeds；
- `thr` = victim4 Normal calibration 166 flow 的 99% 分位 = **0.0425629**（cal FPR 1.2%）；
- `max_normal_window_flows` = 训练正常窗最大 flow 数 = **57**；
- 规则：

```
alert = (n >= 40 and full_frac >= 0.05)
        or (n > 2 * max_normal_window_flows)
```

- **跳过第一个窗口（warm-up）**；未在 victim4 上调整任何参数。

## 3. 结果

| 窗口 | 阶段（仅核对） | n | full_frac | 规则告警 |
|---|---|---:|---:|:---:|
| 10:45 | Normal（warm-up，跳过） | 48 | 0.1042 | （跳过） |
| 10:46 | Normal | 45 | 0.0222 | 否 |
| 10:47 | **Scan** | 1,077 | **0.9508** | **是** |
| 10:48 | **BruteForce** | 66 | **0.1212** | **是** |
| 10:49 | **DoS（hping3 SYN）** | 3,045 | **0.9852** | **是** |
| 10:50 | Normal | 57 | 0.0351 | 否 |

- **跳过 warm-up 后：3 TP / 0 FP / 0 FN / 2 TN**
- **3/3 攻击窗口全部检出；2/2 正常窗口无误报**
- flow-level full recall@thr = **0.9978**；Scan 1.0、DoS 1.0、Brute 0.4706（Brute 只有 17 条，但窗口 `full_frac=0.1212` 仍触发）；
- warm-up 窗口 10:45 的 full_frac=0.1042 会触发；这正好说明**首窗 warm-up 必须保留**，不能把 warm-up 窗口算作误报或正常命中。

## 4. 结论

- **候选规则在 victim4 盲测通过**：3/3 攻击、0 误报（warm-up 跳过）；
- 这是继 victim2 之后第二个独立新机器通过；victim3 的 afterglow 问题在候选规则下消失；
- 仍然不是“任意机器零样本”；需要目标机器正常流量（10 分钟、7 窗训练 + 4 窗校准）；
- 当前还没有把实时看板切到这个规则；下一步：接实时看板 + 长时间正常流量稳定性测试；**暂不冻结**。

## 5. 边界

- victim4 仍是从既有 lab 镜像 clone（同 UTM 网络），不是不同 OS/物理网络；
- 正常训练 7 窗/331 flow，校准 4 窗/166 flow，样本小；
- 规则中的 `0.05 / n>=40 / 2×max_normal` 仍是设计参数；
- 只测了 1 次 hping3 DoS；还需更多攻击工具/更长正常流量；
- warm-up 窗口本身会误报，所以部署时必须先跑一轮 warm-up 不计入告警；这不是“任意时刻零延迟上线”。

## 6. 文件

- 编排：`lab/run_newmachine4_normal.py`、`lab/run_newmachine4_attack.py`、`lab/analyze_new_machine4.py`
- 评估：`lab/new_machine4_candidate_eval.py`
- 正常背景：`lab/normal11_loop.sh`
- 结果：`results/new_machine4_validation.json`
