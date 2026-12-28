# 新机器盲测：victim5 + normal5 —— v2 规则通过，但正常流量偏低

日期：2026-12-28 11:29–11:47  
目的：对 v2 规则（high_count≥4 修正）做新机器盲测；不改阈值/规则。

## 1. 新机器环境

- **lab-victim5**：新 MAC `12:5E:9D:E1:6B:57`，新 IP **192.168.64.11**，hostname `lab-victim5`；
- **lab-normal5**：新 MAC `12:5E:9D:E1:6B:58`，新 IP **192.168.64.12**；
- 新正常背景：HTTP 80 + 8080 + **iperf3 2M** + **benign SSH**（比 victim4 更频繁）；
- 攻击：nmap Scan、hydra BruteForce、**ab HTTP flood**（回到 ab，与 victim4 的 hping3 不同）；
- 10 分钟正常：11 窗、345 flow；7 窗训练（219 flow）、4 窗校准（126 flow）；
- 攻击 capture：11:40–11:45，6 窗口；11:40 为 warm-up 跳过；11:41 正常；11:42 Scan；11:43 Brute；11:44 ab DoS；11:45 正常；
- 攻击 5,047 flow：Scan 1,024、Brute 17、DoS 3,801、Normal 205。

## 2. v2 规则（预注册）

```
high_count = round(full_frac * n)
alert = (n >= 40 and full_frac >= 0.05 and high_count >= 4)
        or (n > 2 * max_normal_window_flows)
```

跳过第一窗口 warm-up；阈值 = 0.0593267（target Normal cal 99% 分位，cal FPR 1.59%）；`max_normal_window_flows = 35`。

## 3. 结果

| 窗口 | 阶段（核对） | n | full_frac | high_count | v2 告警 |
|---|---|---:|---:|---:|:---:|
| 11:40 | Normal（warm-up，跳过） | 33 | 0.0303 | 1 | （跳过） |
| 11:41 | Normal | 32 | 0.0000 | 0 | 否 |
| 11:42 | **Scan** | 1,059 | **0.9669** | 1,024 | **是** |
| 11:43 | **BruteForce** | 52 | **0.1154** | 6 | **是** |
| 11:44 | **DoS（ab）** | 3,836 | 0.0005 | 2 | **是**（n>2×35=70） |
| 11:45 | Normal | 35 | 0.0571 | 2 | 否 |

- **跳过 warm-up：3 TP / 0 FP / 0 FN / 2 TN**；
- 3/3 攻击窗口检出；正常窗口 0 误报；
- flow recall@thr = 0.213（Scan 1.0、Brute 0.353、**DoS 0.0005**）；
  - ab DoS 不是靠 full flow 分数抓的（full_frac 0.0005），而是靠 **n=3836 > 2×35** 的当前窗口流量规模规则；
  - Brute 52 flow 里 high_count=6（full_frac .1154）→ 触发；
- 11:45 正常窗 `full_frac=0.0571`，high_count=2 → 被 high_count≥4 压住；但注意 **n=35 < 40**，所以即使 v1 也不会告警（v1 的 n>=40 条件也不满足）。

## 4. 重要限制

- 这次正常窗 flow 数只有 32–35（normal12 loop 被 iperf/SSH 拖慢），**全部低于 n>=40**；
- 所以 victim5 **没有真正检验 high_count≥4 对高正常流量的保护**；它主要验证了 v2 在“正常流量较低”的新背景/新工具下能过；
- v1 误报来自 live4e 的 47 flow 正常窗（high_count=3）；v2 的 high_count 修正是基于该 live 结果提出的，仍需在 **正常流量 ≥40 的新机器/新背景** 上盲测；
- 目前不能宣布 v2 完全通过所有条件；只能算“victim5 通过，且限制了结论”。

## 5. 当前状态 / 下一步

- `live_monitor.py` 已改成 v2 规则（含 high_count），但**尚未用 v2 重跑 live**；实时看板还是 v1 跑出的 live4e 状态；
- VMs 保持运行：victim4 .9 / normal4 .10 / victim5 .11 / normal5 .12 / attacker .3（UTM 未退出）；
- 下一步：
  1. 用**正常流量更高**的新环境（或增加 normal 流量速率）做 victim6 盲测，验证 high_count 与 n≥40 的正常保护；
  2. 用 v2 重跑 live 攻击，确认看板不再 11:13 式误报；
  3. 再做 20–30 分钟正常流量长测；
  4. 仍不冻结。

## 6. 文件

- 编排：`lab/run_newmachine5_normal.py`、`lab/run_newmachine5_attack.py`、`lab/analyze_new_machine5.py`
- 评估：`lab/new_machine5_candidate_eval_v2.py`
- 正常背景：`lab/normal12_loop.sh`
- 结果：`results/new_machine5_validation.json`
