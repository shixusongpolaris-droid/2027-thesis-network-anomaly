# victim6 高正常流量盲测：v2 失败（正常窗 13:12 误报）

日期：2026-12-28 13:00–13:18  
目的：在正常流量较高的新机器上盲测 v2（真正压 high_count 保护）。结果：**3 TP / 1 FP / 0 FN / 1 TN，v2 没有通过严格 0 误报。**

## 1. 环境

- **lab-victim6**：新 MAC `12:5E:9D:E1:6B:59`，新 IP **192.168.64.13**（clone 自 lab-victim2）；
- **lab-normal6**：新 MAC `12:5E:9D:E1:6B:60`，新 IP **192.168.64.14**；
- 高正常流量背景：HTTP 80 + 8080 + iperf3 2M + benign SSH（`normal13_loop.sh`，sleep 0.35）；
- DoS：**slowhttptest** 慢 POST（新组合；与 victim5 的 ab、victim4 的 hping3 不同）；
- 正常 10 分钟：11 窗、599 flow；7 窗训练 373、4 窗校准 226；
- 正常窗口流量：除首窗 7、末窗 46 外，**53–66 flow**（比 victim5 的 32–35 高；都能触发 n≥40 条件）；
- 攻击 capture：13:11–13:16；13:11 warm-up 跳过；13:12 正常；13:13 Scan；13:14 Brute；13:15 slowhttptest；13:16 正常。

## 2. 结果

阈值 0.0343728（cal FPR 1.33%）；`max_normal_window_flows = 66`。

| 窗口 | 阶段（核对） | n | full_frac | high_count | v2 告警 |
|---|---|---:|---:|---:|:---:|
| 13:11 | Normal（warm-up，跳过） | 29 | 0.1724 | 5 | （跳过） |
| **13:12** | **Normal（Scan 前）** | **66** | **0.0758** | **5** | **是（误报）** |
| 13:13 | **Scan** | 1,077 | 0.9508 | 1,024 | **是** |
| 13:14 | **BruteForce** | 83 | 0.1205 | 10 | **是** |
| 13:15 | **DoS slowhttptest** | 157 | 0.6369 | 100 | **是** |
| 13:16 | Normal | 67 | 0.0299 | 2 | 否 |

- **跳过首窗：3 TP / 1 FP / 0 FN / 1 TN**；
- 3/3 攻击窗口全部检出；
- flow recall@thr = **0.9904**；Scan 1.0、DoS 0.9615、Brute 0.5882；
- **但 13:12 正常窗口在攻击开始前就误报**：n=66、full_frac=.0758、high_count=5；v2 的 `high_count≥4` 没有压住。

## 3. 关键判断

- 13:12 是 **攻击前的正常窗口**（Scan 13:13 才开始），不是 afterglow；
- 它是 tcpdump 攻击 capture 的第二个窗口：13:11 是只有 29 flow 的 partial warm-up，13:12 是第一个完整正常窗；
- 正常窗口 n=66，**≥40**，所以这次真正走到了 v2 的 high_count 分支；
- high_count=5 ≥4 → v2 误报；
- 说明：**v2 在正常流量较高时也不稳**；之前 victim5 正常 n 只有 32–35，没测到这一点；
- 另外这也说明：v2 的 0.05 / high_count≥4 门槛和“只跳过 1 个 warm-up”都不够稳。

## 4. 事后检查（不是盲测结论）

如果改成 **跳过前 2 个窗口**（2 窗 warm-up），在 8 个数据集（c6/c7/c8/victim2–victim6）+ victim5 上重新套用 v2：

- 8 个数据集都是 **3 TP / 0 FP / 0 FN**；
- 各数据集前两窗都不是攻击窗口（c6 20:47/20:48、c7 20:53/20:54、c8 21:00/21:01、victim2 22:28/22:29、victim3 23:08/23:09、victim4 10:45/10:46、victim5 11:40/11:41、victim6 13:11/13:12）；
- 所以“2 窗 warm-up”能救 victim6 这个 FP，且不丢现有攻击；
- **但这是看到 victim6 结果后做的，属于 post-hoc；不能当作 v2 通过**；如果要采用，需要：
  - 新的 victim7 盲测；
  - 并且要接受 2 个窗口（约 2 分钟）的启动延迟；若攻击在第二窗就开始，会漏报。

## 5. 当前结论

- **v2 在 victim6 高正常流量盲测失败**：3 TP / 1 FP；
- victim5 的“通过”确实是力度不足（正常 n<40）；victim6 暴露了 high_count 仍挡不住正常高流量；
- 目前不建议冻结；
- 下一步二选一：
  1. **v2.1：2 窗 warm-up**，再找 victim7 盲测；
  2. 继续改判决规则（例如 normal-window calibration 的 full_frac/high_count 分布、top-k 聚合、或对 n 的分层阈值），再用新机器盲测；
- 目前 VMs 保持运行（victim4/victim5/lab-victim/victim6/normal6/attacker 等），未关闭。

## 6. 文件

- 编排：`lab/run_newmachine6_normal.py`、`lab/run_newmachine6_attack.py`、`lab/analyze_new_machine6.py`
- 评估：`lab/new_machine6_candidate_eval_v2.py`
- 正常背景：`lab/normal13_loop.sh`
- 结果：`results/new_machine6_validation.json`
