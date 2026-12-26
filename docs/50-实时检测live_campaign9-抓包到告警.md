# 实时检测：campaign9 从 tcpdump 到 VM 看板告警

日期：2026-12-26 21:45–21:50  
目标：把“回放”升级为**实时**：VM 现场抓包 → 1 分钟窗口 → 99 维特征 → AE 打分 → VM 内 Tk 看板实时更新/报警。

## 1. 架构

```
lab-victim (VM):
  tcpdump -G 60 -w /tmp/live_cap/live_%Y%m%d_%H%M%S.pcap
       │  每分钟一个 pcap
       ▼
宿主机检测器 lab/live_monitor.py:
  scp 当前窗口 pcap → .venv-lab/cicflowmeter → flow
  → 76 flow + 23 causal temporal（与 analyze_campaign 相同）
  → 3-seed AE（live_ae_state.pt）→ 窗口均值
  → 写 live_state.json 到 VM
       ▼
lab-victim (VM) Tk 看板 lab/vm_live_dashboard.py:
  每 500ms 轮询 live_state.json → 更新卡片/图/表/告警
```

说明：

- **抓包在 VM 内**、**界面在 VM 内**（`lab-victim` Xfce 全屏 Tk）；
- **特征计算 + AE 推理在宿主机**（VM 里没有 torch/cicflowmeter，网络安装太慢；宿主机不提供 Web 端口，只跑检测进程）；
- 宿主机 8765 服务保持停止；没有浏览器。

## 2. 模型与阈值

`lab/train_live_ae.py` 保存 `live_ae_state.pt`：

- 训练：CICIDS2017 Normal 30,000 + campaign8 Normal 70%（853 条）；3 seeds；
- 校准：campaign8 Normal 30%（366 条）的 flow 异常分数 99% 分位；
- 阈值：**0.006914857**；
- **没有任何攻击标签**参与训练或阈值；
- 窗口分数 = 该窗口所有 flow 异常分数的均值；`alert = 均值 > 阈值`。

## 3. campaign9 实时实验

- 正常背景：HTTP 80 + 8080（与 c8 相同），无 iperf3，`lab/normal8_loop.sh`；
- t0 = 2026-12-26 21:45:00；
- 时间表：Normal 21:45 → Scan 21:46 → BruteForce 21:47 → ab HTTP flood（DoS）21:48 → Normal 21:49；
- 抓包：`/tmp/live_cap/live_*.pcap`（5 个窗口文件，`-G 60` 自动轮转）；
- 现场时序：每个窗口结束后约 3 秒开始处理，处理约 3–8 秒后推送；最后窗口 21:49:59 结束，`live_state.json` 在 21:50:05 更新，**端到端告警延迟约 1 分钟窗口 + 数秒**。

## 4. 实时结果

| 窗口 | 计划阶段（仅核对） | 流量 | 超阈值 flow 占比 | 窗口异常分数 | 告警 |
|---|---|---|---:|---:|---:|:---:|
| 21:45 | Normal | 284 | 6.0% | 0.006428 | 否 |
| 21:46 | Scan | 1,310 | 78.2% | **0.748648** | **是** |
| 21:47 | BruteForce | 307 | 5.5% | **0.011765** | **是** |
| 21:48 | DoS/DDoS（ab） | 4,096 | 93.0% | **0.032456** | **是** |
| 21:49 | Normal | 286 | 50.0% | 0.005428 | 否 |

- 3/3 攻击窗口全部告警；2/2 正常窗口无告警；
- 窗口级二分类 5/5 正确（阈值 0.006914857，未在本次在线运行中调整）；
- 21:49 正常窗口有 50% 的 flow 超阈值，但均值 0.005428 < 阈值，所以未告警；说明窗口聚合规则能压住单 flow 噪声；
- 计划标签只写入 state 供核对，**不参与打分或阈值**。

## 5. 截图

- 实时 Scan 告警截图：`web/screenshots/vm-live-alert.png`（21:46 告警，窗口 2/5）
- 实时结束截图：`web/screenshots/vm-live-final.png`（21:49 正常，3 条告警保留）

## 6. 文件

- 训练 live AE：`lab/train_live_ae.py` → `datasets/experiments/vm_lab/live_ae_state.pt`
- 实时检测：`lab/live_monitor.py`
- 实时采集/攻击编排：`lab/run_live_campaign9.py`
- VM 实时看板：`lab/vm_live_dashboard.py`
- 结果：`results/live_campaign9_result.json`、`results/live_campaign9_schedule.json`
- 窗口 pcap/flow：`datasets/experiments/vm_lab/live_campaign9/win_*.pcap`、`win_*_flows.csv`

## 7. 遇到的问题与修复

- `tcpdump -G 60` 轮转时第二次建文件报 `Permission denied`：tcpdump 会降权到 `tcpdump` 用户，但 `/tmp/live_cap` 是 root 755；改为 `chmod 777 /tmp/live_cap` 后正常；
- `live_monitor.py` 中 `ssh` 的 stdin 传 bytes 而 `text=True` 报错；改为 decode；
- `fl.loc[cur, MODEL_FEATURES].to_numpy()` 返回只读数组；改为 `.copy()`。

## 8. 边界（必须写清楚）

- 这是**单次实时实验**（5 个窗口），不是长期稳定性测试；
- 模型训练使用了 campaign8 的 Normal（与 campaign9 同属 HTTP80+8080 正常背景），**不是跨新背景的实时泛化证明**；
- 宿主机检测器依赖 SSH + 每分钟 pcap；不是生产级流式系统；
- c6 的 iperf3 bulk 正常背景会使 ab flood 漏报，实时版同样受限于此；
- 计划标签只用于核对，不参与模型；但攻击本身是编排的 benchmark，不代表真实未知攻击；
- 下一步若要继续：把检测器移进 VM（依赖打包）、多窗口长期运行、加入新正常背景/新工具。
