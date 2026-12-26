# 实时攻击演示：campaign10（ab HTTP flood DoS）

日期：2026-12-26 21:54–21:57  
目的：在实时流水线运行期间真正发动一次攻击，确认 VM 内看板能现场报警。

## 1. 攻击

- 攻击工具：`ab -n 4000 -c 80 http://192.168.64.2/`（ab HTTP flood，DoS/DDoS）；
- 攻击源：`lab-attacker`（192.168.64.3）→ `lab-victim`（192.168.64.2）；
- 正常背景：HTTP 80 + 8080（`lab-normal`，normal8 循环）；
- t0 = 21:54:00；
- 时间表：21:54 Normal → 21:55 DoS/DDoS（ab）→ 21:56 Normal；
- 实时监听器 `live_monitor.py --schedule .../live_campaign10_schedule.json`；
- 模型/阈值与 docs/50 相同（阈值 0.006914857，未使用攻击标签）。

## 2. 实时结果

| 窗口 | 阶段（仅核对） | 流量 | 超阈值 flow 占比 | 窗口异常分数 | 告警 |
|---|---|---|---:|---:|---:|:---:|
| 21:54 | Normal | 288 | 15.6% | 0.006467 | 否 |
| 21:55 | **DoS/DDoS（ab）** | **4,085** | **93.0%** | **0.040989** | **是** |
| 21:56 | Normal | 288 | 50.0% | 0.006374 | 否 |

- 攻击窗口 21:55 的均值 0.040989 远高于阈值 0.006914857，实时告警；
- 21:54 与 21:56 正常窗口未告警；1/1 攻击窗口检出，0 误报；
- 告警延迟仍是 1 分钟窗口 + 数秒（窗口结束于 21:56:00，约 21:56 初更新）。

## 3. 截图

- 告警中：`web/screenshots/vm-live-attack10-alert.png`
- 恢复后（21:56 正常，告警记录仍保留）：`web/screenshots/vm-live-attack10-final.png`

## 4. 文件

- 结果：`results/live_campaign10_result.json`
- 时间表：`results/live_campaign10_schedule.json`
- 脚本：`lab/run_live_campaign10.py`、`lab/live_monitor.py`、`lab/vm_live_dashboard.py`
- 截图：上述两张

## 5. 备注

- 第一次启动 monitor 时忘记传 `--schedule`，默认读了 c9 的时间表并处理了 c9 残留 pcap；已改用显式 `--schedule live_campaign10_schedule.json` 重跑；重跑前重启了 VM 看板以清空旧状态。上面的结果来自重跑。
- 当前仍是同一套 HTTP 80/8080 正常背景；不是新背景/长期运行验证。
- 攻击是编排的 benchmark，告警判定只看 AE 分数；计划标签只作核对。
