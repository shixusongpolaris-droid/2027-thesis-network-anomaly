# VM 时间显示 21 点多：时区是 PST，不是时钟错误；victim6 页面是旧 clone 状态

日期：2026-12-28 13:19

## 1. 时区

- 宿主机：Asia/Shanghai，CST +0800，13:19；
- VM（victim4 / victim6 等）：Debian 安装时默认 **America/Los_Angeles（PST，UTC-8）**；
- 同一时刻：
  - 宿主机：2026-12-28 13:19 CST
  - VM：2026-12-27 21:19 PST
- 两个时钟的 UTC 都是 2026-12-28 05:19，**时钟本身是准的**；只是 VM 显示 PST，比宿主机晚 16 小时（跨日期）。
- 所以桌面右上角/date 显示晚上 9 点多，不是时钟漂移。

已修复：在运行中的 victim4/victim5/victim6/lab-victim/normal6/attacker 执行
`sudo timedatectl set-timezone Asia/Shanghai`，现在与宿主机一致（13:19 CST）。
以后 clone 自 lab-victim 的 VM 也会继承 CST。

## 2. 为什么“页面”也是 21 点多

- 打开的是 **lab-victim6**（或旧 clone），它的看板状态来自旧的 `live_campaign10`：
  - `campaign: live_campaign10`
  - `t0: 2026-12-26T21:54:00`
  - windows: 21:54 / 21:55 / 21:56
- 这是 12 月 26 日晚上实时攻击演示的旧状态；victim6 clone 自旧 lab-victim2，带着这份旧状态；
- **最新看板只在 lab-victim4**：`live_campaign4e`，windows 11:09–11:13（这个时间是宿主机时间）；
- 旧 state 的字符串不会随时间自动更新，所以页面停在 21:54；
- 另一台 victim5 也是旧 clone，同样可能显示旧状态。

## 3. 现在该看哪台

- 最新看板：**lab-victim4**；但当前它显示的是上一次 live4e 的最终状态（11:13 误报），不是正在运行。
- victim6 只是这次高正常流量实验的 target，不用于看板；旧页面可以忽略；
- 如果后续要用 victim6 做 live，需要把最新 `vm_live_dashboard.py`/state 同步过去并重跑。

## 4. 备注

- 时间戳影响：
  - tcpdump 文件名/`ls` 时间此前是 PST；现在改为 CST，后续文件时间会和宿主机一致；
  - 已分析的 `*_predictions.csv` 的 `window_1min` 是当时按 schedule 对齐过的时间（宿主机时间），不需要重跑；
  - 以后新实验的 `t0_iso` 用宿主机 CST，VM 也 CST，对齐更简单。
