# VM 内原生 Tk 报警前台（替代宿主机 Web）

日期：2026-12-26 21:33  
说明：docs/48 的 Web 看板当时跑在**宿主机**（127.0.0.1:8765），用户指出应该把界面放进 VM 里；宿主机服务已经停止。最终采用本文件描述的 **VM 内原生 Tkinter 前台**。

## 1. 当前运行方式

- 运行位置：`lab-victim` VM 的 Xfce 桌面里（不是 macOS 宿主机）；
- 显示方式：UTM 的 `lab-victim` 窗口；Tk 全屏，1280×800；
- 启动链路：
  1. lightdm 自动登录 `debian`，启动 Xfce；
  2. `~/.config/autostart/vm-dashboard.desktop`；
  3. `/home/debian/vm_dashboard/start.sh`；
  4. `python3 /home/debian/vm_dashboard/vm_dashboard_tk.py`；
- 宿主机只负责运行 UTM，不监听 8765，也不开浏览器；
- 启动后约 1.2 秒自动开始回放；窗口可暂停、重播、调速度；`Esc` 退出全屏。

## 2. 页面

- 顶部：检测到攻击时红色横幅 `检测到异常流量` + 当前窗口时间；
- 当前窗口：窗口时间、流量、异常分数均值、正常阈值、超阈值占比、进度；
- 中间：窗口级异常分数柱状图（log 相对阈值）+ 阈值虚线；
- 右侧：告警列表（21:02/21:03/21:04 三条）、检测配置、演示边界；
- 底部：5 个窗口明细表、“检测到攻击/正常”判定、回放标签（仅供核对）。

## 3. 报警

- 触发条件：窗口 flow 异常分数均值 > 0.0069（目标 Normal 30% 校准的 99% 分位）；
- 触发时：
  - 红色横幅出现；
  - 当前卡片变红、状态显示“检测到攻击”；
  - 告警列表新增；
  - 生成 `alert.wav` 并尝试用 `aplay` 播放三声提示音，同时 `root.bell()` 回退；
- 回放结束显示“回放结束 · 检出 3 个异常窗口”。

## 4. 文件

- 源码：`lab/vm_dashboard_tk.py`
- 数据：`web/data/c8_replay.json`（复制到 VM `/home/debian/vm_dashboard/c8_replay.json`）
- 截图：`web/screenshots/vm-dashboard-attack.png`（1280×800，VM 内实际截图）
- VM 中的文件：
  - `/home/debian/vm_dashboard/vm_dashboard_tk.py`
  - `/home/debian/vm_dashboard/c8_replay.json`
  - `/home/debian/vm_dashboard/start.sh`
  - `~/.config/autostart/vm-dashboard.desktop`
  - `/etc/lightdm/lightdm.conf.d/50-lab-autologin.conf`

## 5. VM 环境改动

- 安装 `python3-tk`（配合已手动补齐的 `libtk8.6`、`tk8.6-blt2.5`）；
- 安装中文字体已有 `Droid Sans Fallback`，Tk 用它显示中文；
- 配置 lightdm 自动登录 `debian` + Xfce；
- 实测：`systemctl restart lightdm` 后，Xfce 自动登录，Tk 前台自动启动；截图确认 21:04 告警状态。

## 6. 边界

- 仍是 **campaign8 回放**，不是实时抓包；实时检测下一步接；
- 只演示 c8（HTTP80+8080 正常背景 + ab flood）；c6（iperf3 bulk 背景）会漏报；
- 1 分钟窗口，告警有延迟；
- 这是“回放 + 界面 + 报警”的演示版，不是生产 IDS。
