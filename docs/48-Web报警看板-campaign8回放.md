# Web 报警看板：campaign8 回放

> **说明（2026-12-26 21:33）**：本文件描述的是最初做在**宿主机**上的 Web 版；用户指出界面应该放进 VM，宿主机 8765 服务已经停止。最终采用 docs/49 的 VM 内原生 Tk 前台。

日期：2026-12-26  
目标：做一个能演示“识别到攻击就报警”的前台界面。当前版本是 **回放模式**（replay），先用 campaign8 的已有结果，不接实时抓包。

## 1. 怎么打开

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
.venv/bin/python lab/serve_dashboard.py 8765
# 浏览器打开 http://127.0.0.1:8765/
```

- 需要点击 **▶ 开始回放**（浏览器要求用户手势才能开声音）；
- 可选：`http://127.0.0.1:8765/?autoplay=1` 自动回放（声音可能被浏览器拦截，视觉正常）；
- 页面支持 1× / 2× / 4× 速度、暂停、重播、声音开关。

## 2. 页面内容

- 顶部：当前检测窗口、状态（待机/正常/检测到攻击）、异常分数、正常阈值、流量、超阈值占比；
- 中部：窗口级异常分数柱状图（log10 相对阈值刻度）+ 阈值虚线；
- 告警：进入攻击窗口时，整页出现红色告警条、状态卡变红闪烁、浏览器播放三声提示音、右侧告警列表新增一条；
- 底部：窗口明细表，显示模型判定、异常分数、回放标签（仅供核对，不参与检测）；
- 右侧：模型配置与“演示边界”。

## 3. 回放数据与报警规则

数据来自 campaign8（新正常背景 HTTP80+8080，无 iperf；攻击为 Scan / BruteForce / ab HTTP flood）：

- 模型：docs/47 的 Autoencoder（CICIDS2017 Normal 30,000 + campaign8 Normal train 853）；
- 阈值：campaign8 Normal calibration 366 条的 flow 异常分数 99% 分位（**未使用任何攻击标签**）；
- 窗口分数：该窗口所有 flow 异常分数的均值；
- 报警规则：`窗口均值 > flow阈值`。

5 个窗口：

| 窗口 | 流量 | 分数 | 模型告警 | 回放标签 |
|---|---:|---:|:---:|---|
| 21:00 | 192 | 0.0064 | 否 | Normal 192 |
| 21:01 | 288 | 0.0026 | 否 | Normal 288 |
| 21:02 | 1312 | 0.7489 | **是** | Normal 288 + Scan 1024 |
| 21:03 | 305 | 0.0117 | **是** | Normal 288 + BruteForce 17 |
| 21:04 | 3349 | 0.0530 | **是** | Normal 163 + DoS/DDoS 3186 |

正常窗口 21:00 的均值 0.0064 低于阈值 0.0069；21:02–21:04 三个攻击窗口均触发告警。

## 4. 文件

- 前端：`web/index.html`、`web/style.css`、`web/app.js`
- 回放数据：`web/data/c8_replay.json`（由 `lab/build_dashboard_data.py` 生成）
- 本地服务：`lab/serve_dashboard.py`
- 截图：`web/screenshots/dashboard-idle.png`、`web/screenshots/dashboard-attack.png`
- 回放数据依赖：`results/cicids_plus_target_normal_ae_c8_metrics.json` 对应的 AE scores

## 5. 已做验证

- Chrome headless 截了初始页、正常窗口 21:01、告警窗口 21:04；
- 告警页：红色横幅、状态卡红色闪烁、3 条告警记录、柱状图红色柱、明细表三条“检测到攻击”；
- 正常页：无告警横幅、状态为“正常”、告警列表为空。

## 6. 边界

- **目前是回放**，不是实时抓包；实时需要流式 tcpdump → flow → 23 维 temporal → AE → 推送，下一步再接；
- 只演示 c8 成功场景；c6（iperf3 正常背景 + ab flood）会漏报，不能拿来演示；
- 窗口 1 分钟粒度，告警有延迟；
- 报警音由浏览器 WebAudio 生成；首次点击开始后才会响。
