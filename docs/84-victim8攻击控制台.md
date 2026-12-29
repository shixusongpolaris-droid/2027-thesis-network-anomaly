# victim8 攻击控制台（Web）

日期：2026-12-29  
入口：`http://127.0.0.1:8766/`  
代码：`lab/attack_console.py`（后端）、`lab/attack_console.html`（页面）

## 0. 与常驻监听的关系

2026-12-29 下午新增常驻实时监听服务（`lab/victim8_realtime_service.py`）和 8765 拓扑页（`web/topology.html`），详见 [docs/85](85-victim8常驻实时监听与拓扑页.md)。  
**常驻监听运行时**：控制台的“一键完整演示 / 单个攻击演示”按钮会被禁用（避免重复启动 tcpdump/monitor）；“只发送攻击”按钮仍可用，由常驻服务自动检测并告警；“停止当前任务”会同时停止常驻监听、victim8 tcpdump 和 normal8 背景循环。常驻监听未运行时，本页的一键演示/单演示照常可用。

## 1. 作用

专门用来控制对 `lab-victim8`（`192.168.64.17`）的攻击与完整演示。与检测看板 `http://127.0.0.1:8765/` 相互独立：**8766 负责“打”，8765 负责“看检测结果”**，页面顶部有直达 8765 的链接。

## 2. 启动 / 停止

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly

# 启动控制台（默认端口 8766；不带 --no-open 会自动打开浏览器）
.venv/bin/python lab/attack_console.py 8766 --no-open

# 停止控制台（不影响检测看板 8765）
pkill -f 'lab/attack_console.py'
```

## 3. 页面功能

- **一键完整演示**：调用 `lab/auto_attack_victim8.py --mode demo`，自动完成：
  - 检查 3 台 VM SSH；
  - 确保检测看板 8765；
  - 启动抓包、monitor、normal8 背景；
  - 自动发起 Normal → Scan → BruteForce → DoS/DDoS（4 窗，约 4 分钟；勾选后 5 窗）。
- **单个攻击演示**（含抓包 + monitor，约 2 分钟）：
  - `Scan 演示`：自动 Normal 窗 + Scan 窗（2 窗），约 2 分钟；
  - `BruteForce 演示`：自动 Normal 窗 + BruteForce 窗（2 窗），约 2 分钟；
  - `DoS/DDoS 演示`：自动 Normal 窗 + DoS/DDoS 窗（2 窗），约 2 分钟；
  - 调用 `auto_attack_victim8.py --mode demo --only scan|bruteforce|dos`，再走 `run_live_multiclass_campaign.py --only ...`；抓包、monitor、看板 8765 全部自动启动，结果会出现在状态表和 8765 看板。
- **只发送攻击**（不启动抓包/monitor）：
  - 全部三种（Scan → BruteForce → DoS/DDoS，约 2–3 分钟）；
  - 单个 Scan / BruteForce / DoS/DDoS。
  - 如果当前没有检测 monitor，页面会提示“只发攻击不会出现在检测看板”；确认后仍可执行。
- **停止当前任务**：停止本地 auto_attack/campaign/monitor，清理 victim8 上的 `tcpdump -i enp0s1` 和 normal8 的 `normal15_loop`；**不会停止 8765 看板和控制台自身**。
- **状态区**：实时显示看板 8765、三台 VM SSH、campaign status、4 窗预测/计划/告警、任务日志与 monitor 日志（每 1.2 秒刷新）。
- **防重复启动**：任一 auto_attack/campaign/monitor 在运行时，前端禁用启动按钮；`POST /api/action` 也会返回 HTTP 409。

## 4. 后端 API（仅本机 127.0.0.1）

- `GET /api/status`：返回 VM/看板/campaign 状态、窗口结果、任务与 monitor 日志尾部；
- `POST /api/action`，JSON：
  - `{"action":"demo","tail_normal":false,"start_vms":true}` → 一键完整演示；
  - `{"action":"attack_all"|"attack_scan"|"attack_bruteforce"|"attack_dos", ...}` → 只攻击；
  - `{"action":"stop"}` → 停止并清理。
- 所有动作白名单限制；不接受任意命令/路径参数。

## 5. 已验证

- 页面 `GET /` HTTP 200；前端 JS 语法检查通过；headless Chrome 渲染截图正常；
- 当前 campaign 运行期间 `POST /api/action {"action":"demo"}` 正确返回 409，不会重复启动；
- 当前 live campaign `live_multiclass_20261229_1417`（由 VS Code 运行 `auto_attack_victim8.py` 发起）完整跑通：14:17 Normal 45、14:18 Scan 1,080、14:19 BruteForce 73、14:20 DoS/DDoS 3,044，四窗全部与计划一致；状态 `completed`。
- 单演示已通过控制台 API 实际验证：`demo_scan` 启动 `live_multiclass_single_scan_20261229_1425`，14:25 Normal 45、14:26 Scan 1,080，2/2，状态 `completed`，exit 0。

## 6. 边界

- 所有攻击仅限实验床 `lab-attacker` → `lab-victim8`，不要指向真实外部主机；
- 只攻击模式不启动抓包/monitor，适合已有监控的场景；要做完整检测演示用“一键完整演示”；
- 控制台只绑定 `127.0.0.1`，默认无认证；不要暴露到公网；
- 仍是有监督 full-label 演示，不是 normal-only/零样本/逐包实时。
