# victim8 常驻实时监听与流量拓扑页

日期：2026-12-29  
拓扑页：`http://127.0.0.1:8765/topology.html`（主检测看板右上角已有“实时拓扑”入口）  
常驻服务：`lab/victim8_realtime_service.py`  
前端：`web/topology.html`

## 1. 目标

把演示从“手动启动一次 campaign”升级为**常驻后台监听**：

- victim8 上持续抓包（60 秒轮转）；
- Mac 上常驻 monitor 连续处理每个 60 秒窗口；
- 检测到攻击窗口自动写告警并更新 8765 拓扑页；
- 8765 拓扑页中心为 victim8，外围为其他 IP；实时流量与窗口攻击判定分层展示；
- 8766 控制台在常驻模式下只负责发测试攻击，不再负责启停采集。

**检测窗口仍然是 60 秒；实时流量只用于拓扑展示，不参与攻击判定。**

## 2. 架构

```text
victim8:
  tcpdump -G 60 -U -w /tmp/victim8_realtime/cap/cap_%Y%m%d_%H%M%S.pcap
        │  （常驻，不停；每 60s 一个 pcap，对齐整分）
        ├──► 60s 完整 pcap → Mac 常驻 monitor → cicflowmeter → 99 维
        │        → flow/host/service 异构图 → 3-seed GAT → 60s 窗口判定
        │        → web/data/realtime_state.json（windows/alerts/peer topology）
        └──► 轻量实时文本抓包（只统计当前分钟 peer 包/字节）
                 → web/data/topology_live.json（只用于拓扑页实时灰/蓝边）
```

- **模型不变**：仍用 `lab/live_multiclass_state.pt`（3-seed 时序异构图 GAT，99 维 flow，VM 四分类）；没有重新训练。
- **不使用 plan_label**：常驻模式没有 schedule/计划标签，告警完全来自模型预测。
- **不使用预录攻击历史**：monitor 的历史来自本次常驻运行中真实完成的窗口。
- **常驻服务还负责 lab 演示辅助**：启动 victim8 HTTP/iperf 服务与 normal8 正常背景循环，保持拓扑有真实背景流量；可按需用 `--no-normal-loop` 关闭。

## 3. 当前常驻测试结果（2026-12-29）

服务 14:56 启动，14:57 开始对齐整分抓包；随后通过 8766 的“只发送攻击：全部三种”发起一次 Scan→BruteForce→DoS/DDoS（没有手动启动采集/monitor）。常驻服务自动检测到：

| 窗口 | 预测类型 | flow 数 | 攻击 flow / 对端 | 告警 |
|---|---|---:|---|---|
| 14:57 | Normal | 46 | normal8 46 | 否 |
| 14:58 | Normal | 56 | normal8 56 | 否 |
| 14:59 | **Scan** | 1,080 | attacker 192.168.64.3：Scan 1,024（占比 94.8%） | 是 |
| 15:00 | **BruteForce** | 62 | attacker：BruteForce 17（占比 27.4%） | 是 |
| 15:01 | **DoS/DDoS** | 3,056 | attacker：DoS/DDoS 3,000（占比 98.2%） | 是 |

- 告警自动写入 `web/data/realtime_state.json` 的 `alerts`，并显示在拓扑页红色告警条；`topology_live.json` 实时更新当前分钟 peer 包/字节（normal8 约 600 包/分钟；攻击时 attacker 实时出现）。
- 拓扑页渲染正常：中心 victim8；Scan 时 attacker→victim8 为黄色粗箭头，BruteForce 红色，DoS 紫色；normal8 为灰色 Normal 边；历史窗口/最近告警列表可点击回看。
- 告警延迟：窗口结束后约 3–12 秒写入（例如 14:59 窗在 15:00:06 记录，15:00 窗在 15:01:04，15:01 窗在 15:02:12）。整体仍是 **60 秒窗口 + 推理/传输开销**，不是逐包实时。
- 网关 192.168.64.1 已从实时拓扑统计中排除；当前外部节点主要是 attacker .3 和 normal8 .18。

## 4. 运行与停止

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly

# 启动常驻监听（当前已经在后台运行；重启用）
nohup .venv/bin/python -u lab/victim8_realtime_service.py > /tmp/victim8_realtime_service.log 2>&1 &

# 查看日志
tail -f /tmp/victim8_realtime_service.log

# 停止常驻监听（会同时停止它启动的远程 tcpdump 和 normal8 背景循环）
pkill -f 'lab/victim8_realtime_service.py'
```

- 当前没有做开机自启；重启电脑/VM 后需要重新执行启动命令（可以后续加 launchd/systemd）。
- VMs、`lab/serve_dashboard.py 8765`、`lab/attack_console.py 8766` 仍需运行；常驻服务要求三台 VM SSH 可达。

## 5. 与控制台/看板的关系

- **8765 主检测看板**：右上角新增“实时拓扑”链接 → `/topology.html`；原四窗状态/回放页不变。
- **8766 攻击控制台**：检测到常驻监听运行时：
  - “一键完整演示 / 单个攻击演示”按钮禁用（避免再启动一套 tcpdump/monitor）；
  - “只发送攻击”按钮保持可用（Scan / BruteForce / DoS / 全部三种），只发攻击，检测由常驻服务完成；
  - “停止当前任务”会同时停止常驻监听服务、victim8 tcpdump 和 normal8 背景循环。
- 常驻监听未运行时，原控制台的一键完整演示/单演示仍可照常使用。

## 6. 边界（必须如实说明）

1. **仍是 60 秒窗口检测**：告警是窗口级，不是攻击首包立即报警；实时流量（当前分钟包/字节）只用于可视化，不代表已经判定为攻击。
2. **拓扑页上的红色边是模型预测结果**，不是 ground truth；`Normal` 只表示本窗没有预测出已知攻击，不代表主机状态正常。
3. **模型只使用网络流量**：flow 统计 + 因果时序 + host/service 图结构；不接入主机日志/系统状态，不是 360 式终端防护，不是未知攻击/0-day 检测。
4. **攻击类型为 4 类有监督**：Normal / Scan / DoS/DDoS / BruteForce（来源为实验床注入标签）；不是 normal-only 异常检测。
5. **实时历史是真实窗口**：BruteForce 需要真实前置 Scan（扫描→爆破）；DoS 需要真实 Normal 历史；Scan 单窗可检出；不能用预录攻击历史替代。
6. **自动告警声音需先在拓扑页点“告警声音”开启**（浏览器自动播放限制）；红色告警条/历史告警/新窗口提示不需要手动刷新，页面每 1 秒轮询。
7. 常驻采集范围仅限实验床（victim8 相关流量、过滤网关 SSH/5353）；不要用于无关网络或生产流量。
