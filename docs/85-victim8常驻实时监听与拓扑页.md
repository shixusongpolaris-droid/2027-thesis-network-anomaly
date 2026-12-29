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

## 7. 混合攻击实测：同一窗口同时打三种攻击（2026-12-29 15:08）

问题：当前模型和告警面对「同一 60 秒窗口内同时发生 Scan + BruteForce + DoS/DDoS」会怎样？

### 测试方法

- 常驻服务不重启，保持原有窗口推理与告警链路。
- 为避免窗口边界切分，等待 victim8 上新的 60 秒采集文件开始（`cap_20261229_150837.pcap`，15:08:37 开始），
  于 **15:08:39.8** 并行通过 SSH 发起三种攻击，全部在 **15:09:35** 前结束；该采集文件于 15:09:36 关闭。
- Scan：`nmap -sT -Pn -n -p 1-1024 --max-retries 1 --scan-delay 8ms --host-timeout 55s 192.168.64.17`
- BruteForce：`hydra -l demo -P /tmp/pwlist_lab.txt -t 8 -I -q ssh://192.168.64.17`（50 个错误口令）
- DoS：`hping3 -S -p 80 -i u5000 -c 3000 192.168.64.17`

### 结果

该窗在 15:09:49 完成推理（窗口按采集文件起始时间记为 **15:08**）：

| 指标 | 数值 |
|---|---|
| 窗口总 flow | 4,097 |
| attacker `.3` flow | 4,041（其中 `dst_port=22` 的 SSH 流量 18 条） |
| 模型 flow 级预测 | Normal 56 / **Scan 1,022** / **DoS/DDoS 3,019** / **BruteForce 0** |
| 窗口主类型 `pred_type` | **DoS/DDoS** |
| 告警 | **1 条**：DoS/DDoS（attack flow 4,041 / 4,097，98.6%） |

拓扑页表现（截图 `docs/screenshots/20261229_mixed_attack_topology.png`）：

- attacker → victim8 同时画出 **Scan 黄边** 和 **DoS/DDoS 紫边**；
- 右侧「预测构成」显示 `Normal 56 · Scan 1022 · DoS/DDoS 3019 · BruteForce 0`；
- 顶部告警条与「最近告警」只显示窗口主类型 **DoS/DDoS**，没有单独的 Scan / BruteForce 告警。
- 注意：告警条里写的 `DoS/DDoS 4041` 实际是**该窗全部攻击 flow 的总和**（Scan 1,022 + DoS 3,019），
  不是 DoS 单类数量；单类 DoS 是 3,019，扫描是 1,022。混合窗口下这个文案会让人误读为主类型有 4,041 条。

### 结论

1. 当前模型是**单标签窗口分类**：窗口只输出一个主类型（预测攻击 flow 最多的类别），告警也只按主类型产生；
2. 拓扑页之所以能同时出现多条攻击边，是因为它按 flow 级 `pred_counts` 聚合，**这不等于多标签告警**；
3. 同窗混合时 BruteForce 被明显压制：原始数据有 18 条 attacker→22 的 SSH 流量，但模型一条都没有判成 BruteForce；
4. 训练窗口均为单攻击类型，混合窗属于训练分布外；不能承诺同时检测多种攻击。

### 补充：窗口边界漂移导致的切窗现象

第一次同时发起测试（15:06:02）时，tcpdump 实际轮转间隔为 60–66 秒，采集窗已从整分漂移到
`15:05:22–15:06:27`、`15:06:27–15:07:32`，因此攻击被拆成两窗：

- **15:05 窗**（`cap_20261229_150522.pcap`）：Scan 1,022 + DoS 3,010，BruteForce 0；原数据含 10 条
  attacker→22 的 SSH 流量，仍未被判为 BruteForce；告警为 DoS/DDoS；
- **15:06 窗**（`cap_20261229_150627.pcap`）：仅剩 BruteForce 8，告警为 BruteForce。

这说明即使攻击被窗口边界切开，只要 Scan/DoS 与 SSH 爆破同窗，BruteForce 仍会被压制；同时也暴露了
常驻采集的窗口对齐问题（见下节）。

## 8. 已知问题：常驻采集窗口漂移（待修）

- 现象：victim8 上 `tcpdump -G 60` 实际创建新文件间隔为 60–66 秒（例如 15:03:12、15:04:16、
  15:05:22、15:06:27、15:07:31、15:08:37、15:09:43），窗口起点相对整分持续后移。
- 影响：服务按采集文件起始时间 `floor("min")` 标记窗口，窗口标签与实际采集区间会偏移；
  训练时的 60 秒窗口假设被拉长到 60–66 秒，可能影响 23 维时序特征与规划/审计对齐。
- 本次混合攻击测试通过等待新采集文件开始再发攻击，避开了边界切分；**问题尚未修复**。
- 建议修法：不再依赖 `tcpdump -G 60` 的轮转，改为按墙钟整分启动/停止固定 60 秒采集
  （例如远端循环在每分钟边界启动 `timeout -s INT 60 tcpdump ...`），并重启常驻服务验证。
  重启会清空当前内存历史窗口（不能用预录历史回填）。
- **混合窗告警文案**：告警事件里的 `attack_flows` 是窗口全部攻击 flow 的总数，但告警标题只显示主类型；
  混合攻击时会把所有攻击 flow 都挂在主类型名下（如 `DoS/DDoS 4041`）。静态页面可按窗口
  `pred_counts` 修正为「主类型 + 预测构成」，服务端告警事件也建议带每类计数。
- **多标签告警缺失**：窗口只有一个 `pred_type` 与一条告警；若要同时报 Scan/DoS/Brute，
  需要多标签聚合（各类独立阈值）以及混合攻击训练数据/多热标签，并重新验证。当前不能承诺。
