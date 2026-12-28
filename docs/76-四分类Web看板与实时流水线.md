# VM 四分类交互式 Web 看板与实时推理流水线

日期：2026-12-28 21:40–22:25  
状态：**已实现并跑通真实 live campaign**；网页服务与 Firefox 看板已搬进 **victim8**，访问 `http://192.168.64.17:8765/`（旧 AE 回放页 `/anomaly.html`）。宿主机 `127.0.0.1:8765` 已停用。

---

## 0. 问题与结论

用户指出 victim8 上的四分类前台“交互不够、页面不能刷新、也不是实时”。核对后确认：

1. 之前的四分类前台是 **Tk 桌面程序**（`lab/vm_multiclass_dashboard.py`），不是网页；数据来自一次性生成的 `web/data/multiclass_dashboard.json`，因此**不能刷新、不是实时**。
2. 旧 AE Tk/Web 看板虽然标着 LIVE，但它只是轮询 `live_state.json`；VM 重启后 `live_monitor.py` 没有运行，因此画面停在旧状态，同样不是实时。

本轮做了两件事：

- **交互式 Web 看板（现运行在 victim8）**：三个模式——实时监测 / 留出测试 / 回放；支持自动轮询、手动刷新、标签预算切换、范围/真实类型筛选、搜索、行点击详情、播放/暂停/步进/速度、告警窗口点击、回到最新。victim8 已安装 Firefox ESR 并打开看板。
- **四分类实时流水线**：训练并导出 3-seed full-label 时序异构图 GAT；从 victim8 每分钟 tcpdump 抓包 → cicflowmeter → 99 维特征 → flow/host/service 异构图 → 3-seed 集成 → 写 host 的 `web/data/multiclass_live_state.json`，并通过 `--push-state-remote` **scp 同步到 victim8 的 web 目录**；VM 内网页每 2 秒轮询。

**真实 live campaign 结果**（victim8，`live_multiclass_20261228_2157`，4 个 1 分钟窗口）：

| 窗口 | 流量 | 预测类型 | 预测 flow 构成 | 攻击 flow 占比 | 计划标签（仅核对） |
|---|---|---:|---|---:|---|
| 21:57 | 56 | Normal | Normal 56 | 0.0% | Normal |
| 21:58 | 1,069 | **Scan** | Scan 1,024 + Normal 45 | 95.8% | Scan |
| 21:59 | 73 | **BruteForce** | Brute 17 + Normal 56 | 23.3% | BruteForce |
| 22:00 | 3,049 | **DoS/DDoS** | DoS 2,999 + Normal 50 | 98.4% | DoS/DDoS |

四个窗口的预测类型与计划标签全部一致。自动刷新用 CDP 验证：页面打开时只有 3 窗（21:59 BruteForce），**不刷新浏览器**，轮询到第 4 窗后自动变成 22:00 DoS/DDoS、状态变为“采集已结束”，全程无 JS 异常。

> 这是**有 target attack labels 的监督 full-label 模型**的实时演示，不是 normal-only 异常检测；模型和缩放器均不使用 victim8 训练。详见 §4 的边界。

---

## 1. 网页体验

入口（victim8 本机）：`http://127.0.0.1:8765/`  
入口（宿主机浏览器）：`http://192.168.64.17:8765/`  
旧 AE 回放：`http://192.168.64.17:8765/anomaly.html`

### 1.1 实时监测

- 轮询 `web/data/multiclass_live_state.json`，**每 2 秒**；请求带 `no-store` 与时间戳，服务端也发送 `Cache-Control: no-store`；
- 顶部状态：`实时更新中` / `等待新窗口 · Ns 未更新` / `采集已结束 · 历史快照` / `采集异常`；
- 当前窗口：时间、预测类型、flow 数、攻击 flow 占比、平均四类概率、预测 flow 构成；
- 时间线：每个窗口一根柱，柱高 ∝ √flow 数，颜色 = 预测类型；点击可查看历史窗口；
- 告警列表：只列预测攻击窗口；点击跳转，并触发顶部告警条；
- **历史 vs 实时**：`status=completed` 或正在查看历史窗口时，顶部徽章变为 `SNAPSHOT · 采集已结束`，告警条变为琥珀色 `历史告警`，并写明“上次采集记录，非当前实时攻击”；只有 `status=running` 且查看最新窗口时才是红色实时告警。当前提交的状态是 22:00 DoS 历史快照，所以页面不会把“上次攻击”显示成“现在正在被攻击”；
- 点击历史窗口后出现“回到最新”按钮；数据更新时如果用户正在看历史，不会被强制拉回；
- **不会把回放状态伪装成实时**：当状态文件为 `mode=replay` / `live=false` 时，实时页会明确显示“当前为回放状态（非实时）”，内容仍去“回放”查看。

### 1.2 留出测试

- 数据：`web/data/multiclass_dashboard.json`；`budget_data.full/5%/1%` 含每个预算的完整 flow 级指标、混淆矩阵、36 个窗口行与 attack-priority 摘要；
- 交互：
  - 标签预算 `full / 5% / 1%` 切换；
  - 范围：攻击 capture 6 窗 / 全部 36 窗 / normal_ext 30 窗；
  - 真实类型筛选（Normal/Scan/DoS/BruteForce）、搜索时间/来源/类型；
  - 点击表格行，查看该窗口的真实/预测 flow 构成、flow 准确率、多数类与攻击优先口径说明；
  - 4×4 混淆矩阵、四类 Recall/F1、GAT vs MLP-99/MLP-76 的预算对比（条形从 0.90 起放大，避免 1.0000 与 0.9998 视觉上完全一样；页面已注明）；
  - 手动“刷新数据”；自动刷新时每 10 秒检查测试 JSON 是否更新（静态文件不会变，但能刷新加载时间与数据版本）。

### 1.3 回放

- 使用留出测试的 36 个窗口（默认从攻击 capture 15:31 开始，按时间顺序）；
- 播放 / 暂停 / 上一步 / 下一步 / 重置 / 速度 1×/2×/4×；
- 点击时间线柱或右侧“攻击 capture 6 窗”快速跳转；
- 同时显示真实窗口类型与预测窗口类型，预测攻击时弹出顶部告警条；
- 明确标注“回放，不是实时”。

### 1.4 截图

- 留出测试：`web/screenshots/multiclass-web-test.png`
- 实时采集（最终 DoS 窗口）：`web/screenshots/multiclass-web-live.png`

### 1.5 网页已经在 victim8 里

最初 Web 服务临时跑在 host `127.0.0.1:8765`，用户指出这不是 VM 前台。现已改为：

1. 把 `web/` 静态资源与数据复制到 victim8 的 `/home/debian/vm_dashboard/web/`；
2. victim8 上用 `python3 -m http.server 8765 --bind 0.0.0.0` 提供页面（`/home/debian/vm_dashboard/start_web_dashboard.sh`）；
3. victim8 安装 **Firefox ESR 115.14.0esr**，用独立 profile 和 `--kiosk` 启动本地看板（`start_web_kiosk.sh`）；
4. 写入 XFCE autostart：`vm-web-server.desktop` + `vm-web-kiosk.desktop`；
5. host 的 monitor 在每次 `StateWriter.publish()` 后通过 `--push-state-remote` 把 `multiclass_live_state.json` scp 到 victim8；campaign 默认已带该参数。

现在：

- **在 victim8 屏幕上**：Firefox 打开 `http://127.0.0.1:8765/`；
- **从宿主机访问**：`http://192.168.64.17:8765/`（HTTP 200 已验证）；
- **宿主机 127.0.0.1:8765 已停掉**，避免再出现“看板在 host”的混淆；
- host 仍负责实时推理 monitor（需要 `.venv`/PyG/GPU 依赖），只把推理结果 state 同步给 VM；网页面板本身由 VM 提供和显示。

---

## 2. 实时流水线结构

```
victim8 (.17)                                     host (Mac)
------------------                                -----------------------------
tcpdump -G 60 -W 60  每分钟一个 pcap                 live_monitor_multiclass.py
  /tmp/live_multiclass_cap/live_*.pcap    --scp-->  cicflowmeter -> 76 raw
                                                   + 23 causal temporal (CICIDS TMU/TSD)
                                                   -> 99-dim flow + host/service features
                                                   -> target-normal scaler (checkpoint)
                                                   -> per-window hetero graph
                                                   -> 3-seed GAT ensemble
                                                   -> per-flow softmax / window type
                                                   -> host web/data/multiclass_live_state.json
                                                               |
                                                               | scp --push-state-remote
                                                               v
victim8 /home/debian/vm_dashboard/web/data/multiclass_live_state.json
        |
        v
victim8 HTTP :8765  <—— Firefox kiosk / host browser at http://192.168.64.17:8765/
```

相关脚本：

| 文件 | 作用 |
|---|---|
| `lab/train_live_multiclass.py` | 用与 `vm_multiclass_gnn.py` 完全相同的训练代码/数据/seed/config 训练 3 个 full-label GAT，导出 checkpoint；自检 victim8 离线指标 |
| `lab/live_monitor_multiclass.py` | 实时/回放/目录三种模式；处理 pcap、写实时 state、可选导出逐 flow audit |
| `lab/run_live_multiclass_campaign.py` | 4 分钟 campaign 编排：victim8 HTTP/iperf、normal8 正常循环、tcpdump、攻击脚本；默认 Normal→Scan→Brute→DoS |
| `web/index.html` / `web/multiclass.js` / `web/multiclass.css` | 交互式网页；旧 AE 页面移到 `web/anomaly.html` |
| `lab/build_multiclass_dashboard_data.py` | 从 `results/vm_multiclass_gnn.json` 生成 `web/data/multiclass_dashboard.json`（含 per-budget 数据） |
| `lab/serve_dashboard.py` | host 备用 HTTP 服务（当前已停用；VM 用 `python3 -m http.server`） |
| victim8 `start_web_dashboard.sh` / `start_web_kiosk.sh` | VM 内启动 HTTP 服务与 Firefox 看板（XFCE autostart） |
| `web/data/multiclass_live_state.json` | 最近一次 live campaign 的状态（当前为 4 窗完成状态） |
| `lab/live_multiclass_state.pt` | 3-seed checkpoint，1.82 MB；`.gitignore` 忽略，可由训练脚本重建 |

### 2.1 模型与特征

- 训练数据与四分类一致：c6/c7/c8 + victim2–victim7，199 窗 / 58,303 flow；full labels；target-normal scaler；victim8 完全不参与训练与 scaler；
- 3 seeds 42/2027/3407；30 epochs；hidden 32、heads 4、lr 3e-3、wd 1e-4、dropout 0.3；
- 7 个实际边类型（4 个 canonical + 3 个反向；`host_talks_to` 是自关系，`ToUndirected` 不会再复制）；
- 99 维 flow = 76 raw + 23 时序特征；时序特征按 `analyze_new_machine8.py` 的因果历史逻辑计算，并用 CICIDS 训练集 TMU/TSD 标准化；**再**用 target-normal 的 99 维 scaler 标准化（clip 8）；
- 预测：3-seed softmax 概率平均 → 每条 flow argmax → 窗口类型 = 预测攻击 flow 的多数类；若无攻击预测则 Normal（offline attack-priority 口径）。

### 2.2 回放一致性校验（replay parity）

用已有 `datasets/experiments/vm_lab/new_machine8_attack.pcap` 走与实时相同的 pcap→特征→图→预测路径：

| 窗口 | flow 数 | 实时管线预测 | 预测构成 | offline 预测 |
|---|---:|---|---|---|
| 15:31 | 46 | Normal | 46/0/0/0 | Normal |
| 15:32 | 42 | Normal | 42/0/0/0 | Normal |
| 15:33 | 1,078 | Scan | 54/1,024/0/0 | Scan |
| 15:34 | 71 | BruteForce | 54/0/0/17 | BruteForce |
| 15:35 | 3,041 | DoS/DDoS | 42/0/2,999/0 | DoS/DDoS |
| 15:36 | 54 | Normal | 54/0/0/0 | Normal |

- 六个窗口的预测类型、flow 数、预测构成与 `results/vm_multiclass_gnn.json` **完全一致**；
- 逐 flow 对齐 4,332 条，99 维特征最大绝对差 **0.0**，预测一致率 **1.0**，softmax 最大差 **2.1e-8**；
- `normal_ext` 30 窗：30/30 全 Normal、0 告警，与离线一致。

> 注意：**CICIDS 的 `scaler_6class.npz` 不用于 99 维 flow 输入**。离线 VM 四分类 GAT 用的是 target-normal scaler；这个 scaler 只在时序特征的 CICIDS TMU/TSD 用途中出现。把 `scaler_6class.npz` 应用到 flow 会破坏已校验的 parity。

### 2.3 真实 live campaign

命令：

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
.venv/bin/python lab/run_live_multiclass_campaign.py
```

本轮 campaign 2026-12-28 21:56:04 启动，t0=21:57:02：

- 21:57–21:58 Normal：56 flow，Normal；
- 21:58–21:59 Scan（nmap）：1,069 flow，**Scan**；
- 21:59–22:00 BruteForce（hydra）：73 flow，**BruteForce**；
- 22:00–22:01 DoS/DDoS（hping3）：3,049 flow，**DoS/DDoS**；
- 状态文件 `updated_at=2026-12-28T22:01:09+08:00`，`status=completed`。

Web 自动刷新验证：CDP 页面在 22:00 左右已有 3 窗（21:59 BruteForce），等待轮询后自动出现第 4 窗 22:00 DoS/DDoS，`采集已结束` 状态出现；无需刷新页面，无 JS 异常。

---

## 3. 交互测试结果

用 headless Chrome + CDP 实际点击验证：

- 初始自动进入实时页（有 `mode=live` 状态时）；点击 15:35 告警窗口 → 顶部告警条出现，标题“检测到 DoS/DDoS 流量”，当前窗口切到 15:35，出现“回到最新”；
- 切到“留出测试”→ 6 个攻击 capture 行，Macro-F1 1.0000；
- 切 5% 预算 → 指标/说明更新，当前 5% 有 2,220 条 Attack 标签；
- 范围切“全部 36 窗”→ 36 行；
- 真实类型筛 Scan → 1 行；搜索 15:34 → 1 行；点击 15:34 行 → 详情显示真实/预测构成；
- 回放：播放后 1→2 窗自动前进，暂停后下一步 2→3；按钮状态正确；
- 切回实时 → 告警条仍在（选中攻击窗口）；
- 无 console/JS 异常。

---

## 4. 边界与 caveats（必须写进论文/答辩）

1. **不是 normal-only 异常检测**：实时模型是 full-label 四分类监督模型（使用目标攻击标签）；这与冻结 AE v2.1 / VGAE 的 normal-only 线是两条不同路线，不能用本页证明无监督异常检测能力。
2. **不是 per-packet / 逐流实时**：模型按 1 分钟窗口输出；每个窗口需要 tcpdump 文件关闭、cicflowmeter、构图、3-seed 推断，存在 1 分钟级延迟；页面每 2 秒轮询只是 UI 刷新频率，不代表模型逐流延迟。
3. **tcpdump 边界切流**：分钟边界会把跨分钟 flow 切到相邻窗口，因此 live 的 flow 数与离线整段 pcap 略有差异（例如 DoS 3,049 vs 3,041，Normal 50 vs 42）；窗口类型仍正确。不能把 live 计数当成与离线严格相同的逐 flow 复现。
4. **只有一个 live campaign**：victim8、同 lab/day、4 个窗口；不是跨环境/跨攻击类型/开放集泛化。四分类离线结果的 caveat（近可分、17 条 Brute、同 lab/day）同样适用。
5. **模型与 scaler 仍用 target-normal**：不是跨域零样本；victim8 不在训练/scaler，但 target-normal scaler 来自 c6–c8 + victim2–7 的正常流量。
6. **full-label 模型**：实时演示使用 100% 训练攻击标签，不是 1%/5% few-shot；few-shot 结果见 docs/75（二分类）/docs/73（四分类）。
7. **网页面板在 victim8，但实时推理仍在 host**：monitor 需要 host 的 Python/PyG 环境；它只把 state scp 给 VM。VM 内 Firefox 已安装并打开看板；旧 Tk 静态看板进程还在后台（作为 fallback），不再作为主前台。旧 AE 页面 `/anomaly.html` 仍是旧回放状态，不是实时。
8. **回放状态不会显示在实时页**：`mode=replay` / `live=false` 会被实时页拒绝并提示；实时页只接受 `mode=live` 状态。当前提交的 `multiclass_live_state.json` 是最近一次 live（已结束）状态，不是正在运行。
9. **plan_label 仅用于演示核对**：来自 campaign schedule，模型输入完全不含标签；模型性能/告警不依赖它。
10. **单 checkpoint**：`lab/live_multiclass_state.pt` 是 3-seed full-label 模型；训练脚本可重建。`.pt` 被 gitignore，不在仓库里。

---

## 5. 复现命令

```bash
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly

# 1) 重建实时四分类 checkpoint（约 106 s CPU；victim8 仅用于训练后自检）
.venv/bin/python lab/train_live_multiclass.py

# 2) 回放校验（写 mode=replay 状态）
.venv/bin/python lab/live_monitor_multiclass.py \
  --mode replay \
  --replay-pcap datasets/experiments/vm_lab/new_machine8_attack.pcap \
  --state web/data/multiclass_live_state.json \
  --campaign replay_victim8_attack

# 3) 网页已经由 victim8 的 HTTP 服务提供（http://192.168.64.17:8765/）
#    如需重启 VM 内服务：在 victim8 运行 /home/debian/vm_dashboard/start_web_dashboard.sh
#    host 备用：.venv/bin/python lab/serve_dashboard.py 8765 --no-open

# 4) 真实 live campaign（约 4 分钟；默认会 scp 状态到 victim8）
.venv/bin/python lab/run_live_multiclass_campaign.py

# 可选：5 窗版本（末尾多一个 Normal 窗）
.venv/bin/python lab/run_live_multiclass_campaign.py --tail-normal
```

旧 AE 回放页：`http://192.168.64.17:8765/anomaly.html`  
四分类测试数据重建：`.venv/bin/python lab/build_multiclass_dashboard_data.py`

---

## 6. 文件清单

| 文件 | 状态 |
|---|---|
| `web/index.html` | 新交互式 Web 看板（默认入口） |
| `web/multiclass.css` / `web/multiclass.js` | 新看板样式与交互逻辑 |
| `web/anomaly.html` | 旧 AE 回放页（原 `web/index.html` 移入） |
| `web/data/multiclass_dashboard.json` | 含 per-budget 的测试数据 |
| `web/data/multiclass_live_state.json` | 最近一次 live campaign 的完成状态 |
| `web/screenshots/multiclass-web-test.png` | 留出测试页截图 |
| `web/screenshots/multiclass-web-live.png` | 实时页（DoS 窗口）截图 |
| `lab/train_live_multiclass.py` | 训练/导出 3-seed live checkpoint |
| `lab/live_monitor_multiclass.py` | 实时/回放/目录推理 monitor |
| `lab/run_live_multiclass_campaign.py` | 4 分钟 live campaign 编排 |
| victim8 `start_web_dashboard.sh` / `start_web_kiosk.sh` | VM 内 HTTP 服务 + Firefox kiosk |
| `lab/live_multiclass_state.pt` | 3-seed checkpoint（gitignored） |
| `lab/live_multiclass_schedule.json` | 最近 campaign 的时间表 |
| `lab/build_multiclass_dashboard_data.py` | 测试数据生成器（增加 per-budget） |
| `lab/serve_dashboard.py` | 静态服务 + no-store headers |
| `web/data/c8_replay.json` / `web/app.js` / `web/style.css` | 旧 AE 页面资源，保留 |
