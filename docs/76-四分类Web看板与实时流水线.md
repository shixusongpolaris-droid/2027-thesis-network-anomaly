# VM 四分类交互式 Web 看板与实时推理流水线

日期：2026-12-28 21:40–22:40  
状态：**已实现并跑通真实 live campaign**。最终方案是 **Mac 网页为主 + VM 实时数据/镜像**：Mac `http://127.0.0.1:8765/`；victim8 也保留一份镜像 `http://192.168.64.17:8765/` 和 Firefox 前台。旧 AE 回放页 `/anomaly.html`。

---

## 0. 问题与结论

用户指出 victim8 上的四分类前台“交互不够、页面不能刷新、也不是实时”。核对后确认：

1. 之前的四分类前台是 **Tk 桌面程序**（`lab/vm_multiclass_dashboard.py`），不是网页；数据来自一次性生成的 `web/data/multiclass_dashboard.json`，因此**不能刷新、不是实时**。
2. 旧 AE Tk/Web 看板虽然标着 LIVE，但它只是轮询 `live_state.json`；VM 重启后 `live_monitor.py` 没有运行，因此画面停在旧状态，同样不是实时。

本轮做了两件事：

- **交互式 Web 看板**：三个模式——实时监测 / 留出测试 / 回放；支持自动轮询、手动刷新、标签预算切换、范围/真实类型筛选、搜索、行点击详情、播放/暂停/步进/速度、告警窗口点击、回到最新。Mac 网页为主；victim8 也安装 Firefox ESR 并显示镜像。
- **四分类实时流水线**：训练并导出 3-seed full-label 时序异构图 GAT；从 victim8 每分钟 tcpdump 抓包 → cicflowmeter → 99 维特征 → flow/host/service 异构图 → 3-seed 集成 → 写 host 的 `web/data/multiclass_live_state.json`；Mac 网页每 2 秒轮询该文件，同时通过 `--push-state-remote` **scp 同步到 victim8** 作为镜像。

**最新真实 live campaign 结果**（victim8，`live_multiclass_20261228_2234`，4 个 1 分钟窗口；带 2 秒攻击边界保护）：

| 窗口 | 流量 | 预测类型 | 预测 flow 构成 | 攻击 flow 占比 | 计划标签（仅核对） |
|---|---|---:|---|---:|---|
| 22:34 | 56 | Normal | Normal 56 | 0.0% | Normal |
| 22:35 | 1,080 | **Scan** | Scan 1,024 + Normal 56 | 94.8% | Scan |
| 22:36 | 62 | **BruteForce** | Brute 17 + Normal 45 | 27.4% | BruteForce |
| 22:37 | 3,056 | **DoS/DDoS** | DoS 3,000 + Normal 56 | 98.2% | DoS/DDoS |

四个窗口的预测类型与计划标签全部一致。Mac 网页自动刷新用 CDP 验证：页面在 22:33:39 打开时是 `LIVE 实时 / 0 窗`，随后**不刷新浏览器**依次变成 1 窗 Normal → 2 窗 Scan（红色实时告警）→ 3 窗 BruteForce（红色实时告警）→ 4 窗 DoS/DDoS → `SNAPSHOT · 采集已结束`（琥珀色历史告警），全程无 JS 异常。

**抓包边界问题（重要）**：中间一次 campaign（22:28–22:32）的 22:30 窗口被判成了 DoS/DDoS，而不是计划的 BruteForce。原因是 tcpdump 轮转晚约 1 秒，22:31:02 开始的 hping3 DoS 有 73 条 flow 被切进 22:30 窗（该窗同时有 17 条 Brute，按攻击优先口径成了 DoS）。这是抓包边界 blending，不是模型能力变化；现已给 campaign 加 `--attack-delay 2`（默认 2 秒），攻击在分钟边界后 2 秒才开始，最新 22:34 这轮已恢复 4/4 正确。

> 这是**有 target attack labels 的监督 full-label 模型**的实时演示，不是 normal-only 异常检测；模型和缩放器均不使用 victim8 训练。详见 §4 的边界。

---

## 1. 网页体验

入口（Mac 浏览器，主）：`http://127.0.0.1:8765/`  
入口（victim8 镜像，次要）：`http://192.168.64.17:8765/`  
旧 AE 回放（Mac）：`http://127.0.0.1:8765/anomaly.html`

### 1.1 实时监测

- 轮询 `web/data/multiclass_live_state.json`，**每 2 秒**；请求带 `no-store` 与时间戳，服务端也发送 `Cache-Control: no-store`；
- 顶部状态：`实时更新中` / `等待新窗口 · Ns 未更新` / `采集已结束 · 历史快照` / `采集异常`；
- 当前窗口：时间、预测类型、flow 数、攻击 flow 占比、平均四类概率、预测 flow 构成；
- 时间线：每个窗口一根柱，柱高 ∝ √flow 数，颜色 = 预测类型；点击可查看历史窗口；
- 告警列表：只列预测攻击窗口；点击跳转，并触发顶部告警条；
- **历史 vs 实时**：`status=completed` 或正在查看历史窗口时，顶部徽章变为 `SNAPSHOT · 采集已结束`，告警条变为琥珀色 `历史告警`，并写明“上次采集记录，非当前实时攻击”；只有 `status=running` 且查看最新窗口时才是红色实时告警。当前提交的状态是 22:37 DoS 历史快照，所以页面不会把“上次攻击”显示成“现在正在被攻击”；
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
- 实时告警（Mac 网页，22:35 Scan 窗口，红色 LIVE）：`web/screenshots/multiclass-web-live.png`
- 采集结束的历史快照（琥珀色 SNAPSHOT）：`web/screenshots/multiclass-web-snapshot.png`

### 1.5 最终部署：Mac 网页 + victim8 实时数据/镜像

中途曾把页面服务搬到 victim8；用户最终选择的演示方案是：**Mac 网页为主，victim8 提供实时抓包数据并保留一份可选的网页镜像**。最终结构：

1. **Mac 网页主入口**：host 上运行 `lab/serve_dashboard.py 8765 --no-open`，Mac 浏览器打开 `http://127.0.0.1:8765/`；
2. **实时数据来自 victim8**：host 的 `live_monitor_multiclass.py` 通过 SSH/SCP 拉取 victim8 每分钟 pcap，做特征/图/3-seed GAT 推理，写 host 的 `web/data/multiclass_live_state.json`；Mac 网页每 2 秒轮询本机 state；
3. **VM 镜像（可选）**：host 每次 publish 后通过 `--push-state-remote` 把 state scp 到 victim8；victim8 上保留 HTTP 服务（`start_web_dashboard.sh`）和 Firefox ESR 前台（`start_web_kiosk.sh`，XFCE autostart）；镜像地址 `http://192.168.64.17:8765/`；
4. 这样演示时：**在 Mac 浏览器看实时告警**；VM 里的 Firefox 也会同步更新，不依赖 Mac 浏览器窗口。

分工：

- **victim8**：tcpdump 抓包、正常流量/攻击目标、可选网页镜像；
- **attacker / normal8**：攻击脚本与正常背景；
- **Mac host**：实时推理 monitor、主 Web 服务、Mac 浏览器页面。

> 实测：Mac 网页在 22:33:39 打开（`LIVE 实时 / 0 窗`），不刷新浏览器，22:35 收到 Scan 红色告警、22:36 收到 BruteForce 红色告警、22:37 收到 DoS/DDoS 告警，22:38 自动转为 `SNAPSHOT · 采集已结束`。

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
                                                              +--> Mac HTTP 127.0.0.1:8765  <-- Mac 浏览器（主）
                                                              |
                                                              | scp --push-state-remote
                                                              v
victim8 /home/debian/vm_dashboard/web/data/multiclass_live_state.json
        |
        v
victim8 HTTP :8765  <-- victim8 Firefox 镜像 / 宿主机可选访问
```

相关脚本：

| 文件 | 作用 |
|---|---|
| `lab/train_live_multiclass.py` | 用与 `vm_multiclass_gnn.py` 完全相同的训练代码/数据/seed/config 训练 3 个 full-label GAT，导出 checkpoint；自检 victim8 离线指标 |
| `lab/live_monitor_multiclass.py` | 实时/回放/目录三种模式；处理 pcap、写实时 state、可选导出逐 flow audit |
| `lab/run_live_multiclass_campaign.py` | 4 分钟 campaign 编排：victim8 HTTP/iperf、normal8 正常循环、tcpdump、攻击脚本；默认 Normal→Scan→Brute→DoS；攻击在分钟边界后 `--attack-delay 2` 秒启动，避免跨窗污染 |
| `web/index.html` / `web/multiclass.js` / `web/multiclass.css` | 交互式网页；旧 AE 页面移到 `web/anomaly.html` |
| `lab/build_multiclass_dashboard_data.py` | 从 `results/vm_multiclass_gnn.json` 生成 `web/data/multiclass_dashboard.json`（含 per-budget 数据） |
| `lab/serve_dashboard.py` | Mac 主 HTTP 服务（127.0.0.1:8765，no-store）；当前运行 |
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

最新验证 campaign（2026-12-28 22:34–22:38，t0=22:34:02，`--attack-delay 2`）：

- 22:34–22:35 Normal：56 flow，**Normal**；
- 22:35–22:36 Scan（nmap）：1,080 flow，**Scan**（Scan 1,024 + Normal 56）；
- 22:36–22:37 BruteForce（hydra）：62 flow，**BruteForce**（Brute 17 + Normal 45）；
- 22:37–22:38 DoS/DDoS（hping3）：3,056 flow，**DoS/DDoS**（DoS 3,000 + Normal 56）；
- 状态文件 `updated_at=2026-12-28T22:38:10+08:00`，`status=completed`；
- Mac 网页实时轨迹：`LIVE 实时 / 0 窗`（22:33:39 打开）→ 1 窗 Normal → 2 窗 Scan（红色告警）→ 3 窗 BruteForce（红色告警）→ 4 窗 DoS/DDoS（红色告警）→ `SNAPSHOT · 采集已结束`（琥珀历史告警）；全程没有刷新浏览器，无 JS 异常。

更早的两轮：

- **21:57–22:01**（`live_multiclass_20261228_2157`）：四窗也全部预测正确（Normal / Scan / BruteForce / DoS/DDoS），是最初 run；
- **22:28–22:32**（`live_multiclass_20261228_2228`）：22:30 窗口受 1 秒 tcpdump 轮转边界影响，混入 73 条 DoS flow，被预测为 DoS/DDoS（计划标签 BruteForce）；该窗真实含 17 Brute + 73 DoS，按 attack-priority 口径确实是 DoS，但说明**抓包边界会让 1 分钟窗口混合相邻攻击**。加 `--attack-delay 2` 后最新 22:34 轮恢复 4/4 正确。

### 2.4 手动攻击演示（`--manual`）

如果演示时要**自己在 attacker VM 上手动打 victim8**，用 `--manual` 让 Mac 只启动抓包、正常背景、monitor，不自动跑攻击：

```bash
# Mac 终端 1：先确认网页服务在跑（应输出 200）
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8765/
# 若没跑：.venv/bin/python lab/serve_dashboard.py 8765 --no-open

# Mac 终端 1：启动手工演示（必须先 cd 到仓库）
cd /Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly
.venv/bin/python lab/run_live_multiclass_campaign.py --manual
# 可先预览：.venv/bin/python lab/run_live_multiclass_campaign.py --manual --dry-run
```

脚本会：

1. 启动 victim8 的 HTTP/iperf 服务（已有则不动）；
2. 启动 normal8 正常背景；
3. 启动 victim8 每分钟轮转 tcpdump；
4. 启动 Mac 实时 monitor，写 state 并同步 VM 镜像；
5. 打印 `t0` 和每个攻击窗口的**建议开始时间**（带 `--attack-delay 2` 秒保护）；不会自己发起攻击。

然后在 **Mac 终端 2** SSH 到 attacker：

```bash
ssh debian@192.168.64.3
```

按脚本打印的时间，在 attacker 里执行对应命令（脚本也会直接打印这些命令）：

```bash
# Scan 窗口：nmap
sudo -n nmap -sT -Pn -n -p 1-1024 --max-retries 1 --scan-delay 8ms --host-timeout 55s 192.168.64.17 2>&1 | tail -8

# BruteForce 窗口：hydra（SSH 错密码）
printf 'wrongpass%d\n' $(seq 1 50) > /tmp/pwlist_lab.txt
timeout -k 5 40 sudo -n hydra -l demo -P /tmp/pwlist_lab.txt -t 8 -I -q ssh://192.168.64.17 2>&1 | tail -4

# DoS/DDoS 窗口：hping3 SYN
timeout 45 sudo -n /usr/sbin/hping3 -S -p 80 -i u5000 -c 3000 192.168.64.17 2>&1 | tail -3
```

操作要点：

- **按打印的 `HH:MM:SS` 开始**，不要卡在分钟整点；例如窗口建议 `22:44:04` 才开始，提前几秒会把 DoS/Scan flow 切进上一个窗口（22:28 轮次出现过这种情况）；
- 只打某一个攻击也可以，其他窗口保持 Normal 即可；
- 手动窗口结束后 `--manual` 会自己等 monitor 完成并停掉它启动的 tcpdump/normal loop；
- 期间 Mac 网页 `http://127.0.0.1:8765/` 应显示红色实时告警；最后自动变 `SNAPSHOT · 采集已结束`；
- 不要把 `--manual` 和自动 attack 混在一起；需要全自动演示直接用不带 `--manual` 的 campaign（已含 2 秒边界保护）。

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
3. **tcpdump 边界切流**：分钟边界会把跨分钟 flow 切到相邻窗口，因此 live 的 flow 数与离线整段 pcap 略有差异；窗口类型通常仍正确，但 22:28 轮次出现过 1 秒 DoS bleed 把 22:30 窗变成混合窗的案例。已加 `--attack-delay 2` 让攻击在边界后 2 秒启动；这降低边界风险，但不能把 live 计数当成与离线严格相同的逐 flow 复现。
4. **多个 live campaign，但仍只有一个 victim/lab/day**：共跑过 3 轮（21:57、22:28、22:34）；最新 22:34 轮 4/4 正确，22:28 轮受边界影响。仍不是跨环境/跨攻击类型/开放集泛化；四分类离线结果的 caveat（近可分、17 条 Brute、同 lab/day）同样适用。
5. **模型与 scaler 仍用 target-normal**：不是跨域零样本；victim8 不在训练/scaler，但 target-normal scaler 来自 c6–c8 + victim2–7 的正常流量。
6. **full-label 模型**：实时演示使用 100% 训练攻击标签，不是 1%/5% few-shot；few-shot 结果见 docs/75（二分类）/docs/73（四分类）。
7. **Mac 网页为主，VM 是实时数据源/镜像，实时推理仍在 host**：monitor 需要 host 的 Python/PyG 环境；它读 victim8 pcap、写 host state，并 scp 一份到 victim8。Mac `127.0.0.1:8765` 是主入口；victim8 `192.168.64.17:8765` + Firefox 是可选镜像。旧 Tk 静态看板进程还在后台（fallback），旧 AE 页面 `/anomaly.html` 仍是旧回放状态，不是实时。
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

# 3) Mac 主网页（127.0.0.1:8765，已运行；需要时重启）
.venv/bin/python lab/serve_dashboard.py 8765 --no-open
#    可选 VM 镜像：victim8 上 /home/debian/vm_dashboard/start_web_dashboard.sh
#    + Firefox 前台（start_web_kiosk.sh）

# 4) 真实 live campaign（约 4 分钟；默认写 Mac state 并 scp 到 victim8）
#    默认 attack-delay=2s，避免 tcpdump 轮转边界的跨窗污染
.venv/bin/python lab/run_live_multiclass_campaign.py

# 可选：5 窗版本（末尾多一个 Normal 窗）
.venv/bin/python lab/run_live_multiclass_campaign.py --tail-normal
```

旧 AE 回放页：`http://127.0.0.1:8765/anomaly.html`（VM 镜像 `http://192.168.64.17:8765/anomaly.html`）  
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
| `web/screenshots/multiclass-web-live.png` | Mac 网页实时告警截图（22:35 Scan，红色 LIVE） |
| `web/screenshots/multiclass-web-snapshot.png` | 采集结束的历史快照（琥珀色 SNAPSHOT） |
| `lab/train_live_multiclass.py` | 训练/导出 3-seed live checkpoint |
| `lab/live_monitor_multiclass.py` | 实时/回放/目录推理 monitor |
| `lab/run_live_multiclass_campaign.py` | 4 分钟 live campaign 编排（默认 `--attack-delay 2`） |
| victim8 `start_web_dashboard.sh` / `start_web_kiosk.sh` | VM 内 HTTP 服务 + Firefox kiosk |
| `lab/live_multiclass_state.pt` | 3-seed checkpoint（gitignored） |
| `lab/live_multiclass_schedule.json` | 最近 campaign 的时间表 |
| `lab/build_multiclass_dashboard_data.py` | 测试数据生成器（增加 per-budget） |
| `lab/serve_dashboard.py` | Mac 主静态服务 + no-store headers |
| `web/data/c8_replay.json` / `web/app.js` / `web/style.css` | 旧 AE 页面资源，保留 |
