# 助手交接文档（毕业设计网络异常检测项目）

> 最后更新：2026-12-29 16:33（Asia/Shanghai）  
> 给下一位接手/续接的助手看。**先读本文件**，再看 `HANDOVER.md`、`README.md` 和 `docs/85`–`docs/87`。  
> 因 DeepSeek 服务器出现波动，本文件重点记录：项目现在在哪、怎么恢复运行、已经做了什么、还有什么没做/有坑。

---

## 0. 30 秒速览

- **项目新路径**：`/Users/polaris/项目/2027-thesis-network-anomaly`
- **用户说的 `/polaris/项目` 并不存在**；本机实际新建的是 `/Users/polaris/项目`（即 `~/项目`），项目放在其下，保留原目录名。
- **旧路径**：`/Users/polaris/Documents/deepseek-harness/default-workspace/2027-thesis-network-anomaly` 已移除，无软链接。
- **项目大小**：约 199 GB（`datasets/` 约 192 GB，Git 不跟踪；关键是别误删/误移动）。
- **Git**：`main` 已推送到 `git@github.com:shixusongpolaris-droid/2027-thesis-network-anomaly.git`，最新提交 `3dc6eb1`。
- **当前服务（2026-12-29 16:33 快照）**：
  - 8765 看板：`http://127.0.0.1:8765/`（pid 93306）
  - 8765 实时拓扑：`http://127.0.0.1:8765/topology.html`
  - 8766 攻击控制台：`http://127.0.0.1:8766/`（pid 93311）
  - 常驻监听：`lab/victim8_realtime_service.py`（pid 93314）
  - 3 台 UTM VM 均 `started`：`lab-victim8`、`lab-attacker`、`lab-normal8`
  - 迁移后新历史：11 个窗口（16:25–16:35），其中 16:34 窗为 **Scan 1080**（attacker 1024，1 条 Scan 告警）；历史从 16:25 重新累积。
- **当前没有未提交的代码改动**（写本文件后会再提交一次）。
- **两个用户提出但尚未完成的任务**：① 用 domcraft 美化前端布局；② 优化模型并缩短检测窗口、解决 BruteForce 漏检。
- **最严重的未修 bug**：`tcpdump -G 60` 实际 60–66 秒轮转，窗口持续漂移；它会导致顺序攻击被切窗、BruteForce 漏检。详见 §6.1。

---

## 1. 项目位置与迁移记录

### 1.1 路径

| 项目 | 值 |
|---|---|
| 新根目录 | `/Users/polaris/项目/2027-thesis-network-anomaly` |
| 用户原话 | “迁移到 `/polaris/项目`” |
| 实际目录 | `/Users/polaris/项目`（`/polaris` 根目录不存在） |
| 旧根目录 | 已不存在 |
| 迁移方式 | 同 APFS 卷 `mv`，瞬时完成，不复制 199 GB 数据 |
| 迁移详情 | [docs/87](docs/87-毕业设计项目整体迁移到用户项目目录.md) |

如果用户坚持要真正位于 `/polaris/项目`，需要先确认目标位置（本机根目录没有 `/polaris`）；不要在未确认时创建根目录或搬第二次。

### 1.2 `.venv` 迁移修复（重要）

旧 `.venv` 不能直接搬移，已修复：

- `.venv/bin/python3` 原本绝对指向旧 `.tools/python/bin/python3`，已改为指向新路径。
- `.venv/pyvenv.cfg`、`.venv/bin/*`、`.venv-lab/bin/*` 等 59 个文本文件里的旧绝对路径已替换为新路径。
- `docs/` 中旧项目绝对路径已批量替换为新路径（历史文档里的旧日志文字可能仍有残留）。
- 验证通过：`.venv/bin/python` = 3.12.16；`torch 2.15.0`、`torch_geometric 2.8.1`、`pandas 3.0.1`、`numpy 2.3.5` 可导入；`.venv-lab/bin/cicflowmeter --help` 可运行。

**如果以后再次移动项目**：必须重新修 `.venv/bin/python3` 符号链接、`.venv`/`.venv-lab` 的 `pyvenv.cfg`、`bin/*` shebang / activate 脚本，以及 docs 中路径；或者重建 venv。否则 8765/8766/常驻监听都会启动失败。

### 1.3 Git 与备份现实

- 远程仓库：`git@github.com:shixusongpolaris-droid/2027-thesis-network-anomaly.git`
- 迁移已提交：`3dc6eb1`（`Migrate project to ~/项目 ...`）
- 提交历史中与近期工作相关：
  - `6e707b8` 常驻监听 + 拓扑页
  - `7d5424b` / `f5377bb` 混合攻击实测与线索
  - `eda432f` 8765 看板信息架构调整
  - `3dc6eb1` 项目迁移 + 归档漏检证据
- **注意**：`datasets/`（约 192 GB 原始数据）被 `.gitignore` 忽略，**不在 GitHub 上**，只存在本机磁盘。代码/配置/文档在 Git；如果磁盘故障，需要另行备份 `datasets/`。
- 因 DeepSeek 服务器不稳定，**重要改动后应尽早 `git add/commit/push`**。

---

## 2. 当前运行环境与恢复方法

### 2.1 三台 VM（UTM）

| 主机 | IP | 角色 |
|---|---|---|
| `lab-victim8` | `192.168.64.17` | 被监控中心，运行 HTTP 80/8080、iperf 5201 |
| `lab-attacker` | `192.168.64.3` | 攻击机，跑 nmap / hydra / hping3 |
| `lab-normal8` | `192.168.64.18` | 正常背景流量，运行 `lab/normal15_loop.sh` |

SSH：`ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes debian@192.168.64.17`（attacker 用 `.3`，normal8 用 `.18`）。

### 2.2 当前进程快照（2026-12-29 16:33）

```text
93306  .venv/bin/python lab/serve_dashboard.py 8765 --no-open
93311  .venv/bin/python lab/attack_console.py 8766 --no-open
93314  .venv/bin/python -u lab/victim8_realtime_service.py
```

- PID 文件：`/tmp/serve_dashboard.pid`、`/tmp/attack_console.pid`、`/tmp/victim8_realtime_service.pid`、`/tmp/victim8_realtime_service_shell.pid`。
- 日志：`/tmp/serve_dashboard.log`、`/tmp/attack_console.log`、`/tmp/attack_console_job.log`、`/tmp/victim8_realtime_service.log`。
- 8765 与 8766 对 `127.0.0.1` 开放；常驻监听还通过 SSH 控制 victim8/normal8 的抓包与背景循环。

### 2.3 健康检查（先跑这一组）

```bash
cd '/Users/polaris/项目/2027-thesis-network-anomaly'
date '+%H:%M:%S'
ps -eo pid,etime,args | grep -E 'serve_dashboard.py|attack_console.py|victim8_realtime_service.py' | grep -v grep
curl -s -o /dev/null -w '8765=%{http_code}\n' http://127.0.0.1:8765/
curl -s -o /dev/null -w 'topology=%{http_code}\n' http://127.0.0.1:8765/topology.html
curl -s -o /dev/null -w '8766=%{http_code}\n' http://127.0.0.1:8766/
curl -s http://127.0.0.1:8766/api/status | .venv/bin/python -c "import sys,json; s=json.load(sys.stdin); print('realtime',s.get('realtime'),'dash',s.get('dashboard_ok'),'busy',s.get('busy'))"
.venv/bin/python - <<'PY'
import json
s=json.load(open('web/data/realtime_state.json'))
print('status',s.get('status'),'updated',s.get('updated_at'),'windows',len(s.get('windows',[])),'alerts',len(s.get('alerts',[])))
for w in s.get('windows',[])[-5:]: print(w['time'],w['pred_type'],w['n_flows'],w['alert'])
PY
tail -8 /tmp/victim8_realtime_service.log
ssh -o ConnectTimeout=5 -o BatchMode=yes -o StrictHostKeyChecking=no debian@192.168.64.17 'ls -l --time-style=+%H:%M:%S /tmp/victim8_realtime/cap | tail -3'
```

健康标准：三个进程都在；HTTP 200；`realtime.running=true`；`realtime_state.windows` 每分钟增加；远程 `/tmp/victim8_realtime/cap` 有新 pcap 且 `tcpdump -i enp0s1` 进程存在（含 `-G 60` 的抓包和 `-nn -tt -l -q` 的实时文本抓包）。

### 2.4 重启全部服务（从新路径）

```bash
cd '/Users/polaris/项目/2027-thesis-network-anomaly'

# 仅当服务没在跑时执行；重复启动会因 pid 文件报错
rm -f /tmp/serve_dashboard.log
nohup .venv/bin/python lab/serve_dashboard.py 8765 --no-open > /tmp/serve_dashboard.log 2>&1 &
echo $! > /tmp/serve_dashboard.pid

rm -f /tmp/attack_console.log
nohup .venv/bin/python lab/attack_console.py 8766 --no-open > /tmp/attack_console.log 2>&1 &
echo $! > /tmp/attack_console.pid

rm -f /tmp/victim8_realtime_service.log
nohup .venv/bin/python -u lab/victim8_realtime_service.py > /tmp/victim8_realtime_service.log 2>&1 &
echo $! > /tmp/victim8_realtime_service_shell.pid
```

常驻服务会等到下一个整分 +0.6s 才开始抓包，首个窗口在下一分钟结束后约 5–15 秒出结果。启动它会自动检查/启动 victim8 HTTP/iperf 服务和 normal8 背景循环。

### 2.5 停止全部服务

```bash
# 先优雅停止常驻监听（会清理远端 tcpdump + normal loop）
kill -INT "$(cat /tmp/victim8_realtime_service.pid)"
# 等 2–5 秒；确认不再运行
ps -eo pid,args | grep victim8_realtime_service | grep -v grep || true

# 停止 8765 / 8766
kill "$(cat /tmp/serve_dashboard.pid)" 2>/dev/null || true
kill "$(cat /tmp/attack_console.pid)" 2>/dev/null || true

# 也可以让 8766 的“停止当前任务”一并停常驻监听
```

如果常驻服务异常退出、PID 文件残留：`pkill -f 'lab/victim8_realtime_service.py'`，再确认远端 `pkill -f 'tcpdump -i enp0s1.*victim8_realtime'` 和 normal loop 已停。

---

## 3. 项目目标与用户偏好（不要违背）

- 用户做的是**毕业设计/论文演示**：实时网络流量检测 + 自动告警 + 流量拓扑；不是商业安全产品。
- **必须诚实**：
  - 模型只用网络流量（flow 统计 + 因果时序 + host/service 图），**不接主机日志/系统状态**，不是 360 终端安全软件，不是未知攻击/0-day 检测。
  - 当前是**有监督 4 分类**：Normal / Scan / DoS-DDoS / BruteForce；不是 normal-only 异常检测。
  - **不能用预录攻击历史预热**：用户明确反对“作弊式”用上次 Scan 历史让 Brute 看起来能冷启动。历史必须是本次真实运行的窗口。
  - `plan_label` / 计划标签只用于演示核对，**不参与模型推理**。
  - 混合攻击是训练分布外，不能声称已可靠多标签检测。
- 用户偏好中文、直接、不吹、给实测数字和边界。
- 不要关闭用户系统代理/服务；不要擅自启动 UTM VM（当前这套是用户明确要求启动并保留的，重启/停掉前要慎重）。
- 演示时老师可能看：8765 实时检测、拓扑页、8766 只发攻击。

---

## 4. 近期完成的工作（按时间顺序）

### 4.1 常驻实时监听 + 拓扑页（commit `6e707b8`，docs/85）

- `lab/victim8_realtime_service.py`：
  - victim8 上持续 `tcpdump -G 60` 写 `/tmp/victim8_realtime/cap/cap_*.pcap`；
  - Mac 常驻循环读取完整 pcap → `cicflowmeter` → 99 维特征 → 3-seed 时序异构图 GAT → 60 秒窗口预测；
  - 写 `web/data/realtime_state.json`（最多 48 窗、告警事件、每个 peer 的预测汇总）；
  - 另起一条轻量文本 `tcpdump` 做**当前分钟实时流量统计**，写 `web/data/topology_live.json`（只用于拓扑展示，不参与攻击判定）；
  - 启动 normal8 背景循环（可用 `--no-normal-loop` 关闭）。
- 8765 新增 `web/topology.html`：
  - 中心 victim8，外围 attacker/normal8；
  - 实时流量蓝/灰边 + 窗口预测攻击边（Scan 黄、BruteForce 红、DoS 紫）；
  - 红色告警条、最近告警、窗口列表、对端 IP 明细、告警声音开关；
  - 页面每 1 秒轮询。
- 实测自动检出：14:57 Normal 46、14:58 Normal 56、14:59 Scan 1080、15:00 BruteForce 62、15:01 DoS 3056；3 条自动告警；告警在窗口结束后约 3–12 秒写入。
- 8766 集成：常驻运行时禁用“完整演示/单演示”，只保留“只发送攻击”；停止任务会同时停常驻监听；页面有拓扑页入口。

### 4.2 混合攻击实测（docs/85 §7；commits `7d5424b`、`f5377bb`）

- 同一窗口同时 Scan+BruteForce+DoS（15:08 窗，4097 flows，attacker 4041，含 18 条 SSH 流量）：
  - 模型 flow 级：Normal 56 / **Scan 1022** / **DoS 3019** / **BruteForce 0**；
  - 窗口主类型 DoS/DDoS，只产生 **1 条 DoS 告警**；
  - 拓扑页同时画出 Scan+DoS 两条边，明细显示 Brute 0；
  - 原始 SSH 流量存在但没有任何一条被判 Brute。
- 结论：模型是**单标签窗口分类**；`pred_type = 预测攻击 flow 最多的类`；告警按主类型只出一条；拓扑多边只是 `pred_counts` 可视化，不是多标签告警。
- 另一个实测（15:05/15:06，被窗口边界切开）：15:05 窗 Scan 1022+DoS 3010、Brute 0（含 10 条 SSH flow）；15:06 窗 Brute 8。说明 Brute 在 Scan/DoS 同窗时被压制。
- 截图：`docs/screenshots/20261229_mixed_attack_topology.png`。
- 尚未解决：告警条把总攻击 flow 挂在主类型名下（如 `DoS/DDoS 4041` = Scan 1022 + DoS 3019），容易误读。

### 4.3 8765 看板信息架构调整（commit `eda432f`，docs/86）

旧问题：实时检测读的是旧演示状态 `multiclass_live_state.json`，所以常驻服务运行时主看板停留在 14:44；回放读 12-28 的静态留出测试；留出测试没解释。

现在：

1. **实时检测**：优先读 `realtime_state.json`，2 秒刷新；兼容旧演示模式（常驻未运行时可选 `multiclass_live_state.json`）；常驻停止显示历史快照；计划标签改为“窗口来源”。
2. **最近回放**：回放当前实时状态中最近窗口（常驻最多 48 窗），支持播放/暂停、上一步/下一步、重置、1×/2×/4×、时间线、预测攻击窗口快速跳转；无人工真实标签，只展示模型预测；不再回放旧留出测试。
3. **离线评估**（原“留出测试”）：保留 36 窗/5,825 flow 的静态留出评估、full/5%/1% 标签预算、混淆矩阵/Recall/F1/预算对比；顶部加说明“这是离线评估，不是实时”。
4. 支持 `?tab=live|replay|test` 深链。
5. 用 Chrome headless + CDP 验证过：实时 18 窗、回放 15:08 告警、下一步、播放、离线评估 6 行；截图 `docs/screenshots/20261229_dashboard_live.png`、`20261229_dashboard_replay.png`。

**注意**：当前页面如果浏览器开着旧缓存，需刷新；JS 版本 `v=20261229a`。

### 4.4 项目迁移（commit `3dc6eb1`，docs/87）

- 整个项目迁移到 `/Users/polaris/项目/2027-thesis-network-anomaly`；旧路径已移除。
- 迁移前归档运行证据到 `results/realtime_archive_20261229/`（见 §6.2）。
- 迁移后修 `.venv`，重启三服务，16:25 首个新窗口正常。
- 迁移后于 16:35:02 通过 8766 发了一次只 Scan 攻击，16:34 窗（因漂移标签为 16:34）自动检出 **Scan 1080**（attacker `.3` 1024，告警 1 条），并在迁移后的最近回放中可点击显示“回放告警 · Scan”；说明迁移后 8766→常驻检测→告警→回放链路正常。

---

## 5. 模型、数据与基线摘要

### 5.1 当前线上模型

- 文件：`lab/live_multiclass_state.pt`（由 `lab/train_live_multiclass.py` 训练）。
- 模型：**3-seed 时序异构图 GAT**；节点 flow / host / service；flow 节点 99 维（76 flow 特征 + 23 维因果时序历史特征）；关系特定 GAT 参数。
- 窗口：60 秒；输出每条 flow 四分类；窗口 `pred_type` = 预测攻击 flow 最多的攻击类；若没有攻击 flow → Normal；有攻击 flow → 一条告警。
- 训练数据（docs/73）：20 个文件（c6/c7/c8 + victim2–victim7 的 normal / attack / normal_ext / attack_ab 等），199 个 1 分钟窗口、58,303 条 flow；Normal 13,896、Scan 11,876、DoS 32,327、BruteForce 204（0.35%）。
- **每个训练窗口只含一种攻击类型**，没有混合攻击窗口（建图前已核验）。
- victim8 留出评估（36 窗 / 5,825 flow）：full/1% 等指标见 docs/73；flow-level 结果接近天花板，但 Brute 只有 17 条，同 lab/day，非 open-world，不能过度外推。
- 其他研究线（CICIDS 六分类、E-GraphSAGE 边级、二分类、LOVO、XGBoost/MLP 基线等）见 docs/79–83；不要把它们和当前 VM 四分类 live 模型混为一谈。

### 5.2 实时依赖与边界（已实测）

- **Scan**：可以无历史、单窗检出（60s）。
- **BruteForce**：需要真实的**前置 Scan 攻击历史**；没有历史或只给 Normal 历史时，单 Brute 会判 Normal（已实测失败）。不能用预录 Scan 历史替代（用户明确反对）。
- **DoS**：只需要真实的 Normal 预热历史；单冷启动会被判 Normal。
- 完整顺序演示：Normal → Scan → Brute → DoS（4 窗，约 4 分钟）最可靠。
- 混合攻击：当前会漏 Brute、告警只报主类型；OOD。
- 实时流量只用于拓扑展示；攻击判定仍按 60 秒窗口模型。
- 60 秒窗口 = 窗口级准实时，不是逐包实时；告警延迟约 60s + 推理/传输几秒。

### 5.3 可用于短窗/混合实验的数据

- 原始 pcap：`datasets/experiments/vm_lab/*.pcap`（如 `new_machine8_attack.pcap`、`new_machine8_normal_ext.pcap`、`new_machine3..7_attack*.pcap`、`lab_campaign*.pcap` 等）。
- 历史 60 秒 flow 表：`datasets/experiments/vm_lab/*_flows_raw.csv`（已经 cicflowmeter 聚合；短窗需要重新从 pcap 提取）。
- 现有 60 秒图/特征：`datasets/experiments/window_graphs_6class/`、`window_graphs_7class/`、`temporal_features.pkl` 等；训练脚本 `lab/train_live_multiclass.py`，图/特征定义看 `lab/vm_multiclass_gnn.py`。
- 迁移前实时运行证据：`results/realtime_archive_20261229/`（状态、日志、15:18–15:21 四个窗口原始 flow）。
- 迁移后实时窗口：`/tmp/victim8_realtime/work/win_XXXX_flows_raw.csv` 与 `cap_XXXX.pcap`（从 16:25 重新开始）；`/tmp/victim8_realtime/work` 会被新运行复用/覆盖，长期保留请复制到项目内。
- 8766 控制台可发 `attack_only`；原始攻击时序日志在 `/tmp/attack_console_job.log`。

---

## 6. 当前问题清单（按优先级）

### 6.1 P0：常驻采集窗口漂移（未修）

- 现象：victim8 上 `tcpdump -G 60` 实际创建新文件间隔 **60–66 秒**，相对整分持续后移。
  - 迁移前：14:57 启动，15:03:12、15:04:16、15:05:22、15:06:27、15:07:31、15:08:37、15:09:43… 明显漂移。
  - 迁移后：16:25:00 启动，抓包文件变为 16:30:23、16:31:28、16:32:33…，约 +5 秒/分钟。
- 影响：
  - 服务按文件名 `floor("min")` 标窗口，窗口标签与实际采集区间偏移；
  - 每个“60 秒窗口”实际是 60–66 秒，长于训练窗口，23 维时序特征可能不匹配；
  - 攻击会被窗口边界切开，例如顺序攻击的 Brute 被切到 Scan/DoS 窗里（见 6.2）。
- 建议修法（尚未实施）：
  - 放弃 `tcpdump -G 60` 轮转；改为按墙钟整分启动/停止固定 60 秒抓包，例如远端循环在每分钟边界启动 `timeout -s INT 60 tcpdump ...`（或由 Mac 每窗启停）；
  - 同时验证文件名/标签是否对齐整分；
  - 修改后需重启常驻服务（会清空当前内存历史，不能回填预录历史）。
- 不要只改窗口标签“看起来对”；模型输入窗口长度和采集区间要真实对齐。

### 6.2 P0：顺序攻击中的 BruteForce 漏检（用户 2026-12-29 15:19–15:21 实测）

用户在 8766 跑了一次顺序攻击（计划：15:19:02 scan、15:20:02 bruteforce、15:21:02 dos）。常驻服务检测结果：

| 窗口标签 | 预测 | 总 flow | attacker flow | 备注 |
|---|---|---:|---:|---|
| 15:18 | Scan | 812 | 756 | nmap 主体 |
| 15:19 | Scan | 333 | 277 | 预测 `Scan 268 + DoS 9`，**Brute 0**；原始 attacker dport22 = **9** 条 |
| 15:20 | DoS/DDoS | 1156 | 1103 | 预测 `DoS 1103`，**Brute 0**；原始 attacker dport22 = **8** 条 |
| 15:21 | DoS/DDoS | 1962 | 1906 | DoS 尾部，无 SSH |
| 15:22 | Normal | 56 | 0 | 恢复 |

- 告警只有：15:18 Scan 756、15:19 Scan 277、15:20 DoS 1103、15:21 DoS 1906；**无 BruteForce 告警**。
- 原始证据：hydra 的 SSH 流量（约 17 条）被漂移窗口切分，9 条进入 15:19 窗（与 Scan 尾部同窗），8 条进入 15:20 窗（与 DoS 同窗）；两个窗里模型都没把它们判成 Brute。
- 迁移前归档（可离线复现）：
  - `results/realtime_archive_20261229/realtime_state_before_migration.json`（48 窗完整状态）
  - `results/realtime_archive_20261229/victim8_realtime_service.log`
  - `results/realtime_archive_20261229/attack_console_job.log`
  - `results/realtime_archive_20261229/win_0020_flows_raw.csv` ~ `win_0023_flows_raw.csv`（15:18–15:21 原始 flow）
  - `topology_live_before_migration.json`
- 初步结论：不是 hydra 没发包，而是 **窗口漂移切分 + 混合窗中 Brute 被 Scan/DoS 压制**；与 15:08 混合攻击实验一致（同窗 Brute 0）。
- 下一步（与“优化模型+缩短时间”一起做）：
  1. 先修真窗口对齐；
  2. 30 秒短窗数据重切 + 重训基线，观察 Brute 在小窗（8–17 条 flow）是否还保得住；
  3. 混合攻击/多标签训练：构造 Scan+Brute、DoS+Brute 同时出现的混合窗口，flow 级仍四分类，但 window 级用多热标签/每类独立阈值，不再只取 argmax 主类型；
  4. 多尺度历史分支（前 K 个短窗）补短窗历史不足；
  5. 训练时 class-balanced / 稀有类加权；不要只做单一 focal（此前 CICIDS focal 负结果）；
  6. 用真实顺序/混合攻击验证：目标是不再漏 Brute、告警延迟 ≤ 30–35 秒；
  7. 离线验证通过后再接 live；实时演示仍不能用预录历史。

### 6.3 P0/P1：模型是单标签窗口分类，混合攻击 OOD

- 只输出一个窗口主类型和一条告警；拓扑页虽然能显示多类边，但告警不按类别独立触发。
- 证据和边界见 docs/85 §7；同窗同时三种攻击时 Brute 0。
- 需改：多标签/多类独立阈值、混合数据训练、逐类告警与前端展示。当前不能承诺。

### 6.4 P1：前端美化（用户已要求，尚未开始改代码）

- 用户装了 `domcraft` 插件，要求“修改前端页面布局、美化一下；功能问题不大”。
- 已完成：按技能要求跑了一次 domcraft 审计：
  ```bash
  cd '/Users/polaris/项目/2027-thesis-network-anomaly'
  NODE=/Users/polaris/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node
  $NODE "/Users/polaris/.dsh/profiles/desktop/node_modules/dsh-domcraft/bin/domcraft.cjs" audit \
    --host deepseek --repo "$PWD" --json > /tmp/domcraft_audit.json
  ```
  - 结果快照：craftScore 23，6 个文件、637 节点、560 CSS 规则、453 findings。
  - 规则计数：OFF_GRID_SPACING 177、WCAG_CONTRAST_LOW 116、HARDCODED_DARK_HEX 51、UNDERSIZED_UI_TEXT 50、MISSING_INTERACTIVE_STATE 21、EXCESSIVE_NEON_GLOW 11、TINY_BODY_TEXT 9、AI_PURPLE_GRADIENT 6、CRAMPED_PADDING 4、GRID_BACKGROUND 4、RADIUS_CHAOS 1、FONT_SPRAWL 1、BLINKING_CURSOR 1、SIDE_STRIPE_CARD 1。
  - 文件分布：`web/multiclass.css` 155、`lab/attack_console.html` 79、`web/style.css` 73、`web/topology.html` 73、`web/index.html` 51、`web/anomaly.html` 22。
  - **注意误报**：contrast 很多是 CSS 变量/gradient 解析误判（例如把 `#22d3ee` 当成 body 背景）；需要人工确认，不要机械按 fix 改坏设计。
  - 审计 JSON 在 `/tmp/domcraft_audit.json`，服务器/重启后可能丢失，需要时重跑。
- **尚未实施任何美化改动**。建议优先修：
  - 4px/8px 栅格间距、过小字号、交互 hover/focus/disabled 状态；
  - 过强紫渐变/霓虹 glow（AI 味）；
  - 统一 8765 dashboard / topology / 8766 console 的 token 与布局；
  - 保持所有元素 id、data-* 属性、事件绑定不变；改完用 Chrome headless/CDP 验证功能；
  - 技能要求：先 `skill({name:"domcraft"})`；audit 可免费，`locate`/`design-md` 可能需要 Pro，遇到 `proRequired` 如实转告不要绕过。
- 截图与基线：`docs/screenshots/20261229_dashboard_live.png`、`docs/screenshots/20261229_dashboard_replay.png`、`20261229_mixed_attack_topology.png`。

### 6.5 P1：拓扑页告警文案误导（未修）

- 混合窗里告警条/最近告警显示 `DoS/DDoS 4041`，其中 4041 是**所有攻击 flow 总和**（Scan 1022 + DoS 3019），不是 DoS 单类数量；单类 DoS 是 3019。
- 涉及：`web/topology.html` 的 `renderAlert`、`renderAlerts`，以及服务端 `alert` 事件的 `attack_flows` 字段。
- 建议：告警条写“窗口主类型 + 预测构成”；服务端 alert 事件带每类计数；不要把总攻击 flow 挂在主类型名下。

### 6.6 P2：其他已知边界/注意

- 老版演示模式（`multiclass_live_state.json`）仍保留，控制台在常驻运行时禁用“完整/单演示”；主看板会优先常驻，常驻停掉后若旧演示在跑会切到演示状态。
- 最近回放没有人工真实标签；离线评估是 2026-12-28 的静态留出测试，不是实时。
- 常驻服务重启/迁移后历史从 0 重新累积；当前 16:25 起的新历史只有 Normal 窗口。
- 未做开机自启（无 launchd/systemd）；机器/VM 重启后需要按 §2.4 手动启动。
- 8765 看板/拓扑/控制台均为 localhost；8766 控制台可停止常驻监听和远端抓包。
- 当前未启用 `--no-normal-loop`，normal8 背景循环在跑；远端网关 `192.168.64.1` 已从拓扑过滤。

---

## 7. 下一步建议（优先级顺序）

1. **保护项目**：任何改动后尽早 commit + push；大改前确认 `git status`；不要随手删除 `datasets/`、`results/`、`/tmp/victim8_realtime/work`（可能需要用于离线分析）。
2. **前端美化**（用户已提，独立可做）：按 domcraft 审计和人工判断，重做 spacing/对比度/交互态/去紫光；保持功能；用截图 + CDP 验证；更新 docs。
3. **修窗口漂移**：先把抓包改成严格整分 60 秒（或直接做 30 秒），验证文件启动时刻与标签一致；重启常驻监听。
4. **短窗模型实验**：
   - Step A：从现有 pcap 重切 30 秒窗口，保留 victim8 留出；重训现有 temporal hetero GAT 基线；
   - Step B：评估 flow-level 各类 Recall/F1（尤其 Brute）、窗口级误报、victim8 + LOVO；与 60 秒模型对比；
   - Step C：如果掉点，做多尺度（前 K 个短窗历史）与混合攻击训练（Scan+Brute、DoS+Brute、三合一），多标签窗口聚合；
   - Step D：用真实 live 顺序/混合攻击复测，确认 Brute 不再漏检、延迟降到约 30–35 秒；
   - Step E：接入常驻服务/看板/拓扑，更新文档。
5. **真实演示回归**：顺序 Normal→Scan→Brute→DoS（约 4 分钟）与混合攻击；保留诚实边界；不要用预录历史。
6. **更新本文件**：每次重要改动后追加“变更记录”和“当前状态快照”。

---

## 8. 关键文件索引

### 运行/前端

- `lab/victim8_realtime_service.py`：常驻采集 + 60s 窗口推理 + 自动告警 + 实时拓扑统计
- `lab/live_monitor_multiclass.py`：单 campaign/live 推理器；特征、图、窗口汇总、`plan_label_for`
- `lab/attack_console.py` / `lab/attack_console.html`：8766 控制台
- `lab/serve_dashboard.py`：8765 静态服务
- `lab/auto_attack_victim8.py`、`lab/run_live_multiclass_campaign.py`：攻击/演示编排
- `web/index.html`、`web/multiclass.js`、`web/multiclass.css`：8765 主看板
- `web/topology.html`：实时拓扑/告警页
- `lab/live_multiclass_state.pt`：当前 live 模型 bundle

### 数据/结果/文档

- `docs/85-victim8常驻实时监听与拓扑页.md`：常驻服务/拓扑页/混合攻击实测/窗口漂移
- `docs/86-8765看板信息架构调整-实时检测与最近回放.md`：三标签改造
- `docs/87-毕业设计项目整体迁移到用户项目目录.md`：迁移详情
- `docs/73-vm-multiclass-gnn.md`、`docs/76-四分类Web看板与实时流水线.md`、`docs/84-victim8攻击控制台.md`
- `docs/79`–`docs/83`：复现/校准/边级/二分类稳定性/总览（历史研究线）
- `results/realtime_archive_20261229/`：迁移前漏检证据（48 窗状态 + 15:18–15:21 原始 flow + 日志）
- `docs/screenshots/`：20261229 混合攻击/看板截图
- `/tmp/victim8_realtime/work/`：本次运行窗口 pcap + raw flow（会被后续运行覆盖）
- `web/data/realtime_state.json`、`web/data/topology_live.json`：运行时状态（Git 忽略）
- `datasets/experiments/vm_lab/`：VM 原始 pcap / raw flow / 指标；`datasets/experiments/window_graphs_*`：窗口图/特征

### 常用命令

```bash
# 从新路径进入
cd '/Users/polaris/项目/2027-thesis-network-anomaly'

# 看实时状态
.venv/bin/python - <<'PY'
import json
s=json.load(open('web/data/realtime_state.json'))
print(s.get('updated_at'), s.get('status'), len(s.get('windows',[])), len(s.get('alerts',[])))
for w in s['windows'][-8:]: print(w['time'], w['pred_type'], w['n_flows'], w['alert'], w['pred_counts'])
PY

# 发一次只攻击（常驻监听运行时；不要用于交付验收前随意跑）
curl -s -X POST http://127.0.0.1:8766/api/action -H 'Content-Type: application/json' -d '{"action":"attack_all"}'

# 启停
# 启动/停止见 §2.4 / §2.5

# Git
git status --short
git log -5 --oneline
git push origin main
```

---

## 9. 当前实况快照（2026-12-29 16:33）

- 项目路径：`/Users/polaris/项目/2027-thesis-network-anomaly`
- 旧路径：不存在
- Git：clean at `3dc6eb1`（写本文件后追加提交）；remote `origin` 正常
- 8765/8766/拓扑：HTTP 200；`realtime.running=true`、`dashboard_ok=true`
- 常驻状态：`status=running`，`updated=16:36:00` 左右，11 窗（16:25–16:35；16:34 窗 Scan 1080、1 条告警，其余 Normal）；远程抓包文件持续产生
- VMs：lab-victim8 / lab-attacker / lab-normal8 均 started
- 磁盘：926Gi 总，607Gi 可用
- 迁移前漏检证据：`results/realtime_archive_20261229/` 已归档
- 未完成任务：前端美化（domcraft 审计已做，未改代码）；模型优化 + 缩短窗口（仅完成漏检诊断，未开始训练）；窗口漂移未修
- 服务器波动风险：代码/文档/归档已 push；`datasets/` 仅本机，不在 Git

---

## 10. 变更记录（后续请追加）

| 时间 | 变更 | 提交/文件 |
|---|---|---|
| 2026-12-29 14:56 | 常驻监听 + 拓扑页 | `6e707b8`、docs/85 |
| 2026-12-29 15:10 | 混合攻击实测 | docs/85 §7、`7d5424b` / `f5377bb` |
| 2026-12-29 15:17 | 8765 看板三标签改造 | `eda432f`、docs/86 |
| 2026-12-29 16:23 | 整体迁移到 `~/项目` + venv 修复 + 归档 | `3dc6eb1`、docs/87 |
| 2026-12-29 16:33 | 本交接文档创建 | `4d93e29` |
| 2026-12-29 16:36 | 迁移后 Scan 只攻击验证：16:34 窗 Scan 1080，告警 1 条，回放可点；更新快照 | 待提交 |
