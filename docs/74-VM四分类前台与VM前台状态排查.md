# VM 四分类前台 + VM 前台状态排查

日期：2026-12-28 16:20–16:25

## 1. 用 computer-use 实际看到的 UTM 窗口

| UTM 窗口 | 前台内容 | 说明 |
|---|---|---|
| lab-victim4 | 旧版 AE 异常检测看板，停在 11:13 | 旧 live4e 状态；不是新四分类 |
| lab-victim5 | 旧版回放看板（21:56） | 旧 clone 的状态 |
| lab-victim | 旧版回放看板（21:56） | 旧 clone 的状态 |
| lab-victim6 | 旧版回放看板（21:56） | 重启 lightdm 后恢复显示 |
| lab-victim7 | 旧版回放看板（21:56） | 重启 lightdm 后恢复显示 |
| **lab-victim8** | **新的 VM 四分类 GAT 前台** | Macro-F1 1.0000；四类 Recall 1.0；3/3 攻击窗；30/30 正常窗；混淆矩阵；6 个攻击 capture 窗 |
| lab-normal4/6/7 | 黑屏 `Display output is not active.` | 后端 normal，无 GUI 看板，DPMS 关屏 |
| lab-attacker | 黑屏 `Display output is not active.` | 后端攻击机，无 GUI 看板 |
| **lab-normal8** | **Debian 密码登录框** | normal/attacker 从未配置 autologin；它不是看板机；不是锁屏 bug |
| lab-victim6/victim7 原本 | `Display output is not active.` | **DPMS 屏幕被关**（`xset q` 显示 Monitor is Off）不是密码页 |

## 2. “为什么还是需要解锁”

原因有两类：

1. **victim6/victim7/victim8 复制自旧 clone，仍带 light-locker + DPMS**：
   - 之前只修了 victim4/victim5/lab-victim；
   - 新 clone 的 `light-locker` 还在运行，DPMS 600 秒关屏；
   - UTM 上显示 `Display output is not active.` 是 **DPMS 关屏**，不是登录锁屏；
   - 已对 victim6/7/8 写入 `~/.config/autostart/light-locker.desktop`（Hidden=true）、pkill light-locker、关闭 xfce4-power-manager 的 dpms/blank/lock、`xset s off -dpms`，并重启 lightdm；
   - 验证：victim6/7 恢复旧看板，victim8 显示新四分类前台；DPMS Disabled，无 light-locker。
2. **lab-normal8 的密码框**：
   - normal/attacker 是后端机器，从来就没有配 autologin/Tk 看板；
   - 打开 lab-normal8 看到的是 Debian greeter 密码框，不是应该用来看板的 victim；
   - 不需要的话不要打开 normal/attacker；最新多分类前台看 **lab-victim8**，最新异常检测看 **lab-victim4**（但都是旧状态，不是实时）。

## 3. 新四分类前台（victim8）

- 文件：`lab/vm_multiclass_dashboard.py`、`web/data/multiclass_dashboard.json`；
- VM 内部：`/home/debian/vm_dashboard/vm_multiclass_dashboard.py`、`multiclass_dashboard.json`、`start_multiclass.sh`；
- 页面内容：
  - 标题：VM 实验床 · 攻击类型识别；
  - Macro-F1 1.0000 / Accuracy 1.0000 / 攻击窗口 3/3 / 正常窗口 30/30；
  - Normal/Scan/DoS-DDoS/BruteForce 四类 Recall、support、F1；
  - 4×4 混淆矩阵；
  - 标签预算 full / 5% / 1% 的 GAT vs MLP-99 对比；
  - victim8 attack capture 6 个窗口的真实/预测类型与判定；
  - 脚注：victim8 留出、同 lab/day、3 攻击窗、Brute 17 条、MLP-99 full 0.9998 等 caveat。
- 截图：`web/screenshots/vm-multiclass-dashboard.png`
- 数据来自 `results/vm_multiclass_gnn.json`；由 `lab/build_multiclass_dashboard_data.py` 生成。

## 4. 当前状态

- victim8 前台：新四分类 GAT 看板（已截图确认）；
- victim6/7 恢复显示旧回放看板；victim4/5/lab-victim 仍为旧异常检测画面；
- normal4/6/7/attacker 黑屏属正常后端无 GUI；normal8 密码框是后端无 autologin；
- 多分类看板是**留出测试结果展示**，不是实时抓包；victim8 盲测结果由 GNN 四分类线提供。

## 5. 2026-12-28 21:25 复启后的状态

- 用户允许后重新启动全部 **11 台 VM**（`utmctl list` 为 11 started），UTM 保持运行；
- 复启时 victim4/5/6/7/8 与旧 lab-victim 的 XFCE 会话恢复出了 **“Log out debian”** 弹窗，覆盖在看板上；这是 XFCE 注销/关机会话弹窗（不是 light-locker 锁屏，也不是 normal 的 LightDM 登录框）；
- 用 CUA 逐个聚焦窗口按 Esc 关闭弹窗后确认：
  - **lab-victim8**：新的四分类 GAT 看板正常显示；
  - **lab-victim4/5/6/7、lab-victim**：旧 AE 看板/回放可见（画面停在旧录制窗口，不是实时抓包，也不是新模型）；
- **lab-normal4/8、lab-attacker** 经 CUA 确认为 LightDM 登录框；normal/attacker 是后端机，本来就没有 autologin/看板，属正常现象；
- 后续除非用户要求，不要停止或重启 VM；victim 上的旧 AE 看板仍是 12-28 16:20 前的冻结状态。

> 2026-12-28 22:40 补充：新的交互式四分类看板与实时流水线另见 [docs/76](76-四分类Web看板与实时流水线.md)。最终方案是 **Mac 网页为主**（`http://127.0.0.1:8765/`），实时数据来自 victim8 抓包，monitor 在 host 推理并把 state 同步到 victim8；victim8 保留镜像 `http://192.168.64.17:8765/` 与 Firefox ESR。旧 AE 看板仍为旧静态/回放。
