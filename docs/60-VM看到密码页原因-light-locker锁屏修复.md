# 为什么打开 VM 看到的是输入密码页面：light-locker 锁屏

日期：2026-12-28 12:56

## 现象

用户点击 UTM 里的 VM，看到 Debian 密码/锁屏页面，一直没看到 Tk 看板。

## 原因

1. **不是自动登录失效**：
   - `/etc/lightdm/lightdm.conf.d/50-lab-autologin.conf` 存在：
     ```
     [Seat:*]
     autologin-user=debian
     autologin-user-timeout=0
     autologin-session=xfce
     ```
   - 自动登录后 Xfce 和看板进程都正常启动（`vm_live_dashboard.py` 在跑）。
2. **`light-locker` 在 Xfce 启动后运行，空闲/屏保后锁屏**：
   - `/etc/xdg/autostart/light-locker.desktop` 自动启动 `light-locker`；
   - 锁屏后看到的是 light-locker 的密码界面，不是登录 greeter；
   - 所以“刚启动能看到，过一会儿/点开时变密码页”。
3. 其它可能混淆的情况：
   - 只有 victim 系列有自动登录/Tk 看板；`lab-normal`、`lab-attacker`、基础 `Debian 11 (Xfce)` 模板没有；
   - 最新看板只在 `lab-victim4` 上（`vm_live_dashboard.py` + v1/live_campaign4e 状态）；旧 victim1/victim5 是早期 clone，仍可能显示旧看板/旧状态；
   - 之前按用户要求退出过 UTM/VM；VM 停止时点开当然没有屏幕。

## 修复（victim4、victim5、lab-victim）

- 用户级 autostart 覆盖，禁用 light-locker：
  `~/.config/autostart/light-locker.desktop` → `Hidden=true`，`X-GNOME-Autostart-enabled=false`；
- `pkill -x light-locker`；
- `xfce4-power-manager` 设置：
  - `dpms-enabled=false`；
  - `blank-on-ac=0`、`dpms-on-ac-sleep=0`、`dpms-on-ac-off=0`；
  - `lock-screen-suspend-hibernate=false`、`lock-screen-sleep=false`；
- `/home/debian/vm_dashboard/start.sh` 加 `xset s off -dpms`；
- victim4 已 `systemctl restart lightdm` 验证：
  - 自动登录 Xfce；
  - 无 `light-locker`；
  - `LockedHint=no`；
  - `vm_live_dashboard.py` 正常启动，截图确认看板正常显示。

## 现在怎么看

- 打开 UTM → 双击 **lab-victim4** 的窗口（或选中后 Open Display）；
- 应直接进入 Xfce + 全屏 Tk 看板，不需要密码；
- 当前看板显示的是**上一次 live4e 的最终状态（含 11:13 误报）**，不是正在实时检测；v2 live 还没重跑；
- 如果仍出现密码页：用户名/密码都是 `debian`（小写），然后 `systemctl restart lightdm` / 重新登录即可；但锁屏已禁用，正常不会再出现。
