# -*- coding: utf-8 -*-
"""Native Tkinter dashboard for the VM (replay campaign8). Runs inside the VM desktop."""
import json, math, os, shutil, struct, subprocess, sys, time, wave
import tkinter as tk
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE_PATH = HERE / "live_state.json"
try:
    DATA = json.loads(STATE_PATH.read_text(encoding="utf-8"))
except Exception:
    DATA = {}
THRESHOLD = float(DATA.get("flow_threshold", 0.006914857309311628))


BG = "#070d18"
BG2 = "#0b1425"
CARD = "#0f1a2d"
CARD2 = "#0b1526"
LINE = "#24344d"
TEXT = "#e6edf7"
MUTED = "#8fa2bb"
FAINT = "#5f718b"
CYAN = "#22d3ee"
GREEN = "#34d399"
RED = "#fb7185"
RED_DARK = "#7f1d3a"
RED_BG = "#2a0e1a"
AMBER = "#fbbf24"
FONT = "Droid Sans Fallback"
MONO = "DejaVu Sans Mono"


def fmt(v, d=4):
    return f"{float(v):.{d}f}"


def true_text(labels):
    order = ["Normal", "Scan", "DoS/DDoS", "BruteForce", "WebAttack", "Botnet"]
    return "  ·  ".join(f"{k} {labels[k]}" for k in order if k in labels)


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("VM 实验床 · 异常流量监测")
        root.configure(bg=BG)
        try:
            root.attributes("-fullscreen", True)
        except Exception:
            root.geometry("1180x760")
        root.bind("<Escape>", lambda e: root.destroy())
        self.idx = -1
        self.playing = False
        self.ended = False
        self.timer = None
        self.speed = 2
        self.processed = set()
        self.alerts = []
        self.flash_job = None
        self.flash_count = 0
        self.seen = 0
        self.total = int(DATA.get("total_windows", 5))
        self.windows = list(DATA.get("windows", []))
        self.last_mtime = None
        self.campaign = DATA.get("campaign")
        self._build()
        self._enter_live()
        self.root.after(500, self.poll_live)

    # ---------- layout helpers ----------
    def card(self, parent, **kw):
        f = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1, bd=0, **kw)
        return f

    def label(self, parent, text="", size=10, color=TEXT, font=FONT, bg=None, **kw):
        return tk.Label(parent, text=text, font=(font, size), fg=color, bg=bg or CARD, anchor="w", justify="left", **kw)

    def button(self, parent, text, command, primary=False):
        b = tk.Button(parent, text=text, command=command, font=(FONT, 10, "bold"),
                      fg="#ecfeff" if primary else TEXT,
                      bg="#0e7490" if primary else "#101d33",
                      activebackground="#0891b2" if primary else "#162845",
                      activeforeground="#ffffff", relief="flat", bd=0, padx=14, pady=7,
                      cursor="hand2", highlightthickness=0)
        return b

    def _build(self):
        r = self.root
        r.grid_columnconfigure(0, weight=1)
        r.grid_rowconfigure(3, weight=1)

        # alert banner (hidden initially)
        self.banner = tk.Frame(r, bg=RED, height=42)
        self.banner.grid_columnconfigure(1, weight=1)
        bid = tk.Label(self.banner, text="!", font=(FONT, 16, "bold"), fg="#ffffff", bg=RED)
        bid.grid(row=0, column=0, padx=(22, 10), pady=6)
        self.banner_title = tk.Label(self.banner, text="检测到异常流量", font=(FONT, 12, "bold"), fg="#ffffff", bg=RED, anchor="w")
        self.banner_title.grid(row=0, column=1, sticky="w")
        self.banner_detail = tk.Label(self.banner, text="", font=(FONT, 9), fg="#ffe4e6", bg=RED, anchor="w")
        self.banner_detail.grid(row=1, column=1, sticky="w", pady=(0, 4))
        self.banner_time = tk.Label(self.banner, text="", font=(MONO, 18, "bold"), fg="#ffffff", bg=RED)
        self.banner_time.grid(row=0, column=2, rowspan=2, padx=(10, 24))
        self.banner_children = [self.banner, bid, self.banner_title, self.banner_detail, self.banner_time]
        self.banner_shown = False
        # keep space? grid_remove so no gap

        # header
        hdr = tk.Frame(r, bg=BG)
        hdr.grid(row=1, column=0, sticky="ew", padx=24, pady=(8, 2))
        hdr.grid_columnconfigure(0, weight=1)
        left = tk.Frame(hdr, bg=BG)
        left.grid(row=0, column=0, sticky="w")
        tk.Label(left, text="◈  VM 实验床 · 异常流量监测", font=(FONT, 16, "bold"), fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(left, text="CICIDS2017 Normal + 目标 VM Normal  ·  Autoencoder 异常检测", font=(FONT, 9), fg=MUTED, bg=BG).pack(anchor="w", pady=(2, 0))
        badges = tk.Frame(hdr, bg=BG)
        badges.grid(row=0, column=1, sticky="e")
        for txt, col in [("LIVE 实时", "#fda4af"), ("仅正常流量训练", "#99f6e4")]:
            tk.Label(badges, text=txt, font=(FONT, 8, "bold"), fg=col, bg="#131f34", padx=10, pady=5).pack(side="left", padx=(6, 0))

        # controls
        ctl = tk.Frame(r, bg=BG)
        ctl.grid(row=2, column=0, sticky="ew", padx=24, pady=(0, 4))
        self.btn_play = self.button(ctl, "▶ 开始回放", self.start, primary=True)
        self.btn_play.pack(side="left")
        self.btn_pause = self.button(ctl, "⏸ 暂停", self.pause)
        self.btn_pause.pack(side="left", padx=(7, 0))
        self.btn_reset = self.button(ctl, "↺ 重播", self.reset)
        self.btn_reset.pack(side="left", padx=(7, 0))
        tk.Label(ctl, text="实时采集", font=(FONT, 9), fg=MUTED, bg=BG).pack(side="left", padx=(14, 4))
        self.speed_var = tk.StringVar(value="2×")
        om = tk.OptionMenu(ctl, self.speed_var, "1×", "2×", "4×", command=self._speed_changed)
        om.configure(font=(FONT, 9), fg=TEXT, bg="#101d33", activebackground="#162845", activeforeground=TEXT, relief="flat", bd=0, highlightthickness=1, highlightbackground=LINE, padx=8, pady=4)
        om["menu"].configure(bg="#101d33", fg=TEXT, activebackground="#164e63", font=(FONT, 9))
        om.pack(side="left")
        self.speed_menu = om
        self.play_state = tk.Label(ctl, text="● 等待开始", font=(FONT, 9), fg=MUTED, bg=BG)
        self.play_state.pack(side="right")

        # main
        main = tk.Frame(r, bg=BG)
        main.grid(row=3, column=0, sticky="nsew", padx=20, pady=(0, 2))
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, minsize=300, weight=0)
        main.grid_rowconfigure(0, weight=1)
        left_col = tk.Frame(main, bg=BG)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left_col.grid_columnconfigure(0, weight=1)
        left_col.grid_rowconfigure(1, weight=1)
        right_col = tk.Frame(main, bg=BG)
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.grid_columnconfigure(0, weight=1)

        # current card
        cur = self.card(left_col)
        cur.grid(row=0, column=0, sticky="ew")
        cur.grid_columnconfigure(0, weight=1)
        self.current_card = cur
        top = tk.Frame(cur, bg=CARD)
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(6, 0))
        top.grid_columnconfigure(0, weight=1)
        tk.Label(top, text="当前检测窗口", font=(FONT, 8, "bold"), fg=FAINT, bg=CARD).grid(row=0, column=0, sticky="w")
        self.time_label = tk.Label(top, text="--:--", font=(MONO, 20, "bold"), fg=TEXT, bg=CARD)
        self.time_label.grid(row=1, column=0, sticky="w")
        self.status_label = tk.Label(top, text="● 待机", font=(FONT, 10, "bold"), fg=MUTED, bg="#131f34", padx=12, pady=5)
        self.status_label.grid(row=0, column=1, rowspan=2, sticky="e")
        metrics = tk.Frame(cur, bg=CARD)
        metrics.grid(row=1, column=0, sticky="ew", padx=16, pady=(4, 4))
        for i in range(4):
            metrics.grid_columnconfigure(i, weight=1, uniform="metric")
        self.metric_vals = {}
        for i, (key, title) in enumerate([("flows", "窗口流量"), ("score", "异常分数（均值）"), ("threshold", "正常阈值"), ("frac", "超阈值流量占比")]):
            cell = tk.Frame(metrics, bg=CARD2, highlightbackground="#1c2b43", highlightthickness=1)
            cell.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))
            tk.Label(cell, text=title, font=(FONT, 8), fg=MUTED, bg=CARD2, anchor="w").pack(anchor="w", padx=9, pady=(3, 0))
            v = tk.Label(cell, text="--", font=(MONO, 14, "bold"), fg=TEXT, bg=CARD2, anchor="w")
            v.pack(anchor="w", padx=9, pady=(0, 3))
            self.metric_vals[key] = v
        prog = tk.Frame(cur, bg=CARD)
        prog.grid(row=2, column=0, sticky="ew", padx=16, pady=(1, 3))
        prog.grid_columnconfigure(0, weight=1)
        self.progress = tk.Canvas(prog, height=6, bg="#1c2b43", highlightthickness=0)
        self.progress.grid(row=0, column=0, sticky="ew")
        self.progress.bind("<Configure>", lambda e: self._draw_progress())
        self.progress_label = tk.Label(prog, text="窗口 0 / 0", font=(FONT, 9), fg=MUTED, bg=CARD)
        self.progress_label.grid(row=0, column=1, padx=(10, 0))
        self.truth = tk.Label(cur, text="计划标签（仅核对）：—", font=(FONT, 9), fg="#cbd5e1", bg=CARD, anchor="w")
        self.truth.grid(row=3, column=0, sticky="w", padx=16, pady=(0, 5))

        # chart card
        cc = self.card(left_col)
        cc.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        cc.grid_columnconfigure(0, weight=1)
        cc.grid_rowconfigure(1, weight=1)
        ch = tk.Frame(cc, bg=CARD)
        ch.grid(row=0, column=0, sticky="ew", padx=16, pady=(6, 0))
        ch.grid_columnconfigure(0, weight=1)
        tk.Label(ch, text="异常分数趋势", font=(FONT, 8, "bold"), fg=FAINT, bg=CARD).grid(row=0, column=0, sticky="w")
        tk.Label(ch, text="窗口级异常分数", font=(FONT, 12, "bold"), fg=TEXT, bg=CARD).grid(row=1, column=0, sticky="w")
        lg = tk.Frame(ch, bg=CARD)
        lg.grid(row=0, column=1, rowspan=2, sticky="e")
        for txt, col in [("正常", "#2dd4bf"), ("告警", RED), ("阈值线", AMBER)]:
            tk.Label(lg, text="■ " + txt, font=(FONT, 8), fg=col, bg=CARD).pack(side="left", padx=(8, 0))
        self.chart = tk.Canvas(cc, bg=CARD, highlightthickness=0, height=135)
        self.chart.grid(row=1, column=0, sticky="nsew", padx=10, pady=(2, 0))
        self.chart.bind("<Configure>", lambda e: self.draw_chart())
        tk.Label(cc, text="纵轴 = log10(1 + 异常分数 / 阈值)；柱顶数字为原始窗口均值。", font=(FONT, 8), fg=FAINT, bg=CARD, anchor="w").grid(row=2, column=0, sticky="w", padx=16, pady=(0, 4))

        # table card
        tc = self.card(left_col)
        tc.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        tc.grid_columnconfigure(0, weight=1)
        th = tk.Frame(tc, bg=CARD)
        th.grid(row=0, column=0, sticky="ew", padx=16, pady=(5, 1))
        th.grid_columnconfigure(0, weight=1)
        tk.Label(th, text="实时明细", font=(FONT, 8, "bold"), fg=FAINT, bg=CARD).grid(row=0, column=0, sticky="w")
        tk.Label(th, text="窗口检测记录", font=(FONT, 12, "bold"), fg=TEXT, bg=CARD).grid(row=1, column=0, sticky="w")
        tk.Label(th, text="1 分钟窗口 · 实时", font=(FONT, 8), fg=MUTED, bg=CARD).grid(row=1, column=1, sticky="e")
        gridf = tk.Frame(tc, bg=CARD)
        gridf.grid(row=1, column=0, sticky="ew", padx=10, pady=(1, 5))
        headers = ["窗口", "流量", "异常分数", "模型判定", "计划标签（核对）"]
        for c, txt in enumerate(headers):
            gridf.grid_columnconfigure(c, weight=1 if c == 4 else 0, minsize=58 if c < 4 else 0)
            tk.Label(gridf, text=txt, font=(FONT, 8, "bold"), fg=FAINT, bg=CARD, anchor="w").grid(row=0, column=c, sticky="w", padx=8, pady=(0, 4))
        self.rows = []
        for ri in range(self.total):
            cells = []
            for c in range(5):
                lb = tk.Label(gridf, text="—", font=(MONO if c in (0, 1, 2) else FONT, 9), fg=FAINT, bg=CARD, anchor="w")
                lb.grid(row=ri + 1, column=c, sticky="w", padx=8, pady=0)
                cells.append(lb)
            self.rows.append(cells)

        # right: alerts
        ac = self.card(right_col)
        ac.grid(row=0, column=0, sticky="ew")
        ac.grid_columnconfigure(0, weight=1)
        ah = tk.Frame(ac, bg=CARD)
        ah.grid(row=0, column=0, sticky="ew", padx=14, pady=(6, 1))
        ah.grid_columnconfigure(0, weight=1)
        tk.Label(ah, text="告警记录", font=(FONT, 8, "bold"), fg=FAINT, bg=CARD).grid(row=0, column=0, sticky="w")
        tk.Label(ah, text="Alerts", font=(FONT, 12, "bold"), fg=TEXT, bg=CARD).grid(row=1, column=0, sticky="w")
        self.alert_count = tk.Label(ah, text="0", font=(MONO, 10, "bold"), fg=MUTED, bg="#131f34", padx=9, pady=2)
        self.alert_count.grid(row=0, column=1, rowspan=2, sticky="e")
        self.alert_box = tk.Frame(ac, bg=CARD)
        self.alert_box.grid(row=1, column=0, sticky="ew", padx=14, pady=(2, 6))

        # info
        ic = self.card(right_col)
        ic.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ic.grid_columnconfigure(0, weight=1)
        ih = tk.Frame(ic, bg=CARD)
        ih.grid(row=0, column=0, sticky="ew", padx=14, pady=(6, 2))
        tk.Label(ih, text="检测配置", font=(FONT, 8, "bold"), fg=FAINT, bg=CARD).pack(anchor="w")
        tk.Label(ih, text="模型与阈值", font=(FONT, 12, "bold"), fg=TEXT, bg=CARD).pack(anchor="w")
        info = [("模型", "Autoencoder 99 维"), ("训练", "CICIDS Normal 30,000 + target Normal 70%"), ("校准", "target Normal 30%；flow 阈值=99% 分位"), ("攻击标签", "未使用")]
        for i, (k, v) in enumerate(info):
            tk.Label(ic, text=k, font=(FONT, 8), fg=FAINT, bg=CARD, anchor="w").grid(row=i + 1, column=0, sticky="w", padx=(14, 4), pady=1)
            tk.Label(ic, text=v, font=(FONT, 9), fg="#cbd5e1", bg=CARD, anchor="w", wraplength=205).grid(row=i + 1, column=1, sticky="w", padx=(0, 10), pady=1)

        # note
        nc = self.card(right_col)
        nc.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        tk.Label(nc, text="演示边界", font=(FONT, 8, "bold"), fg=FAINT, bg=CARD).pack(anchor="w", padx=14, pady=(6, 0))
        tk.Label(nc, text="这不是“万能 IDS”", font=(FONT, 12, "bold"), fg=TEXT, bg=CARD).pack(anchor="w", padx=14)
        note = ("· 实时抓包：当前 VM 1 分钟窗口 → AE 打分 → 看板。\n"
                "· 计划标签只作核对，不参与告警。\n"
                "· 1 分钟窗口；仅正常流量训练/校准。")
        tk.Label(nc, text=note, font=(FONT, 8), fg=MUTED, bg=CARD, anchor="w", justify="left", wraplength=270).pack(anchor="w", padx=14, pady=(4, 10))

        # footer
        ft = tk.Frame(r, bg=BG)
        ft.grid(row=4, column=0, sticky="ew", padx=24, pady=(0, 4))
        tk.Label(ft, text="VM Lab Demo · 实时监测", font=(FONT, 8), fg=FAINT, bg=BG).pack(side="left")
        tk.Label(ft, text=f"flow 阈值 {fmt(THRESHOLD)}  ·  仅正常流量训练/校准", font=(FONT, 8), fg=FAINT, bg=BG).pack(side="left", padx=20)
        tk.Label(ft, text="ESC 退出全屏", font=(FONT, 8), fg=FAINT, bg=BG).pack(side="right")

        self._draw_progress()
        self.draw_chart()
        self.render_alerts()
        self._update_controls()


    def _enter_live(self):
        for w in (self.btn_play, self.btn_pause, self.btn_reset, self.speed_menu):
            w.pack_forget()
        self._update_controls = lambda: None
        self.play_state.configure(text="● 实时监听中", fg=CYAN)
        self.set_status("idle", "等待实时流量")
        self.progress_label.configure(text=f"窗口 0 / {self.total}")
        if self.windows:
            self.processed = set(range(len(self.windows)))
            self.idx = len(self.windows) - 1
            self.seen = len(self.windows)
            for i, w in enumerate(self.windows):
                self._render_live_window(i)
            self.play_state.configure(text=f"● 实时监听中 · 已处理 {len(self.windows)} 个窗口", fg=CYAN)

    def poll_live(self):
        try:
            m = STATE_PATH.stat().st_mtime
            if self.last_mtime is None or m != self.last_mtime:
                self.last_mtime = m
                st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                globals()["THRESHOLD"] = float(st.get("flow_threshold", THRESHOLD))
                camp = st.get("campaign")
                if camp != self.campaign:
                    self.campaign = camp
                    self.windows = []
                    self.alerts = []
                    self.processed = set()
                    self.idx = -1
                    self.seen = 0
                    self.hide_banner()
                    self.render_alerts()
                    self.time_label.configure(text="--:--")
                    for k in ("flows", "score", "threshold", "frac"):
                        self.metric_vals[k].configure(text="--")
                    self.truth.configure(text="计划标签（仅核对）：—")
                    for cells in self.rows:
                        for c in cells:
                            c.configure(text="—", fg=FAINT)
                    self.set_status("idle", "等待实时流量")
                    self.draw_chart()
                    self._draw_progress()
                win = st.get("windows", [])
                self.total = int(st.get("total_windows", self.total))
                if len(win) > len(self.windows):
                    self.windows = win
                    for i in range(self.seen, len(win)):
                        self.processed.add(i)
                        self.idx = i
                        self._render_live_window(i)
                    self.seen = len(win)
                    self.play_state.configure(text=f"● 实时监听中 · 已处理 {len(win)}/{self.total} 个窗口", fg=CYAN)
                    self.draw_chart()
                    self._draw_progress()
        except Exception:
            pass
        self.root.after(500, self.poll_live)

    def _render_live_window(self, i):
        w = self.windows[i]
        self.time_label.configure(text=w["time"])
        self.metric_vals["flows"].configure(text=str(w["flows"]))
        self.metric_vals["score"].configure(text=fmt(w["score"]))
        self.metric_vals["threshold"].configure(text=fmt(THRESHOLD))
        self.metric_vals["frac"].configure(text=f"{w['frac_above_flow_threshold']*100:.1f}%")
        plan = w.get("plan_label", "—")
        self.truth.configure(text="计划标签（仅核对）：" + plan)
        self.progress_label.configure(text=f"窗口 {i+1} / {self.total}")
        if w.get("alert"):
            self.set_status("attack", "检测到攻击")
            self.show_banner(w)
            self.alerts.append({"time": w["time"], "score": w["score"], "labels": {"计划": plan}})
            self.render_alerts()
            self.play_bell()
        else:
            self.set_status("normal", "正常")
            self.hide_banner()
        for ri in range(self.total):
            cells = self.rows[ri]
            if ri >= len(self.windows) or ri not in self.processed:
                continue
            val = self.windows[ri]
            plan = val.get("plan_label", "—")
            texts = [val["time"], str(val["flows"]), fmt(val["score"]), "检测到攻击" if val.get("alert") else "正常", plan]
            for c, txt in enumerate(texts):
                cells[c].configure(text=txt, fg=TEXT if c < 4 else "#cbd5e1")
            cells[3].configure(fg=RED if val.get("alert") else GREEN)
        self.draw_chart()
        self._draw_progress()

    # ---------- drawing ----------
    def _draw_progress(self):
        c = self.progress
        c.delete("all")
        w = max(c.winfo_width(), 10)
        h = 6
        c.create_rectangle(0, 0, w, h, fill="#1c2b43", outline="")
        if self.idx >= 0:
            n = len(self.windows)
            c.create_rectangle(0, 0, int(w * (self.idx + 1) / n), h, fill="#fb7185" if self.windows[self.idx]["alert"] else CYAN, outline="")

    def draw_chart(self):
        c = self.chart
        c.delete("all")
        w = max(c.winfo_width(), 320)
        h = max(c.winfo_height(), 120)
        ml, mr, mt, mb = 38, 12, 18, 26
        pw, ph = w - ml - mr, h - mt - mb
        if not self.windows:
            c.create_text(ml + pw / 2, mt + ph / 2, text="等待实时窗口数据…", fill="#475569", font=(FONT, 9))
            return
        values = [math.log10(1 + x["score"] / THRESHOLD) for x in self.windows]
        thy = math.log10(2)
        maxy = max(max(values), thy) * 1.16
        def y(v):
            return mt + ph - (v / maxy) * ph
        for i in range(5):
            v = maxy * i / 4
            yy = y(v)
            c.create_line(ml, yy, w - mr, yy, fill="#1a2940")
            c.create_text(ml - 6, yy, text=f"{v:.1f}", anchor="e", fill=FAINT, font=(MONO, 7))
        # threshold line
        c.create_line(ml, y(thy), w - mr, y(thy), fill=AMBER, dash=(5, 4), width=2)
        slot = pw / len(self.windows)
        bw = min(42, slot * 0.5)
        for i, x in enumerate(self.windows):
            cx = ml + slot * i + slot / 2
            done = i in self.processed
            current = i == self.idx
            c.create_text(cx, h - 9, text=x["time"], fill=TEXT if current else (MUTED if done else "#475569"), font=(MONO, 8, "bold" if current else "normal"))
            if not done:
                continue
            val = math.log10(1 + x["score"] / THRESHOLD)
            top, base = y(val), y(0)
            bh = max(base - top, 2)
            fill = "#fb7185" if x["alert"] else "#2dd4bf"
            c.create_rectangle(cx - bw / 2, base - bh, cx + bw / 2, base, fill=fill, outline="#f8fafc" if current else fill, width=2 if current else 1)
            c.create_text(cx, max(10, base - bh - 9), text=fmt(x["score"], 3), fill="#fecdd3" if x["alert"] else "#99f6e4", font=(MONO, 7))
        if not self.processed:
            c.create_text(ml + pw / 2, mt + ph / 2, text="等待实时窗口数据…", fill="#475569", font=(FONT, 9))

    def render_alerts(self):
        for ch in self.alert_box.winfo_children():
            ch.destroy()
        self.alert_count.configure(text=str(len(self.alerts)), fg="#fecdd3" if self.alerts else MUTED)
        if not self.alerts:
            tk.Label(self.alert_box, text="尚未触发告警", font=(FONT, 9), fg=FAINT, bg=CARD).pack(pady=12)
            return
        for a in self.alerts[-3:][::-1]:
            item = tk.Frame(self.alert_box, bg="#1c1422", highlightbackground="#7f2940", highlightthickness=1)
            item.pack(fill="x", pady=3)
            left = tk.Frame(item, bg="#1c1422")
            left.pack(side="left", padx=9, pady=6)
            tk.Label(left, text=a["time"], font=(MONO, 10, "bold"), fg="#fecdd3", bg="#1c1422", anchor="w").pack(anchor="w")
            attack_labels = " · ".join(f"{k} {v}" for k, v in a["labels"].items() if k != "Normal")
            tk.Label(left, text=f"异常分数 {fmt(a['score'],3)} · {attack_labels}", font=(FONT, 8), fg=MUTED, bg="#1c1422", anchor="w").pack(anchor="w")
            tk.Label(item, text=fmt(a["score"], 3), font=(MONO, 9, "bold"), fg="#fda4af", bg="#1c1422").pack(side="right", padx=9)

    # ---------- state / replay ----------
    def _update_controls(self):
        self.btn_pause.configure(state="normal" if self.playing else "disabled")
        self.btn_play.configure(state="disabled" if self.playing else "normal")

    def set_status(self, kind, text):
        colors = {"idle": (MUTED, "#131f34"), "normal": ("#86efac", "#0c2a25"), "attack": ("#fecdd3", "#4c1224")}
        fg, bg = colors.get(kind, colors["idle"])
        self.status_label.configure(text="● " + text, fg=fg, bg=bg)
        self.current_card.configure(bg=RED_BG if kind == "attack" else CARD, highlightbackground=RED if kind == "attack" else LINE)

    def hide_banner(self):
        if self.banner_shown:
            self.banner.grid_remove()
            self.banner_shown = False
        if self.flash_job:
            try: self.root.after_cancel(self.flash_job)
            except Exception: pass
            self.flash_job = None
        for w in self.banner_children:
            w.configure(bg=RED)

    def show_banner(self, w):
        self.banner_time.configure(text=w["time"])
        self.banner_detail.configure(text=f"异常分数 {fmt(w['score'])} ＞ 阈值 {fmt(THRESHOLD)}")
        if not self.banner_shown:
            self.banner.grid(row=0, column=0, sticky="ew")
            self.banner_shown = True
        self.flash_count = 6
        self._flash_banner()

    def _flash_banner(self):
        cols = [RED, "#9f1239", RED, "#9f1239", RED]
        if self.flash_count <= 0:
            for w in self.banner_children:
                w.configure(bg=RED)
            self.flash_job = None
            return
        col = cols[self.flash_count % len(cols)]
        for w in self.banner_children:
            w.configure(bg=col)
        self.flash_count -= 1
        self.flash_job = self.root.after(220, self._flash_banner)

    def play_bell(self):
        # Prefer an explicit WAV through aplay (works without an X bell); fall back to Tk bell.
        try:
            wav = HERE / "alert.wav"
            if not wav.exists():
                sr = 22050
                with wave.open(str(wav), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                    for freq in (660, 660, 880):
                        n = int(sr * 0.13)
                        for i in range(n):
                            env = min(1.0, i / (sr * 0.01), (n - i) / (sr * 0.02))
                            w.writeframes(struct.pack("<h", int(15000 * env * math.sin(2 * math.pi * freq * i / sr))))
                        w.writeframes(b"\x00\x00" * int(sr * 0.05))
            if shutil.which("aplay"):
                subprocess.Popen(["aplay", "-q", str(wav)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        try:
            self.root.bell()
        except Exception:
            pass

    def button_text(self, b, text):
        b.configure(text=text)

    def start(self):
        if self.playing:
            return
        if self.ended:
            self.reset()
        self.playing = True
        self.ended = False
        self._update_controls()
        self.play_state.configure(text="● 正在回放", fg=CYAN)
        if self.idx < 0:
            self.show_window(0)
        self.schedule()

    def pause(self):
        if not self.playing:
            return
        self.playing = False
        if self.timer:
            self.root.after_cancel(self.timer); self.timer = None
        self._update_controls()
        self.button_text(self.btn_play, "▶ 继续")
        self.play_state.configure(text="● 已暂停", fg=MUTED)

    def reset(self):
        if self.timer:
            self.root.after_cancel(self.timer); self.timer = None
        self.playing = False
        self.ended = False
        self.idx = -1
        self.processed = set()
        self.alerts = []
        self.hide_banner()
        self.time_label.configure(text="--:--")
        for k in ("flows", "score", "threshold", "frac"):
            self.metric_vals[k].configure(text="--")
        self.truth.configure(text="计划标签（仅核对）：—")
        self.progress_label.configure(text=f"窗口 0 / {len(self.windows)}")
        for cells in self.rows:
            for c in cells:
                c.configure(text="—", fg=FAINT)
                c.master.configure(bg=CARD)
        self.set_status("idle", "待机")
        self.draw_chart()
        self._draw_progress()
        self.render_alerts()
        self.button_text(self.btn_play, "▶ 开始回放")
        self.play_state.configure(text="● 等待开始", fg=MUTED)
        self._update_controls()

    def show_window(self, i):
        w = self.windows[i]
        self.idx = i
        self.processed.add(i)
        self.time_label.configure(text=w["time"])
        self.metric_vals["flows"].configure(text=str(w["flows"]))
        self.metric_vals["score"].configure(text=fmt(w["score"]))
        self.metric_vals["threshold"].configure(text=fmt(THRESHOLD))
        self.metric_vals["frac"].configure(text=f"{w['frac_above_flow_threshold']*100:.1f}%")
        self.truth.configure(text="回放标签：" + true_text(w["true_labels"]))
        self.progress_label.configure(text=f"窗口 {i+1} / {len(self.windows)}")
        if w["alert"]:
            self.set_status("attack", "检测到攻击")
            self.show_banner(w)
            self.alerts.append({"time": w["time"], "score": w["score"], "labels": w["true_labels"]})
            self.render_alerts()
            self.play_bell()
        else:
            self.set_status("normal", "正常")
            self.hide_banner()
        # table
        self.draw_chart()
        self._draw_progress()

    def schedule(self):
        if self.timer:
            try: self.root.after_cancel(self.timer)
            except Exception: pass
            self.timer = None
        if not self.playing:
            return
        if self.idx >= len(self.windows) - 1:
            self.finish()
            return
        delay = int(1900 / self.speed)
        self.timer = self.root.after(delay, self._next)

    def _next(self):
        if not self.playing:
            return
        self.show_window(self.idx + 1)
        self.schedule()

    def finish(self):
        self.playing = False
        self.ended = True
        self.timer = None
        self._update_controls()
        self.button_text(self.btn_play, "▶ 重新开始")
        n = len(self.alerts)
        self.play_state.configure(text=f"● 回放结束 · 检出 {n} 个异常窗口", fg=RED if n else MUTED)

    def _speed_changed(self, value):
        self.speed = {"1×": 1, "2×": 2, "4×": 4}.get(value, 2)
        if self.playing:
            self.schedule()


if __name__ == "__main__":
    root = tk.Tk()
    app = Dashboard(root)
    root.mainloop()
