/* VM Lab anomaly dashboard — campaign8 replay. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    data: null,
    idx: -1,
    playing: false,
    ended: false,
    timer: null,
    speed: 2,
    soundOn: true,
    processed: new Set(),
    alerts: [],
    audio: null,
  };

  const fmt = (v, d = 4) => Number(v).toFixed(d);
  const pad2 = (n) => String(n).padStart(2, "0");

  function trueLabelChips(labels) {
    return Object.entries(labels || {})
      .sort((a, b) => (a[0] === "Normal" ? -1 : b[0] === "Normal" ? 1 : 0))
      .map(([name, n]) => {
        const cls = name === "Normal" ? "normal" : "attack";
        return `<span class="label-chip ${cls}">${name} ${n}</span>`;
      })
      .join("");
  }

  function trueLabelText(labels) {
    return Object.entries(labels || {})
      .map(([name, n]) => `${name} ${n}`)
      .join(" · ");
  }

  function ensureAudio() {
    if (!state.soundOn) return;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!state.audio) state.audio = new Ctx();
      if (state.audio.state === "suspended") state.audio.resume();
    } catch (e) {
      /* audio is best-effort */
    }
  }

  function beep() {
    if (!state.soundOn) return;
    try {
      ensureAudio();
      const ctx = state.audio;
      if (!ctx) return;
      const now = ctx.currentTime;
      [0, 0.19, 0.38].forEach((offset, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.value = i === 2 ? 880 : 640;
        gain.gain.setValueAtTime(0.0001, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.22, now + offset + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.15);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + offset);
        osc.stop(now + offset + 0.17);
      });
    } catch (e) {
      /* ignore audio errors */
    }
  }

  function setCurrentState(kind, text) {
    const pill = $("statusPill");
    pill.className = `status-pill status-${kind}`;
    $("statusText").textContent = text;
    $("currentCard").classList.toggle("is-attack", kind === "attack");
    $("currentCard").classList.toggle("is-normal", kind === "normal");
  }

  function setPlayState(text, cls = "") {
    const meta = document.querySelector(".replay-meta");
    meta.className = "replay-meta" + (cls ? " " + cls : "");
    $("playState").textContent = text;
  }

  function hideBanner() {
    $("alertBanner").classList.remove("show");
    document.body.classList.remove("is-alert");
    const meta = document.querySelector(".replay-meta");
    meta.classList.remove("is-alert");
  }

  function triggerAlert(w) {
    state.alerts.push({ time: w.time, score: w.score, labels: w.true_labels });
    renderAlerts();
    $("alertDetail").textContent = `异常分数 ${fmt(w.score)} ＞ 阈值 ${fmt(state.data.flow_threshold)}`;
    $("alertBannerTime").textContent = w.time;
    $("alertBanner").classList.add("show");
    document.body.classList.add("is-alert");
    document.querySelector(".replay-meta").classList.add("is-alert");
    document.title = `⚠ 检测到异常流量 · ${w.time}`;
    beep();
  }

  function renderAlerts() {
    const box = $("alertList");
    const count = $("alertCount");
    count.textContent = String(state.alerts.length);
    count.classList.toggle("has-alert", state.alerts.length > 0);
    if (!state.alerts.length) {
      box.innerHTML = '<div class="empty-state">尚未触发告警</div>';
      return;
    }
    box.innerHTML = state.alerts
      .slice()
      .reverse()
      .map((a) => {
        const attackLabels = Object.entries(a.labels || {})
          .filter(([name]) => name !== "Normal")
          .map(([name, n]) => `${name} ${n}`)
          .join(" · ");
        return `<div class="alert-item">
          <div>
            <div class="a-time">${a.time}</div>
            <div class="a-meta">异常分数 ${fmt(a.score)} · 回放标签 ${attackLabels || "—"}</div>
            <div><span class="a-tag">模型判定：攻击</span></div>
          </div>
          <div class="a-score">${fmt(a.score, 3)}</div>
        </div>`;
      })
      .join("");
  }

  function renderTable() {
    const W = state.data.windows;
    const body = $("windowTable");
    body.innerHTML = W.map((w, i) => {
      const done = state.processed.has(i);
      const isCurrent = i === state.idx;
      const trCls = done ? (w.alert ? "is-attack" : "is-normal") : "";
      const rowCls = [trCls, isCurrent ? "is-current" : ""].filter(Boolean).join(" ");
      if (!done) {
        return `<tr class="${rowCls}">
          <td class="mono">${w.time}</td>
          <td class="mono">${w.flows}</td>
          <td class="mono">—</td>
          <td><span class="label-chip">等待</span></td>
          <td>—</td>
        </tr>`;
      }
      return `<tr class="${rowCls}">
        <td class="mono">${w.time}</td>
        <td class="mono">${w.flows}</td>
        <td class="mono">${fmt(w.score)}</td>
        <td>${w.alert ? "检测到攻击" : "正常"}</td>
        <td>${trueLabelChips(w.true_labels)}</td>
      </tr>`;
    }).join("");
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== null) el.textContent = text;
    return el;
  }

  function renderChart(currentIdx = state.idx) {
    const svg = $("chart");
    const W = state.data.windows;
    const threshold = state.data.flow_threshold;
    const width = 720, height = 250;
    const margin = { left: 42, right: 20, top: 26, bottom: 32 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("preserveAspectRatio", "none");
    svg.innerHTML = "";

    const values = W.map((w) => Math.log10(1 + w.score / threshold));
    const thY = Math.log10(2);
    const maxY = Math.max(thY, ...values) * 1.16;
    const y = (v) => margin.top + plotH - (v / maxY) * plotH;

    // horizontal grid + y labels
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const v = (maxY * i) / steps;
      const yy = y(v);
      svg.appendChild(svgEl("line", { x1: margin.left, y1: yy, x2: width - margin.right, y2: yy, stroke: "rgba(148,163,184,.12)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: margin.left - 8, y: yy + 3.5, "text-anchor": "end", fill: "#5f718b", "font-size": "10", "font-family": "monospace" }, v.toFixed(1)));
    }

    // threshold line
    svg.appendChild(svgEl("line", {
      x1: margin.left, y1: y(thY), x2: width - margin.right, y2: y(thY),
      stroke: "#fbbf24", "stroke-width": 1.6, "stroke-dasharray": "5 5", opacity: 0.9,
    }));
    const slot = plotW / W.length;
    const barW = Math.min(42, slot * 0.5);
    W.forEach((w, i) => {
      const cx = margin.left + slot * i + slot / 2;
      const done = state.processed.has(i);
      const isCurrent = i === currentIdx;
      // x label
      svg.appendChild(svgEl("text", {
        x: cx, y: height - 10, "text-anchor": "middle",
        fill: isCurrent ? "#e6edf7" : done ? "#94a3b8" : "#475569",
        "font-size": "11", "font-family": "monospace", "font-weight": isCurrent ? "700" : "400",
      }, w.time));
      if (!done) {
        svg.appendChild(svgEl("line", { x1: cx, y1: y(0), x2: cx, y2: y(0) - 1, stroke: "transparent" }));
        return;
      }
      const val = Math.log10(1 + w.score / threshold);
      const top = y(val);
      const base = y(0);
      const h = Math.max(base - top, 2);
      const fill = w.alert ? "url(#attackGrad)" : "url(#normalGrad)";
      const rect = svgEl("rect", {
        x: cx - barW / 2, y: base - h, width: barW, height: h, rx: 4,
        fill, opacity: isCurrent ? 1 : 0.78,
        stroke: isCurrent ? "#f8fafc" : "none", "stroke-width": isCurrent ? "1.4" : "0",
      });
      rect.appendChild(svgEl("title", {}, `${w.time} · 异常分数 ${fmt(w.score)} · ${w.alert ? "告警" : "正常"}`));
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", {
        x: cx, y: Math.max(12, base - h - 6), "text-anchor": "middle",
        fill: w.alert ? "#fecdd3" : "#99f6e4", "font-size": "9.5", "font-family": "monospace",
      }, fmt(w.score, 3)));
    });

    // subtle "not yet played" hint
    const anyDone = W.some((_, i) => state.processed.has(i));
    if (!anyDone) {
      svg.appendChild(svgEl("text", {
        x: margin.left + plotW / 2, y: margin.top + plotH / 2 + 5, "text-anchor": "middle",
        fill: "#475569", "font-size": "12",
      }, "点击「开始回放」后显示窗口分数"));
    } else {
      // gradient defs
      const defs = svgEl("defs");
      const mk = (id, c1, c2) => {
        const g = svgEl("linearGradient", { id, x1: 0, y1: 0, x2: 0, y2: 1 });
        g.appendChild(svgEl("stop", { offset: "0%", "stop-color": c1 }));
        g.appendChild(svgEl("stop", { offset: "100%", "stop-color": c2, "stop-opacity": "0.55" }));
        return g;
      };
      defs.appendChild(mk("attackGrad", "#fb7185", "#be123c"));
      defs.appendChild(mk("normalGrad", "#2dd4bf", "#0f766e"));
      svg.insertBefore(defs, svg.firstChild);
    }
  }

  function showWindow(i) {
    const W = state.data.windows;
    if (i < 0 || i >= W.length) return;
    state.idx = i;
    const w = W[i];
    state.processed.add(i);
    $("currentTime").textContent = w.time;
    $("currentFlows").textContent = w.flows;
    $("currentScore").textContent = fmt(w.score);
    $("currentThreshold").textContent = fmt(state.data.flow_threshold);
    $("currentFrac").textContent = `${(w.frac_above_flow_threshold * 100).toFixed(1)}%`;
    $("currentTruth").innerHTML = trueLabelChips(w.true_labels);
    $("windowProgress").textContent = `窗口 ${i + 1} / ${W.length}`;
    $("progressFill").style.width = `${((i + 1) / W.length) * 100}%`;

    if (w.alert) {
      setCurrentState("attack", "检测到攻击");
      triggerAlert(w);
    } else {
      setCurrentState("normal", "正常");
      hideBanner();
      document.title = "VM 实验床 · 异常流量监测";
    }
    renderTable();
    renderChart(i);
  }

  function scheduleNext() {
    clearTimeout(state.timer);
    if (!state.playing) return;
    const W = state.data.windows;
    if (state.idx >= W.length - 1) {
      finishPlayback();
      return;
    }
    const delay = Math.round(1900 / state.speed);
    state.timer = setTimeout(() => {
      if (!state.playing) return;
      showWindow(state.idx + 1);
      scheduleNext();
    }, delay);
  }

  function finishPlayback() {
    state.playing = false;
    state.ended = true;
    clearTimeout(state.timer);
    $("btnPlay").disabled = false;
    $("btnPlay").textContent = "▶ 重新开始";
    $("btnPause").disabled = true;
    const n = state.alerts.length;
    setPlayState(n ? `回放结束 · 检出 ${n} 个异常窗口` : "回放结束 · 未检出异常", n ? "is-alert" : "");
    const meta = document.querySelector(".replay-meta");
    meta.classList.remove("is-live");
  }

  function resetPlayback() {
    clearTimeout(state.timer);
    state.playing = false;
    state.ended = false;
    state.idx = -1;
    state.processed = new Set();
    state.alerts = [];
    $("currentTime").textContent = "--:--";
    $("currentFlows").textContent = "--";
    $("currentScore").textContent = "--";
    $("currentFrac").textContent = "--";
    $("currentTruth").textContent = "—";
    $("windowProgress").textContent = `窗口 0 / ${state.data.windows.length}`;
    $("progressFill").style.width = "0%";
    $("btnPlay").disabled = false;
    $("btnPlay").textContent = "▶ 开始回放";
    $("btnPause").disabled = true;
    hideBanner();
    renderAlerts();
    renderTable();
    renderChart(-1);
    setCurrentState("idle", "待机");
    setPlayState("等待开始");
    document.title = "VM 实验床 · 异常流量监测";
  }

  function startOrResume() {
    if (!state.data || state.playing) return;
    ensureAudio();
    if (state.ended) resetPlayback();
    state.playing = true;
    state.ended = false;
    $("btnPlay").disabled = true;
    $("btnPause").disabled = false;
    setPlayState("正在回放", "is-live");
    if (state.idx < 0) {
      showWindow(0);
    }
    scheduleNext();
  }

  function pause() {
    if (!state.playing) return;
    state.playing = false;
    clearTimeout(state.timer);
    $("btnPause").disabled = true;
    $("btnPlay").disabled = false;
    $("btnPlay").textContent = "▶ 继续";
    setPlayState("已暂停", "is-live");
    const meta = document.querySelector(".replay-meta");
    meta.classList.remove("is-live");
  }

  async function init() {
    try {
      const res = await fetch("./data/c8_replay.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.data = await res.json();
    } catch (err) {
      $("currentTruth").textContent = "回放数据加载失败，请用 HTTP 服务打开页面。";
      return;
    }
    const d = state.data;
    $("infoModel").textContent = d.model;
    $("infoTraining").textContent = d.training;
    $("infoCalibration").textContent = d.calibration;
    $("infoWindow").textContent = `${d.window_seconds} 秒 / 窗口`;
    $("footerThreshold").textContent = `flow 阈值 ${fmt(d.flow_threshold)}`;
    $("currentThreshold").textContent = fmt(d.flow_threshold);
    $("windowProgress").textContent = `窗口 0 / ${d.windows.length}`;
    $("speed").value = String(state.speed);
    $("btnSound").setAttribute("aria-pressed", "true");
    renderAlerts();
    renderTable();
    renderChart(-1);

    $("btnPlay").addEventListener("click", startOrResume);
    $("btnPause").addEventListener("click", pause);
    $("btnReset").addEventListener("click", () => {
      resetPlayback();
    });
    $("btnSound").addEventListener("click", () => {
      state.soundOn = !state.soundOn;
      $("btnSound").setAttribute("aria-pressed", String(state.soundOn));
      $("btnSound").textContent = state.soundOn ? "🔔 声音：开" : "🔕 声音：关";
      if (state.soundOn) {
        ensureAudio();
        beep();
      }
    });
    $("speed").addEventListener("change", (e) => {
      state.speed = Number(e.target.value) || 1;
      if (state.playing) {
        clearTimeout(state.timer);
        scheduleNext();
      }
    });
    if (new URLSearchParams(location.search).get("autoplay") === "1") {
      startOrResume();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
