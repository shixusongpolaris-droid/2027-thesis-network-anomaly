/* Interactive VM multiclass dashboard: live state polling + test explorer + replay. */
(() => {
  "use strict";

  const CLASSES = ["Normal", "Scan", "DoS/DDoS", "BruteForce"];
  const BUDGETS = ["full", "5%", "1%"];
  const TYPE_CLASS = { Normal: "Normal", Scan: "Scan", "DoS/DDoS": "DoS", BruteForce: "Brute" };
  const TYPE_COLOR = { Normal: "green", Scan: "amber", "DoS/DDoS": "pink", BruteForce: "purple" };
  const TYPE_SHORT = { Normal: "Normal", Scan: "Scan", "DoS/DDoS": "DoS", BruteForce: "Brute" };
  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v) => Number(v).toLocaleString("en-US");
  const pct = (v, d = 1) => `${(Number(v) * 100).toFixed(d)}%`;
  const typeClass = (t) => TYPE_CLASS[t] || "Normal";
  const keyOf = (r) => `${r.capture}__${r.window}`;
  const rowsOf = (bd) => (bd && Array.isArray(bd.rows) ? bd.rows : []);
  const isHistoricalState = (d) => !!(d && (d.status === "completed" || d.status === "stopped"));

  const state = {
    tab: "live",
    test: null,
    testError: null,
    live: null,
    liveError: null,
    lastTestFetch: null,
    lastLiveFetch: null,
    budget: "full",
    testFilters: { scope: "attack", cls: "All", search: "" },
    selectedTestKey: null,
    liveSelected: null,
    liveFollow: true,
    liveLoading: false,
    autoRefresh: true,
    refreshTimer: null,
    replay: { idx: 0, playing: false, speed: 2, timer: null, lastRows: 0 },
  };

  // ---------------------------------------------------------------- helpers
  function setSync(text, kind = "") {
    $("syncText").textContent = text;
    $("syncBadge").className = `sync-pill ${kind}`.trim();
  }

  function timeNow() {
    return new Date().toLocaleTimeString("zh-CN", { hour12: false });
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString("zh-CN", { hour12: false });
  }

  function liveStatusInfo(data) {
    if (!data) return { cls: "", text: "等待实时采集" };
    if (data.mode === "replay") return { cls: "", text: "回放状态（非实时）" };
    if (data.status === "stopped") return { cls: "", text: "常驻监听已停止 · 历史快照" };
    if (data.status === "error") return { cls: "is-error", text: "采集异常" };
    const stamp = data.updated_at ? new Date(data.updated_at).getTime() : NaN;
    const age = Number.isFinite(stamp) ? (Date.now() - stamp) / 1000 : null;
    if (data.status === "running") {
      if (age !== null && age > 150) return { cls: "is-warn", text: `等待新窗口 · ${Math.round(age)}s 未更新` };
      return { cls: "is-live", text: "实时更新中" };
    }
    if (data.status === "completed") return { cls: "", text: "采集已结束 · 历史快照" };
    return { cls: "is-live", text: "实时" };
  }

  function showAlert(row, mode) {
    const pred = row?.trigger_classes?.join(" / ") || row?.pred_type || row?.pred_window_type;
    const isAttack = row?.trigger_classes?.length || (!!pred && ["Scan", "DoS/DDoS", "BruteForce"].includes(pred));
    const banner = $("alertBanner");
    if (!isAttack) {
      hideAlert();
      return;
    }
    const historical = (mode === "live" && state.live && state.live.status === "completed")
      || (mode === "live" && isHistoricalState(state.live))
      || (mode === "live" && !state.liveFollow);
    banner.classList.toggle("is-history", historical);
    if (historical) {
      $("alertTitle").textContent = `历史告警 · ${pred}`;
      $("alertDetail").textContent = `窗口 ${row.time || row.window || "—"} · 上次采集记录，非当前实时攻击`;
    } else if (mode === "replay") {
      $("alertTitle").textContent = `回放告警 · ${pred}`;
      $("alertDetail").textContent = row.true_window_type
        ? `预测 ${pred} · 真实 ${row.true_window_type} · ${row.window || row.time || ""}`
        : `历史窗口 ${row.window || row.time || ""} · 模型预测 ${pred}（无人工标签）`;
    } else {
      $("alertTitle").textContent = `检测到 ${pred} 流量`;
      $("alertDetail").textContent = `窗口 ${row.time || "—"} · 预测 ${pred} · ${num(row.n_flows || 0)} flow`;
    }
    $("alertTime").textContent = row.time || "--:--";
    banner.classList.remove("hidden");
  }

  function hideAlert() {
    $("alertBanner").classList.add("hidden");
  }

  function probRowsHtml(probs) {
    return CLASSES.map((c) => {
      const p = Math.max(0, Math.min(1, Number(probs && probs[c] || 0)));
      return `<div class="prob-row">
        <span class="prob-name"><i class="dot dot-${typeClass(c)}"></i>${esc(c)}</span>
        <div class="prob-track"><div class="prob-fill ${typeClass(c)}" style="width:${Math.max(2, p * 100)}%"></div></div>
        <span class="prob-val">${(p * 100).toFixed(1)}%</span>
      </div>`;
    }).join("");
  }

  function countRowsHtml(counts, total) {
    const t = Math.max(1, Number(total) || 0);
    return CLASSES.map((c) => {
      const n = Number(counts && counts[c] || 0);
      return `<div class="count-row">
        <span class="prob-name"><i class="dot dot-${typeClass(c)}"></i>${esc(c)}</span>
        <div class="prob-track"><div class="prob-fill ${typeClass(c)}" style="width:${Math.max(1, (n / t) * 100)}%"></div></div>
        <span class="count-val">${num(n)}</span>
      </div>`;
    }).join("");
  }

  function metaHtml(items) {
    return items
      .filter((it) => it && it.value !== undefined && it.value !== null && it.value !== "")
      .map((it) => `<div class="meta-item"><div class="meta-key">${esc(it.key)}</div><div class="meta-val">${it.html ? it.value : esc(it.value)}</div></div>`)
      .join("");
  }

  function windowDetailHtml(row, opts = {}) {
    const mode = opts.mode || "test";
    const pred = row.pred_type || row.pred_window_type || "—";
    const trueType = row.true_window_type || null;
    const n = Number(row.n_flows || 0);
    const predCounts = row.pred_counts || {};
    const trueCounts = row.true_counts || null;
    const probs = row.mean_probs || null;
    const attackShare = row.attack_flow_share != null
      ? Number(row.attack_flow_share)
      : Math.max(0, 1 - Number(predCounts["Normal"] || 0) / Math.max(1, n));
    const isReplay = mode === "replay";
    const isLive = mode === "live";
    const isRecent = mode === "recent";
    const predictedType = row.pred_type || row.pred_window_type || pred;
    const statusText = (isLive || isRecent)
      ? (!n ? "无有效流" : row.alert ? "触发告警" : (row.types?.length ? "未达阈值" : "预测正常"))
      : (isReplay ? (row.true_window_type === predictedType ? "✓ 回放命中" : "✗ 回放错误") : (row.true_window_type === predictedType ? "✓ 预测正确" : "✗ 预测错误"));
    const statusCls = pred === "Normal" ? "ok" : (row.true_window_type && predictedType === row.true_window_type ? "ok" : "bad");
    const attackFlows = CLASSES.filter((c) => c !== "Normal").reduce((a, c) => a + Number(predCounts[c] || 0), 0);
    const planLine = isRecent
      ? `<span>最近窗口回放 · 常驻真实流量 · 仅模型预测，无人工真实标签</span>`
      : isLive
      ? `<span>计划标签 <b>${esc(row.plan_label || "未提供")}</b>（仅演示核对，不参与模型）</span>`
      : (isReplay && row.true_window_type ? `<span>真实窗口类型 <b>${esc(row.true_window_type)}</b> · 真实多数 <b>${esc(row.true_majority || "—")}</b></span>` : "");
    const majorityNote = row.true_majority && row.true_window_type && row.true_majority !== row.true_window_type
      ? `<div class="detail-note">真实 flow 多数为 ${esc(row.true_majority)}（${pct(row.true_majority_frac || 0)}），但窗口含 ${esc(row.true_window_type)} 攻击 flow，按攻击优先口径计为 ${esc(row.true_window_type)}。</div>`
      : "";
    const truthBlock = trueCounts
      ? `<div><div class="detail-section-title">${isReplay ? "真实 flow 构成" : "真实 flow 构成"}</div><div class="count-list">${countRowsHtml(trueCounts, n)}</div></div>`
      : "";
    const predBlock = probs
      ? `<div><div class="detail-section-title">平均类别概率（3-seed 集成）</div><div class="prob-list">${probRowsHtml(probs)}</div></div><div><div class="detail-section-title">预测 flow 构成</div><div class="count-list">${countRowsHtml(predCounts, n)}</div></div>`
      : `<div><div class="detail-section-title">预测 flow 构成</div><div class="count-list">${countRowsHtml(predCounts, n)}</div></div>`;
    return `<div class="detail-top">
        <div class="detail-topline">
          <span class="detail-time">${esc(row.time || (row.window || "").slice(11, 16) || "--:--")}</span>
          <span class="tag tag-${typeClass(pred)}"><i class="dot dot-${typeClass(pred)}"></i>${esc(pred)}</span>
          ${trueType ? `<span class="tag tag-${typeClass(trueType)}">真实 ${esc(trueType)}</span>` : ""}
          <span class="${statusCls}">${statusText}</span>
        </div>
        <div class="detail-stats">
          <div class="mini-stat"><div class="k">FLOW 数</div><div class="v">${num(n)}</div></div>
          <div class="mini-stat"><div class="k">${isRecent ? "攻击 FLOW" : "FLOW 准确率"}</div><div class="v">${isRecent ? num(attackFlows) : (row.flow_accuracy != null ? pct(row.flow_accuracy) : "—")}</div></div>
          <div class="mini-stat"><div class="k">攻击 FLOW 占比</div><div class="v">${pct(attackShare)}</div></div>
          <div class="mini-stat"><div class="k">窗口</div><div class="v">${esc(row.window || "—")}</div></div>
        </div>
      </div>
      <div class="detail-grid">${truthBlock}${predBlock}</div>
      ${majorityNote}
      <div class="plan-line">${planLine || `<span>窗口类型按 attack-priority 口径判定</span>`}</div>`;
  }

  function ensureTestSelection(filteredRows) {
    if (!filteredRows.length) {
      state.selectedTestKey = null;
      return;
    }
    if (state.selectedTestKey && filteredRows.some((r) => keyOf(r) === state.selectedTestKey)) return;
    const preferred = filteredRows.find((r) => r.capture === "victim8_attack" && r.true_window_type !== "Normal") || filteredRows[0];
    state.selectedTestKey = keyOf(preferred);
  }

  function budgetData() {
    if (!state.test) return null;
    if (state.test.budget_data && state.test.budget_data[state.budget]) return state.test.budget_data[state.budget];
    // Backward-compatible fallback for the old single-budget JSON shape.
    return {
      gat_macro_f1: state.test.budgets && state.test.budgets[state.budget] ? state.test.budgets[state.budget].macro_f1 : null,
      gat_accuracy: state.test.budgets && state.test.budgets[state.budget] ? state.test.budgets[state.budget].accuracy : null,
      flow_level: state.test.flow_level,
      rows: state.test.rows || [],
      attack_rows: state.test.attack_rows || [],
      normal_windows: state.test.normal_windows || { n: 0, false_alarms: 0 },
      window_summary: { attack_windows: [], n_normal_windows: 0, n_normal_windows_false_alarm: 0 },
      labeled_counts: state.test.budgets && state.test.budgets[state.budget] ? state.test.budgets[state.budget].labeled_counts : {},
      mlp99_macro_f1: state.test.budgets && state.test.budgets[state.budget] ? state.test.budgets[state.budget].mlp99_macro_f1 : null,
      mlp76_macro_f1: state.test.budgets && state.test.budgets[state.budget] ? state.test.budgets[state.budget].mlp76_macro_f1 : null,
    };
  }

  function attackLabeledCount(bd) {
    if (!bd || !bd.labeled_counts) return null;
    const lc = bd.labeled_counts;
    if (lc.Attack != null) return Number(lc.Attack);
    if (lc.attack != null) return Number(lc.attack);
    const normal = Number(lc.Normal || 0);
    const total = Object.values(lc).reduce((a, v) => a + Number(v || 0), 0);
    return Math.max(0, total - normal);
  }

  // ---------------------------------------------------------------- live
  async function fetchLive() {
    if (state.liveLoading) return;
    state.liveLoading = true;
    try {
      const readJson = async (url) => {
        try {
          const res = await fetch(url, { cache: "no-store" });
          if (res.status === 404) return { data: null, error: null };
          if (!res.ok) return { data: null, error: `HTTP ${res.status}` };
          return { data: await res.json(), error: null };
        } catch (err) {
          return { data: null, error: err && err.message ? err.message : String(err) };
        }
      };
      const [shortRes, rtRes, demoRes] = await Promise.all([
        readJson(`./data/live15.json?t=${Date.now()}`),
        readJson(`./data/realtime_state.json?t=${Date.now()}`),
        readJson(`./data/multiclass_live_state.json?t=${Date.now()}`),
      ]);
      const rt = window.chooseLiveSource(shortRes.data,rtRes.data);
      const demo = demoRes.data;
      if (!rt && !demo) {
        state.live = null;
        state.liveSource = null;
        state.liveError = rtRes.error || demoRes.error || null;
      } else {
        // Always-on realtime service wins when running; otherwise keep the classic
        // demo campaign working by selecting the running / most recently updated source.
        const rtActive = !!(rt && rt.status === "running" && rt.mode !== "replay");
        const demoActive = !!(demo && demo.status === "running" && demo.mode !== "replay" && demo.live !== false);
        let pick;
        if (rtActive) pick = rt;
        else if (demoActive) pick = demo;
        else {
          const tRt = rt ? (Date.parse(rt.updated_at || "") || 0) : -Infinity;
          const tDemo = demo ? (Date.parse(demo.updated_at || "") || 0) : -Infinity;
          pick = tDemo > tRt ? demo : rt;
        }
        state.live = pick || null;
        state.liveSource = pick === rt ? "realtime" : pick === demo ? "demo" : null;
        state.liveError = null;
        state.lastLiveFetch = Date.now();
      }
    } catch (err) {
      state.liveError = err && err.message ? err.message : String(err);
    } finally {
      state.liveLoading = false;
      if (state.tab === "live") {
        renderLive();
        updateModeBadge();
      }
      updateSync();
    }
  }

  function renderLive() {
    const data = state.live;
    const isReplayState = !!(data && data.mode === "replay");
    const isStopped = !!(data && data.status === "stopped");
    const activeNoWindows = !!(data && !isReplayState && !isStopped && Array.isArray(data.windows) && data.windows.length === 0);
    const has = !!(data && Array.isArray(data.windows) && data.windows.length && !isReplayState);
    $("liveEmpty").classList.toggle("hidden", has);
    $("liveContent").classList.toggle("hidden", !has);
    if (!has) {
      if (activeNoWindows) {
        $("liveEmptyTitle").textContent = "常驻监听已启动，等待第一个窗口";
        $("liveToolbarState").textContent = "实时更新中 · 等待第一窗";
        $("liveEmptyNote").innerHTML = `正在等待第一个 ${Number(data.window_seconds || 60)} 秒窗口结束并完成推理。`;
        $("liveEmptyHint").textContent = "本页每 2 秒自动查询状态，不需要手动刷新。";
      } else if (isStopped) {
        $("liveEmptyTitle").textContent = "常驻监听已停止";
        $("liveToolbarState").textContent = "已停止";
        $("liveEmptyNote").innerHTML = `当前保存的是停止前的历史状态，没有窗口数据。重新启动 <code>lab/victim8_realtime_service.py</code> 后本页会自动恢复实时更新。`;
        $("liveEmptyHint").textContent = "停止后重新启动常驻服务会重新积累真实窗口历史（不会用预录历史回填）。";
      } else if (isReplayState) {
        $("liveEmptyTitle").textContent = "当前为回放状态（非实时）";
        $("liveToolbarState").textContent = "当前为回放状态（非实时）";
        $("liveEmptyNote").innerHTML = `当前状态文件是 <code>mode=replay</code>（campaign ${esc(data.campaign || "—")}），不是实时采集。请启动常驻监听，或到「离线评估」查看离线结果。`;
        $("liveEmptyHint").textContent = "实时模式只接受 mode=live 的状态；回放数据不会显示在实时页，避免把回放误当成实时。";
      } else if (state.liveError) {
        $("liveEmptyTitle").textContent = "读取实时状态失败";
        $("liveToolbarState").textContent = "连接失败";
        $("liveEmptyNote").innerHTML = `读取实时状态失败：<code>${esc(state.liveError)}</code>。`;
      } else {
        $("liveEmptyTitle").textContent = "常驻监听未启动";
        $("liveToolbarState").textContent = "等待实时采集";
        $("liveEmptyNote").innerHTML = `当前没有可用的实时状态文件（常驻 <code>web/data/realtime_state.json</code> 或演示 <code>web/data/multiclass_live_state.json</code>）。启动常驻监听 <code>lab/victim8_realtime_service.py</code> 后，本页会自动刷新，无需手动刷新浏览器。`;
        $("liveEmptyHint").textContent = "实时检测每 2 秒轮询一次；最近历史请到「最近回放」，离线评估请在「离线评估」查看。当前页不会把静态测试结果伪装成实时。";
      }
      return;
    }

    const rows = data.windows;
    if (state.liveFollow || state.liveSelected == null) state.liveSelected = rows.length - 1;
    state.liveSelected = Math.max(0, Math.min(rows.length - 1, state.liveSelected));
    const idx = state.liveSelected;
    const row = rows[idx];
    const historical = isHistoricalState(data);
    const info = liveStatusInfo(data);
    $("liveToolbarState").textContent = `${info.text} · ${idx + 1}/${rows.length}`;
    $("btnFollowLatest").classList.toggle("hidden", state.liveFollow || rows.length < 2);

    const attackShare = row.attack_flow_share != null
      ? Number(row.attack_flow_share)
      : Math.max(0, 1 - Number((row.pred_counts || {})["Normal"] || 0) / Math.max(1, Number(row.n_flows || 0)));

    $("liveTime").textContent = row.time || "--:--";
    $("liveTimeSub").textContent = state.liveFollow ? "最新窗口" : "历史窗口 · 查看中";
    $("liveTypeStat").textContent = row.pred_type || "—";
    $("liveTypeStat").className = `stat-value is-text ${TYPE_COLOR[row.pred_type] || ""}`;
    $("liveTypeSub").textContent = [
      row.history_available_steps != null ? (row.warmup ? "冷启动 " : "") + "历史 " + row.history_available_steps + "/60" : "",
      row.history_gap ? "历史有缺口" : "",
      row.trigger_classes?.join(" / ") || (row.types?.length ? "未达告警阈值" : "按流分类汇总")
    ].filter(Boolean).join(" · ");
    $("liveFlowsStat").textContent = num(row.n_flows || 0);
    $("liveShareStat").textContent = pct(attackShare);
    $("liveShareStat").className = `stat-value ${attackShare > 0 ? "pink" : "green"}`;

    $("liveDetailTitle").textContent = row.window || data.campaign || "实时窗口";
    $("liveDetailType").textContent = row.pred_type || "—";
    $("liveDetailType").className = `tag tag-${typeClass(row.pred_type)}`;
    $("liveDetailState").textContent = row.status === "error" ? "处理失败"
      : row.status === "empty" || !row.n_flows ? "无有效流" : !row.alert && row.types?.length
      ? "未达告警阈值"
      : (historical ? (row.alert ? "历史攻击窗口" : "历史正常窗口") : (row.alert ? "预测攻击" : "预测正常"));
    $("liveDetailState").className = row.alert ? "bad" : "ok";
    $("liveDetailTime").textContent = row.time || "--:--";
    $("liveDetailWindow").textContent = state.liveFollow ? " · 最新" : " · 历史";
    $("liveDetailFlows").textContent = num(row.n_flows || 0);
    $("liveDetailShare").textContent = pct(attackShare);
    $("liveDetailPlan").textContent = row.plan_label || "常驻自动检测";
    $("liveProbs").innerHTML = row.mean_probs
      ? probRowsHtml(row.mean_probs)
      : `<div class="empty-mini">当前实时状态未写入 mean_probs。</div>`;
    $("liveCounts").innerHTML = countRowsHtml(row.pred_counts || {}, row.n_flows || 0);

    renderLiveTimeline(rows, idx);
    renderLiveAlerts(rows, idx);
    renderLiveWindows(rows, idx);
    renderLiveMeta(data);
    if (window.P1DisplayReceipt && !historical && state.liveFollow && idx === rows.length - 1 && data.status === "running") {
      window.P1DisplayReceipt.reportAfterPaint(data, row, "main_live");
    }

    if (row.alert) showAlert(row, "live");
    else hideAlert();
  }

  function renderLiveTimeline(rows, selected) {
    const maxN = Math.max(1, ...rows.map((r) => Number(r.n_flows || 0)));
    $("liveTimeline").innerHTML = rows.map((r, i) => {
      const h = 8 + 92 * Math.sqrt(Math.max(0, Number(r.n_flows || 0)) / maxN);
      const type = r.pred_type || "Normal";
      const share = r.attack_flow_share != null ? pct(r.attack_flow_share, 0) : "";
      return `<button type="button" class="tl-col ${i === selected ? "selected" : ""}" data-live-index="${i}" title="${esc(r.time || "")} · ${esc(type)} · ${num(r.n_flows || 0)} flow${share ? " · attack " + share : ""}">
        <span class="tl-bar-wrap"><span class="tl-bar ${typeClass(type)}" style="height:${h.toFixed(1)}%"></span></span>
        <span class="tl-time">${esc(r.time || "")}</span>
        <span class="tl-tag">${esc(TYPE_SHORT[type] || type)}</span>
      </button>`;
    }).join("");
    $("liveTimelineHint").textContent = `${rows.length} 个窗口 · 点击查看`;
  }

  function windowButtonHtml(r, i, selected, opts = {}) {
    const type = r.pred_type || "Normal";
    const share = r.attack_flow_share != null
      ? pct(r.attack_flow_share, 0)
      : (r.pred_counts ? `${pct(Math.max(0, 1 - Number(r.pred_counts["Normal"] || 0) / Math.max(1, Number(r.n_flows || 0))), 0)}` : "");
    const attack = r.alert ?? (type !== "Normal");
    const active = i === selected;
    const right = opts.right || `${num(r.n_flows || 0)}f`;
    const sub = r.plan_label ? `计划 ${r.plan_label}` : (r.true_window_type ? `真实 ${r.true_window_type}` : "");
    return `<button type="button" class="window-item ${attack ? "is-attack" : ""} ${active ? "selected" : ""}" data-${opts.attr || "live-index"}="${i}">
      <span class="win-time">${esc(r.time || "")}</span>
      <span class="win-main">
        <span class="win-title"><i class="dot dot-${typeClass(type)}"></i>${esc(type)}</span>
        <span class="win-sub">${esc(sub)}${sub ? " · " : ""}${share} attack</span>
      </span>
      <span class="win-right">${esc(right)}</span>
    </button>`;
  }

  function renderLiveAlerts(rows, selected) {
    const attacks = rows.flatMap((r,i) => {
      if (r.new_events) return r.new_events.map(name => ({r:{...r,pred_type:name},i}));
      return (r.alert ?? (r.pred_type || "Normal") !== "Normal") ? [{r,i}] : [];
    });
    $("liveAlertCount").textContent = String(attacks.length);
    $("liveAlerts").innerHTML = attacks.length
      ? attacks.reverse().map(({ r, i }) => windowButtonHtml(r, i, selected)).join("")
      : `<div class="empty-mini">暂无新增告警事件</div>`;
  }

  function renderLiveWindows(rows, selected) {
    $("liveWindows").innerHTML = rows.map((r, i) => ({ r, i })).reverse().map(({ r, i }) => windowButtonHtml(r, i, selected)).join("");
  }

  function renderLiveMeta(data) {
    $("liveMeta").innerHTML = metaHtml([
      { key: "模型", value: data.model || "—" },
      { key: "采集方式", value: data.service === "live15" ? "每 15 秒检测 · 同源 60 秒对照" : data.service === "victim8_realtime" ? "victim8 常驻抓包 · 每 60 秒一个窗口" : (data.training || "—") },
      { key: "会话", value: data.campaign || "—" },
      { key: "窗口", value: `${data.window_seconds || 60} 秒 / 1 分钟窗口` },
      { key: "开始时间", value: fmtTime(data.started_at) },
      { key: "最近更新", value: fmtTime(data.updated_at) },
      { key: "状态", value: data.status === "running" ? "常驻监听中" : data.status === "stopped" ? "已停止" : (data.status || "—") },
      { key: "说明", value: data.note || "常驻自动检测；实时流量只用于拓扑展示，不参与攻击判定。" },
    ]);
  }

  // ---------------------------------------------------------------- test
  async function loadTestData() {
    try {
      const res = await fetch(`./data/multiclass_dashboard.json?t=${Date.now()}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.test = await res.json();
      state.testError = null;
      state.lastTestFetch = Date.now();
    } catch (err) {
      state.testError = err && err.message ? err.message : String(err);
    }
    if (state.tab === "test") renderTest();
    updateSync();
  }

  function renderTest() {
    if (!state.test) {
      $("testRows").innerHTML = `<tr><td colspan="7" class="detail-empty">加载测试数据中…</td></tr>`;
      return;
    }
    const bd = budgetData();
    if (!bd) return;
    const flow = bd.flow_level || {};
    $("testF1").textContent = Number(bd.gat_macro_f1 != null ? bd.gat_macro_f1 : flow.macro_f1).toFixed(4);
    $("testAcc").textContent = Number(bd.gat_accuracy != null ? bd.gat_accuracy : flow.accuracy).toFixed(4);
    $("testF1Sub").textContent = `GAT · ${state.budget} 标签 · flow 级`;
    const attackWin = (bd.window_summary && bd.window_summary.attack_windows) || [];
    const correctAttack = attackWin.filter((r) => r.true_window_type === r.pred_window_type).length;
    $("testAttackWin").textContent = attackWin.length ? `${correctAttack}/${attackWin.length}` : "—";
    $("testAttackWinSub").textContent = attackWin.length ? "Scan / Brute / DoS" : "按 attack-priority";
    const nw = bd.normal_windows || { n: 0, false_alarms: 0 };
    $("testNormalWin").textContent = nw.n ? `${nw.n - (nw.false_alarms || 0)}/${nw.n}` : "—";
    $("testNormalWinSub").textContent = `normal_ext 正常窗 · ${nw.false_alarms || 0} 误报`;

    renderTestTable(bd);
    renderTestDetail(bd);
    renderMatrix(bd);
    renderPerClass(bd);
    renderBudgetChart();
    renderTestMeta();
    updateBudgetUI();
  }

  function filteredTestRows(bd) {
    const f = state.testFilters;
    const q = (f.search || "").trim().toLowerCase();
    return rowsOf(bd).filter((r) => {
      if (f.scope === "attack" && r.capture !== "victim8_attack") return false;
      if (f.scope === "normal" && r.capture !== "victim8_normal_ext") return false;
      if (f.cls !== "All" && r.true_window_type !== f.cls) return false;
      if (q) {
        const hay = [r.window, r.time, r.capture, r.true_window_type, r.pred_window_type, r.true_majority, r.pred_majority].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderTestTable(bd) {
    const rows = filteredTestRows(bd);
    ensureTestSelection(rows);
    const scopeLabel = state.testFilters.scope === "attack" ? "victim8 攻击 capture" : state.testFilters.scope === "normal" ? "normal_ext 正常窗" : "全部 36 窗";
    $("testTableTitle").textContent = `${scopeLabel} · ${state.budget} 标签`;
    $("testRowCount").textContent = `${rows.length} / ${rowsOf(bd).length}`;
    if (!rows.length) {
      $("testRows").innerHTML = `<tr><td colspan="7" class="empty-mini" style="text-align:center;padding:26px">没有匹配的窗口；请调整筛选条件。</td></tr>`;
      return;
    }
    $("testRows").innerHTML = rows.map((r) => {
      const ok = r.true_window_type === r.pred_window_type;
      const miss = !ok && r.true_window_type !== "Normal" && r.pred_window_type === "Normal";
      const key = keyOf(r);
      return `<tr class="row ${key === state.selectedTestKey ? "selected" : ""} ${miss ? "is-miss" : ""}" data-key="${esc(key)}">
        <td class="time-cell">${esc(r.window ? r.window.slice(11, 16) : r.time || "")}</td>
        <td>${r.capture === "victim8_attack" ? "attack" : "normal_ext"}</td>
        <td><span class="tag tag-${typeClass(r.true_window_type)}">${esc(r.true_window_type)}</span></td>
        <td><span class="tag tag-${typeClass(r.pred_window_type)}">${esc(r.pred_window_type)}</span></td>
        <td class="num">${num(r.n_flows || 0)}</td>
        <td class="accuracy ${r.flow_accuracy === 1 ? "ok" : "bad"}">${pct(r.flow_accuracy || 0)}</td>
        <td class="${ok ? "ok" : "bad"}">${ok ? "✓ 正确" : "✗ 错误"}</td>
      </tr>`;
    }).join("");
  }

  function renderTestDetail(bd) {
    const row = rowsOf(bd).find((r) => keyOf(r) === state.selectedTestKey);
    const badge = $("testDetailBadge");
    if (!row) {
      $("testDetailTitle").textContent = "点击表格查看详情";
      badge.classList.add("hidden");
      $("testDetail").innerHTML = `<div class="detail-empty">从上方表格选择一个窗口。</div>`;
      return;
    }
    $("testDetailTitle").textContent = `${row.window} · ${row.capture}`;
    badge.classList.remove("hidden");
    badge.className = `tag tag-${typeClass(row.pred_window_type)}`;
    badge.textContent = row.true_window_type === row.pred_window_type ? "预测正确" : "预测错误";
    $("testDetail").innerHTML = windowDetailHtml(row, { mode: "test" });
  }

  function renderMatrix(bd) {
    const flow = bd.flow_level || {};
    const labels = flow.confusion_matrix_labels || CLASSES;
    const cm = flow.confusion_matrix || [];
    let html = `<div class="matrix-head"></div>${labels.map((l) => `<div class="matrix-head">${esc(l)}</div>`).join("")}`;
    labels.forEach((rowLabel, i) => {
      html += `<div class="matrix-label">${esc(rowLabel)}</div>`;
      (cm[i] || []).forEach((v, j) => {
        const val = Number(v || 0);
        const cls = val === 0 ? "" : i === j ? "diag has-value" : "offdiag has-value";
        html += `<div class="matrix-cell ${cls}" title="真实 ${esc(labels[i])} → 预测 ${esc(labels[j])}：${num(val)} 条 flow">${num(val)}</div>`;
      });
    });
    $("testMatrix").innerHTML = html;
  }

  function renderPerClass(bd) {
    const per = (bd.flow_level || {}).per_class || {};
    $("testPerClass").innerHTML = CLASSES.map((c) => {
      const m = per[c] || {};
      const r = Number(m.recall || 0);
      const f = Number(m.f1 || 0);
      const p = Number(m.precision || 0);
      return `<div class="pc-row">
        <span class="pc-name"><i class="dot dot-${typeClass(c)}"></i>${esc(c)}</span>
        <div class="pc-track"><div class="pc-fill ${typeClass(c)}" style="width:${Math.max(1, r * 100)}%"></div></div>
        <span class="pc-val">${r.toFixed(2)}</span>
        <span class="pc-sub">P ${p.toFixed(2)} · F1 ${f.toFixed(2)} · support ${num(m.support || 0)}</span>
      </div>`;
    }).join("");
  }

  function renderBudgetChart() {
    if (!state.test || !state.test.budget_data) {
      $("testBudgetChart").innerHTML = `<div class="empty-mini">旧版数据文件没有 per-budget 指标。</div>`;
      return;
    }
    const rows = BUDGETS.map((b) => {
      const d = state.test.budget_data[b];
      return { b, d };
    }).filter((x) => x.d);
    const bar = (value, cls) => {
      const v = Number(value);
      if (!Number.isFinite(v)) return "";
      const w = Math.max(2, Math.min(100, ((v - 0.9) / 0.1) * 100));
      return `<div class="bg-bar-line"><span>${cls === "gat" ? "GAT" : cls === "mlp99" ? "MLP-99" : "MLP-76"}</span><div class="bg-bar-track"><div class="bg-bar-fill ${cls}" style="width:${w}%"></div></div><span class="bg-bar-val">${v.toFixed(4)}</span></div>`;
    };
    $("testBudgetChart").innerHTML = rows.map(({ b, d }) => `<button type="button" class="bg-row ${b === state.budget ? "active" : ""}" data-budget="${b}">
        <div class="bg-row-head"><b>${b} 标签</b><span>${d.labeled_counts ? num(attackLabeledCount(d)) + " attack 标签" : ""}</span></div>
        <div class="bg-bars">${bar(d.gat_macro_f1, "gat")}${bar(d.mlp99_macro_f1, "mlp99")}${bar(d.mlp76_macro_f1, "mlp76")}</div>
      </button>`).join("");
    const cur = state.test.budget_data[state.budget];
    const lc = attackLabeledCount(cur);
    $("testBudgetNote").textContent = `条形从 0.90 起放大显示（仅用于区分接近 1.000 的值）。当前 ${state.budget}：${lc != null ? num(lc) + " 条 Attack 标签" : "—"}；Normal 标签全部可用。`;
  }

  function renderTestMeta() {
    $("testMeta").innerHTML = metaHtml([
      { key: "模型", value: state.test.model || "—" },
      { key: "训练 / 测试", value: state.test.split || "—" },
      { key: "测试集", value: state.test.test_label || "—" },
      { key: "标签预算", value: "full: 44,407 Attack；5%: 2,220；1%: 444；Normal 13,896 全可用" },
      { key: "这是干什么的", value: "离线留出评估：用训练时没见过的 victim8 留出窗口（36 窗 / 5,825 flow）检查模型本身的 flow 级准确率和各类召回；不是当前实时流量，也不是实时告警。" },
      { key: "说明", value: state.test.note || "—" },
      { key: "注意", value: "full / 5% / 1% 是训练标签预算的对比实验；实时检测请切到顶部「实时检测」，最近历史请到「最近回放」。" },
    ]);
  }

  // ---------------------------------------------------------------- recent replay
  function recentReplayRows() {
    return state.live && Array.isArray(state.live.windows) ? state.live.windows : [];
  }

  function stopReplay() {
    if (state.replay.timer) clearTimeout(state.replay.timer);
    state.replay.timer = null;
    state.replay.playing = false;
    updateReplayButtons();
  }

  function updateReplayButtons() {
    $("btnReplayPlay").textContent = state.replay.playing ? "⏸ 暂停" : "▶ 播放";
    $("btnReplayPlay").classList.toggle("btn-primary", !state.replay.playing);
    $("replayToolbarState").textContent = state.replay.playing ? `播放中 · ${state.replay.speed}×` : "已暂停";
  }

  function setReplayIdx(i, opts = {}) {
    const rows = recentReplayRows();
    if (!rows.length) return;
    if (opts.pause) stopReplay();
    state.replay.idx = Math.max(0, Math.min(rows.length - 1, Number(i) || 0));
    renderReplay();
  }

  function scheduleReplayTick() {
    if (!state.replay.playing) return;
    const rows = recentReplayRows();
    if (!rows.length) { stopReplay(); return; }
    const delay = 1800 / Math.max(0.5, Number(state.replay.speed) || 1);
    state.replay.timer = setTimeout(() => {
      if (!state.replay.playing) return;
      if (state.replay.idx >= rows.length - 1) {
        stopReplay();
        renderReplay();
        return;
      }
      state.replay.idx += 1;
      renderReplay();
      scheduleReplayTick();
    }, delay);
  }

  function toggleReplay() {
    const rows = recentReplayRows();
    if (!rows.length) return;
    if (state.replay.playing) {
      stopReplay();
      renderReplay();
      return;
    }
    if (state.replay.idx >= rows.length - 1) state.replay.idx = 0;
    state.replay.playing = true;
    renderReplay();
    scheduleReplayTick();
  }

  function renderReplay() {
    const rows = recentReplayRows();
    if ($("replayTitle")) {
      $("replayTitle").textContent = rows.length ? `最近监测 · ${rows.length} 个 1 分钟窗口` : "最近监测 · 1 分钟窗口";
    }
    if (!state.live) {
      $("replayDetail").innerHTML = `<div class="detail-empty">加载常驻窗口…</div>`;
      updateReplayButtons();
      return;
    }
    if (!rows.length) {
      $("replayStep").textContent = `0 / 0`;
      $("replayProgress").style.width = "0%";
      $("replayDetail").innerHTML = `<div class="detail-empty">最近没有可回放的窗口。请确认常驻监听正在运行并已产出首个完整窗口。</div>`;
      $("replayTimeline").innerHTML = "";
      $("replayList").innerHTML = `<div class="empty-mini">暂无窗口</div>`;
      updateReplayButtons();
      hideAlert();
      return;
    }
    if (!state.replay.playing && state.replay.idx >= rows.length) state.replay.idx = rows.length - 1;
    state.replay.idx = Math.max(0, Math.min(rows.length - 1, state.replay.idx));
    const idx = state.replay.idx;
    const row = rows[idx];
    $("replayStep").textContent = `${idx + 1} / ${rows.length} · ${row.window || ""}`;
    $("replayProgress").style.width = `${((idx + 1) / rows.length) * 100}%`;
    $("replayDetail").innerHTML = windowDetailHtml(row, { mode: "recent" });
    renderReplayTimeline(rows, idx);
    renderReplayList(rows, idx);
    updateReplayButtons();
    if ((row.pred_type || "Normal") !== "Normal") showAlert(row, "replay");
    else hideAlert();
  }

  function renderReplayTimeline(rows, selected) {
    const maxN = Math.max(1, ...rows.map((r) => Number(r.n_flows || 0)));
    $("replayTimeline").innerHTML = rows.map((r, i) => {
      const h = 8 + 92 * Math.sqrt(Math.max(0, Number(r.n_flows || 0)) / maxN);
      const type = r.pred_type || "Normal";
      return `<button type="button" class="tl-col ${i === selected ? "selected" : ""}" data-replay-index="${i}" title="${esc(r.time || "")} · 预测 ${esc(type)} · ${num(r.n_flows || 0)} flow${r.alert ? " · 告警" : ""}">
        <span class="tl-bar-wrap"><span class="tl-bar ${typeClass(type)}" style="height:${h.toFixed(1)}%"></span></span>
        <span class="tl-time">${esc(r.time || "")}</span>
        <span class="tl-tag">${esc(TYPE_SHORT[type] || type)}</span>
      </button>`;
    }).join("");
  }

  function renderReplayList(rows, selected) {
    const attacks = rows.map((r, i) => ({ r, i })).filter(({ r }) => r.alert ?? (r.pred_type || "Normal") !== "Normal");
    if (!attacks.length) {
      $("replayList").innerHTML = `<div class="empty-mini">最近窗口中暂无预测攻击</div>`;
      return;
    }
    $("replayList").innerHTML = attacks.reverse().map(({ r, i }) => {
      const type = r.pred_type || "Normal";
      return `<button type="button" class="window-item ${r.alert ? "is-attack" : ""} ${i === selected ? "selected" : ""}" data-replay-index="${i}">
        <span class="win-time">${esc(r.time || "")}</span>
        <span class="win-main"><span class="win-title"><i class="dot dot-${typeClass(type)}"></i>${esc(type)}</span><span class="win-sub">${num(r.n_flows || 0)} flows · ${pct(r.attack_flow_share || 0, 0)} attack</span></span>
        <span class="win-right">${esc(TYPE_SHORT[type] || type)}</span>
      </button>`;
    }).join("");
  }

  // ---------------------------------------------------------------- tabs, sync, budget
  function updateModeBadge() {
    const badge = $("modeBadge");
    if (state.tab === "live" && state.live) {
      if (state.live.mode === "replay") {
        badge.className = "badge badge-idle";
        badge.textContent = "REPLAY 状态 · 非实时";
        return;
      }
      if (isHistoricalState(state.live)) {
        badge.className = "badge badge-idle";
        badge.textContent = state.live.status === "stopped" ? "SNAPSHOT · 常驻监听已停止" : "SNAPSHOT · 采集已结束";
        return;
      }
      if (state.live.status === "running") {
        badge.className = "badge badge-live";
        badge.textContent = "LIVE 实时";
        return;
      }
    }
    const map = {
      live: ["badge badge-live", "LIVE 实时"],
      test: ["badge badge-test", "OFFLINE 离线评估"],
      replay: ["badge badge-replay", "REPLAY 最近窗口"],
    };
    const [cls, text] = map[state.tab] || map.live;
    badge.className = cls;
    badge.textContent = text;
  }

  function updateSync() {
    if (state.tab === "live") {
      const info = liveStatusInfo(state.live);
      setSync(info.text, info.cls);
    } else if (state.tab === "test") {
      setSync(state.lastTestFetch ? `已加载 ${timeNow()}` : "加载中…", state.testError ? "is-error" : "");
    } else {
      const n = recentReplayRows().length;
      setSync(n ? `最近窗口 · ${n} 窗` : (state.live ? "等待常驻窗口" : "加载中…"), state.live ? "" : "is-warn");
    }
  }

  function updateBudgetUI() {
    document.querySelectorAll(".segmented [data-budget]").forEach((b) => b.classList.toggle("active", b.dataset.budget === state.budget));
  }

  function setBudget(b) {
    if (!BUDGETS.includes(b)) return;
    state.budget = b;
    updateBudgetUI();
    if (state.tab === "test") renderTest();
  }

  function setTab(tab) {
    if (!["live", "test", "replay"].includes(tab)) return;
    if (state.tab === "replay" && state.replay.playing) stopReplay();
    state.tab = tab;
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    ["live", "test", "replay"].forEach((v) => {
      $(`${v}View`).classList.toggle("hidden", v !== tab);
      $(`${v}Controls`).classList.toggle("hidden", v !== tab);
    });
    updateModeBadge();
    if (tab === "live") {
      hideAlert();
      renderLive();
      fetchLive();
    } else if (tab === "test") {
      hideAlert();
      renderTest();
    } else {
      renderReplay();
      fetchLive().then(() => {
        if (state.tab === "replay") { renderReplay(); updateSync(); }
      });
    }
    scheduleRefresh();
    updateSync();
  }

  function scheduleRefresh() {
    if (state.refreshTimer) clearTimeout(state.refreshTimer);
    state.refreshTimer = null;
    if (!state.autoRefresh) return;
    if (state.tab === "live") {
      state.refreshTimer = setTimeout(async () => {
        await fetchLive();
        scheduleRefresh();
      }, 2000);
    } else if (state.tab === "test") {
      state.refreshTimer = setTimeout(async () => {
        await loadTestData();
        scheduleRefresh();
      }, 10000);
    } else if (state.tab === "replay") {
      state.refreshTimer = setTimeout(async () => {
        await fetchLive();
        if (state.tab === "replay" && !state.replay.playing) renderReplay();
        scheduleRefresh();
      }, 5000);
    }
  }

  // ---------------------------------------------------------------- init & listeners
  function bind() {
    document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));

    $("autoRefresh").addEventListener("change", (e) => {
      state.autoRefresh = e.target.checked;
      scheduleRefresh();
    });

    document.addEventListener("click", (e) => {
      const b = e.target.closest("[data-budget]");
      if (b) {
        e.preventDefault();
        setBudget(b.dataset.budget);
      }
    });

    $("btnRefreshLive").addEventListener("click", async () => {
      const btn = $("btnRefreshLive");
      btn.textContent = "刷新中…";
      btn.disabled = true;
      await fetchLive();
      btn.textContent = "刷新";
      btn.disabled = false;
      if (state.tab === "live") setSync(`已刷新 ${timeNow()}`, liveStatusInfo(state.live).cls);
    });
    $("btnRefreshTest").addEventListener("click", async () => {
      const btn = $("btnRefreshTest");
      btn.textContent = "刷新中…";
      btn.disabled = true;
      await loadTestData();
      btn.textContent = "刷新数据";
      btn.disabled = false;
    });
    $("btnFollowLatest").addEventListener("click", () => {
      state.liveFollow = true;
      if (state.live && state.live.windows && state.live.windows.length) state.liveSelected = state.live.windows.length - 1;
      renderLive();
      updateSync();
    });

    $("testScope").addEventListener("change", (e) => {
      state.testFilters.scope = e.target.value;
      state.selectedTestKey = null;
      renderTest();
    });
    $("testClass").addEventListener("change", (e) => {
      state.testFilters.cls = e.target.value;
      state.selectedTestKey = null;
      renderTest();
    });
    $("testSearch").addEventListener("input", (e) => {
      state.testFilters.search = e.target.value;
      renderTest();
    });

    $("testRows").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-key]");
      if (!tr) return;
      state.selectedTestKey = tr.dataset.key;
      renderTest();
    });

    $("liveTimeline").addEventListener("click", (e) => {
      const b = e.target.closest("[data-live-index]");
      if (!b) return;
      state.liveFollow = false;
      state.liveSelected = Number(b.dataset.liveIndex);
      renderLive();
      updateSync();
    });
    $("liveAlerts").addEventListener("click", (e) => {
      const b = e.target.closest("[data-live-index]");
      if (!b) return;
      state.liveFollow = false;
      state.liveSelected = Number(b.dataset.liveIndex);
      renderLive();
      updateSync();
    });
    $("liveWindows").addEventListener("click", (e) => {
      const b = e.target.closest("[data-live-index]");
      if (!b) return;
      state.liveFollow = false;
      state.liveSelected = Number(b.dataset.liveIndex);
      renderLive();
      updateSync();
    });

    $("btnReplayPlay").addEventListener("click", toggleReplay);
    $("btnReplayPrev").addEventListener("click", () => setReplayIdx(state.replay.idx - 1, { pause: true }));
    $("btnReplayNext").addEventListener("click", () => setReplayIdx(state.replay.idx + 1, { pause: true }));
    $("btnReplayReset").addEventListener("click", () => setReplayIdx(0, { pause: true }));
    $("replaySpeed").addEventListener("change", (e) => {
      state.replay.speed = Number(e.target.value) || 2;
      if (state.replay.playing) scheduleReplayTick();
      updateReplayButtons();
    });
    $("replayTimeline").addEventListener("click", (e) => {
      const b = e.target.closest("[data-replay-index]");
      if (b) setReplayIdx(Number(b.dataset.replayIndex), { pause: true });
    });
    $("replayList").addEventListener("click", (e) => {
      const b = e.target.closest("[data-replay-index]");
      if (b) setReplayIdx(Number(b.dataset.replayIndex), { pause: true });
    });
  }

  async function init() {
    bind();
    // Load both sources in parallel; default to LIVE only if a live state with windows exists.
    await Promise.allSettled([loadTestData(), fetchLive()]);
    const hasLive = !!(state.live && state.live.mode !== "replay"
      && (state.live.status === "running" || state.live.status === "stopped" || (Array.isArray(state.live.windows) && state.live.windows.length)));
    const requested = new URLSearchParams(location.search).get("tab");
    state.tab = ["live", "test", "replay"].includes(requested) ? requested : (hasLive ? "live" : "test");
    setTab(state.tab);
    updateBudgetUI();
  }

  init();
})();
