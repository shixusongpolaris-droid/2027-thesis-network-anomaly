// Prefer the independently clocked feed. Never present a stale snapshot as live.
window.chooseLiveSource = (short, legacy) => {
  const fresh = d => {
    const age = Date.now() - Date.parse(d?.updated_at);
    return d?.status === "running" && age >= -5000 && age < (d.window_seconds === 15 ? 35000 : 150000);
  };
  if (fresh(short)) return short;
  if (fresh(legacy)) return legacy;
  const last = short?.windows?.length ? short : legacy;
  return last?.status === "running" ? {...last,status:"stopped"} : last;
};

// P1-2 display receipts: called only after the live DOM has been painted.
// Missing receipts are intentionally left missing; request/fetch time is NOT used
// as displayed_at. The server calculates the browser clock offset.
window.P1DisplayReceipt = (() => {
  const sent = new Set();
  const pending = new Set();
  const latest = new Map();
  function retryCurrent() {
    if (!document.hidden) for (const args of latest.values()) reportAfterPaint(...args);
  }
  document.addEventListener("visibilitychange", retryCurrent);
  window.addEventListener("focus", retryCurrent);
  window.addEventListener("online", retryCurrent);
  const clientId = (window.crypto && crypto.randomUUID)
    ? crypto.randomUUID()
    : `client-${Date.now()}-${Math.random().toString(36).slice(2)}`;

  function reportAfterPaint(data, row, pageLabel) {
    if (!data || !row) return;
    const runId = row.run_id || data.run_id;
    const start = row.start != null ? row.start : row.start_at;
    if (!runId || start == null) return; // legacy services without P1 run identity
    const width = Number(row.width_s || data.window_seconds || 15);
    const key = [runId, row.instance_id || data.instance_id || "", row.session_id || data.session_id || "", width, start].join("|");
    latest.set(width, [data, row, pageLabel, key]);
    if (document.hidden || pending.has(key) || sent.has(key)) return;
    pending.add(key);
    const current = () => latest.get(width)?.[3] === key && !document.hidden;
    const send = () => {
      if (!current() || !document.hasFocus()) {
        pending.delete(key);
        return;
      }
      const displayed = new Date();
      const sentAt = new Date();
      const visible = document.visibilityState === "visible";
      const focused = typeof document.hasFocus === "function" ? document.hasFocus() : false;
      const body = {
        run_id: runId,
        instance_id: row.instance_id || data.instance_id || null,
        session_id: row.session_id || data.session_id || null,
        width_s: width,
        start_at: Number(start),
        window_iso: row.window || null,
        displayed_at: displayed.toISOString(),
        displayed_epoch_ms: displayed.getTime(),
        sent_at: sentAt.toISOString(),
        sent_epoch_ms: sentAt.getTime(),
        browser_epoch_ms: Date.now(),
        page_visible: visible,
        page_focused: focused,
        page_foreground: !!(visible && focused),
        visibility_state: document.visibilityState,
        page_url: location.pathname + location.search,
        page_title: document.title,
        receipt_source: "browser",
        client_id: clientId,
        page_label: pageLabel || null,
      };
      async function deliver(attempt) {
        try {
          const res = await fetch("/api/display_receipt", {
        signal: AbortSignal.timeout(4000),
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({...body, sent_epoch_ms: Date.now(), sent_at: new Date().toISOString()}),
        keepalive: true,
        cache: "no-store",
          });
          if (res.ok && (await res.json()).ok) {
            sent.add(key);
            if (sent.size > 512) sent.delete(sent.values().next().value);
          } else if (res.status >= 500) throw Error("receipt unavailable");
        } catch {
          if (attempt < 2 && current()) {
            setTimeout(() => deliver(attempt + 1), 500 * (attempt + 1));
            return;
          }
        }
        pending.delete(key);
      }
      deliver(0);
    };
    // Two frames: DOM update is painted before displayed_at is captured.
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => requestAnimationFrame(send));
    } else {
      pending.delete(key);
    }
  }
  return { reportAfterPaint, sent, clientId };
})();
