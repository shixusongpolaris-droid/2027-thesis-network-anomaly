(() => {
  const status = document.getElementById("shadowStatus");
  const cards = document.getElementById("shadowCards");
  const info = document.getElementById("shadowInfo");
  const clock = t => new Date(t*1000).toLocaleTimeString("zh-CN",{hour12:false,timeZone:"Asia/Shanghai"});
  function card(label, value, kind) {
    const box = document.createElement("div");
    box.className = kind;
    const caption = document.createElement("small");
    caption.textContent = label;
    const text = document.createElement("b");
    text.textContent = value;
    box.append(caption,text);
    cards.append(box);
  }
  async function update() {
    try {
      const res = await fetch("./data/live15.json",{cache:"no-store",signal:AbortSignal.timeout(5000)});
      if (!res.ok) throw Error("unavailable");
      const d = await res.json();
      cards.replaceChildren();
      info.textContent = "";
      const last = d.windows.at(-1);
      if (!last || d.status !== "running" || Date.now()/1000-last.published>35) {
        status.className = "warn";
        status.textContent = d.status === "starting" ? "等待首个完整窗口" : "短窗未更新 · 请检查采集状态";
        return;
      }
      status.className = "";
      status.textContent = "已发布 " + clock(last.published);
      const ref = d.baseline.at(-1);
      if (ref) card("对照 60s · "+ref.time, ref.pred_type+" · "+ref.n_flows+" 流",ref.alert?"flag":ref.n_flows?"":"empty");
      else card("对照 60s","等待完整分钟","empty");
      for (const row of d.windows.slice(-4)) {
        const value = row.types.map(k=>k+" "+row.pred_counts[k]).join(" / ");
        card("15s · "+row.time+" · +"+row.delay.toFixed(1)+"s",
             row.status === "error" ? "处理失败" : !row.n_flows?"无有效流":value || "Normal · "+row.n_flows+" 流",
             row.status === "error" ? "flag" : !row.n_flows?"empty":value?"flag":"");
      }
      info.textContent = "每窗 +秒数为闭合到发布的延迟，不含页面刷新。最新窗 "+last.packets+" 包 · 特征处理与推理 "+last.infer_ms+" ms · 迟到包 "+last.late+"。分钟对照独立提流。";
      if (window.P1DisplayReceipt && d.run_id) {
        // The 60s reference card and the latest 15s card are rendered here.
        // The helper dedups by run/instance/session/width/start against the main card.
        if (ref) window.P1DisplayReceipt.reportAfterPaint(d, ref, "shadow_60s");
        window.P1DisplayReceipt.reportAfterPaint(d, last, "shadow_15s");
      }
    } catch {
      cards.replaceChildren();
      info.textContent = "";
      status.className = "warn";
      status.textContent = "短窗服务暂不可用";
    } finally {
      setTimeout(update,1000);
    }
  }
  update();
})();
