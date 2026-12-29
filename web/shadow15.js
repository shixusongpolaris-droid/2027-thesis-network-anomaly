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
      const res = await fetch("./data/shadow15.json",{cache:"no-store",signal:AbortSignal.timeout(5000)});
      if (!res.ok) throw Error("unavailable");
      const d = await res.json();
      cards.replaceChildren();
      info.textContent = "";
      if (d.status !== "ok") {
        status.className = "warn";
        status.textContent = d.status === "waiting" ? "等待主服务采集" : "影子推理失败 · 请检查日志";
        return;
      }
      const lag = Math.round(Date.now()/1000-d.updated);
      const stale = lag > 100 || lag < -5;
      status.className = stale ? "warn":"";
      status.textContent = (stale ? "历史结果 · 更新延迟 " : "已更新 ") + clock(d.updated);
      const p = d.primary;
      card("主模型 60s · "+p.window.slice(11),p.n_flows ? p.pred_type+" · "+p.n_flows+" 流":"无有效流",
           !p.n_flows?"empty":p.pred_type==="Normal"?"":"flag");
      for (const row of d.rows.slice(-4)) {
        const attacks = Object.entries(row.counts).filter(([name,n])=>name!=="Normal" && n);
        const value = attacks.map(([name,n])=>name+" "+n).join(" / ");
        card("影子 15s · "+clock(row.start),!row.n?"无有效流":value || "Normal · "+row.n+" 流",
             !row.n?"empty":value?"flag":"");
      }
      const delay = Math.round(d.updated-d.rows.at(-1).start-15);
      info.textContent = "最近四个完整短窗 · 末窗闭合至结果发布 "+delay+" 秒 · 本批处理 "+d.elapsed+" 秒 · 主窗为文件标签，短窗按包时间对齐，流数不可直接相加比较。";
    } catch {
      cards.replaceChildren();
      info.textContent = "";
      status.className = "warn";
      status.textContent = "影子服务暂不可用";
    } finally {
      setTimeout(update,3000);
    }
  }
  update();
})();
