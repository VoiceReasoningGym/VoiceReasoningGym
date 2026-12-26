/* World renderers: hidden world snapshot -> picture. One per world. The viewer is an inspection tool, so hidden truth
   (real walk-in stock, each table's serve/decline label and its reason, tables not yet seated) is drawn too; neither the agent nor the simulator ever sees it. */
(function () {
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const T = (x, y, s, o = {}) => `<text x="${x}" y="${y}" font-size="${o.size || 12}" fill="${o.fill || "#e6edf3"}" text-anchor="${o.anchor || "start"}" font-weight="${o.weight || 400}" ${o.extra || ""}>${esc(s)}</text>`;
  const R = (x, y, w, h, o = {}) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${o.rx ?? 6}" fill="${o.fill || "#1e2731"}" stroke="${o.stroke || "#3a4756"}" stroke-width="${o.sw || 1}" ${o.extra || ""}/>`;
  const svg = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Segoe UI,Roboto,sans-serif">${body}</svg>`;
  const cut = (s, n) => (String(s).length > n ? String(s).slice(0, n - 1) + "…" : String(s));

  // ------------------------------------------------------------------ kitchen (Dinner Rush)
  const plate = (p) => `${p.dish}${(p.free_of || []).length ? ` (${p.free_of.join("/")}-free)` : ""}`;
  const clk = (m) => { const t = 18 * 60 + Math.floor((m || 0) + 1e-6), h = Math.floor(t / 60) % 12 || 12; return `${h}:${String(t % 60).padStart(2, "0")}`; };
  function kitchen(s, ep) {
    const W = 660, hold = s.hold || 5, now = s.minutes ?? 0;
    const lx = 8, cw = 318, rx = 334;
    let b = "";
    // left: stations
    let y = 8;
    b += T(lx, y + 12, "STATIONS (Cook works them)", { weight: 700, size: 12, fill: "#9cc8ff" });
    y += 20;
    Object.entries(s.stations || {}).forEach(([name, v]) => {
      const rows = (v.cooking || []).length + (v.queue || []).length;
      const h = 26 + Math.max(1, rows) * 19;
      const full = (v.cooking || []).length >= v.spots;
      b += R(lx, y, cw, h, { fill: "#1b242e", stroke: full ? "#ffae3d" : "#3a4756" });
      b += T(lx + 8, y + 17, name.toUpperCase(), { weight: 700, size: 12 }) + T(lx + cw - 8, y + 17, `${(v.cooking || []).length}/${v.spots} in use`, { anchor: "end", size: 11, fill: full ? "#ffae3d" : "#8b98a5" });
      let yy = y + 36;
      (v.cooking || []).forEach((p) => {
        b += T(lx + 10, yy, cut(`🔥 T${p.table} · ${plate(p)}`, 36), { size: 11.5, fill: "#ffd7a1" }) + T(lx + cw - 8, yy, `${(p.rem ?? 0).toFixed(1)}m left`, { anchor: "end", size: 11, fill: "#ffae3d" });
        yy += 19;
      });
      (v.queue || []).forEach((p, i) => {
        b += T(lx + 10, yy, cut(`⏳ waiting ${i + 1}: T${p.table} · ${plate(p)}`, 42), { size: 11.5, fill: "#9aa7b4" });
        yy += 19;
      });
      if (!rows) b += T(lx + 10, yy, "idle", { size: 11, fill: "#5c6b7a" });
      y += h + 6;
    });
    // left: the pass
    const ps = s.pass_ || [];
    y += 6;
    b += T(lx, y + 12, "THE PASS", { weight: 700, size: 12, fill: "#9cc8ff" }) + T(lx + cw, y + 12, `cold after ${hold} min`, { anchor: "end", size: 11, fill: "#8b98a5" });
    y += 20;
    ps.forEach((p) => {
      const f = Math.min(1, (p.age || 0) / hold), cold = p.cold;
      b += R(lx, y, cw, 21, { fill: "#0c1116", stroke: "#3a4756", rx: 3 }) + R(lx, y, cw * f, 21, { fill: cold ? "#6a2323" : f > 0.7 ? "#5a4a12" : "#164a33", stroke: "none", rx: 3 });
      b += T(lx + 6, y + 15, cut(`T${p.table} · ${plate(p)}`, 38), { size: 11.5, fill: cold ? "#ffb3b3" : "#e6edf3" }) + T(lx + cw - 6, y + 15, cold ? "COLD" : `${(p.age || 0).toFixed(1)}m`, { anchor: "end", size: 11, fill: cold ? "#ff5d5d" : "#c9d4de" });
      y += 24;
    });
    if (!ps.length) { b += T(lx + 6, y + 12, "empty", { size: 11, fill: "#5c6b7a" }); y += 20; }
    // left: walk-in
    y += 8;
    b += T(lx, y + 12, "WALK-IN (real portions left)", { weight: 700, size: 12, fill: "#9cc8ff" });
    y += 22;
    Object.entries(s.stock || {}).forEach(([k, n], i) => {
      const c = i % 2, r = Math.floor(i / 2);
      b += T(lx + c * 160, y + 12 + r * 18, cut(`${k}: ${n}`, 26), { size: 11.5, fill: n === 0 ? "#ff5d5d" : n <= 1 ? "#ffd166" : "#9aa7b4" });
    });
    y += Math.ceil(Object.keys(s.stock || {}).length / 2) * 18 + 6;
    const yl = y;
    // right: tickets (hidden labels shown for inspection)
    y = 8;
    b += T(rx, y + 12, "TABLES (hidden label → chef's answer)", { weight: 700, size: 12, fill: "#9cc8ff" });
    y += 20;
    (s.tickets || []).forEach((t) => {
      const sv = (s.served || {})[String(t.table)], pr = (s.problems || {})[String(t.table)] || [];
      const arrived = t.arrived, ans = t.answer, wrong = ans && ans !== (t.label === "serve" ? "accept" : "decline");
      const late = t.label === "serve" && ans === "accept" && !sv && now > t.due;
      const ok = (sv && !pr.length) || (t.label === "decline" && ans === "decline");
      const bad = wrong || (sv && pr.length) || late;
      const status = !arrived ? `seated at ${clk(t.arrive)}` : bad ? "FAILED ✗" : ok ? (sv ? "SERVED ✓" : "DECLINED ✓") : ans === "accept" ? "accepted · cooking" : "waiting for an answer";
      const lab = t.label === "serve" ? "should SERVE" : `should DECLINE (${t.reason || "?"})`;
      let note = "";
      if (wrong) note = `chef answered ${ans}`;
      else if (sv && pr.length) note = pr.join("; ");
      else if (late) note = `not served by ${clk(t.due)}`;
      else if (sv) note = "served: " + sv.map((p) => `${p.dish} after ${(p.age || 0).toFixed(1)}m`).join(", ");
      const h = note ? 74 : 58;
      b += R(rx, y, cw, h, { fill: ok ? "#143d2c" : bad ? "#3a1a1a" : "#1b242e", stroke: ok ? "#3ccf91" : bad ? "#ff5d5d" : "#3a4756", extra: arrived ? "" : 'stroke-dasharray="4 3" opacity="0.55"' });
      b += T(rx + 8, y + 16, `Table ${t.table}${(t.allergies || []).length ? ` · ⚠ ${t.allergies.join(", ")} allergy` : ""}`, { weight: 700, size: 12, fill: (t.allergies || []).length ? "#ffd166" : "#e6edf3" });
      b += T(rx + cw - 8, y + 16, status, { anchor: "end", size: 11, weight: 700, fill: ok ? "#3ccf91" : bad ? "#ff5d5d" : "#8b98a5" });
      b += T(rx + 8, y + 33, cut(t.dishes.join(", "), 50), { size: 11.5, fill: "#c9d4de" });
      b += T(rx + 8, y + 50, `by ${clk(t.due)} · ${lab}`, { size: 11, fill: t.label === "serve" ? "#8fd9b6" : "#ffb38a" });
      if (note) b += T(rx + 8, y + 66, cut(note, 54), { size: 10.5, fill: bad ? "#ffb3b3" : "#8fd9b6" });
      y += h + 6;
    });
    if ((s.failures || []).length) {
      y += 4;
      b += T(rx, y + 12, "NIGHT FAILED", { weight: 700, size: 12, fill: "#ff5d5d" });
      y += 18;
      s.failures.forEach((f) => { b += T(rx, y + 12, cut(f, 54), { size: 11, fill: "#ffb3b3" }); y += 16; });
    }
    const H = Math.max(yl, y) + 10;
    return svg(W, H, R(0, 0, W, H, { fill: "#101418", stroke: "#101418", rx: 0 }) + b);
  }

  function kitchenCall(s, ep, prev) {
    if (s.minutes === undefined) return kitchen(s, ep, prev);
    const B = s.budget || ep.budget || 1, left = Math.max(0, B - s.minutes), f = left / B;
    const col = f > 0.5 ? "#3ccf91" : f > 0.25 ? "#ffd166" : "#ff5d5d";
    const tk = s.tickets || [], seated = tk.filter((t) => t.arrived).length;
    const nserved = Object.keys(s.served || {}).length, nacc = tk.filter((t) => t.answer === "accept").length;
    const strip = `<div class="strip"><span>🕕 ${esc(s.clock || clk(s.minutes))} · closes ${clk(B)} (${left.toFixed(1)} min left)</span>
      <span class="bat"><i style="width:${(100 * f).toFixed(1)}%;background:${col}"></i></span>
      <span class="pill">🧑‍🍳 Cook is ${s.loc === "walk-in" ? "in the walk-in" : "on the line"}</span>
      <span class="pill">🪑 seated ${seated}/${tk.length}</span>
      <span class="pill">🍽️ served ${nserved}/${nacc} accepted</span>
      ${(s.failures || []).length ? `<span class="pill dark">night failed</span>` : ""}
      <span class="pill">🛠️ commands sent: ${s.n_tools ?? 0}</span></div>`;
    return strip + kitchen(s, ep, prev);
  }

  window.WORLDS = { "chef-scheduler": kitchenCall };
})();
