"use strict";
// Additional chart kinds (scatter/bubble, sankey, matrix, icicle, sparkline) and generic chart cards.
// Loaded before monitor.js; uses its helpers (th, pal, fmtN, fmtT, niceTicks, roundRect, esc) at call time.

const jitter = (i) => (((i * 0.6180339887) % 1) - 0.5) * 0.3;  // spreads equal integer x values (attempt counts) for readability
const LANE_NAMES = { planning: "Planning & decisions", observation: "Views (visual)", measurement: "Measurement",
  tool_development: "Tool development", tool_execution: "Tool execution", reconstruction: "IFC modelling", validation: "Validation",
  human: "Human", no_tool_call: "No tool call" };
const laneColor = (lane, theme) => (lane in LANE_SLOT ? pal(theme)[LANE_SLOT[lane]] : th(theme).other);

function axisFrame(ctx, W, H, spec, T, xr, yr, L = 70, B = 40, top = 12) {
  const pw = W - L - RIGHT, ph = H - top - B;
  const xt = spec.xLog ? logTicks(xr[0], xr[1]) : niceTicks(xr[0], xr[1], Math.max(3, Math.floor(pw / 90)));
  const yt = niceTicks(yr[0], yr[1], Math.max(3, Math.floor(ph / 38)));
  const x0 = spec.xLog ? Math.log10(Math.max(xr[0], 1e-9)) : Math.min(xr[0], xt[0]);
  const x1 = spec.xLog ? Math.log10(xr[1]) : Math.max(xr[1], xt[xt.length - 1]);
  const y0 = Math.min(yr[0], yt[0]), y1 = Math.max(yr[1], yt[yt.length - 1]);
  const x = (v) => L + ((spec.xLog ? Math.log10(Math.max(v, 1e-9)) : v) - x0) / (x1 - x0 || 1) * pw;
  const y = (v) => top + ph - (v - y0) / (y1 - y0 || 1) * ph;
  ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle"; ctx.lineWidth = 1;
  for (const v of yt) { const py = Math.round(y(v)) + .5; ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke();
    ctx.fillStyle = T.muted; ctx.textAlign = "right"; ctx.fillText(fmtN(v, spec.yUnit), L - 8, py); }
  for (const v of xt) { const px = Math.round(x(v)) + .5; ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, top + ph); ctx.stroke();
    ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(fmtN(v, spec.xUnit), px, top + ph + 13); }
  ctx.strokeStyle = T.axis; ctx.beginPath(); ctx.moveTo(L, top + ph + .5); ctx.lineTo(L + pw, top + ph + .5); ctx.moveTo(L + .5, top); ctx.lineTo(L + .5, top + ph); ctx.stroke();
  ctx.fillStyle = T.muted; ctx.textAlign = "center";
  if (spec.xLabel) ctx.fillText(spec.xLabel, L + pw / 2, top + ph + 30);
  if (spec.yLabel) { ctx.save(); ctx.translate(14, top + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(spec.yLabel, 0, 0); ctx.restore(); }
  return { x, y, L, pw, top, ph };
}
function logTicks(a, b) { const out = []; for (let e = Math.floor(Math.log10(Math.max(a, 1e-9))); e <= Math.ceil(Math.log10(b)); e++) out.push(Math.pow(10, e)); return out; }

// spec: {kind:'scatter', points:[{x,y,r?,color,label,group}], lines?:[{points:[[x,y]],color,dash,name}], trend?:{slope,intercept}, xUnit,yUnit,xLabel,yLabel, xLog}
function drawScatter(ctx, W, H, spec, o) {
  const T = th(o.theme);
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H);
  const pts = spec.points.filter((p) => p.x != null && p.y != null && isFinite(p.x) && isFinite(p.y));
  const linePts = (spec.lines || []).flatMap((l) => l.points);
  if (!pts.length && !linePts.length) { ctx.fillStyle = T.muted; ctx.font = "12px Inter, Segoe UI, sans-serif"; ctx.textAlign = "center"; ctx.fillText(spec.message || "No data available.", W / 2, H / 2); ctx.restore(); return { hits: [] }; }
  const xs = pts.map((p) => p.x).concat(linePts.map((p) => p[0])), ys = pts.map((p) => p.y).concat(linePts.map((p) => p[1]));
  let xmin = spec.xLog ? Math.min(...xs.filter((v) => v > 0)) : Math.min(0, ...xs), xmax = Math.max(...xs);
  let ymin = spec.yZero === false ? Math.min(...ys) : Math.min(0, ...ys), ymax = Math.max(...ys);
  if (xmax === xmin) xmax = xmin + 1; if (ymax === ymin) ymax = ymin + 1;
  xmax += (xmax - xmin) * .05; if (spec.yZero === false) ymin -= (ymax - ymin) * .1; ymax += (ymax - ymin) * .1;
  const g = axisFrame(ctx, W, H, spec, T, [xmin, xmax], [ymin, ymax]);
  ctx.save(); ctx.beginPath(); ctx.rect(g.L, g.top - 4, g.pw + 6, g.ph + 8); ctx.clip();
  for (const l of spec.lines || []) {
    ctx.strokeStyle = l.color; ctx.lineWidth = l.width || 1.8; ctx.setLineDash(l.dash || []); ctx.beginPath();
    l.points.forEach((p, k) => (k ? ctx.lineTo(g.x(p[0]), g.y(p[1])) : ctx.moveTo(g.x(p[0]), g.y(p[1])))); ctx.stroke(); ctx.setLineDash([]);
  }
  if (spec.trend && spec.trend.slope != null) {
    ctx.strokeStyle = T.text; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.4; ctx.beginPath();
    ctx.moveTo(g.x(xmin), g.y(spec.trend.intercept + spec.trend.slope * xmin)); ctx.lineTo(g.x(xmax), g.y(spec.trend.intercept + spec.trend.slope * xmax)); ctx.stroke(); ctx.setLineDash([]);
  }
  const maxR = Math.max(1, ...pts.map((p) => p.r || 0)), hits = [];
  for (const p of [...pts].sort((a, b) => (b.r || 0) - (a.r || 0))) {
    const rad = p.r != null ? 4 + 18 * Math.sqrt((p.r || 0) / maxR) : (spec.dot || 4);
    const px = g.x(p.x), py = g.y(p.y);
    ctx.globalAlpha = p.r != null ? 0.72 : 0.9; ctx.fillStyle = p.color || pal(o.theme)[0];
    ctx.beginPath(); ctx.arc(px, py, rad, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
    ctx.lineWidth = 1.5; ctx.strokeStyle = T.bg; ctx.stroke();
    hits.push({ px, py, rad: Math.max(rad, 6), p });
  }
  ctx.restore();
  // label the largest bubbles / named points (selective direct labels)
  ctx.fillStyle = T.text; ctx.font = "10.5px Inter, Segoe UI, sans-serif"; ctx.textAlign = "left";
  for (const h of hits.filter((h) => h.p.showLabel).slice(0, spec.maxLabels ?? 6)) {
    const text = String(h.p.label).slice(0, 28), w = ctx.measureText(text).width, right = h.px + h.rad + 3 + w < W - 4;
    ctx.textAlign = right ? "left" : "right"; ctx.fillText(text, right ? h.px + h.rad + 3 : h.px - h.rad - 3, h.py);
  }
  if (spec.quadrant) { ctx.fillStyle = T.muted; ctx.textAlign = "left"; ctx.fillText(spec.quadrant, g.L + 8, g.top + 10); }
  ctx.restore();
  return { hits };
}

// spec: {kind:'sankey', flows:[{source,target,value}], columns:[prefix,...], label:(id)=>string, color:(id)=>color}
function drawSankey(ctx, W, H, spec, o) {
  const T = th(o.theme);
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  if (!spec.flows.length) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.message || "No data available.", W / 2, H / 2); ctx.restore(); return { hits: [] }; }
  const cols = spec.columns, nodes = {};
  for (const f of spec.flows) for (const id of [f.source, f.target]) nodes[id] = nodes[id] || { id, in: 0, out: 0, col: cols.findIndex((c) => id.startsWith(c)) };
  for (const f of spec.flows) { nodes[f.source].out += f.value; nodes[f.target].in += f.value; }
  const val = (n) => Math.max(n.in, n.out), pad = 10, top = 14, ph = H - top - 10, nodeW = 12;
  const labelW = (ci) => Math.max(40, ...Object.values(nodes).filter((n) => n.col === ci).map((n) => ctx.measureText(`${spec.label(n.id)} · ${fmtN(val(n), "tok")}`).width));
  const left = labelW(0) + 16, right = labelW(cols.length - 1) + 30;
  const colX = (i) => left + i * ((W - left - right) / Math.max(1, cols.length - 1));
  const byCol = cols.map((_, i) => Object.values(nodes).filter((n) => n.col === i).sort((a, b) => val(b) - val(a)));
  const total = Math.max(...byCol.map((c) => c.reduce((s, n) => s + val(n), 0)));
  const scale = (ph - pad * Math.max(...byCol.map((c) => c.length - 1))) / total;
  byCol.forEach((c, i) => { let y = top; for (const n of c) { n.x = colX(i); n.y = y; n.h = Math.max(2, val(n) * scale); n.sy = n.y; n.ty = n.y; y += n.h + pad; } });
  const hits = [];
  for (const f of [...spec.flows].sort((a, b) => b.value - a.value)) {
    const s = nodes[f.source], t = nodes[f.target], h = f.value * scale;
    const x0 = s.x + nodeW, x1 = t.x, y0 = s.sy + h / 2, y1 = t.ty + h / 2; s.sy += h; t.ty += h;
    ctx.strokeStyle = spec.color(f.target.startsWith(cols[cols.length - 1]) ? f.source : f.target, o.theme); ctx.globalAlpha = .38; ctx.lineWidth = Math.max(1, h);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo((x0 + x1) / 2, y0, (x0 + x1) / 2, y1, x1, y1); ctx.stroke(); ctx.globalAlpha = 1;
    hits.push({ kind: "link", f, x0, x1, y0, y1, h });
  }
  for (const n of Object.values(nodes)) {
    ctx.fillStyle = spec.color(n.id, o.theme); roundRect(ctx, n.x, n.y, nodeW, n.h, 2); ctx.fill();
    ctx.fillStyle = T.text; const right = n.col === cols.length - 1;
    ctx.textAlign = right ? "left" : (n.col === 0 ? "right" : "left");
    const lx = right ? n.x + nodeW + 6 : (n.col === 0 ? n.x - 6 : n.x + nodeW + 6);
    if (n.h > 9 || right || n.col === 0) ctx.fillText(`${spec.label(n.id)} · ${fmtN(val(n), "tok")}`, lx, n.y + n.h / 2);
    hits.push({ kind: "node", n, x0: n.x - 2, x1: n.x + nodeW + 2, y0: n.y, y1: n.y + n.h, value: val(n) });
  }
  ctx.restore();
  return { hits };
}

// spec: {kind:'matrix', rows:[{label, sub}], cols:[label], cells:[[{value, text, mark, tip}]], unit}
function drawMatrix(ctx, W, H, spec, o) {
  const T = th(o.theme), C = SEQUENTIAL_BY_THEME(o.theme);
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  if (!spec.rows.length) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.message || "No data available.", W / 2, H / 2); ctx.restore(); return { hits: [] }; }
  const L = Math.min(300, W * 0.36), top = 46, cw = Math.min(150, (W - L - RIGHT) / spec.cols.length), rh = (H - top - 8) / spec.rows.length;
  const max = Math.max(1, ...spec.cells.flat().map((c) => c ? c.value : 0)), hits = [];
  spec.cols.forEach((c, j) => { ctx.fillStyle = T.text; ctx.textAlign = "center"; ctx.fillText(String(c).slice(0, 22), L + cw * (j + .5), top - 26);
    ctx.fillStyle = T.muted; ctx.fillText(spec.colSub ? spec.colSub[j] : "", L + cw * (j + .5), top - 12); });
  spec.rows.forEach((r, i) => {
    const y0 = top + i * rh;
    ctx.fillStyle = T.text; ctx.textAlign = "right";
    if (r.sub) {
      ctx.fillText(String(r.label).slice(0, 44), L - 10, y0 + rh / 2 - 7);
      ctx.fillStyle = T.muted; ctx.font = "10px Inter, Segoe UI, sans-serif"; ctx.fillText(String(r.sub).slice(0, 60), L - 10, y0 + rh / 2 + 7);
      ctx.font = "11px Inter, Segoe UI, sans-serif";
    } else ctx.fillText(String(r.label).slice(0, 44), L - 10, y0 + rh / 2);
    spec.cols.forEach((_, j) => {
      const c = spec.cells[i][j], x0 = L + j * cw;
      if (!c) { ctx.strokeStyle = T.grid; ctx.strokeRect(x0 + 2.5, y0 + 2.5, cw - 5, rh - 5); return; }
      const k = Math.min(C.length - 1, Math.floor((Math.log1p(c.value) / Math.log1p(max)) * (C.length - 1)));
      ctx.fillStyle = C[k]; roundRect(ctx, x0 + 2, y0 + 2, cw - 4, rh - 4, 3); ctx.fill();
      ctx.fillStyle = k >= C.length / 2 ? "#ffffff" : T.text; ctx.textAlign = "center"; ctx.fillText(c.text, x0 + cw / 2, y0 + rh / 2);
      if (c.mark) { ctx.fillStyle = k >= C.length / 2 ? "#ffffff" : T.text; ctx.textAlign = "left"; ctx.fillText(c.mark, x0 + 6, y0 + rh / 2); }
      hits.push({ x0, x1: x0 + cw, y0, y1: y0 + rh, c, r, col: spec.cols[j] });
    });
  });
  ctx.restore();
  return { hits };
}
// sequential blue ramp (light: steps 100..700 of the reference palette; dark: own steps for the dark surface)
const SEQUENTIAL_LIGHT = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const SEQUENTIAL_BY_THEME = (theme) => seqRamp(theme);  // follows the selected colour theme

// spec: {kind:'icicle', root:{lane,count,runs,children}, depth}
function drawIcicle(ctx, W, H, spec, o) {
  const T = th(o.theme);
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "10.5px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  const root = spec.root, hits = [];
  if (!root || !root.count) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText("No runs.", W / 2, H / 2); ctx.restore(); return { hits }; }
  let maxDepth = 0; (function d(n, k) { maxDepth = Math.max(maxDepth, k); n.children.forEach((c) => d(c, k + 1)); })(root, 0);
  const top = 22, L = 8, cw = (W - L - RIGHT) / (maxDepth + 1), ph = H - top - 8;
  ctx.fillStyle = T.muted; ctx.textAlign = "center";
  for (let k = 0; k <= maxDepth; k++) ctx.fillText(k ? `decision phase ${k}` : "start", L + cw * (k + .5), 10);
  (function place(n, k, y0, h) {
    const x0 = L + k * cw;
    ctx.fillStyle = k ? laneColor(n.lane, o.theme) : T.axis; ctx.globalAlpha = k ? 0.85 : 0.5;
    roundRect(ctx, x0 + 1.5, y0 + 1, cw - 3, Math.max(1, h - 2), 3); ctx.fill(); ctx.globalAlpha = 1;
    if (h > 14 && cw > 60) { ctx.fillStyle = "#ffffff"; ctx.textAlign = "left"; ctx.fillText(`${(LANE_NAMES[n.lane] || n.lane).slice(0, Math.floor(cw / 6.2))} (${n.count})`, x0 + 6, y0 + h / 2); }
    hits.push({ x0, x1: x0 + cw, y0, y1: y0 + h, n, depth: k });
    let y = y0;
    for (const c of n.children) { const ch = h * c.count / n.count; place(c, k + 1, y, ch); y += ch; }
  })(root, 0, top, ph);
  ctx.restore();
  return { hits };
}

function drawSpark(canvas, series, color, theme) {
  const { ctx, w, h } = setupCanvas(canvas, 34), T = th(theme);
  ctx.fillStyle = T.bg; ctx.fillRect(0, 0, w, h);
  const pts = series.filter((p) => p[1] != null);
  if (pts.length < 2) { ctx.fillStyle = T.muted; ctx.font = "10px Inter, sans-serif"; ctx.fillText(pts.length ? "1 point" : "no data", 4, h / 2); return; }
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
  pts.forEach((p, k) => { const px = 2 + (p[0] - x0) / (x1 - x0 || 1) * (w - 4), py = h - 3 - (p[1] - y0) / (y1 - y0 || 1) * (h - 6); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.stroke();
}

function drawAny(ctx, W, H, spec, o) {
  if (spec.kind === "bars") return drawBars(ctx, W, H, spec, o);
  if (spec.kind === "scatter") return drawScatter(ctx, W, H, spec, o);
  if (spec.kind === "sankey") return drawSankey(ctx, W, H, spec, o);
  if (spec.kind === "matrix") return drawMatrix(ctx, W, H, spec, o);
  if (spec.kind === "icicle") return drawIcicle(ctx, W, H, spec, o);
  if (spec.kind === "gbars") return drawGroupedBars(ctx, W, H, spec, o);
  if (spec.kind === "hbars") return drawHBars(ctx, W, H, spec, o);
  if (spec.kind === "dotbars") return drawDotBars(ctx, W, H, spec, o);
  return drawChart(ctx, W, H, spec, { ...o, X: spec.X, xLabels: true });
}

// ---------------------------------------------------------------- generic chart cards (any view)
function renderCards(host, builder, stem) {
  const specs = builder();
  host.innerHTML = specs.map((c) => `<div class="card${c.wide ? " wide" : ""}" data-id="${c.id}"><div class="card-head"><h3>${esc(c.title)}</h3>
    <button class="export" data-export="${c.id}" title="Download this chart as PNG">⤓ PNG</button></div>
    ${c.subtitle ? `<div class="note" style="padding-top:4px">${esc(c.subtitle)}</div>` : ""}
    ${c.legendHtml ? `<div class="legend" style="padding:4px 12px 0">${c.legendHtml}</div>` : ""}<canvas></canvas>
    ${c.caption ? `<div class="note">${esc(c.caption)}</div>` : ""}</div>`).join("");
  const cards = specs.map((c, i) => ({ spec: c, el: host.children[i].querySelector("canvas") }));
  const draw = () => { for (const c of cards) { const { ctx, w, h } = setupCanvas(c.el, c.spec.height); c.geom = drawAny(ctx, w, h, c.spec, { theme: S.theme, hoverT: c.hoverT }); } };
  draw();
  host.querySelectorAll("[data-export]").forEach((b) => b.onclick = () => {
    download(cardCanvas(lightSpec(builder, b.dataset.export)), `${stem}_${b.dataset.export}`); });
  for (const c of cards) bindCard(c, draw);
  return { cards, draw, exportAll: () => cards.forEach((c, i) => setTimeout(() => download(cardCanvas(lightSpec(builder, c.spec.id)), `${stem}_${c.spec.id}`), i * 350)) };
}
function lightSpec(builder, id) {  // publication export: rebuild the chart with the light theme's colour steps
  const prev = S.theme; S.theme = "light";
  try { return builder().find((s) => s.id === id); } finally { S.theme = prev; }
}
function cardCanvas(spec, theme = "light") {
  const scale = 3, W = spec.exportWidth || 880, H = spec.height + 70, T = th(theme);
  const cv = document.createElement("canvas"); cv.width = W * scale; cv.height = H * scale;
  const ctx = cv.getContext("2d"); ctx.scale(scale, scale); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = T.strong; ctx.font = "600 15px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "top"; ctx.fillText(spec.exportTitle || spec.title, 16, 12);
  ctx.fillStyle = T.muted; ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.fillText((spec.subtitle || "").slice(0, 190), 16, 34);
  ctx.translate(0, 54);
  drawAny(ctx, W, spec.height, spec, { theme });
  return cv;
}
function bindCard(c, redraw) {
  c.el.onmousemove = (e) => {
    const r = c.el.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, spec = c.spec, g = c.geom || {};
    let html = "";
    if (spec.kind === "line" && g.L != null && !spec.message) {
      const X = spec.X, t = X.min + ((mx - g.L) / g.pw) * (X.max - X.min); c.hoverT = t; redraw();
      html = `<span class="k">${spec.xKind === "pct" ? t.toFixed(0) + " %" : spec.xKind === "k" ? "checkpoint #" + Math.round(t) : fmtT(t)}</span><br>` + spec.series.map((s) => {
        let p = null; for (const q of s.points) if (q[0] <= (spec.xKind === "k" ? Math.round(t) : t)) p = q; return p ? `<i style="background:${s.color}"></i>${esc(s.name)} <b>${fmtN(p[1], spec.unit)}</b>` : ""; }).filter(Boolean).join("<br>");
    } else if (spec.kind === "scatter") {
      const h = (g.hits || []).find((h) => Math.hypot(h.px - mx, h.py - my) <= h.rad);
      if (h) html = spec.tip ? spec.tip(h.p) : `<b>${esc(h.p.label)}</b><br>${fmtN(h.p.x, spec.xUnit)} · ${fmtN(h.p.y, spec.yUnit)}`;
    } else {
      const h = (g.hits || []).find((h) => mx >= h.x0 && mx <= h.x1 && my >= h.y0 && my <= h.y1);
      if (h && h.tip) html = h.tip;
      else if (h && spec.kind === "bars") html = `<b>${esc(h.bar.label)}</b><br>${esc(spec.title)}: <b>${fmtN(h.v.value, spec.unit)}</b>`;
      if (h && spec.kind === "matrix") html = h.c.tip;
      if (h && spec.kind === "icicle") html = `<b>${esc(LANE_NAMES[h.n.lane] || h.n.lane)}</b> at decision phase ${h.depth}<br>${h.n.count} run(s): ${esc(h.n.runs.map((x) => x.replace("hist-", "").slice(0, 16)).join(", "))}`;
      if (h && spec.kind === "sankey") html = `<b>${esc(spec.label(h.n.id))}</b><br>${fmtN(h.value, "tok")} tokens`;
    }
    if (!html) return hideTip();
    const tip = $("#tooltip"); tip.innerHTML = html; tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 10) + "px";
  };
  c.el.onmouseleave = () => { c.hoverT = null; redraw(); hideTip(); };
}

// ---------------------------------------------------------------- run analysis cards
function runAnalysisSpecs(tl, an) {
  const C = pal(), qvt = an.quality_vs_tokens, eff = an.efficiency, tf = an.token_flow;
  const tools = an.tools.filter((t) => t.usage || t.versions_created);
  const useTokens = tools.some((t) => t.dev_cost_tokens != null);
  const specs = [
    { id: "quality_tokens", title: "Quality vs tokens", height: 260, kind: "scatter",
      subtitle: "C2M RMSE at each evaluated checkpoint over the cumulative tokens used up to that point",
      xUnit: "tok", yUnit: "m", xLabel: "Cumulative tokens", yLabel: "C2M RMSE",
      message: qvt.available ? "No evaluated checkpoint yet." : "Token usage not recorded for this run (historical or untracked).",
      points: qvt.points.map((p) => ({ x: p.tokens, y: p.c2m_rmse_m, color: C[0], label: `${p.components} components`, t: p.t })),
      lines: qvt.points.length > 1 ? [{ points: qvt.points.map((p) => [p.tokens, p.c2m_rmse_m]), color: C[0] }] : [],
      tip: (p) => `<b>${fmtN(p.x, "tok")} tokens</b> · t ${fmtT(p.t)}<br>C2M RMSE <b>${fmtN(p.y, "m")}</b> · ${esc(p.label)}` },
    { id: "tool_efficiency", title: "Efficiency vs own tools", height: 260, kind: "scatter",
      subtitle: `${eff.metric} vs self-developed tools available at that moment` + (eff.regression.slope != null ?
        ` · slope ${eff.regression.slope.toPrecision(3)} per tool · Spearman ρ ${eff.regression.spearman_rho.toFixed(2)} (p ${eff.regression.spearman_p.toExponential(1)}, n ${eff.regression.n})` : ""),
      xUnit: "", yUnit: eff.unit === "tok" ? "tok" : "", xLabel: "Self-developed tools available (this run)", yLabel: eff.unit === "tok" ? "Tokens per call" : "Seconds per decision",
      points: eff.scatter.map(([x, y], i) => ({ x: x + ((i * 0.6180339) % 1 - 0.5) * 0.35, y, color: C[6], label: "" })),
      trend: eff.regression, dot: 3, caption: eff.note + (eff.provenance === "reconstructed" ? " Proxy metric: tokens were not recorded for this run." : ""),
      tip: (p) => `${fmtN(p.y, eff.unit === "tok" ? "tok" : "")} at ${Math.round(p.x)} tools` },
    { id: "token_flow", title: "Token flow", height: 340, kind: "sankey", wide: true,
      subtitle: "Token type, purpose and operation. Each request counts for the next tool call (estimated).",
      flows: tf.available ? tf.flows : [], message: "Token usage not recorded for this run (historical or untracked).",
      columns: ["type:", "act:", "op:"], label: (id) => { const v = id.split(":").slice(1).join(":"); return id.startsWith("act:") ? actLabel(v) : v; },
      color: (id, theme) => id.startsWith("act:") ? actColor(id.slice(4), theme) : id.startsWith("type:") ? pal(theme)[{ "Uncached input": 1, "Cached input": 2, "Output": 6 }[id.slice(5)] ?? 0] : th(theme).other },
    { id: "tool_landscape", title: "Tool efficiency", height: 300, kind: "scatter", wide: true,
      subtitle: `x: development cost (${useTokens ? "tokens for creating/revising the tool and its failed runs" : "attempts = versions created + failed runs; tokens not recorded"}) · y: geometric benefit (scan-supported model surface built from the tool's results) · size: number of executions`,
      xUnit: useTokens ? "tok" : "", yUnit: "", xLabel: useTokens ? "Development cost [tokens]" : "Development attempts", yLabel: "Geometric benefit [m²]",
      maxLabels: 8,
      points: tools.map((t, i) => ({ x: useTokens ? t.dev_cost_tokens : t.dev_effort + jitter(i), y: t.benefit_m2 ?? 0, r: t.usage, label: t.name, showLabel: (t.benefit_m2 || 0) > 0 || t.usage > 2,
        color: t.ad_hoc ? th().other : pal()[i % 8], tool: t })),
      tip: (p) => `<b>${esc(p.tool.name)}</b><br>${esc(p.tool.family)} · ${esc(p.tool.origin)}<br>executions ${p.tool.usage} (${p.tool.success_rate == null ? "n/a" : Math.round(p.tool.success_rate * 100) + " % ok"}) · versions ${p.tool.versions}<br>benefit ${fmtN(p.tool.benefit_m2, "")} m² from ${p.tool.components} components` },
  ];
  return specs;
}

// ---------------------------------------------------------------- decision tree (HTML)
function decisionTreeHtml(tree) {
  const lane = (l) => `<span class="lane-chip" style="background:${laneColor(l)}"></span>`;
  const node = (n) => {
    if (n.kind === "hypothesis") return `<details class="dt-node" ${n.actions > 0 ? "" : ""}><summary><b>${esc(n.label)}</b> <span class="chip">${esc(n.final_status || "–")}</span>
      <span class="muted">${n.actions} actions · ${n.built} components built · first ${fmtT(n.t)}</span>${n.uncertainty ? `<div class="muted">Uncertainty: ${esc(n.uncertainty)}</div>` : ""}</summary>
      <div class="dt-children">${n.children.map(node).join("")}</div></details>`;
    if (n.kind === "group" || n.kind === "episode") return `<details class="dt-node"><summary><b>${esc(n.label)}</b>${n.actions ? ` <span class="muted">${n.actions} actions</span>` : ""}</summary><div class="dt-children">${n.children.map(node).join("")}</div></details>`;
    if (n.kind === "status") return `<div class="dt-leaf status"><span class="t">${fmtT(n.t)}</span> status → <b>${esc(n.status)}</b>${n.next_action ? ` · next: ${esc(n.next_action)}` : ""}</div>`;
    if (n.kind === "decision") return `<div class="dt-leaf decision"><span class="t">${fmtT(n.t)}</span> ◆ <b>Decision:</b> ${esc(n.statement)}<div class="muted">Because: ${esc(n.reason || "–")} · evidence: ${esc((n.evidence || []).join(", ") || "–")} · confidence ${n.confidence ?? "n/a"}</div></div>`;
    const built = (n.changes?.added || []).length, mod = (n.changes?.modified || []).length;
    return `<div class="dt-leaf ${n.status !== "ok" ? "failed" : ""}"><span class="t">${fmtT(n.t)}</span> ${lane(n.lane)}<b>${esc(n.op)}</b>${n.status !== "ok" ? ` <span class="bad">✕ ${esc(n.status)}</span>` : ""}
      ${built ? ` <span class="chip">+${built} built</span>` : ""}${mod ? ` <span class="chip">${mod} revised</span>` : ""}${n.link && n.link !== "none" ? ` <span class="muted">(${esc(n.link)})</span>` : ""}
      ${n.rationale ? `<div class="why">“${esc(n.rationale)}”</div>` : ""}</div>`;
  };
  return `<p class="note" style="padding:0 0 6px">${esc(tree.note)}</p>${tree.children.map(node).join("") || '<p class="muted">No decisions recorded.</p>'}`;
}
function decisionTreeMarkdown(tree) {
  const lines = [`# Decision tree – run ${tree.label}`, "", `_${tree.note}_`, ""];
  const walk = (n, d) => {
    const pad = "  ".repeat(d);
    if (n.kind === "hypothesis") lines.push(`${pad}- **${n.label}** (final: ${n.final_status || "–"}; ${n.actions} actions, ${n.built} built)`);
    else if (n.kind === "group" || n.kind === "episode") lines.push(`${pad}- **${n.label}**`);
    else if (n.kind === "status") lines.push(`${pad}- ${fmtT(n.t)} status → ${n.status}`);
    else if (n.kind === "decision") lines.push(`${pad}- ${fmtT(n.t)} DECISION: ${n.statement} — because ${n.reason || "–"}`);
    else lines.push(`${pad}- ${fmtT(n.t)} ${n.op} [${n.status}]${n.rationale ? ` — "${n.rationale}"` : ""}`);
    (n.children || []).forEach((c) => walk(c, d + 1));
  };
  tree.children.forEach((c) => walk(c, 0));
  return lines.join("\n");
}
function downloadText(text, name) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type: "text/markdown" })); a.download = name; a.click(); }

// ---------------------------------------------------------------- overview (all runs or one dataset)
function overviewSpecs(ov) {
  const C = pal(), dsIndex = Object.fromEntries(ov.datasets.map((d, i) => [d, i]));
  const dsCol = (d, theme) => pal(theme)[(dsIndex[d] ?? 0) % 8];
  const runs = ov.runs, anyTokens = runs.some((r) => r.tokens != null);
  const explicit = ov.matrix.filter((m) => !m.ad_hoc).slice(0, 24);
  const landscape = ov.landscape.filter((t) => t.usage || t.dev_effort);
  const useTokens = landscape.some((t) => t.dev_cost_tokens != null);
  const byModel = new Set(runs.map((r) => r.model)).size > 1;   // several models: colour by model (as everywhere else), else by bridge
  const ovCol = (r, theme) => (byModel ? modelColor(r.model, theme) : dsCol(r.dataset, theme));
  const legend = byModel ? [...new Set(runs.map((r) => r.model))].sort().map((m) => `<span><i class="sq" style="background:${modelColor(m)}"></i>${esc((runs.find((r) => r.model === m) || {}).model_label || m)}</span>`).join("")
    : ov.datasets.map((d) => `<span><i class="sq" style="background:${dsCol(d)}"></i>${esc(d)}</span>`).join("");
  return [
    { id: "ov_quality_tokens", title: "Final quality vs tokens", height: 260, kind: "scatter", legendHtml: legend,
      xUnit: "tok", yUnit: "m", xLabel: "Total tokens of the run", yLabel: "Final C2M RMSE",
      message: "Token usage not recorded for these runs (historical or untracked).",
      points: anyTokens ? runs.filter((r) => r.tokens != null && r.c2m_rmse_m != null).map((r) => ({ x: r.tokens, y: r.c2m_rmse_m, color: ovCol(r), label: r.run_id, run: r })) : [],
      tip: (p) => `<b>${esc(p.run.dataset)}</b> · ${esc(p.label.slice(0, 22))}<br>${fmtN(p.x, "tok")} tokens · C2M ${fmtN(p.y, "m")} · ${p.run.components} components` },
    { id: "ov_accumulation", title: "Efficiency vs tool repository", height: 260, kind: "scatter", legendHtml: legend,
      subtitle: anyTokens ? "Tokens per final component vs self-developed tools available at run start (runs in chronological order)"
        : "Runtime per final component vs self-developed tools available at run start (tokens not recorded; runtime is the proxy)",
      xUnit: "", yUnit: anyTokens ? "tok" : "", xLabel: "Self-developed tools available at run start", yLabel: anyTokens ? "Tokens per component" : "Seconds per component",
      points: runs.filter((r) => (anyTokens ? r.tokens_per_component : r.runtime_per_component_s) != null)
        .map((r) => ({ x: r.tools_available_at_start, y: anyTokens ? r.tokens_per_component : r.runtime_per_component_s, color: ovCol(r), label: r.dataset, run: r, r: null })),
      tip: (p) => `<b>${esc(p.run.dataset)}</b> · ${esc(p.run.run_id.slice(0, 22))}<br>${p.x} tools available · ${fmtN(p.y, anyTokens ? "tok" : "")} per component · ${p.run.components} components` },
    { id: "ov_matrix", title: "Tool generalisation", height: Math.max(160, 26 * explicit.length + 60), kind: "matrix", wide: true,
      subtitle: "Rows: agent-developed and framework tools (ad-hoc experiment programs excluded) · cell: executions (success %) · ★ created on this bridge",
      rows: explicit.map((m) => ({ label: m.name })), cols: ov.datasets,
      colSub: ov.datasets.map((d) => `${runs.filter((r) => r.dataset === d).length} run(s)`),
      cells: explicit.map((m) => ov.datasets.map((d) => { const c = m.cells[d]; if (!c) return null;
        return { value: c.executions, text: `${c.executions}${c.executions ? ` (${Math.round(100 * c.successes / c.executions)} %)` : ""}`, mark: c.created ? "★" : "",
          tip: `<b>${esc(m.name)}</b> on ${esc(d)}<br>${c.executions} executions, ${c.successes} successful, ${c.runs} run(s)${c.created ? "<br>★ created on this bridge" : "<br>reused from another run"}` }; })),
      message: "No tools used." },
    { id: "ov_landscape", title: "Tool efficiency (all runs)", height: 320, kind: "scatter", wide: true,
      subtitle: `x: development cost (${useTokens ? "tokens" : "attempts: versions created + failed runs"}) · y: geometric benefit (scan-supported surface built from the tool's results, summed over runs) · size: executions`,
      xUnit: useTokens ? "tok" : "", yUnit: "", xLabel: useTokens ? "Development cost [tokens]" : "Development attempts", yLabel: "Geometric benefit [m²]",
      maxLabels: 10,
      points: landscape.map((t, i) => ({ x: useTokens ? t.dev_cost_tokens : t.dev_effort + jitter(i), y: t.benefit_m2 ?? 0, r: t.usage, label: t.name,
        showLabel: (t.benefit_m2 || 0) > 50 || t.usage > 4, color: t.ad_hoc ? th().other : pal()[i % 8], tool: t })),
      tip: (p) => `<b>${esc(p.tool.name)}</b><br>${esc(p.tool.family)} · used in ${p.tool.runs} run(s) on ${esc(p.tool.datasets.join(", "))}<br>executions ${p.tool.usage} · benefit ${fmtN(p.tool.benefit_m2, "")} m² · ${p.tool.components} components` },
    { id: "ov_flow", title: "Decision flow", height: 320, kind: "icicle", wide: true, root: ov.decision_flow,
      subtitle: "Phase of each successive agent decision (consecutive identical phases merged); height = share of runs taking that branch",
      legendHtml: Object.keys(LANE_SLOT).filter((l) => l !== "human").map((l) => `<span><i class="sq" style="background:${laneColor(l)}"></i>${esc(LANE_NAMES[l])}</span>`).join("") },
  ];
}
function runCardsHtml(runs) {
  return runs.map((r, i) => `<div class="run-card" data-run="${esc(r.run_id)}" style="border-top:3px solid ${modelColor(r.model)}"><div class="rc-head"><b>${esc(r.dataset)}</b><span class="chip">${esc(r.status)}</span></div>
    <div class="sub">${esc(r.model_label || r.model || "")} · ${esc(r.run_id.replace("hist-", "").slice(0, 12))} · ${fmtT(r.duration_s)}</div>
    <div class="rc-metrics"><span><b>${fmtN(r.c2m_rmse_m, "m")}</b> C2M</span><span><b>${fmtN(r.within_50mm, "%")}</b> ≤50 mm</span><span><b>${r.components}</b> components</span>
    <span><b>${r.tokens == null ? "n/a" : fmtN(r.tokens, "tok")}</b> tokens</span><span><b>${r.tools_created}</b> tools built</span><span><b>${r.tool_executions}</b> tool runs</span></div>
    <div class="rc-spark"><span class="muted">C2M</span><canvas data-spark="c2m"></canvas></div><div class="rc-spark"><span class="muted">Components</span><canvas data-spark="comp"></canvas></div></div>`).join("");
}
