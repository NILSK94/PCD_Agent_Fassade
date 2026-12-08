"use strict";
// ScanBIM Evaluation Monitor – canvas charts on one shared time axis, live via SSE, PNG export.

// ---------------------------------------------------------------- palette (validated reference palette, fixed order)
// Colour themes from the house colours (Farbgebung): blue #9DC3E6, gold #FFD966, green #E2F0D9 and their darker steps.
// "light"/"dark": categorical order for light/dark mode; "ramp": sequential gradient light -> dark (heat maps).
const PALETTES = {
  corporate: { name: "Corporate", light: ["#2E75B6", "#BF9000", "#548235", "#5B9BD5", "#E6A800", "#70AD47", "#1F4E79", "#7F6000"],
    dark: ["#9DC3E6", "#FFD966", "#A9D18E", "#5B9BD5", "#FFC000", "#70AD47", "#BDD7EE", "#FFE699"],
    ramp: ["#DEEBF7", "#BDD7EE", "#9DC3E6", "#5B9BD5", "#2E75B6", "#1F4E79", "#16365C"] },
  blue: { name: "Blue gradient", light: ["#1F4E79", "#5B9BD5", "#2E75B6", "#9DC3E6", "#16365C", "#7FAEDC", "#4A86C5", "#BDD7EE"],
    dark: ["#9DC3E6", "#2E75B6", "#DEEBF7", "#5B9BD5", "#BDD7EE", "#4A86C5", "#7FAEDC", "#1F4E79"],
    ramp: ["#DEEBF7", "#BDD7EE", "#9DC3E6", "#5B9BD5", "#2E75B6", "#1F4E79", "#16365C"] },
  gold: { name: "Gold gradient", light: ["#7F6000", "#E6A800", "#BF9000", "#FFD966", "#5C4500", "#F2BE2E", "#9E7700", "#FFE699"],
    dark: ["#FFD966", "#BF9000", "#FFF2CC", "#FFC000", "#FFE699", "#9E7700", "#F2BE2E", "#7F6000"],
    ramp: ["#FFF2CC", "#FFE699", "#FFD966", "#FFC000", "#BF9000", "#7F6000", "#5C4500"] },
  green: { name: "Green gradient", light: ["#385723", "#70AD47", "#548235", "#A9D18E", "#274019", "#8CC168", "#436A2B", "#C5E0B4"],
    dark: ["#A9D18E", "#548235", "#E2F0D9", "#70AD47", "#C5E0B4", "#436A2B", "#8CC168", "#385723"],
    ramp: ["#E2F0D9", "#C5E0B4", "#A9D18E", "#70AD47", "#548235", "#385723", "#274019"] },
};
const SERIES = { light: PALETTES.corporate.light, dark: PALETTES.corporate.dark };
let PALETTE = "corporate";
function seqRamp(theme) { const r = PALETTES[PALETTE].ramp; return theme === "dark" ? [...r].reverse() : r; }
const THEME = {
  dark: { bg: "#111922", text: "#e0e8ec", strong: "#f3f7f9", muted: "#9aa7b3", grid: "#1f2a35", axis: "#4a5866", critical: "#ff7b72", other: "#5d6b78" },
  light: { bg: "#ffffff", text: "#1d2329", strong: "#0d1216", muted: "#55616c", grid: "#e9edf1", axis: "#9aa6b1", critical: "#C00000", other: "#b5bec6" },
};
const LANE_SLOT = { planning: 6, observation: 0, measurement: 2, tool_development: 4, tool_execution: 1, reconstruction: 5, validation: 3, human: 7 };
const LEFT = 168, RIGHT = 18;

const S = {
  theme: document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"),
  datasets: [], view: null, tl: null, ds: null, X: { min: 0, max: 1 }, follow: true, hoverT: null, drag: null,
  panelsOn: { c2m: true, coverage: true, m2c: false, gt: true, components: true, tools: true, tokens: true, eff: true, tavail: true }, an: null, ov: null,
  dsAxis: "min", charts: [], filter: "", models: [], modelFilter: null, open: null,
};
document.documentElement.dataset.theme = S.theme;
function applyPalette(name) {
  PALETTE = PALETTES[name] ? name : "corporate";
  SERIES.light = PALETTES[PALETTE].light; SERIES.dark = PALETTES[PALETTE].dark;
  const st = document.documentElement.style;
  st.setProperty("--accent", PALETTES[PALETTE].light[0]); st.setProperty("--mint", S.theme === "dark" ? PALETTES[PALETTE].dark[0] : PALETTES[PALETTE].light[0]);
  try { localStorage.setItem("monitor.palette", PALETTE); } catch (e) { /* storage unavailable */ }
}
try { PALETTE = localStorage.getItem("monitor.palette") || "corporate"; } catch (e) { /* storage unavailable */ }
applyPalette(PALETTE);
const $ = (s) => document.querySelector(s);
// ---------------------------------------------------------------- one colour per model (same in sidebar, bridge views and results)
const modelKey = (r) => r.model || r.harness || "unknown";
function mergeModels(a, b) { return [...new Set([...(a || []), ...(b || [])])].sort(); }
function modelColor(key, theme) {
  const i = (S.models || []).indexOf(key);
  const slots = PALETTE === "corporate" ? [0, 1, 2, 4, 5, 3, 6, 7] : [4, 2, 3, 0, 6, 1, 7, 5];  // gradients: dark, medium, light first (agents stay distinguishable)
  return i < 0 ? th(theme).other : pal(theme)[slots[i % 8]];
}
const modelName = (r) => r.model_label || r.model || r.harness || "unknown";
const bridgeName = (b) => String(b || "").replace("_fr_blk", "").replace("bridge_", "Bridge ");
function loadOpen() { try { return new Set(JSON.parse(localStorage.getItem("monitor.open") || "[]")); } catch (e) { return new Set(); } }
function saveOpen() { try { localStorage.setItem("monitor.open", JSON.stringify([...S.open])); } catch (e) { /* storage unavailable */ } }
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pal = (theme) => SERIES[theme || S.theme];
const th = (theme) => THEME[theme || S.theme];

// ---------------------------------------------------------------- formatting
function fmtT(sec) {
  if (sec == null || !isFinite(sec)) return "–";
  sec = Math.max(0, sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = Math.floor(sec % 60);
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
}
function fmtN(v, unit) {
  if (v == null || !isFinite(v)) return "n/a";
  if (unit === "%") return (v * 100).toFixed(1) + " %";
  if (unit === "m") return Math.abs(v) < 1 ? (v * 1000).toFixed(0) + " mm" : v.toFixed(2) + " m";
  if (unit === "tok") return v >= 1e6 ? (v / 1e6).toFixed(2) + " M" : v >= 1e3 ? (v / 1e3).toFixed(1) + " k" : String(Math.round(v));
  if (Math.abs(v) >= 100 || Number.isInteger(v)) return String(Math.round(v));
  return v.toPrecision(3);
}
function niceTicks(min, max, n = 4) {
  if (!(max > min)) { max = min + 1; }
  const span = max - min, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n + 1) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function timeTicks(min, max) {
  const span = max - min, cands = [10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];
  const step = cands.find((s) => span / s <= 9) || 28800;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max; v += step) out.push(v);
  return out;
}

// ---------------------------------------------------------------- generic chart drawing (screen + export)
// spec: {kind:'line'|'lanes'|'bars', title, unit, series:[{name,points:[[x,y]],step,color,dash,width,markers}],
//        lanes, events, marks:[{x, shape, color, label}], pending:[x], message, xKind:'time'|'pct'|'cat', yMin}
function drawChart(ctx, W, H, spec, o) {
  const T = th(o.theme), C = pal(o.theme), L = spec.left ?? LEFT, B = o.xLabels ? 40 : 8, top = 8;
  const pw = W - L - RIGHT, ph = H - top - B;
  const X = o.X;
  const x = (v) => L + ((v - X.min) / (X.max - X.min || 1)) * pw;
  ctx.save();
  ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H);
  ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  // x grid + labels
  const xt = spec.xKind === "pct" ? niceTicks(X.min, X.max, 6) : spec.xKind === "k" ? niceTicks(X.min, X.max, Math.min(12, Math.ceil(X.max - X.min))).filter((v) => Number.isInteger(v)) : timeTicks(X.min, X.max);
  ctx.strokeStyle = T.grid; ctx.lineWidth = 1;
  for (const v of xt) {
    const px = Math.round(x(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, top + ph); ctx.stroke();
    if (o.xLabels) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.xKind === "pct" ? v + " %" : spec.xKind === "k" ? "#" + v : fmtT(v), px, top + ph + 13); }
  }
  ctx.strokeStyle = T.axis; ctx.beginPath(); ctx.moveTo(L, top + ph + 0.5); ctx.lineTo(L + pw, top + ph + 0.5); ctx.stroke();
  if (o.xLabels && spec.kind !== "lanes" || o.xLabels && spec.xLabel) {
    ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.xLabel ?? ({ pct: "Run progress [%]", k: "Run" }[spec.xKind] || "Time"), L + pw / 2, top + ph + 31);
  }
  let yScale = null;
  if (spec.message) {
    ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.message, L + pw / 2, top + ph / 2);
  } else if (spec.kind === "lanes") {
    const lanes = spec.lanes, rh = ph / lanes.length;
    lanes.forEach((ln, i) => {
      const y0 = top + i * rh;
      if (i % 2) { ctx.fillStyle = T.grid; ctx.globalAlpha = 0.35; ctx.fillRect(L, y0, pw, rh); ctx.globalAlpha = 1; }
      ctx.fillStyle = C[LANE_SLOT[ln.id] ?? 0]; ctx.fillRect(10, y0 + rh / 2 - 4, 8, 8);
      ctx.fillStyle = T.text; ctx.textAlign = "left"; ctx.fillText(ln.label, 24, y0 + rh / 2);
    });
    ctx.save(); ctx.beginPath(); ctx.rect(L, top, pw, ph); ctx.clip();
    const idx = Object.fromEntries(lanes.map((l, i) => [l.id, i]));
    for (const ev of spec.events) {
      const i = idx[ev.lane]; if (i == null) continue;
      const y0 = top + i * rh + rh * 0.18, h = rh * 0.64;
      const a = x(ev.t0), b = Math.max(x(ev.t1), a + 2.5);
      const failed = ev.status !== "ok";
      ctx.fillStyle = failed ? T.critical : C[LANE_SLOT[ev.lane] ?? 0];
      ctx.globalAlpha = o.selected === ev.id ? 1 : 0.88;
      roundRect(ctx, a, y0, b - a, h, Math.min(3, (b - a) / 2)); ctx.fill(); ctx.globalAlpha = 1;
      if (failed) { ctx.strokeStyle = T.critical; ctx.lineWidth = 1.6; const cx = (a + b) / 2, cy = y0 - 4;
        ctx.beginPath(); ctx.moveTo(cx - 3, cy - 3); ctx.lineTo(cx + 3, cy + 3); ctx.moveTo(cx + 3, cy - 3); ctx.lineTo(cx - 3, cy + 3); ctx.stroke(); }
      if (o.selected === ev.id) { ctx.strokeStyle = T.strong; ctx.lineWidth = 1.5; roundRect(ctx, a - 1, y0 - 1, b - a + 2, h + 2, 3); ctx.stroke(); }
    }
    ctx.restore();
  } else if (spec.kind === "line") {
    const ys = spec.series.flatMap((s) => s.points.map((p) => p[1])).filter((v) => v != null && isFinite(v));
    let lo = spec.yMin ?? (ys.length ? Math.min(...ys) : 0), hi = ys.length ? Math.max(...ys) : 1;
    if (spec.yMax != null) hi = Math.max(hi, spec.yMax);
    if (spec.zero !== false) lo = Math.min(lo, 0);
    if (hi - lo < 1e-9) hi = lo + (Math.abs(lo) || 1);
    hi += (hi - lo) * 0.08;
    const yt = niceTicks(lo, hi, Math.max(2, Math.floor(ph / 34)));
    lo = Math.min(lo, yt[0]); hi = Math.max(hi, yt[yt.length - 1]);
    const y = (v) => top + ph - ((v - lo) / (hi - lo)) * ph;
    yScale = { y, lo, hi };
    ctx.textAlign = "right";
    for (const v of yt) {
      const py = Math.round(y(v)) + 0.5;
      ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke();
      ctx.fillStyle = T.muted; ctx.fillText(fmtN(v, spec.unit), L - 8, py);
    }
    const yl = spec.yLabel ?? ({ tok: "Tokens", "%": "Share", m: "Deviation" }[spec.unit] || "");
    if (yl) { ctx.save(); ctx.translate(Math.max(12, L - 62), top + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = T.muted; ctx.fillText(yl, 0, 0); ctx.restore(); ctx.textAlign = "right"; }
    ctx.save(); ctx.beginPath(); ctx.rect(L - 6, top - 6, pw + 12, ph + 12); ctx.clip();
    spec.series.forEach((s, si) => {
      const pts = s.points.filter((p) => p[1] != null && isFinite(p[1]));
      if (!pts.length) return;
      const col = s.color || C[si];
      ctx.strokeStyle = col; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []); ctx.lineJoin = "round";
      ctx.beginPath();
      pts.forEach((p, k) => {
        const px = x(p[0]), py = y(p[1]);
        if (!k) ctx.moveTo(px, py);
        else if (s.step) { ctx.lineTo(px, y(pts[k - 1][1])); ctx.lineTo(px, py); }
        else ctx.lineTo(px, py);
      });
      if (s.step && s.extendTo != null) ctx.lineTo(x(s.extendTo), y(pts[pts.length - 1][1]));
      ctx.stroke(); ctx.setLineDash([]);
      if (s.markers !== false && pts.length < 400) for (const p of pts) {
        ctx.beginPath(); ctx.arc(x(p[0]), y(p[1]), s.r || 3.6, 0, 7); ctx.fillStyle = col; ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = T.bg; ctx.stroke();
      }
    });
    for (const mk of spec.marks || []) drawMark(ctx, x(mk.x), y(mk.y ?? lo) , mk, T, C);
    ctx.restore();
  }
  // pending evaluation ticks
  if (spec.pending && spec.pending.length) {
    ctx.strokeStyle = T.muted; ctx.lineWidth = 1;
    for (const t of spec.pending) { const px = x(t); ctx.beginPath(); ctx.moveTo(px, top + ph - 6); ctx.lineTo(px, top + ph); ctx.stroke(); }
  }
  // selection band + crosshair
  if (o.drag) { ctx.fillStyle = C[0]; ctx.globalAlpha = 0.12; ctx.fillRect(Math.min(o.drag.a, o.drag.b), top, Math.abs(o.drag.b - o.drag.a), ph); ctx.globalAlpha = 1; }
  if (o.hoverT != null && o.hoverT >= X.min && o.hoverT <= X.max) {
    const px = Math.round(x(o.hoverT)) + 0.5;
    ctx.strokeStyle = T.axis; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, top + ph); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.restore();
  return { x, yScale, L, pw, top, ph };
}
function drawMark(ctx, px, py, mk, T, C) {
  ctx.fillStyle = mk.color; ctx.strokeStyle = mk.color; ctx.lineWidth = 2;
  const r = 4.5;
  ctx.beginPath();
  if (mk.shape === "plus") { ctx.moveTo(px - r, py); ctx.lineTo(px + r, py); ctx.moveTo(px, py - r); ctx.lineTo(px, py + r); ctx.stroke(); }
  else if (mk.shape === "cross") { ctx.moveTo(px - r, py - r); ctx.lineTo(px + r, py + r); ctx.moveTo(px + r, py - r); ctx.lineTo(px - r, py + r); ctx.stroke(); }
  else { ctx.moveTo(px, py - r); ctx.lineTo(px + r, py); ctx.lineTo(px, py + r); ctx.lineTo(px - r, py); ctx.closePath(); ctx.fill(); }
}
function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }

function drawBars(ctx, W, H, spec, o) {
  const T = th(o.theme), C = pal(o.theme), L = 78, B = spec.xLabel ? 54 : 40, top = 10, pw = W - L - RIGHT, ph = H - top - B;
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  const vals = spec.bars.flatMap((b) => b.values.map((v) => v.value)).filter((v) => v != null && isFinite(v));
  if (!vals.length) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.message || "no data", W / 2, H / 2); ctx.restore(); return null; }
  const hi = Math.max(...spec.bars.map((b) => b.values.reduce((s, v) => s + (spec.stacked ? v.value || 0 : 0), 0) || Math.max(...b.values.map((v) => v.value || 0)))) * 1.1 || 1;
  const yt = niceTicks(0, hi, 4);
  while (yt[yt.length - 1] < hi) yt.push(+(yt[yt.length - 1] + (yt[1] - yt[0])).toFixed(10));
  const top2 = yt[yt.length - 1], y = (v) => top + ph - (v / top2) * ph;
  ctx.textAlign = "right";
  for (const v of yt) { const py = Math.round(y(v)) + 0.5; ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke(); ctx.fillStyle = T.muted; ctx.fillText(fmtN(v, spec.unit), L - 8, py); }
  const n = spec.bars.length, slot = pw / n, bw = Math.min(46, slot * 0.6), hits = [];
  spec.bars.forEach((b, i) => {
    const cx = L + slot * (i + 0.5); let base = 0;
    b.values.forEach((v, k) => {
      if (v.value == null) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText("n/a", cx, top + ph - 8); return; }
      if (spec.stacked && y(base) - y(base + v.value) < 1.5) { base += v.value; return; }  // skip invisible slivers
      const y0 = y(base + v.value), y1 = y(base);
      ctx.fillStyle = v.color || b.color || C[k]; roundRect(ctx, cx - bw / 2, y0, bw, Math.max(1, y1 - y0 - (spec.stacked && k ? 2 : 0)), 3); ctx.fill();
      hits.push({ x0: cx - bw / 2, x1: cx + bw / 2, y0, y1, bar: b, v });
      if (spec.stacked) base += v.value;
    });
    const every = Math.ceil(34 / slot);
    if (i % every === 0) { ctx.fillStyle = T.text; ctx.textAlign = "center"; ctx.fillText(b.label.slice(0, Math.max(3, Math.floor(slot * every / 6.5))), cx, top + ph + 14); }
    if (b.sub && slot >= 52) { ctx.fillStyle = T.muted; ctx.fillText(b.sub.slice(0, Math.floor(slot / 6.2)), cx, top + ph + 28); }
  });
  ctx.strokeStyle = T.axis; ctx.beginPath(); ctx.moveTo(L, top + ph + 0.5); ctx.lineTo(L + pw, top + ph + 0.5); ctx.stroke();
  ctx.fillStyle = T.muted; ctx.textAlign = "center";
  if (spec.xLabel) ctx.fillText(spec.xLabel, L + pw / 2, top + ph + 45);
  const yl = spec.yLabel ?? ({ tok: "Tokens", "%": "Share", m: "Deviation" }[spec.unit] || "");
  if (yl) { ctx.save(); ctx.translate(12, top + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yl, 0, 0); ctx.restore(); }
  ctx.restore();
  return { hits };
}

// ---------------------------------------------------------------- run view: panel specs
function cpSeries(cps, key) { return cps.filter((c) => c.status === "done" && c[key] != null).map((c) => [c.t, c[key]]); }
function runPanels(tl) {
  const C = pal(), cps = tl.checkpoints, pending = cps.filter((c) => c.status !== "done").map((c) => c.t);
  const tEnd = Math.max(tl.t_end || 0, ...cps.map((c) => c.t));
  const panels = [];
  panels.push({ id: "c2m", title: "Geometric deviation (C2M)", yLabel: "RMSE", height: 186, kind: "line", unit: "m", pending,
    series: [{ name: "C2M RMSE", points: cpSeries(cps, "c2m_rmse_m"), color: C[0] },
             { name: "C2M median", points: cpSeries(cps, "c2m_median_m"), color: C[0], dash: [5, 4], width: 1.5, r: 2.5 }],
    note: "All evaluated scan points incl. unmodelled context (terrain, vegetation). Exact near the model." });
  panels.push({ id: "coverage", title: "Scan coverage", yLabel: "Share of points", height: 166, kind: "line", unit: "%", pending, yMax: 0.0001,
    series: [{ name: "≤ 20 mm", points: cpSeries(cps, "within_20mm"), color: C[2] },
             { name: "≤ 50 mm", points: cpSeries(cps, "within_50mm"), color: C[0] },
             { name: "≤ 100 mm", points: cpSeries(cps, "within_100mm"), color: C[6] }] });
  panels.push({ id: "m2c", title: "Model-to-scan deviation (M2C)", yLabel: "RMSE", height: 156, kind: "line", unit: "m", pending,
    series: [{ name: "M2C RMSE", points: cpSeries(cps, "m2c_rmse_m"), color: C[1] }] });
  const ch = tl.component_changes || [];
  const countAt = (t) => { let n = 0; for (const p of tl.components) if (p.t <= t + 1e-6) n = p.count; return n; };
  panels.push({ id: "components", title: "IFC components", yLabel: "Components", height: 166, kind: "line", unit: "", zero: true,
    series: [{ name: "Components", points: tl.components.map((p) => [p.t, p.count]), step: true, color: C[5], markers: false, extendTo: tEnd }],
    marks: [...ch.filter((c) => c.created).map((c) => ({ x: c.t, y: countAt(c.t), shape: "plus", color: C[2], label: `+${c.created} created` })),
            ...ch.filter((c) => c.modified).map((c) => ({ x: c.t, y: countAt(c.t), shape: "diamond", color: C[3], label: `${c.modified} modified` })),
            ...ch.filter((c) => c.deleted).map((c) => ({ x: c.t, y: countAt(c.t), shape: "cross", color: C[7], label: `${c.deleted} deleted` }))],
    legend: [{ name: "Components", color: C[5] }, { name: "created", color: C[2], shape: "plus" }, { name: "modified", color: C[3], shape: "diamond" }, { name: "deleted", color: C[7], shape: "cross" }] });
  const lanes = tl.lanes.filter((l) => tl.events.some((e) => e.lane === l.id));
  panels.push({ id: "tools", title: "Agent activity", xLabel: "Time", height: Math.max(150, 30 * lanes.length + 20), kind: "lanes",
    lanes, events: tl.events, legend: [{ name: "failed call", color: th().critical, shape: "cross" }] });
  if (S.an && S.an.efficiency) {
    const eff = S.an.efficiency;
    panels.push({ id: "eff", title: eff.metric, yLabel: eff.unit === "tok" ? "Tokens" : "Seconds",
      height: 166, kind: "line", unit: eff.unit === "tok" ? "tok" : "",
      series: [{ name: eff.metric, points: eff.per_call, color: C[6], width: 0.0001, r: 2.2 },
               { name: `rolling mean (${eff.window})`, points: eff.rolling, color: C[6], markers: false, width: 2.2 }] });
    panels.push({ id: "tavail", title: "Self-developed tools", yLabel: "Tools", height: 140, kind: "line", unit: "", zero: true,
      series: [{ name: "explicit tools (create_plugin / define_tool)", points: [[0, 0], ...eff.tools_available], step: true, markers: false, color: C[4], extendTo: tEnd },
               { name: "ad-hoc programs (run_experiment)", points: [[0, 0], ...eff.adhoc_programs], step: true, markers: false, color: C[1], dash: [5, 4], width: 1.5, extendTo: tEnd }] });
  }
  const tk = tl.tokens;
  panels.push({ id: "tokens", title: "Token consumption", yLabel: "Tokens", height: 166, kind: "line", unit: "tok",
    message: tk.available ? null : `Token usage ${tk.source}.`,
    series: tk.available ? [{ name: "Total", points: tk.points.map((p) => [p.t, p.total]), color: C[0], markers: false, width: 2.4, step: true },
                            { name: "Input (uncached)", points: tk.points.map((p) => [p.t, p.input]), color: C[1], markers: false, width: 1.5, step: true },
                            { name: "Cached input", points: tk.points.map((p) => [p.t, p.cached]), color: C[2], markers: false, width: 1.5, step: true },
                            { name: "Output", points: tk.points.map((p) => [p.t, p.output]), color: C[6], markers: false, width: 1.5, step: true }] : [] });
  return panels.map((p) => ({ ...p, xKind: "time" }));
}

// ---------------------------------------------------------------- canvas management
function setupCanvas(canvas, h) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); canvas.style.height = h + "px";
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
function legendHtml(spec) {
  const items = spec.legend || (spec.series || []).filter((s) => s.points && s.points.length).map((s) => ({ name: s.name, color: s.color, dash: s.dash }));
  return items.map((i) => `<span><i class="${i.shape ? "sq" : ""}" style="background:${i.color}${i.dash ? ";opacity:.6" : ""}"></i>${esc(i.name)}</span>`).join("");
}

function renderRunPanels() {
  const tl = S.tl; if (!tl) return;
  const all = runPanels(tl), host = $("#panels");
  const visible = all.filter((p) => S.panelsOn[p.id] !== false);
  host.innerHTML = visible.map((p) => `<div class="panel" data-id="${p.id}"><div class="panel-head"><h3>${esc(p.title)}</h3><div class="legend">${legendHtml(p)}</div>
    <button class="export" data-export="${p.id}" title="Download this chart as PNG">⤓ PNG</button></div>
    <canvas></canvas>${p.note ? `<div class="note">${esc(p.note)}</div>` : ""}</div>`).join("");
  S.charts = visible.map((p, i) => ({ spec: p, el: host.children[i].querySelector("canvas"), last: i === visible.length - 1 }));
  for (const c of S.charts) bindTimeline(c);
  host.querySelectorAll("[data-export]").forEach((b) => b.onclick = () => exportPanels(S.charts.filter((c) => c.spec.id === b.dataset.export).map((c) => c.spec), b.dataset.export));
  $("#panel-toggles").innerHTML = all.map((p) => `<label><input type="checkbox" data-toggle="${p.id}" ${S.panelsOn[p.id] !== false ? "checked" : ""}>${esc(shortName(p.id))}</label>`).join("");
  $("#panel-toggles").querySelectorAll("input").forEach((i) => i.onchange = () => { S.panelsOn[i.dataset.toggle] = i.checked; renderRunPanels(); });
  drawRunPanels();
}
const shortName = (id) => ({ c2m: "C2M", coverage: "Coverage", m2c: "M2C", components: "Components", tools: "Tool timeline", tokens: "Tokens", eff: "Efficiency", tavail: "Tools available" }[id] || id);

function drawRunPanels() {
  for (const c of S.charts) {
    const { ctx, w, h } = setupCanvas(c.el, c.spec.height);
    c.geom = drawChart(ctx, w, h, c.spec, { theme: S.theme, X: S.X, hoverT: S.hoverT, xLabels: true, drag: S.drag && S.drag.chart === c ? S.drag : null,
      selected: S.selected && S.selected.kind === "event" ? S.selected.id : null });
  }
  $("#range-label").textContent = `${fmtT(S.X.min)} – ${fmtT(S.X.max)}`;
}

function fitX() {
  const tl = S.tl; if (!tl) return;
  const end = Math.max(1, tl.t_end || 0, ...tl.checkpoints.map((c) => c.t), ...tl.events.map((e) => e.t1));
  S.X = { min: 0, max: end * 1.02 };
}

function bindTimeline(c) {
  const el = c.el;
  const tAt = (e) => { const r = el.getBoundingClientRect(), g = c.geom; return S.X.min + ((e.clientX - r.left - g.L) / g.pw) * (S.X.max - S.X.min); };
  el.onmousemove = (e) => {
    const r = el.getBoundingClientRect();
    if (S.drag && S.drag.chart === c) { S.drag.b = e.clientX - r.left; drawRunPanels(); return; }
    S.hoverT = tAt(e); drawRunPanels(); showTip(e, c, r);
  };
  el.onmouseleave = () => { S.hoverT = null; drawRunPanels(); hideTip(); };
  el.onmousedown = (e) => { const r = el.getBoundingClientRect(); S.drag = { chart: c, a: e.clientX - r.left, b: e.clientX - r.left }; };
  el.onmouseup = (e) => {
    const d = S.drag; S.drag = null;
    if (d && Math.abs(d.b - d.a) > 6) {
      const g = c.geom, t = (px) => S.X.min + ((px - g.L) / g.pw) * (S.X.max - S.X.min);
      S.X = { min: Math.max(0, t(Math.min(d.a, d.b))), max: t(Math.max(d.a, d.b)) }; S.follow = false; $("#follow").checked = false; drawRunPanels(); return;
    }
    const hit = hitTest(e, c);
    if (hit) { S.selected = hit; renderInspector(); drawRunPanels(); }
  };
  el.ondblclick = () => { fitX(); drawRunPanels(); };
}

function hitTest(e, c) {
  const r = c.el.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, g = c.geom, spec = c.spec;
  if (spec.kind === "lanes") {
    const rh = g.ph / spec.lanes.length, li = Math.floor((my - g.top) / rh), lane = spec.lanes[li];
    if (!lane) return null;
    let best = null, bd = 6;
    for (const ev of spec.events) if (ev.lane === lane.id) {
      const a = g.x(ev.t0), b = Math.max(g.x(ev.t1), a + 2.5), d = mx < a ? a - mx : mx > b ? mx - b : 0;
      if (d < bd) { bd = d; best = ev; }
    }
    return best ? { kind: "event", id: best.id, ev: best } : null;
  }
  if (spec.kind === "line" && ["c2m", "coverage", "m2c"].includes(spec.id)) {
    const t = S.X.min + ((mx - g.L) / g.pw) * (S.X.max - S.X.min);
    const cps = S.tl.checkpoints; if (!cps.length) return null;
    const cp = cps.reduce((a, b) => Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a);
    return Math.abs(g.x(cp.t) - mx) < 12 ? { kind: "checkpoint", id: cp.revision, cp } : null;
  }
  return null;
}

function showTip(e, c, r) {
  const spec = c.spec, tip = $("#tooltip"), T = th(); let html = "";
  if (spec.kind === "lanes") {
    const h = hitTest(e, c);
    if (h) { const ev = h.ev;
      html = `<b>${esc(ev.op)}</b> <span class="k">· ${esc(laneLabel(ev.lane))}</span><br><span class="k">t</span> ${fmtT(ev.t0)} · <span class="k">duration</span> ${(ev.t1 - ev.t0).toFixed(1)} s · ${ev.status === "ok" ? "ok" : `<span style="color:${T.critical}">✕ ${esc(ev.status)}</span>`}` +
        (ev.rationale ? `<br>${esc(ev.rationale.slice(0, 220))}` : "") + (ev.components && ev.components.length ? `<br><span class="k">components</span> ${ev.components.length}` : ""); }
  } else if (spec.kind === "line" && !spec.message) {
    const t = S.hoverT, rows = [];
    spec.series.forEach((s) => {
      const pts = s.points.filter((p) => p[1] != null); if (!pts.length) return;
      let p = null;
      if (s.step) { for (const q of pts) if (q[0] <= t) p = q; } else p = pts.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a);
      if (p) rows.push(`<i style="background:${s.color}"></i>${esc(s.name)} <b>${fmtN(p[1], spec.unit)}</b> <span class="k">@ ${fmtT(p[0])}</span>`);
    });
    for (const mk of spec.marks || []) if (Math.abs(c.geom.x(mk.x) - (e.clientX - r.left)) < 6) rows.push(`<span class="k">${fmtT(mk.x)}</span> ${esc(mk.label)}`);
    html = `<span class="k">${fmtT(t)}</span><br>` + rows.join("<br>");
  }
  if (!html) return hideTip();
  tip.innerHTML = html; tip.hidden = false;
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10), y = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 10);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { $("#tooltip").hidden = true; }
const laneLabel = (id) => (S.tl.lanes.find((l) => l.id === id) || {}).label || id;

// ---------------------------------------------------------------- KPIs and inspector
function kpi(label, value, delta, better) {
  let d = "";
  if (delta != null && isFinite(delta) && Math.abs(delta) > 1e-12) {
    const good = better === "lower" ? delta < 0 : delta > 0;
    d = `<em class="${good ? "good" : "bad"}">${delta > 0 ? "▲" : "▼"}</em>`;
  }
  return `<div class="kpi"><b>${value}${d}</b><span>${esc(label)}</span></div>`;
}
function renderKpis() {
  const tl = S.tl, done = tl.checkpoints.filter((c) => c.status === "done" && !c.error), last = done[done.length - 1], prev = done[done.length - 2];
  const dl = (k) => last && prev && last[k] != null && prev[k] != null ? last[k] - prev[k] : null;
  const tools = tl.events.filter((e) => ["tool_execution", "tool_development"].includes(e.lane));
  const tk = tl.tokens.available && tl.tokens.points.length ? tl.tokens.points[tl.tokens.points.length - 1].total : null;
  const claudeUsage = (tl.run.harness_attempts || [])
    .filter((attempt) => attempt.harness === "claude-code" && Number.isFinite(attempt.cli_usage?.output_tokens))
    .map((attempt) => attempt.cli_usage);
  const claudeTotal = claudeUsage.reduce((sum, usage) => sum + (usage.input_tokens || 0)
    + (usage.cache_read_input_tokens || 0) + (usage.cache_creation_input_tokens || 0) + usage.output_tokens, 0);
  $("#kpis").innerHTML = [
    kpi("C2M RMSE (latest)", fmtN(last?.c2m_rmse_m, "m"), dl("c2m_rmse_m"), "lower"),
    kpi("Scan points ≤ 50 mm", fmtN(last?.within_50mm, "%"), dl("within_50mm"), "higher"),
    kpi("M2C RMSE", fmtN(last?.m2c_rmse_m, "m"), dl("m2c_rmse_m"), "lower"),
    kpi("IFC components", tl.components.length ? tl.components[tl.components.length - 1].count : 0),
    kpi("Tool runs / failed", `${tools.length} / ${tools.filter((e) => e.status !== "ok").length}`),
    kpi("Views requested", tl.views.length),
    kpi(claudeUsage.length ? "Tokens from events" : "Tokens", tk == null ? "n/a" : fmtN(tk, "tok")),
    ...(claudeUsage.length ? [kpi("Tokens from Claude CLI summary", fmtN(claudeTotal, "tok"))] : []),
    kpi("Runtime", fmtT(tl.run.duration_s)),
    kpi("Checkpoints evaluated", `${tl.checkpoints.filter((c) => c.status === "done").length} / ${tl.checkpoints.length}`),
  ].join("");
}
function renderInspector() {
  const box = $("#inspector"), sel = S.selected;
  if (!sel) { box.hidden = true; return; }
  box.hidden = false;
  if (sel.kind === "event") {
    const ev = sel.ev, img = ev.op === "request_view" ? (S.tl.views.find((v) => Math.abs(v.t - ev.t1) < 0.01) || {}).file : null;
    box.innerHTML = `<div><h3>${esc(ev.op)} · ${esc(laneLabel(ev.lane))}</h3><dl>
      <dt>Start / duration</dt><dd>${fmtT(ev.t0)} · ${(ev.t1 - ev.t0).toFixed(2)} s</dd><dt>Status</dt><dd>${esc(ev.status)} ${ev.error ? "– " + esc(ev.error) : ""}</dd>
      <dt>Agent rationale</dt><dd>${esc(ev.rationale || "–")}</dd><dt>Components</dt><dd>${esc((ev.components || []).join(", ") || "–")}</dd>
      <dt>Changes</dt><dd>${ev.changes ? esc(JSON.stringify(ev.changes)) : "–"}</dd><dt>Inputs</dt><dd><pre>${esc(ev.inputs)}</pre></dd><dt>Outputs</dt><dd><pre>${esc(ev.outputs)}</pre></dd></dl></div>
      <div>${img ? `<img src="api/runs/${encodeURIComponent(S.tl.run.run_id)}/views/${encodeURIComponent(img)}" alt="view">` : ""}</div>`;
  } else {
    const cp = sel.cp, worst = (cp.per_component || []).filter((p) => p.m2c_rmse_m != null).sort((a, b) => b.m2c_rmse_m - a.m2c_rmse_m).slice(0, 8);
    box.innerHTML = `<div><h3>Checkpoint · model revision ${cp.revision} · ${fmtT(cp.t)}</h3><dl>
      <dt>Components</dt><dd>${cp.components}</dd><dt>C2M RMSE / median / P95</dt><dd>${fmtN(cp.c2m_rmse_m, "m")} / ${fmtN(cp.c2m_median_m, "m")} / ${fmtN(cp.c2m_p95_m, "m")}</dd>
      <dt>Within 20 / 50 / 100 mm</dt><dd>${fmtN(cp.within_20mm, "%")} / ${fmtN(cp.within_50mm, "%")} / ${fmtN(cp.within_100mm, "%")}</dd>
      <dt>Filtered RMSE ≤ 100 mm</dt><dd>${fmtN(cp.filtered_rmse_100mm_m, "m")} (retained ${cp.retained_100mm_pct == null ? "n/a" : cp.retained_100mm_pct.toFixed(1) + " %"})</dd>
      <dt>M2C RMSE / supported</dt><dd>${fmtN(cp.m2c_rmse_m, "m")} / ${fmtN(cp.supported_share, "%")}</dd>
      ${cp.error ? `<dt>Error</dt><dd>${esc(cp.error)}</dd>` : ""}</dl></div>
      <div><h3>Largest model → scan deviation</h3><table><tr><th>Component</th><th>Class</th><th>M2C RMSE</th><th>Supported</th></tr>
      ${worst.map((p) => `<tr><td>${esc(p.name)}</td><td>${esc(p.class)}</td><td>${fmtN(p.m2c_rmse_m, "m")}</td><td>${fmtN(p.supported_share, "%")}</td></tr>`).join("")}</table></div>`;
  }
}

// ---------------------------------------------------------------- PNG export (publication: light theme, 2x)
function exportPanels(specs, name, opts = {}) { download(panelsCanvas(specs, opts), name); }
function download(cv, name) {
  cv.toBlob((blob) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `${fileStem()}_${name}.png`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }, "image/png");
}
function panelsCanvas(specs, opts = {}) {
  const theme = opts.theme || "light", scale = 3, W = 920, head = 54, titleH = 26, T = th(theme);
  const heights = specs.map((s) => s.height + titleH + 24);
  const H = head + heights.reduce((a, b) => a + b, 0) + 10;
  const cv = document.createElement("canvas"); cv.width = W * scale; cv.height = H * scale;
  const ctx = cv.getContext("2d"); ctx.scale(scale, scale);
  ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = T.strong; ctx.font = "600 16px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "top";
  ctx.fillText(opts.title || runTitle(), 16, 14);
  ctx.fillStyle = T.muted; ctx.font = "11px Inter, Segoe UI, sans-serif";
  ctx.fillText(opts.subtitle || `Independent evaluation (evaluator live-1.0), exported ${new Date().toISOString().slice(0, 16)}`, 16, 35);
  let y = head;
  specs.forEach((s, i) => {
    ctx.save(); ctx.translate(0, y);
    ctx.fillStyle = T.strong; ctx.font = "600 12.5px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    ctx.fillText(s.title, 16, titleH / 2);
    let lx = 16 + ctx.measureText(s.title).width + 18; ctx.font = "11px Inter, Segoe UI, sans-serif";
    const items = s.legend || (s.series || []).filter((q) => q.points && q.points.length).map((q) => ({ name: q.name, color: q.color }));
    for (const it of items) { ctx.fillStyle = it.color; ctx.fillRect(lx, titleH / 2 - 2, 12, 4); ctx.fillStyle = T.muted; ctx.fillText(it.name, lx + 16, titleH / 2); lx += 30 + ctx.measureText(it.name).width; }
    ctx.translate(0, titleH);
    const spec = theme === S.theme ? s : recolor(s, theme);
    drawChart(ctx, W, s.height + 24, spec, { theme, X: opts.X || S.X, xLabels: true });
    ctx.restore(); y += heights[i];
  });
  return cv;
}
function recolor(spec, theme) {  // same slot order, the theme's own steps
  const from = pal(S.theme), to = pal(theme), map = (c) => { const i = from.indexOf(c); return i >= 0 ? to[i] : c; };
  return { ...spec, series: (spec.series || []).map((s) => ({ ...s, color: map(s.color) })), marks: (spec.marks || []).map((m) => ({ ...m, color: map(m.color) })),
           legend: spec.legend && spec.legend.map((l) => ({ ...l, color: map(l.color) })) };
}
const runTitle = () => S.tl ? `${S.tl.run.dataset} · ${S.tl.run.configuration} · run ${S.tl.run.run_id.slice(0, 16)}` : "";
const fileStem = () => (S.view && S.view.type === "dataset" ? (S.view.name === "__all__" ? "all_runs" : `dataset_${S.view.name}`) : `run_${S.tl.run.run_id.slice(0, 16)}`).replace(/[^\w.-]/g, "_");

// ---------------------------------------------------------------- dataset view
function dsColor(i, theme) { const r = S.ds && S.ds.runs[i]; return r ? modelColor(modelKey(r.run), theme) : th(theme).other; }
function dsLabel(r, runs, all) {   // "Claude Opus 5.5" (one bridge) or "B12 · Claude" (all bridges); "#2" when a model ran twice
  const same = runs.filter((x) => modelKey(x.run) === modelKey(r.run) && x.run.dataset === r.run.dataset), dup = same.length > 1 ? ` #${same.indexOf(r) + 1}` : "";
  return all ? `${bridgeName(r.run.dataset).replace("Bridge ", "B")} · ${modelName(r.run).split(" ")[0]}${dup}` : `${modelName(r.run)}${dup}`;
}
function datasetCharts(ds) {
  const pct = S.dsAxis === "pct", runs = ds.runs, all = new Set(runs.map((r) => r.run.dataset)).size > 1;
  const xv = (r, t) => pct ? (100 * t / Math.max(1, r.run.duration_s || 1)) : t;
  const models = [...new Set(runs.map((r) => modelKey(r.run)))].sort();
  const legend = models.map((m) => ({ name: modelName(runs.find((r) => modelKey(r.run) === m).run), color: modelColor(m) }));
  const legendHtml = legend.map((l) => `<span><i class="sq" style="background:${l.color}"></i>${esc(l.name)}</span>`).join("");
  const w = all ? 1.2 : 1.8;
  const series = (key) => runs.map((r, i) => ({ name: dsLabel(r, runs, all), color: dsColor(i), points: r.checkpoints.filter((c) => c.status === "done" && c[key] != null).map((c) => [xv(r, c.t), c[key]]), r: 2.6, markers: false, width: w }));
  const maxX = pct ? 100 : Math.max(1, ...runs.map((r) => r.run.duration_s || 0));
  const line = (id, title, unit, s, extra = {}) => ({ id, title, unit, kind: "line", height: 230, series: s, legend, xKind: pct ? "pct" : "time", left: 80, X: { min: 0, max: maxX * 1.02 }, ...extra });
  const tokenSeries = runs.map((r, i) => ({ name: dsLabel(r, runs, all), color: dsColor(i), step: true, markers: false, width: w, points: r.tokens.available ? r.tokens.points.map((p) => [xv(r, p.t), p.total]) : [] }));
  const anyTokens = tokenSeries.some((s) => s.points.length);
  const final = (r, key) => { const d = r.checkpoints.filter((c) => c.status === "done" && c[key] != null); return d.length ? d[d.length - 1][key] : null; };
  const bridges = [...new Set(runs.map((r) => r.run.dataset))].sort();
  const fmt = (v, unit) => (unit === "min" ? (v == null ? "n/a" : v.toFixed(0) + " min") : fmtN(v, unit));
  // grouped bars: one group per bridge, one bar per run, coloured by model (models in fixed order)
  const gb = (id, title, unit, fn, yLabel) => ({ id, title, unit: unit === "min" ? "" : unit, kind: "gbars", height: 230, yLabel, legendHtml,
    groups: bridges.map((b) => ({ label: bridgeName(b).replace("Bridge ", "B"), values: runs.filter((r) => r.run.dataset === b)
      .map((r) => { const v = fn(r); return { value: v, color: modelColor(modelKey(r.run)),
        tip: `<b>${esc(bridgeName(b))}</b> · ${esc(modelName(r.run))}<br>${esc(title)}: <b>${fmt(v, unit)}</b><br><span class="k">${esc(r.run.run_id.slice(0, 14))} · ${esc(r.run.status)}</span>` }; }) })) });
  return [
    line("ds_c2m", "C2M RMSE (whole scan, live evaluation)", "m", series("c2m_rmse_m")),
    line("ds_cov", "Scan coverage ≤ 50 mm", "%", series("within_50mm")),
    line("ds_comp", "IFC components", "", runs.map((r, i) => ({ name: dsLabel(r, runs, all), color: dsColor(i), step: true, markers: false, width: w, extendTo: xv(r, r.run.duration_s || 0), points: r.components.map((p) => [xv(r, p.t), p.count]) }))),
    line("ds_tok", "Cumulative tokens", "tok", tokenSeries, anyTokens ? {} : { message: "Token usage not recorded for these runs (historical or untracked)." }),
    gb("ds_final", "Final C2M RMSE (whole scan)", "m", (r) => final(r, "c2m_rmse_m"), "RMSE"),
    gb("ds_final_cov", "Final scan coverage ≤ 50 mm", "%", (r) => final(r, "within_50mm"), "Share of points"),
    gb("ds_runtime", "Runtime", "min", (r) => (r.run.duration_s != null ? r.run.duration_s / 60 : null), "Minutes"),
    gb("ds_tools", "Tool runs", "", (r) => r.tool_runs, "Tool runs"),
  ];
}

function renderDataset() {
  const ds = S.ds; if (!ds) return;
  $("#ds-title").textContent = ds.dataset;
  ds.runs.sort((a, b) => a.run.dataset.localeCompare(b.run.dataset) || modelKey(a.run).localeCompare(modelKey(b.run)) || (a.run.t0 || 0) - (b.run.t0 || 0));
  const runs = ds.runs, done = runs.reduce((s, r) => s + r.checkpoints.filter((c) => c.status === "done").length, 0), all = runs.reduce((s, r) => s + r.checkpoints.length, 0);
  const ms = [...new Set(runs.map((r) => modelKey(r.run)))].sort();
  $("#ds-meta").innerHTML = `${runs.length} runs · ${new Set(runs.map((r) => r.run.dataset)).size} bridge(s) · checkpoints evaluated ${done}/${all} · ` +
    ms.map((m) => `<span class="chip"><i class="sq" style="background:${modelColor(m)}"></i> ${esc(modelName(runs.find((r) => modelKey(r.run) === m).run))}</span>`).join("");
  const finals = runs.map((r) => { const d = r.checkpoints.filter((c) => c.status === "done" && c.c2m_rmse_m != null); return d.length ? d[d.length - 1] : null; }).filter(Boolean);
  const med = (a) => { a = a.filter((v) => v != null).sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : null; };
  $("#ds-kpis").innerHTML = [kpi("Runs", runs.length), kpi("Live runs", runs.filter((r) => r.run.live).length),
    kpi("Median final C2M RMSE", fmtN(med(finals.map((f) => f.c2m_rmse_m)), "m")), kpi("Median coverage ≤ 50 mm", fmtN(med(finals.map((f) => f.within_50mm)), "%")),
    kpi("Median components", med(runs.map((r) => r.components.length ? r.components[r.components.length - 1].count : 0)) ?? "n/a"),
    kpi("Median runtime", fmtT(med(runs.map((r) => r.run.duration_s))))].join("");
  const charts = datasetCharts(ds), grid = $("#ds-grid");
  grid.innerHTML = charts.map((c) => `<div class="card" data-id="${c.id}"><div class="card-head"><h3>${esc(c.title)}</h3><button class="export" data-export="${c.id}">⤓ PNG</button></div>
    <div class="legend" style="padding:6px 12px 0">${c.kind === "line" ? legendHtml(c) : c.legendHtml || ""}</div><canvas></canvas></div>`).join("");
  S.dsCharts = charts.map((c, i) => ({ spec: c, el: grid.children[i].querySelector("canvas") }));
  drawDataset();
  grid.querySelectorAll("[data-export]").forEach((b) => b.onclick = () => exportDatasetChart(S.dsCharts.find((c) => c.spec.id === b.dataset.export).spec));
  for (const c of S.dsCharts) bindDatasetChart(c);
  $("#ds-table").innerHTML = `<table><tr><th>#</th><th>Bridge</th><th>Model</th><th>Run</th><th>Status</th><th>Runtime</th><th>Components</th><th>Final C2M RMSE</th><th>≤ 50 mm</th><th>Tool runs (failed)</th><th>Evaluated</th></tr>` +
    runs.map((r, i) => { const f = finals.find((x) => r.checkpoints.includes(x)); return `<tr class="click" data-run="${esc(r.run.run_id)}"><td><i class="dot" style="background:${dsColor(i)}"></i> ${i + 1}</td><td>${esc(bridgeName(r.run.dataset))}</td><td>${esc(modelName(r.run))}</td><td>${esc(r.run.run_id.slice(0, 14))}</td>
      <td>${r.run.live ? '<span class="chip live">live</span>' : esc(r.run.status)}</td><td>${fmtT(r.run.duration_s)}</td><td>${r.components.length ? r.components[r.components.length - 1].count : 0}</td>
      <td>${fmtN(f?.c2m_rmse_m, "m")}</td><td>${fmtN(f?.within_50mm, "%")}</td><td>${r.tool_runs} (${r.tool_failures})</td><td>${r.checkpoints.filter((c) => c.status === "done").length}/${r.checkpoints.length}</td></tr>`; }).join("") + "</table>";
  $("#ds-table").querySelectorAll("tr[data-run]").forEach((tr) => tr.onclick = () => select({ type: "run", id: tr.dataset.run }));
}
function drawDataset() {
  for (const c of S.dsCharts || []) {
    const { ctx, w, h } = setupCanvas(c.el, c.spec.height);
    c.geom = c.spec.kind !== "line" ? drawAny(ctx, w, h, c.spec, { theme: S.theme }) :
      drawChart(ctx, w, h, c.spec, { theme: S.theme, X: c.spec.X, xLabels: true, hoverT: c.hoverT });
  }
}
function bindDatasetChart(c) {
  c.el.onmousemove = (e) => {
    const r = c.el.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, tip = $("#tooltip");
    let html = "";
    if (c.spec.kind !== "line") {
      const hit = (c.geom?.hits || []).find((h) => mx >= h.x0 - 4 && mx <= h.x1 + 4 && my >= h.y0 - 4 && my <= h.y1 + 4);
      if (hit) html = hit.tip || `<b>${esc(hit.bar.full || hit.bar.label)}</b><br>${esc(c.spec.title)}: <b>${fmtN(hit.v.value, c.spec.unit)}</b>`;
    } else if (c.geom && !c.spec.message) {
      const X = c.spec.X, t = X.min + ((mx - c.geom.L) / c.geom.pw) * (X.max - X.min); c.hoverT = t; drawDataset();
      html = `<span class="k">${c.spec.xKind === "pct" ? t.toFixed(0) + " %" : fmtT(t)}</span><br>` + c.spec.series.map((s) => {
        let p = null; for (const q of s.points) if (q[0] <= t) p = q; return p ? `<i style="background:${s.color}"></i>${esc(s.name)} <b>${fmtN(p[1], c.spec.unit)}</b>` : ""; }).filter(Boolean).join("<br>");
    }
    if (!html) return hideTip();
    tip.innerHTML = html; tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 10) + "px";
  };
  c.el.onmouseleave = () => { c.hoverT = null; drawDataset(); hideTip(); };
}
function exportDatasetChart(spec, theme = "light") { download(datasetCanvas(spec.kind === "line" ? spec : lightSpec(() => datasetCharts(S.ds), spec.id), theme), spec.id); }
function datasetCanvas(spec, theme = "light") {
  const scale = 3, W = 880, H = spec.height + 110, T = th(theme);
  const cv = document.createElement("canvas"); cv.width = W * scale; cv.height = H * scale;
  const ctx = cv.getContext("2d"); ctx.scale(scale, scale); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = T.strong; ctx.font = "600 15px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "top"; ctx.fillText(spec.title, 16, 12);
  ctx.font = "11px Inter, Segoe UI, sans-serif"; let lx = 16;
  const recol = recolor(spec, theme);
  const legendItems = spec.legend ? recolor({ series: spec.legend.map((l) => ({ ...l, points: [1] })) }, theme).series : recol.series.filter((q) => q.points.length);
  if (spec.kind === "line") for (const s of legendItems) { ctx.fillStyle = s.color; ctx.fillRect(lx, 38, 12, 4); ctx.fillStyle = T.muted; ctx.fillText(s.name, lx + 16, 34); lx += 34 + ctx.measureText(s.name).width; if (lx > W - 160) { lx = 16; } }
  ctx.translate(0, 56);
  if (spec.kind === "gbars") drawAny(ctx, W, spec.height + 40, spec, { theme });
  else if (spec.kind === "bars") drawBars(ctx, W, spec.height + 40, { ...spec, bars: spec.bars.map((b, i) => ({ ...b, color: dsColor(i, theme), values: b.values.map((v) => ({ ...v, color: v.color === th().critical ? T.critical : v.color && dsColor(i, theme) })) })) }, { theme });
  else drawChart(ctx, W, spec.height + 40, recol, { theme, X: spec.X, xLabels: true });
  return cv;
}

// ---------------------------------------------------------------- navigation, data loading, live updates
async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status); return r.json(); }
function statusDot(r) { return r.live ? "live" : r.status === "completed" ? "" : r.status === "partial" ? "busy" : ""; }
function renderList() {
  if (!S.open) S.open = loadOpen();
  const q = S.filter.toLowerCase(), host = $("#run-list"), V = S.view || {};
  const on = (cond) => (cond ? "on" : "");
  const entry = (attrs, ico, label, sub, active) => `<button class="overview-entry ${on(active)}" ${attrs}><span class="ico">${ico}</span><span>${label}</span>${sub ? `<span class="sub2">${sub}</span>` : ""}</button>`;
  const all = S.datasets.flatMap((d) => d.runs);
  // model filter chips (one colour per model, used everywhere)
  $("#model-filter").innerHTML = S.models.length > 1 ? [`<button class="${on(!S.modelFilter)}" data-mf="">All models</button>`,
    ...S.models.filter((m) => all.some((x) => modelKey(x) === m)).map((m) => { const r = all.find((x) => modelKey(x) === m);
      return `<button class="${on(S.modelFilter === m)}" data-mf="${esc(m)}" title="${esc(modelName(r))}"><i style="background:${modelColor(m)}"></i>${esc(modelName(r).split(" ")[0])}</button>`; })].join("") : "";
  $("#model-filter").querySelectorAll("[data-mf]").forEach((b) => b.onclick = () => { S.modelFilter = b.dataset.mf || null; renderList(); });
  const keep = (r, d) => (!S.modelFilter || modelKey(r) === S.modelFilter) && (!q || [d.dataset, r.run_id, r.configuration, r.status, modelName(r), r.harness].join(" ").toLowerCase().includes(q));
  const study = S.datasets.filter((d) => d.runs.some((r) => r.role === "study"));
  const other = S.datasets.filter((d) => !study.includes(d));
  const isActive = (r) => V.type === "run" && (V.id === r.run_id || (r.parts || []).includes(V.id));
  const runItem = (r, d) => {
    const same = d.runs.filter((x) => modelKey(x) === modelKey(r)), dup = same.length > 1 ? ` #${same.indexOf(r) + 1}` : "";
    return `<button class="run-item sm ${on(isActive(r))}" data-run="${esc(r.run_id)}" title="${esc(r.run_id)}">
      <i class="mbar" style="background:${modelColor(modelKey(r))}"></i><div><div class="name">${esc(modelName(r))}${dup}${r.live ? ' <i class="dot live"></i>' : ""}</div>
      <div class="sub">${esc(r.live ? "live" : r.status)} · ${fmtT(r.duration_s)}${(r.parts || []).length > 1 ? ` · ${r.parts.length} parts` : ""}</div>
      ${r.checkpoints && r.evaluated < r.checkpoints ? `<div class="progress"><i style="width:${100 * r.evaluated / r.checkpoints}%"></i></div>` : ""}</div>
      <div class="val">${r.latest && r.latest.within_50mm != null ? fmtN(r.latest.within_50mm, "%") : ""}<br>${r.components} cmp</div></button>`;
  };
  const group = (d) => {
    const runs = d.runs.filter((r) => keep(r, d)).sort((a, b) => modelKey(a).localeCompare(modelKey(b)) || (a.t0 || 0) - (b.t0 || 0));
    if (!runs.length) return "";
    const open = S.open.has(d.dataset) || runs.some(isActive) || !!q;
    return `<button class="bridge-head ${open ? "open" : ""} ${on(V.type === "dataset" && V.name === d.dataset)}" data-ds="${esc(d.dataset)}" title="${esc(d.dataset)}">
        <span class="caret" data-toggle="1">▶</span><span>${esc(bridgeName(d.dataset))}</span>
        <span class="mdots">${runs.map((r) => `<i style="background:${modelColor(modelKey(r))}"></i>`).join("")}</span><span class="n">${runs.length}</span></button>` +
      (open ? `<div class="bridge-runs">${runs.map((r) => runItem(r, d)).join("")}</div>` : "");
  };
  host.innerHTML = `<div class="nav-sec">Results</div>` +
    entry('data-results="rq1"', "◆", "RQ1 · Geometric accuracy", "", V.type === "results" && V.name === "rq1") +
    entry('data-results="rq2"', "◆", "RQ2 · Tool analysis", "", V.type === "results" && V.name === "rq2") +
    entry('data-results="text"', "✎", "Text building blocks", "", V.type === "results" && V.name === "text") +
    `<div class="nav-sec">Explore</div>` +
    entry('data-kv="1"', "◈", "Learning &amp; knowledge graph", "", V.type === "knowledge") +
    entry('data-kga="1"', "◇", "Knowledge graph clusters", "", V.type === "kga") +
    entry('data-ds="__all__"', "▦", "All bridges overview", `${all.length} runs`, V.type === "dataset" && V.name === "__all__") +
    (study.length ? `<div class="nav-sec">Bridges (study)<span class="n">${study.length}</span></div>` + study.map(group).join("") : "") +
    (other.length ? `<div class="nav-sec">Other runs<span class="n">${other.reduce((n, d) => n + d.runs.length, 0)}</span></div>` + other.map(group).join("") : "") +
    (S.datasets.length ? "" : `<p class="sub">No runs found.</p>`);
  host.querySelectorAll("[data-run]").forEach((b) => b.onclick = () => select({ type: "run", id: b.dataset.run }));
  host.querySelectorAll("[data-ds]").forEach((b) => b.onclick = (e) => {
    const name = b.dataset.ds;
    if (name !== "__all__" && (e.target.dataset.toggle || (V.type === "dataset" && V.name === name))) {   // caret or second click: open/close
      if (S.open.has(name)) S.open.delete(name); else S.open.add(name);
      saveOpen(); renderList(); return;
    }
    if (name !== "__all__") { S.open.add(name); saveOpen(); }
    select({ type: "dataset", name });
  });
  host.querySelectorAll("[data-results]").forEach((b) => b.onclick = () => select({ type: "results", name: b.dataset.results }));
  host.querySelector("[data-kv]").onclick = () => select({ type: "knowledge" });
  host.querySelector("[data-kga]").onclick = () => select({ type: "kga" });
}

async function select(view, keepX = false) {
  S.view = view; S.selected = null;
  const u = new URL(location); ["run", "dataset", "knowledge", "kga", "results"].forEach((k) => u.searchParams.delete(k));
  u.searchParams.set(view.type, view.type === "run" ? view.id : ["dataset", "results"].includes(view.type) ? view.name : "1"); history.replaceState(null, "", u);
  $("#empty").hidden = true; $("#run-view").hidden = view.type !== "run"; $("#dataset-view").hidden = view.type !== "dataset"; $("#knowledge-view").hidden = view.type !== "knowledge";
  $("#kga-view").hidden = view.type !== "kga"; $("#results-view").hidden = view.type !== "results";
  renderList();
  if (view.type === "results") { await showResults(view.name); return; }
  if (view.type === "knowledge") { await showKnowledge(keepX); return; }
  if (view.type === "kga") { await showKga(); return; }
  if (view.type === "run") {
    [S.tl, S.an] = await Promise.all([getJSON(`api/runs/${encodeURIComponent(view.id)}`), getJSON(`api/runs/${encodeURIComponent(view.id)}/analysis`).catch(() => null)]);
    const r = S.tl.run;
    $("#crumbs").innerHTML = `Runs / ${esc(r.dataset)} / <b>${esc(r.run_id.slice(0, 22))}</b>`;
    $("#run-eyebrow").textContent = `${r.dataset.toUpperCase()} · ${r.configuration}`;
    $("#run-title").textContent = r.historical ? `Historical run ${r.run_id.replace("hist-", "")}` : `Run ${r.run_id.slice(0, 16)}`;
    $("#run-meta").innerHTML = `<span class="chip ${r.live ? "live" : ""}">${esc(r.status)}</span><span class="chip">${esc(r.harness || "harness n/a")}</span>
      ${r.model ? `<span class="chip" title="${esc(r.model_source)}">${esc(r.model)}</span>` : ""}
      <span class="chip">${r.historical ? "imported from journal" : "tracked"}</span> started ${r.t0 ? new Date(r.t0 * 1000).toLocaleString() : "n/a"}` +
      ((r.parts || []).length > 1 ? `<span class="parts">resumed run · ${r.parts.map((p, i) => `<button class="chip part ${p === r.run_id ? "on" : ""}" data-part="${esc(p)}">part ${i + 1}</button>`).join("")}</span>` : "");
    $("#run-meta").querySelectorAll("[data-part]").forEach((b) => b.onclick = () => select({ type: "run", id: b.dataset.part }));
    if (!keepX || S.follow) fitX();
    renderKpis(); renderRunPanels(); renderInspector(); renderRunAnalysis();
  } else {
    [S.ds, S.ov] = await Promise.all([getJSON(`api/dataset/${encodeURIComponent(view.name)}`),
      getJSON(`api/overview${view.name === "__all__" ? "" : "?dataset=" + encodeURIComponent(view.name)}`).catch(() => null)]);
    $("#crumbs").innerHTML = view.name === "__all__" ? "<b>Overview · all runs</b>" : `Datasets / <b>${esc(view.name)}</b>`;
    renderDataset(); renderOverview();
  }
}
function liveRun() { return S.datasets.flatMap((d) => d.runs).filter((r) => r.live).sort((a, b) => (b.t1 || 0) - (a.t1 || 0))[0]; }
function setDatasets(ds) { S.datasets = ds; S.models = mergeModels(S.models, ds.flatMap((d) => d.runs.map(modelKey))); }
async function refresh() {
  setDatasets(await getJSON("api/datasets")); renderList();
  if (S.view?.type === "kga") return;
  if (S.view?.type === "results") { if (!refresh.last || Date.now() - refresh.last > 30000) { refresh.last = Date.now(); await showResults(); } return; }   // rebuilt on navigation, not on every evaluation tick
  if (S.view) await select(S.view, true);
  else if (liveRun()) await select({ type: "run", id: liveRun().run_id });   // a run started while the monitor was open
}
let pending = null;
function connect() {
  const es = new EventSource("api/stream");
  es.onmessage = (m) => {
    const d = JSON.parse(m.data), q = d.queue || {}, el = $("#queue");
    const x = d.export || {};
    el.innerHTML = `<i class="dot ${q.current || x.running ? "busy" : "live"}"></i><span>${q.current ? "evaluating " + esc(q.current) : x.running ? "updating data/results" : "up to date"} · ${q.pending || 0} pending · ${q.done || 0} done${q.errors ? " · " + q.errors + " errors" : ""}${x.error ? " · export: " + esc(x.error) : ""}</span>`;
    clearTimeout(pending); pending = setTimeout(refresh, 400);
  };
  es.onerror = () => { $("#queue").innerHTML = `<i class="dot"></i><span>monitor offline – retrying</span>`; };
}

$("#search").oninput = (e) => { S.filter = e.target.value; renderList(); };
$("#fit-button").onclick = () => { fitX(); drawRunPanels(); };
$("#follow").onchange = (e) => { S.follow = e.target.checked; if (S.follow) { fitX(); drawRunPanels(); } };
$("#export-all").onclick = () => exportPanels(S.charts.map((c) => c.spec), "timeline");
$("#ds-export").onclick = () => (S.dsCharts || []).forEach((c, i) => setTimeout(() => exportDatasetChart(c.spec), i * 350));
$("#ds-axis").querySelectorAll("button").forEach((b) => b.onclick = () => { S.dsAxis = b.dataset.axis; $("#ds-axis").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); renderDataset(); });
function rerenderAll() {
  if (S.view?.type === "kga") { kgaRender(); return; }
  if (S.view?.type === "results") { renderResults(); return; }
  if (S.view?.type === "run") { renderRunPanels(); renderRunAnalysis(); } else if (S.view?.type === "knowledge") kvRender(); else if (S.view) { renderDataset(); renderOverview(); }
}
$("#palette-select").innerHTML = Object.entries(PALETTES).map(([k, p]) => `<option value="${k}" ${k === PALETTE ? "selected" : ""}>${esc(p.name)}</option>`).join("");
$("#palette-select").onchange = (e) => { applyPalette(e.target.value); rerenderAll(); renderList(); };
$("#theme-button").onclick = () => { S.theme = S.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = S.theme; applyPalette(PALETTE);
  rerenderAll(); renderList(); };
$("#run-knowledge").onclick = async () => { const id = S.tl.run.run_id; KV.tab = "evolution"; await select({ type: "knowledge" });
  const r = S.kb.records.find((x) => x.run_id === id); if (r) { KV.focusK = r.k; KV.sel = { kind: "run", k: r.k }; kvRender(); } };
$("#export-analysis").onclick = () => S.runCards && S.runCards.exportAll();
$("#ov-export").onclick = () => S.ovCards && S.ovCards.exportAll();
$("#kga-export").onclick = () => KGA.cards.forEach((c, i) => setTimeout(() => c.exportAll(), i * 1500));
$("#tree-export").onclick = () => S.an && downloadText(decisionTreeMarkdown(S.an.decision_tree), `${fileStem()}_decision_tree.md`);
$("#tree-expand").onclick = (e) => { const open = e.target.textContent === "Expand all"; $("#decision-tree").querySelectorAll("details").forEach((d) => d.open = open); e.target.textContent = open ? "Collapse all" : "Expand all"; };
function renderRunAnalysis() {
  if (!S.an) { $("#run-analysis").innerHTML = '<p class="muted">Analysis not available.</p>'; $("#decision-tree").innerHTML = ""; return; }
  S.runCards = renderCards($("#run-analysis"), () => runAnalysisSpecs(S.tl, S.an), fileStem());
  const open = [...$("#decision-tree").querySelectorAll("details")].map((d) => d.open);
  $("#decision-tree").innerHTML = decisionTreeHtml(S.an.decision_tree);
  $("#decision-tree").querySelectorAll("details").forEach((d, i) => { if (open[i]) d.open = true; });
}
function renderOverview() {
  const ov = S.ov;
  if (!ov) { $("#ov-grid").innerHTML = '<p class="muted">Cross-run analysis not available.</p>'; return; }
  $("#run-cards").innerHTML = runCardsHtml(ov.runs);
  $("#run-cards").querySelectorAll(".run-card").forEach((card, i) => {
    const r = ov.runs[i];
    drawSpark(card.querySelector('[data-spark="c2m"]'), r.sparkline, modelColor(r.model), S.theme);
    drawSpark(card.querySelector('[data-spark="comp"]'), r.components_line, pal()[5], S.theme);
    card.onclick = () => select({ type: "run", id: r.run_id });
  });
  S.ovCards = renderCards($("#ov-grid"), () => overviewSpecs(S.ov), fileStem());
}
new ResizeObserver(() => { if (S.view?.type === "results") { RS.cards.forEach((c) => c.draw()); return; } if (S.view?.type === "knowledge" && KV.tab === "explained") { KX.cards.forEach((c) => c.draw()); return; } if (S.view?.type === "kga") { KGA.cards.forEach((c) => c.draw()); return; } if (S.view?.type === "run") { drawRunPanels(); S.runCards && S.runCards.draw(); } else if (S.view?.type === "knowledge") { if (S.kb) kvRender(); } else if (S.view) { drawDataset(); S.ovCards && S.ovCards.draw(); } }).observe($("#main"));

(async () => {
  kvInit(); initResults(); initKga();
  setDatasets(await getJSON("api/datasets")); renderList();
  const p = new URLSearchParams(location.search);
  if (p.get("results")) await select({ type: "results", name: p.get("results") });
  else if (p.get("kga")) await select({ type: "kga" });
  else if (p.get("knowledge")) { if (p.get("tab")) KV.tab = p.get("tab"); await select({ type: "knowledge" }); }
  else if (p.get("run")) await select({ type: "run", id: p.get("run") });
  else if (p.get("dataset")) await select({ type: "dataset", name: p.get("dataset") });
  else if (p.get("scene")) { const r = S.datasets.flatMap((d) => d.runs).filter((x) => x.scene_id === p.get("scene")).pop(); if (r) await select({ type: "run", id: r.run_id }); }
  else if (liveRun()) await select({ type: "run", id: liveRun().run_id });
  else await select({ type: "results", name: "rq1" });
  if (p.get("selftest")) {  // headless check of the PNG export path (no download)
    const extra = (S.view?.type === "run" ? S.runCards : S.view?.type === "knowledge" ? S.kvCards : S.ovCards);
    const builder = S.view?.type === "run" ? () => runAnalysisSpecs(S.tl, S.an) : S.view?.type === "knowledge" ? kvSpecs : () => overviewSpecs(S.ov);
    const out = (S.view?.type === "run" ? [["timeline", panelsCanvas(S.charts.map((c) => c.spec))], ...S.charts.map((c) => [c.spec.id, panelsCanvas([c.spec])])]
      : (S.dsCharts || []).map((c) => [c.spec.id, datasetCanvas(c.spec)])).concat((extra ? extra.cards : []).map((c) => [c.spec.id, cardCanvas(lightSpec(builder, c.spec.id))]));
    const showId = p.get("show"); if (showId) { const hit = out.find(([n]) => n === showId); if (hit) out.unshift(hit); }
    const pre = document.createElement("pre"); pre.id = "selftest";
    pre.textContent = JSON.stringify(out.map(([n, cv]) => ({ name: n, w: cv.width, h: cv.height, png_bytes: cv.toDataURL("image/png").length })));
    document.body.appendChild(pre);
    if (p.get("selftest") === "show") { document.body.innerHTML = ""; const img = new Image(); img.src = out[0][1].toDataURL("image/png"); img.style.width = "1400px"; document.body.appendChild(img); }
  }
  if (!p.get("static")) connect();
})();
