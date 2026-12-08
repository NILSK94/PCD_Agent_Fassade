"use strict";
// Results view (paper evaluation): RQ1 geometric accuracy (C2M batch), RQ2 tool analysis, German text building blocks.
// Everything comes from /api/results (derived from the run logs and the C2M batch); nothing here is typed in by hand.
// Loaded after charts.js and before monitor.js; uses their helpers at call time.

const RS = { data: null, tab: "rq1", exp: "", cards: [] };
const pc = (v, d = 0) => (v == null || !isFinite(v) ? "n/a" : (100 * v).toFixed(d) + " %");
const mLabel = (k) => (RS.data?.models.find((m) => m.key === k) || {}).label || k;
const mShort = (k) => (RS.data?.models.find((m) => m.key === k) || {}).short || k;
const bShort = (b) => String(b || "").replace("_fr_blk", "").replace("bridge_", "Bridge ");
const modelLegend = (keys, theme) => keys.map((k) => `<span><i class="sq" style="background:${modelColor(k, theme)}"></i>${esc(mLabel(k))}</span>`).join("");

// ---------------------------------------------------------------- chart kinds
function axisTicks(max, n) {   // ticks from 0 whose last tick is >= max (niceTicks may stop below the maximum)
  const t = niceTicks(0, max || 1, n), step = t.length > 1 ? t[1] - t[0] : (max || 1);
  while (t[t.length - 1] < max) t.push(+(t[t.length - 1] + step).toFixed(10));
  return t;
}
// gbars: {groups:[{label, values:[{key, value, color, tip}]}], unit, yLabel, refLines:[{value,color,label}]}
function drawGroupedBars(ctx, W, H, spec, o) {
  const T = th(o.theme), L = 74, B = 44, top = 12, pw = W - L - RIGHT, ph = H - top - B, hits = [];
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  const vals = spec.groups.flatMap((g) => g.values.map((v) => v.value)).concat((spec.refLines || []).map((r) => r.value)).filter((v) => v != null && isFinite(v));
  if (!vals.length) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.message || "No data available.", W / 2, H / 2); ctx.restore(); return { hits }; }
  const yt = axisTicks(Math.max(...vals) * 1.08, Math.max(3, Math.floor(ph / 40))), hi = yt[yt.length - 1];
  const y = (v) => top + ph - (v / hi) * ph;
  ctx.textAlign = "right";
  for (const v of yt) { const py = Math.round(y(v)) + .5; ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke(); ctx.fillStyle = T.muted; ctx.fillText(fmtN(v, spec.unit), L - 8, py); }
  if (spec.yLabel) { ctx.save(); ctx.translate(14, top + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = T.muted; ctx.fillText(spec.yLabel, 0, 0); ctx.restore(); }
  const n = spec.groups.length, gw = pw / n, ns = Math.max(1, ...spec.groups.map((g) => g.values.length)), bw = Math.min(30, (gw * 0.78) / ns);
  spec.groups.forEach((g, i) => {
    const cx = L + gw * (i + .5), x0 = cx - (bw * g.values.length) / 2;
    g.values.forEach((v, k) => {
      const bx = x0 + k * bw + 1.5;
      if (v.value == null || !isFinite(v.value)) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText("–", bx + bw / 2 - 1.5, top + ph - 8); return; }
      ctx.fillStyle = v.color; roundRect(ctx, bx, y(v.value), bw - 3, Math.max(1, top + ph - y(v.value)), 2.5); ctx.fill();
      if (v.best) { ctx.fillStyle = T.strong; ctx.textAlign = "center"; ctx.fillText("▾", bx + (bw - 3) / 2, y(v.value) - 7); }
      hits.push({ x0: bx, x1: bx + bw - 3, y0: y(v.value) - 4, y1: top + ph, tip: v.tip });
    });
    ctx.fillStyle = T.text; ctx.textAlign = "center"; ctx.fillText(String(g.label).slice(0, Math.max(4, Math.floor(gw / 6.5))), cx, top + ph + 14);
    if (g.sub) { ctx.fillStyle = T.muted; ctx.fillText(String(g.sub).slice(0, Math.floor(gw / 6)), cx, top + ph + 28); }
  });
  for (const r of spec.refLines || []) {
    if (r.value == null) continue;
    const py = y(r.value); ctx.strokeStyle = r.color; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke(); ctx.setLineDash([]);
    hits.push({ x0: L, x1: L + pw, y0: py - 3, y1: py + 3, tip: r.tip || esc(r.label) });
  }
  ctx.strokeStyle = T.axis; ctx.beginPath(); ctx.moveTo(L, top + ph + .5); ctx.lineTo(L + pw, top + ph + .5); ctx.stroke();
  ctx.restore();
  return { hits };
}

// hbars: {rows:[{label, mark, values:[{value, color, text, tip}]}], unit, xLabel}
function drawHBars(ctx, W, H, spec, o) {
  const T = th(o.theme), L = Math.min(270, W * 0.36), top = 6, B = 30, pw = W - L - RIGHT - 40, ph = H - top - B, hits = [];
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  const vals = spec.rows.flatMap((r) => r.values.map((v) => v.value)).filter((v) => v != null && isFinite(v));
  if (!vals.length) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.message || "No data available.", W / 2, H / 2); ctx.restore(); return { hits }; }
  const xt = axisTicks(Math.max(...vals) * 1.05, Math.max(3, Math.floor(pw / 90))), hi = xt[xt.length - 1];
  const x = (v) => L + (v / hi) * pw, rh = ph / spec.rows.length;
  for (const v of xt) { const px = Math.round(x(v)) + .5; ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, top + ph); ctx.stroke();
    ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(fmtN(v, spec.unit), px, top + ph + 12); }
  if (spec.xLabel) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText(spec.xLabel, L + pw / 2, top + ph + 25); }
  spec.rows.forEach((r, i) => {
    const y0 = top + i * rh;
    if (i % 2) { ctx.fillStyle = T.grid; ctx.globalAlpha = .35; ctx.fillRect(0, y0, W, rh); ctx.globalAlpha = 1; }
    ctx.textAlign = "right"; ctx.fillStyle = T.text; ctx.font = (r.bold ? "600 " : "") + "11px Inter, Segoe UI, sans-serif";
    ctx.fillText(String(r.label).slice(0, Math.floor(L / 6.3)), L - 10, y0 + rh / 2);
    ctx.font = "11px Inter, Segoe UI, sans-serif";
    if (r.mark) { ctx.fillStyle = r.markColor || T.strong; ctx.textAlign = "left"; ctx.fillText(r.mark, 6, y0 + rh / 2); }
    const nb = r.values.length, bh = Math.max(3, Math.min(12, (rh - 6) / nb));
    r.values.forEach((v, k) => {
      const by = y0 + (rh - bh * nb) / 2 + k * bh;
      if (!v.value) return;
      ctx.fillStyle = v.color; roundRect(ctx, L, by + .5, Math.max(1.5, x(v.value) - L), bh - 1, 2); ctx.fill();
      if (v.text && bh >= 8) { ctx.fillStyle = T.muted; ctx.textAlign = "left"; ctx.font = "10px Inter, Segoe UI, sans-serif"; ctx.fillText(v.text, x(v.value) + 4, by + bh / 2); ctx.font = "11px Inter, Segoe UI, sans-serif"; }
      hits.push({ x0: L, x1: Math.max(L + 8, x(v.value)), y0: by, y1: by + bh, tip: v.tip });
    });
  });
  ctx.strokeStyle = T.axis; ctx.beginPath(); ctx.moveTo(L + .5, top); ctx.lineTo(L + .5, top + ph); ctx.stroke();
  ctx.restore();
  return { hits };
}

// dotbars: {groups:[{label, color, mean, sd, values:[{value, label, tip}]}], unit}
function drawDotBars(ctx, W, H, spec, o) {
  const T = th(o.theme), L = 74, B = 40, top = 14, pw = W - L - RIGHT, ph = H - top - B, hits = [];
  ctx.save(); ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); ctx.font = "11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  const vals = spec.groups.flatMap((g) => g.values.map((v) => v.value).concat([g.mean + (g.sd || 0)])).filter((v) => v != null && isFinite(v));
  if (!vals.length) { ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.fillText("No data available.", W / 2, H / 2); ctx.restore(); return { hits }; }
  const yt = axisTicks(Math.max(...vals) * 1.08, Math.max(3, Math.floor(ph / 40))), hi = yt[yt.length - 1], y = (v) => top + ph - (v / hi) * ph;
  ctx.textAlign = "right";
  for (const v of yt) { const py = Math.round(y(v)) + .5; ctx.strokeStyle = T.grid; ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke(); ctx.fillStyle = T.muted; ctx.fillText(fmtN(v, spec.unit), L - 8, py); }
  if (spec.yLabel) { ctx.save(); ctx.translate(14, top + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = T.muted; ctx.fillText(spec.yLabel, 0, 0); ctx.restore(); }
  const gw = pw / spec.groups.length, bw = Math.min(70, gw * .45);
  spec.groups.forEach((g, i) => {
    const cx = L + gw * (i + .5);
    if (g.mean != null) {
      ctx.fillStyle = g.color; ctx.globalAlpha = .22; roundRect(ctx, cx - bw / 2, y(g.mean), bw, top + ph - y(g.mean), 3); ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = g.color; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(cx - bw / 2, y(g.mean)); ctx.lineTo(cx + bw / 2, y(g.mean)); ctx.stroke();
      if (g.sd != null) { ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(cx, y(Math.max(0, g.mean - g.sd))); ctx.lineTo(cx, y(g.mean + g.sd));
        ctx.moveTo(cx - 6, y(g.mean + g.sd)); ctx.lineTo(cx + 6, y(g.mean + g.sd)); ctx.moveTo(cx - 6, y(Math.max(0, g.mean - g.sd))); ctx.lineTo(cx + 6, y(Math.max(0, g.mean - g.sd))); ctx.stroke(); }
      ctx.fillStyle = T.strong; ctx.textAlign = "left"; ctx.font = "600 11px Inter, Segoe UI, sans-serif";
      ctx.fillText(spec.unit === "%" ? pc(g.mean, 1) : cmf(g.mean), cx + bw / 2 + 6, y(g.mean)); ctx.font = "11px Inter, Segoe UI, sans-serif";
      hits.push({ x0: cx - bw / 2, x1: cx + bw / 2, y0: y(g.mean) - 4, y1: y(g.mean) + 4, tip: g.tip });
    }
    g.values.forEach((v, k) => {
      if (v.value == null) return;
      const px = cx + (g.values.length > 1 ? (k / (g.values.length - 1) - .5) * bw * .7 : 0), py = y(v.value);
      ctx.beginPath(); ctx.arc(px, py, 4.2, 0, 7); ctx.fillStyle = g.color; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = T.bg; ctx.stroke();
      hits.push({ x0: px - 6, x1: px + 6, y0: py - 6, y1: py + 6, tip: v.tip });
    });
    ctx.fillStyle = T.text; ctx.textAlign = "center"; ctx.fillText(g.label, cx, top + ph + 14);
    if (g.sub) { ctx.fillStyle = T.muted; ctx.fillText(g.sub, cx, top + ph + 28); }
  });
  ctx.strokeStyle = T.axis; ctx.beginPath(); ctx.moveTo(L, top + ph + .5); ctx.lineTo(L + pw, top + ph + .5); ctx.stroke();
  ctx.restore();
  return { hits };
}

// ---------------------------------------------------------------- RQ1 geometry (whole point cloud, CloudCompare-reproducible)
const cmf = (v, d = 2) => (v == null || !isFinite(v) ? "n/a" : v.toFixed(d) + " cm");
const cmn = (v, d = 2) => (v == null || !isFinite(v) ? "–" : v.toFixed(d));
function rq1Specs(d) {
  const g = d.geometry, M = d.models.map((m) => m.key), rows = g.rows, bridges = g.bridges;
  const cell = (b, m) => rows.find((r) => r.bridge === b && r.model === m) || {};
  const tipRow = (r) => `<b>${esc(bShort(r.bridge))}</b> · ${esc(r.label)}<br>` + g.headline_cm.map((c) => `RMSE d &lt; ${c} cm <b>${cmf(r["rmse_lt" + c])}</b> (${pc(r["share_lt" + c], 1)} of the points)`).join("<br>") +
    `<br>all points ${cmf(r.rmse_all)} · ${r.points_all?.toLocaleString() ?? "?"} points<br><span class="k">${esc(r.run_id.slice(0, 12))} · ${esc(r.ifc || "")}</span>`;
  const gb = (id, title, key, subtitle, extra = {}) => {
    const best = Object.fromEntries(bridges.map((b) => { const v = M.map((m) => [cell(b, m)[key], m]).filter((x) => x[0] != null); return [b, v.length > 1 ? v.reduce((a, c) => (c[0] < a[0] ? c : a))[1] : null]; }));
    const pct = extra.unit === "%";
    return { id, title, subtitle, kind: "gbars", height: 270, unit: pct ? "%" : "", yLabel: extra.yLabel || "RMSE [cm]", legendHtml: modelLegend(M),
      groups: bridges.map((b) => ({ label: bShort(b), values: M.map((m) => { const r = cell(b, m); return { key: m, value: r[key], color: modelColor(m), best: !pct && best[b] === m, tip: r.run_id ? tipRow(r) : `${esc(mLabel(m))}: no C2M result` }; }) })),
      refLines: M.map((m) => ({ value: g.summary[m][key]?.mean, color: modelColor(m), tip: `<b>${esc(mLabel(m))}</b> mean over ${g.summary[m][key]?.n} bridges: ${pct ? pc(g.summary[m][key]?.mean, 1) : cmf(g.summary[m][key]?.mean)}` })),
      caption: pct ? "dashed: mean per model" : "▾ lowest value on that bridge · dashed: mean per model", ...extra };
  };
  const db = (id, title, key) => ({ id, title, kind: "dotbars", height: 260, unit: "", yLabel: "RMSE [cm]",
    subtitle: "Bar: mean over all bridges · whisker: ± 1 SD · dots: individual bridges",
    groups: M.map((m) => { const s = g.summary[m][key]; return { label: mLabel(m), sub: `n = ${s.n} · median ${cmf(s.median)}`, color: modelColor(m), mean: s.mean, sd: s.std,
      tip: `<b>${esc(mLabel(m))}</b><br>mean ${cmf(s.mean)} · median ${cmf(s.median)} · SD ${cmf(s.std)}<br>min ${cmf(s.min)} · max ${cmf(s.max)} · n = ${s.n}`,
      values: bridges.map((b) => { const r = cell(b, m); return { value: r[key], tip: r.run_id ? tipRow(r) : "" }; }) }; }) });
  return [
    db("rq1_mean_lt100", "Mean RMSE per model · d < 100 cm", "rmse_lt100"),
    db("rq1_mean_lt50", "Mean RMSE per model · d < 50 cm", "rmse_lt50"),
    gb("rq1_lt100", "RMSE per bridge · d < 100 cm", "rmse_lt100", "Cloud-to-mesh distance of the whole point cloud to the IFC (terrain excluded), points with d < 100 cm", { wide: true }),
    gb("rq1_lt50", "RMSE per bridge · d < 50 cm", "rmse_lt50", "Same for the points with d < 50 cm", { wide: true }),
    db("rq1_mean_lt10", "Mean RMSE per model · d < 10 cm", "rmse_lt10"),
    db("rq1_mean_lt5", "Mean RMSE per model · d < 5 cm", "rmse_lt5"),
    gb("rq1_share100", "Share of the scan within 100 cm of the model", "share_lt100", "How much of the point cloud the model explains at all (higher is better)", { unit: "%", yLabel: "Share of all points", wide: true }),
    ...(g.has_miou ? [
      gb("rq1_miou10", "mIoU per bridge · tolerance 10 cm", "miou_lt10", "Point labels of the scan vs the class of the nearest IFC element (≤ 10 cm) · mean IoU over the bridge component classes (higher is better)", { unit: "%", yLabel: "mIoU", wide: true }),
      gb("rq1_miou50", "mIoU per bridge · tolerance 50 cm", "miou_lt50", "Same with 50 cm tolerance", { unit: "%", yLabel: "mIoU", wide: true })] : []),
  ];
}
// ---- labelled studies: mIoU + RMSE across all studies (SemanticBridge MLS/TLS, Lee UAV, Chun TLS)
const LAB_AGENTS = ["claude-code", "codex", "dsh"];
const labAgent = (a) => { const m = (RS.data?.models || []).find((x) => x.harness === a); return m ? m.short || m.label : ({ "claude-code": "Claude", codex: "GPT", dsh: "DSH" }[a] || a); };
function labValue(st, a, key, stat) { const v = st.agents[a]?.[key]; return v && v.n ? v[stat] : null; }
function labBest(st, key, stat, higher) {
  const v = LAB_AGENTS.map((a) => [labValue(st, a, key, stat), a]).filter((x) => x[0] != null);
  return v.length > 1 ? v.reduce((p, c) => ((higher ? c[0] > p[0] : c[0] < p[0]) ? c : p))[1] : null;
}
function labTable(d, stat) {
  const L = d.geometry.labelled || [], cols = [["miou_lt10", "mIoU [%] ↑", true, (v) => (v * 100).toFixed(1)], ["rmse_lt50", "RMSE d<50 cm [cm] ↓", false, (v) => v.toFixed(2)]];
  const head = `<tr><th rowspan="2">Dataset</th><th rowspan="2">Sensor</th><th rowspan="2">n</th>${cols.map(([, l]) => `<th colspan="3" class="mhead">${l}</th>`).join("")}</tr>
    <tr>${cols.map(() => LAB_AGENTS.map((a) => `<th>${esc(labAgent(a))}</th>`).join("")).join("")}</tr>`;
  const body = L.map((st) => `<tr><td>${esc(st.group)}</td><td>${esc(st.sensor)}</td><td>${st.pending ? "–" : st.bridges}</td>` +
    cols.map(([k, , hi, f]) => { const b = labBest(st, k, stat, hi);
      return LAB_AGENTS.map((a) => { const v = labValue(st, a, k, stat); return `<td class="${b === a ? "best" : ""}">${v == null ? (st.pending ? "pending" : "–") : f(v)}</td>`; }).join(""); }).join("") + "</tr>").join("");
  return `<table class="results-table"><thead>${head}</thead><tbody>${body}</tbody></table>
    <div class="note">${stat === "mean" ? "Mean" : "Median"} over the bridges of each study (one reconstruction per bridge and agent). mIoU: each labelled scan point takes the class of the nearest IFC element within 10 cm; mean IoU over the bridge component classes present in the bridge` +
    ` (SemanticBridge: Abutment, Superstructure + Deck, Railing, Pillar; Lee: Superstructure, Column, Pier Cap, Guardrail). LU (no labels) is not listed. Bold: best value in the row.</div>`;
}
function labLatex(d, stat) {
  const L = d.geometry.labelled || [], f1 = (v) => (v * 100).toFixed(1), f2 = (v) => v.toFixed(2), R = String.raw, NL = "\\\\";
  const cell = (st, k, hi, f) => { const b = labBest(st, k, stat, hi);
    return LAB_AGENTS.map((a) => { const v = labValue(st, a, k, stat); return v == null ? "--" : (b === a ? R`\textbf{` + f(v) + "}" : f(v)); }).join(" & "); };
  const groups = [...new Set(L.map((s) => s.group))];
  const rows = groups.flatMap((g) => { const ss = L.filter((s) => s.group === g);
    return ss.map((st, i) => `${i === 0 ? (ss.length > 1 ? R`\multirow{` + ss.length + "}{*}{" + g + "}" : g) : ""} & ${st.sensor} & ${st.pending ? "--" : st.bridges} & ${cell(st, "miou_lt10", true, f1)} & ${cell(st, "rmse_lt50", false, f2)} ${NL}`); });
  const A = LAB_AGENTS.map(labAgent).join(" & ");
  return [R`\begin{table*}[t]`, R`\centering`, R`\small`,
    R`\caption{Semantic agreement (mIoU, tolerance 10\,cm) and geometric accuracy (RMSE of the points with $d<50$\,cm) on the labelled bridge datasets (` + stat + R` over the bridges). Best value per row in bold.}`,
    R`\label{tab:miou_rmse}`, R`\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llr ccc ccc}`, R`\toprule`,
    R` & & & \multicolumn{3}{c}{mIoU [\%] $\uparrow$} & \multicolumn{3}{c}{RMSE $d<50$\,cm [cm] $\downarrow$} ` + NL,
    R`\cmidrule(lr){4-6}\cmidrule(lr){7-9}`, `Dataset & Sensor & $n$ & ${A} & ${A} ${NL}`, R`\midrule`, ...rows,
    R`\bottomrule`, R`\end{tabular*}`, R`\end{table*}`].join("\n");
}
function rq1Table(d) {
  const g = d.geometry, M = d.models.map((m) => m.key), cols = [["rmse_lt100", "d<100"], ["rmse_lt50", "d<50"], ["rmse_lt10", "d<10"], ["rmse_lt5", "d<5"]];
  const cell = (b, m) => g.rows.find((r) => r.bridge === b && r.model === m) || {};
  const best = (b, k) => { const v = M.map((m) => [cell(b, m)[k], m]).filter((x) => x[0] != null); return v.length > 1 ? v.reduce((a, c) => (c[0] < a[0] ? c : a))[1] : null; };
  const head = `<tr><th rowspan="2">Bridge</th>${M.map((m) => `<th colspan="${cols.length}" class="mhead" style="border-bottom:3px solid ${modelColor(m)}">${esc(mLabel(m))}</th>`).join("")}</tr>
    <tr>${M.map(() => cols.map(([, l]) => `<th>${l}</th>`).join("")).join("")}</tr>`;
  const body = g.bridges.map((b) => `<tr><td>${esc(bShort(b))}</td>${M.map((m) => cols.map(([k]) => { const r = cell(b, m);
    return `<td class="${best(b, k) === m ? "best" : ""}">${r.in_c2m === false ? "–" : cmn(r[k])}</td>`; }).join("")).join("")}</tr>`).join("");
  const stat = (label, f) => `<tr class="stat"><td>${label}</td>${M.map((m) => cols.map(([k]) => `<td>${cmn(g.summary[m][k][f])}</td>`).join("")).join("")}</tr>`;
  return `<table class="results-table"><thead>${head}</thead><tbody>${body}</tbody><tfoot>${stat("Mean", "mean")}${stat("Median", "median")}${stat("SD", "std")}</tfoot></table>
    <div class="note">RMSE in cm over the points of the whole cloud with a cloud-to-mesh distance below the threshold (strict &lt;). Bold: lowest value on the bridge. Source: ${esc(g.engine)}.</div>`;
}
function ccTable(r) {   // the full table in the layout of ifc_cloud_compare / CloudCompare
  if (!r || !r.subsets) return '<p class="muted">No C2M result for this reconstruction.</p>';
  const base = (f) => esc(String(f || "").split(/[\\/]/).pop());
  return `<div class="muted" style="margin-bottom:6px">Point cloud: <code>${base(r.cloud)}</code> · IFC: <code>${base(r.ifc)}</code> (terrain excluded)` +
    (r.mesh ? ` · CloudCompare mesh: <code>${base(r.mesh)}</code>` : "") + `</div>
    <table class="results-table"><thead><tr><th>Subset</th><th>Points</th><th>Share [%]</th><th>RMSE [cm]</th><th>Mean [cm]</th><th>Std. dev. [cm]</th><th>Median [cm]</th><th>Max [cm]</th></tr></thead><tbody>` +
    r.subsets.map((t) => `<tr><td>${esc(t.subset)}</td><td>${t.points?.toLocaleString("en")}</td><td>${cmn(t.share_pct, 1)}</td><td>${cmn(t.rmse_cm)}</td><td>${cmn(t.mean_cm)}</td><td>${cmn(t.std_cm)}</td><td>${cmn(t.median_cm)}</td><td>${cmn(t.max_cm)}</td></tr>`).join("") + "</tbody></table>";
}
function rq1Latex(d) {
  const g = d.geometry, M = d.models.map((m) => m.key), f = (v) => (v == null ? "--" : v.toFixed(2));
  const cell = (b, m) => g.rows.find((r) => r.bridge === b && r.model === m) || {};
  const lines = ["\\begin{tabular}{l" + "rr".repeat(M.length) + "}", "\\hline",
    "Bridge & " + M.map((m) => `\\multicolumn{2}{c}{${mLabel(m)}}`).join(" & ") + " \\\\",
    " & " + M.map(() => "$d<100$ cm & $d<50$ cm").join(" & ") + " \\\\", "\\hline",
    ...g.bridges.map((b) => `${bShort(b)} & ` + M.map((m) => `${f(cell(b, m).rmse_lt100)} & ${f(cell(b, m).rmse_lt50)}`).join(" & ") + " \\\\"), "\\hline",
    "Mean & " + M.map((m) => `${f(g.summary[m].rmse_lt100.mean)} & ${f(g.summary[m].rmse_lt50.mean)}`).join(" & ") + " \\\\",
    "SD & " + M.map((m) => `${f(g.summary[m].rmse_lt100.std)} & ${f(g.summary[m].rmse_lt50.std)}`).join(" & ") + " \\\\", "\\hline", "\\end{tabular}"];
  return lines.join("\n");
}
function rq1Kpis(d) {
  const g = d.geometry, wins = (g.best_on_bridges || {})[100] || {};
  return d.models.map((m) => { const s = g.summary[m.key];
    return `<div class="kpi study-kpi" style="border-top:3px solid ${modelColor(m.key)}"><span>${esc(m.label)} · ${esc(m.harness_label)}</span>
      <b>${cmf(s.rmse_lt100.mean)}</b><span>mean RMSE d &lt; 100 cm · ${s.rmse_lt100.n} bridges</span>
      <div class="kv-mini"><span>d &lt; 50 cm <b>${cmf(s.rmse_lt50.mean)}</b></span><span>d &lt; 10 cm <b>${cmf(s.rmse_lt10.mean)}</b></span>
      <span>d &lt; 5 cm <b>${cmf(s.rmse_lt5.mean)}</b></span><span>best on <b>${wins[m.key] || 0}/${g.bridges.length}</b> bridges</span></div></div>`; }).join("");
}

// ---------------------------------------------------------------- RQ2 tools
function rq2Specs(d) {
  const t = d.tools, M = t.models, P = t.phases.filter((p) => M.some((m) => t.phase_calls[m][p.key]));
  const provColor = { new: pal()[6], iterated: pal()[3], derived: pal()[1], versioned: pal()[2], reused: pal()[5] };
  const phaseColor = (p) => (p === "memory" ? th().other : laneColor(p));
  const meas = t.by_phase.measurement, build = t.by_phase.reconstruction;
  const unitRows = (list, n) => list.slice(0, n).map((x) => ({
    label: x.unit, bold: !!x.unique_to, mark: x.unique_to ? "★" : "", markColor: x.unique_to ? modelColor(x.unique_to) : null,
    values: M.map((m) => { const v = x.models[m]; return { value: v.calls, color: modelColor(m), text: v.calls ? String(v.calls) : "",
      tip: `<b>${esc(x.unit)}</b> · ${esc(mLabel(m))}<br>${v.calls} calls over all runs (${pc(v.share, 1)} of the model's calls in this phase)<br>used in ${v.runs} of ${v.of_runs} bridges` +
        (v.techniques && v.techniques.length ? `<br>techniques: ${esc(v.techniques.map(([k, c]) => `${k} ${c}×`).join(", "))}` : "") +
        (x.unique_to ? `<br>★ only used by ${esc(mLabel(x.unique_to))}` : "") }; }) }));
  const pairs = M.flatMap((a, i) => M.slice(i + 1).map((b) => [a, b]));
  const CHAIN = ["observation", "measurement", "reconstruction", "validation"];
  const specs = [
    { id: "rq2_provenance", title: "Where the executed programs come from", kind: "bars", stacked: true, height: 270, unit: "", yLabel: "Programs",
      subtitle: `Per model over all runs · iterated/derived: ≥ ${Math.round(100 * d.similar_threshold)} % line similarity to an earlier program of the same model`,
      legendHtml: t.provenance_kinds.map((k) => `<span><i class="sq" style="background:${provColor[k.key]}"></i>${esc(k.label)}</span>`).join(""),
      bars: M.map((m) => ({ label: mShort(m), sub: `${Object.values(t.provenance[m] || {}).reduce((a, b) => a + b, 0)} programs`,
        values: t.provenance_kinds.map((k) => ({ value: (t.provenance[m] || {})[k.key] || 0, color: provColor[k.key] })) })) },
    { id: "rq2_phases", title: "Tool calls per phase", kind: "bars", stacked: true, height: 270, unit: "%", yLabel: "Share of calls",
      subtitle: "Share of the model's tool calls in each phase (all runs)",
      legendHtml: P.map((p) => `<span><i class="sq" style="background:${phaseColor(p.key)}"></i>${esc(p.label)}</span>`).join(""),
      bars: M.map((m) => { const c = t.phase_calls[m], tot = Object.values(c).reduce((a, b) => a + b, 0) || 1;
        return { label: mShort(m), sub: `${tot} calls`, values: P.map((p) => ({ value: (c[p.key] || 0) / tot, color: phaseColor(p.key) })) }; }) },
    { id: "rq2_own", title: "Framework tool or own code? · per phase", kind: "matrix", wide: true, height: 34 * 4 + 70,
      subtitle: "Cell: share of the model's calls in the phase that execute code the agent wrote itself (rest: framework tools) · calls in brackets",
      rows: CHAIN.map((p) => ({ label: PHASE_DE(p) })), cols: M.map(mLabel),
      cells: CHAIN.map((p) => M.map((m) => { const us = t.by_phase[p] || [], tot = us.reduce((a, u) => a + u.models[m].calls, 0),
        own = us.filter((u) => u.own).reduce((a, u) => a + u.models[m].calls, 0);
        return tot ? { value: 1 + 9 * own / tot, text: `${pc(own / tot)} (${own}/${tot})`, tip: `<b>${esc(PHASE_DE(p))}</b> · ${esc(mLabel(m))}<br>${own} of ${tot} calls run the agent's own code` } : null; })) },
    { id: "rq2_similarity", title: "How similar is the tool use per phase?", kind: "matrix", wide: true, height: 44 * t.phase_similarity.filter((r) => r.distinct_tools > 1).length + 70,
      subtitle: "Own programs are grouped by method (each program is unique, so they are compared by what they compute) · cell: share of tool calls two models (or all three) have in common: each model's calls in the phase as % per tool or method, summed: the smaller share · 100 % = identical mix",
      rows: t.phase_similarity.filter((r) => r.distinct_tools > 1).map((r) => ({ label: r.label,
        sub: r.method_families ? `${r.framework_tools} framework tools + ${r.method_families} method groups (${r.own_programs} own programs)` : `${r.framework_tools ?? r.distinct_tools} framework tools` })),
      cols: [...pairs.map(([a, b]) => `${mShort(a)} – ${mShort(b)}`), "All three"],
      cells: t.phase_similarity.filter((r) => r.distinct_tools > 1).map((r) => [...pairs.map(([a, b]) => { const v = r.pairs[`${a}|${b}`]?.overlap;
        return v == null ? null : { value: 1 + 9 * v, text: pc(v), tip: `<b>${esc(r.label)}</b> · ${esc(mLabel(a))} vs ${esc(mLabel(b))}<br>${pc(v, 1)} of the calls fall on the same tools in the same proportion<br>calls: ${r.calls[a]} vs ${r.calls[b]}` }; }),
        r.overlap_all == null ? null : { value: 1 + 9 * r.overlap_all, text: pc(r.overlap_all), tip: `<b>${esc(r.label)}</b><br>${pc(r.overlap_all, 1)} common to all three models · ${r.tools_all} of ${r.distinct_tools} tools used by every model<br>most used: ${M.map((m) => `${esc(mShort(m))} ${esc(r.top[m][0] || "–")} (${r.top[m][1]})`).join(", ")}` }]) },
    { id: "rq2_measure", title: "Measurement tools · frequency over all runs", kind: "hbars", wide: true, height: 36 * Math.min(meas.length, 30) + 40, unit: "", xLabel: "Calls (all runs)",
      subtitle: "Framework operations by name, agent-written programs by detected method (Own code · …) · ★ used by one model only (colour = that model)",
      legendHtml: modelLegend(M), rows: unitRows(meas, 30) },
    { id: "rq2_build", title: "Build tools · frequency over all runs", kind: "hbars", wide: true, height: 36 * Math.min(build.length, 16) + 40, unit: "", xLabel: "Calls (all runs)",
      subtitle: "Reconstruction (IFC modelling) phase for comparison: the same few framework operations dominate for every model",
      legendHtml: modelLegend(M), rows: unitRows(build, 16) },
    { id: "rq2_techniques", title: "Techniques in the agents' own code", kind: "matrix", wide: true, height: 24 * t.technique_matrix.length + 70,
      subtitle: "Share of the model's program executions whose code uses the technique (library call / algorithm pattern) · ★ only this model",
      rows: t.technique_matrix.map((x) => ({ label: x.technique })), cols: M.map(mLabel), colSub: M.map((m) => `${t.own_executions[m] || 0} executions`),
      cells: t.technique_matrix.map((x) => M.map((m) => { const v = x.models[m], only = M.every((o) => o === m || !x.models[o].executions);
        return v.executions ? { value: 1 + 9 * (v.share || 0), text: `${pc(v.share)} (${v.executions})`, mark: only ? "★" : "",
          tip: `<b>${esc(x.technique)}</b> · ${esc(mLabel(m))}<br>${v.executions} executions = ${pc(v.share, 1)} of its program executions, in ${v.runs} bridges` } : null; })) },
  ];
  for (const m of M) {
    const tr = t.transitions[m], tot = {};
    for (const x of tr) tot[x.from] = (tot[x.from] || 0) + x.n;
    const ph = ["observation", "measurement", "reconstruction", "validation"];
    specs.push({ id: `rq2_chain_${mShort(m)}`, title: `Tool chaining · ${mLabel(m)}`, kind: "matrix", height: 34 * ph.length + 70,
      subtitle: "Row: phase of a call · column: phase of the next call · cell: share of the row's transitions",
      rows: ph.map((p) => ({ label: PHASE_DE(p) })), cols: ph.map(PHASE_DE),
      cells: ph.map((a) => ph.map((b) => { const n = (tr.find((x) => x.from === a && x.to === b) || {}).n || 0; if (!n) return null; const s = n / tot[a];
        return { value: 1 + 9 * s, text: pc(s), tip: `<b>${esc(mLabel(m))}</b><br>${PHASE_DE(a)} → ${PHASE_DE(b)}: ${n} transitions (${pc(s, 1)} of ${tot[a]})` }; })) });
  }
  return specs;
}
const PHASE_DE = (p) => ({ observation: "Observe", measurement: "Measure", reconstruction: "Build", validation: "Validate", tool_development: "Tool development", planning: "Plan & decide", memory: "Read own results" }[p] || p);

// Plain overview of the phases besides Measure (run logs + final IFC files)
function rq2Overview(d) {
  const o = d.tools.overview;
  if (!o) return "";
  if (o.error) return `<p class="muted">Phase overview not available: ${esc(o.error)}</p>`;
  const M = o.models, num = (v, k = 0) => (v == null ? "n/a" : (+v).toFixed(k));
  const frac = (a, b) => `${a}/${b}`;
  const top = (sh, n = 3) => Object.entries(sh || {}).slice(0, n).map(([k, v]) => `${esc(k)} ${pc(v)}`).join(" · ");
  const head = `<tr><th></th>${M.map((m) => `<th><i class="sq" style="background:${modelColor(m)}"></i> ${esc(mLabel(m))}</th>`).join("")}</tr>`;
  const row = (label, f) => `<tr><td>${label}</td>${M.map((m) => `<td>${f(m)}</td>`).join("")}</tr>`;
  const sec = (title) => `<tr class="sub"><th colspan="${M.length + 1}">${esc(title)}</th></tr>`;
  const ob = o.observe, pl = o.plan, bu = o.build, va = o.validate, nm = o.names;
  const tbl = `<table class="results-table"><thead>${head}</thead><tbody>` +
    sec("1 · Observe (request_view, inspect_scene)") +
    row("Bridges with rendered views", (m) => frac(ob[m].bridges_with_views, ob[m].bridges)) +
    row("Views per bridge (median)", (m) => num(ob[m].views_per_bridge)) +
    row("Views before the first Build call (median)", (m) => num(ob[m].views_before_build)) +
    row("Camera direction", (m) => top(ob[m].direction)) +
    row("Render mode", (m) => top(ob[m].mode)) +
    row("Projection", (m) => top(ob[m].projection, 2)) +
    sec("2 · Plan & decide (update_reconstruction_plan, record_decision)") +
    row("Bridges with a reconstruction plan", (m) => frac(pl[m].bridges_with_plan, pl[m].bridges)) +
    row("Plan written before the first Build call", (m) => frac(pl[m].plan_before_build, pl[m].bridges)) +
    row("Plan updates per bridge (median)", (m) => num(pl[m].plan_updates_per_bridge)) +
    row("Bridges with recorded decisions", (m) => frac(pl[m].bridges_with_decisions, pl[m].bridges)) +
    sec("3 · Build (IFC modelling)") +
    row("Build calls per bridge (median)", (m) => num(bu[m].build_calls_per_bridge)) +
    row("Build calls with own code", (m) => pc(bu[m].own_code_share, 1)) +
    row("IFC elements per bridge (median, final model)", (m) => num(bu[m].elements_per_bridge)) +
    row("IFC classes per bridge (median)", (m) => num(bu[m].classes_per_bridge)) +
    row("Language of the element names", (m) => top(nm[m].language, 4)) +
    row("Example names", (m) => `<span class="muted">${(nm[m].examples || []).slice(0, 3).map(esc).join("<br>")}</span>`) +
    sec("4 · Validate (check_ifc, validate, review_model, inspect_fit)") +
    row("Bridges with validation calls", (m) => frac(va[m].bridges_with_validation, va[m].bridges)) +
    row("Validation calls per bridge (median)", (m) => num(va[m].validation_calls_per_bridge)) +
    `</tbody></table>`;
  const cls = `<table class="results-table"><thead><tr><th>IFC class</th>${M.map((m) => `<th>${esc(mShort(m))} · bridges</th><th>${esc(mShort(m))} · elements</th>`).join("")}</tr></thead><tbody>` +
    o.ifc_classes.map((c) => `<tr><td>${esc(c.class)}</td>${M.map((m) => `<td>${frac(c.models[m].bridges, bu[m].bridges_with_ifc)}</td><td>${c.models[m].elements}</td>`).join("")}</tr>`).join("") +
    `</tbody></table><p class="muted">Overlap of the class sets (Jaccard): ${Object.entries(o.class_jaccard).map(([k, v]) => `${k.split("|").map(mShort).join(" – ")} ${num(v, 2)}`).join(" · ")}</p>`;
  return cardBlock("Phase overview", "Observe, Plan, Build and Validate per model · from the run logs and the final IFC files", tbl) +
    cardBlock("IFC classes in the final models", "bridges whose final IFC contains the class / number of elements", cls);
}

function rq2Profiles(d) {
  const t = d.tools;
  return `<div class="profiles">` + t.models.map((m) => { const p = t.profile[m];
    return `<div class="card profile" style="border-top:3px solid ${modelColor(m)}"><div class="card-head"><h3>${esc(mLabel(m))}</h3><span class="muted">${p.measurement_calls} measurement calls · ${p.tools_used} tools</span></div>
      <div class="pbody"><div class="k">Most used measurement tools</div><ol>${p.top.map((u) => `<li>${esc(u)} <span class="muted">${(t.by_phase.measurement.find((x) => x.unit === u) || { models: {} }).models[m]?.calls ?? ""}×</span></li>`).join("")}</ol>
      <div class="k">Unique (used by no other model)</div><div>${p.unique.length ? p.unique.map((u) => `<span class="chip">${esc(u)}</span>`).join(" ") : '<span class="muted">none</span>'}</div>
      <div class="k">Distinctive (≥ 2× the share of every other model)</div><div>${p.distinctive.length ? p.distinctive.map((u) => `<span class="chip">${esc(u)}</span>`).join(" ") : '<span class="muted">none</span>'}</div>
      <div class="k">Distinctive techniques in own code</div><div>${p.distinctive_techniques.length ? p.distinctive_techniques.map((x) => `<span class="chip" title="${esc(Object.entries(x.shares).map(([k, v]) => `${mShort(k)} ${pc(v, 1)}`).join(" · "))}">${esc(x.technique)} · ${pc(x.share)}</span>`).join(" ") : '<span class="muted">none</span>'}</div>
      <div class="k">Typical phase sequences</div><div>${(t.patterns[m] || []).slice(0, 3).map((x) => `<div class="seq">${x.pattern.map(PHASE_DE).join(" → ")} <span class="muted">${x.n}×</span></div>`).join("")}</div>
      <div class="k">Most frequent tool hand-offs</div><div>${(t.bigrams[m] || []).slice(0, 5).map((x) => `<div class="seq">${esc(x.from)} → ${esc(x.to)} <span class="muted">${x.n}×</span></div>`).join("")}</div></div></div>`; }).join("") + `</div>`;
}
function rq2RunTable(d) {
  const t = d.tools, kinds = t.provenance_kinds;
  const rows = [...t.per_run].sort((a, b) => a.bridge.localeCompare(b.bridge) || a.model.localeCompare(b.model));
  return `<table class="results-table"><thead><tr><th>Bridge</th><th>Model</th><th>Tool calls</th>${kinds.map((k) => `<th title="${esc(k.label)}">${esc(k.key)}</th>`).join("")}<th>Measure</th><th>Build</th><th>Validate</th><th>Failed</th></tr></thead><tbody>` +
    rows.map((r) => `<tr class="click" data-run="${esc(r.run_id)}"><td>${esc(bShort(r.bridge))}</td><td><i class="sq" style="background:${modelColor(r.model)}"></i> ${esc(r.label)}</td><td>${r.calls}</td>
      ${kinds.map((k) => `<td>${r.provenance[k.key] || ""}</td>`).join("")}<td>${r.phases.measurement || 0}</td><td>${r.phases.reconstruction || 0}</td><td>${r.phases.validation || 0}</td><td>${r.failed}</td></tr>`).join("") + "</tbody></table>";
}
function rq2Lineage(d) {
  const progs = d.tools.programs.filter((p) => p.provenance === "derived" || p.provenance === "versioned");
  const iter = d.tools.programs.filter((p) => p.provenance === "iterated").length;
  return `<p class="muted">${progs.length} programs were developed from a program of an <b>earlier run</b> or as a new version of an existing tool; ${iter} further programs were iterations within the same run (full list in the CSV).</p>` +
    (progs.length ? `<table class="results-table"><thead><tr><th>Model</th><th>Bridge</th><th>Program</th><th>Derived from</th><th>Similarity</th><th>Method</th><th>Runs ok</th></tr></thead><tbody>` +
    progs.map((p) => `<tr><td><i class="sq" style="background:${modelColor(p.model)}"></i> ${esc(mShort(p.model))}</td><td>${esc(bShort(p.bridge))}</td><td>${esc((p.name || "").slice(0, 70))}</td>
      <td>${esc((p.parent_name || p.parent || "").slice(0, 60))}</td><td>${p.similarity != null ? pc(p.similarity) : ""}</td><td>${esc(p.method)}</td><td>${p.successes}/${p.executions}</td></tr>`).join("") + "</tbody></table>" : "");
}

// ---------------------------------------------------------------- view
const csvLink = (table, label) => `<a class="export" href="api/results/export.csv?table=${table}${RS.exp ? "&experiment=" + encodeURIComponent(RS.exp) : ""}" download>⤓ ${label || "CSV " + table}</a>`;
function cardBlock(title, sub, html, actions = "") {
  return `<div class="card wide-card"><div class="card-head"><h3>${esc(title)}</h3>${sub ? `<span class="muted">${esc(sub)}</span>` : ""}<div class="spacer"></div>${actions}</div><div class="card-body">${html}</div></div>`;
}
function renderResults() {
  const d = RS.data, body = $("#rs-body"); if (!d) return;
  document.querySelectorAll("#rs-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === RS.tab));
  const g = d.geometry;
  $("#rs-meta").innerHTML = `${d.runs.length} reconstructions · ${d.bridges.length} bridges · ${d.models.map((m) => `<span class="chip" style="border-color:${modelColor(m.key)}"><i class="sq" style="background:${modelColor(m.key)}"></i> ${esc(m.label)} (${m.runs})</span>`).join(" ")}`;
  RS.cards = [];
  if (RS.tab === "rq1") {
    const warn = !g.available ? `<div class="banner warn">No RMSE table in data\\results yet. Run <code>Evaluation.bat update</code> (or wait for the monitor, it updates the results when no run is live).</div>` :
      (g.missing.length ? `<div class="banner warn">${g.missing.length} reconstruction(s) have no RMSE table yet (new runs?): <code>Evaluation.bat update</code>; the monitor does this automatically once no run is live.</div>` : "");
    body.innerHTML = warn + `<div class="kpis study-kpis">${rq1Kpis(d)}</div>` +
      cardBlock("RMSE per bridge and model", `whole point cloud vs IFC · ${g.engine}`, rq1Table(d),
        `${csvLink("geometry", "CSV per bridge")}${csvLink("geometry_summary", "CSV summary")}<button class="export" id="rq1-latex">⧉ LaTeX</button>`) +
      ((g.labelled || []).length ? cardBlock("Labelled datasets · mIoU and RMSE", "SemanticBridge (MLS, TLS) · Lee (UAV) · Chun (TLS) · all studies, independent of the selection above",
        `<div id="lab-table">${labTable(d, "mean")}</div>`,
        `<select id="lab-stat"><option value="mean">Mean</option><option value="median">Median</option></select><button class="export" id="lab-latex">⧉ LaTeX</button>`) : "") +
      cardBlock("Full table per reconstruction", "same layout as ifc_cloud_compare / CloudCompare",
        `<div class="cc-pick"><select id="cc-bridge">${g.bridges.map((b) => `<option value="${esc(b)}">${esc(bShort(b))}</option>`).join("")}</select>
         <select id="cc-model">${d.models.map((m) => `<option value="${esc(m.key)}">${esc(m.label)}</option>`).join("")}</select></div><div id="cc-table"></div>`,
        csvLink("cloudcompare", "CSV all tables")) + `<div class="grid" id="rs-grid"></div>`;
    RS.cards = [renderCards($("#rs-grid"), () => rq1Specs(RS.data), "rq1")];
    $("#rq1-latex").onclick = (e) => copyText(rq1Latex(d), e.target);
    if ($("#lab-stat")) {
      $("#lab-stat").onchange = () => { $("#lab-table").innerHTML = labTable(d, $("#lab-stat").value); };
      $("#lab-latex").onclick = (e) => copyText(labLatex(d, $("#lab-stat").value), e.target);
    }
    const showCc = () => { $("#cc-table").innerHTML = ccTable(g.rows.find((r) => r.bridge === $("#cc-bridge").value && r.model === $("#cc-model").value)); };
    $("#cc-bridge").onchange = showCc; $("#cc-model").onchange = showCc; showCc();
  } else if (RS.tab === "rq2") {
    body.innerHTML = `<div class="grid" id="rs-grid"></div>` + rq2Overview(d) +
      `<div class="section-head"><h2>Model profiles</h2><span class="muted">top-3 measurement tools, unique tools and techniques, typical chains</span></div>${rq2Profiles(d)}` +
      cardBlock("Per reconstruction", "tool calls and program provenance per logical run · click to open", rq2RunTable(d), `${csvLink("measurement")}${csvLink("reconstruction")}${csvLink("techniques")}`) +
      cardBlock("Tool lineage", "programs built on earlier programs (code similarity)", rq2Lineage(d), csvLink("programs"));
    RS.cards = [renderCards($("#rs-grid"), () => rq2Specs(RS.data), "rq2")];
    body.querySelectorAll("tr[data-run]").forEach((r) => r.onclick = () => select({ type: "run", id: r.dataset.run }));
  } else if (RS.tab === "text") {
    body.innerHTML = `<div class="banner">Generated from the same numbers as the charts; re-generated whenever a run or the C2M batch changes. Copy into the paper and edit the wording.</div>` +
      d.text.map((b, i) => `<div class="card textblock"><div class="card-head"><span class="chip">${esc(b.section)}</span><h3>${esc(b.title)}</h3><div class="spacer"></div><button class="export" data-copy="${i}">⧉ Copy</button></div><p>${esc(b.text)}</p></div>`).join("") +
      `<button class="ghost" id="copy-all">⧉ Copy all</button>`;
    body.querySelectorAll("[data-copy]").forEach((b) => b.onclick = () => copyText(d.text[+b.dataset.copy].text, b));
    $("#copy-all").onclick = (e) => copyText(d.text.map((b) => `% ${b.section} · ${b.title}\n${b.text}`).join("\n\n"), e.target);
  } else {
    const runs = [...d.runs].sort((a, b) => a.bridge.localeCompare(b.bridge) || a.model.localeCompare(b.model));
    body.innerHTML = cardBlock("Run set", "curated study: primary run + continuations, superseded attempts excluded",
      `<table class="results-table"><thead><tr><th>Bridge</th><th>Model</th><th>Order</th><th>Logical run</th><th>Parts</th><th>In C2M batch</th><th>Flags</th></tr></thead><tbody>` +
      runs.map((r) => `<tr class="click" data-run="${esc(r.run_id)}"><td>${esc(bShort(r.bridge))}</td><td><i class="sq" style="background:${modelColor(r.model)}"></i> ${esc(r.label)}</td><td>${r.order}</td><td><code>${esc(r.run_id.slice(0, 14))}</code></td>
        <td>${r.parts.length}</td><td>${g.rows.find((x) => x.run_id === r.run_id)?.in_c2m ? "yes" : "<b>no</b>"}</td><td>${esc(r.flags.join(", "))}</td></tr>`).join("") + "</tbody></table>") +
      cardBlock("Data sources", "", `<ul><li>Runs: scene journals in <code>data/&lt;scene&gt;/events.jsonl</code> + research capture <code>data/research/runs</code></li><li>Curation: <code>datasets_incoming/**/batch_state.json</code></li>
        <li>Geometry: <code>${esc(g.source)}</code>${g.csv_mtime ? ` (written ${new Date(g.csv_mtime * 1000).toLocaleString()})` : ""}</li><li>Distance-filtered RMSE: CSV columns <code>crop_rmse_d…mm_m</code> or the per-point distances in <code>c2m_results_crops/*.ply</code></li></ul>`) +
      cardBlock("Definitions", "", `<pre class="defs">${esc(d.definitions)}</pre>`);
    body.querySelectorAll("tr[data-run]").forEach((r) => r.onclick = () => select({ type: "run", id: r.dataset.run }));
  }
}
function copyText(text, btn) {
  const done = () => { if (btn) { const t = btn.textContent; btn.textContent = "✓ Copied"; setTimeout(() => (btn.textContent = t), 1400); } };
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text, done)); else fallbackCopy(text, done);
}
function fallbackCopy(text, done) { const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); } catch (e) { /* ignore */ } ta.remove(); done(); }

async function showResults(tab) {
  if (tab) RS.tab = tab;
  $("#crumbs").innerHTML = `Results / <b>${esc({ rq1: "RQ1 · Geometry", rq2: "RQ2 · Tools", text: "Text building blocks", method: "Data & definitions" }[RS.tab])}</b>`;
  if (!RS.data) $("#rs-body").innerHTML = '<p class="muted">Loading results (first call evaluates all runs, can take a minute)…</p>';
  RS.data = await getJSON(`api/results${RS.exp ? "?experiment=" + encodeURIComponent(RS.exp) : ""}`);
  S.models = mergeModels(S.models, RS.data.models.map((m) => m.key));
  $("#rs-exp").innerHTML = `<option value="">All study experiments</option>` + RS.data.experiments.map((e) => `<option value="${esc(e)}" ${e === RS.exp ? "selected" : ""}>${esc(e)}</option>`).join("");
  renderResults();
}
function initResults() {
  document.querySelectorAll("#rs-tabs button").forEach((b) => b.onclick = () => select({ type: "results", name: b.dataset.tab }));
  $("#rs-exp").onchange = (e) => { RS.exp = e.target.value; RS.data = null; showResults(); };
  $("#rs-export").onclick = () => RS.cards.forEach((c, i) => setTimeout(() => c.exportAll(), i * 1500));
}
