"use strict";
// Agent learning & knowledge view: learning/efficiency cards, hierarchical knowledge graph, knowledge evolution graph.
// Loaded after charts.js and before monitor.js' bootstrap code runs; uses its helpers (S, $, esc, pal, th, fmtN, fmtT, kpi,
// renderCards, download, getJSON, select). Data: GET api/knowledge (derived from recorded runs only; see knowledge.py).

const KV = { tab: "learning", K: null, dataset: "", model: "", hiddenDomains: new Set(), hiddenStatus: new Set(), search: "", adhoc: true,
  cross: false, stable: true, depth: 2, expanded: new Set(), collapsed: new Set(), sel: null, H: null, E: { col: 64, x0: 0 }, famCollapsed: new Set(),
  playing: null };
const LEVELS = ["L0 · Knowledge base", "L1 · Capabilities", "L2 · Methods", "L3 · Tool implementations", "L4 · Empirical evidence"];
const STATUS_LABEL = { new: "new", modified: "modified (new version)", reused: "reused", failed: "failed attempt", discarded: "discarded (never succeeded)",
  disabled: "disabled by agent", framework: "framework-provided", acquired: "acquired (≥1 success)", attempted: "attempted only" };
// Same activity scheme everywhere (tokens, actions, runtime). Colour groups: blue = model, green = algorithms, gold = knowledge build-up.
const ACT = [["llm", "LLM only (no tool call)"], ["vision", "Views (visual inspection)"], ["framework", "Framework algorithms"],
  ["agent_tools", "Own tools (execution)"], ["tool_dev", "Tool development"], ["memory", "Memory & planning"], ["other", "Other"]];
const actLabel = (a) => (ACT.find((x) => x[0] === a) || [a, a])[1];

function stColor(st, theme) {
  const C = pal(theme), T = th(theme);
  return { new: C[2], acquired: C[2], modified: C[1], reused: C[0], failed: T.critical, discarded: T.critical, disabled: T.other,
    framework: T.other, attempted: C[4], success: C[2], unused: T.other }[st] || T.other;
}
const ACT_STEP = { llm: 6, vision: 5, framework: 4, agent_tools: 3, tool_dev: 2, memory: 1 };
function actColor(a, theme) {
  if (PALETTE !== "corporate") return a in ACT_STEP ? PALETTES[PALETTE].ramp[ACT_STEP[a]] : th(theme).other;  // gradient: one clear brightness step each
  const C = pal(theme); return { llm: C[0], vision: C[3], framework: C[2], agent_tools: C[5], tool_dev: C[1], memory: C[4], other: th(theme).other }[a] || th(theme).other; }
const actLegendFor = (keys) => ACT.filter(([a]) => keys.includes(a)).map(([a, l]) => `<span><i class="sq" style="background:${actColor(a)}"></i>${esc(l)}</span>`).join("");
function domColor(d, theme) { const ids = (S.kb?.graph.domains || []).map((x) => x.id); return pal(theme)[Math.max(0, ids.indexOf(d)) % 8]; }
function ink(hex) {  // readable text colour on a filled shape
  const v = parseInt(String(hex).slice(1), 16), l = (0.299 * (v >> 16 & 255) + 0.587 * (v >> 8 & 255) + 0.114 * (v & 255)) / 255;
  return l > 0.6 ? "#0d1216" : "#ffffff";
}
function wrap2(text, max) {  // at most two lines, word-wise; only the second line may be shortened
  const words = String(text).split(/\s+/), lines = [""];
  for (const w of words) { const cur = lines[lines.length - 1]; if (!cur || (cur + " " + w).length <= max) lines[lines.length - 1] = cur ? cur + " " + w : w; else lines.push(w); }
  const out = lines.slice(0, 2);
  if (lines.length > 2) out[1] = (out[1] + " " + lines.slice(2).join(" "));
  return out.map((l) => (l.length > max ? l.slice(0, max - 1) + "…" : l));
}
const shortDs = (d) => String(d || "").replace(/_fr_blk$/, "").replace(/^bridge_/, "bridge ");
const shortModel = (m) => (m ? String(m).split("/").pop() : "model n/r");

// ---------------------------------------------------------------- data, filters
function kvRecords() {  // runs that pass the dataset/model filter, up to the selected checkpoint
  return (S.kb?.records || []).filter((r) => r.k <= KV.K && (!KV.dataset || r.dataset === KV.dataset) && (!KV.model || (r.prov_model || "not recorded") === KV.model));
}
function kvRunSet() { return new Set(kvRecords().map((r) => r.k)); }
function trackPasses(t, R) {
  if (KV.hiddenDomains.has(t.domain) || (!KV.adhoc && t.ad_hoc)) return false;
  const nodes = t.nodes.filter((n) => R.has(n.k));
  if (!nodes.length) return false;
  const st = t.state === "acquired" ? null : t.state;
  if (KV.hiddenStatus.size && nodes.every((n) => KV.hiddenStatus.has(n.status)) && (!st || KV.hiddenStatus.has(st))) return false;
  return true;
}
const matches = (n) => KV.search && (String(n.label).toLowerCase().includes(KV.search) || String(n.id).toLowerCase().includes(KV.search));

// ---------------------------------------------------------------- view shell
async function showKnowledge(keep = false) {
  if (!S.kb) $("#kv-meta").innerHTML = '<span class="chip live">Building the knowledge base from the study runs (continuations merged into their run); the first time can take about 30 s …</span>';
  let kb;
  try { kb = await getJSON("api/knowledge"); }
  catch (e) {
    $("#kv-meta").innerHTML = `<span class="chip" style="color:var(--red);border-color:var(--red)">Knowledge data not available (${esc(e.message)}). If the monitor was started before this update, restart it with Evaluation.bat or Start.bat.</span>`;
    return;
  }
  if (keep && S.kb && kb.generated_at === S.kb.generated_at && kb.checkpoint_files.length === S.kb.checkpoint_files.length) return;  // unchanged
  S.kb = kb;
  const N = S.kb.records.length;
  if (KV.K == null || !keep || KV.K > N || KV.followLast) { KV.K = N; KV.followLast = true; }
  $("#crumbs").innerHTML = "<b>Agent learning & knowledge</b>";
  const models = [...new Set(S.kb.records.map((r) => r.prov_model || "not recorded"))], ds = [...new Set(S.kb.records.map((r) => r.dataset))];
  $("#kv-meta").innerHTML = `${N} runs · ${S.kb.checkpoint_files.length} versioned checkpoints on disk · ${S.kb.graph.nodes.length} knowledge nodes · `
    + `<span class="chip" title="Folder with checkpoints, runs.csv, nodes.csv, relations.csv, tool_events.csv, summary.md">${esc(S.kb.storage)}</span>`;
  const sel = (id, opts, cur, all) => { $(id).innerHTML = `<option value="">${all}</option>` + opts.map((o) => `<option ${o === cur ? "selected" : ""}>${esc(o)}</option>`).join(""); };
  sel("#kv-dataset", ds, KV.dataset, "All bridges"); sel("#kv-model", models, KV.model, "All models");
  $("#kv-k").max = Math.max(1, N); $("#kv-k").value = KV.K;
  kvRender();
}
function kvChips() {
  $("#kv-domains").innerHTML = S.kb.graph.domains.map((d) => `<label style="--c:${domColor(d.id)}"><input type="checkbox" data-dom="${d.id}" ${KV.hiddenDomains.has(d.id) ? "" : "checked"}><i></i>${esc(d.label)}</label>`).join("");
  $("#kv-domains").querySelectorAll("input").forEach((i) => i.onchange = () => { i.checked ? KV.hiddenDomains.delete(i.dataset.dom) : KV.hiddenDomains.add(i.dataset.dom); kvRender(); });
  $("#kv-status").innerHTML = ["new", "modified", "reused", "failed", "framework"].map((s) => `<label style="--c:${stColor(s)}"><input type="checkbox" data-st="${s}" ${KV.hiddenStatus.has(s) ? "" : "checked"}><i></i>${esc(s)}</label>`).join("");
  $("#kv-status").querySelectorAll("input").forEach((i) => i.onchange = () => { i.checked ? KV.hiddenStatus.delete(i.dataset.st) : KV.hiddenStatus.add(i.dataset.st); kvRender(); });
}
function kvRender() {
  if (!S.kb) return;
  kvChips();
  const rec = S.kb.records[KV.K - 1];
  $("#kv-k-label").innerHTML = rec ? `as of checkpoint <b>#${KV.K}</b> · ${esc(shortDs(rec.dataset))} · ${esc(shortModel(rec.prov_model))}${rec.live ? ' · <span class="chip live">live, provisional</span>' : ""}` : "no runs";
  document.querySelectorAll("#kv-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === KV.tab));
  document.querySelectorAll(".kv-pane").forEach((p) => p.hidden = p.dataset.pane !== KV.tab);
  kvKpis();
  kvDetail();  // sets the drawer width first, the graphs then use the remaining width
  if (KV.tab === "learning") kvLearning();
  if (KV.tab === "graph") kgDraw();
  if (KV.tab === "evolution") evDraw();
  if (KV.tab === "data") kvData();
  if (KV.tab === "explained") kxShow();
}
function kvKpis() {
  const R = kvRecords(), last = R[R.length - 1], kb = S.kb, sat = kb.saturation.fit, sw = kb.pareto.sweet_spot;
  const sum = (k) => R.reduce((s, r) => s + (r[k] || 0), 0), tok = R.filter((r) => r.tokens_total != null);
  $("#kv-kpis").innerHTML = [
    kpi("Runs in view", R.length), kpi("Capability domains", last ? last.capabilities_cumulative : 0), kpi("Methods", last ? last.methods_cumulative : 0),
    kpi("Acquired agent tools", last ? last.tools_acquired_cumulative : 0), kpi("New / modified tools", `${sum("tools_new")} / ${sum("tools_modified")}`),
    kpi("Reused / failed", `${sum("tools_reused")} / ${sum("tools_failed")}`),
    kpi(`LLM tokens (${tok.length} recorded runs)`, tok.length ? fmtN(tok.reduce((s, r) => s + r.tokens_total, 0), "tok") : "n/a"),
    kpi("Knowledge saturation (pooled)", sat ? `${Math.round(100 * Math.min(sat.saturation, 9.99))} %` : "n/a"), kpi("Pareto sweet spot", sw ? `#${sw}` : "n/a"),
  ].join("");
  const lanes = kb.lanes || [], rho = (x) => (x ? `${x.rho >= 0 ? "+" : ""}${x.rho.toFixed(2)} <span class="muted">p ${x.p.toFixed(2)}</span>` : "n/a");
  $("#kv-summary").innerHTML = kb.summary.map((l) => `<li>${esc(l)}</li>`).join("") + (lanes.length ? `</ul>
    <div class="table-wrap"><table class="study-table"><thead><tr><th>Sequence (agent · study)</th><th>Bridges</th><th>New tools</th><th>Reuses</th>
    <th>New tools/bridge early → late</th><th>Saturation</th><th>ρ new tools</th><th>ρ tokens</th><th>ρ C2M RMSE</th></tr></thead><tbody>` +
    lanes.map((l) => `<tr><td>${esc(l.label)}</td><td>${l.runs.length}</td><td>${l.tools_new}</td><td>${l.tools_reused}</td>
      <td>${l.growth ? `${l.growth.early_mean.toFixed(1)} → ${l.growth.recent_mean.toFixed(1)}` : "n/a"}</td>
      <td>${l.saturation != null ? Math.round(100 * Math.min(l.saturation, 9.99)) + " %" : "n/a"}</td>
      <td>${rho(l.trends.tools_new)}</td><td>${rho(l.trends.tokens_total)}</td><td>${rho(l.trends.q_c2m_rmse_m)}</td></tr>`).join("") +
    `</tbody></table></div><p class="note">ρ = Spearman correlation with the bridge position in the agent's own sequence of that study (continuations merged).</p><ul>` : "");
}

// ---------------------------------------------------------------- 1. learning & efficiency cards
function kvSpecs() {
  const R = kvRecords(), C = pal(), T = th(), X = { min: 0.5, max: Math.max(1.5, (R[R.length - 1]?.k || 1) + 0.5) };
  const bar = (r) => ({ label: `#${r.k}`, sub: shortDs(r.dataset), full: `#${r.k} ${r.dataset} · ${r.run_id}` }), RUN = { xLabel: "Run" };
  const line = (id, title, unit, series, extra = {}) => ({ id, title, unit, kind: "line", height: 220, xKind: "k", left: 80, X, series, ...extra });
  const anyTok = R.some((r) => r.tokens_by_activity), tokActs = ACT.map(([a]) => a).filter((a) => R.some((r) => (r.tokens_by_activity || {})[a]));
  const actLegend = actLegendFor(ACT.map(([a]) => a).filter((a) => a !== "llm"));
  const typeAct = {};
  for (const r of R) for (const f of r.token_type_activity || []) { const key = f.source + "|" + f.target; typeAct[key] = (typeAct[key] || 0) + f.value; }
  const flows = Object.entries(typeAct).map(([k, v]) => ({ source: k.split("|")[0], target: k.split("|")[1], value: v }));
  const par = kvPareto(R), satFit = S.kb.saturation.fit;
  const q = S.kb.pareto.quality_key, qUnit = q === "q_c2m_rmse_m" ? "m" : "%";
  return [
    { id: "kv_tokens", group: "res", title: "Tokens per run", kind: "bars", stacked: true, height: 250, unit: "tok", ...RUN, yLabel: "Tokens",
      subtitle: "All tokens are LLM tokens, split by what the request led to. n/a: not recorded.", legendHtml: actLegendFor(tokActs),
      bars: R.map((r) => ({ ...bar(r), values: anyTok && r.tokens_by_activity ? tokActs.map((a) => ({ value: r.tokens_by_activity[a] || 0, color: actColor(a) })) : [{ value: null }] })),
      message: "No token usage recorded for these runs." },
    { id: "kv_token_flow", group: "res", title: "Token flow", kind: "sankey", height: 260, flows, columns: ["type:", "act:"],
      subtitle: "Token type (left) and what it was used for (right), summed over the runs in view.",
      message: "No token usage recorded for these runs.",
      label: (id) => id.startsWith("act:") ? actLabel(id.slice(4)) : id.slice(5),
      color: (id, theme) => id.startsWith("act:") ? actColor(id.slice(4), theme) : pal(theme)[{ "Uncached input": 6, "Cached input": 3, "Output": 0 }[id.slice(5)] ?? 0] },
    { id: "kv_runtime", group: "res", title: "Runtime per run", kind: "bars", stacked: true, height: 240, unit: "", legendHtml: actLegend, ...RUN, yLabel: "Minutes",
      subtitle: "Tool-call durations by activity.",
      bars: R.map((r) => ({ ...bar(r), values: ACT.map(([a]) => ({ value: (r.activity_seconds[a] || 0) / 60, color: actColor(a) })) })) },
    { id: "kv_cost", group: "res", title: R.some((r) => r.cost != null) ? "Cost per run" : "Model decisions per run", kind: "bars", height: 240, unit: "", ...RUN,
      yLabel: R.some((r) => r.cost != null) ? "Cost [USD]" : "Decisions",
      subtitle: R.some((r) => r.cost != null) ? "Recorded or estimated from model_prices.json." : "No cost recorded; prices can be set in model_prices.json.",
      bars: R.map((r) => ({ ...bar(r), values: [{ value: R.some((x) => x.cost != null) ? r.cost : r.agent_decisions, color: C[1] }] })) },
    line("kv_quality", "Reconstruction quality", "%", [
      { name: "Scan points ≤ 50 mm (final)", points: R.filter((r) => r.q_within_50mm != null).map((r) => [r.k, r.q_within_50mm]), color: C[0] },
      { name: "Model surface supported by scan", points: R.filter((r) => r.q_supported_share != null).map((r) => [r.k, r.q_supported_share]), color: C[2] }],
      { yMax: 0.0001, yLabel: "Share", group: "q",
      subtitle: "Last evaluated checkpoint per run. Compare runs on the same bridge." }),
    line("kv_c2m", "Geometric deviation", "m", [{ name: "C2M RMSE", points: R.filter((r) => r.q_c2m_rmse_m != null).map((r) => [r.k, r.q_c2m_rmse_m]), color: C[1] },
      { name: "M2C RMSE", points: R.filter((r) => r.q_m2c_rmse_m != null).map((r) => [r.k, r.q_m2c_rmse_m]), color: C[6] }], { yLabel: "RMSE", group: "q" }),
    { id: "kv_tools", group: "know", title: "Tool development", kind: "bars", stacked: true, height: 240, unit: "", ...RUN, yLabel: "Tools",
      legendHtml: ["new", "modified", "reused", "failed"].map((s) => `<span><i class="sq" style="background:${stColor(s)}"></i>${esc(STATUS_LABEL[s])}</span>`).join("")
        + `<span><i class="sq" style="background:${T.other}"></i>disabled</span>`,
      bars: R.map((r) => ({ ...bar(r), values: [["tools_new", "new"], ["tools_modified", "modified"], ["tools_reused", "reused"], ["tools_failed", "failed"], ["tools_disabled", "disabled"]]
        .map(([k, s]) => ({ value: r[k], color: stColor(s) })) })) },
    line("kv_growth", "Knowledge growth", "", [
      { name: "Acquired agent tools (cumulative)", points: R.map((r) => [r.k, r.tools_acquired_cumulative]), color: C[2], step: true, extendTo: X.max },
      { name: "Methods (cumulative)", points: R.map((r) => [r.k, r.methods_cumulative]), color: C[6], step: true, extendTo: X.max },
      { name: "Capability domains (cumulative)", points: R.map((r) => [r.k, r.capabilities_cumulative]), color: C[3], step: true, extendTo: X.max },
      ...(satFit ? [{ name: `Saturation fit K = ${satFit.K.toFixed(0)} (R² ${satFit.r2.toFixed(2)})`, points: satFit.curve.filter((p) => p[0] <= X.max), color: C[2], dash: [5, 4], markers: false, width: 1.4 }] : [])],
      { yLabel: "Count", group: "know", subtitle: S.kb.saturation.growth ? `New tools per run: ${S.kb.saturation.growth.early_mean.toFixed(1)} early, ${S.kb.saturation.growth.recent_mean.toFixed(1)} recent. Dashed: saturation fit.` : "Dashed: saturation fit." }),
    { id: "kv_memory", group: "know", title: "Memory usage", kind: "bars", stacked: true, height: 240, unit: "", ...RUN, yLabel: "Calls",
      legendHtml: [["Long-term tool memory (recall)", C[0]], ["Working memory (own results)", C[6]], ["Knowledge writes (plan, decisions, findings)", C[3]]]
        .map(([n, c]) => `<span><i class="sq" style="background:${c}"></i>${esc(n)}</span>`).join(""),
      bars: R.map((r) => ({ ...bar(r), values: [{ value: r.memory_repo_recall, color: C[0] }, { value: r.memory_working, color: C[6] }, { value: r.memory_writes, color: C[3] }] })) },
    { id: "kv_dependence", group: "dep", title: "Agent actions by purpose", kind: "bars", stacked: true, height: 240, unit: "%", legendHtml: actLegend, ...RUN, yLabel: "Share of actions",
      subtitle: "What each agent decision was spent on.",
      bars: R.map((r) => { const tot = Object.values(r.activity_actions).reduce((a, b) => a + b, 0) || 1; return { ...bar(r), values: ACT.map(([a]) => ({ value: (r.activity_actions[a] || 0) / tot, color: actColor(a) })) }; }) },
    line("kv_dep_share", "Delegation and LLM time", "%", [
      { name: "Agent-developed tools among local algorithm calls", points: R.filter((r) => r.agent_tool_share_of_local != null).map((r) => [r.k, r.agent_tool_share_of_local]), color: C[4] },
      { name: "LLM latency share of compute time (recorded runs)", points: R.filter((r) => r.llm_time_share != null).map((r) => [r.k, r.llm_time_share]), color: C[1] }], { yMax: 0.0001, yLabel: "Share", group: "dep" }),
    line("kv_dep_line", "Decisions per local call", "", [
      { name: "Agent decisions per local call", points: R.filter((r) => r.local_algorithm_calls).map((r) => [r.k, r.agent_decisions / r.local_algorithm_calls]), color: C[0] }],
      { yLabel: "Decisions per call", group: "dep", subtitle: R.some((r) => r.tokens_per_local_call != null) ? `Tokens per local call (recorded runs): ${R.filter((r) => r.tokens_per_local_call != null).map((r) => `#${r.k} ${fmtN(r.tokens_per_local_call, "tok")}`).join(" · ")}` : "Tokens per local call: not recorded for these runs" }),
    { id: "kv_pareto", group: "sweet", title: "Pareto analysis", kind: "scatter", height: 320, wide: true,
      subtitle: `Size: tools available at run start. Dashed line: Pareto front. ◆ sweet spot (${par.method || "n/a"}). Cost: ${par.cprov}.`,
      xUnit: par.cunit, yUnit: qUnit, xLabel: par.clabel, yLabel: par.qlabel, yZero: false, maxLabels: 30,
      lines: par.front.length > 1 ? [{ points: par.front.map((p) => [p.x, p.y]), color: C[2], width: 1.6, dash: [4, 3] }] : [],
      points: par.pts.map((p) => ({ x: p.x, y: p.y, r: p.knowledge + 1, label: `#${p.k}${p.k === par.sweet ? " ◆" : ""}`, showLabel: true,
        color: p.k === par.sweet ? C[3] : p.front ? C[2] : th().other, rec: p.rec })),
      tip: (p) => `<b>#${p.rec.k} ${esc(p.rec.dataset)}</b><br>${esc(par.clabel)}: ${fmtN(p.x, par.cunit)} · ${esc(par.qlabel)}: ${fmtN(p.y, qUnit)}<br>${p.r - 1} tools available at start · ${p.rec.components} components` },
    { id: "kv_knowledge_q", group: "sweet", title: "Quality vs knowledge", kind: "scatter", height: 270, xLabel: "Tools available at run start", yLabel: "Share of points", xUnit: "", yUnit: "%", yZero: false,
      points: R.filter((r) => r.q_within_50mm != null).map((r) => ({ x: r.tools_available_at_start, y: r.q_within_50mm, color: domColorByDs(r.dataset), label: `#${r.k}`, showLabel: true, rec: r })),
      tip: (p) => `<b>#${p.rec.k} ${esc(p.rec.dataset)}</b><br>${p.x} tools available · ${fmtN(p.y, "%")} ≤ 50 mm` },
    { id: "kv_knowledge_c", group: "sweet", title: "Cost vs knowledge", kind: "scatter", height: 270, xLabel: "Tools available at run start", xUnit: "",
      yLabel: R.some((r) => r.tokens_per_component != null) ? "Tokens per component" : "Runtime per component [s]", yUnit: R.some((r) => r.tokens_per_component != null) ? "tok" : "",
      points: R.map((r) => ({ x: r.tools_available_at_start, y: R.some((q) => q.tokens_per_component != null) ? r.tokens_per_component : r.runtime_per_component_s, color: domColorByDs(r.dataset), label: `#${r.k}`, showLabel: true, rec: r })),
      tip: (p) => `<b>#${p.rec.k} ${esc(p.rec.dataset)}</b><br>${p.x} tools available · ${fmtN(p.y, "")} per component` },
  ];
}
function domColorByDs(d, theme) { const ds = [...new Set(S.kb.records.map((r) => r.dataset))]; return pal(theme)[ds.indexOf(d) % 8]; }
function kvPareto(R) {  // recomputed for the filtered runs (same definition as knowledge.pareto)
  const P = S.kb.pareto, qk = P.quality_key, ck = P.cost_key, lowerQ = qk === "q_c2m_rmse_m";
  const pts = R.filter((r) => r[ck] != null && r[qk] != null).map((r) => ({ k: r.k, x: r[ck], y: r[qk], knowledge: r.tools_available_at_start, rec: r }));
  const better = (a, b) => lowerQ ? a.y <= b.y : a.y >= b.y;
  for (const p of pts) p.front = !pts.some((o) => o !== p && o.x <= p.x && better(o, p) && (o.x < p.x || o.y !== p.y));
  const front = pts.filter((p) => p.front).sort((a, b) => a.x - b.x);
  let sweet = null, method = null;
  if (front.length >= 3) {
    const c0 = front[0].x, c1 = front[front.length - 1].x, ys = front.map((p) => p.y), q0 = Math.min(...ys), q1 = Math.max(...ys);
    const n = (p) => [(p.x - c0) / ((c1 - c0) || 1), (p.y - q0) / ((q1 - q0) || 1)], a = n(front[0]), b = n(front[front.length - 1]);
    const d = (p) => { const [x, y] = n(p); return Math.abs((b[1] - a[1]) * x - (b[0] - a[0]) * y + b[0] * a[1] - b[1] * a[0]); };
    sweet = front.slice(1, -1).reduce((m, p) => (d(p) > d(m) ? p : m), front[1]).k; method = "knee of the front";
  } else if (front.length) {
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y), sg = lowerQ ? -1 : 1;
    const u = (p) => sg * (p.y - Math.min(...ys)) / ((Math.max(...ys) - Math.min(...ys)) || 1) - (p.x - Math.min(...xs)) / ((Math.max(...xs) - Math.min(...xs)) || 1);
    sweet = front.reduce((m, p) => (u(p) > u(m) ? p : m), front[0]).k; method = "best normalised quality − cost on the front";
  }
  return { pts, front, sweet, method, clabel: P.cost_label, qlabel: P.quality_label, cprov: P.cost_provenance, cunit: ck === "tokens_total" ? "tok" : "" };
}
const KV_GROUPS = [["res", "Resources", "LLM tokens, runtime and cost"], ["q", "Reconstruction quality", "independent monitor evaluation"],
  ["know", "Tools and knowledge", "development, growth and memory"], ["dep", "Model vs local algorithms", "what the agent decisions were spent on"],
  ["sweet", "Sweet spot", "quality, knowledge and cost together"]];
function kvLearning() {
  const host = $("#kv-cards");
  host.className = "";
  host.innerHTML = KV_GROUPS.map(([g, t, s]) => `<div class="section-head"><h2>${esc(t)}</h2><span class="muted">${esc(s)}</span></div><div class="grid" data-group="${g}"></div>`).join("");
  const parts = KV_GROUPS.map(([g]) => renderCards(host.querySelector(`[data-group="${g}"]`), () => kvSpecs().filter((c) => c.group === g), "knowledge"));
  S.kvCards = { cards: parts.flatMap((p) => p.cards), draw: () => parts.forEach((p) => p.draw()), exportAll: () => parts.forEach((p, i) => setTimeout(() => p.exportAll(), i * 1500)) };
  const R = kvRecords();
  $("#kv-table").innerHTML = `<table><tr><th>#</th><th>Run</th><th>Bridge</th><th>Model · source</th><th>Harness · config</th><th>Status</th><th>Runtime</th><th>Tokens</th><th>Cost</th>
    <th>≤ 50 mm</th><th>C2M</th><th>Comp.</th><th>Tools new/mod/reused/failed</th><th>Memory recall/work/write</th><th>Local share</th><th>Tools at start</th></tr>` +
    R.map((r) => `<tr class="click" data-run="${esc(r.run_id)}"><td>${r.k}</td><td>${esc(r.run_id.replace("hist-", "").slice(0, 18))}</td><td>${esc(shortDs(r.dataset))}</td>
      <td>${esc(shortModel(r.prov_model))} <span class="muted">${esc(r.prov_model_source)}</span></td><td>${esc(r.prov_harness || "n/a")} · ${esc(r.prov_configuration)}</td>
      <td>${r.live ? '<span class="chip live">live</span>' : esc(r.status)}</td><td>${fmtT(r.duration_s)}</td><td>${r.tokens_total == null ? "n/a" : fmtN(r.tokens_total, "tok")}</td>
      <td>${r.cost == null ? "n/a" : "$" + r.cost.toFixed(2)}</td><td>${fmtN(r.q_within_50mm, "%")}</td><td>${fmtN(r.q_c2m_rmse_m, "m")}</td><td>${r.components}</td>
      <td>${r.tools_new}/${r.tools_modified}/${r.tools_reused}/${r.tools_failed}</td><td>${r.memory_repo_recall}/${r.memory_working}/${r.memory_writes}</td>
      <td>${fmtN(r.local_share, "%")}</td><td>${r.tools_available_at_start}</td></tr>`).join("") + "</table>";
  $("#kv-table").querySelectorAll("tr[data-run]").forEach((tr) => tr.onclick = () => select({ type: "run", id: tr.dataset.run }));
}

// ---------------------------------------------------------------- 2. hierarchical knowledge graph (SVG, semantic zoom)
const KG = { rowH: 118, top: 74, minW: { 0: 220, 1: 168, 2: 138, 3: 30, 4: 18 }, gap: 34 };
function kgModel() {
  const kb = S.kb, R = kvRunSet(), Kl = KV.stable ? kb.records.length : KV.K;
  const Rl = KV.stable ? new Set(kb.records.filter((r) => (!KV.dataset || r.dataset === KV.dataset) && (!KV.model || (r.prov_model || "not recorded") === KV.model)).map((r) => r.k)) : R;
  const tracks = Object.fromEntries(kb.evolution.tracks.map((t) => [t.tool_id, t]));
  const byId = Object.fromEntries(kb.graph.nodes.map((n) => [n.id, n]));
  const leafOk = (n, runs) => {
    if (KV.hiddenDomains.has(n.domain)) return false;
    if (n.kind === "tool") { const t = tracks[n.tool_id]; return t && trackPasses(t, runs); }
    if (n.kind === "framework") return !KV.hiddenStatus.has("framework") && n.runs.some((k) => runs.has(k));
    if (n.kind === "evidence") { if (!runs.has(n.runs[0])) return false; const p = byId[n.parent]; return leafOk(p, runs) && !(KV.hiddenStatus.has(n.status) && n.status !== "framework"); }
    return true;
  };
  const kids = {};
  for (const n of kb.graph.nodes) if (n.parent) (kids[n.parent] = kids[n.parent] || []).push(n);
  const order = (a, b) => a.first_k - b.first_k || String(a.label).localeCompare(String(b.label));
  const domIdx = Object.fromEntries(kb.graph.domains.map((d, i) => [d.id, i]));
  const visibleAt = (runs) => {  // ids that exist under the filters for this run set (inner nodes need a visible leaf)
    const ok = new Set();
    const walk = (n) => { const ch = (kids[n.id] || []).filter((c) => walk(c)); const self = n.level >= 3 ? leafOk(n, runs) : (n.level === 0 || ch.length > 0); if (self) ok.add(n.id); return self; };
    walk(byId.kb);
    return ok;
  };
  const layoutSet = visibleAt(Rl), shownSet = visibleAt(R);
  if (KV.search) for (const n of kb.graph.nodes) if (matches(n) && shownSet.has(n.id)) { let p = n.parent; while (p) { KV.expanded.add(p); p = byId[p].parent; } }
  const open = (n) => KV.expanded.has(n.id) || (n.level < KV.depth && !KV.collapsed.has(n.id));
  const children = (n) => (kids[n.id] || []).filter((c) => layoutSet.has(c.id)).sort(n.level === 0 ? (a, b) => domIdx[a.domain] - domIdx[b.domain] : order);
  const W = {}, pos = {};
  const width = (n) => { const ch = open(n) ? children(n) : []; W[n.id] = Math.max(KG.minW[n.level], ch.reduce((s, c) => s + width(c) + (n.level === 0 ? KG.gap : 0), 0)); return W[n.id]; };
  width(byId.kb);
  const assign = (n, left) => {
    pos[n.id] = { x: left + W[n.id] / 2, y: KG.top + n.level * KG.rowH };
    const ch = open(n) ? children(n) : [];
    let s = left + (W[n.id] - ch.reduce((a, c) => a + W[c.id] + (n.level === 0 ? KG.gap : 0), 0)) / 2 + (n.level === 0 ? KG.gap / 2 : 0);
    for (const c of ch) { assign(c, s); s += W[c.id] + (n.level === 0 ? KG.gap : 0); }
  };
  assign(byId.kb, 0);
  const nodes = Object.keys(pos).filter((id) => shownSet.has(id) && byId[id].first_k <= KV.K).map((id) => byId[id]);
  const hiddenKids = (n) => (kids[n.id] || []).filter((c) => shownSet.has(c.id) && c.first_k <= KV.K && !pos[c.id]).length;
  const bands = kb.graph.domains.filter((d) => pos["cap:" + d.id]).map((d) => ({ ...d, x0: pos["cap:" + d.id].x - W["cap:" + d.id] / 2, x1: pos["cap:" + d.id].x + W["cap:" + d.id] / 2 }));
  return { nodes, pos, W, byId, hiddenKids, bands, width: W.kb, height: KG.top + 4 * KG.rowH + 90, tracks };
}
function kgFit(m, w, h) { const s = Math.min(1.6, (w - 170) / (m.width + 40)), sy = Math.min(1.5, Math.max(0.7, (h - 20) / m.height)); return { s, sy, tx: 160 + Math.max(0, (w - 170 - m.width * s) / 2), ty: 8 }; }
function kgSvg(m, view, w, h, theme, exportMode = false) {
  const T = th(theme), C = pal(theme), { s, tx, ty } = view, sy = view.sy || s, X = (x) => tx + x * s, Y = (y) => ty + y * sy;
  const maxDev = Math.max(1, ...m.nodes.filter((n) => n.kind === "tool").map((n) => (n.metrics.dev_tokens ?? n.metrics.dev_effort ?? 0)));
  const useTok = m.nodes.some((n) => n.kind === "tool" && n.metrics.dev_tokens != null);
  const sel = KV.sel?.kind === "node" ? KV.sel.id : null, anc = new Set();
  if (sel) { let p = sel; while (p) { anc.add(p); p = m.byId[p]?.parent; } }
  const dim = (n) => KV.search && !matches(n) ? 0.22 : 1;
  let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" font-family="Inter, Segoe UI, sans-serif">
    <rect width="${w}" height="${h}" fill="${T.bg}"/><defs><linearGradient id="kg0" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${C[0]}"/><stop offset="1" stop-color="${C[6]}"/></linearGradient></defs>`;
  // domain bands (horizontal axis)
  m.bands.forEach((b, i) => {
    const x0 = X(b.x0), x1 = X(b.x1), col = domColor(b.id, theme);
    out += `<rect x="${x0}" y="${Y(KG.top + KG.rowH * 0.55)}" width="${Math.max(0, x1 - x0)}" height="${Math.max(0, Y(m.height - 40) - Y(KG.top + KG.rowH * 0.55))}" rx="10" fill="${col}" fill-opacity="${i % 2 ? 0.05 : 0.08}"/>`;
    out += `<rect x="${x0}" y="${Y(KG.top + KG.rowH * 0.55)}" width="${Math.max(0, x1 - x0)}" height="3" fill="${col}" fill-opacity=".7"/>`;
  });
  // edges (tree; ordered layout => no crossings)
  for (const n of m.nodes) {
    if (!n.parent || !m.pos[n.parent]) continue;
    const a = m.pos[n.parent], b = m.pos[n.id], hi = anc.has(n.id) && anc.has(n.parent);
    const ym = (Y(a.y) + Y(b.y)) / 2;
    out += `<path d="M${X(a.x)},${Y(a.y) + 12} C${X(a.x)},${ym} ${X(b.x)},${ym} ${X(b.x)},${Y(b.y) - 10}" fill="none" stroke="${hi ? C[0] : T.axis}" stroke-opacity="${hi ? 0.95 : 0.45 * Math.min(dim(n), 1)}" stroke-width="${hi ? 2.2 : 1.1}"/>`;
  }
  // cross-links (recorded relations only)
  if (KV.cross || sel) for (const e of S.kb.graph.edges) {
    if (e.k > KV.K || !m.pos[e.source] || !m.pos[e.target] || (!KV.cross && e.source !== sel && e.target !== sel)) continue;
    const a = m.pos[e.source], b = m.pos[e.target], col = e.kind === "combined" ? C[6] : C[3];
    const mx = (X(a.x) + X(b.x)) / 2, my = Math.min(Y(a.y), Y(b.y)) - 30 - Math.abs(X(a.x) - X(b.x)) * 0.08;
    out += `<path d="M${X(a.x)},${Y(a.y)} Q${mx},${my} ${X(b.x)},${Y(b.y)}" fill="none" stroke="${col}" stroke-width="1.4" stroke-dasharray="4 3" stroke-opacity=".75"><title>${esc(e.kind)}: ${esc(e.evidence)}</title></path>`;
  }
  // nodes
  for (const n of m.nodes) {
    const p = m.pos[n.id], x = X(p.x), y = Y(p.y), o = dim(n), hid = m.hiddenKids(n), isSel = n.id === sel, ring = isSel ? `stroke="${T.strong}" stroke-width="2.4"` : `stroke="${T.bg}" stroke-width="1.5"`;
    const col = n.kind === "evidence" ? stColor(n.status === "framework" ? "framework" : n.outcome === "success" ? n.status : "failed", theme) : stColor(n.status, theme);
    out += `<g data-id="${esc(n.id)}" opacity="${o}" style="cursor:pointer">`;
    if (n.level === 0) {
      out += `<circle cx="${x}" cy="${y}" r="24" fill="url(#kg0)" ${ring}/><text x="${x}" y="${y + 1}" fill="${ink(C[0])}" font-size="12" font-weight="700" text-anchor="middle" dominant-baseline="middle">KB</text>
        <text x="${x}" y="${y - 34}" fill="${T.strong}" font-size="13" font-weight="600" text-anchor="middle">Agent knowledge base · checkpoint #${KV.K}</text>`;
    } else if ((n.level === 2 && m.W[n.id] * s < 104 || n.level === 1 && m.W[n.id] * s < 120) && !exportMode) {  // narrow: dot + full slanted label instead of a clipped pill
      const dc = domColor(n.domain, theme);
      out += `<circle cx="${x}" cy="${y}" r="${n.level === 1 ? 10 : 7}" fill="${n.level === 1 ? dc : T.bg}" stroke="${isSel ? T.strong : dc}" stroke-width="${isSel ? 3 : 2.2}"/><circle cx="${x}" cy="${y}" r="3" fill="${stColor(n.status, theme)}"/>
        <text x="${x + 6}" y="${y + 16}" fill="${T.text}" font-size="10.5" font-weight="500" transform="rotate(35 ${x + 6} ${y + 16})">${esc(String(n.label).slice(0, 30))}</text>`;
    } else if (n.level <= 2) {
      const bw = Math.min(KG.minW[n.level] - 10, Math.max(64, m.W[n.id] * s - 8)), dc = domColor(n.domain, theme);
      const cw = n.level === 1 ? 6.6 : 5.9, lines = wrap2(n.label, Math.max(4, Math.floor((bw - 18) / cw))), bh = (n.level === 1 ? 20 : 16) + 12 * (lines.length - 1) + (n.level === 1 ? 8 : 6);
      out += `<rect x="${x - bw / 2}" y="${y - bh / 2}" width="${bw}" height="${bh}" rx="${bh / 2}" fill="${n.level === 1 ? dc : T.bg}" fill-opacity="${n.level === 1 ? 0.92 : 1}" stroke="${isSel ? T.strong : dc}" stroke-width="${isSel ? 2.4 : 1.6}"/>
        <circle cx="${x - bw / 2 + bh / 2}" cy="${y}" r="4" fill="${stColor(n.status, theme)}" stroke="${n.level === 1 ? "#fff" : T.bg}" stroke-width="1"/>
        <text x="${x + 5}" y="${y + 1 - 6 * (lines.length - 1)}" fill="${n.level === 1 ? ink(dc) : T.text}" font-size="${n.level === 1 ? 11.5 : 10.5}" font-weight="${n.level === 1 ? 600 : 500}" text-anchor="middle" dominant-baseline="middle">${lines.map((l, i) => `<tspan x="${x + 5}" dy="${i ? 12 : 0}">${esc(l)}</tspan>`).join("")}</text>`;
      if (n.level === 2 && bw >= 112) out += `<text x="${x}" y="${y + bh / 2 + 11}" fill="${T.muted}" font-size="9.5" text-anchor="middle">${n.metrics.agent_tools || 0} agent · ${n.metrics.framework_ops || 0} framework</text>`;
    } else if (n.level === 3) {
      const v = n.kind === "tool" ? (n.metrics.dev_tokens ?? n.metrics.dev_effort ?? 0) : 0, r = n.kind === "tool" ? 5 + 9 * Math.sqrt(v / maxDev) : 6;
      out += n.kind === "framework" ? `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" transform="rotate(45 ${x} ${y})" fill="${col}" ${ring}/>`
        : `<circle cx="${x}" cy="${y}" r="${r}" fill="${n.status === "discarded" ? T.bg : col}" ${n.status === "discarded" ? `stroke="${col}" stroke-width="2"` : ring}/>`;
      if (n.ad_hoc) out += `<circle cx="${x}" cy="${y}" r="1.8" fill="${T.bg}"/>`;
      if (s * KG.minW[3] >= 14 || exportMode) {
        const t = String(n.label).slice(0, 22);
        out += `<text x="${x + 4}" y="${y + r + 8}" fill="${T.text}" font-size="10" transform="rotate(38 ${x + 4} ${y + r + 8})">${esc(t)}</text>`;
      }
    } else {
      out += `<rect x="${x - 4.5}" y="${y - 4.5}" width="9" height="9" rx="2" fill="${col}" ${ring}/>`;
      if (s * KG.minW[4] >= 22) out += `<text x="${x + 3}" y="${y + 10}" fill="${T.muted}" font-size="9" transform="rotate(50 ${x + 3} ${y + 10})">#${n.runs[0]}</text>`;
    }
    const bx = (n.level === 1 && m.W[n.id] * s >= 120) || (n.level === 2 && m.W[n.id] * s >= 104) ? Math.min(KG.minW[n.level] - 12, Math.max(60, m.W[n.id] * s - 10)) / 2 : 9;
    if (hid && (n.level <= 2 || s * KG.minW[n.level] >= 22)) out += `<g data-toggle="${esc(n.id)}"><circle cx="${x + bx}" cy="${y - (n.level <= 2 ? 12 : 9)}" r="8.5" fill="${C[0]}"/>
      <text x="${x + bx}" y="${y - (n.level <= 2 ? 12 : 9) + 0.5}" fill="${ink(C[0])}" font-size="8.5" font-weight="700" text-anchor="middle" dominant-baseline="middle">+${hid > 99 ? "99" : hid}</text></g>`;
    out += `<title>${esc(n.label)} · ${esc(LEVELS[n.level])}${n.status ? " · " + esc(STATUS_LABEL[n.status] || n.status) : ""}${hid ? ` · ${hid} hidden children (click +)` : ""}</title></g>`;
  }
  // fixed axes: level gutter (left) and domain labels (top)
  out += `<rect x="0" y="0" width="150" height="${h}" fill="${T.bg}" fill-opacity=".94"/><line x1="150" y1="0" x2="150" y2="${h}" stroke="${T.grid}"/>`;
  LEVELS.forEach((l, i) => { const y = Y(KG.top + i * KG.rowH); if (y > -10 && y < h + 10) out += `<text x="12" y="${y - 5}" fill="${T.strong}" font-size="11" font-weight="600">${esc(l.split(" · ")[0])}</text><text x="12" y="${y + 10}" fill="${T.muted}" font-size="10.5">${esc(l.split(" · ")[1])}</text>
    <line x1="150" y1="${y}" x2="${w}" y2="${y}" stroke="${T.grid}" stroke-dasharray="2 5"/>`; });
  out += `<text x="12" y="${h - 12}" fill="${T.muted}" font-size="11">Abstraction level</text>`;
  if (false) m.bands.forEach((b) => { const x0 = Math.max(156, X(b.x0)), x1 = X(b.x1); if (x1 - x0 > 40) out += `<text x="${(x0 + x1) / 2}" y="${Math.max(16, Y(KG.top + KG.rowH * 0.55) - 8)}" fill="${domColor(b.id, theme)}" font-size="10.5" font-weight="600" text-anchor="middle">${esc(b.label.slice(0, Math.floor((x1 - x0) / 6.5)))}</text>`; });
  out += `<text x="${w - 12}" y="16" fill="${T.muted}" font-size="11" text-anchor="end">Knowledge domains</text></svg>`;
  return out;
}
function kgDraw() {
  const host = $("#kg-svg"), w = host.clientWidth || 1000, h = 640, m = kgModel();
  S.kgModel = m;
  if (!KV.H || KV.H.fitPending) KV.H = kgFit(m, w, h);
  host.innerHTML = kgSvg(m, KV.H, w, h, S.theme);
  $("#kg-legend").innerHTML = kgLegend(m);
}
function kgLegend() {
  return ["acquired", "attempted", "framework", "discarded", "failed"].map((s) => `<span><i class="sq" style="background:${stColor(s)}"></i>${esc(STATUS_LABEL[s])}</span>`).join("")
    + `<span>● agent tool (size = development ${S.kb.evolution.tracks.some((t) => t.dev_tokens != null) ? "tokens" : "attempts"})</span><span>◆ framework algorithm</span><span>■ evidence per run</span>`
    + `<span><i style="background:${pal()[3]}"></i>also implements (code evidence)</span><span><i style="background:${pal()[6]}"></i>combined in one component</span>`;
}
function bindZoom(el, get, set, redraw, xOnly = false) {
  let drag = null;
  el.onwheel = (e) => { e.preventDefault(); const r = el.getBoundingClientRect(), v = get(), f = Math.exp(-e.deltaY * 0.0015), mx = e.clientX - r.left, my = e.clientY - r.top;
    const s = Math.min(8, Math.max(0.08, v.s * f)), k = s / v.s, sy = xOnly ? v.sy : Math.min(2.5, Math.max(0.5, (v.sy || v.s) * f)), ky = sy / (v.sy || v.s);
    set({ ...v, s, sy, tx: mx - (mx - v.tx) * k, ty: xOnly ? v.ty : my - (my - v.ty) * ky }); redraw(); };
  el.onmousedown = (e) => { drag = { x: e.clientX, y: e.clientY, v: get(), moved: false }; };
  window.addEventListener("mousemove", (e) => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    if (drag.moved) { set({ ...drag.v, tx: drag.v.tx + dx, ty: xOnly ? drag.v.ty : drag.v.ty + dy }); redraw(); } });
  window.addEventListener("mouseup", () => { setTimeout(() => { drag = null; }, 0); });
  return () => drag && drag.moved;
}
function kgBind() {
  const host = $("#kg-svg");
  const moved = bindZoom(host, () => KV.H, (v) => { KV.H = v; }, () => { host.innerHTML = kgSvg(S.kgModel, KV.H, host.clientWidth, 640, S.theme); });
  host.onclick = (e) => {
    if (moved()) return;
    const t = e.target.closest("[data-toggle]"), g = e.target.closest("[data-id]");
    if (t) { const id = t.dataset.toggle; KV.collapsed.delete(id); KV.expanded.add(id); kgDraw(); return; }
    if (g) { KV.sel = { kind: "node", id: g.dataset.id }; kvDetail(); kgDraw(); }
  };
  host.ondblclick = (e) => { const g = e.target.closest("[data-id]"); if (!g) return; const id = g.dataset.id, n = S.kgModel.byId[id];
    const open = KV.expanded.has(id) || (n.level < KV.depth && !KV.collapsed.has(id));
    if (open) { KV.expanded.delete(id); KV.collapsed.add(id); } else { KV.collapsed.delete(id); KV.expanded.add(id); } kgDraw(); };
  host.onmousemove = (e) => { const g = e.target.closest("[data-id]"); if (!g) return hideTip(); kgTip(e, S.kgModel.byId[g.dataset.id]); };
  host.onmouseleave = hideTip;
}
function kgTip(e, n) {
  if (!n) return;
  const m = n.metrics || {};
  const html = `<b>${esc(n.label)}</b> <span class="k">· ${esc(LEVELS[n.level])}</span><br>${n.status ? esc(STATUS_LABEL[n.status] || n.status) + " · " : ""}first at checkpoint #${n.first_k}`
    + (m.executions != null ? `<br>executions ${m.executions} · successful ${m.successes}` : "") + (m.calls != null ? `<br>${m.calls} calls` : "")
    + (m.dev_tokens != null ? `<br>development ${fmtN(m.dev_tokens, "tok")} tokens` : "") + `<br><span class="k">click: details · double-click: expand/collapse</span>`;
  const tip = $("#tooltip"); tip.innerHTML = html; tip.hidden = false;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 10) + "px";
}

// ---------------------------------------------------------------- 3. knowledge evolution graph (git-like, synchronised token panel)
function evModel() {
  const kb = S.kb, R = kvRecords(), cols = R.map((r) => r.k), colOf = Object.fromEntries(cols.map((k, i) => [k, i])), Rs = new Set(cols);
  const tracks = kb.evolution.tracks.filter((t) => trackPasses(t, Rs)).map((t) => ({ ...t, vis: t.nodes.filter((n) => Rs.has(n.k) && !(KV.hiddenStatus.has(n.status))) })).filter((t) => t.vis.length);
  const rows = [];
  let y = 0;
  for (const d of kb.graph.domains) {
    const dt = tracks.filter((t) => t.domain === d.id);
    if (!dt.length) continue;
    rows.push({ kind: "domain", id: d.id, label: d.label, y, n: dt.length }); y += 26;
    if (KV.famCollapsed.has(d.id)) { rows.push({ kind: "summary", domain: d.id, y, tracks: dt }); y += 22; continue; }
    const fams = [...new Set(dt.map((t) => t.family))].sort((a, b) => Math.min(...dt.filter((t) => t.family === a).map((t) => t.first_k)) - Math.min(...dt.filter((t) => t.family === b).map((t) => t.first_k)));
    for (const f of fams) {
      const ft = dt.filter((t) => t.family === f).sort((a, b) => colOf[a.vis[0].k] - colOf[b.vis[0].k] || a.tool_id.localeCompare(b.tool_id));
      const lanes = [];  // interval packing: a lane is reused once its previous tool has ended (collision-free, compact)
      for (const t of ft) { const a = colOf[t.vis[0].k], b = colOf[t.vis[t.vis.length - 1].k] + (t.end ? 1 : 0); let li = lanes.findIndex((end) => end < a); if (li < 0) { li = lanes.length; lanes.push(b); } else lanes[li] = b; t.lane = li; }
      rows.push({ kind: "family", id: f, domain: d.id, label: famLabel(f), y, lanes: lanes.length, tracks: ft });
      ft.forEach((t) => { t.y = y + 9 + t.lane * 17; });
      y += 18 + lanes.length * 17 + 4;
    }
  }
  const maxDev = Math.max(1, ...tracks.flatMap((t) => t.vis.map((n) => n.dev_tokens ?? n.dev_effort ?? 0)));
  return { R, cols, colOf, tracks, rows, height: y + 8, maxDev, useTok: tracks.some((t) => t.vis.some((n) => n.dev_tokens != null)) };
}
function famLabel(f) { const n = S.kb.graph.nodes.find((x) => x.id === "m:" + f); return n ? n.label : f; }
const EV_LEFT = 230;
function evX(i) { return EV_LEFT + KV.E.x0 + (i + 0.5) * KV.E.col; }
function evSvgBody(m, w, theme) {
  const T = th(theme), C = pal(theme), h = m.height, sel = KV.sel?.kind === "track" ? KV.sel.id : null;
  const rad = (n) => 3.5 + 8 * Math.sqrt((n.dev_tokens ?? n.dev_effort ?? 0) / m.maxDev);
  let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" font-family="Inter, Segoe UI, sans-serif"><rect width="${w}" height="${h}" fill="${T.bg}"/>`;
  m.cols.forEach((k, i) => { const x = evX(i); if (k === KV.focusK) out += `<rect x="${x - KV.E.col / 2}" y="0" width="${KV.E.col}" height="${h}" fill="${C[0]}" fill-opacity=".07"/>`;
    out += `<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="${T.grid}"/>`; });
  for (const r of m.rows) {
    if (r.kind === "domain") out += `<rect x="0" y="${r.y}" width="${w}" height="24" fill="${domColor(r.id, theme)}" fill-opacity=".09"/><rect x="0" y="${r.y}" width="4" height="24" fill="${domColor(r.id, theme)}"/>`;
    if (r.kind === "family") out += `<line x1="0" y1="${r.y + 18 + r.lanes * 17 + 2}" x2="${w}" y2="${r.y + 18 + r.lanes * 17 + 2}" stroke="${T.grid}"/>`;
  }
  const cell = {};  // (k, tool) -> point, for combination arcs
  for (const t of m.tracks) {
    const pts = t.vis.map((n) => ({ n, x: evX(m.colOf[n.k]), y: t.y + 10 }));
    const isSel = sel === t.tool_id, o = KV.search && !matches({ label: t.label, id: t.tool_id }) ? 0.2 : 1, col = domColor(t.domain, theme);
    out += `<g data-track="${esc(t.tool_id)}" opacity="${o}" style="cursor:pointer">`;
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i], gap = m.colOf[b.n.k] - m.colOf[a.n.k] > 1;
      out += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${isSel ? T.strong : col}" stroke-width="${isSel ? 3 : 2}" stroke-opacity=".8" ${gap ? 'stroke-dasharray="3 4"' : ""}/>`;
    }
    for (const p of pts) {
      const n = p.n, r = rad(n), c = stColor(n.status, theme), hollow = n.status === "failed";
      cell[`${n.k}|${t.tool_id}`] = p;
      out += `<circle cx="${p.x}" cy="${p.y}" r="${r}" fill="${hollow ? T.bg : c}" stroke="${isSel ? T.strong : hollow ? c : T.bg}" stroke-width="${hollow || isSel ? 2.2 : 1.4}"/>`;
      if (n.status === "modified") out += `<circle cx="${p.x}" cy="${p.y}" r="${Math.max(1.6, r - 3.2)}" fill="${T.bg}"/>`;
      if (n.versions_created.length > 1) out += `<text x="${p.x + r + 2}" y="${p.y - r}" fill="${T.muted}" font-size="8.5">v×${n.versions_created.length}</text>`;
    }
    if (t.end && m.colOf[t.end.k] != null && t.vis[t.vis.length - 1].k === t.end.k) {
      const labelled = KV.E.col >= 90, x = labelled ? evX(m.colOf[t.end.k]) - rad(t.vis[t.vis.length - 1]) - 7 : evX(m.colOf[t.end.k]) + KV.E.col * 0.42, y = t.y + 10, c = t.end.kind === "disabled" ? T.other : T.critical;
      if (!labelled) out += `<line x1="${evX(m.colOf[t.end.k]) + rad(t.vis[t.vis.length - 1])}" y1="${y}" x2="${x - 4}" y2="${y}" stroke="${c}" stroke-width="1.2" stroke-dasharray="2 2"/>`;
      out += `<path d="M${x - 3.5},${y - 3.5} L${x + 3.5},${y + 3.5} M${x + 3.5},${y - 3.5} L${x - 3.5},${y + 3.5}" stroke="${c}" stroke-width="1.8"/>`;
    }
    if (KV.E.col >= 90 && pts.length) out += `<text x="${pts[0].x + rad(pts[0].n) + 4}" y="${pts[0].y + 3.5}" fill="${T.muted}" font-size="10">${esc(String(t.label).slice(0, Math.floor(KV.E.col / 7)))}</text>`;
    out += `<title>${esc(t.label)} · ${esc(famLabel(t.family))}</title></g>`;
  }
  for (const r of m.rows.filter((r) => r.kind === "summary")) {
    for (const [i, k] of m.cols.entries()) {
      const ns = r.tracks.flatMap((t) => t.vis.filter((n) => n.k === k)); if (!ns.length) continue;
      const st = Object.entries(ns.reduce((a, n) => ({ ...a, [n.status]: (a[n.status] || 0) + 1 }), {})).sort((a, b) => b[1] - a[1])[0][0];
      out += `<circle cx="${evX(i)}" cy="${r.y + 11}" r="${4 + Math.sqrt(ns.length) * 2.2}" fill="${stColor(st, theme)}" fill-opacity=".85"/><text x="${evX(i)}" y="${r.y + 11.5}" fill="#fff" font-size="8.5" font-weight="700" text-anchor="middle" dominant-baseline="middle">${ns.length}</text>`;
    }
  }
  for (const c of S.kb.evolution.combinations) {  // recorded combinations: one component built from several tools
    for (let i = 1; i < c.tools.length; i++) {
      const a = cell[`${c.k}|${c.tools[0]}`], b = cell[`${c.k}|${c.tools[i]}`]; if (!a || !b) continue;
      const bx = a.x + 10 + Math.min(26, Math.abs(b.y - a.y) * 0.25);
      out += `<path d="M${a.x + 4},${a.y} C${bx},${a.y} ${bx},${b.y} ${b.x + 4},${b.y}" fill="none" stroke="${C[6]}" stroke-width="1.5" stroke-opacity=".85"><title>combined in component ${esc(c.component_name)}</title></path>`;
    }
  }
  // left gutter with domain/family labels (fixed)
  out += `<rect x="0" y="0" width="${EV_LEFT - 6}" height="${h}" fill="${T.bg}"/><line x1="${EV_LEFT - 6}" y1="0" x2="${EV_LEFT - 6}" y2="${h}" stroke="${T.grid}"/>`;
  for (const r of m.rows) {
    if (r.kind === "domain") out += `<g data-dom-toggle="${r.id}" style="cursor:pointer"><rect x="0" y="${r.y}" width="${EV_LEFT - 6}" height="24" fill="${domColor(r.id, theme)}" fill-opacity=".14"/><rect x="0" y="${r.y}" width="4" height="24" fill="${domColor(r.id, theme)}"/>
      <text x="12" y="${r.y + 16}" fill="${T.strong}" font-size="11.5" font-weight="600">${KV.famCollapsed.has(r.id) ? "+" : "−"} ${esc(r.label)}</text><text x="${EV_LEFT - 14}" y="${r.y + 16}" fill="${T.muted}" font-size="10" text-anchor="end">${r.n}</text></g>`;
    if (r.kind === "family") out += `<text x="22" y="${r.y + 13}" fill="${T.muted}" font-size="10.5">${esc(r.label.slice(0, 30))}</text>`;
    if (r.kind === "summary") out += `<text x="22" y="${r.y + 15}" fill="${T.muted}" font-size="10" font-style="italic">${r.tracks.length} tools (collapsed)</text>`;
  }
  return out + "</svg>";
}
function evSvgHead(m, w, theme) {
  const T = th(theme), C = pal(theme);
  let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="58" viewBox="0 0 ${w} 58" font-family="Inter, Segoe UI, sans-serif"><rect width="${w}" height="58" fill="${T.bg}"/>`;
  m.R.forEach((r, i) => { const x = evX(i); if (x < EV_LEFT - 20 || x > w + 20) return;
    out += `<g data-col="${r.k}" style="cursor:pointer"><rect x="${x - KV.E.col / 2 + 2}" y="4" width="${KV.E.col - 4}" height="50" rx="6" fill="${r.k === KV.focusK ? C[0] : T.grid}" fill-opacity="${r.k === KV.focusK ? 0.18 : 0.35}"/>
      <text x="${x}" y="19" fill="${T.strong}" font-size="11.5" font-weight="600" text-anchor="middle">#${r.k}${r.live ? " ●" : ""}</text>
      ${KV.E.col >= 46 ? `<text x="${x}" y="33" fill="${domColorByDs(r.dataset, theme)}" font-size="9.5" text-anchor="middle">${esc(shortDs(r.dataset).slice(0, Math.floor(KV.E.col / 6)))}</text>
      <text x="${x}" y="46" fill="${T.muted}" font-size="9" text-anchor="middle">${esc(shortModel(r.prov_model).slice(0, Math.floor(KV.E.col / 5.5)))}</text>` : ""}<title>#${r.k} ${esc(r.dataset)} · ${esc(r.run_id)} · ${esc(r.prov_model || "model not recorded")} · ${esc(r.prov_harness || "")} · click: focus · double-click: open run</title></g>`; });
  out += `<rect x="0" y="0" width="${EV_LEFT - 6}" height="58" fill="${T.bg}"/><text x="12" y="24" fill="${T.strong}" font-size="11.5" font-weight="600">Run</text>
    <text x="12" y="46" fill="${T.muted}" font-size="11">Tool family</text></svg>`;
  return out;
}
function evSvgTokens(m, w, theme) {
  const T = th(theme), H = 150, top = 22, ph = 100, R = m.R, anyTok = R.some((r) => r.tokens_by_activity);
  const val = (r) => anyTok ? (r.tokens_by_activity ? Object.values(r.tokens_by_activity).reduce((a, b) => a + b, 0) : null) : Object.values(r.activity_seconds).reduce((a, b) => a + b, 0);
  const max = Math.max(1, ...R.map(val).filter((v) => v != null)), ticks = niceTicks(0, max, 3), top2 = ticks[ticks.length - 1] < max ? max : ticks[ticks.length - 1];
  const y = (v) => top + ph - (v / top2) * ph, bw = Math.min(34, KV.E.col * 0.55);
  let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${H}" viewBox="0 0 ${w} ${H}" font-family="Inter, Segoe UI, sans-serif"><rect width="${w}" height="${H}" fill="${T.bg}"/>`;
  for (const t of ticks) out += `<line x1="${EV_LEFT}" y1="${y(t)}" x2="${w}" y2="${y(t)}" stroke="${T.grid}"/><text x="${EV_LEFT - 10}" y="${y(t) + 3.5}" fill="${T.muted}" font-size="10" text-anchor="end">${anyTok ? fmtN(t, "tok") : fmtN(t / 60, "") + " min"}</text>`;
  R.forEach((r, i) => {
    const x = evX(i); if (x < EV_LEFT || x > w + 20) return;
    if (anyTok && !r.tokens_by_activity) { out += `<text x="${x}" y="${top + ph - 4}" fill="${T.muted}" font-size="9" text-anchor="middle">n/a</text>`; return; }
    let base = 0;
    const parts = ACT.map(([a, l]) => [(anyTok ? r.tokens_by_activity[a] : r.activity_seconds[a]) || 0, actColor(a, theme), l]);
    for (const [v, c, l] of parts) { if (!v) continue; out += `<rect x="${x - bw / 2}" y="${y(base + v)}" width="${bw}" height="${Math.max(0.5, y(base) - y(base + v) - 1)}" rx="2" fill="${c}"><title>#${r.k} ${esc(l)}: ${anyTok ? fmtN(v, "tok") + " tokens" : (v / 60).toFixed(1) + " min"}</title></rect>`; base += v; }
  });
  out += `<rect x="0" y="0" width="${EV_LEFT - 50}" height="${H}" fill="${T.bg}"/><text x="12" y="${top + 4}" fill="${T.strong}" font-size="11.5" font-weight="600">${anyTok ? "Tokens" : "Runtime"}</text>
    <text x="12" y="${top + 20}" fill="${T.muted}" font-size="10.5">${anyTok ? "per run, by activity" : "tokens not recorded"}</text></svg>`;
  return out;
}
function evDraw() {
  const m = S.evModel = evModel(), w = $("#ev-body").clientWidth || 1000;
  if (KV.E.fitPending || KV.E.lastN !== m.cols.length) { KV.E.col = Math.max(26, Math.min(160, (w - EV_LEFT - 20) / Math.max(1, m.cols.length))); KV.E.x0 = 0; KV.E.lastN = m.cols.length; KV.E.fitPending = false; }
  $("#ev-head").innerHTML = evSvgHead(m, w, S.theme); $("#ev-body").innerHTML = evSvgBody(m, w, S.theme); $("#ev-tokens").innerHTML = evSvgTokens(m, w, S.theme);
  $("#ev-legend").innerHTML = ["new", "modified", "reused", "failed"].map((s) => `<span><i class="sq" style="background:${stColor(s)}"></i>${esc(STATUS_LABEL[s])}</span>`).join("")
    + `<span>✕ discarded or disabled</span><span>● size = development ${m.useTok ? "tokens" : "attempts (tokens not recorded)"}</span><span>⋯ dormant between uses</span><span><i style="background:${pal()[6]}"></i>combined in one component</span>`;
}
function evBind() {
  const body = $("#ev-body"), head = $("#ev-head"), tokens = $("#ev-tokens");
  for (const el of [body, head, tokens]) {
    el.onwheel = (e) => { if (!e.ctrlKey && !e.altKey && !e.shiftKey && Math.abs(e.deltaX) <= Math.abs(e.deltaY)) return;  // plain vertical wheel scrolls the page
      e.preventDefault(); const r = el.getBoundingClientRect(), mx = e.clientX - r.left - EV_LEFT, f = Math.exp(-(e.deltaY || e.deltaX) * 0.0015);
      if (!e.ctrlKey && !e.altKey) KV.E.x0 -= e.deltaX || e.deltaY; else { const c = Math.min(240, Math.max(10, KV.E.col * f)); KV.E.x0 = mx - (mx - KV.E.x0) * c / KV.E.col; KV.E.col = c; }
      evDraw(); };
    let drag = null;
    el.onmousedown = (e) => { drag = { x: e.clientX, x0: KV.E.x0, moved: false }; };
    el.onmousemove = (e) => {
      if (drag && e.buttons) { const dx = e.clientX - drag.x; if (Math.abs(dx) > 3) drag.moved = true; if (drag.moved) { KV.E.x0 = drag.x0 + dx; evDraw(); } return; }
      const g = e.target.closest("[data-track]"); if (!g) return hideTip();
      const t = S.evModel.tracks.find((x) => x.tool_id === g.dataset.track), r = el.getBoundingClientRect(), i = Math.round((e.clientX - r.left - EV_LEFT - KV.E.x0) / KV.E.col - 0.5);
      const n = t.vis.find((v) => S.evModel.colOf[v.k] === i) || t.vis[0];
      const tip = $("#tooltip"); tip.innerHTML = `<b>${esc(t.label)}</b> <span class="k">${esc(t.tool_id)}</span><br>${esc(famLabel(t.family))}<br>#${n.k}: <b>${esc(STATUS_LABEL[n.status] || n.status)}</b> · ${n.executions} executions, ${n.successes} ok`
        + (n.dev_tokens != null ? `<br>development ${fmtN(n.dev_tokens, "tok")} tokens` : `<br>development attempts ${n.dev_effort}`) + `<br><span class="k">${esc(shortModel(n.model))} · ${esc(n.harness || "")}</span>`;
      tip.hidden = false; tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 10) + "px";
    };
    el.onmouseleave = hideTip;
    el.onclick = (e) => {
      if (drag && drag.moved) { drag = null; return; } drag = null;
      const tg = e.target.closest("[data-track]"), col = e.target.closest("[data-col]"), dom = e.target.closest("[data-dom-toggle]");
      if (dom) { const d = dom.dataset.domToggle; KV.famCollapsed.has(d) ? KV.famCollapsed.delete(d) : KV.famCollapsed.add(d); evDraw(); return; }
      if (tg) { KV.sel = { kind: "track", id: tg.dataset.track }; kvDetail(); evDraw(); }
      if (col) { KV.focusK = +col.dataset.col; KV.sel = { kind: "run", k: KV.focusK }; kvDetail(); evDraw(); }
    };
    el.ondblclick = (e) => { const col = e.target.closest("[data-col]"); if (col) select({ type: "run", id: S.kb.records[+col.dataset.col - 1].run_id }); };
  }
}

// ---------------------------------------------------------------- detail drawer (source code, performance, provenance, cost, history)
function kvDetail() {
  const box = $("#kv-detail"), sel = KV.sel;
  $("#kv-split").classList.toggle("with-detail", !!sel && KV.tab !== "learning" && KV.tab !== "data" && KV.tab !== "explained");
  if (!sel || KV.tab === "learning" || KV.tab === "data" || KV.tab === "explained") { box.hidden = true; return; }
  box.hidden = false;
  let html = "";
  const close = `<button class="ghost" id="kv-close" style="float:right">✕</button>`;
  if (sel.kind === "run") {
    const r = S.kb.records[sel.k - 1];
    html = `${close}<div class="eyebrow">CHECKPOINT #${r.k}</div><h3>${esc(r.dataset)}</h3>${provHtml(r)}
      <dl><dt>Runtime</dt><dd>${fmtT(r.duration_s)}</dd><dt>Tokens</dt><dd>${r.tokens_total == null ? "n/a" : fmtN(r.tokens_total, "tok")} <span class="muted">${esc(r.token_source || "")}</span></dd>
      <dt>Cost</dt><dd>${r.cost == null ? "n/a" : "$" + r.cost.toFixed(3)} <span class="muted">${esc(r.cost_source)}</span></dd><dt>Quality</dt><dd>${fmtN(r.q_within_50mm, "%")} ≤ 50 mm · C2M ${fmtN(r.q_c2m_rmse_m, "m")}</dd>
      <dt>Tools</dt><dd>${r.tools_new} new · ${r.tools_modified} modified · ${r.tools_reused} reused · ${r.tools_failed} failed</dd>
      <dt>New knowledge</dt><dd>${esc([...r.new_capabilities.map((d) => "capability " + d), ...r.new_methods.map((m) => "method " + m)].join(", ") || "–")}</dd></dl>
      <button class="primary" id="kv-open-run">Open run timeline</button>`;
  } else {
    const track = sel.kind === "track" ? S.kb.evolution.tracks.find((t) => t.tool_id === sel.id) : null;
    const n = sel.kind === "node" ? S.kb.graph.nodes.find((x) => x.id === sel.id) : null;
    const t = track || (n && n.kind === "tool" ? S.kb.evolution.tracks.find((x) => x.tool_id === n.tool_id) : null);
    if (t) html = close + toolDetailHtml(t);
    else if (n) html = close + nodeDetailHtml(n);
  }
  box.innerHTML = html;
  $("#kv-close") && ($("#kv-close").onclick = () => { KV.sel = null; kvRender(); });
  $("#kv-open-run") && ($("#kv-open-run").onclick = () => select({ type: "run", id: S.kb.records[sel.k - 1].run_id }));
  box.querySelectorAll("[data-open-run]").forEach((b) => b.onclick = () => select({ type: "run", id: b.dataset.openRun }));
  box.querySelectorAll("[data-node]").forEach((b) => b.onclick = () => { KV.sel = { kind: "node", id: b.dataset.node }; kvRender(); });
  const src = box.querySelector("[data-source]");
  if (src) { const load = () => getJSON(`api/knowledge/source?tool=${encodeURIComponent(src.dataset.source)}&version=${encodeURIComponent($("#kv-version").value)}`)
      .then((d) => { src.textContent = d.code || `Source not available (${d.source}).`; $("#kv-src-meta").textContent = `${d.source} · sha256 ${String(d.code_sha256 || "n/a").slice(0, 16)}`; })
      .catch(() => { src.textContent = "Source not available."; });
    $("#kv-version").onchange = load; load(); }
}
function provHtml(r) {
  return `<div class="prov"><span class="chip">${esc(r.prov_harness || "harness n/a")}</span><span class="chip">${esc(r.prov_model || "model not recorded")}</span>
    <span class="chip">${esc(r.prov_configuration)}</span>${r.prov_mode ? `<span class="chip">${esc(r.prov_mode)}</span>` : ""}${r.prov_git_commit ? `<span class="chip" title="git commit${r.prov_git_dirty ? " (dirty)" : ""}">${esc(r.prov_git_commit.slice(0, 8))}${r.prov_git_dirty ? "*" : ""}</span>` : ""}
    <div class="muted">model source: ${esc(r.prov_model_source)}${r.prov_system_prompt_sha256 ? ` · prompt ${esc(r.prov_system_prompt_sha256.slice(0, 10))}` : ""}${r.prov_tool_count ? ` · ${r.prov_tool_count} tools offered` : ""}</div></div>`;
}
function toolDetailHtml(t) {
  const created = t.nodes.find((n) => n.versions_created.length) || t.nodes[0], rec = S.kb.records[(t.created_k || t.first_k) - 1];
  const rate = t.executions ? t.successes / t.executions : null, purpose = t.nodes.map((n) => n.purpose).find(Boolean);
  const comps = new Set(t.nodes.flatMap((n) => n.components)), benefit = t.nodes.reduce((s, n) => s + (n.benefit_m2 || 0), 0);
  const runtime = t.nodes.map((n) => n.mean_runtime_s).filter((v) => v != null);
  return `<div class="eyebrow">L3 · TOOL IMPLEMENTATION · ${esc((S.kb.graph.domains.find((d) => d.id === t.domain) || {}).label || t.domain)}</div>
    <h3>${esc(t.label)}</h3><div class="muted">${esc(t.tool_id)} · ${esc(famLabel(t.family))}${t.ad_hoc ? " · ad-hoc experiment program" : ""}</div>
    <div class="prov"><span class="chip" style="border-color:${stColor(t.state)};color:${stColor(t.state)}">${esc(STATUS_LABEL[t.state] || t.state)}</span></div>
    ${purpose ? `<p class="purpose">“${esc(purpose)}”</p>` : ""}
    <h4>Assignment</h4><dl><dt>Method</dt><dd>${esc(famLabel(t.family))}</dd><dt>Evidence</dt><dd>${esc(t.classification || "code patterns")}</dd></dl>
    <h4>Performance</h4><dl><dt>Executions</dt><dd>${t.executions} (${t.successes} successful${rate != null ? `, ${Math.round(100 * rate)} %` : ""})</dd>
      <dt>Mean runtime</dt><dd>${runtime.length ? (runtime.reduce((a, b) => a + b, 0) / runtime.length).toFixed(2) + " s" : "n/a"}</dd>
      <dt>Components built</dt><dd>${comps.size}</dd><dt>Geometric benefit</dt><dd>${benefit ? benefit.toFixed(1) + " m² scan-supported" : "n/a"}</dd></dl>
    <h4>Model provenance</h4><dl><dt>Created</dt><dd>checkpoint #${t.created_k || "–"} ${rec ? `· ${esc(shortDs(rec.dataset))} <a href="#" data-open-run="${esc(rec.run_id)}">open run</a>` : ""}</dd>
      <dt>Model</dt><dd>${esc(created.model || "not recorded")} · ${esc(created.harness || "")}</dd>${rec ? `<dt>Configuration</dt><dd>${esc(rec.prov_configuration)}${rec.prov_git_commit ? " · git " + esc(rec.prov_git_commit.slice(0, 8)) : ""}</dd>` : ""}</dl>
    <h4>Cost</h4><dl><dt>Development</dt><dd>${t.dev_tokens != null ? fmtN(t.dev_tokens, "tok") + " tokens (attributed, estimated)" : "tokens not recorded"} · ${t.dev_effort} attempts</dd></dl>
    <h4>Development history</h4><table class="mini"><tr><th>#</th><th>Status</th><th>Versions</th><th>Exec / ok</th><th>Dev tokens</th></tr>
      ${t.nodes.map((n) => `<tr><td><a href="#" data-open-run="${esc(n.run_id)}">#${n.k}</a></td><td style="color:${stColor(n.status)}">${esc(n.status)}</td><td>${esc(n.versions_created.map((v) => v.slice(0, 7)).join(", ") || "used " + n.versions_used.map((v) => String(v).slice(0, 7)).join(", "))}</td>
        <td>${n.executions} / ${n.successes}</td><td>${n.dev_tokens == null ? "n/a" : fmtN(n.dev_tokens, "tok")}</td></tr>${n.errors.length ? `<tr><td></td><td colspan="4" class="bad small">${esc(n.errors[0].slice(0, 220))}</td></tr>` : ""}`).join("")}</table>
    ${t.versions.length ? `<h4>Versions</h4><table class="mini"><tr><th>Version</th><th>#</th><th>Change</th><th>Lines</th><th>Families (code evidence)</th></tr>
      ${t.versions.map((v) => `<tr><td>${esc(String(v.version).slice(0, 10))}</td><td>${v.k}</td><td>${esc(v.change_type || "")}</td><td>${v.code_lines ?? "n/a"}</td><td class="small">${esc((v.families || "").replace(/;/g, ", "))}</td></tr>`).join("")}</table>
    <h4>Source code <select id="kv-version">${t.versions.map((v) => `<option value="${esc(v.version)}" selected>${esc(String(v.version).slice(0, 10))} (#${v.k})</option>`).join("")}</select></h4>
    <div class="muted small" id="kv-src-meta"></div><pre class="code" data-source="${esc(t.tool_id)}">loading…</pre>` : `<p class="muted">No version was created in a recorded run (tool existed before tracking).</p>`}`;
}
function nodeDetailHtml(n) {
  const kids = S.kb.graph.nodes.filter((c) => c.parent === n.id && c.first_k <= KV.K), m = n.metrics || {};
  const rec = n.kind === "evidence" ? S.kb.records[n.runs[0] - 1] : null;
  let body = `<div class="eyebrow">${esc(LEVELS[n.level].toUpperCase())}</div><h3>${esc(n.label)}</h3>
    <div class="prov">${n.status ? `<span class="chip" style="border-color:${stColor(n.status)};color:${stColor(n.status)}">${esc(STATUS_LABEL[n.status] || n.status)}</span>` : ""}<span class="chip">first at #${n.first_k}</span><span class="chip">${n.runs.filter((k) => k <= KV.K).length} run(s)</span></div>
    <dl>${Object.entries(m).map(([k, v]) => `<dt>${esc(k.replace(/_/g, " "))}</dt><dd>${typeof v === "number" && k.includes("tokens") ? fmtN(v, "tok") : esc(v ?? "n/a")}</dd>`).join("")}</dl>`;
  if (rec) body += `<h4>Run</h4>${provHtml(rec)}<p><a href="#" data-open-run="${esc(rec.run_id)}">Open run #${rec.k} timeline</a></p>`;
  if (n.texts && n.texts.length) body += `<h4>Recorded content</h4><ul class="texts">${n.texts.map((t) => `<li><span class="chip">${esc(t.kind)}</span> ${esc(t.text)}${t.reason ? `<div class="muted">because: ${esc(t.reason)}</div>` : ""}</li>`).join("")}</ul>`;
  if (n.kind === "framework") body += `<p class="muted">Algorithm provided by the sandbox framework (not developed by the agent); mapped to its method by a fixed table in knowledge.py.</p>`;
  const models = new Set(S.kb.records.filter((r) => n.runs.includes(r.k) && r.k <= KV.K).map((r) => r.prov_model || "not recorded"));
  if (n.level <= 2) body += `<h4>Model provenance</h4><p>${[...models].map((x) => `<span class="chip">${esc(x)}</span>`).join("")}</p>`;
  if (kids.length) body += `<h4>Children (${kids.length})</h4><ul class="kids">${kids.sort((a, b) => a.first_k - b.first_k).slice(0, 80).map((c) => `<li><a href="#" data-node="${esc(c.id)}">${esc(c.label)}</a> <span class="muted">#${c.first_k}${c.status ? " · " + esc(c.status) : ""}</span></li>`).join("")}</ul>`;
  const rel = S.kb.graph.edges.filter((e) => (e.source === n.id || e.target === n.id) && e.k <= KV.K);
  if (rel.length) body += `<h4>Recorded relations</h4><ul class="kids">${rel.map((e) => `<li><span class="chip">${esc(e.kind)}</span> ${esc(e.evidence)}</li>`).join("")}</ul>`;
  return body;
}

// ---------------------------------------------------------------- 4. checkpoints & data
function kvData() {
  const files = S.kb.checkpoint_files;
  $("#kv-data").innerHTML = `<div class="card"><div class="card-head"><h3>Versioned knowledge checkpoints</h3><button class="export" id="kv-json">⤓ Current knowledge JSON</button><button class="export" id="kv-md" style="margin-left:6px">⤓ Summary.md</button></div>
    <div class="note">Written by the monitor after every finished, fully evaluated run (never by the agent, no model calls). A recomputation that differs is stored as a new revision; earlier files are never overwritten.
    Folder: <code>${esc(S.kb.storage)}</code> – also contains runs.csv, nodes.csv, relations.csv, tool_events.csv and summary.md for manual checking.</div>
    <div class="table-wrap"><table><tr><th>#</th><th>File</th><th>Run</th><th>Bridge</th><th>Model</th><th>Rev.</th><th>Content SHA-256</th><th>Written</th></tr>
    ${files.map((c) => `<tr><td>${c.k}</td><td><a href="api/knowledge/checkpoints/${encodeURIComponent(c.file)}" target="_blank">${esc(c.file)}</a></td><td>${esc(c.run_id.slice(0, 22))}</td><td>${esc(c.dataset)}</td>
      <td>${esc(c.model || "not recorded")}</td><td>${c.revision}</td><td><code>${esc(c.content_sha256.slice(0, 16))}</code></td><td>${new Date(c.written_at * 1000).toLocaleString()}</td></tr>`).join("") || '<tr><td colspan="8" class="muted">No checkpoint written yet (runs still live or not fully evaluated).</td></tr>'}</table></div></div>
    <div class="card"><div class="card-head"><h3>Definitions</h3></div><div class="note defs">
    <p><b>Hierarchy.</b> L0 knowledge base → L1 capability = functional domain with ≥ 1 used algorithm → L2 method = algorithm family → L3 tool = agent-developed plugin (family from regex evidence in its source) or framework operation (fixed table) → L4 evidence = its use in one run.</p>
    <p><b>Tool status per run.</b> new = first version created in this run; modified = new version of an existing tool; reused = executed without creating a version; failed = created/revised in this run without any successful execution. A tool is <i>acquired</i> once it succeeded, <i>discarded</i> if it never did, <i>disabled</i> if the agent switched it off.</p>
    <p><b>Relations</b> are only drawn when recorded: hierarchy, code-pattern evidence (also implements), and components built from experiments of several tools (combined).</p>
    <p><b>Dependence.</b> Shares of top-level agent actions by activity; LLM latency share = recorded request latency / (latency + local algorithm time).</p>
    <p><b>Pareto.</b> Runs non-dominated in (cost ↓, quality ↑); sweet spot = knee of the front. Cost axis: recorded/estimated cost, else tokens, else runtime (proxy), chosen by data availability.</p>
    <p><b>Saturation.</b> K·(1 − e^(−k/τ)) fitted to cumulative acquired tools; reported with R² and parameter-bound warnings.</p></div></div>`;
  $("#kv-json").onclick = () => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(S.kb, null, 1)], { type: "application/json" })); a.download = "knowledge.json"; a.click(); };
  $("#kv-md").onclick = () => downloadText("# Agent learning summary\n\n" + S.kb.summary.map((l) => "- " + l).join("\n") + "\n", "knowledge_summary.md");
}

// ---------------------------------------------------------------- export (PNG + SVG; light theme, full extent)
function svgToPng(svg, w, h, name) {
  const img = new Image(), url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  img.onload = () => { const cv = document.createElement("canvas"); cv.width = w * 3; cv.height = h * 3; const ctx = cv.getContext("2d"); ctx.scale(3, 3); ctx.drawImage(img, 0, 0); URL.revokeObjectURL(url); download(cv, name); };
  img.src = url;
}
function exportSvgFile(svg, name) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" })); a.download = `${name}.svg`; a.click(); }
function kgExport(fmt) {
  const m = kgModel(), host = $("#kg-svg"), w = host.clientWidth || 1100, h = 640, svg = kgSvg(m, KV.H || kgFit(m, w, h), w, h, "light");  // what you see, 3x
  fmt === "svg" ? exportSvgFile(svg, "knowledge_graph") : svgToPng(svg, w, h, "knowledge_graph");
}
function evExport(fmt) {
  const prev = { ...KV.E }, m = evModel(); KV.E.col = Math.max(40, Math.min(160, (1100 - EV_LEFT) / Math.max(1, m.cols.length))); KV.E.x0 = 0;
  const w = EV_LEFT + m.cols.length * KV.E.col + 30, parts = [[evSvgHead(m, w, "light"), 58], [evSvgBody(m, w, "light"), m.height], [evSvgTokens(m, w, "light"), 150]];
  const H = parts.reduce((s, p) => s + p[1], 0) + 40;
  let y = 40, svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${H}" viewBox="0 0 ${w} ${H}"><rect width="${w}" height="${H}" fill="#fff"/><text x="12" y="24" font-family="Inter, Segoe UI, sans-serif" font-size="15" font-weight="600" fill="#0d1216">Knowledge evolution</text>`;
  for (const [p, hh] of parts) { svg += `<g transform="translate(0 ${y})">${p.replace(/^<svg[^>]*>/, "").replace(/<\/svg>$/, "")}</g>`; y += hh; }
  svg += "</svg>"; KV.E = prev;
  fmt === "svg" ? exportSvgFile(svg, "knowledge_evolution") : svgToPng(svg, w, H, "knowledge_evolution");
}

// ---------------------------------------------------------------- wiring
function kvInit() {
  $("#kv-tabs").querySelectorAll("button").forEach((b) => b.onclick = () => { KV.tab = b.dataset.tab; kvRender(); });
  $("#kv-k").oninput = (e) => { KV.K = +e.target.value; KV.followLast = KV.K === S.kb.records.length; kvRender(); };
  $("#kv-play").onclick = () => {
    if (KV.playing) { clearInterval(KV.playing); KV.playing = null; $("#kv-play").textContent = "▶ Replay"; return; }
    KV.K = 1; $("#kv-play").textContent = "❚❚ Pause"; kvRender();
    KV.playing = setInterval(() => { if (KV.K >= S.kb.records.length) { clearInterval(KV.playing); KV.playing = null; $("#kv-play").textContent = "▶ Replay"; KV.followLast = true; return; }
      KV.K += 1; $("#kv-k").value = KV.K; kvRender(); }, 1100);
  };
  $("#kv-dataset").onchange = (e) => { KV.dataset = e.target.value; KV.E.fitPending = true; kvRender(); };
  $("#kv-model").onchange = (e) => { KV.model = e.target.value; KV.E.fitPending = true; kvRender(); };
  $("#kv-search").oninput = (e) => { KV.search = e.target.value.trim().toLowerCase(); kvRender(); };
  $("#kv-adhoc").onchange = (e) => { KV.adhoc = e.target.checked; kvRender(); };
  $("#kg-cross").onchange = (e) => { KV.cross = e.target.checked; kgDraw(); };
  $("#kg-stable").onchange = (e) => { KV.stable = e.target.checked; kgDraw(); };
  $("#kg-depth").querySelectorAll("button").forEach((b) => b.onclick = () => { KV.depth = +b.dataset.depth; KV.expanded.clear(); KV.collapsed.clear();
    $("#kg-depth").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); KV.H = { fitPending: true }; kgDraw(); });
  $("#kg-fit").onclick = () => { KV.H = { fitPending: true }; kgDraw(); };
  $("#kg-png").onclick = () => kgExport("png"); $("#kg-svgx").onclick = () => kgExport("svg");
  $("#ev-fit").onclick = () => { KV.E.fitPending = true; evDraw(); };
  $("#ev-png").onclick = () => evExport("png"); $("#ev-svgx").onclick = () => evExport("svg");
  $("#ev-collapse").onclick = () => { const all = S.kb.graph.domains.map((d) => d.id); if (KV.famCollapsed.size) KV.famCollapsed.clear(); else all.forEach((d) => KV.famCollapsed.add(d)); evDraw(); };
  $("#kv-export").onclick = () => S.kvCards && S.kvCards.exportAll();
  kgBind(); evBind();
}
