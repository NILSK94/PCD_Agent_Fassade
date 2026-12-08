"use strict";
// Knowledge graph cluster analysis: every section shows its result, how it was derived, and the evidence.
// Loaded after charts.js and before monitor.js; uses its helpers at call time.

const KGA = { data: null, cards: [], exp: "" };
const KGA_H = ["claude-code", "codex", "dsh"];
// A key is an agent ("codex") or, when several studies are pooled, a sequence lane "codex|semanticbridge_tls":
// same colour per agent, the study is told apart by the line dash.
const kgaAgent = (h) => String(h).split("|")[0];
const kgaCol = (h, theme) => pal(theme)[[0, 3, 6][Math.max(0, KGA_H.indexOf(kgaAgent(h)))] ?? 1];
const kgaName = (h) => (KGA.data?.harness_labels || {})[h] || h;
const kgaDash = (h) => { const e = String(h).split("|")[1]; const i = e ? (KGA.data?.basis?.experiments || []).indexOf(e) : 0; return [[], [7, 4], [2, 3], [10, 3, 2, 3]][Math.max(0, i) % 4]; };
const kgaLanes = (keys) => [...keys].sort((a, b) => KGA_H.indexOf(kgaAgent(a)) - KGA_H.indexOf(kgaAgent(b)) || String(a).localeCompare(String(b)));
const kgaLegend = (hs) => hs.map((h) => `<span><i class="sq" style="background:${kgaCol(h)}${kgaDash(h).length ? ";opacity:.55" : ""}"></i>${esc(kgaName(h))}${kgaDash(h).length ? " (dashed)" : ""}</span>`).join("");
const kgaUrl = () => `api/knowledge/analysis${KGA.exp ? "?experiment=" + encodeURIComponent(KGA.exp) : ""}`;
const p0 = (v) => (v == null ? "n/a" : Math.round(100 * v) + " %");
const n1 = (v) => (v == null ? "n/a" : (+v).toFixed(1));
const n2 = (v) => (v == null ? "n/a" : (+v).toFixed(2));
const table = (head, rows) => `<div class="table-wrap"><table class="study-table"><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` +
  rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") + "</tbody></table></div>";

function kgaSection(s, specsBuilder, extraHtml) {
  return { s, specsBuilder, html: `<section class="kga-sec" id="kga-${s.id}">
    <div class="section-head"><h2>${esc(s.title)}</h2></div>
    <p class="kga-result">${esc(s.result)}</p>
    <details class="kga-method"><summary>How this was derived</summary><p>${esc(s.method)}</p></details>
    ${specsBuilder ? `<div class="grid" data-kga-grid="${s.id}"></div>` : ""}${extraHtml || ""}</section>` };
}

function kgaBuild(a) {
  const S_ = Object.fromEntries(a.sections.map((s) => [s.id, s]));
  const out = [];
  // 1 audit
  const au = S_.audit, kinds = [["algorithmic", 0], ["keyword", 3], ["run preamble", 6]];
  out.push(kgaSection(au, () => [{ id: "kga_audit", title: "Cross-links per agent by kind", height: 240, kind: "bars", stacked: true, unit: "",
    legendHtml: kinds.map(([k, i]) => `<span><i class="sq" style="background:${pal()[i]}"></i>${k}</span>`).join(""),
    bars: Object.keys(au.by_harness).sort().map((h) => ({ label: kgaName(h), sub: `${Object.values(au.by_harness[h]).reduce((x, y) => x + y, 0)} links`,
      values: kinds.map(([k, i]) => ({ value: au.by_harness[h][k] || 0, color: pal()[i] })) })) }],
    table(["Target family", "algorithmic", "keyword", "run preamble"], au.by_family.map((r) => [esc(r.family), r.algorithmic || 0, r.keyword || 0, r["run preamble"] || 0]))));
  // 2 L2
  const l2 = S_.l2;
  out.push(kgaSection(l2, () => [{ id: "kga_l2", title: "Method co-implementation (lift), ordered by raw community", height: 28 * l2.order.length + 70, kind: "matrix", wide: true,
    subtitle: "Cell: lift of the two families in tool signatures (1 = independent, > 1 = coupled) · empty: never together",
    rows: l2.order.map((f) => ({ label: f })), cols: l2.order.map((f) => f.replace(/_/g, " ").slice(0, 14)),
    cells: l2.matrix.map((row, i) => row.map((v, j) => v == null ? null : { value: Math.max(0, Math.log(v + 1) * 4), text: v.toFixed(1),
      tip: `<b>${esc(l2.order[i])}</b> + <b>${esc(l2.order[j])}</b><br>lift ${v.toFixed(2)} · ${l2.counts[i][j]} tools` })) }],
    `<div class="card"><div class="card-head"><h3>Couplings that survive the cleaning</h3></div>` +
    (l2.robust_pairs.length ? table(["Family A", "Family B", "lift raw", "lift clean", "tools raw", "tools clean"],
      l2.robust_pairs.map((r) => [esc(r.a), esc(r.b), n1(r.lift_raw), n1(r.lift_clean), r.tools_raw, r.tools_clean])) : `<p class="note">none</p>`) + "</div>"));
  // 3 L3 clusters
  const l3 = S_.l3, hs = [...new Set(l3.points.map((p) => p.harness))].sort();
  out.push(kgaSection(l3, () => [
    { id: "kga_mds", title: "Tool map (MDS of the signature distance)", height: 340, kind: "scatter", legendHtml: kgaLegend(hs), yZero: false, dot: 3.5,
      subtitle: "One point per tool (tools with identical signatures are spread slightly) · close points implement similar method combinations · colour: agent",
      xUnit: "", yUnit: "", xLabel: "MDS 1", yLabel: "MDS 2",
      points: l3.points.map((p, i) => ({ x: p.x + jitter(i) * 0.2, y: p.y + jitter(i * 3 + 11) * 0.2, color: kgaCol(p.harness), p })),
      tip: (q) => `<b>${esc(q.p.label)}</b><br>${esc(kgaName(q.p.harness))} · ${esc(q.p.bridge)}<br>cluster ${q.p.cluster || "other"} · ${q.p.lines ?? "?"} lines` },
    { id: "kga_comp", title: "Cluster composition by agent", height: 340, kind: "bars", stacked: true, unit: "", legendHtml: kgaLegend(hs),
      subtitle: "Tools per cluster · sub-label: bridges / runs", xLabel: "Cluster",
      bars: l3.clusters.map((c) => ({ label: `C${c.cluster}`, sub: `${c.bridges}b/${c.runs}r`, values: hs.map((h) => ({ value: c.harness[h] || 0, color: kgaCol(h) })) })) }],
    `<div class="card"><div class="card-head"><h3>Clusters</h3><span class="muted">signature = most characteristic families (share of the cluster's tools)</span></div>` +
    table(["", "Tools", "Signature", "Agents", "Bridges", "Runs", "Top run", "Lines", "Fam./tool", "Success", "Feed a component", "Examples"],
      l3.clusters.map((c) => [`C${c.cluster}`, c.tools, c.signature.map((x) => `${esc(x.family)} ${p0(x.share)}`).join("<br>"),
        Object.entries(c.harness).map(([h, n]) => `<i class="sq" style="background:${kgaCol(h)}"></i> ${n}`).join(" "), c.bridges, c.runs,
        p0(c.top_run_share), Math.round(c.mean_lines), n1(c.families_per_tool), p0(c.success), p0(c.productive),
        `<span class="kga-ex">${c.examples.map(esc).join(" · ")}</span>`])) + "</div>"));
  // 4 robustness
  const rb = S_.robust;
  out.push(kgaSection(rb, () => [{ id: "kga_robust", title: "Cramer's V of cluster membership", height: 30 * rb.rows.length + 70, kind: "matrix",
    rows: rb.rows.map((r) => ({ label: `${r.signature} signature · cut ${r.cut} · ${r.clusters} clusters` })), cols: ["vs agent", "vs bridge"],
    cells: rb.rows.map((r) => [r.v_harness, r.v_bridge].map((v, j) => ({ value: 1 + 9 * (v || 0), text: n2(v),
      tip: `${r.signature} signature, cut ${r.cut}<br>${j ? "bridge" : "agent"}: V = ${n2(v)} · ${r.covered} tools in clusters >= 8` }))) }]));
  // 5 programming style
  const st = S_.style, H = Object.keys(st.rows);
  const rowsDef = [["Tools", (r) => r.tools], ["Tools per bridge", (r) => n1(r.tools_per_run)], ["Method families per tool (raw)", (r) => n1(r.families_raw)],
    ["Method families per tool (clean)", (r) => n1(r.families_clean)], ["Single-purpose tools", (r) => p0(r.single_purpose)],
    ["Median code lines", (r) => Math.round(r.median_lines)], ["Sentence-like names", (r) => p0(r.sentence_names)],
    ["Executed at most once", (r) => p0(r.one_shot)], ["Versions per tool", (r) => n2(r.versions_per_tool)], ["Execution success", (r) => p0(r.success)],
    ["Feed a model component", (r) => p0(r.productive)], ["Run uniformity (dominant signature)", (r) => p0(r.run_uniformity)]];
  out.push(kgaSection(st, null, table(["Metric", ...H.map((h) => st.rows[h].label)], rowsDef.map(([n, f]) => [esc(n), ...H.map((h) => f(st.rows[h]))]))));
  // 6 working style
  const ws = S_.workstyle, acts = ["vision", "framework", "agent_tools", "tool_dev", "memory", "other"], aCol = (i) => pal()[[0, 2, 3, 5, 6, 7][i]];
  const legendA = acts.map((a, i) => `<span><i class="sq" style="background:${aCol(i)}"></i>${esc(ws.labels[a])}</span>`).join("");
  out.push(kgaSection(ws, () => ["action_share", "time_share"].map((key) => ({ id: `kga_ws_${key}`, height: 260, kind: "bars", stacked: true, unit: "%",
    title: key === "action_share" ? "Share of actions per activity" : "Share of recorded tool runtime per activity", legendHtml: legendA,
    yLabel: key === "action_share" ? "Share of actions" : "Share of runtime",
    bars: Object.keys(ws.rows).map((h) => ({ label: ws.rows[h].label, sub: key === "action_share" ? `${Math.round(ws.rows[h].actions_per_run)} actions/bridge` : "",
      values: acts.map((a, i) => ({ value: ws.rows[h][key][a] || 0, color: aCol(i) })) })) }))));
  // 7 algorithms + Gaussian deep dive
  const al = S_.algorithms, g = al.gauss;
  const algRows = al.algorithms.filter((x) => al.harnesses.some((h) => al.shares[h][x] > 0));
  const sig = g.sigma || [], bins = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0];
  out.push(kgaSection(al, () => [
    { id: "kga_alg", title: "Bridges on which the agent's tools call the algorithm", height: 24 * algRows.length + 70, kind: "matrix",
      subtitle: "Cell: bridges with at least one tool of the agent that calls the algorithm / bridges the agent worked on",
      rows: algRows.map((x) => ({ label: x })), cols: al.harnesses.map(kgaName),
      cells: algRows.map((x) => al.harnesses.map((h) => { const b = (al.bridges_used[h] || {})[x] || 0, nb = al.bridges[h] || 0;
        return b ? { value: 1 + 9 * b / (nb || 1), text: `${b}/${nb}`,
          tip: `<b>${esc(x)}</b> · ${esc(kgaName(h))}<br>${b} of ${nb} bridges<br>${al.counts[h][x] || 0} of ${al.tools_with_code[h]} tools (${p0(al.shares[h][x] || 0)})` } : null; })) },
    { id: "kga_sigma", title: `Gaussian sigma in ${kgaName(g.agent)}'s calls`, height: 24 * algRows.length + 70, kind: "bars", unit: "",
      subtitle: `${g.calls} calls · ${g.dim["1D"] || 0} × gaussian_filter1d, ${g.dim.nD || 0} × gaussian_filter · ${g.peaks} followed by a peak/arg-max/threshold search`,
      xLabel: "sigma [bins]", yLabel: "Calls",
      bars: bins.map((b, i) => ({ label: i === bins.length - 1 ? `≥${b}` : `${b}–${bins[i + 1]}`,
        values: [{ value: sig.filter((s) => s >= b && (i === bins.length - 1 || s < bins[i + 1])).length, color: kgaCol(g.agent) }] })) }],
    `<div class="card"><div class="card-head"><h3>Gaussian smoothing · how ${esc(kgaName(g.agent))} uses it</h3></div><p class="kga-result" style="padding:0 12px">${esc(g.result)}</p>
     <pre class="kga-code">${g.examples.map((e) => `${esc(e.line)}    # ${esc(e.tool.slice(0, 60))} · sigma ${e.sigma ?? "?"}`).join("\n")}</pre></div>`));
  // 8 re-invention
  const re_ = S_.reinvent;
  out.push(kgaSection(re_, null, table(["Agent", "Tools", "Eligible (not first bridge)", "Re-created own earlier tool", "Similar tool of another agent"],
    Object.entries(re_.rows).map(([h, r]) => [`<i class="sq" style="background:${kgaCol(h)}"></i> ${esc(r.label)}`, r.tools, r.eligible, `${r.reinvented_own} (${p0(r.reinvented_own / Math.max(1, r.eligible))})`, r.similar_other_agent])) +
    (re_.examples.length ? table(["Agent", "New tool", "Bridge (#)", "Earlier own tool", "Bridge (#)"], re_.examples.map((e) => [esc(kgaName(e.lane || e.harness)), esc(e.tool), `${esc(e.bridge)} (#${e.order})`, esc(e.earlier), `${esc(e.earlier_bridge)} (#${e.earlier_order})`])) : "")));
  // 9 repertoire
  const rp = S_.repertoire, rh = kgaLanes(Object.keys(rp.agents));
  out.push(kgaSection(rp, () => [{ id: "kga_rep", title: "Cumulative method families along the bridge sequence", height: 260, kind: "scatter", legendHtml: kgaLegend(rh),
    xUnit: "", yUnit: "", xLabel: "Bridge in the agent's sequence (per study)", yLabel: "Method families known",
    lines: rh.map((h) => ({ points: rp.agents[h].series.map((s) => [s.order, s.cumulative]), color: kgaCol(h), dash: kgaDash(h) })),
    points: rh.flatMap((h) => rp.agents[h].series.map((s) => ({ x: s.order, y: s.cumulative, color: kgaCol(h), s, h }))),
    tip: (q) => `<b>${esc(kgaName(q.h))}</b> · #${q.s.order} ${esc(q.s.bridge)}<br>${q.s.cumulative} families known · new: ${esc(q.s.new.join(", ") || "none")}<br>similarity to previous bridge ${n2(q.s.similarity_prev)}` }]));
  // 10 combined
  const cb = S_.combined;
  out.push(kgaSection(cb, null, table(["Agent", "Bridge", "Tools", "Runs", "Kind", "Tools in the group"],
    cb.groups.map((r) => [esc(kgaName(r.harness)), esc(r.bridge), r.tools, r.runs, r.refinement ? "refinement chain" : "composition", `<span class="kga-ex">${r.names.map(esc).join(" → ")}</span>`]))));
  // 11 study phases and protocol deviations
  const ph = S_.phases;
  if (ph) {
    const sn = ph.sensitivity, vc = ph.v_corrected || {};
    out.push(kgaSection(ph, null,
      `<div class="card"><div class="card-head"><h3>Sequences per agent and study</h3><span class="muted">shared repo = resumed run part that worked on the shared interactive repository</span></div>` +
      table(["Sequence", "Bridges", "Tools", "Tools on shared repo", "Bridges with shared-repo parts", "Order"],
        ph.lanes.map((r) => [esc(r.label), `${r.bridges} / ${r.study_bridges}`, r.tools, r.tools_shared_repo ? `${r.tools_shared_repo} (${p0(r.tools_shared_repo / Math.max(1, r.tools))})` : "0",
          esc(r.bridges_shared_repo.join(", ") || "none"), `<span class="kga-ex">${r.sequence.map(esc).join(" → ")}</span>`])) + "</div>" +
      (sn ? `<div class="card"><div class="card-head"><h3>Sensitivity without the shared-repository tools</h3><span class="muted">${sn.removed} tools removed</span></div>` +
        table(["Measure", "All tools", "Without shared-repo tools"], [
          ["Cramer's V cluster ~ agent", n2(sn.v_harness[0]), n2(sn.v_harness[1])],
          ["Cramer's V cluster ~ bridge", n2(sn.v_bridge[0]), n2(sn.v_bridge[1])],
          ["Re-invented own tools", `${sn.reinvented[0]} / ${sn.eligible[0]}`, `${sn.reinvented[1]} / ${sn.eligible[1]}`]]) + "</div>" : "") +
      (ph.recipe.length ? `<div class="card"><div class="card-head"><h3>Gaussian recipe per sequence</h3></div>` +
        table(["Sequence", "Tools with code", "Tools with Gaussian smoothing", "Share", "Bridge with most of them"],
          ph.recipe.map((r) => [esc(r.label), r.tools, r.gauss_tools, p0(r.share), r.top_bridge ? `${esc(r.top_bridge)} (${r.top_bridge_tools})` : "-"])) + "</div>" : "") +
      (ph.order_diff.length ? `<div class="card"><div class="card-head"><h3>Bridges at different sequence positions</h3></div>` +
        table(["Study", "Bridge", "Position per agent"], ph.order_diff.map((d) => [esc(d.experiment), esc(d.bridge),
          Object.entries(d.positions).map(([k, p]) => `${esc(k)} ${p ? "#" + p : "-"}`).join(" · ")])) + "</div>" : "") +
      `<div class="card"><div class="card-head"><h3>Bias-corrected Cramer's V of cluster membership</h3></div>` +
      table(["Factor", "V (bias-corrected)"], Object.entries(vc).map(([k, x]) => [esc(k), n2(x)])) + "</div>"));
  }
  return out;
}

async function showKga() {
  $("#crumbs").innerHTML = "<b>Knowledge graph · cluster analysis</b>";
  $("#kga-body").innerHTML = `<p class="muted">Computing the analysis (reads the source code of every tool once)…</p>`;
  const a = KGA.data = await getJSON(kgaUrl());
  kgaExpOptions(a);
  if (!a.available) { $("#kga-body").innerHTML = `<p class="muted">${esc(a.message)}</p>`; return; }
  const b = a.basis;
  $("#kga-meta").textContent = `${b.tools} tools (L3) from ${b.runs} study runs on ${b.bridges} bridges · ${Object.entries(b.harness).map(([h, n]) => `${kgaName(h)} ${n}`).join(", ")} · ${b.crosslinks} also_implements cross-links · experiment ${b.experiments.join(", ")}`;
  kgaRender();
}

function kgaExpOptions(a) {
  const sel = $("#kga-exp"); if (!sel) return;
  sel.innerHTML = `<option value="">All studies (pooled)</option>` + (a.experiments_available || []).map((e) => `<option value="${esc(e)}" ${e === KGA.exp ? "selected" : ""}>${esc(e)}</option>`).join("");
}
function initKga() {
  const sel = $("#kga-exp"); if (!sel) return;
  sel.onchange = async (e) => {
    KGA.exp = e.target.value; KGA.data = null;
    if (!$("#kga-view").hidden) { await showKga(); return; }
    if (typeof kxShow === "function" && typeof KV !== "undefined" && KV.tab === "explained") kxShow();
  };
}

function kgaRender() {
  const a = KGA.data; if (!a) return;
  const secs = kgaBuild(a);
  $("#kga-body").innerHTML = `<div class="card kv-summary"><div class="card-head"><h3>Key findings</h3><span class="muted">each is derived in a section below · deterministic, no model calls</span></div>
    <ul class="findings">${a.summary.map((x) => `<li class="key">${esc(x)}</li>`).join("")}</ul></div>
    <nav class="kga-nav">${secs.map((x) => `<a href="#kga-${x.s.id}">${esc(x.s.title.split(":")[0])}</a>`).join("")}</nav>` + secs.map((x) => x.html).join("");
  $("#kga-body").querySelectorAll(".kga-nav a").forEach((l) => l.onclick = (e) => { e.preventDefault(); document.querySelector(l.getAttribute("href")).scrollIntoView({ behavior: "smooth" }); });
  KGA.cards = secs.filter((x) => x.specsBuilder).map((x) => renderCards(document.querySelector(`[data-kga-grid="${x.s.id}"]`), x.specsBuilder, "kg_analysis"));
}
