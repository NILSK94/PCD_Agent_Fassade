"use strict";
// "How the conclusions were reached": a step-by-step explanation of the working-style and learning findings,
// built on the hierarchical knowledge graph (L1 capability -> L2 method -> L3 tool) and the cluster analysis.
// Loaded after kga.js; uses its helpers (KGA, kgaCol, kgaName, p0, n1) and the chart cards.

const KX = { cards: [] };
const kxH = (e) => Object.keys(e.lines);
const pct0 = (v) => Math.round(100 * (v || 0)) + " %";

// ---------------------------------------------------------------- small SVG drawings
function kxLeafSvg(ex, h) {
  const T = th(), c = kgaCol(h), W = 420, rowH = 26;
  const cross = ex.cross || [], H = 150 + Math.max(0, cross.length - 2) * rowH;
  const kindCol = { algorithmic: pal()[2], keyword: T.muted, "run preamble": T.axis };
  const box = (x, y, w, h_, fill, stroke, text, sub, bold) => `<rect x="${x}" y="${y}" width="${w}" height="${h_}" rx="6" fill="${fill}" stroke="${stroke}"/>
    <text x="${x + 8}" y="${y + 16}" font-size="11.5" fill="${bold ? "#fff" : T.text}" font-weight="${bold ? 600 : 500}">${esc(text.slice(0, 34))}</text>
    ${sub ? `<text x="${x + 8}" y="${y + 30}" font-size="10" fill="${bold ? "#fff" : T.muted}">${esc(sub.slice(0, 44))}</text>` : ""}`;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" role="img" aria-label="Graph neighbourhood of ${esc(ex.label)}">`;
  s += `<text x="4" y="12" font-size="10" fill="${T.muted}">L1 capability</text><text x="4" y="62" font-size="10" fill="${T.muted}">L2 main method</text><text x="4" y="112" font-size="10" fill="${T.muted}">L3 tool (leaf)</text>`;
  s += box(96, 0, 180, 24, T.bg, T.axis, (ex.domain || "?").replace(/_/g, " "));
  s += `<line x1="186" y1="24" x2="186" y2="50" stroke="${T.axis}"/>`;
  s += box(96, 50, 180, 24, T.bg, T.axis, ex.primary.replace(/_/g, " "));
  s += `<line x1="186" y1="74" x2="186" y2="100" stroke="${T.axis}"/>`;
  s += box(96, 100, 180, 40, T.bg, c, ex.label, `${ex.lines} lines · ${ex.executions}× run · feeds ${ex.components} comp.`, false)
    .replace(`stroke="${c}"/>`, `stroke="${c}" stroke-width="3"/>`);
  cross.forEach((x, i) => {
    const y = 50 + i * rowH, col = kindCol[x.kind] || T.muted;
    s += `<path d="M276 120 C 300 120, 290 ${y + 12}, 312 ${y + 12}" fill="none" stroke="${col}" stroke-dasharray="4 3"/>`;
    s += `<rect x="312" y="${y}" width="104" height="22" rx="5" fill="${T.bg}" stroke="${col}"/><text x="318" y="${y + 14}" font-size="9.5" fill="${T.text}">${esc(x.family.replace(/_/g, " ").slice(0, 18))}</text>`;
  });
  if (cross.length) s += `<text x="312" y="40" font-size="10" fill="${T.muted}">cross-links (also does…)</text>`;
  return s + "</svg>";
}

function kxRecipeSvg(sigma) {
  // schematic with synthetic counts: the three steps of the recipe on one profile
  const T = th(), c = kgaCol("codex"), n = 48, W = 900, H = 170, pw = 270, gap = 45;
  const raw = Array.from({ length: n }, (_, i) => 3 + 2 * Math.sin(i * 1.7) * Math.cos(i * 0.9) + (i % 5 === 0 ? 2 : 0)
    + 14 * Math.exp(-((i - 12) ** 2) / 3) + 10 * Math.exp(-((i - 33) ** 2) / 2.5)).map((v) => Math.max(0, Math.round(v)));
  const k = Array.from({ length: 7 }, (_, j) => Math.exp(-((j - 3) ** 2) / (2 * sigma * sigma))), ks = k.reduce((a, b) => a + b, 0);
  const sm = raw.map((_, i) => k.reduce((a, w, j) => a + w * raw[Math.min(n - 1, Math.max(0, i + j - 3))], 0) / ks);
  const peaks = sm.map((v, i) => (i > 1 && i < n - 2 && v >= sm[i - 1] && v >= sm[i + 1] && v >= sm[i - 2] && v >= sm[i + 2] && v > 6 ? i : -1)).filter((i) => i >= 0);
  const mx = Math.max(...raw) * 1.1, x = (p, i) => p * (pw + gap) + 10 + i * pw / n, y = (v) => 135 - v / mx * 110;
  const panel = (p, title) => `<text x="${p * (pw + gap) + 10}" y="14" font-size="11.5" font-weight="600" fill="${T.strong}">${title}</text>
    <line x1="${p * (pw + gap) + 10}" y1="136" x2="${p * (pw + gap) + 10 + pw}" y2="136" stroke="${T.axis}"/>`;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Schematic of the smoothing recipe">`;
  s += panel(0, "1 · count points per bin") + panel(1, `2 · smooth (σ ≈ ${sigma} bins)`) + panel(2, "3 · read the peaks");
  raw.forEach((v, i) => { s += `<rect x="${x(0, i)}" y="${y(v)}" width="${pw / n - 1}" height="${135 - y(v)}" fill="${T.axis}"/>`; });
  for (const p of [1, 2]) {
    raw.forEach((v, i) => { s += `<rect x="${x(p, i)}" y="${y(v)}" width="${pw / n - 1}" height="${135 - y(v)}" fill="${T.grid}"/>`; });
    s += `<polyline fill="none" stroke="${c}" stroke-width="2.2" points="${sm.map((v, i) => `${x(p, i) + pw / n / 2},${y(v)}`).join(" ")}"/>`;
  }
  peaks.forEach((i) => { s += `<line x1="${x(2, i) + pw / n / 2}" x2="${x(2, i) + pw / n / 2}" y1="${y(sm[i]) - 4}" y2="136" stroke="${pal()[5]}" stroke-dasharray="3 2"/>
    <circle cx="${x(2, i) + pw / n / 2}" cy="${y(sm[i])}" r="4" fill="${pal()[5]}"/><text x="${x(2, i) + pw / n / 2 + (i > n * 0.6 ? -6 : 6)}" y="${y(sm[i]) - 6}" font-size="10" text-anchor="${i > n * 0.6 ? "end" : "start"}" fill="${T.text}">edge / member</text>`; });
  s += `<text x="10" y="160" font-size="10" fill="${T.muted}">x: station, height or offset along one axis · schematic with made-up counts, only to show the steps</text>`;
  return s + "</svg>";
}

function kxChainSvg(chain) {
  const T = th(), c = kgaCol(chain.harness), names = [...new Set(chain.names)], W = 900, bw = Math.min(250, (W - 20) / names.length - 40);
  let s = `<svg viewBox="0 0 ${W} 90" width="100%" role="img" aria-label="Refinement chain">`;
  names.forEach((n, i) => {
    const x0 = 10 + i * (bw + 40);
    s += `<rect x="${x0}" y="20" width="${bw}" height="44" rx="6" fill="${T.bg}" stroke="${c}"/>`;
    s += `<foreignObject x="${x0 + 6}" y="24" width="${bw - 12}" height="38"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:10.5px;line-height:1.25;color:${T.text}">${esc(n)}</div></foreignObject>`;
    if (i) s += `<path d="M${x0 - 36} 42 L${x0 - 4} 42" stroke="${T.axis}" marker-end="url(#kxarr)"/>`;
  });
  return s + `<defs><marker id="kxarr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="${T.axis}"/></marker></defs>
    <text x="10" y="84" font-size="10" fill="${T.muted}">same component, same run: each version corrects the previous one</text></svg>`;
}

// ---------------------------------------------------------------- the story
function kxStep(n, q, looked, saw, so, inner) {
  return `<section class="kx-step"><div class="kx-num">${n}</div><div class="kx-body"><h3>${esc(q)}</h3>
    <div class="kx-text"><p><b>What we looked at.</b> ${looked}</p><p><b>What we saw.</b> ${saw}</p><p class="kx-so"><b>So:</b> ${so}</p></div>${inner || ""}</div></section>`;
}

function kxRender() {
  const host = $("#kx-body");
  const a = KGA.data;
  if (!a || !a.explain) { host.innerHTML = `<p class="muted">Loading the analysis (reads the source code of every tool once, about 15 s)…</p>`; return; }
  const e = a.explain, hs = kxH(e), name = kgaName, C = kgaCol;
  const legend = kgaLegend(hs);
  const cx = e.gauss.agent, ga = e.alg_shares, tc = e.tools_with_code;
  const ord = ["claude-code", "codex", "dsh"].filter((h) => hs.includes(h));
  const lanes = kgaLanes(Object.keys(e.growth));            // agent, or agent|study when several studies are pooled
  const growthLast = (h) => e.growth[h][e.growth[h].length - 1];
  const specs = {};
  let html = `<div class="kx-intro"><p>This tab explains, step by step and with the graph itself, how the statements about <b>working style</b>,
    <b>Gaussian smoothing</b> and <b>learning across bridges</b> were reached. Every number comes from the recorded runs
    (${a.basis.tools} tools of ${a.basis.runs} study runs); nothing was estimated by a model.</p>
    <p class="muted">Study: <select class="kx-exp" title="Sequences are always counted within one study (each study has its own tool repositories)">
      <option value="">All studies (pooled)</option>${(a.experiments_available || []).map((x) => `<option value="${esc(x)}" ${x === KGA.exp ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></p>
    <p class="muted">Reading aid: in the hierarchical knowledge graph every <b>leaf (L3)</b> is one program an agent wrote. Its parent <b>(L2)</b> is the main
    method the program uses, the grandparent <b>(L1)</b> the capability. <b>Cross-links</b> say "this program also does …".</p></div>`;

  // 1 · one leaf per agent
  html += kxStep(1, "What does a typical leaf of each agent look like?",
    "For each agent we picked one real L3 leaf that is typical for it (it uses the agent's most characteristic algorithm and fed a model component) and drew its place in the graph.",
    ord.map((h) => `${esc(name(h))}: <i>${esc(e.examples[h]?.label || "-")}</i> (${e.examples[h]?.lines ?? "?"} lines)`).join(" · ") + ".",
    "The three agents grow very different leaves: Codex long, multi-method programs named after a bridge part; DeepSeek short probes that print a text picture; Claude mid-sized programs with neighbour searches.",
    `<div class="kx-row">${ord.filter((h) => e.examples[h]).map((h) => `<div class="card kx-card"><div class="card-head"><h3><i class="sq" style="background:${C(h)}"></i> ${esc(name(h))}</h3><span class="muted">${esc(e.examples[h].bridge)}</span></div>
      <div style="padding:6px 12px">${kxLeafSvg(e.examples[h], h)}</div><pre class="kga-code">${esc(e.examples[h].excerpt)}</pre></div>`).join("")}</div>`);

  // 2 · branches
  const methods = e.methods.slice(0, 12);
  specs.branches = () => [{ id: "kx_branches", title: "Leaves per L2 branch, by agent", height: 280, kind: "bars", stacked: true, unit: "", legendHtml: legend, wide: true,
    subtitle: "Each bar is one L2 method node of the graph; its height is the number of L3 leaves (tools) below it", xLabel: "L2 method (main method of the tools)",
    bars: methods.map((m) => ({ label: m.replace(/_/g, " "), values: ord.map((h) => ({ value: e.by_method[m][h] || 0, color: C(h) })) })) }];
  html += kxStep(2, "Which branches of the graph does each agent grow?",
    "We counted, for every L2 method node, how many L3 leaves of each agent hang below it.",
    `Some branches are almost owned by one agent: ${methods.slice(0, 4).map((m) => { const top = ord.reduce((b, h) => ((e.by_method[m][h] || 0) > (e.by_method[m][b] || 0) ? h : b), ord[0]);
      const tot = Object.values(e.by_method[m]).reduce((x, y) => x + y, 0); return `<i>${esc(m.replace(/_/g, " "))}</i> ${pct0((e.by_method[m][top] || 0) / tot)} ${esc(name(top))}`; }).join(", ")}.`,
    "Where a leaf hangs depends a lot on who wrote it. That is the first hint that the graph records working styles, not only bridge knowledge.",
    `<div class="grid" data-kx="branches"></div>`);

  // 3 · leaf size and breadth
  specs.size = () => [
    { id: "kx_lines", title: "How long are the programs?", height: 250, kind: "bars", stacked: true, unit: "%", yLabel: "Share of the agent's tools",
      subtitle: "Code lines of the first version, share of each agent's tools per length class",
      legendHtml: e.line_bins.map((b, i) => `<span><i class="sq" style="background:${pal()[[1, 2, 4, 5, 7][i]]}"></i>${esc(b)} lines</span>`).join(""),
      bars: ord.map((h) => { const tot = e.lines[h].reduce((x, y) => x + y, 0) || 1; return { label: name(h), sub: `median ${Math.round(e.median_lines[h])} lines`,
        values: e.lines[h].map((v, i) => ({ value: v / tot, color: pal()[[1, 2, 4, 5, 7][i]] })) }; }) },
    { id: "kx_breadth", title: "How many methods does one program combine?", height: 250, kind: "bars", stacked: true, unit: "%", yLabel: "Share of the agent's tools",
      subtitle: "Main method + cross-links that are real algorithms (keyword and copied-helper links removed)",
      legendHtml: ["1 method", "2", "3", "4+"].map((b, i) => `<span><i class="sq" style="background:${pal()[[1, 3, 5, 7][i]]}"></i>${b}</span>`).join(""),
      bars: ord.map((h) => { const tot = e.breadth[h].reduce((x, y) => x + y, 0) || 1; return { label: name(h), sub: `mean ${n1(e.families_clean[h])}`,
        values: e.breadth[h].map((v, i) => ({ value: v / tot, color: pal()[[1, 3, 5, 7][i]] })) }; }) }];
  html += kxStep(3, "How big and how broad are the leaves?",
    "For every leaf we read the code length and counted the methods it combines (its main method plus the cross-links that are real algorithms).",
    ord.map((h) => `${esc(name(h))}: median ${Math.round(e.median_lines[h])} lines, ${pct0(e.single_purpose[h])} single-purpose`).join(" · ") +
      `. Codex names ${pct0(e.sentence_names.codex)} of its programs like a sentence ("${esc((e.name_examples.codex || [""])[0])}"), DeepSeek uses short identifiers ("${esc((e.name_examples.dsh || [""])[0])}").`,
    "Codex writes few-but-big programs that measure one bridge part from start to end. DeepSeek writes many small single-question probes. Claude is in between.",
    `<div class="grid" data-kx="size"></div>`);

  // 4 · what the leaves are for
  specs.use = () => [
    { id: "kx_feed", title: "Leaves that fed a model component", height: 230, kind: "bars", unit: "%", yLabel: "Share of the agent's tools",
      subtitle: "A component counts when it was built from the program's measurements (component provenance)",
      bars: ord.map((h) => ({ label: name(h), values: [{ value: e.productive[h], color: C(h) }] })) },
    { id: "kx_vision", title: "Actions that are views (images)", height: 230, kind: "bars", unit: "%", yLabel: "Share of all actions",
      subtitle: "request_view calls among all agent actions",
      bars: ord.map((h) => ({ label: name(h), values: [{ value: e.vision_share[h], color: C(h) }] })) }];
  html += kxStep(4, "What are the leaves used for?",
    "We followed each leaf down to the evidence layer (L4) and the model: did its measurements end up in a built component? And how often did the agent look at images instead?",
    ord.map((h) => `${esc(name(h))}: ${pct0(e.productive[h])} of the programs fed a component, ${pct0(e.vision_share[h])} of the actions are views`).join(" · ") + ".",
    "Codex programs mostly produce model parts directly. DeepSeek's probes mostly help it understand the scene; it also looks at images most often and, in addition, draws text pictures of the cloud.",
    `<div class="grid" data-kx="use"></div>`);

  // 5 · inside the code
  specs.code = () => [
    { id: "kx_alg", title: "Signature algorithms per agent", height: 220, kind: "matrix", wide: false,
      subtitle: "Share of the agent's programs that call it (read from the source code)",
      rows: ["gaussian_filter1d", "find_peaks", "histogram 1D", "text map (character grid)", "KD-tree"].map((x) => ({ label: x })), cols: ord.map(name),
      cells: ["gaussian_filter1d", "find_peaks", "histogram 1D", "text map (character grid)", "KD-tree"].map((x) => ord.map((h) => { const v = ga[h][x] || 0;
        return v ? { value: 1 + 9 * v, text: pct0(v), tip: `<b>${esc(x)}</b> · ${esc(name(h))}<br>${Math.round(v * tc[h])} of ${tc[h]} programs` } : null; })) },
    { id: "kx_sigma", title: `Sigma of ${name(cx)}'s Gaussian calls`, height: 220, kind: "bars", unit: "", xLabel: "sigma [bins]", yLabel: "Calls",
      subtitle: `${e.gauss.calls} calls in ${e.gauss.tools[cx]} programs`,
      bars: [[0, .75], [.75, 1], [1, 1.25], [1.25, 1.5], [1.5, 99]].map(([lo, hi]) => ({ label: hi > 9 ? `≥${lo}` : `${lo}–${hi}`,
        values: [{ value: e.gauss.sigma.filter((s) => s >= lo && s < hi).length, color: C(cx) }] })) }];
  const sig = [...e.gauss.sigma].sort((x, y) => x - y), med = sig.length ? sig[Math.floor(sig.length / 2)] : 0.8;
  html += kxStep(5, "Looking inside the leaves: where does the Gaussian smoothing come from?",
    "The graph stores the source code of every leaf. We searched it for a fixed list of algorithm calls and, for every Gaussian call, read the sigma value and what happens right after it.",
    `${esc(name(cx))} calls Gaussian smoothing in ${e.gauss.tools[cx]} of ${tc[cx]} programs; ${ord.filter((h) => h !== cx).map((h) => `${esc(name(h))} in ${e.gauss.tools[h] || 0} of ${tc[h]}`).join(", ")}.
     ${Math.round(100 * (e.gauss.dim["1D"] || 0) / Math.max(1, e.gauss.calls))} % are 1D calls, the median sigma is ${n1(med)} bins, and in ${Math.round(100 * e.gauss.peaks / Math.max(1, e.gauss.calls))} % a peak, maximum or threshold search follows directly.
     Capping the counts first (np.minimum) is rare (${Math.round(100 * e.gauss.capped / Math.max(1, e.gauss.calls))} %), so it is not part of the recipe.`,
    "Codex has one favourite measuring trick: count points along one axis, smooth the profile a little, read edges and members from the peaks. The other agents never smooth; DeepSeek prints character maps instead, Claude uses KD-tree neighbour searches.",
    `<div class="card"><div class="card-head"><h3>The recipe, step by step (schematic)</h3></div><div style="padding:6px 12px">${kxRecipeSvg(Math.round(med * 10) / 10)}</div>
      ${e.recipe ? `<div class="note">Real example from ${esc(name(cx))}: <i>${esc(e.recipe.tool)}</i> (${esc(e.recipe.bridge)})</div><pre class="kga-code">${esc(e.recipe.excerpt)}</pre>` : ""}</div>
     <div class="grid" data-kx="code"></div>`);

  // 6 · growth along the sequence
  specs.growth = () => [
    { id: "kx_leaves", title: "L3 leaves (tools) known after each bridge", height: 250, kind: "scatter", xUnit: "", yUnit: "",
      xLabel: "Bridge in the agent's sequence (per study)", yLabel: "Tools", legendHtml: kgaLegend(lanes),
      lines: lanes.map((h) => ({ points: e.growth[h].map((r) => [r.order, r.tools]), color: C(h), dash: kgaDash(h) })),
      points: lanes.flatMap((h) => e.growth[h].map((r) => ({ x: r.order, y: r.tools, color: C(h), r, h }))),
      tip: (q) => `<b>${esc(name(q.h))}</b> · #${q.r.order} ${esc(q.r.bridge)}<br>${q.r.tools} tools (+${q.r.new_tools}) · ${q.r.methods} L2 methods` },
    { id: "kx_branches_g", title: "L2 branches (methods) known after each bridge", height: 250, kind: "scatter", xUnit: "", yUnit: "",
      xLabel: "Bridge in the agent's sequence (per study)", yLabel: "Methods", legendHtml: kgaLegend(lanes),
      lines: lanes.map((h) => ({ points: e.growth[h].map((r) => [r.order, r.methods]), color: C(h), dash: kgaDash(h) })),
      points: lanes.flatMap((h) => e.growth[h].map((r) => ({ x: r.order, y: r.methods, color: C(h), r, h }))),
      tip: (q) => `<b>${esc(name(q.h))}</b> · #${q.r.order} ${esc(q.r.bridge)}<br>${q.r.methods} L2 methods · ${q.r.tools} tools` }];
  html += kxStep(6, "Does the graph grow new branches or only new leaves?",
    "We replayed each agent's bridges in the order it processed them and counted after every bridge how many leaves (tools) and how many branches (L2 methods) its part of the graph has.",
    lanes.map((h) => `${esc(name(h))}: ${growthLast(h).tools} leaves but only ${growthLast(h).methods} branches after ${growthLast(h).order} bridges`).join(" · ") + ".",
    "The leaf curves climb steeply, the branch curves only slowly (DeepSeek's is almost flat after bridge 3). Later bridges add few new kinds of methods but many new programs: the agents mostly re-write programs for methods they already know.",
    `<div class="grid" data-kx="growth"></div>`);

  // 7 · re-use
  html += kxStep(7, "Are old leaves copied or called again?",
    "For every leaf we searched the same agent's earlier bridges for a leaf with the same methods and a similar name (more than half of the name words in common), and compared code fingerprints for exact copies.",
    `${ord.map((h) => `${esc(name(h))}: ${e.reinvent[h].reinvented_own} of ${e.reinvent[h].eligible}`).join(" · ")} leaves look like an earlier own leaf; exact code copies: none.`,
    "Hardly anything is rebuilt one-to-one, and nothing is called again: each bridge gets its own, newly written, bridge-specific programs.",
    e.reinvent_examples.length ? `<div class="card"><div class="card-head"><h3>The few look-alikes</h3></div>${table(["Agent", "New leaf", "on", "looks like earlier leaf", "on"],
      e.reinvent_examples.map((x) => [esc(name(x.lane || x.harness)), esc(x.tool), `${esc(x.bridge)} (#${x.order})`, esc(x.earlier), `${esc(x.earlier_bridge)} (#${x.earlier_order})`]))}</div>` : "");

  // 8 · combined links
  html += kxStep(8, "Are leaves combined across bridges?",
    "The graph has a second kind of cross-link, 'combined': two leaves whose measurements built the same model component. We grouped these links and checked whether the leaves come from different runs and whether their names show a chain of corrections.",
    `${e.combined.edges} links form ${e.combined.groups} groups; ${e.combined.within_run} groups lie within one run, ${e.combined.refinement} are chains of corrections of the same program.`,
    "'Combined' does not mean that different methods or older knowledge were put together. It is one program being repaired step by step for one component.",
    e.chain ? `<div class="card"><div class="card-head"><h3>Example chain · ${esc(name(e.chain.harness))} · ${esc(e.chain.bridge)}</h3></div><div style="padding:6px 12px">${kxChainSvg(e.chain)}</div></div>` : "");

  host.innerHTML = html;
  const ks = host.querySelector(".kx-exp");
  if (ks) ks.onchange = (ev) => { KGA.exp = ev.target.value; KGA.data = null; kxShow(); };
  KX.cards = Object.entries(specs).map(([k, b]) => renderCards(host.querySelector(`[data-kx="${k}"]`), b, "kg_explained"));
}

async function kxShow() {
  kxRender();
  if (!KGA.data || !KGA.data.explain) {
    try { KGA.data = await getJSON(kgaUrl()); }
    catch (err) { $("#kx-body").innerHTML = `<p class="muted">Analysis not available: ${esc(err.message)}</p>`; return; }
    if (KV.tab === "explained") kxRender();
  }
}
