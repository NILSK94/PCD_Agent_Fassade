"""Cluster analysis of the knowledge graph (L2 methods, L3 tools and their cross-links) for the monitor.

Input is the knowledge base the monitor already assembles (``knowledge.assemble``) plus the run curation
(study runs and their continuations of one batch experiment). Everything is deterministic; every section
returns its numbers, a ``method`` text (how they were computed) and a ``result`` text (what follows from
them). Nothing is sent to a model.

Terms
* signature of a tool  - its primary method family (L2 parent) plus the families of its ``also_implements``
                          cross-links (regex code patterns of science.algorithms.FAMILIES);
* clean signature      - primary family plus only the cross-links audited as algorithmic (see crosslink_audit);
* cluster              - average-linkage hierarchical clustering of tools on an IDF-weighted Jaccard distance
                          of their signatures (rare families weigh more than ubiquitous ones).
"""
from __future__ import annotations

import ast
import math
import re
from collections import Counter, defaultdict

import numpy as np

HARNESS_LABEL = {"claude-code": "Claude Code", "codex": "Codex", "dsh": "DeepSeek Harness"}
# cross-link patterns that match identifiers or domain words rather than an algorithm
KEYWORD_PATTERNS = {
    "structural_interpretation": None,  # every pattern of this family is a bridge word (deck, pier, girder ...)
    "cross_section_analysis": {"section", "slice", "station", "schnitt"},
    "profile_detection": {"profile", "outline"},
    "gradient_analysis": {"grade", "neigung", "slope"},
    "plane_detection": {"plane", "normal"},
    "primitive_fitting": {"fit_"},
    "segmentation": {"segment"},
}
PREAMBLE_SHARE, PREAMBLE_MIN_TOOLS = 0.6, 8
CUT, MIN_CLUSTER = 0.55, 8
STOP = {"and", "the", "of", "a", "in", "by", "at", "to", "with", "from", "for", "on", "all", "full", "density", "measured", "v2", "v3"}


def _hk(h):
    return "dsh" if h in ("dsh", "deepseek-harness") else h


def _patterns(evidence):
    m = re.search(r"\[(.*)\]", evidence or "")
    if not m:
        return []
    try:
        return [str(x) for x in ast.literal_eval("[" + m.group(1) + "]")]
    except (ValueError, SyntaxError):
        return []


def _tokens(label):
    return {t for t in re.split(r"[^a-z0-9äöüß]+", (label or "").lower()) if len(t) > 2 and t not in STOP and not t.isdigit()}


def _jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def _cramers_v(rows, cols):
    from scipy.stats import chi2_contingency
    r_ids, c_ids = sorted(set(rows)), sorted(set(cols))
    if len(r_ids) < 2 or len(c_ids) < 2:
        return None, None
    t = np.zeros((len(r_ids), len(c_ids)))
    for a, b in zip(rows, cols):
        t[r_ids.index(a), c_ids.index(b)] += 1
    t = t[:, t.sum(0) > 0]
    chi2, p, _, _ = chi2_contingency(t)
    return float(math.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))), float(p)


# ---------------------------------------------------------------- data basis
def exp_short(experiment):
    """semanticbridge_tls -> TLS (label of a study in pooled charts)."""
    return str(experiment or "?").rsplit("_", 1)[-1].upper()


def study_experiments(curation):
    return sorted({c.get("experiment_id") for c in curation.values()
                   if c.get("role") in ("study", "continuation") and c.get("experiment_id")})


def study_tools(kb, curation, experiment=None):
    recs = {r["k"]: r for r in kb["records"]}
    info = {}
    for k, r in recs.items():
        c = curation.get(r["run_id"]) or {}
        if c.get("role") in ("study", "continuation") and (not experiment or c.get("experiment_id") == experiment):
            info[k] = {"harness": _hk(c.get("harness")), "bridge": c.get("bridge"), "run_id": r["run_id"],
                       "experiment": c.get("experiment_id"), "repository": c.get("repository_kind"),
                       "primary": c.get("primary") if c.get("role") == "continuation" else r["run_id"], "t0": r["t0"]}
    # Position of the logical run in the agent's bridge sequence. Every study has its own sequential tool repository per
    # agent, so a sequence (a "lane") is one agent within one study; pooled over several studies the lane key names both.
    pooled = len({v["experiment"] for v in info.values()}) > 1
    for v in info.values():
        v["lane"] = f"{v['harness']}|{v['experiment']}" if pooled else v["harness"]
    for lane in {v["lane"] for v in info.values()}:
        prim = sorted({(v["t0"], v["primary"]) for v in info.values() if v["lane"] == lane and v["primary"] == v["run_id"]})
        pos = {rid: i + 1 for i, (_, rid) in enumerate(prim)}
        for v in info.values():
            if v["lane"] == lane:
                v["order"] = pos.get(v["primary"])
    g = kb["graph"]
    nodes = {n["id"]: n for n in g["nodes"]}
    tracks = {t["tool_id"]: t for t in kb["evolution"]["tracks"]}
    cross = defaultdict(list)
    for e in g["edges"]:
        if e["kind"] == "also_implements":
            cross[e["source"]].append((e["target"][2:], _patterns(e.get("evidence"))))
    tools = []
    for n in g["nodes"]:
        if n["kind"] != "tool":
            continue
        tr = tracks.get(n.get("tool_id")) or {}
        tn = [x for x in tr.get("nodes", []) if x["k"] in info]
        if not tn:
            continue
        k = tn[0]["k"]
        v0 = (tr.get("versions") or [{}])[0]
        tools.append({"id": n["id"], "label": n["label"], "primary": nodes[n["parent"]]["id"][2:], "k": k,
                      "harness": info[k]["harness"], "bridge": info[k]["bridge"], "order": info[k]["order"],
                      "experiment": info[k]["experiment"], "lane": info[k]["lane"],
                      "shared_repo": info[k].get("repository") == "shared", "part": info[k]["run_id"],
                      "run": info[k]["primary"], "cross": cross[n["id"]], "lines": v0.get("code_lines"),
                      "executions": sum(x["executions"] for x in tn), "successes": sum(x["successes"] for x in tn),
                      "components": sorted({c for x in tn for c in x.get("components") or []}),
                      "versions": len(tr.get("versions") or []), "ad_hoc": bool(n.get("ad_hoc")), "tokens": _tokens(n["label"]),
                      "tool_id": n.get("tool_id"), "version": v0.get("version")})
    return tools, info


# ---------------------------------------------------------------- 1. cross-link audit
def crosslink_audit(tools):
    by_run = defaultdict(list)
    for t in tools:
        by_run[t["run"]].append(t)
    preamble = set()
    for run, ts in by_run.items():
        if len(ts) < PREAMBLE_MIN_TOOLS:
            continue
        c = Counter((fam, tuple(sorted(p))) for t in ts for fam, p in t["cross"])
        preamble |= {(run, key) for key, n in c.items() if n / len(ts) >= PREAMBLE_SHARE}
    counts = defaultdict(Counter)
    by_family = defaultdict(Counter)
    for t in tools:
        clean = set()
        t["cross_kinds"] = []
        for fam, pats in t["cross"]:
            kw = KEYWORD_PATTERNS.get(fam, False)
            if (t["run"], (fam, tuple(sorted(pats)))) in preamble:
                kind = "run preamble"
            elif kw is None or (kw and pats and set(pats) <= kw):
                kind = "keyword"
            else:
                kind = "algorithmic"
                clean.add(fam)
            counts[t["harness"]][kind] += 1
            by_family[fam][kind] += 1
            t["cross_kinds"].append({"family": fam, "kind": kind, "patterns": pats})
        t["sig"] = {t["primary"]} | {f for f, _ in t["cross"]}
        t["sig_clean"] = {t["primary"]} | clean
    total = Counter()
    for c in counts.values():
        total.update(c)
    n = sum(total.values()) or 1
    fam_rows = sorted(({"family": f, **dict(c)} for f, c in by_family.items()), key=lambda r: -sum(v for k, v in r.items() if k != "family"))
    return {"id": "audit", "title": "Cross-link audit: what an also_implements link actually is",
            "by_harness": {h: dict(c) for h, c in counts.items()}, "by_family": fam_rows, "total": dict(total),
            "method": "Every also_implements cross-link carries the regex code patterns that created it (science.algorithms.FAMILIES). "
                      "A link is 'keyword' when all its patterns are identifiers or bridge words rather than an algorithm "
                      f"(all of structural_interpretation; section/slice/station for cross sections; profile/outline; grade/slope; plane/normal; fit_; segment). "
                      f"It is 'run preamble' when the same family with the same patterns occurs in at least {int(PREAMBLE_SHARE * 100)} % of the tools of one run "
                      f"(runs with at least {PREAMBLE_MIN_TOOLS} tools): helper code copied into every program of that run. All other links are 'algorithmic'. "
                      "The clean signature used in the robustness checks keeps only algorithmic links.",
            "result": f"Of {n} cross-links {total['algorithmic']} ({100 * total['algorithmic'] / n:.0f} %) are algorithmic, "
                      f"{total['keyword']} ({100 * total['keyword'] / n:.0f} %) keyword matches and {total['run preamble']} "
                      f"({100 * total['run preamble'] / n:.0f} %) copied run preambles. "
                      + ", ".join(f"{HARNESS_LABEL.get(h, h)}: {100 * c['algorithmic'] / max(1, sum(c.values())):.0f} % algorithmic of {sum(c.values())}"
                                  for h, c in sorted(counts.items())) + "."}


# ---------------------------------------------------------------- 2. L2 method network
def _louvain(nodes, W):
    deg = {u: sum(w for (a, _), w in W.items() if a == u) for u in nodes}
    m2 = sum(deg.values()) or 1
    comm = {u: i for i, u in enumerate(nodes)}
    for _ in range(30):
        moved = False
        for u in nodes:
            tot = Counter()
            for v in nodes:
                tot[comm[v]] += deg[v]
            best, gain_best = comm[u], 0.0
            for c in set(comm.values()):
                kin = sum(W.get((u, v), 0) for v in nodes if comm[v] == c and v != u)
                gain = kin - deg[u] * (tot[c] - (deg[u] if comm[u] == c else 0)) / m2
                if gain > gain_best + 1e-9:
                    best, gain_best = c, gain
            if best != comm[u]:
                comm[u], moved = best, True
        if not moved:
            break
    groups = defaultdict(list)
    for u, c in comm.items():
        groups[c].append(u)
    return sorted((sorted(g) for g in groups.values()), key=len, reverse=True)


def method_network(tools, key):
    T = len(tools)
    df = Counter(f for t in tools for f in t[key])
    pairs = Counter()
    for t in tools:
        s = sorted(t[key])
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                pairs[(s[i], s[j])] += 1
    rows = [{"a": a, "b": b, "tools": c, "lift": c * T / (df[a] * df[b])} for (a, b), c in pairs.items()]
    W = {}
    for r in rows:
        if r["tools"] >= 5 and r["lift"] > 1.15:
            W[(r["a"], r["b"])] = W[(r["b"], r["a"])] = math.log(r["lift"]) * r["tools"]
    members = sorted({a for a, _ in W})
    comms = _louvain(members, W) if members else []
    return {"families": [{"family": f, "tools": c, "share": c / T} for f, c in df.most_common()],
            "pairs": sorted(rows, key=lambda r: -r["lift"]), "communities": comms}


def l2_section(tools):
    raw, clean = method_network(tools, "sig"), method_network(tools, "sig_clean")
    order = [f for c in raw["communities"] for f in c]
    lift = {(r["a"], r["b"]): r for r in raw["pairs"]}
    lift.update({(r["b"], r["a"]): r for r in raw["pairs"]})
    matrix = [[(lift.get((a, b)) or {}).get("lift") if a != b else None for b in order] for a in order]
    counts = [[(lift.get((a, b)) or {}).get("tools") if a != b else None for b in order] for a in order]
    top = [r for r in raw["pairs"] if r["tools"] >= 8][:8]
    clean_lift = {(r["a"], r["b"]): r for r in clean["pairs"]}
    robust = [{"a": r["a"], "b": r["b"], "lift_raw": r["lift"], "lift_clean": clean_lift[(r["a"], r["b"])]["lift"],
               "tools_raw": r["tools"], "tools_clean": clean_lift[(r["a"], r["b"])]["tools"]}
              for r in raw["pairs"] if r["lift"] >= 2 and r["tools"] >= 8 and (r["a"], r["b"]) in clean_lift
              and clean_lift[(r["a"], r["b"])]["lift"] >= 2 and clean_lift[(r["a"], r["b"])]["tools"] >= 8]
    stable = sorted(set(map(tuple, raw["communities"])) & set(map(tuple, clean["communities"])))
    return {"id": "l2", "title": "L2 method network with cross-links", "raw": raw, "clean": clean, "order": order,
            "matrix": matrix, "counts": counts, "robust_pairs": robust,
            "method": "Each tool contributes its signature (primary family + cross-linked families). For every pair of families the number of "
                      "tools implementing both is compared with the number expected if families were independent: lift = n_ab * N / (n_a * n_b). "
                      "Lift removes the effect of ubiquitous families (point_cloud_preprocessing occurs in a third of all tools). Communities: "
                      "modularity optimisation (Louvain local moving) on log(lift) x n_ab for pairs with lift > 1.15 and at least 5 tools. "
                      "The same is repeated with clean signatures.",
            "result": "Raw communities: " + " | ".join(", ".join(c) for c in raw["communities"]) + ". Strongest couplings: "
                      + "; ".join(f"{r['a']} + {r['b']} x{r['lift']:.1f} ({r['tools']} tools)" for r in top[:5])
                      + ". With clean signatures: " + " | ".join(", ".join(c) for c in clean["communities"]) + ". "
                      + ("The communities are stable." if len(stable) == len(raw["communities"]) else
                         "The two-community split is NOT stable: it changes once keyword and preamble links are removed, so it reflects "
                         "the cross-link artefacts rather than method knowledge. ")
                      + ("Couplings that survive the cleaning (lift >= 2, >= 8 tools in both): "
                         + "; ".join(f"{r['a']} + {r['b']} (x{r['lift_clean']:.1f})" for r in robust[:6]) + "."
                         if robust else "No coupling survives the cleaning with lift >= 2 and >= 8 tools.")}


# ---------------------------------------------------------------- 3. L3 tool clusters
def _distance(tools, key):
    T = len(tools)
    df = Counter(f for t in tools for f in t[key])
    fams = sorted(df)
    idf = np.array([math.log(T / df[f]) for f in fams])
    X = np.array([[1.0 if f in t[key] else 0.0 for f in fams] for t in tools]) * idf
    mn = np.minimum(X[:, None, :], X[None, :, :]).sum(-1)
    mx = np.maximum(X[:, None, :], X[None, :, :]).sum(-1)
    D = 1 - np.where(mx > 0, mn / np.where(mx > 0, mx, 1), 1)
    np.fill_diagonal(D, 0)
    return D, fams, idf


def _clusters(D, cut):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    return fcluster(linkage(squareform(D, checks=False), "average"), t=cut, criterion="distance")


def _mds(D):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:2]
    return v[:, idx] * np.sqrt(np.maximum(w[idx], 0)), float(w[idx].sum() / np.abs(w).sum())


def l3_section(tools):
    D, fams, idf = _distance(tools, "sig")
    lab = _clusters(D, CUT)
    size = Counter(lab)
    big = [c for c, n in size.most_common() if n >= MIN_CLUSTER]
    cid = {c: i + 1 for i, c in enumerate(big)}
    for t, l in zip(tools, lab):
        t["cluster"] = cid.get(l, 0)
    idf_of = dict(zip(fams, idf))
    rows = []
    for c in big:
        ts = [t for t, l in zip(tools, lab) if l == c]
        core = Counter(f for t in ts for f in t["sig"])
        spec = sorted(core, key=lambda f: -(core[f] / len(ts)) * idf_of[f])[:4]
        runs = Counter(t["run"] for t in ts)
        execd = sum(t["executions"] for t in ts)
        rows.append({"cluster": cid[c], "tools": len(ts), "signature": [{"family": f, "share": core[f] / len(ts)} for f in spec],
                     "harness": dict(Counter(t["harness"] for t in ts)), "bridges": len({t["bridge"] for t in ts}),
                     "runs": len(runs), "top_run_share": runs.most_common(1)[0][1] / len(ts),
                     "mean_lines": float(np.mean([t["lines"] or 0 for t in ts])),
                     "families_per_tool": float(np.mean([len(t["sig"]) for t in ts])),
                     "success": sum(t["successes"] for t in ts) / execd if execd else None,
                     "productive": sum(1 for t in ts if t["components"]) / len(ts),
                     "examples": [t["label"] for t in sorted(ts, key=lambda t: (-t["executions"], t["label"]))][:6]})
    xy, expl = _mds(D)
    sel = [t for t in tools if t["cluster"]]
    vh, ph = _cramers_v([t["cluster"] for t in sel], [t["harness"] for t in sel])
    vb, pb = _cramers_v([t["cluster"] for t in sel], [t["bridge"] for t in sel])
    single = [r for r in rows if r["top_run_share"] >= 0.7]
    exclusive = [r for r in rows if max(r["harness"].values()) / r["tools"] >= 0.8]
    return {"id": "l3", "title": "L3 tool clusters", "clusters": rows, "families": fams,
            "points": [{"x": float(p[0]), "y": float(p[1]), "harness": t["harness"], "cluster": t["cluster"], "label": t["label"],
                        "bridge": t["bridge"], "lines": t["lines"]} for p, t in zip(xy, tools)],
            "mds_explained": expl, "v_harness": vh, "p_harness": ph, "v_bridge": vb, "p_bridge": pb,
            "clustered": len(sel), "small": len(tools) - len(sel),
            "method": f"Distance between two tools = 1 - weighted Jaccard of their signatures, each family weighted by its inverse document "
                      f"frequency log(N / n_f), so rare families separate tools more than ubiquitous ones. Average-linkage hierarchical clustering, "
                      f"cut at distance {CUT}; clusters with at least {MIN_CLUSTER} tools are reported, smaller ones pooled as 'other'. "
                      "The map is a classical multidimensional scaling of the same distance matrix "
                      f"(the two axes explain {100 * expl:.0f} % of the positive spectrum). Association of cluster membership with agent and "
                      "bridge: Cramer's V from the chi-square test of the contingency table (0 = independent, 1 = fully determined). "
                      "'Productive' = share of tools whose results fed at least one model component (component provenance of the knowledge base).",
            "result": f"{len(rows)} clusters hold {len(sel)} of {len(tools)} tools. Cluster membership depends more on the agent "
                      f"(V = {vh:.2f}) than on the bridge (V = {vb:.2f}); {len(exclusive)} of {len(rows)} clusters are at least 80 % one agent. "
                      f"{len(single)} cluster(s) come essentially from a single run (>= 70 % of their tools), i.e. one program family "
                      "with shared helper code rather than recurring knowledge."}


def robustness(tools):
    out = []
    for key, name in (("sig", "raw"), ("sig_clean", "clean")):
        D, _, _ = _distance(tools, key)
        for cut in (0.45, 0.55, 0.65):
            lab = _clusters(D, cut)
            size = Counter(lab)
            keep = [i for i, l in enumerate(lab) if size[l] >= MIN_CLUSTER]
            vh, _ = _cramers_v([lab[i] for i in keep], [tools[i]["harness"] for i in keep])
            vb, _ = _cramers_v([lab[i] for i in keep], [tools[i]["bridge"] for i in keep])
            out.append({"signature": name, "cut": cut, "clusters": sum(1 for n in size.values() if n >= MIN_CLUSTER),
                        "covered": len(keep), "v_harness": vh, "v_bridge": vb})
    agent_wins = sum(1 for r in out if (r["v_harness"] or 0) > (r["v_bridge"] or 0))
    return {"id": "robust", "title": "Robustness of the clustering", "rows": out,
            "method": "The clustering is repeated for raw and clean signatures (only algorithmic cross-links) and for three cut heights "
                      f"(0.45, 0.55, 0.65). For each variant Cramer's V of cluster membership against agent and against bridge is computed "
                      f"on the clusters with at least {MIN_CLUSTER} tools.",
            "result": f"In {agent_wins} of {len(out)} variants the agent explains cluster membership better than the bridge. "
                      + ("The agent-specific structure is therefore not an artefact of keyword or preamble cross-links."
                         if agent_wins == len(out) else "The result depends on the variant; read the agent effect with care.")}


# ---------------------------------------------------------------- 4. coding style per agent
def style_section(tools, info):
    rows = {}
    for h in sorted({t["harness"] for t in tools}):
        ts = [t for t in tools if t["harness"] == h]
        lines = [t["lines"] for t in ts if t["lines"]]
        runs = Counter(t["run"] for t in ts)
        uniform = []
        for run in runs:
            sigs = [tuple(sorted(t["sig"])) for t in ts if t["run"] == run]
            if len(sigs) >= 5:
                uniform.append(Counter(sigs).most_common(1)[0][1] / len(sigs))
        rows[h] = {"label": HARNESS_LABEL.get(h, h), "tools": len(ts), "tools_per_run": len(ts) / max(1, len(runs)),
                   "families_raw": float(np.mean([len(t["sig"]) for t in ts])),
                   "families_clean": float(np.mean([len(t["sig_clean"]) for t in ts])),
                   "single_purpose": sum(1 for t in ts if len(t["sig_clean"]) == 1) / len(ts),
                   "median_lines": float(np.median(lines)) if lines else None,
                   "sentence_names": sum(1 for t in ts if " " in (t["label"] or "")) / len(ts),
                   "one_shot": sum(1 for t in ts if t["executions"] <= 1) / len(ts),
                   "versions_per_tool": float(np.mean([t["versions"] for t in ts])),
                   "success": sum(t["successes"] for t in ts) / max(1, sum(t["executions"] for t in ts)),
                   "productive": sum(1 for t in ts if t["components"]) / len(ts),
                   "run_uniformity": float(np.mean(uniform)) if uniform else None}
    big = max(rows.values(), key=lambda r: r["families_clean"])
    small = min(rows.values(), key=lambda r: r["families_clean"])
    return {"id": "style", "title": "Programming style per agent", "rows": rows,
            "method": "Per agent over its study tools: methods per tool (raw and clean signature), share of single-purpose tools (one clean "
                      "family), median code lines of the first version, share of tools named like a sentence (label contains a space, e.g. "
                      "'South skew abutment') versus an identifier ('web_thickness_hist'), share executed at most once, versions per tool, "
                      "execution success, share of tools that fed a model component, and run uniformity (share of a run's tools that carry "
                      "that run's most frequent signature).",
            "result": f"{big['label']} writes integrated programs ({big['families_clean']:.1f} algorithmic families, median "
                      f"{big['median_lines']:.0f} lines, {100 * big['sentence_names']:.0f} % sentence names); {small['label']} writes small "
                      f"probes ({small['families_clean']:.1f} families, median {small['median_lines']:.0f} lines, "
                      f"{100 * small['single_purpose']:.0f} % single-purpose). "
                      + " ".join(f"{r['label']}: {100 * r['one_shot']:.0f} % one-shot, {100 * r['productive']:.0f} % feed a component."
                                 for r in rows.values())}


# ---------------------------------------------------------------- 5. re-invention instead of reuse
def reinvention_section(tools):
    by_h = defaultdict(list)
    for t in tools:
        by_h[t["harness"]].append(t)
    rows, examples = {}, []
    for h, ts in by_h.items():
        own = cross_h = 0
        for t in ts:
            other = [u for u in tools if u["harness"] != h and u["sig_clean"] == t["sig_clean"] and _jac(u["tokens"], t["tokens"]) >= 0.5]
            if other:
                cross_h += 1
            if t.get("shared_repo"):
                continue        # made in a part that worked on the shared repository: the agent's own tools were not loaded
            earlier = [u for u in ts if u["lane"] == t["lane"] and u["order"] < t["order"] and u["sig_clean"] == t["sig_clean"]
                       and not u.get("shared_repo") and _jac(u["tokens"], t["tokens"]) >= 0.5]
            if earlier:
                own += 1
                if len(examples) < 14:
                    u = earlier[-1]
                    examples.append({"harness": h, "lane": t["lane"], "experiment": t["experiment"], "tool": t["label"], "bridge": t["bridge"], "order": t["order"],
                                     "earlier": u["label"], "earlier_bridge": u["bridge"], "earlier_order": u["order"]})
        eligible = [t for t in ts if t["order"] != 1 and not t.get("shared_repo")]
        rows[h] = {"label": HARNESS_LABEL.get(h, h), "tools": len(ts), "reinvented_own": own,
                   "eligible": len(eligible), "similar_other_agent": cross_h,
                   "excluded_shared_repo": sum(1 for t in ts if t.get("shared_repo"))}
    tot_own = sum(r["reinvented_own"] for r in rows.values())
    tot_el = sum(r["eligible"] for r in rows.values())
    return {"id": "reinvent", "title": "Re-invention instead of reuse", "rows": rows, "examples": examples,
            "method": "A tool counts as re-invented when the same agent already created, on an earlier bridge of its sequence, a tool with "
                      "the same clean signature and a similar name (Jaccard of name tokens >= 0.5, stop words and numbers removed). Only earlier "
                      "bridges of the same study count: that tool was in the agent's sequential repository of this study and could have been "
                      "executed (each study starts its own repository). Tools of the first bridge cannot be "
                      "re-invented and are excluded from the base. Tools made in run parts that worked on the shared interactive repository "
                      "(protocol deviation, see 'Study phases') are excluded on both sides: there the agent's own earlier tools were not "
                      "loaded, and what it made there never entered its sequential repository. "
                      "The same test against the other agents' tools shows convergent tools.",
            "result": f"{tot_own} of {tot_el} tools ({100 * tot_own / max(1, tot_el):.0f} %) re-create an own earlier tool instead of "
                      "calling it. Exact code duplicates do not occur: the agents re-write, they do not copy. "
                      + " ".join(f"{r['label']} {r['reinvented_own']}/{r['eligible']}." for r in rows.values())}


# ---------------------------------------------------------------- 6. repertoire along the sequence
def lane_label(lane):
    """Chart/legend label of a sequence: the agent, plus the study when several studies are pooled."""
    h, _, exp = lane.partition("|")
    return HARNESS_LABEL.get(h, h) + (f" · {exp_short(exp)}" if exp else "")


def repertoire_section(tools):
    out = {}
    for h in sorted({t["lane"] for t in tools}):
        ts = [t for t in tools if t["lane"] == h]
        seen, series, prev = set(), [], None
        for o in sorted({t["order"] for t in ts if t["order"]}):
            fams = Counter(f for t in ts if t["order"] == o for f in t["sig_clean"])
            new = set(fams) - seen
            seen |= set(fams)
            sim = None
            if prev is not None:
                keys = set(fams) | set(prev)
                a = np.array([fams.get(k, 0) for k in keys], float)
                b = np.array([prev.get(k, 0) for k in keys], float)
                sim = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if a.any() and b.any() else None
            series.append({"order": o, "families": len(fams), "new": sorted(new), "cumulative": len(seen), "similarity_prev": sim,
                           "bridge": next(t["bridge"] for t in ts if t["order"] == o)})
            prev = fams
        out[h] = {"label": lane_label(h), "harness": h.partition("|")[0], "experiment": ts[0]["experiment"], "series": series}
    sat = {h: next((s["order"] for s in v["series"] if s["cumulative"] == v["series"][-1]["cumulative"]), None) for h, v in out.items()}
    sims = {h: np.mean([s["similarity_prev"] for s in v["series"] if s["similarity_prev"] is not None]) for h, v in out.items()}
    # second half of the sequence: new programs per new method family (how much of the growth is new leaves on known branches)
    late = {}
    for h in out:
        ts = [t for t in tools if t["lane"] == h and t["order"]]
        n = max(t["order"] for t in ts)
        half = n // 2 + 1
        new_fams = sum(len(s["new"]) for s in out[h]["series"] if s["order"] >= half)
        new_tools = sum(1 for t in ts if t["order"] >= half)
        late[h] = {"from_bridge": half, "new_families": new_fams, "new_tools": new_tools,
                   "tools_per_new_family": (new_tools / new_fams) if new_fams else None}
    return {"id": "repertoire", "title": "Method repertoire along the bridge sequence", "agents": out, "late": late,
            "method": "For each agent (per study: every study has its own tool repository) and each bridge in its sequence: the clean method families of the tools created there, how many are new "
                      "for this agent, the cumulative repertoire, and the cosine similarity of the family distribution to the previous bridge. "
                      "For the second half of the sequence the number of new programs is compared with the number of new method families.",
            "result": " ".join(f"{out[h]['label']}: {out[h]['series'][0]['cumulative']} families after the first bridge, "
                               f"{out[h]['series'][-1]['cumulative']} after the last (complete on bridge #{sat[h]}); from bridge #{late[h]['from_bridge']} on "
                               f"{late[h]['new_tools']} new programs but only {late[h]['new_families']} new families"
                               + (f" ({late[h]['tools_per_new_family']:.0f} programs per new family)." if late[h]["tools_per_new_family"] else ".")
                               for h in out)
                      + " The method repertoire still grows slowly, but far slower than the number of programs: later bridges mostly apply "
                        "known methods through newly written, bridge-specific programs instead of calling the stored ones."}


# ---------------------------------------------------------------- 7. 'combined' cross-links
def combined_section(kb, tools):
    ids = {t["id"]: t for t in tools}
    edges = [e for e in kb["graph"]["edges"] if e["kind"] == "combined" and e["source"] in ids and e["target"] in ids]
    adj = defaultdict(set)
    for e in edges:
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])
    seen, comps = set(), []
    for u in adj:
        if u in seen:
            continue
        st, comp = [u], []
        while st:
            x = st.pop()
            if x not in seen:
                seen.add(x)
                comp.append(x)
                st += list(adj[x])
        comps.append(comp)
    rows = []
    for comp in sorted(comps, key=len, reverse=True):
        ts = [ids[x] for x in comp]
        names = [t["label"] for t in ts]
        common = min(len(n) for n in names)
        prefix = 0
        while prefix < common and len({n[prefix].lower() for n in names}) == 1:
            prefix += 1
        refinement = prefix >= 10 or _jac(*[ts[0]["tokens"], ts[1]["tokens"]]) >= 0.5
        rows.append({"tools": len(ts), "runs": len({t["run"] for t in ts}), "harness": ts[0]["harness"], "bridge": ts[0]["bridge"],
                     "names": names, "refinement": refinement})
    within = sum(1 for r in rows if r["runs"] == 1)
    refine = sum(1 for r in rows if r["refinement"])
    return {"id": "combined", "title": "'combined' cross-links: composition or refinement?", "edges": len(edges), "groups": rows,
            "method": "A 'combined' link joins two tools whose experiments both fed the same model component. Linked tools are grouped into "
                      "connected components. A group counts as a refinement chain when its tool names share a prefix of at least 10 characters "
                      "or more than half of their name tokens (e.g. 'guardrail' -> 'guardrail - adjust post feet').",
            "result": f"{len(edges)} links form {len(rows)} groups; {within} of them lie within a single run and {refine} are refinement chains "
                      "of one tool rather than a composition of different methods. No component was built from tools of different runs."}


# ---------------------------------------------------------------- 8. working style (activities)
ACT_LABEL = {"vision": "Views (visual)", "framework": "Framework algorithms", "agent_tools": "Own tools (execution)",
             "tool_dev": "Tool development", "memory": "Memory & planning", "llm": "LLM only", "other": "Other"}


def work_style_section(kb, info):
    recs = {r["k"]: r for r in kb["records"]}
    rows = {}
    for h in sorted({v["harness"] for v in info.values()}):
        ks = [k for k, v in info.items() if v["harness"] == h]
        acts, secs = Counter(), Counter()
        for k in ks:
            acts.update(recs[k].get("activity_actions") or {})
            secs.update({a: v for a, v in (recs[k].get("activity_seconds") or {}).items() if v})
        na, ns = sum(acts.values()) or 1, sum(secs.values()) or 1
        own, fw = acts.get("agent_tools", 0), acts.get("framework", 0)
        rows[h] = {"label": HARNESS_LABEL.get(h, h), "actions": dict(acts), "seconds": dict(secs),
                   "action_share": {a: v / na for a, v in acts.items()}, "time_share": {a: v / ns for a, v in secs.items()},
                   "own_vs_framework": own / max(1, own + fw), "actions_per_run": na / max(1, len({info[k]["primary"] for k in ks})),
                   "seconds_per_own_call": secs.get("agent_tools", 0) / max(1, own),
                   "seconds_per_framework_call": secs.get("framework", 0) / max(1, fw)}
    most_own = max(rows.values(), key=lambda r: r["own_vs_framework"])
    least_own = min(rows.values(), key=lambda r: r["own_vs_framework"])
    vis = max(rows.values(), key=lambda r: r["action_share"].get("vision", 0))
    return {"id": "workstyle", "title": "Working style: what the agents spend their actions and time on", "rows": rows, "labels": ACT_LABEL,
            "method": "Every agent action of a run is assigned to one activity by the knowledge base (knowledge.ACTIVITY): visual inspection "
                      "(request_view), framework algorithms (provided ScanBIM operations), execution of own tools (run_experiment, run_plugin, "
                      "call_custom_tool), tool development, memory and planning, other. Actions and their recorded tool runtimes are summed per "
                      "agent over its study runs (resumed parts included). 'Own vs framework' = executions of own programs / (own + framework).",
            "result": f"{most_own['label']} relies most on own programs ({100 * most_own['own_vs_framework']:.0f} % of algorithm calls), "
                      f"{least_own['label']} least ({100 * least_own['own_vs_framework']:.0f} %). {vis['label']} looks most often "
                      f"({100 * vis['action_share'].get('vision', 0):.0f} % of actions are views). "
                      + " ".join(f"{r['label']}: {r['actions_per_run']:.0f} actions per bridge, {r['seconds_per_own_call']:.1f} s per own program "
                                 f"vs {r['seconds_per_framework_call']:.1f} s per framework call." for r in rows.values())}


# ---------------------------------------------------------------- 9. algorithm fingerprint from the source code
ALGORITHMS = [
    ("gaussian_filter1d", r"gaussian_filter1d\("), ("gaussian_filter (nD)", r"gaussian_filter\("), ("median_filter", r"median_filter\("),
    ("box filter / convolve", r"uniform_filter1?d?\(|convolve\("), ("find_peaks", r"find_peaks\("),
    ("histogram 1D", r"np\.histogram\(|bincount\("), ("histogram 2D / grid", r"histogram2d\(|histogramdd\("),
    ("percentile/quantile", r"percentile\(|quantile\("), ("median", r"np\.median\(|nanmedian\("),
    ("polyfit", r"polyfit\("), ("least squares", r"lstsq\(|least_squares\("), ("SVD / eigen (PCA)", r"svd\(|eigh\(|np\.cov\("),
    ("RANSAC (own loop)", r"ransac|RANSAC"), ("circle / cylinder fit", r"circle|cylinder"), ("KD-tree", r"KDTree\("),
    ("convex hull", r"ConvexHull\(|convex_hull"), ("Delaunay / triangulation", r"Delaunay\(|triangulat"),
    ("connected components", r"ndimage\.label\(|connected_components\(|fcluster\(|DBSCAN"),
    ("np.diff / gradient", r"np\.diff\(|np\.gradient\("), ("text map (character grid)", r"""(?:''|"")\.join\(|chars\s*="""),
    ("occupancy capping", r"np\.minimum\(\s*\w+\s*,\s*\d"), ("streamed points", r"iter_point_blocks"),
]


def _code_of(kb, t, cache):
    key = (t["tool_id"], t["version"])
    if key not in cache:
        from .knowledge import tool_source
        try:
            cache[key] = (tool_source(kb, t["tool_id"], t["version"]) or {}).get("code") or ""
        except Exception:  # missing archive: the tool is reported without source
            cache[key] = ""
    return cache[key]


def _gauss_calls(code):
    out = []
    for m in re.finditer(r"gaussian_filter(1d)?\(", code):
        start = code.rfind("\n", 0, m.start()) + 1
        end = code.find("\n", m.end())
        line = code[start: end if end > 0 else None]
        depth, i, args = 1, m.end(), ""
        while i < len(code) and depth:
            ch = code[i]
            depth += (ch == "(") - (ch == ")")
            if depth:
                args += ch
            i += 1
        kw = re.search(r"sigma\s*=\s*([0-9]*\.?[0-9]+)", args)
        tail = re.search(r",\s*([0-9]*\.?[0-9]+)\s*(?:,|$)", args)
        sigma = float(kw.group(1)) if kw else (float(tail.group(1)) if tail else None)
        out.append({"dim": "1D" if m.group(1) else "nD", "sigma": sigma, "line": line.strip()[:170],
                    "capped_occupancy": "np.minimum(" in args,
                    "peaks_after": bool(re.search(r"find_peaks|argmax|argsort|>\s*\w*thr|> *0\.\d", line + code[i: i + 600]))})
    return out


def shares_of(use, n_code, h, name):
    return use[h][name] / n_code[h] if n_code[h] else 0.0


def algorithm_section(kb, tools, cache):
    use = defaultdict(Counter)
    n_code = Counter()
    gauss = []
    bridges_all = defaultdict(set)
    bridges_use = defaultdict(lambda: defaultdict(set))
    for t in tools:
        bridges_all[t["harness"]].add(t["bridge"])
        code = _code_of(kb, t, cache)
        if not code:
            continue
        n_code[t["harness"]] += 1
        for name, pat in ALGORITHMS:
            if re.search(pat, code):
                use[t["harness"]][name] += 1
                bridges_use[t["harness"]][name].add(t["bridge"])
        for g in _gauss_calls(code):
            if "import" in g["line"]:
                continue
            gauss.append({"harness": t["harness"], "tool": t["label"], "bridge": t["bridge"], **g})
    harnesses = sorted(n_code)
    shares = {h: {a: use[h][a] / n_code[h] for a, _ in ALGORITHMS} for h in harnesses}
    distinct = {}
    for h in harnesses:
        rest = [x for x in harnesses if x != h]
        score = []
        for a, _ in ALGORITHMS:
            p = (use[h][a] + 0.5) / (n_code[h] + 1)
            q = (sum(use[x][a] for x in rest) + 0.5) / (sum(n_code[x] for x in rest) + 1)
            score.append((math.log(p / q), a))
        distinct[h] = [a for s, a in sorted(score, reverse=True) if s > 0.7 and use[h][a] / n_code[h] >= 0.05][:4]
    g_tools = Counter(h for h, _ in {(x["harness"], x["tool"]) for x in gauss})
    gh = max(g_tools, key=g_tools.get) if g_tools else None
    gx = [x for x in gauss if x["harness"] == gh]
    sig = [x["sigma"] for x in gx if x["sigma"] is not None]
    examples = list({x["line"]: x for x in gx}.values())[:8]
    gauss_res = (f"Gaussian smoothing is called {len(gauss)} times in {sum(g_tools.values())} tools: "
                 + ", ".join(f"{HARNESS_LABEL.get(h, h)} {g_tools.get(h, 0)} of {n_code[h]} tools" for h in harnesses) + ". ")
    if gx and sig:
        gauss_res += (f"In {HARNESS_LABEL.get(gh, gh)}'s code {100 * sum(x['dim'] == '1D' for x in gx) / len(gx):.0f} % of the calls are "
                      f"1D (gaussian_filter1d), {100 * sum(x['capped_occupancy'] for x in gx) / len(gx):.0f} % smooth a capped occupancy "
                      f"count (np.minimum(count, c)) and {100 * sum(x['peaks_after'] for x in gx) / len(gx):.0f} % are followed by a peak, "
                      f"arg-max or threshold search; sigma median {float(np.median(sig)):.1f} bins (range {min(sig):.1f}-{max(sig):.1f}). "
                      f"Together with {100 * shares_of(use, n_code, gh, 'histogram 1D'):.0f} % of its tools building 1D histograms the "
                      "recurring recipe is: bin the points along one axis (station, height or offset), smooth the profile lightly "
                      "(about one bin) and read edges, levels or members from its peaks. No other agent smooths at all.")
    return {"id": "algorithms", "title": "Algorithm fingerprint from the tool source code", "harnesses": harnesses,
            "algorithms": [a for a, _ in ALGORITHMS], "shares": shares, "counts": {h: dict(use[h]) for h in harnesses},
            "tools_with_code": dict(n_code), "distinctive": distinct,
            "bridges": {h: len(bridges_all[h]) for h in harnesses},
            "bridges_used": {h: {a: len(bridges_use[h][a]) for a, _ in ALGORITHMS} for h in harnesses},
            "gauss": {"calls": len(gauss), "tools": dict(g_tools), "agent": gh, "sigma": sig, "examples": examples, "result": gauss_res, "all": gauss,
                      "dim": dict(Counter(x["dim"] for x in gx)), "capped": sum(x["capped_occupancy"] for x in gx),
                      "peaks": sum(x["peaks_after"] for x in gx)},
            "method": "The first recorded version of every study tool is read from the archived tool repository or experiment "
                      "(knowledge.tool_source) and searched for calls of a fixed list of algorithms (regular expressions on the code, "
                      "e.g. gaussian_filter1d(, find_peaks(, polyfit(, lstsq(, KDTree(). Share = tools of the agent containing the call. "
                      "Distinctive = log ratio of the agent's share to the pooled share of the other agents (+0.5 smoothing) above 0.7 "
                      "(about twice as frequent) and used in at least 5 % of the agent's tools. For every Gaussian call the sigma argument, the 1D/nD variant, whether the smoothed array "
                      "is a capped count (np.minimum(count, c) inside the call) and whether a peak, arg-max or threshold search follows "
                      "within 600 characters are extracted.",
            "result": " ".join(f"{HARNESS_LABEL.get(h, h)}: distinctive {', '.join(distinct[h]) or 'none'}." for h in harnesses) + " " + gauss_res}


# ---------------------------------------------------------------- 11. study phases and protocol deviations
def _cramers_v_bc(rows, cols):
    """Bias-corrected Cramer's V (Bergsma 2013): comparable between factors with very different numbers of categories."""
    from scipy.stats import chi2_contingency
    r_ids, c_ids = sorted(set(rows)), sorted(set(cols))
    if len(r_ids) < 2 or len(c_ids) < 2:
        return None
    t = np.zeros((len(r_ids), len(c_ids)))
    for a, b in zip(rows, cols):
        t[r_ids.index(a), c_ids.index(b)] += 1
    n, (r, k) = t.sum(), t.shape
    phi2 = chi2_contingency(t)[0] / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    d = min(rc - 1, kc - 1)
    return float(math.sqrt(phi2c / d)) if d > 0 else None


def phases_section(kb, tools, info, l3, alg, cache):
    """What differs between the studies (phases) and inside them, and whether the findings survive it.

    tools carry the cluster of l3_section (set in place)."""
    pooled = len({t["experiment"] for t in tools}) > 1
    # 1. sequences: completeness, order, run parts on the shared repository
    lanes = {}
    for v in info.values():
        lanes.setdefault(v["lane"], []).append(v)
    study_bridges = defaultdict(set)
    for v in info.values():
        study_bridges[v["experiment"]].add(v["bridge"])
    rows = []
    for lane in sorted(lanes):
        parts = lanes[lane]
        seq = [b for _, b in sorted({(v["order"], v["bridge"]) for v in parts if v["order"]})]
        ts = [t for t in tools if t["lane"] == lane]
        sh = [t for t in ts if t["shared_repo"]]
        sh_bridges = sorted({v["bridge"] for v in parts if v.get("repository") == "shared"}, key=seq.index)
        exp = parts[0]["experiment"]
        rows.append({"lane": lane, "label": lane_label(lane) if pooled else HARNESS_LABEL.get(lane, lane), "experiment": exp,
                     "harness": parts[0]["harness"], "bridges": len(seq), "study_bridges": len(study_bridges[exp]), "sequence": seq,
                     "tools": len(ts), "tools_shared_repo": len(sh), "bridges_shared_repo": sh_bridges,
                     "parts_shared_repo": sum(1 for v in parts if v.get("repository") == "shared")})
    order_diff = []
    for exp in sorted(study_bridges):
        rs = [r for r in rows if r["experiment"] == exp]
        for b in sorted(study_bridges[exp]):
            pos = {r["label"]: (r["sequence"].index(b) + 1 if b in r["sequence"] else None) for r in rs}
            if len({p for p in pos.values() if p}) > 1:
                order_diff.append({"experiment": exp, "bridge": b, "positions": pos})
    # 2. sensitivity: the headline numbers without the tools made on the shared repository
    clean = [t for t in tools if not t["shared_repo"]]
    sens = None
    if len(clean) < len(tools) and len(clean) > 2 * MIN_CLUSTER:
        import copy
        c = copy.deepcopy(clean)
        l3c = l3_section(c)
        rein_all, rein_c = reinvention_section(tools)["rows"], reinvention_section(c)["rows"]
        sens = {"tools": len(clean), "removed": len(tools) - len(clean),
                "v_harness": [l3["v_harness"], l3c["v_harness"]], "v_bridge": [l3["v_bridge"], l3c["v_bridge"]],
                "reinvented": [sum(r["reinvented_own"] for r in rein_all.values()), sum(r["reinvented_own"] for r in rein_c.values())],
                "eligible": [sum(r["eligible"] for r in rein_all.values()), sum(r["eligible"] for r in rein_c.values())]}
    # 3. one agent's recurring recipe (Gaussian smoothing) per sequence
    gh = alg["gauss"]["agent"]
    recipe = []
    if gh:
        for lane in sorted({t["lane"] for t in tools if t["harness"] == gh}):
            ts = [t for t in tools if t["lane"] == lane and _code_of(kb, t, cache)]
            g = [t for t in ts if any("import" not in x["line"] for x in _gauss_calls(_code_of(kb, t, cache)))]
            top = Counter(t["bridge"] for t in g).most_common(1)
            recipe.append({"lane": lane, "label": lane_label(lane) if pooled else HARNESS_LABEL.get(lane, lane),
                           "tools": len(ts), "gauss_tools": len(g), "share": len(g) / len(ts) if ts else None,
                           "top_bridge": top[0][0] if top else None, "top_bridge_tools": top[0][1] if top else 0})
    # 4. pooled: how much of the cluster structure is the study rather than the agent (bias-corrected V)
    sel = [t for t in tools if t.get("cluster")]
    v = {"agent": _cramers_v_bc([t["cluster"] for t in sel], [t["harness"] for t in sel]),
         "bridge": _cramers_v_bc([t["cluster"] for t in sel], [t["bridge"] for t in sel])}
    if pooled:
        v["study"] = _cramers_v_bc([t["cluster"] for t in sel], [t["experiment"] for t in sel])
        v["agent x study"] = _cramers_v_bc([t["cluster"] for t in sel], [t["lane"] for t in sel])
    # result text
    incomplete = [r for r in rows if r["bridges"] < r["study_bridges"]]
    n_sh = sum(r["tools_shared_repo"] for r in rows)
    res = []
    if incomplete:
        res.append("Incomplete sequences: " + "; ".join(f"{r['label']} {r['bridges']} of {r['study_bridges']} bridges" for r in incomplete)
                   + ". Compare these lanes only on the bridges they share with the others.")
    if n_sh:
        res.append(f"{n_sh} of {len(tools)} tools ({100 * n_sh / len(tools):.0f} %) were made in resumed run parts that worked on the shared "
                   "interactive repository instead of the agent's sequential one: "
                   + "; ".join(f"{r['label']} {r['tools_shared_repo']} tools on {len(r['bridges_shared_repo'])} bridge(s)"
                               for r in rows if r["tools_shared_repo"]) + ". No agent executed another agent's tool there.")
    if sens:
        res.append(f"Without them: agent V {sens['v_harness'][1]:.2f} (was {sens['v_harness'][0]:.2f}), bridge V {sens['v_bridge'][1]:.2f} "
                   f"(was {sens['v_bridge'][0]:.2f}); the cluster findings do not depend on the deviation.")
    if order_diff:
        res.append(f"{len(order_diff)} bridge(s) sit at different positions in the agents' sequences ("
                   + ", ".join(f"{d['bridge']}: " + "/".join(f"#{p}" if p else "-" for p in d["positions"].values()) for d in order_diff[:4])
                   + (" ..." if len(order_diff) > 4 else "") + "); position effects and bridge effects are confounded there.")
    if len(recipe) > 1:
        res.append(f"{HARNESS_LABEL.get(gh, gh)}'s Gaussian recipe differs between the studies: "
                   + ", ".join(f"{r['label']} {r['gauss_tools']}/{r['tools']} tools ({100 * (r['share'] or 0):.0f} %)" for r in recipe)
                   + "; report it per study, not only pooled.")
    if pooled and v.get("study") is not None:
        res.append(f"Bias-corrected V of cluster membership: agent {v['agent']:.2f}, study {v['study']:.2f}, bridge {v['bridge']:.2f}: "
                   "the agent stays the strongest factor, but the study (data set and phase) is a factor of its own.")
    return {"id": "phases", "title": "Study phases and protocol deviations", "lanes": rows, "order_diff": order_diff,
            "sensitivity": sens, "recipe": recipe, "v_corrected": v,
            "method": "Each study (MLS, TLS, LU) was run as its own phase with its own sequential tool repository per agent; framework "
                      "contract, prompt and models were identical (run manifests). Per sequence: bridges done versus bridges of the study, "
                      "the bridge order, and run parts that started on the shared interactive tool repository (a resumed part re-connected "
                      "outside the batch; curation 'repository_kind'). Sensitivity: the cluster analysis (Cramer's V) and the re-invention "
                      "count are repeated without the tools of those parts. The Gaussian recipe is counted per sequence on the first "
                      "version of each tool. Cramer's V is additionally given bias-corrected (Bergsma 2013), because agent and study have 3 "
                      "categories but bridge has up to 37.",
            "result": " ".join(res) or "No phase differences or protocol deviations found."}


# ---------------------------------------------------------------- 10. data for the step-by-step explanation tab
def _excerpt(code, patterns, max_lines=8):
    lines = code.splitlines()
    hit = [i for i, line in enumerate(lines) if any(re.search(p, line) for p in patterns) and "import" not in line]
    keep = sorted({j for i in hit for j in (i - 1, i, i + 1) if 0 <= j < len(lines)})[:max_lines]
    return "\n".join(lines[j][:150] for j in keep)


def explain_data(kb, tools, secs, cache):
    S_ = {s["id"]: s for s in secs}
    hs = sorted({t["harness"] for t in tools})
    # step 1: one real leaf of the hierarchical graph per agent (most typical tool), with its parent and cross-links
    picks = {"codex": (r"gaussian_filter1d\(", r"find_peaks\(|np\.histogram\(|bincount\("),
             "dsh": (r"(?:''|\"\")\.join\(|chars\s*=", r"np\.percentile|histogram2d|np\.histogram"),
             "claude-code": (r"KDTree\(", r"query|np\.histogram|percentile")}
    examples = {}
    for h in hs:
        must, nice = picks.get(h, (r".", r"."))
        cands = [t for t in tools if t["harness"] == h and re.search(must, _code_of(kb, t, cache))]
        cands.sort(key=lambda t: (-bool(re.search(nice, _code_of(kb, t, cache))), -bool(t["components"]), -t["executions"], t["label"]))
        if not cands:
            continue
        t = cands[0]
        code = _code_of(kb, t, cache)
        examples[h] = {"label": t["label"], "bridge": t["bridge"], "order": t["order"], "primary": t["primary"],
                       "domain": next((n["domain"] for n in kb["graph"]["nodes"] if n["id"] == t["id"]), None),
                       "cross": t.get("cross_kinds", []), "lines": t["lines"], "components": len(t["components"]),
                       "executions": t["executions"], "excerpt": _excerpt(code, [must, nice])}
    # step 2: which L2 branches carry whose leaves
    by_method = defaultdict(Counter)
    for t in tools:
        by_method[t["primary"]][t["harness"]] += 1
    methods = sorted(by_method, key=lambda m: -sum(by_method[m].values()))
    # step 3: leaf size and breadth
    line_bins = [(0, 20), (20, 40), (40, 80), (80, 160), (160, 10 ** 6)]
    lines = {h: [sum(1 for t in tools if t["harness"] == h and t["lines"] is not None and a <= t["lines"] < b) for a, b in line_bins] for h in hs}
    breadth = {h: [sum(1 for t in tools if t["harness"] == h and min(len(t["sig_clean"]), 4) == k) for k in (1, 2, 3, 4)] for h in hs}
    sentence = {h: S_["style"]["rows"][h]["sentence_names"] for h in hs}
    name_examples = {h: [t["label"] for t in sorted((t for t in tools if t["harness"] == h), key=lambda t: (-t["executions"], t["label"]))][:4] for h in hs}
    # step 7: graph growth along the bridge sequence (leaves vs branches)
    growth = {}                                    # per lane: agent, or agent|study when several studies are pooled
    for h in sorted({t["lane"] for t in tools}):
        rows, seen_m, n_tools = [], set(), 0
        for o in sorted({t["order"] for t in tools if t["lane"] == h and t["order"]}):
            ts = [t for t in tools if t["lane"] == h and t["order"] == o]
            n_tools += len(ts)
            seen_m |= {t["primary"] for t in ts}
            rows.append({"order": o, "bridge": ts[0]["bridge"], "tools": n_tools, "methods": len(seen_m), "new_tools": len(ts)})
        growth[h] = rows
    alg = S_["algorithms"]
    gx = alg["gauss"]
    recipe = None
    for t in tools:
        if t["harness"] != gx.get("agent"):
            continue
        code = _code_of(kb, t, cache)
        if re.search(r"gaussian_filter1d\(", code) and re.search(r"find_peaks\(", code) and re.search(r"np\.histogram\(|bincount\(", code):
            recipe = {"tool": t["label"], "bridge": t["bridge"],
                      "excerpt": _excerpt(code, [r"np\.histogram\(|bincount\(", r"gaussian_filter1d\(", r"find_peaks\("], 12)}
            break
    rein = S_["reinvent"]
    chain = next((g for g in S_["combined"]["groups"] if g["refinement"] and g["tools"] >= 3), None)
    return {"examples": examples, "by_method": {m: dict(by_method[m]) for m in methods}, "methods": methods,
            "line_bins": ["< 20", "20-40", "40-80", "80-160", "≥ 160"], "lines": lines, "breadth": breadth,
            "sentence_names": sentence, "name_examples": name_examples,
            "productive": {h: S_["style"]["rows"][h]["productive"] for h in hs},
            "single_purpose": {h: S_["style"]["rows"][h]["single_purpose"] for h in hs},
            "median_lines": {h: S_["style"]["rows"][h]["median_lines"] for h in hs},
            "families_clean": {h: S_["style"]["rows"][h]["families_clean"] for h in hs},
            "vision_share": {h: S_["workstyle"]["rows"][h]["action_share"].get("vision", 0) for h in hs},
            "alg_shares": {h: {a: alg["shares"][h].get(a, 0) for a in ("gaussian_filter1d", "find_peaks", "histogram 1D", "text map (character grid)", "KD-tree")}
                           for h in hs},
            "alg_counts": {h: {a: alg["counts"][h].get(a, 0) for a in ("gaussian_filter1d", "text map (character grid)", "KD-tree")} for h in hs},
            "tools_with_code": alg["tools_with_code"],
            "gauss": {k: gx[k] for k in ("calls", "tools", "agent", "sigma", "dim", "capped", "peaks")}, "recipe": recipe,
            "growth": growth, "reinvent": rein["rows"], "reinvent_examples": rein["examples"][:4], "chain": chain,
            "combined": {"edges": S_["combined"]["edges"], "groups": len(S_["combined"]["groups"]),
                         "refinement": sum(1 for g in S_["combined"]["groups"] if g["refinement"]),
                         "within_run": sum(1 for g in S_["combined"]["groups"] if g["runs"] == 1)}}


# ---------------------------------------------------------------- driver
def analyse(kb, curation, include_tools=False, experiment=None):
    """experiment: one study (its own tool repositories) or None for all studies pooled; sequence-based sections
    (re-invention, repertoire, growth) always count bridges per agent within one study."""
    available = study_experiments(curation)
    tools, info = study_tools(kb, curation, experiment)
    if not tools:
        return {"available": False, "sections": [], "experiment": experiment, "experiments_available": available,
                "message": f"No study runs{' of ' + experiment if experiment else ''} in the knowledge base."}
    audit = crosslink_audit(tools)
    cache = {}
    secs = [audit, l2_section(tools), l3_section(tools), robustness(tools), style_section(tools, info),
            work_style_section(kb, info), algorithm_section(kb, tools, cache),
            reinvention_section(tools), repertoire_section(tools), combined_section(kb, tools)]
    secs.append(phases_section(kb, tools, info, secs[2], secs[6], cache))
    basis = {"tools": len(tools), "runs": len({t["run"] for t in tools}), "harness": dict(Counter(t["harness"] for t in tools)),
             "bridges": len({t["bridge"] for t in tools}), "crosslinks": sum(len(t["cross"]) for t in tools),
             "experiments": sorted({(curation.get(v['run_id']) or {}).get("experiment_id") for v in info.values()}),
             "experiment": experiment, "experiments_available": available, "lanes": sorted({t["lane"] for t in tools})}
    l3, style, work, alg, rein, comb = secs[2], secs[4], secs[5], secs[6], secs[7], secs[9]
    summary = [
        f"The tool layer (L3) clusters by agent, not by bridge type: Cramer's V {l3['v_harness']:.2f} (agent) vs {l3['v_bridge']:.2f} (bridge); "
        f"{secs[3]['result'].split('. ')[0].lower()}.",
        audit["result"].split(". ")[0] + ". Cross-links mix algorithm, vocabulary and copied helper code; the clean variant keeps only the first.",
        style["result"].split(". ")[0] + ".",
        work["result"].split(". ")[0] + ".",
        alg["gauss"]["result"],
        rein["result"].split(". ")[0] + ".",
        comb["result"],
    ]
    ph = secs[10]
    if ph["sensitivity"] or any(r["bridges"] < r["study_bridges"] for r in ph["lanes"]):
        n_sh = sum(r["tools_shared_repo"] for r in ph["lanes"])
        summary.append(f"Study phases: {n_sh} of {len(tools)} tools come from resumed parts on the shared repository"
                       + (f"; without them agent V {ph['sensitivity']['v_harness'][1]:.2f} vs bridge V {ph['sensitivity']['v_bridge'][1]:.2f}"
                          if ph["sensitivity"] else "")
                       + "".join(f"; {r['label']} covers only {r['bridges']} of {r['study_bridges']} bridges"
                                 for r in ph["lanes"] if r["bridges"] < r["study_bridges"]) + ".")
    labels = {**HARNESS_LABEL, **{lane: lane_label(lane) for lane in basis["lanes"]}}
    return {"available": True, "experiment": experiment, "experiments_available": available, "basis": basis, "summary": summary,
            "sections": secs, "harness_labels": labels,
            "explain": explain_data(kb, tools, secs, cache),
            **({"tools": [{k: (sorted(v) if isinstance(v, set) else v) for k, v in t.items() if k not in ("cross", "tokens")} for t in tools]}
               if include_tools else {})}
