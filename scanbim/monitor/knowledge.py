"""Agent learning & knowledge analysis (monitor side only: no model calls, no prompt or agent changes).

Everything is derived from the scene journals, the research capture, the plugin store and the
monitor's own checkpoint evaluation. Relations are drawn only where they are recorded:

* tool -> method      algorithm family detected in the tool's source code (regex evidence, science.algorithms)
* framework op -> method   fixed operation table BUILTIN_FAMILY (documented below)
* method -> capability     fixed family -> domain table DOMAINS
* evidence -> tool    executions / creation of that tool in one run (journal)
* reuse               the same tool id executed in a later run than the one that created it (journal)
* version             a new version of the same tool id (plugin store lineage)
* combination         one IFC component whose evidence/measurements reference experiments of >= 2 tools (journal)

Missing values stay null; every derived number carries its provenance. Definitions are repeated
in scientific_evaluation/metric_definitions.md ("Agent learning & knowledge").
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCHEMA = "scanbim-knowledge-checkpoint/1"

DOMAINS = [
    ("perception", "Perception & preprocessing", ["visualisation", "point_cloud_preprocessing", "raster_map", "filtering", "noise_reduction",
                                                "downsampling"]),
    ("segmentation", "Segmentation & detection", ["plane_detection", "clustering", "segmentation", "layer_peak_detection",
                                                  "semantic_classification"]),
    ("geometry", "Geometric analysis & fitting", ["cross_section_analysis", "profile_detection", "primitive_fitting", "curve_fitting",
                                                  "principal_axes", "gradient_analysis", "statistics_histogram"]),
    ("interpretation", "Structural interpretation", ["structural_interpretation", "spatial_relationship_analysis"]),
    ("modelling", "IFC model generation", ["ifc_geometry_generation", "surface_reconstruction"]),
    ("validation", "Validation", ["geometric_validation"]),
    ("memory", "Planning & memory", ["knowledge_records", "long_term_memory", "working_memory"]),
    ("unclassified", "Tests & unclassified", ["test_program", "unclassified"]),
]
DOMAIN_OF = {f: d for d, _, fams in DOMAINS for f in fams}
DOMAIN_LABEL = {d: label for d, label, _ in DOMAINS}
FAMILY_LABEL = {"knowledge_records": "Knowledge records (plan, decisions, findings)", "long_term_memory": "Long-term tool memory",
                "working_memory": "Working memory (own results)", "unclassified": "Unclassified (no evidence)",
                "principal_axes": "Principal axes (PCA)", "layer_peak_detection": "Layer / peak detection",
                "raster_map": "Raster maps (2D grids)", "test_program": "Test programs"}

# Second-stage rules for tools whose source matches no pattern of science.algorithms.FAMILIES.
# Deterministic, code-based (tool name only for profile wording); the matching evidence is stored with the tool.
FALLBACK_RULES = [
    ("ifc_geometry_generation", "builds a mesh (vertex list + triangle faces)",
     lambda c, n: bool(re.search(r"['\"]vertices['\"]", c) and re.search(r"F\s*=\s*\[\[|['\"]faces['\"]|F\.append|tri\.append", c))),
    ("test_program", "trivial program without point-cloud computation",
     lambda c, n: len(c.strip()) < 160 and not re.search(r"iter_point_blocks|points\s*\[|np\.asarray\(points|points\s*-|points\s*@", c)),
    ("curve_fitting", "evaluates a parametric path (radius + sin/cos)",
     lambda c, n: bool(re.search(r"np\.sin\(", c) and re.search(r"np\.cos\(", c) and re.search(r"\bR\s*=|radius", c))),
    ("principal_axes", "principal axes from the covariance (eigh / PCA)",
     lambda c, n: bool(re.search(r"eigh\(|np\.cov\(|\bpca\b", c, re.I))),
    ("cross_section_analysis", "bins points along a local axis (projection + station loop) or profile/section naming",
     lambda c, n: bool(re.search(r"@\s*(u|v|d|a|ax|cr|n|l)\b|@A\.T|@\s*np\.array", c) and re.search(r"np\.arange\(|range\(|linspace\(", c)
                         and re.search(r"histogram|quantile|percentile|median|\.min\(|\.max\(", c))
                    or bool(re.search(r"profil|section|querschnitt|xsec|longitud|laengs|längs|qs_|slice", n, re.I))),
    ("layer_peak_detection", "finds dominant levels in a histogram (sorted peaks / local maxima)",
     lambda c, n: bool(re.search(r"argsort\(h\)\[::-1\]|argsort\(h\)\[-|peaks?\b|local maxima", c, re.I))),
    ("raster_map", "rasterises points on a 2D grid (histogram2d / cell index / text map)",
     lambda c, n: bool(re.search(r"histogram2d|bincount|chars\s*=|np\.maximum\.at|np\.minimum\.at", c))),
    ("statistics_histogram", "global statistics (histograms, quantiles, bounds)",
     lambda c, n: bool(re.search(r"histogram|quantile|percentile", c))),
    ("point_cloud_preprocessing", "crops points with spatial masks",
     lambda c, n: bool(re.search(r"iter_point_blocks|points\b", c) and re.search(r"\(P\[:,\s*[012]\]\s*[<>]|\]\s*[<>]=?\s*-?\d", c))),
]


def fallback_family(code, name=""):
    """(family, evidence) for code that matched no FAMILIES pattern; ('unclassified', reason) if nothing applies."""
    if not code:
        return "unclassified", "source code not available"
    for family, why, test in FALLBACK_RULES:
        try:
            if test(code, name or ""):
                return family, why
        except re.error:
            continue
    return "unclassified", "no rule matched"

# Framework operations (provided by the sandbox, not developed by the agent) -> algorithm family.
BUILTIN_FAMILY = {
    "request_view": "visualisation", "inspect_scene": "point_cloud_preprocessing", "get_points": "point_cloud_preprocessing",
    "crop_points": "point_cloud_preprocessing", "set_region": "point_cloud_preprocessing",
    "detect_planes": "plane_detection", "pca": "plane_detection", "estimate_normals": "plane_detection",
    "cluster_points": "clustering", "find_openings": "segmentation", "analyze_material": "semantic_classification",
    "section_profile": "cross_section_analysis", "section_series": "cross_section_analysis", "section_stack": "cross_section_analysis",
    "derive_alignment": "curve_fitting", "fit_alignment_elements": "curve_fitting", "measure": "statistics_histogram",
    "detect_deck_equipment": "structural_interpretation", "detect_bearings": "structural_interpretation",
    "bridge_catalog": "structural_interpretation", "ifc_capabilities": "ifc_geometry_generation",
    "build_and_check_part": "ifc_geometry_generation", "build_profile_part": "ifc_geometry_generation",
    "build_deck_equipment": "ifc_geometry_generation", "create_element": "ifc_geometry_generation", "model_plane": "ifc_geometry_generation",
    "create_mesh": "surface_reconstruction", "model_terrain": "surface_reconstruction", "solidify_mesh": "surface_reconstruction",
    "inspect_fit": "geometric_validation", "validate": "geometric_validation", "check_ifc": "geometric_validation",
    "review_model": "geometric_validation", "probe_thickness": "geometric_validation",
    "remember": "knowledge_records", "record_decision": "knowledge_records", "update_reconstruction_plan": "knowledge_records",
    "list_tool_memory": "long_term_memory", "recall_tool": "long_term_memory", "read_plugin": "long_term_memory",
    "list_plugins": "long_term_memory", "read_custom_tool": "long_term_memory", "list_methods": "long_term_memory",
    "read_agent_result": "working_memory", "read_experiment": "working_memory", "tool_help": "working_memory",
}
EXEC_OPS = {"run_plugin", "run_experiment", "call_custom_tool", "apply_method"}
REPO_RECALL = {k for k, v in BUILTIN_FAMILY.items() if v == "long_term_memory"}
WORKING_MEMORY = {k for k, v in BUILTIN_FAMILY.items() if v == "working_memory"}
KNOWLEDGE_WRITE = {k for k, v in BUILTIN_FAMILY.items() if v == "knowledge_records"}
# One activity scheme for tokens, actions and runtime (model = llm/vision, algorithms = framework/agent_tools,
# knowledge build-up = tool_dev/memory). "llm": model requests not followed by any tool call (pure reasoning/answers).
ACTIVITY = [("llm", "LLM only (no tool call)"), ("vision", "Views (visual inspection)"), ("framework", "Framework algorithms"),
            ("agent_tools", "Own tools (execution)"), ("tool_dev", "Tool development"), ("memory", "Memory & planning"),
            ("other", "Other")]


def _activity(e):
    if e["op"] == "request_view":
        return "vision"
    if e["op"] in EXEC_OPS:
        return "agent_tools"
    if e["lane"] == "tool_development":
        return "tool_dev"
    if e["lane"] == "planning" or e["op"] in REPO_RECALL | WORKING_MEMORY:
        return "memory"
    if e["op"] in BUILTIN_FAMILY:
        return "framework"
    return "other"


def load_prices(path):
    """Optional user price table (USD per 1M tokens); never guessed."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in (data.get("models") or {}).items() if isinstance(v, dict)}


# ---------------------------------------------------------------- per run (raw facts)
def _provenance(b):
    man = b.manifest or {}
    agent = ((b.journal[0].get("snapshot") or {}).get("agent") or {}) if b.journal else {}
    reported = Counter(f"{r.get('provider') or '?'}/{r['model']}" for r in b.llm_requests
                       if r.get("model") and r.get("model_source") != "configuration")
    configured = Counter(f"{r.get('provider') or '?'}/{r['model']}" for r in b.llm_requests
                         if r.get("model") and r.get("model_source") == "configuration")
    models = reported + configured
    mm = man.get("model") or {}
    attempts = (b.run_info or {}).get("harness_attempts") or []
    cli_model = next((r["model"] for r in reversed(attempts) if r.get("model_source") == "CLI event" and r.get("model")), None)
    if reported:
        best = reported.most_common(1)[0][0]
        source, model = ("CLI event" if any(r.get("model_source") == "CLI event" and
                                          f"{r.get('provider') or '?'}/{r.get('model')}" == best for r in b.llm_requests)
                         else "per LLM request (harness reported)"), best
    elif cli_model:
        source, model = "CLI event", f"{b.harness}/{cli_model}"
    elif configured:
        source, model = "CLI configuration", configured.most_common(1)[0][0]
    elif mm.get("model"):
        source = "CLI configuration" if (mm.get("parameters") or {}).get("model_source") == "configuration" else "run manifest"
        model = f"{mm.get('provider') or '?'}/{mm['model']}"
    else:
        source, model = "not recorded (historical run)", None
    git = man.get("git") or {}
    prompts = man.get("prompts") or {}
    return {"harness": b.harness, "mode": agent.get("mode"), "model": model, "models": dict(models), "model_source": source,
            "configuration": b.configuration, "configuration_id": man.get("configuration_id"), "experiment_id": b.experiment_id,
            "git_commit": git.get("commit"), "git_dirty": git.get("dirty"), "system_prompt_sha256": prompts.get("system_prompt_sha256"),
            "tool_catalog_sha256": prompts.get("tool_catalog_sha256"), "tool_count": prompts.get("tool_count"),
            "max_steps": (man.get("budget") or {}).get("max_steps_effective") or agent.get("max_steps"), "tracked": not b.historical}


def _cost(requests, prices):
    rec = [r["cost"] for r in requests if r.get("cost") is not None]
    if rec:
        return float(sum(rec)), "recorded"
    if not requests or not prices:
        return None, "not available (no recorded cost and no model_prices.json entry)"
    total, priced = 0.0, 0
    for r in requests:
        p = prices.get(r.get("model") or "") or prices.get(f"{r.get('provider')}/{r.get('model')}")
        if not p:
            continue
        priced += 1
        total += ((r.get("input_tokens") or 0) * p.get("input", 0) + (r.get("cached_input_tokens") or 0) * p.get("cached_input", p.get("input", 0))
                  + (r.get("output_tokens") or 0) * p.get("output", 0)) / 1e6
    if not priced:
        return None, "not available (model not in model_prices.json)"
    return total, f"estimated from model_prices.json ({priced}/{len(requests)} requests priced)"


def collect(run, tl, an):
    """Raw, per-run facts used by the knowledge assembly (cached per run by the caller)."""
    b = run.bundle
    events = [e for e in tl["events"] if e["lane"] != "human"]
    raw = {e.get("seq"): e for e in b.journal}
    by_id = {e["event_id"]: e for e in (run.events or [])}
    ops = Counter(e["op"] for e in events)
    act_n, act_s = Counter(), Counter()
    for e in events:
        a = _activity(e)
        act_n[a] += 1
        act_s[a] += max(0.0, e["t1"] - e["t0"])
    tok = tl["tokens"]
    last = tok["points"][-1] if tok.get("available") and tok["points"] else None
    done = [c for c in tl["checkpoints"] if c.get("status") == "done" and c.get("c2m_rmse_m") is not None]
    tools_an = {t["tool_id"]: t for t in an["tools"]}
    versions = []
    for row in getattr(run, "catalogue", None) or []:
        t = tools_an.get(row["tool_id"], {})
        if (row.get("primary_family") or "unclassified") == "unclassified":
            fam, why = fallback_family(row.get("_code"), row.get("name") or "")
            row = {**row, "primary_family": fam, "classification": f"fallback rule: {why}" if fam != "unclassified" else f"unclassified ({why})"}
        else:
            row = {**row, "classification": "code patterns (science.algorithms)"}
        versions.append({k: row.get(k) for k in ("tool_id", "version", "version_index", "parent_version", "name", "origin", "created_in_run",
                                                 "ad_hoc_experiment", "primary_family", "families", "family_evidence", "code_sha256",
                                                 "code_lines", "source_available", "intended_purpose_agent_text", "executions", "successes",
                                                 "failures", "mean_runtime_s", "error_history", "components", "experiment_ids",
                                                 "first_time", "change_type", "generalisability", "first_event", "classification")}
                        | {"dev_cost_tokens": t.get("dev_cost_tokens"), "dev_effort": t.get("dev_effort"), "benefit_m2": t.get("benefit_m2")})
    disabled = set()
    texts = []
    for e in events:
        n = by_id.get(e["id"])
        r = raw.get(n.get("scene_seq")) if n else None
        args = (r or {}).get("args") or {}
        if e["op"] == "set_plugin_enabled" and args.get("enabled") is False and args.get("plugin_id"):
            disabled.add(args["plugin_id"])
        if e["op"] == "remember":
            texts.extend({"kind": k, "text": str(args[k])[:600], "t": e["t1"]} for k in ("observation", "question", "uncertainty") if args.get(k))
        if e["op"] == "record_decision" and args.get("decision"):
            texts.append({"kind": "decision", "text": str(args["decision"])[:600], "reason": str(args.get("reason") or "")[:400], "t": e["t1"]})
    # combinations: components built from experiments of >= 2 tools (same run)
    exp_tool = {x: v["tool_id"] for v in versions for x in filter(None, (v["experiment_ids"] or "").split(";"))}
    comp_tools = defaultdict(set)
    for e in events:
        added = (e.get("changes") or {}).get("added", []) + (e.get("changes") or {}).get("modified", [])
        for ref in e.get("measurements") or []:
            if ref.startswith("experiment_id:") and ref.split(":", 1)[1] in exp_tool:
                for cid in added:
                    comp_tools[cid].add(exp_tool[ref.split(":", 1)[1]])
    final = (b.journal[-1].get("snapshot") or {}).get("elements") or [] if b.journal else []
    for el in final:
        x = (el.get("evidence") or {}).get("experiment_id")
        if x in exp_tool:
            comp_tools[el["id"]].add(exp_tool[x])
    names = {el["id"]: el.get("name") or el["id"] for el in final}
    combos = [{"tools": sorted(ts), "component": cid, "component_name": names.get(cid, cid)} for cid, ts in comp_tools.items() if len(ts) > 1]
    llm_ms = [r.get("latency_ms") for r in b.llm_requests if r.get("latency_ms") is not None]
    by_model = Counter()
    for r in b.llm_requests:
        if r.get("model"):
            by_model[f"{r.get('provider')}/{r['model']}"] += sum(
                r.get(key) or 0 for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"))
    return {
        "run_id": b.run_id, "dataset": b.dataset, "status": tl["run"]["status"], "live": tl["run"]["live"], "t0": tl["run"]["t0"],
        "t1": tl["run"]["t1"], "duration_s": tl["run"]["duration_s"], "provenance": _provenance(b),
        "tokens": {"available": last is not None, "total": last and last["total"], "input": last and last["input"],
                   "cached": last and last["cached"], "cache_write": last and last.get("cache_write"),
                   "output": last and last["output"], "source": tok.get("source"),
                   "by_activity": an["token_flow"].get("by_activity") if an["token_flow"].get("available") else None,
                   "type_activity": [f for f in an["token_flow"].get("flows", []) if f["source"].startswith("type:")]
                   if an["token_flow"].get("available") else None,
                   "by_activity_method": an["token_flow"].get("method"),
                   "by_model": dict(by_model)},
        "llm": {"requests": (len(b.llm_requests) or None) if all(r.get("scope") != "cli_turn" for r in b.llm_requests) else None,
                "latency_s": (sum(llm_ms) / 1000) if llm_ms else None,
                "images_submitted": len(b.visual_inputs) if b.tracked else None, "agent_decisions": sum(1 for e in b.journal if e.get("tool") == "agent_action")},
        "_requests": b.llm_requests, "activity_actions": dict(act_n), "activity_seconds": dict(act_s),
        "runtime_by_lane": {ln: sum(max(0.0, e["t1"] - e["t0"]) for e in events if e["lane"] == ln) for ln in {e["lane"] for e in events}},
        "quality": {"c2m_rmse_m": done[-1]["c2m_rmse_m"] if done else None, "within_50mm": done[-1].get("within_50mm") if done else None,
                    "m2c_rmse_m": done[-1].get("m2c_rmse_m") if done else None, "supported_share": done[-1].get("supported_share") if done else None,
                    "evaluated": len(done), "checkpoints": len(tl["checkpoints"])},
        "components": tl["components"][-1]["count"] if tl["components"] else 0,
        "ops": dict(ops), "versions": versions, "disabled": sorted(disabled), "texts": texts, "combinations": combos,
        "source_root": str(_root(b)), "scene_folder": str(b.scene_folder),
    }


def merge_parts(parts):
    """One raw record per logical run: a study run and its continuations (resumed after a quota, a reconnect or a timeout).
    The primary part gives the identity (run id, bridge, provenance); counts, tokens and times are summed; the final state
    (status, quality, components) comes from the last part."""
    parts = sorted(parts, key=lambda p: p["t0"] or 0)
    # a start that never reached a model (no LLM, no tool) is not agent work; it must not give the run its identity
    parts = [p for p in parts if p["provenance"].get("model")] or parts
    if len(parts) == 1:
        return {**parts[0], "parts": [parts[0]["run_id"]]}
    first, last = parts[0], parts[-1]

    def add(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None

    def add_dicts(ds):
        ds = [d for d in ds if d]
        if not ds:
            return None
        out = Counter()
        for d in ds:
            out.update({k: v for k, v in d.items() if isinstance(v, (int, float))})
        return dict(out)

    toks = [p["tokens"] for p in parts]
    evaluated = [p for p in parts if p["quality"].get("evaluated")]
    q = dict((evaluated[-1] if evaluated else last)["quality"])
    q["evaluated"] = sum(p["quality"].get("evaluated") or 0 for p in parts)
    q["checkpoints"] = sum(p["quality"].get("checkpoints") or 0 for p in parts)
    reqs = [p["llm"]["requests"] for p in parts]
    return {
        **first,
        "status": last["status"], "live": any(p["live"] for p in parts), "t1": last["t1"],
        "duration_s": add([p["duration_s"] for p in parts]),
        "tokens": {"available": any(t["available"] for t in toks), "total": add([t["total"] for t in toks]),
                   "input": add([t["input"] for t in toks]), "cached": add([t["cached"] for t in toks]),
                   "cache_write": add([t["cache_write"] for t in toks]), "output": add([t["output"] for t in toks]),
                   "source": next((t["source"] for t in toks if t.get("source")), None),
                   "by_activity": add_dicts([t["by_activity"] for t in toks]),
                   "type_activity": [f for t in toks for f in (t["type_activity"] or [])] or None,
                   "by_activity_method": next((t["by_activity_method"] for t in toks if t.get("by_activity_method")), None),
                   "by_model": add_dicts([t["by_model"] for t in toks]) or {}},
        "llm": {"requests": None if any(r is None for r in reqs) else sum(reqs),
                "latency_s": add([p["llm"]["latency_s"] for p in parts]),
                "images_submitted": add([p["llm"]["images_submitted"] for p in parts]),
                "agent_decisions": sum(p["llm"]["agent_decisions"] or 0 for p in parts)},
        "_requests": [r for p in parts for r in p["_requests"]],
        "activity_actions": add_dicts([p["activity_actions"] for p in parts]) or {},
        "activity_seconds": add_dicts([p["activity_seconds"] for p in parts]) or {},
        "runtime_by_lane": add_dicts([p["runtime_by_lane"] for p in parts]) or {},
        "quality": q, "components": last["components"],
        "ops": add_dicts([p["ops"] for p in parts]) or {},
        "versions": [v for p in parts for v in p["versions"]],
        "disabled": sorted({d for p in parts for d in p["disabled"]}),
        "texts": [t for p in parts for t in p["texts"]],
        "combinations": [c for p in parts for c in p["combinations"]],
        "parts": [p["run_id"] for p in parts],
    }


def _root(b):
    from ..science.behaviour import plugin_root
    return plugin_root(b)


# ---------------------------------------------------------------- assembly over all runs
def _spearman(x, y):
    pts = [(a, c) for a, c in zip(x, y) if a is not None and c is not None]
    if len(pts) < 4 or len({p[0] for p in pts}) < 2 or len({p[1] for p in pts}) < 2:
        return None
    from scipy.stats import spearmanr
    r = spearmanr([p[0] for p in pts], [p[1] for p in pts])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": len(pts)}


def assemble(raws, prices=None):
    raws = sorted(raws, key=lambda r: r["t0"] or 0)
    prices = prices or {}
    nodes, edges = {}, []
    tracks, combos, records = {}, [], []
    known_tools, acquired, cum_methods, cum_caps = set(), set(), set(), set()

    def node(nid, **kw):
        n = nodes.get(nid)
        if n is None:
            n = nodes[nid] = {"id": nid, "runs": [], **kw}
        return n

    node("kb", level=0, kind="root", label="Agent knowledge base", domain=None, parent=None, first_k=0)
    for k, r in enumerate(raws, 1):
        prov = r["provenance"]
        cost, cost_src = _cost(r["_requests"], prices)
        acquired_before = len(acquired)
        status_counts = Counter()
        new_methods, new_caps = set(), set()
        # ---- agent tools (one track per tool id)
        by_tool = defaultdict(list)
        for v in r["versions"]:
            by_tool[v["tool_id"]].append(v)
        for tid, vs in by_tool.items():
            vs.sort(key=lambda v: v["version_index"] or 0)
            created = [v for v in vs if v["created_in_run"]]
            framework = all(v["origin"] == "framework_provided" for v in vs)
            ex, ok = sum(v["executions"] for v in vs), sum(v["successes"] for v in vs)
            if framework:
                status = "framework"
            elif created and (tid in known_tools or any(v["origin"] in ("agent_modified", "agent_adapted") for v in created)):
                status = "modified"
            elif created:
                status = "new"
            else:
                status = "reused"
            if status in ("new", "modified") and ex and not ok:
                status = "failed"
            outcome = "success" if ok else ("failed" if ex else "unused")
            status_counts[status] += 1
            fam = next((v["primary_family"] for v in reversed(vs) if v["primary_family"]), "unclassified")
            dom = DOMAIN_OF.get(fam, "unclassified")
            dev_tok = vs[0]["dev_cost_tokens"]
            tr = tracks.setdefault(tid, {"tool_id": tid, "label": vs[-1]["name"] or tid, "family": fam, "domain": dom, "ad_hoc": bool(vs[0]["ad_hoc_experiment"]),
                                         "classification": next((v["classification"] for v in reversed(vs) if v.get("classification")), None),
                                         "nodes": [], "first_k": k, "versions": [], "created_k": None, "end": None})
            tr["label"] = vs[-1]["name"] or tr["label"]
            if created and tr["created_k"] is None:
                tr["created_k"] = k
            for v in created:
                tr["versions"].append({"version": v["version"], "k": k, "parent": v["parent_version"], "change_type": v["change_type"],
                                       "code_sha256": v["code_sha256"], "code_lines": v["code_lines"], "families": v["families"],
                                       "family_evidence": v["family_evidence"], "source_available": v["source_available"],
                                       "source_root": r["source_root"], "scene_folder": r["scene_folder"],
                                       "experiment": (v["experiment_ids"] or "").split(";")[0] or None})
            tr["nodes"].append({"k": k, "status": status, "outcome": outcome, "versions_created": [v["version"] for v in created],
                                "versions_used": sorted({v["version"] for v in vs}), "executions": ex, "successes": ok,
                                "failures": sum(v["failures"] for v in vs), "dev_tokens": dev_tok, "dev_effort": vs[0]["dev_effort"],
                                "benefit_m2": vs[0]["benefit_m2"], "components": sorted({c for v in vs for c in filter(None, (v["components"] or "").split(";"))}),
                                "mean_runtime_s": _mean([v["mean_runtime_s"] for v in vs]), "errors": [v["error_history"] for v in vs if v["error_history"]][:3],
                                "purpose": next((v["intended_purpose_agent_text"] for v in vs if v["intended_purpose_agent_text"]), None),
                                "change_types": [v["change_type"] for v in created], "run_id": r["run_id"], "dataset": r["dataset"],
                                "model": prov["model"], "harness": prov["harness"]})
            known_tools.add(tid)
            if ok and not framework:
                acquired.add(tid)
            # graph: method -> tool -> evidence
            mid = f"m:{fam}"
            cid = f"cap:{dom}"
            if cid not in nodes:
                new_caps.add(dom)
            if mid not in nodes:
                new_methods.add(fam)
            node(cid, level=1, kind="capability", label=DOMAIN_LABEL[dom], domain=dom, parent="kb", first_k=k)
            node(mid, level=2, kind="method", label=FAMILY_LABEL.get(fam, fam.replace("_", " ").capitalize()), domain=dom, parent=cid, first_k=k)
            tn = node(f"t:{tid}", level=3, kind="tool", label=tr["label"], domain=dom, parent=mid, first_k=k, tool_id=tid, ad_hoc=tr["ad_hoc"],
                      framework=framework)
            tn["label"] = tr["label"]
            tn["runs"].append(k)
            for v in vs:
                for f in filter(None, (v["families"] or "").split(";")):
                    if f != fam and DOMAIN_OF.get(f):
                        edges.append({"source": f"t:{tid}", "target": f"m:{f}", "kind": "also_implements", "k": k,
                                      "evidence": f"code patterns {json.loads(v['family_evidence'] or '{}').get(f, [])}"})
            ev = node(f"e:{tid}:{k}", level=4, kind="evidence", label=f"#{k} {r['dataset']}", domain=dom, parent=f"t:{tid}", first_k=k,
                      run_id=r["run_id"], status=status, outcome=outcome)
            ev["runs"] = [k]
            ev["metrics"] = {"executions": ex, "successes": ok, "components": len(tr["nodes"][-1]["components"]),
                             "benefit_m2": vs[0]["benefit_m2"], "dev_tokens": dev_tok}
        for tid in r["disabled"]:
            if tid in tracks:
                tracks[tid]["end"] = {"k": k, "kind": "disabled"}
        # ---- framework operations (provided algorithms used by the agent)
        for op, n in r["ops"].items():
            fam = BUILTIN_FAMILY.get(op)
            if not fam:
                continue
            dom = DOMAIN_OF[fam]
            if f"cap:{dom}" not in nodes:
                new_caps.add(dom)
            if f"m:{fam}" not in nodes:
                new_methods.add(fam)
            node(f"cap:{dom}", level=1, kind="capability", label=DOMAIN_LABEL[dom], domain=dom, parent="kb", first_k=k)
            node(f"m:{fam}", level=2, kind="method", label=FAMILY_LABEL.get(fam, fam.replace("_", " ").capitalize()), domain=dom, parent=f"cap:{dom}", first_k=k)
            on = node(f"op:{op}", level=3, kind="framework", label=op, domain=dom, parent=f"m:{fam}", first_k=k, framework=True)
            on["runs"].append(k)
            ev = node(f"e:{op}:{k}", level=4, kind="evidence", label=f"#{k} {r['dataset']}", domain=dom, parent=f"op:{op}", first_k=k,
                      run_id=r["run_id"], status="framework", outcome="success")
            ev["runs"] = [k]
            ev["metrics"] = {"calls": n}
            if op in KNOWLEDGE_WRITE:
                ev["texts"] = [t for t in r["texts"] if (op == "record_decision") == (t["kind"] == "decision")][:40] if op != "update_reconstruction_plan" else []
        for c in r["combinations"]:
            combos.append({"k": k, **c})
            for a in c["tools"]:
                for bb in c["tools"]:
                    if a < bb:
                        edges.append({"source": f"t:{a}", "target": f"t:{bb}", "kind": "combined", "k": k,
                                      "evidence": f"component {c['component_name']} built from experiments of both tools (run #{k})"})
        cum_methods |= {n["id"] for n in nodes.values() if n["kind"] == "method"}
        cum_caps |= {n["id"] for n in nodes.values() if n["kind"] == "capability"}
        tok = r["tokens"]
        comps = r["components"]
        tools_at_start = acquired_before
        a = r["activity_actions"]
        local = a.get("framework", 0) + a.get("agent_tools", 0)
        total_actions = sum(a.values()) or None
        rec = {"k": k, "run_id": r["run_id"], "dataset": r["dataset"], "status": r["status"], "live": r["live"], "t0": r["t0"],
               "duration_s": r["duration_s"], **{f"prov_{kk}": vv for kk, vv in r["provenance"].items() if kk != "models"},
               "models": r["provenance"]["models"],
               "tokens_total": tok["total"], "tokens_input": tok["input"], "tokens_cached": tok["cached"],
               "tokens_cache_write": tok["cache_write"], "tokens_output": tok["output"],
               "tokens_by_activity": tok["by_activity"], "token_type_activity": tok["type_activity"], "tokens_by_model": tok["by_model"],
               "token_source": tok["source"],
               "cost": cost, "cost_source": cost_src,
               "llm_requests": r["llm"]["requests"], "llm_latency_s": r["llm"]["latency_s"], "agent_decisions": r["llm"]["agent_decisions"],
               "images_submitted": r["llm"]["images_submitted"], "vision_calls": a.get("vision", 0),
               "local_algorithm_calls": local, "agent_tool_calls": a.get("agent_tools", 0), "framework_calls": a.get("framework", 0),
               "activity_actions": a, "activity_seconds": r["activity_seconds"],
               "local_share": (local / total_actions) if total_actions else None,
               "vision_share": (a.get("vision", 0) / total_actions) if total_actions else None,
               "agent_tool_share_of_local": (a.get("agent_tools", 0) / local) if local else None,
               "tokens_per_local_call": (tok["total"] / local) if tok["total"] is not None and local else None,
               "llm_time_share": (r["llm"]["latency_s"] / (r["llm"]["latency_s"] + sum(r["activity_seconds"].get(x, 0) for x in ("framework", "agent_tools"))))
               if r["llm"]["latency_s"] else None,
               **{f"q_{kk}": vv for kk, vv in r["quality"].items()}, "components": comps,
               "tokens_per_component": (tok["total"] / comps) if tok["total"] is not None and comps else None,
               "runtime_per_component_s": (r["duration_s"] / comps) if r["duration_s"] and comps else None,
               "tools_new": status_counts["new"], "tools_modified": status_counts["modified"], "tools_reused": status_counts["reused"],
               "tools_failed": status_counts["failed"], "tools_disabled": len(r["disabled"]),
               "tools_available_at_start": tools_at_start, "tools_acquired_cumulative": len(acquired),
               "methods_cumulative": len(cum_methods), "capabilities_cumulative": len(cum_caps),
               "new_methods": sorted(new_methods), "new_capabilities": sorted(new_caps),
               "memory_repo_recall": sum(r["ops"].get(o, 0) for o in REPO_RECALL),
               "memory_working": sum(r["ops"].get(o, 0) for o in WORKING_MEMORY),
               "memory_writes": sum(r["ops"].get(o, 0) for o in KNOWLEDGE_WRITE),
               "reused_prior_knowledge": status_counts["reused"]}
        records.append(rec)
    # ---- end states: tools that never succeeded are 'discarded' after their last appearance
    for tid, tr in tracks.items():
        if tid not in acquired and tr["end"] is None and not all(n["status"] == "framework" for n in tr["nodes"]):
            tr["end"] = {"k": tr["nodes"][-1]["k"], "kind": "discarded"}
        tr["last_k"] = tr["nodes"][-1]["k"]
        tr["dev_tokens"] = _sum([n["dev_tokens"] for n in tr["nodes"]])
        tr["dev_effort"] = sum(n["dev_effort"] or 0 for n in tr["nodes"])
        tr["executions"] = sum(n["executions"] for n in tr["nodes"])
        tr["successes"] = sum(n["successes"] for n in tr["nodes"])
        tr["state"] = "framework" if all(n["status"] == "framework" for n in tr["nodes"]) else (tr["end"]["kind"] if tr["end"] else "acquired")
        tn = nodes[f"t:{tid}"]
        tn.update(status=tr["state"], metrics={"executions": tr["executions"], "successes": tr["successes"], "dev_tokens": tr["dev_tokens"],
                                              "dev_effort": tr["dev_effort"], "runs": len(tr["nodes"]), "versions": len(tr["versions"])})
    # ---- aggregate metrics upwards
    children = defaultdict(list)
    for n in nodes.values():
        if n.get("parent"):
            children[n["parent"]].append(n["id"])
    for n in sorted(nodes.values(), key=lambda n: -n["level"]):
        if n["level"] >= 3:
            n.setdefault("metrics", {})
            n["runs"] = sorted(set(n["runs"]))
            continue
        ch = [nodes[c] for c in children[n["id"]]]
        n["runs"] = sorted({k for c in ch for k in c["runs"]})
        n["first_k"] = min([c["first_k"] for c in ch], default=n["first_k"])
        tools = [c for c in ch if c["kind"] in ("tool", "framework")] if n["level"] == 2 else []
        m = Counter()
        for c in ch:
            for key, val in (c.get("metrics") or {}).items():
                if isinstance(val, (int, float)) and key in ("executions", "successes", "dev_tokens", "agent_tools", "framework_ops", "acquired", "calls"):
                    m[key] += val
        if n["level"] == 2:
            m["agent_tools"] = sum(1 for c in tools if c["kind"] == "tool")
            m["framework_ops"] = sum(1 for c in tools if c["kind"] == "framework")
            m["acquired"] = sum(1 for c in tools if c.get("status") == "acquired")
        n["metrics"] = dict(m)
        if n["level"] in (1, 2):
            n["status"] = "acquired" if m.get("acquired") else ("framework" if m.get("framework_ops") else "attempted")
    seen, kept = set(), []
    for e in sorted(edges, key=lambda e: e["k"]):
        key = (e["source"], e["target"], e["kind"])
        if key not in seen and e["source"] in nodes and e["target"] in nodes:
            seen.add(key)
            kept.append(e)
    edges = kept
    analysis = learning_analysis(records)
    domains = [{"id": d, "label": label, "families": fams} for d, label, fams in DOMAINS if f"cap:{d}" in nodes]
    return {"generated_at": time.time(), "records": records, "graph": {"domains": domains, "nodes": list(nodes.values()), "edges": edges},
            "evolution": {"checkpoints": [{"k": r["k"], "run_id": r["run_id"], "dataset": r["dataset"], "live": r["live"], "status": r["status"],
                                           "tokens_total": r["tokens_total"], "tokens_by_activity": r["tokens_by_activity"], "model": r["prov_model"],
                                           "harness": r["prov_harness"], "duration_s": r["duration_s"], "activity_seconds": r["activity_seconds"]} for r in records],
                          "tracks": sorted(tracks.values(), key=lambda t: (t["first_k"], t["tool_id"])), "combinations": combos},
            **analysis}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _sum(xs):
    xs = [x for x in xs if x is not None]
    return float(sum(xs)) if xs else None


# ---------------------------------------------------------------- learning analysis (pareto, saturation, trends, summary)
def _quality_axis(records):
    return "q_within_50mm", "Scan points within 50 mm of the model", "higher"


def _cost_axis(records, qk):
    pairs = lambda key: sum(1 for r in records if r[key] is not None and r[qk] is not None)  # noqa: E731
    if pairs("cost") >= 3:
        return "cost", "API cost [USD]", "recorded/estimated cost"
    if pairs("tokens_total") >= 3:
        return "tokens_total", "Total tokens", "recorded tokens"
    return "duration_s", "Runtime [s]", "runtime (proxy: tokens not recorded for enough runs)"


def pareto(records):
    qk, qlabel, _ = _quality_axis(records)
    ck, clabel, cprov = _cost_axis(records, qk)
    pts = [{"k": r["k"], "run_id": r["run_id"], "dataset": r["dataset"], "cost": r[ck], "quality": r[qk],
            "knowledge": r["tools_available_at_start"], "live": r["live"]} for r in records if r[ck] is not None and r[qk] is not None]
    for p in pts:
        p["dominated"] = any(o is not p and o["cost"] <= p["cost"] and o["quality"] >= p["quality"] and
                             (o["cost"] < p["cost"] or o["quality"] > p["quality"]) for o in pts)
        # 3-objective: cheaper, better and with no more prior knowledge needed
        p["dominated_3d"] = any(o is not p and o["cost"] <= p["cost"] and o["quality"] >= p["quality"] and o["knowledge"] <= p["knowledge"] and
                                (o["cost"] < p["cost"] or o["quality"] > p["quality"] or o["knowledge"] < p["knowledge"]) for o in pts)
    front = sorted([p for p in pts if not p["dominated"]], key=lambda p: p["cost"])
    sweet, method = None, None
    if len(front) >= 3:
        c0, c1 = front[0]["cost"], front[-1]["cost"]
        q0, q1 = min(p["quality"] for p in front), max(p["quality"] for p in front)
        norm = lambda p: ((p["cost"] - c0) / ((c1 - c0) or 1), (p["quality"] - q0) / ((q1 - q0) or 1))  # noqa: E731
        a, b = norm(front[0]), norm(front[-1])
        def dist(p):
            x, y = norm(p)
            return abs((b[1] - a[1]) * x - (b[0] - a[0]) * y + b[0] * a[1] - b[1] * a[0]) / (math.hypot(b[0] - a[0], b[1] - a[1]) or 1)
        sweet = max(front[1:-1], key=dist) if len(front) > 2 else None
        method = "knee of the cost–quality Pareto front (max. normalised distance to the chord between its end points)"
    elif front:
        cs, qs = [p["cost"] for p in pts], [p["quality"] for p in pts]
        util = lambda p: (p["quality"] - min(qs)) / ((max(qs) - min(qs)) or 1) - (p["cost"] - min(cs)) / ((max(cs) - min(cs)) or 1)  # noqa: E731
        sweet, method = max(front, key=util), "best normalised quality minus normalised cost on the front (fewer than 3 front points)"
    return {"quality_key": qk, "quality_label": qlabel, "cost_key": ck, "cost_label": clabel, "cost_provenance": cprov,
            "points": pts, "front": [p["k"] for p in front], "sweet_spot": sweet and sweet["k"], "method": method}


def saturation(records):
    ks = np.array([r["k"] for r in records], float)
    series = {"tools_acquired": [r["tools_acquired_cumulative"] for r in records], "methods": [r["methods_cumulative"] for r in records],
              "capabilities": [r["capabilities_cumulative"] for r in records]}
    out = {"series": series, "new_per_run": [{"k": r["k"], "tools": r["tools_new"] + r["tools_modified"], "methods": len(r["new_methods"]),
                                              "capabilities": len(r["new_capabilities"]), "reused": r["tools_reused"]} for r in records],
           "fit": None, "method": "K·(1 − exp(−k/τ)) fitted to cumulative acquired agent tools; saturation = current / K"}
    inc = np.diff([0] + series["tools_acquired"])
    if len(inc) >= 4:
        h = max(1, len(inc) // 3)
        out["growth"] = {"early_mean": float(np.mean(inc[:h])), "recent_mean": float(np.mean(inc[-h:])), "window": h,
                         "ratio": float(np.mean(inc[-h:]) / np.mean(inc[:h])) if np.mean(inc[:h]) else None}
    y = np.array(series["tools_acquired"], float)
    if len(y) >= 4 and y[-1] > 0 and len(set(y)) > 2:
        try:
            from scipy.optimize import curve_fit
            (K, tau), _ = curve_fit(lambda k, K, tau: K * (1 - np.exp(-k / tau)), ks, y, p0=[max(y[-1] * 1.5, 1), max(len(y) / 2, 1)],
                                    bounds=([y[-1] * 0.5, 0.05], [y[-1] * 50 + 10, 1e4]), maxfev=4000)
            pred = K * (1 - np.exp(-ks / tau))
            ss = float(np.sum((y - y.mean()) ** 2)) or 1.0
            out["fit"] = {"K": float(K), "tau": float(tau), "saturation": float(y[-1] / K), "r2": float(1 - np.sum((y - pred) ** 2) / ss),
                          "at_bound": bool(K <= y[-1] * 0.5 + 1e-6 or K >= y[-1] * 50 + 10 - 1e-6),
                          "curve": [[float(k), float(v)] for k, v in zip(ks, pred)]}
        except Exception as error:  # fit failures are reported, not hidden
            out["fit_error"] = f"{type(error).__name__}: {error}"
    return out


def learning_analysis(records):
    closed = [r for r in records if not r["live"]]
    trends = {key: _spearman([r["k"] for r in closed], [r[key] for r in closed])
              for key in ("tokens_per_component", "runtime_per_component_s", "tokens_total", "duration_s", "q_within_50mm", "q_c2m_rmse_m",
                          "local_share", "vision_share", "agent_tool_share_of_local", "tokens_per_local_call", "tools_reused")}
    par, sat = pareto(records), saturation(records)
    return {"pareto": par, "saturation": sat, "trends": trends, "summary": summary(records, par, sat, trends)}


LANE_EXP = {"semanticbridge_mls": "MLS", "semanticbridge_tls": "TLS", "bridges_lu": "LU", "bridges_uav_lee": "UAV", "bridges_chun": "Chun"}


def lane_learning(records, curation):
    """Learning per sequence (one agent within one study = one sequential tool repository).

    The pooled records are ordered by time over all agents and studies, so their cumulative counts, saturation fit and
    trends mix phases. Here the parts of a logical run (continuations) are merged and every study run gets its position in
    its own agent's bridge sequence."""
    runs = {}
    for r in records:
        c = curation.get(r["run_id"]) or {}
        if c.get("role") not in ("study", "continuation") or r["live"]:
            continue
        h = "dsh" if c.get("harness") in ("dsh", "deepseek-harness") else c.get("harness")
        lane = (h, c.get("experiment_id"))
        x = runs.setdefault(c.get("primary") or r["run_id"], {"lane": lane, "bridge": c.get("bridge"), "t0": r["t0"], "parts": []})
        x["t0"] = min(x["t0"] or 0, r["t0"] or 0)
        x["parts"].append(r)
    lanes = defaultdict(list)
    for rid, x in runs.items():
        ps = sorted(x["parts"], key=lambda p: p["t0"] or 0)
        tok = [p["tokens_total"] for p in ps]
        lanes[x["lane"]].append({"run_id": rid, "bridge": x["bridge"], "t0": x["t0"], "parts": len(ps),
                                 "tools_new": sum(p["tools_new"] for p in ps), "tools_modified": sum(p["tools_modified"] for p in ps),
                                 "tools_reused": sum(p["tools_reused"] for p in ps),
                                 "tokens_total": sum(tok) if None not in tok else None,
                                 "duration_s": sum(p["duration_s"] or 0 for p in ps),
                                 "q_c2m_rmse_m": ps[-1]["q_c2m_rmse_m"], "q_within_50mm": ps[-1]["q_within_50mm"]})
    out = []
    for (h, exp), rs in sorted(lanes.items(), key=lambda kv: (kv[0][1] or "", kv[0][0] or "")):
        rs.sort(key=lambda r: r["t0"] or 0)
        cum = 0
        for i, r in enumerate(rs, 1):
            cum += r["tools_new"]
            r.update(position=i, tools_cumulative=cum)
        pos = [r["position"] for r in rs]
        fit = saturation([{"k": r["position"], "tools_acquired_cumulative": r["tools_cumulative"], "methods_cumulative": 0,
                           "capabilities_cumulative": 0, "tools_new": r["tools_new"], "tools_modified": 0, "new_methods": [],
                           "new_capabilities": [], "tools_reused": r["tools_reused"]} for r in rs])
        out.append({"harness": h, "experiment": exp, "label": f"{HARNESS_NAMES.get(h, h)} · {LANE_EXP.get(exp, exp)}", "runs": rs,
                    "tools_new": cum, "tools_reused": sum(r["tools_reused"] for r in rs),
                    "saturation": (fit.get("fit") or {}).get("saturation") if not (fit.get("fit") or {}).get("at_bound") else None,
                    "growth": fit.get("growth"),
                    "trends": {k: _spearman(pos, [r[k] for r in rs])
                               for k in ("tools_new", "tokens_total", "duration_s", "q_c2m_rmse_m", "q_within_50mm")}})
    return out


def lane_summary(lanes):
    if not lanes:
        return []
    lines = ["The cumulative counts, saturation and trends above order all runs by time over every agent and study; "
             "each agent works on its own sequential repository per study, so learning is read per sequence:"]
    for ln in lanes:
        t = ln["trends"]
        def tr(key, name):
            x = t.get(key)
            return f"{name} rho {x['rho']:+.2f} (p {x['p']:.2f})" if x else None
        g = ln["growth"]
        parts = [f"{ln['label']}: {len(ln['runs'])} bridges, {ln['tools_new']} new tools, {ln['tools_reused']} reuses",
                 f"new tools per bridge {g['early_mean']:.1f} early vs {g['recent_mean']:.1f} late" if g else None,
                 tr("tokens_total", "tokens vs position"), tr("q_c2m_rmse_m", "C2M RMSE vs position")]
        lines.append("; ".join(p for p in parts if p) + ".")
    return lines


HARNESS_NAMES = {"claude-code": "Claude Code", "codex": "Codex", "dsh": "DeepSeek Harness"}


def _fmt(v, unit=""):
    if v is None:
        return "n/a"
    if unit == "%":
        return f"{100 * v:.1f} %"
    if unit == "tok":
        return f"{v / 1e6:.2f} M" if v >= 1e6 else f"{v / 1e3:.1f} k" if v >= 1e3 else f"{v:.0f}"
    if unit == "m":
        return f"{1000 * v:.0f} mm"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def summary(records, par, sat, trends):
    if not records:
        return ["No runs found."]
    lines = []
    datasets = sorted({r["dataset"] for r in records})
    models = Counter(r["prov_model"] or "not recorded" for r in records)
    lines.append(f"{len(records)} runs on {len(datasets)} bridge(s) ({', '.join(datasets)}); models: "
                 + ", ".join(f"{m} ({n})" for m, n in models.most_common()) + ".")
    tracked = [r for r in records if r["tokens_total"] is not None]
    if tracked:
        lines.append(f"Tokens recorded for {len(tracked)}/{len(records)} runs: {_fmt(sum(r['tokens_total'] for r in tracked), 'tok')} in total, "
                     f"median {_fmt(float(np.median([r['tokens_total'] for r in tracked])), 'tok')} per run.")
    last = records[-1]
    lines.append(f"Knowledge base after checkpoint {last['k']}: {last['capabilities_cumulative']} capability domains, {last['methods_cumulative']} methods, "
                 f"{last['tools_acquired_cumulative']} agent-developed tools with ≥ 1 successful execution.")
    tot = Counter()
    for r in records:
        tot.update({"new": r["tools_new"], "modified": r["tools_modified"], "reused": r["tools_reused"], "failed": r["tools_failed"]})
    lines.append(f"Tool development over all runs: {tot['new']} new, {tot['modified']} modified, {tot['failed']} failed attempts, "
                 f"{tot['reused']} reuses of earlier tools.")
    for key, label in (("tokens_per_component", "Tokens per component"), ("runtime_per_component_s", "Runtime per component"),
                       ("q_within_50mm", "Scan coverage ≤ 50 mm"),
                       ("local_share", "Share of local algorithm calls"),
                       ("tools_reused", "Reused tools per run")):
        t = trends.get(key)
        if t:
            word = "increases" if t["rho"] > 0.3 else "decreases" if t["rho"] < -0.3 else "shows no clear trend"
            lines.append(f"{label} {word} over the runs (Spearman ρ = {t['rho']:.2f}, p = {t['p']:.3f}, n = {t['n']}; association only).")
    if sat.get("growth"):
        g = sat["growth"]
        lines.append(f"New acquired tools per run: {g['early_mean']:.1f} in the first {g['window']} vs {g['recent_mean']:.1f} in the last {g['window']} runs"
                     + (f" (ratio {g['ratio']:.2f})." if g["ratio"] is not None else "."))
    if sat.get("fit"):
        f = sat["fit"]
        lines.append(f"Knowledge saturation: {100 * f['saturation']:.0f} % of the fitted asymptote K = {f['K']:.1f} tools (τ = {f['tau']:.1f} runs, R² = {f['r2']:.2f})"
                     + ("; the fit is at a parameter bound, treat with caution." if f.get("at_bound") else "."))
    else:
        lines.append("Knowledge saturation: not estimable yet (needs ≥ 4 runs with growing tool knowledge).")
    if par.get("sweet_spot"):
        p = next(x for x in par["points"] if x["k"] == par["sweet_spot"])
        lines.append(f"Pareto sweet spot ({par['cost_label']} vs {par['quality_label']}): checkpoint #{p['k']} ({p['dataset']}) with "
                     f"{p['knowledge']} tools available at start; {len(par['front'])} of {len(par['points'])} runs are Pareto-optimal.")
    elif par["points"]:
        lines.append(f"Pareto front: {len(par['front'])} of {len(par['points'])} runs are Pareto-optimal ({par['cost_label']} vs {par['quality_label']}).")
    return lines


# ---------------------------------------------------------------- persistence (versioned checkpoints, flat tables)
def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def checkpoint_payload(kb, k):
    rec = kb["records"][k - 1]
    nodes = [{key: n.get(key) for key in ("id", "level", "kind", "label", "domain", "parent", "first_k", "status")}
             | {"runs_until_k": [x for x in n["runs"] if x <= k]} for n in kb["graph"]["nodes"] if n["first_k"] <= k]
    edges = [e for e in kb["graph"]["edges"] if e["k"] <= k]
    tracks = [{"tool_id": t["tool_id"], "label": t["label"], "domain": t["domain"], "family": t["family"],
               "versions": [v["version"] for v in t["versions"] if v["k"] <= k], "nodes": [n for n in t["nodes"] if n["k"] <= k]}
              for t in kb["evolution"]["tracks"] if t["first_k"] <= k]
    return {"schema": SCHEMA, "checkpoint": k, "run_id": rec["run_id"], "dataset": rec["dataset"], "run_status": rec["status"],
            "provenance": {key[5:]: v for key, v in rec.items() if key.startswith("prov_")} | {"models": rec["models"]},
            "run_record": rec, "knowledge": {"nodes": nodes, "relations": edges, "tool_tracks": tracks},
            "counts": {"capabilities": rec["capabilities_cumulative"], "methods": rec["methods_cumulative"],
                       "tools_acquired": rec["tools_acquired_cumulative"], "nodes": len(nodes), "relations": len(edges)}}


def write_checkpoints(kb, folder, complete, state_at=None):
    """One immutable JSON per finished run; a changed recomputation is written as a new revision, never overwritten.

    ``state_at(k)`` returns the knowledge base assembled from runs 1..k only, so a checkpoint holds the
    knowledge as it was after that run (later runs cannot change it retroactively)."""
    folder = Path(folder)
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    index_path = folder / "checkpoints" / "index.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {"schema": SCHEMA, "checkpoints": []}
    known = {(c["run_id"], c["content_sha256"]) for c in index["checkpoints"]}
    previous = index["checkpoints"][-1]["content_sha256"] if index["checkpoints"] else None
    written = 0
    for rec in kb["records"]:
        if rec["live"] or not complete(rec["run_id"]):
            continue
        payload = checkpoint_payload(state_at(rec["k"]) if state_at else kb, rec["k"])
        digest = _digest(payload)
        if (rec["run_id"], digest) in known:
            continue
        revision = 1 + sum(1 for c in index["checkpoints"] if c["run_id"] == rec["run_id"])
        name = f"kc_{rec['k']:04d}_{rec['run_id'][:24]}_r{revision}.json".replace("/", "_")
        doc = {**payload, "revision": revision, "content_sha256": digest, "previous_checkpoint_sha256": previous, "written_at": time.time()}
        (folder / "checkpoints" / name).write_text(json.dumps(doc, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
        index["checkpoints"].append({"file": name, "k": rec["k"], "run_id": rec["run_id"], "dataset": rec["dataset"], "revision": revision,
                                     "content_sha256": digest, "model": rec["prov_model"], "written_at": doc["written_at"]})
        known.add((rec["run_id"], digest))
        previous = digest
        written += 1
    if written or not index_path.is_file():
        index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    write_tables(kb, folder)
    return index


def write_tables(kb, folder):
    folder = Path(folder)
    flat = lambda v: json.dumps(v, default=float, ensure_ascii=False) if isinstance(v, (dict, list)) else v  # noqa: E731
    rows = kb["records"]
    if rows:
        keys = list(rows[0])
        with (folder / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows({k: flat(r.get(k)) for k in keys} for r in rows)
    with (folder / "nodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "level", "kind", "label", "domain", "parent", "first_checkpoint", "status", "runs", "metrics"])
        for n in kb["graph"]["nodes"]:
            w.writerow([n["id"], n["level"], n["kind"], n["label"], n.get("domain"), n.get("parent"), n["first_k"], n.get("status"),
                        ";".join(map(str, n["runs"])), flat(n.get("metrics") or {})])
    with (folder / "relations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "target", "kind", "checkpoint", "evidence"])
        for n in kb["graph"]["nodes"]:
            if n.get("parent"):
                w.writerow([n["parent"], n["id"], "contains", n["first_k"], "hierarchy (see module docstring)"])
        for e in kb["graph"]["edges"]:
            w.writerow([e["source"], e["target"], e["kind"], e["k"], e["evidence"]])
    with (folder / "tool_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tool_id", "label", "domain", "family", "checkpoint", "run_id", "status", "outcome", "versions_created", "executions",
                    "successes", "dev_tokens", "dev_effort", "components", "model", "harness"])
        for t in kb["evolution"]["tracks"]:
            for n in t["nodes"]:
                w.writerow([t["tool_id"], t["label"], t["domain"], t["family"], n["k"], n["run_id"], n["status"], n["outcome"],
                            ";".join(n["versions_created"]), n["executions"], n["successes"], n["dev_tokens"], n["dev_effort"],
                            len(n["components"]), n["model"], n["harness"]])
    (folder / "summary.md").write_text("# Agent learning summary\n\nGenerated deterministically from recorded data "
                                       f"({time.strftime('%Y-%m-%d %H:%M')}); no model calls.\n\n"
                                       + "\n".join(f"- {line}" for line in kb["summary"]) + "\n", encoding="utf-8")


def tool_source(kb, tool_id, version):
    """Source of one recorded tool version (only ids/versions present in the knowledge base)."""
    from ..science.behaviour import _plugin_source
    tr = next((t for t in kb["evolution"]["tracks"] if t["tool_id"] == tool_id), None)
    if tr is None:
        return None
    v = next((v for v in tr["versions"] if v["version"] == version), None) if version else (tr["versions"][-1] if tr["versions"] else None)
    if v is None:
        return {"tool_id": tool_id, "version": version, "code": None, "source": "version not created in a recorded run"}
    code, source = _plugin_source(Path(v["source_root"]), tool_id, v["version"], Path(v["scene_folder"]), v["experiment"])
    return {"tool_id": tool_id, "version": v["version"], "code": code, "source": source, "code_sha256": v["code_sha256"]}
