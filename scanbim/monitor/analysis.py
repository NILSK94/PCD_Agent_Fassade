"""Behaviour analyses for the monitor: token flow, tool efficiency, tool landscape, decision trees.

All values are derived deterministically from the journal, research capture and the monitor's
own checkpoint evaluation. Heuristic links are labelled 'estimated'; missing data stays null.

Definitions (also in scientific_evaluation/metric_definitions.md):
* Token attribution: a model request is attributed to the next top-level tool call that starts
  after it (within the run); requests without a following call are 'no tool call'.
* Self-developed tools available at time t: tool versions created by the agent in this run
  (create_plugin/define_tool, adapted/modified/generated origins) up to t; ad-hoc programs from
  run_experiment are counted separately.
* Development cost of a tool: tokens attributed to the calls that created or revised it plus the
  tokens of its failed executions. Fallback without token data: development attempts
  (versions created in the run + failed executions).
* Geometric benefit of a tool: scan-supported model surface (m², share of the component surface
  within 50 mm of the scan) of the final components whose geometry source or input measurement
  is an experiment produced by that tool, from the monitor's latest evaluated checkpoint.
* Usage: executions of the tool (successful + failed).
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict

import numpy as np

from ..science import behaviour as B
from .knowledge import _activity

CREATE_OPS = {"create_plugin", "define_tool", "import_plugin"}
EXEC_OPS = {"run_plugin", "run_experiment", "call_custom_tool", "apply_method"}
ACTIVE = {"measuring", "modeling", "checking", "improving", "unexamined"}


# ---------------------------------------------------------------- token attribution
def token_attribution(tl):
    tok = tl["tokens"]
    items = sorted([e for e in tl["events"] if e["lane"] != "human"], key=lambda e: e["t0"])
    starts = [e["t0"] for e in items]
    out = {"available": bool(tok.get("available") and any(p.get("delta") for p in tok["points"])), "per_event": {},
           "flows": [], "by_lane": {}, "by_activity": {}, "by_op": {}, "no_tool_call": 0,
           "method": "next tool call after the request (estimated)"}
    if not out["available"]:
        return out
    flows = Counter()
    for p in tok["points"]:
        i = bisect.bisect_left(starts, p["t"] - 0.05)  # 50 ms for timestamp rounding
        ev = items[i] if i < len(items) else None
        lane = ev["lane"] if ev else "no_tool_call"
        op = ev["op"] if ev else "no tool call"
        total = p.get("delta") or 0
        if ev:
            out["per_event"][ev["id"]] = out["per_event"].get(ev["id"], 0) + total
        else:
            out["no_tool_call"] += total
        act = _activity(ev) if ev else "llm"
        out["by_lane"][lane] = out["by_lane"].get(lane, 0) + total
        out["by_activity"][act] = out["by_activity"].get(act, 0) + total
        out["by_op"][op] = out["by_op"].get(op, 0) + total
        for kind, key in (("Uncached input", "d_input"), ("Cached input", "d_cached"),
                          ("Cache writes", "d_cache_write"), ("Output", "d_output")):
            if p.get(key):
                flows[(kind, act)] += p[key]
        flows[("act", act, op)] += total
    top_ops = {op for op, _ in Counter(out["by_op"]).most_common(10)}
    for key, v in flows.items():
        if key[0] == "act":
            _, act, op = key
            out["flows"].append({"source": f"act:{act}", "target": f"op:{op if op in top_ops else 'other operations'}", "value": v})
        else:
            out["flows"].append({"source": f"type:{key[0]}", "target": f"act:{key[1]}", "value": v})
    merged = defaultdict(float)
    for f in out["flows"]:
        merged[(f["source"], f["target"])] += f["value"]
    out["flows"] = [{"source": s, "target": t, "value": v} for (s, t), v in merged.items() if v > 0]
    return out


# ---------------------------------------------------------------- tools
def tool_rows(run):
    """Per tool (all versions of a plugin id): origin, cost, benefit, usage."""
    b = run.bundle
    catalogue, executions, _ = B.tool_analysis(b, run.events)
    run.executions = executions  # kept for the results view (event -> executed tool version)
    return catalogue, executions


def tool_landscape(run, tl, attribution, checkpoints):
    catalogue, executions = tool_rows(run)
    latest = next((c for c in reversed(checkpoints) if c.get("status") == "done" and c.get("per_component")), None)
    supported = {}
    for pc in (latest or {}).get("per_component") or []:
        if pc.get("area_m2") is not None and pc.get("supported_share") is not None:
            supported[pc["id"]] = pc["area_m2"] * pc["supported_share"]
    # component -> experiments it was built from (geometry source and input measurements)
    comp_sources = defaultdict(set)
    for e in tl["events"]:
        added = (e.get("changes") or {}).get("added", []) + (e.get("changes") or {}).get("modified", [])
        for ref in e.get("measurements") or []:
            if ref.startswith("experiment_id:"):
                for cid in added:
                    comp_sources[cid].add(ref.split(":", 1)[1])
    per_event = attribution.get("per_event", {})
    tok_avail = attribution.get("available")
    by_tool = {}
    for row in catalogue:
        tid = row["tool_id"]
        t = by_tool.setdefault(tid, {"tool_id": tid, "name": row["name"] or tid, "family": row["primary_family"],
                                     "origin": row["origin"], "versions": 0, "versions_created": 0, "executions": 0,
                                     "successes": 0, "failures": 0, "ad_hoc": row["ad_hoc_experiment"],
                                     "experiments": set(), "first_time": row["first_time"]})
        t["versions"] += 1
        t["versions_created"] += int(bool(row["created_in_run"]))
        t["executions"] += row["executions"]
        t["successes"] += row["successes"]
        t["failures"] += row["failures"]
        t["experiments"].update(filter(None, (row["experiment_ids"] or "").split(";")))
        if row["created_in_run"] and t["origin"] in ("framework_provided", "agent_reused", "available_unused"):
            t["origin"] = row["origin"]
    for t in by_tool.values():
        dev_tokens = 0
        for e in tl["events"]:
            refs = " ".join(e.get("tools") or [])
            if t["tool_id"] not in refs:
                continue
            if e["op"] in CREATE_OPS or (e["op"] in EXEC_OPS and e["status"] != "ok"):
                dev_tokens += per_event.get(e["id"], 0)
            elif e["op"] == "run_experiment" and t["ad_hoc"]:
                dev_tokens += per_event.get(e["id"], 0)
        comps = [cid for cid, exps in comp_sources.items() if exps & t["experiments"]]
        t.update(dev_cost_tokens=dev_tokens if tok_avail else None,
                 dev_effort=t["versions_created"] + t["failures"],
                 benefit_m2=float(sum(supported.get(c, 0.0) for c in comps)) if latest else None,
                 components=len(comps), usage=t["executions"],
                 success_rate=(t["successes"] / t["executions"]) if t["executions"] else None)
        t["experiments"] = len(t["experiments"])
    return list(by_tool.values()), catalogue


# ---------------------------------------------------------------- efficiency
def efficiency(tl, catalogue):
    created = sorted(r["first_time"] for r in catalogue if r["created_in_run"] and not r["ad_hoc_experiment"]
                     and r["origin"] in ("agent_generated", "agent_modified", "agent_adapted") and r.get("first_time"))
    adhoc = sorted(r["first_time"] for r in catalogue if r["created_in_run"] and r["ad_hoc_experiment"] and r.get("first_time"))
    t0 = tl["run"]["t0"] or 0
    tools_series = [[t - t0, i + 1] for i, t in enumerate(created)]
    adhoc_series = [[t - t0, i + 1] for i, t in enumerate(adhoc)]
    available_at = lambda t: bisect.bisect_right([c - t0 for c in created], t)  # noqa: E731
    tok = tl["tokens"]
    if tok.get("available") and tok["points"]:
        per = [[p["t"], p.get("delta")] for p in tok["points"] if p.get("delta")]
        metric = "Tokens per CLI turn" if any(p.get("scope") == "cli_turn" for p in tok["points"]) else "Tokens per model call"
        unit, prov = "tok", "recorded"
    else:
        items = sorted([e for e in tl["events"] if e["lane"] != "human"], key=lambda e: e["t0"])
        per = [[b["t0"], max(0.0, b["t0"] - a["t1"])] for a, b in zip(items, items[1:])]
        metric, unit, prov = "Model time per decision [s] (proxy: gap between tool calls; tokens not recorded)", "s", "reconstructed"
    xs = np.array([available_at(t) for t, _ in per], float)
    ys = np.array([v for _, v in per], float)
    reg = {"n": int(len(ys)), "slope": None, "intercept": None, "spearman_rho": None, "spearman_p": None}
    if len(ys) >= 5 and len(set(xs)) > 1:
        slope, intercept = np.polyfit(xs, ys, 1)
        from scipy.stats import spearmanr
        rho = spearmanr(xs, ys)
        reg.update(slope=float(slope), intercept=float(intercept), spearman_rho=float(rho.statistic), spearman_p=float(rho.pvalue))
    window = max(3, len(per) // 15)
    smooth = [[per[i][0], float(np.mean(ys[max(0, i - window + 1):i + 1]))] for i in range(len(per))]
    return {"metric": metric, "unit": unit, "provenance": prov, "per_call": per, "rolling": smooth, "window": window,
            "tools_available": tools_series, "adhoc_programs": adhoc_series,
            "scatter": [[int(x), float(y)] for x, y in zip(xs, ys)], "regression": reg,
            "note": "Association only; a decrease can also come from phase changes (e.g. fewer views late in the run)."}


def quality_vs_tokens(tl, checkpoints):
    tok = tl["tokens"]
    if not (tok.get("available") and tok["points"]):
        return {"available": False, "points": []}
    ts = [p["t"] for p in tok["points"]]
    pts = []
    for c in checkpoints:
        if c.get("status") != "done" or c.get("c2m_rmse_m") is None:
            continue
        i = bisect.bisect_right(ts, c["t"]) - 1
        total = tok["points"][i]["total"] if i >= 0 else 0
        pts.append({"tokens": total, "c2m_rmse_m": c["c2m_rmse_m"], "within_50mm": c.get("within_50mm"), "t": c["t"],
                    "components": c.get("components")})
    return {"available": True, "points": pts}


# ---------------------------------------------------------------- decision tree
def decision_tree(run, tl):
    raw = {e.get("seq"): e for e in run.bundle.journal}
    by_id = {e["event_id"]: e for e in run.events}
    t0 = tl["run"]["t0"] or 0
    plan, decisions, active, root = {}, [], None, []
    order = []
    unplanned = {"kind": "group", "label": "Actions not linked to a plan item", "children": []}

    def node_for(e, link):
        return {"kind": "action", "t": e["t1"], "op": e["op"], "lane": e["lane"], "status": e["status"],
                "rationale": e.get("rationale"), "components": e.get("components") or [],
                "changes": e.get("changes"), "link": link, "error": e.get("error")}
    for e in sorted(tl["events"], key=lambda e: e["t1"]):
        if e["lane"] == "human":
            target = unplanned
            target["children"].append({**node_for(e, "human"), "kind": "human"})
            continue
        n = by_id.get(e["id"])
        raw_e = raw.get(n.get("scene_seq")) if n else None
        args = (raw_e or {}).get("args") or {}
        if e["op"] == "update_reconstruction_plan":
            for item in args.get("items") or []:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                p = plan.get(item["id"])
                if p is None:
                    p = plan[item["id"]] = {"kind": "hypothesis", "id": item["id"], "label": item.get("label") or item["id"],
                                            "t": e["t1"], "history": [], "element_ids": set(), "evidence": [], "children": [],
                                            "uncertainty": None}
                    order.append(item["id"])
                if item.get("label"):
                    p["label"] = item["label"]
                if item.get("status") and (not p["history"] or p["history"][-1][1] != item["status"]):
                    p["history"].append((e["t1"], item["status"]))
                    p["children"].append({"kind": "status", "t": e["t1"], "status": item["status"],
                                          "rationale": e.get("rationale"), "next_action": item.get("next_action")})
                p["element_ids"].update(item.get("element_ids") or [])
                p["evidence"] = sorted(set(p["evidence"]) | set(item.get("evidence") or []))
                if item.get("uncertainty"):
                    p["uncertainty"] = item["uncertainty"]
                if item.get("status") in ACTIVE:
                    active = item["id"]
                elif active == item["id"]:
                    active = None
            continue
        comps = set(e.get("components") or []) | set((e.get("changes") or {}).get("added", []))
        linked = next((pid for pid in reversed(order) if comps & plan[pid]["element_ids"]), None)
        if e["op"] == "record_decision":
            nd = {"kind": "decision", "t": e["t1"], "statement": args.get("decision"), "reason": args.get("reason"),
                  "evidence": args.get("evidence"), "confidence": args.get("confidence"), "rationale": e.get("rationale")}
            target = plan[linked]["children"] if linked else (plan[active]["children"] if active else unplanned["children"])
            target.append({**nd, "link": "component" if linked else ("temporal" if active else "none")})
            continue
        if linked:
            plan[linked]["children"].append(node_for(e, "component (reconstructed)"))
        elif active:
            plan[active]["children"].append(node_for(e, "temporal (estimated)"))
        else:
            unplanned["children"].append(node_for(e, "none"))
    for pid in order:
        p = plan[pid]
        p["final_status"] = p["history"][-1][1] if p["history"] else None
        p["element_ids"] = sorted(p["element_ids"])
        p["history"] = [{"t": t, "status": s} for t, s in p["history"]]
        p["actions"] = sum(1 for c in p["children"] if c["kind"] == "action")
        p["built"] = sum(len((c.get("changes") or {}).get("added", [])) for c in p["children"] if c["kind"] == "action")
        root.append(p)
    if unplanned["children"]:
        # without a plan, split into episodes that end with a geometry change
        episodes, cur = [], []
        for c in unplanned["children"]:
            cur.append(c)
            if (c.get("changes") or {}).get("added") or (c.get("changes") or {}).get("modified"):
                episodes.append(cur)
                cur = []
        if cur:
            episodes.append(cur)
        unplanned["children"] = [{"kind": "episode", "label": f"Episode {i + 1}: {len(ep)} actions"
                                  + (f" → {ep[-1]['op']}" if ep[-1].get("op") else ""), "t": ep[0]["t"], "children": ep}
                                 for i, ep in enumerate(episodes)] if len(episodes) > 1 else unplanned["children"]
        unplanned["actions"] = sum(len(ep.get("children", [ep])) for ep in unplanned["children"])
        root.append(unplanned)
    return {"kind": "run", "label": tl["run"]["run_id"], "children": root,
            "note": "Actions are linked to plan items by shared components (reconstructed) or, otherwise, to the most "
                    "recently active plan item (estimated). Rationales are the agent's public explanations."}


def lane_sequence(tl, depth=8):
    seq = [e["lane"] for e in sorted(tl["events"], key=lambda e: e["t0"]) if e["lane"] != "human"]
    collapsed = [s for i, s in enumerate(seq) if not i or s != seq[i - 1]]
    return collapsed[:depth]


def decision_flow(sequences):
    """Prefix tree over phase sequences of several runs: how runs branch from the first decisions on."""
    root = {"lane": "start", "count": len(sequences), "runs": [r for r, _ in sequences], "children": {}}
    for run_id, seq in sequences:
        node = root
        for lane in seq:
            child = node["children"].setdefault(lane, {"lane": lane, "count": 0, "runs": [], "children": {}})
            child["count"] += 1
            child["runs"].append(run_id)
            node = child

    def finalize(n):
        return {**n, "children": [finalize(c) for c in sorted(n["children"].values(), key=lambda c: -c["count"])]}
    return finalize(root)


def run_analysis(run, tl):
    att = token_attribution(tl)
    tools, catalogue = tool_landscape(run, tl, att, tl["checkpoints"])
    run.catalogue = catalogue  # kept for the knowledge analysis (not serialised: contains source code)
    return {"token_flow": att, "tools": tools, "efficiency": efficiency(tl, catalogue),
            "quality_vs_tokens": quality_vs_tokens(tl, tl["checkpoints"]), "decision_tree": decision_tree(run, tl),
            "lane_sequence": lane_sequence(tl)}


def overview(summaries, analyses):
    """Cross-run summary: per-run rows, tool generalisation matrix, global landscape, decision flow."""
    runs = sorted(summaries, key=lambda s: s["run"]["t0"] or 0)
    created_before, rows = set(), []
    for s in runs:
        a = analyses[s["run"]["run_id"]]
        tl = s
        done = [c for c in tl["checkpoints"] if c.get("status") == "done" and c.get("c2m_rmse_m") is not None]
        last = done[-1] if done else {}
        tok = tl["tokens"]
        total = tok["points"][-1]["total"] if tok.get("available") and tok["points"] else None
        comps = tl["components"][-1]["count"] if tl["components"] else 0
        explicit = [t for t in a["tools"] if not t["ad_hoc"]]
        rows.append({"run_id": s["run"]["run_id"], "dataset": s["run"]["dataset"], "configuration": s["run"]["configuration"],
                     "model": s["run"].get("model") or s["run"].get("harness"), "model_label": s["run"].get("model_label"),
                     "status": s["run"]["status"], "t0": s["run"]["t0"], "duration_s": s["run"]["duration_s"],
                     "components": comps, "c2m_rmse_m": last.get("c2m_rmse_m"), "within_50mm": last.get("within_50mm"),
                     "m2c_rmse_m": last.get("m2c_rmse_m"), "tokens": total,
                     "tokens_per_component": (total / comps) if total is not None and comps else None,
                     "runtime_per_component_s": (s["run"]["duration_s"] / comps) if s["run"]["duration_s"] and comps else None,
                     "tools_available_at_start": len(created_before),
                     "tools_created": sum(1 for t in explicit if t["versions_created"]),
                     "tool_executions": sum(t["executions"] for t in a["tools"]),
                     "sparkline": [[c["t"], c["c2m_rmse_m"]] for c in done],
                     "components_line": [[p["t"], p["count"]] for p in tl["components"]]})
        created_before |= {t["tool_id"] for t in explicit if t["versions_created"]}
    matrix = defaultdict(lambda: defaultdict(lambda: {"executions": 0, "successes": 0, "created": False, "runs": 0}))
    land = {}
    for s in runs:
        a, ds = analyses[s["run"]["run_id"]], s["run"]["dataset"]
        for t in a["tools"]:
            cell = matrix[t["tool_id"]][ds]
            cell["executions"] += t["executions"]
            cell["successes"] += t["successes"]
            cell["created"] = cell["created"] or bool(t["versions_created"])
            cell["runs"] += 1
            g = land.setdefault(t["tool_id"], {"tool_id": t["tool_id"], "name": t["name"], "family": t["family"], "ad_hoc": t["ad_hoc"],
                                               "dev_cost_tokens": None, "dev_effort": 0, "benefit_m2": None, "usage": 0,
                                               "components": 0, "datasets": set(), "runs": 0})
            g["dev_effort"] += t["dev_effort"]
            g["usage"] += t["usage"]
            g["components"] += t["components"]
            g["runs"] += 1
            g["datasets"].add(ds)
            if t["dev_cost_tokens"] is not None:
                g["dev_cost_tokens"] = (g["dev_cost_tokens"] or 0) + t["dev_cost_tokens"]
            if t["benefit_m2"] is not None:
                g["benefit_m2"] = (g["benefit_m2"] or 0) + t["benefit_m2"]
    for g in land.values():
        g["datasets"] = sorted(g["datasets"])
    datasets = sorted({s["run"]["dataset"] for s in runs})
    tool_ids = sorted(matrix, key=lambda k: (-len(matrix[k]), -sum(c["executions"] for c in matrix[k].values())))
    flow = decision_flow([(s["run"]["run_id"], analyses[s["run"]["run_id"]]["lane_sequence"]) for s in runs])
    return {"runs": rows, "datasets": datasets,
            "matrix": [{"tool_id": tid, "name": land[tid]["name"], "ad_hoc": land[tid]["ad_hoc"],
                        "cells": {ds: dict(matrix[tid][ds]) for ds in matrix[tid]}} for tid in tool_ids],
            "landscape": list(land.values()), "decision_flow": flow}
