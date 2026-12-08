"""Agent behaviour analysis: tools, strategies, hypotheses, multimodality, autonomy, efficiency.

Every metric row states numerator, denominator and provenance (recorded /
reconstructed / estimated / unavailable). Heuristic links (e.g. "visually initiated")
are labelled ESTIMATED and listed in metric_definitions.md.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import ESTIMATED, RECONSTRUCTED, RECORDED, UNAVAILABLE
from .algorithms import analyse_code, change_type, code_diff
from .bundle import read_jsonl

TOOL_CREATE = {"create_plugin", "define_tool", "import_plugin"}
TOOL_RUN = {"run_plugin", "run_experiment", "call_custom_tool", "apply_method"}
VISUAL = {"request_view"}
VISUAL_RESULT_TOOLS = {"section_stack", "detect_deck_equipment"}
NUMERICAL_PHASES = {"measurement", "tool_execution", "validation"}
FRAMEWORK_PLUGINS = {"section_stack"}
PLAN_STATUS = {"unexamined": "proposed", "measuring": "under_investigation", "modeling": "under_investigation",
               "checking": "under_investigation", "improving": "revised", "done": "supported", "blocked": "unresolved"}


def _metric(name, value, numerator=None, denominator=None, provenance=RECORDED, unit=None, note=None):
    return {"metric": name, "value": value, "numerator": numerator, "denominator": denominator,
            "provenance": provenance if value is not None else UNAVAILABLE, "unit": unit, "note": note}


def _rate(name, num, den, provenance=RECORDED, note=None):
    return _metric(name, (num / den) if den else None, num, den, provenance, "ratio", note)


def _raw(bundle):
    return {e.get("seq"): e for e in bundle.journal}


# ------------------------------------------------------------------ tools

def plugin_root(bundle):
    if bundle.research_folder and (bundle.research_folder / "tool-repository-final" / ".scanbim-plugins").is_dir():
        return bundle.research_folder / "tool-repository-final"
    if bundle.manifest and (bundle.manifest.get("tool_repository") or {}).get("root"):
        root = Path(bundle.manifest["tool_repository"]["root"])
        if (root / ".scanbim-plugins").is_dir():
            return root
    return bundle.data_root


def _plugin_source(root, plugin_id, version, scene_folder=None, experiment_id=None):
    if experiment_id and scene_folder and (scene_folder / f"experiment-{experiment_id}" / "program.py").is_file():
        text = (scene_folder / f"experiment-{experiment_id}" / "program.py").read_text(encoding="utf-8")
        prefix = "parameters = data_info.get('parameters', {})\n"
        return (text[len(prefix):] if text.startswith(prefix) else text), "executed_program"
    path = Path(root) / ".scanbim-plugins" / plugin_id / "versions" / str(version) / "main.py"
    if path.is_file():
        return path.read_text(encoding="utf-8"), "plugin_store"
    return None, UNAVAILABLE


def _manifest(root, plugin_id, version):
    path = Path(root) / ".scanbim-plugins" / plugin_id / "versions" / str(version) / "plugin.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def tool_analysis(bundle, events):
    """Tool catalogue (one row per tool version), execution history and strategy/change events."""
    raw = _raw(bundle)
    root = plugin_root(bundle)
    initial = set()
    if bundle.research_folder:
        snap = json.loads((bundle.research_folder / "tool-repository-initial.json").read_text(encoding="utf-8")) \
            if (bundle.research_folder / "tool-repository-initial.json").is_file() else {}
        initial = {(pid, v) for pid, versions in (snap.get("plugins") or {}).items() for v in versions}
    versions = {}       # (pid, ver) -> record
    executions = []
    for r in events:
        e = raw.get(r["scene_seq"])
        if e is None:
            continue
        tool, args, result = e["tool"], e.get("args") or {}, e.get("result")
        if not isinstance(result, dict):
            result = {}
        ref = None
        if tool in ("create_plugin", "import_plugin") and result.get("id"):
            ref = (result["id"], result.get("version"))
        elif tool in ("define_tool", "run_experiment", "run_plugin", "call_custom_tool") and isinstance(result.get("plugin"), dict):
            ref = (result["plugin"].get("id"), result["plugin"].get("version"))
        if not ref or not ref[0]:
            continue
        rec = versions.setdefault(ref, {"plugin_id": ref[0], "version": ref[1], "first_event": r["event_id"],
                                        "first_time": r["time"], "created_in_run": False, "created_by": None,
                                        "created_by_actor": None, "description": None, "name": None,
                                        "executions": 0, "successes": 0, "failures": 0, "errors": [],
                                        "experiment_ids": [], "parameters_seen": [], "components": set(),
                                        "durations_s": [], "first_experiment": None})
        if tool in TOOL_CREATE or (tool == "run_experiment" and rec["created_by"] is None):
            if rec["created_by"] is None:
                rec.update(created_in_run=True, created_by=tool, created_by_actor=e.get("actor"))
        if tool in ("run_experiment", "run_plugin", "call_custom_tool"):
            ok = bool(result.get("ok"))
            rec["executions"] += 1
            rec["successes" if ok else "failures"] += 1
            if not ok:
                rec["errors"].append(str(result.get("error", ""))[:300])
            if result.get("id"):
                rec["experiment_ids"].append(result["id"])
                rec["first_experiment"] = rec["first_experiment"] or result["id"]
            if isinstance(result.get("duration_s"), (int, float)):
                rec["durations_s"].append(result["duration_s"])
            params = (result.get("data_info") or {}).get("parameters") or args.get("parameters")
            rec["parameters_seen"].append(json.dumps(params, sort_keys=True, default=str)[:400] if params else "{}")
            executions.append({"run_id": bundle.run_id, "event_id": r["event_id"], "time": r["time"],
                               "plugin_id": ref[0], "version": ref[1], "via": tool, "ok": ok,
                               "experiment_id": result.get("id"), "duration_s": result.get("duration_s"),
                               "error": None if ok else str(result.get("error", ""))[:300],
                               "parameters": rec["parameters_seen"][-1]})
    # components produced from experiments
    exp_owner = {x: ref for ref, rec in versions.items() for x in rec["experiment_ids"]}
    final_elements = (bundle.journal[-1].get("snapshot") or {}).get("elements") or [] if bundle.journal else []
    for element in final_elements:
        x = (element.get("evidence") or {}).get("experiment_id")
        if x in exp_owner:
            versions[exp_owner[x]]["components"].add(element["id"])
    # lineage per plugin id
    catalogue, changes = [], []
    by_plugin = defaultdict(list)
    for ref, rec in versions.items():
        by_plugin[ref[0]].append(rec)
    for pid, recs in by_plugin.items():
        recs.sort(key=lambda r: r["first_time"] or 0)
        prev_analysis, prev_rec, prev_code = None, None, None
        for n, rec in enumerate(recs, 1):
            code, source = _plugin_source(root, pid, rec["version"], bundle.scene_folder, rec["first_experiment"])
            manifest = _manifest(root, pid, rec["version"])
            analysis = analyse_code(code) if code is not None else None
            existed_before = (pid, rec["version"]) in initial or (not rec["created_in_run"])
            if pid in FRAMEWORK_PLUGINS and existed_before:
                origin = "framework_provided"
            elif rec["created_by_actor"] == "human":
                origin = "human_provided"
            elif existed_before:
                origin = "agent_reused"
            elif n > 1 and prev_rec is not None:
                origin = "agent_adapted" if not prev_rec["created_in_run"] else "agent_modified"
            else:
                origin = "agent_generated"
            change = change_type(prev_analysis, analysis or {"families": {}, "syntax_ok": True},
                                 bool(prev_rec and prev_rec["failures"] and not prev_rec["successes"]),
                                 bool(prev_rec and prev_analysis and not prev_analysis["syntax_ok"])) if n > 1 else "initial_strategy"
            params = Counter(rec["parameters_seen"])
            row = {
                "tool_id": pid, "version": rec["version"], "version_index": n, "parent_version": prev_rec["version"] if prev_rec else None,
                "name": manifest.get("name"), "kind": manifest.get("kind"),
                "intended_purpose_agent_text": (manifest.get("description") or "")[:500],
                "origin": origin, "created_in_run": rec["created_in_run"], "created_by_tool": rec["created_by"],
                "ad_hoc_experiment": rec["created_by"] == "run_experiment",
                "code_sha256": manifest.get("code_sha256"), "source_available": source,
                "code_lines": analysis["lines"] if analysis else None,
                "syntax_ok": analysis["syntax_ok"] if analysis else None,
                "primary_family": analysis["primary_family"] if analysis else "unclassified",
                "families": ";".join(analysis["families"]) if analysis else "",
                "family_evidence": json.dumps(analysis["families"]) if analysis else "{}",
                "imports": ";".join(analysis["imports"]) if analysis else "",
                "scene_specific_flags": len(analysis["scene_specific"]) if analysis else None,
                "scene_specific_detail": json.dumps(analysis["scene_specific"]) if analysis else "[]",
                "generalisability": ("scene_specific" if analysis and analysis["scene_specific"] else
                                     "potentially_generalisable" if analysis else "unknown"),
                "executions": rec["executions"], "successes": rec["successes"], "failures": rec["failures"],
                "distinct_parameter_sets": len(params),
                "mean_runtime_s": float(np.mean(rec["durations_s"])) if rec["durations_s"] else None,
                "error_history": " | ".join(rec["errors"][:5]), "experiment_ids": ";".join(rec["experiment_ids"]),
                "components": ";".join(sorted(rec["components"])), "change_type": change,
                "run_id": bundle.run_id, "first_event": rec["first_event"], "first_time": rec["first_time"],
            }
            catalogue.append(row)
            if n > 1:
                changes.append({"run_id": bundle.run_id, "tool_id": pid, "from_version": prev_rec["version"],
                                "to_version": rec["version"], "change_type": change, "time": rec["first_time"],
                                "event_id": rec["first_event"],
                                "previous_families": ";".join(prev_analysis["families"]) if prev_analysis else "",
                                "new_families": row["families"],
                                "trigger_previous_failures": prev_rec["failures"], "trigger_errors": prev_rec["errors"][-1:] and prev_rec["errors"][-1],
                                "successful": rec["successes"] > 0,
                                "diff": code_diff(prev_code, code) if prev_code and code else ""})
            if rec["executions"] > 1 and len(params) > 1:
                changes.append({"run_id": bundle.run_id, "tool_id": pid, "from_version": rec["version"],
                                "to_version": rec["version"], "change_type": "parameter_adjustment",
                                "time": rec["first_time"], "event_id": rec["first_event"],
                                "previous_families": row["families"], "new_families": row["families"],
                                "trigger_previous_failures": rec["failures"], "trigger_errors": "",
                                "successful": rec["successes"] > 0, "diff": "", "parameter_sets": len(params)})
            row["_code"] = code
            prev_analysis, prev_rec, prev_code = analysis, rec, code
    return catalogue, executions, changes


def strategies(bundle, events, catalogue):
    """Per component: the producing operation/tool family sequence; changes between successive builds."""
    family = {(t["tool_id"], t["version"]): t["primary_family"] for t in catalogue}
    exp_family = {}
    for t in catalogue:
        for x in (t["experiment_ids"] or "").split(";"):
            if x:
                exp_family[x] = (t["tool_id"], t["primary_family"])
    raw = _raw(bundle)
    history = defaultdict(list)
    for r in events:
        if not r["component_changes"]:
            continue
        e = raw.get(r["scene_seq"])
        elements = {x["id"]: x for x in ((e.get("snapshot") or {}).get("elements") or [])}
        for cid in r["component_changes"]["added"] + r["component_changes"]["modified"]:
            element = elements.get(cid) or {}
            x = (element.get("evidence") or {}).get("experiment_id")
            tool, fam = exp_family.get(x, (None, None))
            strategy = f"{r['operation']}|{fam or element.get('kind') or 'framework'}"
            history[cid].append({"time": r["time"], "event_id": r["event_id"], "operation": r["operation"],
                                 "tool": tool, "family": fam, "strategy": strategy})
    rows = []
    for cid, steps in history.items():
        for k, step in enumerate(steps):
            prev = steps[k - 1] if k else None
            if prev is None:
                kind = "initial_strategy"
            elif prev["strategy"] == step["strategy"] and prev["tool"] == step["tool"]:
                kind = "same_strategy_revision"
            elif prev["operation"] != step["operation"] or (prev["family"] and step["family"] and prev["family"] != step["family"]):
                kind = "strategy_replacement"
            else:
                kind = "tool_change_same_family"
            rows.append({"run_id": bundle.run_id, "component_id": cid, "step": k + 1, "time": step["time"],
                         "event_id": step["event_id"], "operation": step["operation"], "tool": step["tool"],
                         "algorithm_family": step["family"], "strategy": step["strategy"], "change": kind,
                         "previous_strategy": prev["strategy"] if prev else None})
    return rows


# ------------------------------------------------------------------ hypotheses / decisions / evidence

def reasoning(bundle, events):
    raw = _raw(bundle)
    hypotheses, decisions, observations = {}, [], []
    last_view_time = None
    numeric_after = defaultdict(int)
    for r in events:
        e = raw.get(r["scene_seq"])
        if e is None:
            continue
        if r["operation"] == "request_view" and r["status"] == "ok":
            last_view_time = r["time"]
        args = e.get("args") or {}
        if e["tool"] == "update_reconstruction_plan":
            for item in args.get("items") or []:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                h = hypotheses.setdefault(item["id"], {
                    "hypothesis_id": item["id"], "run_id": bundle.run_id, "created": r["time"], "created_event": r["event_id"],
                    "description": item.get("label"), "status_history": [], "evidence": set(), "element_ids": set(),
                    "methods": set(), "uncertainty": None, "origin_modality": None})
                if h["origin_modality"] is None:
                    recent_visual = last_view_time is not None and r["time"] - last_view_time < 600 and \
                        not any(x["time"] > last_view_time and x["phase"] in NUMERICAL_PHASES for x in events
                                if x["time"] and x["time"] < r["time"])
                    h["origin_modality"] = "visual" if recent_visual else "numerical_or_mixed"
                h["status_history"].append(item.get("status"))
                h["evidence"].update(item.get("evidence") or [])
                h["element_ids"].update(item.get("element_ids") or [])
                if item.get("method"):
                    h["methods"].add(item["method"][:200])
                if item.get("uncertainty"):
                    h["uncertainty"] = item["uncertainty"][:500]
                h["last_update"] = r["time"]
        elif e["tool"] == "record_decision":
            result = e.get("result") or {}
            decisions.append({"decision_id": result.get("id") if isinstance(result, dict) else None, "run_id": bundle.run_id,
                              "event_id": r["event_id"], "time": r["time"], "decision": args.get("decision"),
                              "reason": args.get("reason"), "evidence": ";".join(args.get("evidence") or []),
                              "confidence": args.get("confidence"), "supersedes": args.get("supersedes"),
                              "evidence_resolvable": sum(1 for v in args.get("evidence") or [] if _resolvable(v, events))})
        elif e["tool"] == "remember":
            for kind in ("observation", "question", "uncertainty"):
                if args.get(kind):
                    observations.append({"observation_id": f"{r['event_id']}:{kind}", "run_id": bundle.run_id,
                                         "time": r["time"], "kind": kind, "text": args[kind][:1000],
                                         "event_id": r["event_id"]})
        if r["phase"] == "measurement" or r["phase"] == "tool_execution":
            observations.append({"observation_id": f"{r['event_id']}:measurement", "run_id": bundle.run_id,
                                 "time": r["time"], "kind": "measurement", "text": f"{r['operation']} -> {r['status']}",
                                 "event_id": r["event_id"]})
    rows = []
    for h in hypotheses.values():
        history = [s for s in h["status_history"] if s]
        final = PLAN_STATUS.get(history[-1], "unclassified") if history else "unclassified"
        if final == "supported" and not h["element_ids"] and not h["evidence"]:
            final = "unclassified"  # 'done' without evidence or components cannot count as supported
        rows.append({**{k: v for k, v in h.items() if k not in ("evidence", "element_ids", "methods", "status_history")},
                     "status_history": " > ".join(history), "final_status": final,
                     "revised": len(set(history)) > 1 and "improving" in history,
                     "evidence": ";".join(sorted(h["evidence"])), "element_ids": ";".join(sorted(h["element_ids"])),
                     "methods": " | ".join(sorted(h["methods"])),
                     "origin_modality_provenance": ESTIMATED,
                     "verified_numerically": bool(h["evidence"]) and final == "supported"})
    return rows, decisions, observations


def _resolvable(text, events):
    return any(text and len(text) >= 6 and (text in (r["inputs"] or "") or text in (r["outputs"] or ""))
               for r in events[:2000]) if text else False


def knowledge_classes(elements):
    """Observed / measured / derived / assumed / unknown per component (from parameter_status)."""
    rows = []
    for e in elements:
        status = e.get("parameter_status") or {}
        semantic_status = status.get("semantic")
        status = {k: v for k, v in status.items() if k not in ("semantic", "material", "class")}
        geometry_status = e.get("geometry_status") or (e.get("parameters") or {}).get("profile_status")
        values = list(status.values()) + ([geometry_status] if geometry_status else [])
        counts = Counter(values)
        rows.append({"component_id": e["id"], "name": e.get("name"), "semantic_status": semantic_status,
                     "measured": counts.get("measured", 0),
                     "derived": counts.get("derived", 0), "assumed": counts.get("assumed", 0) + counts.get("hypothesis", 0),
                     "unknown": 0 if values else 1, "geometry_status": geometry_status,
                     "parameter_status": json.dumps(status), "uncertainty": (e.get("uncertainty") or "")[:500],
                     "evidence_reference": bool((e.get("evidence") or {}).get("experiment_id") or (e.get("evidence") or {}).get("selection_id")
                                                or (e.get("evidence") or {}).get("plane_id") or (e.get("evidence") or {}).get("detection_id"))})
    return rows


# ------------------------------------------------------------------ multimodal

def modality(r):
    if r["operation"] in VISUAL:
        return "visual"
    if r["category"] == "llm_request":
        return None
    if r["phase"] in NUMERICAL_PHASES or r["phase"] == "tool_development":
        return "numerical"
    if r["phase"] == "reconstruction":
        return "reconstruction"
    if r["phase"] == "planning":
        return "reasoning"
    return None


def stage_of(events):
    """Coarse stage per event: exploration (before first geometry), construction, finalisation (after last)."""
    changes = [r["time"] for r in events if r["component_changes"]]
    first, last = (min(changes), max(changes)) if changes else (None, None)

    def stage(t):
        if first is None or t is None or t < first:
            return "exploration"
        return "construction" if t <= last else "finalisation"
    return stage


def multimodal(bundle, events):
    raw = _raw(bundle)
    stage = stage_of(events)
    views = [r for r in events if r["operation"] == "request_view" and r["raw_tool"] == "request_view"]
    ok_views = [r for r in views if r["status"] == "ok"]
    generated = len(ok_views) + sum(1 for r in events if r["raw_tool"] in VISUAL_RESULT_TOOLS and r["status"] == "ok"
                                    and "image" in (r["outputs"] or ""))
    if bundle.visual_inputs:
        submitted = sum(1 for v in bundle.visual_inputs if v.get("submitted_to_model"))
        submitted_prov = RECORDED
    else:
        # DSH/Pi attach every successful request_view image to the tool result (code path), internal loop re-sends the latest
        submitted, submitted_prov = generated, RECONSTRUCTED
    regions, cameras, sections, metadata = set(), [], 0, []
    for r in ok_views:
        e = raw.get(r["scene_seq"]) or {}
        args, result = e.get("args") or {}, e.get("result") or {}
        key = json.dumps({k: args.get(k) for k in ("region", "box", "selection_id", "element_ids")}, sort_keys=True, default=str)
        regions.add(key)
        cam = (tuple(np.round(result.get("position") or args.get("position") or [0, 0, 0], 1)),
               tuple(np.round(result.get("target") or args.get("target") or [0, 0, 0], 1)))
        cameras.append(cam)
        if args.get("section") or result.get("section"):
            sections += 1
        metadata.append(view_metadata(r, args, result, stage(r["time"])))
    viewpoint_changes = sum(1 for a, b in zip(cameras, cameras[1:]) if a != b)
    sequence = [x for x in (modality(r) for r in events if r["actor"] == "agent" and r["raw_tool"] != "agent_action") if x]
    collapsed = [m for k, m in enumerate(sequence) if k == 0 or m != sequence[k - 1]]
    transitions = Counter(zip(collapsed, collapsed[1:]))
    sections += sum(1 for r in events if r["raw_tool"] in ("section_profile", "section_series", "section_stack") and r["status"] == "ok")
    per_stage = Counter((stage(r["time"]), "visual") for r in views) + Counter(
        (stage(r["time"]), "numerical") for r in events if modality(r) == "numerical" and r["raw_tool"] != "agent_action")
    llm_images = [r for r in bundle.llm_requests if r.get("images")]
    metrics = [
        _metric("visual_requests", len(views), provenance=RECORDED, unit="count"),
        _metric("visualisations_generated", generated, provenance=RECORDED, unit="count"),
        _metric("images_submitted_to_model", submitted, provenance=submitted_prov, unit="count",
                note=None if submitted_prov == RECORDED else "inferred from harness code path; exact submission log unavailable"),
        _metric("distinct_view_regions", len(regions), provenance=RECONSTRUCTED, unit="count"),
        _metric("adaptive_viewpoint_changes", viewpoint_changes, provenance=RECONSTRUCTED, unit="count"),
        _metric("cross_sections", sections, provenance=RECONSTRUCTED, unit="count"),
        _metric("modality_transitions", sum(transitions.values()), provenance=RECONSTRUCTED, unit="count"),
        _metric("visual_to_numerical_transitions", transitions.get(("visual", "numerical"), 0), provenance=RECONSTRUCTED, unit="count"),
        _metric("numerical_to_visual_transitions", transitions.get(("numerical", "visual"), 0), provenance=RECONSTRUCTED, unit="count"),
        _metric("llm_requests_with_images", len(llm_images) if bundle.llm_requests else None,
                provenance=RECORDED if any(r.get("images") is not None for r in bundle.llm_requests) else UNAVAILABLE, unit="count"),
        _metric("visual_model_latency_ms", None, provenance=UNAVAILABLE,
                note="single multimodal model: visual interpretation time is not separable from language reasoning"),
    ]
    matrix = [{"from": a, "to": b, "count": n} for (a, b), n in sorted(transitions.items())]
    phase_rows = [{"stage": s, "modality": mo, "count": n} for (s, mo), n in sorted(per_stage.items())]
    return metrics, metadata, matrix, phase_rows


def view_category(args, result):
    mode = args.get("mode") or "scan"
    if mode in ("ifc",):
        return "ifc_rendering"
    if mode in ("overlay", "comparison"):
        return "point_cloud_ifc_overlay"
    if args.get("section"):
        normal = np.asarray(args["section"].get("normal", [0, 0, 1]), float)
        return "horizontal_slice" if abs(normal[2]) > .9 else ("vertical_slice" if abs(normal[2]) < .1 else "arbitrary_cross_section")
    if args.get("selection_id") or args.get("box") or args.get("element_ids"):
        return "local_component_view"
    position, target = result.get("position") or args.get("position"), result.get("target") or args.get("target")
    if position and target:
        d = np.asarray(target, float) - np.asarray(position, float)
        d /= max(np.linalg.norm(d), 1e-9)
        if abs(d[2]) > .95:
            return "top_view"
        if abs(d[2]) < .15:
            return "side_view"
        return "perspective_view" if (result.get("projection") or args.get("projection")) == "perspective" else "oblique_view"
    if args.get("region"):
        return "local_component_view"
    return "global_overview"


def view_metadata(r, args, result, stage):
    return {"image_id": r["event_id"], "run_id": r["run_id"], "time": r["time"], "stage": stage,
            "file": result.get("file"), "category": view_category(args, result),
            "mode": args.get("mode") or "scan", "projection": result.get("projection") or args.get("projection"),
            "camera_position": json.dumps(result.get("position") or args.get("position")),
            "camera_target": json.dumps(result.get("target") or args.get("target")),
            "up": json.dumps(result.get("up") or args.get("up")),
            "span_m": result.get("span") or args.get("span"),
            "region": json.dumps(args.get("region")), "box": json.dumps(args.get("box")) if args.get("box") else None,
            "section": json.dumps(args.get("section")) if args.get("section") else None,
            "selection_id": args.get("selection_id"), "element_ids": json.dumps(args.get("element_ids")) if args.get("element_ids") else None,
            "image_size": json.dumps(result.get("image_size") or [result.get("width"), result.get("height")]),
            "detail": result.get("model_image_detail") or args.get("image_detail"),
            "label_purpose": args.get("label"), "model_revision": r["model_revision"],
            "colour_mapping": result.get("color_source") or result.get("colors"),
            "point_size": result.get("point_size"), "points_drawn": result.get("points_drawn") or result.get("points"),
            "generator": "scanbim.views.render_view"}


# ------------------------------------------------------------------ autonomy and efficiency

def autonomy(bundle, events, catalogue, strategy_rows, hypotheses, evaluation=None):
    final_state = bundle.journal[-1].get("snapshot") if bundle.journal else {}
    agent_events = [r for r in events if r["actor"] == "agent" and r["raw_tool"] not in ("agent_action",) and r["category"] != "llm_request"]
    top = [r for r in events if r["raw_tool"] == "agent_action"]
    human = [r for r in events if r["actor"] == "human" and r["raw_tool"] not in ("import",)]
    created = [t for t in catalogue if t["created_in_run"] and t["origin"] not in ("human_provided",)]
    explicit_tools = [t for t in created if not t["ad_hoc_experiment"]]
    executed = [t for t in catalogue if t["executions"]]
    failed_tools = [t for t in catalogue if t["failures"]]
    repaired = [t for t in failed_tools if any(u["tool_id"] == t["tool_id"] and u["version_index"] > t["version_index"]
                                               and u["successes"] for u in catalogue)]
    errors = [i for i, r in enumerate(top) if (r["status"] != "ok")]
    raw_by_parent = defaultdict(list)
    for r in events:
        if r["parent_event_id"]:
            raw_by_parent[r["parent_event_id"]].append(r)

    def failed(decision):
        children = raw_by_parent.get(decision["event_id"], [])
        return any(c["status"] != "ok" for c in children if c["operation"] == decision["operation"])
    failures = [k for k, r in enumerate(top) if failed(r)]
    recovered = 0
    for k in failures:
        nxt = top[k + 1:k + 4]
        if any(not failed(n) and (n["operation"] == top[k]["operation"] or n["phase"] == top[k]["phase"]) for n in nxt):
            if not any(h["time"] and top[k]["time"] and top[k]["time"] < h["time"] < (nxt[-1]["time"] if nxt else 0) for h in human):
                recovered += 1
    revisions = sum(len(r["component_changes"]["modified"]) for r in events if r["component_changes"])
    final_elements = (final_state or {}).get("elements") or []
    knowledge = knowledge_classes(final_elements)
    completion = (bundle.run_info or {}).get("termination", {}) or {}
    claim = completion.get("completion_claim")
    if claim is None:
        finish = [bundle_raw for bundle_raw in bundle.journal if bundle_raw["tool"] == "finish" and bundle_raw.get("status") == "ok"]
        claim = (finish[-1].get("args") or {}).get("status") if finish else None
    replacements = sum(1 for s in strategy_rows if s["change"] == "strategy_replacement")
    pause = [r for r in human if r["operation"] == "agent_control"]
    duration = 0.0
    paused_at = None
    for r in pause:
        cmd = json.loads(r["inputs"]).get("command") if r["inputs"].startswith("{") else None
        if cmd == "pause":
            paused_at = r["time"]
        elif cmd in ("resume", "stop") and paused_at:
            duration += r["time"] - paused_at
            paused_at = None
    metrics = [
        _metric("agent_reported_completion", claim, provenance=RECORDED if claim else UNAVAILABLE),
        _metric("autonomous_completion", int(claim == "complete" and not human), provenance=RECONSTRUCTED,
                note="complete claimed by the agent with zero human interventions in the run"),
        _metric("human_interventions", len(human), provenance=RECORDED, unit="count"),
        _metric("human_intervention_pause_duration_s", duration, provenance=RECONSTRUCTED, unit="s"),
        _metric("agent_decisions", len(top), provenance=RECORDED, unit="count"),
        _metric("tool_generation_count", len(explicit_tools), provenance=RECONSTRUCTED, unit="count",
                note="explicit tools (create_plugin/define_tool); ad-hoc experiments counted separately"),
        _metric("ad_hoc_programs", sum(t["ad_hoc_experiment"] for t in created), provenance=RECONSTRUCTED, unit="count"),
        _rate("tool_generation_success_rate", sum(1 for t in created if t["successes"]), len(created), RECONSTRUCTED,
              "created tool versions with >=1 successful execution / created tool versions"),
        _rate("tool_execution_success_rate", sum(t["successes"] for t in catalogue), sum(t["executions"] for t in catalogue), RECORDED),
        _rate("tool_repair_rate", len(repaired), len(failed_tools), RECONSTRUCTED,
              "failed tool versions followed by a later successful version of the same tool"),
        _rate("self_recovery_rate", recovered, len(failures), RECONSTRUCTED,
              "failed agent actions followed within 3 actions by a successful action of the same operation/phase, no human event in between"),
        _metric("algorithm_replacement_count", sum(1 for t in catalogue if t["change_type"] == "algorithm_replacement"), provenance=RECONSTRUCTED, unit="count"),
        _metric("strategy_replacement_count", replacements, provenance=RECONSTRUCTED, unit="count"),
        _metric("revision_count", revisions, provenance=RECONSTRUCTED, unit="count"),
        _metric("final_component_count", len(final_elements), provenance=RECORDED, unit="count"),
        _rate("evidence_supported_component_rate", sum(k["evidence_reference"] for k in knowledge), len(knowledge), RECONSTRUCTED),
        _rate("unsupported_geometry_rate", sum(1 for k in knowledge if k["assumed"] and not k["measured"] and not k["derived"]),
              len(knowledge), RECONSTRUCTED,
              "components whose geometric parameter status is only 'assumed' (no measured/derived geometry); semantic status excluded"),
        _rate("assumed_semantics_rate", sum(1 for k in knowledge if k["semantic_status"] == "assumed"), len(knowledge), RECONSTRUCTED,
              "components whose semantic class is marked 'assumed' by the agent"),
        _rate("hypothesis_verification_rate", sum(1 for h in hypotheses if h["verified_numerically"]), len(hypotheses), ESTIMATED),
        _metric("unresolved_issue_count", len([h for h in hypotheses if h["final_status"] in ("unresolved", "proposed", "under_investigation")]),
                provenance=RECONSTRUCTED, unit="count"),
        _metric("termination_reason", completion.get("reason") or _infer_termination(bundle), provenance=RECORDED if completion.get("reason") else RECONSTRUCTED),
    ]
    successful_revisions = None
    if evaluation and evaluation.get("component_series"):
        improved = total = 0
        for cid, series in evaluation["component_series"].items():
            for a, b in zip(series, series[1:]):
                if a.get("m2c_rmse_m") is not None and b.get("m2c_rmse_m") is not None and a["signature"] != b["signature"]:
                    total += 1
                    improved += b["m2c_rmse_m"] < a["m2c_rmse_m"] - 1e-4
        successful_revisions = (improved, total)
    metrics.append(_rate("successful_revision_rate", *(successful_revisions or (None, None)), RECONSTRUCTED,
                         "revisions with lower independent component mesh-to-scan RMSE (>0.1 mm) between evaluated checkpoints"))
    return metrics, knowledge


def _infer_termination(bundle):
    from ..research.tracker import infer_reason
    end = next((e for e in reversed(bundle.journal) if e["tool"] == "agent_end"), None)
    summary = ((end or {}).get("result") or {}).get("summary") if end else None
    agent = ((bundle.journal[-1].get("snapshot") or {}).get("agent") or {}) if bundle.journal else {}
    finish = [e for e in bundle.journal if e["tool"] == "finish" and e.get("status") == "ok"]
    completion = {"status": (finish[-1].get("args") or {}).get("status")} if finish else {}
    if end is None:
        return "unknown_not_closed"
    return infer_reason(agent.get("status"), completion, summary or agent.get("message"))


def efficiency(bundle, events, final_components):
    t0 = bundle.journal[0]["time"] if bundle.journal else None
    t1 = bundle.journal[-1]["time"] if bundle.journal else None
    from .clock import ActiveClock
    # provider waits (batch quota pauses) are no work of the agent: runtime without them; the waits are reported apart
    clock = ActiveClock(bundle.journal)
    wall = clock.duration if t0 and t1 else None
    by_id = {r["event_id"]: r for r in events}
    top_tools = [r for r in events if r["parent_event_id"] and by_id.get(r["parent_event_id"], {}).get("raw_tool") == "agent_action"]
    tool_ms = sum(r["duration_ms"] or 0 for r in top_tools)
    phase_ms = defaultdict(float)
    for r in top_tools:
        phase_ms[r["phase"]] += r["duration_ms"] or 0
    llm = bundle.llm_requests
    cache_write = sum(r["cache_write_tokens"] for r in llm if r.get("cache_write_tokens") is not None) if any(
        r.get("cache_write_tokens") is not None for r in llm) else None
    have_tokens = any(r.get("input_tokens") is not None for r in llm)
    legacy = [e for e in bundle.journal if e["tool"] == "model_usage"]
    if not have_tokens and legacy:
        tokens_in = sum((e.get("result") or {}).get("input_tokens", 0) for e in legacy)
        tokens_out = sum((e.get("result") or {}).get("output_tokens", 0) for e in legacy)
        cached = sum((e.get("result") or {}).get("cached_input_tokens", 0) or 0 for e in legacy)
        token_prov = RECORDED
    elif have_tokens:
        tokens_in = sum(r.get("input_tokens") or 0 for r in llm)
        tokens_out = sum(r.get("output_tokens") or 0 for r in llm)
        cached = sum(r.get("cached_input_tokens") or 0 for r in llm)
        token_prov = RECORDED
    else:
        tokens_in = tokens_out = cached = None
        token_prov = UNAVAILABLE
    total_tokens = (tokens_in + tokens_out + cached + (cache_write or 0)) if tokens_in is not None else None
    aggregated_usage = any(r.get("scope") == "cli_turn" for r in llm)
    request_count = None if aggregated_usage else len(llm or legacy) or None
    cost = sum(r["cost"] for r in llm if r.get("cost") is not None) if any(r.get("cost") is not None for r in llm) else None
    latency = sum(r["latency_ms"] for r in llm if r.get("latency_ms") is not None) if any(r.get("latency_ms") is not None for r in llm) else None
    raw = _raw(bundle)
    sandbox = sum(float((raw.get(r["scene_seq"], {}).get("result") or {}).get("duration_s") or 0)
                  for r in events if r["raw_tool"] in ("run_experiment", "run_plugin", "call_custom_tool")
                  and isinstance(raw.get(r["scene_seq"], {}).get("result"), dict))
    n = len(final_components) or None
    metrics = [
        _metric("wall_clock_runtime_s", wall, provenance=RECORDED, unit="s",
                note="run start to end without provider waits (batch quota pauses)"),
        _metric("provider_wait_s", clock.waited_total, provenance=RECORDED, unit="s",
                note="batch quota pauses inside the run (batch_waiting ... batch_resuming); excluded from the runtime"),
        _metric("tool_execution_time_s", tool_ms / 1000, provenance=RECORDED, unit="s",
                note="sum of top-level tool durations (synchronous, non-overlapping)"),
        _metric("sandbox_container_time_s", sandbox or None, provenance=RECONSTRUCTED, unit="s"),
        _metric("llm_latency_total_s", latency / 1000 if latency is not None else None,
                provenance=RECORDED if latency is not None else UNAVAILABLE, unit="s"),
        _metric("other_time_s", (wall - tool_ms / 1000 - latency / 1000) if wall and latency is not None else
                ((wall - tool_ms / 1000) if wall else None), provenance=RECONSTRUCTED, unit="s",
                note="wall-clock minus tool time (minus LLM latency when recorded): model reasoning, transport, idle/pause"),
        _metric("llm_requests", request_count,
                provenance=RECORDED if request_count is not None else UNAVAILABLE, unit="count"),
        _metric("input_tokens_uncached", tokens_in, provenance=token_prov, unit="tokens"),
        _metric("cached_input_tokens", cached, provenance=token_prov, unit="tokens"),
        _metric("cache_write_tokens", cache_write, provenance=RECORDED if cache_write is not None else UNAVAILABLE, unit="tokens"),
        _metric("output_tokens", tokens_out, provenance=token_prov, unit="tokens"),
        _metric("reasoning_tokens", sum(r["reasoning_tokens"] for r in llm if r.get("reasoning_tokens") is not None)
                if any(r.get("reasoning_tokens") is not None for r in llm) else None,
                provenance=RECORDED, unit="tokens", note="included in output tokens where reported; never added twice"),
        _metric("total_tokens", total_tokens, provenance=token_prov, unit="tokens"),
        _metric("api_cost", cost, provenance=RECORDED if cost is not None else UNAVAILABLE, unit="currency"),
        _metric("tool_invocations", len(top_tools), provenance=RECORDED, unit="count"),
        _metric("tokens_per_component", (total_tokens / n) if total_tokens is not None and n else None, provenance=token_prov, unit="tokens"),
        _metric("cost_per_component", (cost / n) if cost is not None and n else None, provenance=RECORDED, unit="currency"),
        _metric("runtime_per_component_s", (wall / n) if wall and n else None, provenance=RECORDED, unit="s"),
    ]
    phase_rows = [{"phase": p, "tool_time_s": ms / 1000} for p, ms in sorted(phase_ms.items())]
    return metrics, phase_rows
