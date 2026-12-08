"""Normalised scientific event representation and component provenance.

Raw journal events are never altered; this module derives one row per event with
explicit references (components, measurements, tools, files, hypotheses) and marks
whether causal links were recorded at run time or reconstructed from event order.
"""
from __future__ import annotations

import hashlib
import json
import uuid

import numpy as np

from ..research import taxonomy
from . import RECONSTRUCTED, RECORDED

MEASUREMENT_KEYS = ("selection_id", "experiment_id", "plane_id", "detection_id", "baseline_id", "baseline_experiment_id",
                    "result_id", "measurement_selection_id")
SECRET_MARKERS = ("api_key", "apikey", "authorization", "password", "secret", "token=")


def global_id(scene_id, component_id):
    import ifcopenshell.guid
    uid = uuid.uuid5(uuid.NAMESPACE_URL, f"scanbim:{scene_id}:element:{component_id}")
    return ifcopenshell.guid.compress(uid.hex)


def redact(value):
    """Remove credential-like fields from exported copies (raw files stay untouched)."""
    if isinstance(value, dict):
        return {k: ("[redacted]" if any(m in k.lower() for m in ("api_key", "apikey", "authorization", "password", "secret"))
                    else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str) and value.startswith(("sk-", "Bearer ")) and len(value) > 20:
        return "[redacted]"
    return value


def _sig(element):
    return hashlib.sha256(json.dumps(element, sort_keys=True, default=str).encode()).hexdigest()


def _refs(args, result):
    refs = {"measurements": [], "tools": [], "files": [], "hypotheses": [], "observations": []}
    for source in (args or {}, result if isinstance(result, dict) else {}):
        for key in MEASUREMENT_KEYS:
            value = source.get(key)
            if isinstance(value, str):
                refs["measurements"].append(f"{key}:{value}")
        for key in ("section_selection_ids",):
            for value in source.get(key) or []:
                refs["measurements"].append(f"selection_id:{value}")
    if isinstance(result, dict):
        plugin = result.get("plugin")
        if isinstance(plugin, dict) and plugin.get("id"):
            refs["tools"].append(f"{plugin['id']}@{plugin.get('version')}")
        if result.get("id") and result.get("code_sha256"):
            refs["tools"].append(f"{result['id']}@{result.get('version')}")
        if isinstance(result.get("file"), str):
            refs["files"].append(result["file"])
        image = result.get("image")
        if isinstance(image, dict) and isinstance(image.get("file"), str):
            refs["files"].append(image["file"])
        if result.get("id") and "duration_s" in result and "data_info" in result:
            refs["files"].append(f"experiment-{result['id']}/")
            refs["measurements"].append(f"experiment_id:{result['id']}")
    if (args or {}).get("plugin_id"):
        refs["tools"].append(f"{args['plugin_id']}@{args.get('version')}")
    if (args or {}).get("tool_id"):
        refs["tools"].append(f"custom:{args['tool_id']}")
    for item in (args or {}).get("items") or []:
        if isinstance(item, dict) and item.get("id"):
            refs["hypotheses"].append(item["id"])
    for key in ("evidence",):
        for value in (args or {}).get(key) or []:
            if isinstance(value, str):
                refs["observations"].append(value[:200])
    return {k: sorted(set(v)) for k, v in refs.items()}


def _summary(value, limit=600):
    text = json.dumps(redact(value), ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + f"... [{len(text)} chars]"


def normalized_events(bundle):
    """One row per raw journal event (plus LLM requests for tracked runs), chronological."""
    journal = bundle.journal
    research = {e.get("scene_seq"): e for e in bundle.research_events if e.get("scene_seq") is not None}
    rows = []
    # reconstructed parent links: an agent decision owns the following events until the next decision;
    # within that window nested calls are journaled before the top-level call that contains them.
    parents, window = {}, []

    def close(window):
        if not window:
            return
        decision = window[0] if journal[window[0]]["tool"] == "agent_action" else None
        operation = (journal[decision].get("args") or {}).get("tool") if decision is not None else None
        top = None
        for i in reversed(window[1:] if decision is not None else window):
            if journal[i]["tool"] == operation:
                top = i
                break
        for i in window:
            if i == decision:
                continue
            if top is not None and i != top:
                parents[i] = top
            elif decision is not None:
                parents[i] = decision

    for i, event in enumerate(journal):
        if event.get("tool") == "agent_action":
            close(window)
            window = [i]
        elif event.get("tool") in ("agent_start", "agent_end", "user_guidance", "agent_control", "reset"):
            close(window)
            window = []
        else:
            window.append(i)
    close(window)

    previous = {}
    first_snapshot = (journal[0].get("snapshot") or {}).get("elements") if journal else None
    for e in first_snapshot or []:
        previous[e["id"]] = _sig(e)
    last_revision = (journal[0].get("snapshot") or {}).get("model_revision") if journal else None
    for i, event in enumerate(journal):
        seq = event.get("seq")
        rec = research.get(seq)
        snapshot = event.get("snapshot") or {}
        revision = snapshot.get("model_revision")
        changes = None
        if revision != last_revision and snapshot.get("elements") is not None:
            current = {e["id"]: _sig(e) for e in snapshot["elements"]}
            changes = {"added": [k for k in current if k not in previous],
                       "modified": [k for k in current if k in previous and current[k] != previous[k]],
                       "deleted": [k for k in previous if k not in current]}
            previous, last_revision = current, revision
        args, result = event.get("args") or {}, event.get("result")
        tool = event.get("tool")
        operation = args.get("tool") if tool == "agent_action" else tool
        status = event.get("status", "ok")
        if isinstance(result, dict) and result.get("ok") is False and status == "ok":
            status = "failed_result"
        components = set()
        for source in (args, result if isinstance(result, dict) else {}):
            for key in ("element_id", "target_id", "anchor_id"):
                if isinstance(source.get(key), str):
                    components.add(source[key])
            for key in ("element_ids", "replaced_ids", "replaces"):
                components.update(v for v in source.get(key) or [] if isinstance(v, str))
        if changes:
            components.update(changes["added"] + changes["modified"] + changes["deleted"])
        refs = _refs(args, result)
        event_id = rec["event_id"] if rec else f"{bundle.run_id}:{seq}"
        if rec:
            parent_id, parent_source = rec.get("parent_event_id"), RECORDED
        else:
            parent_index = parents.get(i)
            parent_id = f"{bundle.run_id}:{journal[parent_index]['seq']}" if parent_index is not None else None
            parent_source = RECONSTRUCTED if parent_id else None
        geometry_changed = bool(changes and any(changes.values()))
        category = taxonomy.action_type(tool, event.get("actor"), "error" if status != "ok" else "ok",
                                        geometry_changed, bool(changes and changes["modified"]))
        rows.append({
            "event_id": event_id, "parent_event_id": parent_id, "parent_link": parent_source,
            "run_id": bundle.run_id, "scene_id": bundle.scene_id, "scene_seq": seq, "time": event.get("time"),
            "elapsed_s": (event.get("time") or 0) - (journal[0].get("time") or 0) if journal else None,
            "actor": event.get("actor"), "phase": taxonomy.phase(operation if tool == "agent_action" else tool),
            "category": category, "operation": operation, "raw_tool": tool, "status": status,
            "error": (result or {}).get("error") if isinstance(result, dict) else None,
            "duration_ms": event.get("duration_ms"), "model_revision": revision,
            "step": (snapshot.get("agent") or {}).get("step"),
            "rationale": args.get("rationale") if tool == "agent_action" else None,
            "components": sorted(components),
            "global_ids": [global_id(bundle.scene_id, c) for c in sorted(components)],
            "component_changes": changes if geometry_changed else None,
            "ref_measurements": refs["measurements"], "ref_tools": refs["tools"], "ref_files": refs["files"],
            "ref_hypotheses": refs["hypotheses"], "ref_observations": refs["observations"],
            "llm_request_id": rec.get("llm_request_id") if rec else None,
            "llm_link": rec.get("llm_link") if rec else None,
            "inputs": _summary(args), "outputs": _summary(result),
        })
    for r in bundle.llm_requests:
        rows.append({"event_id": r.get("request_id"), "parent_event_id": None, "parent_link": None,
                     "run_id": bundle.run_id, "scene_id": bundle.scene_id, "scene_seq": None, "time": r.get("time"),
                     "elapsed_s": (r.get("time") or 0) - (journal[0].get("time") or 0) if journal else None,
                     "actor": "agent", "phase": "llm", "category": "llm_request", "operation": "llm_request",
                     "raw_tool": "llm_request", "status": r.get("status") or "ok", "error": None,
                     "duration_ms": r.get("latency_ms"), "model_revision": None, "step": r.get("step"),
                     "rationale": None, "components": [], "global_ids": [], "component_changes": None,
                     "ref_measurements": [], "ref_tools": [], "ref_files": [], "ref_hypotheses": [],
                     "ref_observations": [], "llm_request_id": r.get("request_id"), "llm_link": "self",
                     "inputs": _summary({k: r.get(k) for k in ("provider", "model", "images", "input_modalities")}),
                     "outputs": _summary({k: r.get(k) for k in ("input_tokens", "cached_input_tokens", "output_tokens",
                                                                 "reasoning_tokens", "cost")})})
    rows.sort(key=lambda r: (r["time"] or 0, r["scene_seq"] or 0))
    for n, r in enumerate(rows, 1):
        r["seq"] = n
    return rows


def element_summary(element):
    """Geometry/parameter summary of a raw element dict (planar or mesh)."""
    if not element:
        return None
    out = {"name": element.get("name"), "kind": element.get("kind"), "semantic": element.get("semantic"),
           "ifc_class": (element.get("ifc") or {}).get("class")}
    if element.get("vertices"):
        v = np.asarray(element["vertices"], float)
        out.update(vertices=len(v), faces=len(element.get("faces") or []),
                   bbox_min=v.min(axis=0).round(4).tolist(), bbox_max=v.max(axis=0).round(4).tolist())
    for key in ("origin", "width", "height", "thickness", "normal"):
        if key in element:
            value = element[key]
            out[key] = np.round(value, 4).tolist() if isinstance(value, list) else value
    params = element.get("parameters") or {}
    for key in ("length_m", "profile_name", "profile_status", "axis"):
        if key in params:
            out[key] = params[key]
    return out


def component_history(bundle, events):
    """One row per component change (created/modified/deleted) with provenance references."""
    by_seq = {e.get("seq"): e for e in bundle.journal}
    by_id = {r["event_id"]: r for r in events}
    elements_before = {e["id"]: e for e in ((bundle.journal[0].get("snapshot") or {}).get("elements") or [])} if bundle.journal else {}
    last_view, plan = None, {}
    rows = []
    for r in events:
        raw = by_seq.get(r["scene_seq"]) if r["scene_seq"] is not None else None
        if raw is None:
            continue
        if r["operation"] == "request_view" and r["status"] == "ok":
            last_view = (r["ref_files"] or [None])[0]
        if r["raw_tool"] == "update_reconstruction_plan":
            for item in (raw.get("args") or {}).get("items") or []:
                if isinstance(item, dict) and item.get("id"):
                    plan[item["id"]] = item
        snapshot = (raw.get("snapshot") or {}).get("elements")
        if not r["component_changes"] or snapshot is None:
            continue
        current = {e["id"]: e for e in snapshot}
        decision = by_id.get(r["parent_event_id"])
        while decision and decision["raw_tool"] != "agent_action" and decision.get("parent_event_id"):
            decision = by_id.get(decision["parent_event_id"])
        for change, ids in r["component_changes"].items():
            for cid in ids:
                before, after = elements_before.get(cid), current.get(cid)
                evidence = (after or before or {}).get("evidence") or {}
                rows.append({
                    "operation_id": r["event_id"], "run_id": bundle.run_id, "time": r["time"], "scene_seq": r["scene_seq"],
                    "component_id": cid, "global_id": global_id(bundle.scene_id, cid),
                    "change": {"added": "created", "modified": "modified", "deleted": "deleted"}[change],
                    "operation": r["operation"], "decision_event_id": decision["event_id"] if decision else None,
                    "reason": decision["rationale"] if decision else None,
                    "tools": ";".join(r["ref_tools"]), "measurements": ";".join(r["ref_measurements"]),
                    "source_experiment": evidence.get("experiment_id"), "source_selection": evidence.get("selection_id"),
                    "latest_visualisation_before": last_view,
                    "hypotheses": ";".join(k for k, item in plan.items() if cid in (item.get("element_ids") or [])),
                    "previous": json.dumps(element_summary(before), default=str),
                    "new": json.dumps(element_summary(after), default=str),
                    "model_revision": r["model_revision"],
                })
        elements_before = current
    return rows
