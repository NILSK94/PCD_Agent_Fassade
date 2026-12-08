"""IFC snapshots and per-component geometric/semantic records."""
from __future__ import annotations

import copy
import gzip
import json

import numpy as np

EVIDENCE_KEYS = ("experiment_id", "selection_id", "plane_id", "anchor_id", "detection_id", "method", "source_hash")


def obb(vertices):
    """Principal-axis box of a vertex set: extents (descending), axes, centre."""
    v = np.asarray(vertices, float)
    if len(v) < 3:
        return None
    centre = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - centre, full_matrices=False)
    local = (v - centre) @ vt.T
    low, high = local.min(axis=0), local.max(axis=0)
    extents = high - low
    order = np.argsort(-extents)
    axes = vt[order]
    for i in range(3):  # deterministic sign
        k = int(np.argmax(np.abs(axes[i])))
        if axes[i][k] < 0:
            axes[i] = -axes[i]
    return {"extents_m": extents[order].tolist(), "axes": axes.tolist(),
            "centre": (centre + ((low + high) / 2) @ vt).tolist()}


def component_records(state, report, revisions=None):
    records = []
    shapes = report.get("elements", {})
    for element in state.get("elements", []):
        key = element["id"]
        shape = shapes.get(key, {})
        vertices = shape.get("vertices")
        box = obb(vertices) if vertices else None
        bbox = None
        if vertices:
            v = np.asarray(vertices, float)
            bbox = {"min": v.min(axis=0).tolist(), "max": v.max(axis=0).tolist()}
        meta = element.get("ifc", {}) or {}
        evidence = element.get("evidence", {}) or {}
        params = element.get("parameters", {}) or {}
        records.append({
            "component_id": key, "global_id": shape.get("global_id"), "name": element.get("name"),
            "semantic": element.get("semantic"), "kind": element.get("kind"),
            "ifc_class": shape.get("class"), "predefined_type": shape.get("predefined_type"),
            "representation": shape.get("representation"), "closed_solid": shape.get("closed"),
            "net_volume_m3": shape.get("net_volume_m3"),
            "triangles": len(shape.get("faces") or []) if shape else None,
            "bbox": bbox, "obb": box,
            "position": box["centre"] if box else None,
            "dimensions_m": box["extents_m"] if box else None,
            "orientation_main_axis": box["axes"][0] if box else None,
            "profile": {k: params.get(k) for k in ("profile", "profile_name", "profile_status", "length_m", "axis",
                                                    "origin") if k in params} or None,
            "relationships": {"cuts": element.get("cuts", []), "contacts": element.get("contacts", []),
                              "fills": meta.get("fills"), "part": meta.get("part"), "level": meta.get("level"),
                              "bounds": meta.get("bounds"), "anchor": evidence.get("anchor_id")},
            "parameter_status": element.get("parameter_status"), "geometry_status": element.get("geometry_status"),
            "uncertainty": element.get("uncertainty"),
            "evidence": {k: evidence.get(k) for k in EVIDENCE_KEYS if evidence.get(k) is not None},
            "material": meta.get("material"), "locked": element.get("locked"),
            "revision_count": (revisions or {}).get(key, 0),
        })
    return records


def build_snapshot_ifc(state):
    from ..ifc_export import inspect_ifc
    return inspect_ifc(copy.deepcopy(state), meshes=True)


def write_snapshot(scene, folder, number, *, reason, write_ifc=True, write_state=True, revisions=None):
    state = {key: copy.deepcopy(scene.state.get(key)) for key in ("id", "name", "source_hash", "elements", "ifc")}
    row = {"snapshot": number, "reason": reason, "model_revision": scene.state.get("model_revision"),
           "component_count": len(state["elements"] or []), "ifc_file": None, "state_file": None,
           "components_file": None, "issues": None, "error": None}
    stem = f"{number:05d}-r{scene.state.get('model_revision', 0)}"
    if write_state:
        path = folder / f"{stem}.state.json.gz"
        path.write_bytes(gzip.compress(json.dumps({"elements": state["elements"], "ifc": state["ifc"]},
                                                  allow_nan=False, default=float).encode()))
        row["state_file"] = path.name
    if not state["elements"] or not write_ifc:
        return row  # IFC and component records are regenerated offline from the state file
    try:
        model, report = build_snapshot_ifc(state)
        if write_ifc:
            path = folder / f"{stem}.ifc"
            model.write(str(path))
            row["ifc_file"] = path.name
        records = component_records(state, report, revisions)
        (folder / f"{stem}.components.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        row["components_file"] = f"{stem}.components.json"
        row["issues"] = report.get("issues")
        row["schema"] = report.get("schema")
    except Exception as error:  # a broken model state is a finding, not a tracker crash
        row["error"] = f"{type(error).__name__}: {error}"
    return row
