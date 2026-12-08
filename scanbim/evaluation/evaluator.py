"""Independent evaluation of one IFC model against the observed scan and optional ground truth.

Metric families (each row in geometry_metrics.csv carries its `reference`):
  scan        observed point cloud only (always available)
  gt_model    ground-truth IFC (synthetic data / annotated reference)
  gt_labels   synthetic point-level semantic/instance labels
  visibility  ground-truth surfaces split by scan visibility (observed vs unobserved)
"""
from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from . import EVALUATOR_VERSION
from . import metrics as m
from .io import dumps, file_sha256, load_ifc_components, load_labels, load_points, validate_schema, write_ply

DEFAULTS = {
    "seed": 0,
    "scan_max_points": 100_000,
    "visibility_scan_max_points": 200_000,
    "surface_spacing_m": 0.02,
    "max_surface_samples": 150_000,
    "thresholds_m": [0.005, 0.01, 0.02, 0.05, 0.1],
    "match_threshold": 0.5,          # IoU (closed solids) or surface F1 (otherwise) needed for a match
    "match_threshold_levels": [0.25, 0.5, 0.75],
    "match_surface_tol_m": 0.05,
    "voxel_m": 0.05,
    "max_voxels": 4_000_000,
    "observed_radius_m": 0.05,       # GT surface sample counts as observed if a scan point is this close
    "contact_tol_m": 0.02,
    "fragment_share": 0.25,         # share of a component covered by another one to count as fragment/merge
    "span_classes": ["IfcSlab", "IfcBeam", "IfcBridgePart", "IfcMember"],
    "exclude_classes": [],
    "class_map": {},                 # {"IfcBuildingElementProxy:GIRDER": "IfcBeam"} applied to both models
    "use_predefined_type": False,    # semantic label = class or class:predefined_type
    "region": None,                  # {min,max}: evaluate only inside (partial ground truth)
    "information_requirements": [],  # [{applies_to, attributes, properties:[[pset,prop]], predefined_type}]
    "raw_csv_rows": 5000,
}
SYMMETRIC = {"adjacent", "connects"}


def _w(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or sorted({k for r in rows for k in r}) or ["empty"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _label(c, config):
    raw = c["ifc_class"] + (f":{c['predefined_type']}" if c.get("predefined_type") else "")
    mapped = config["class_map"].get(raw) or config["class_map"].get(c["ifc_class"])
    if mapped:
        return mapped
    return raw if config["use_predefined_type"] else c["ifc_class"]


def _in_region(c, region):
    if not region:
        return True
    centre = c["vertices"].mean(axis=0)
    return bool(np.all(centre >= region["min"]) and np.all(centre <= region["max"]))


def _geometry_sha(c):
    import hashlib
    return hashlib.sha256(np.round(c["vertices"], 5).tobytes() + np.asarray(c["faces"], np.int64).tobytes()).hexdigest()[:16]


def _prepare(components, config, seed_offset):
    for c in components:
        # seed by GlobalId (not list position): an unchanged component gets identical samples in every checkpoint
        import hashlib
        seed = config["seed"] + seed_offset + int(hashlib.sha256(c["guid"].encode()).hexdigest()[:8], 16)
        pts, normals, area = m.sample_surface(c["vertices"], c["faces"], config["surface_spacing_m"],
                                              config["max_surface_samples"], seed=seed)
        c["geometry_sha"] = _geometry_sha(c)
        c.update(samples=pts, normals=normals, area_m2=area, closed=m.is_closed(c["faces"]),
                 bbox_min=c["vertices"].min(axis=0), bbox_max=c["vertices"].max(axis=0),
                 box=m.obb(pts if len(pts) >= 4 else c["vertices"]), label=_label(c, config))
        c["volume_m3"] = m.mesh_volume(c["vertices"], c["faces"]) if c["closed"] else None
    return components


def _union(components):
    if not components:
        return np.empty((0, 3)), np.empty((0, 3), int), np.empty(0, int)
    vs, fs, owner, offset = [], [], [], 0
    for i, c in enumerate(components):
        vs.append(c["vertices"])
        fs.append(c["faces"] + offset)
        owner.append(np.full(len(c["faces"]), i))
        offset += len(c["vertices"])
    return np.vstack(vs), np.vstack(fs), np.concatenate(owner)


def _samples(components):
    if not components:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, int)
    return (np.vstack([c["samples"] for c in components]), np.vstack([c["normals"] for c in components]),
            np.concatenate([np.full(len(c["samples"]), i) for i, c in enumerate(components)]))


def _metric_rows(scope, reference, basis, values, extra=None):
    rows = []
    for key, value in values.items():
        unit = "m" if key.endswith("_m") else ("%" if key.endswith("_pct") else ("count" if key == "n" else "ratio"))
        rows.append({"scope": scope, "reference": reference, "metric": key, "value": value, "unit": unit,
                     "basis": basis, **(extra or {})})
    return rows


def _nearest_component(points, components, vertices, faces, owner, reach):
    """Index of the closest component per point (exact distance near components, centroid fallback far away)."""
    best = np.full(len(points), np.inf)
    index = owner[cKDTree(vertices[faces].mean(axis=1)).query(points, workers=-1)[1]]
    for i, c in enumerate(components):
        near = np.all((points >= c["bbox_min"] - reach) & (points <= c["bbox_max"] + reach), axis=1)
        if not near.any():
            continue
        d = m.point_to_mesh(points[near], c["vertices"], c["faces"])
        rows = np.flatnonzero(near)
        better = d < best[rows]
        best[rows[better]] = d[better]
        index[rows[better]] = i
    return index


# ------------------------------------------------------------------ matching

def match_components(pred, gt, config, grid):
    tol = config["match_surface_tol_m"]
    trees = {id(c): cKDTree(c["samples"]) for c in pred + gt if len(c["samples"])}
    voxels = {}

    def vox(c):
        if id(c) not in voxels:
            voxels[id(c)] = grid.solid(c["vertices"], c["faces"], config["max_voxels"]) if c["closed"] else None
        return voxels[id(c)]

    candidates = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if np.any(p["bbox_min"] > g["bbox_max"] + tol) or np.any(g["bbox_min"] > p["bbox_max"] + tol):
                continue
            if not len(p["samples"]) or not len(g["samples"]):
                continue
            precision = float(np.mean(trees[id(g)].query(p["samples"], workers=-1)[0] <= tol))
            recall = float(np.mean(trees[id(p)].query(g["samples"], workers=-1)[0] <= tol))
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            v_iou = m.iou(vox(p), vox(g)) if p["closed"] and g["closed"] else None
            score, basis = (v_iou, "volumetric_iou") if v_iou is not None else (f1, "surface_f1")
            candidates.append({"pred_index": i, "gt_index": j, "pred_guid": p["guid"], "gt_guid": g["guid"],
                               "pred_class": p["label"], "gt_class": g["label"], "volumetric_iou": v_iou,
                               "surface_precision": precision, "surface_recall": recall, "surface_f1": f1,
                               "score": score, "score_basis": basis})
    matrix = np.zeros((len(pred), len(gt)))
    for c in candidates:
        matrix[c["pred_index"], c["gt_index"]] = c["score"]
    pairs = []
    if len(pred) and len(gt):
        rows, cols = linear_sum_assignment(-matrix)
        assigned = {(r, c) for r, c in zip(rows, cols) if matrix[r, c] > 0}
    else:
        assigned = set()
    for c in candidates:
        c["assigned"] = (c["pred_index"], c["gt_index"]) in assigned
        c["matched"] = c["assigned"] and c["score"] >= config["match_threshold"]
        c["decision"] = ("match" if c["matched"] else "assigned_below_threshold" if c["assigned"] else "not_assigned")
        if c["matched"]:
            pairs.append(c)
    return pairs, candidates, vox


def _overlap_share(a, b, vox, tol):
    """Share of component a covered by component b: voxel volume for closed solids, else surface samples."""
    va, vb = (vox(a), vox(b)) if a["closed"] and b["closed"] else (None, None)
    if va is not None and vb is not None and len(va):
        return len(np.intersect1d(va, vb, assume_unique=True)) / len(va), "volume"
    if not len(a["samples"]) or not len(b["samples"]):
        return 0.0, "surface"
    return float(np.mean(cKDTree(b["samples"]).query(a["samples"], workers=-1)[0] <= tol)), "surface"


def _fragmentation(pred, gt, config, vox):
    """GT components covered by >1 prediction (fragmented) and predictions covering >1 GT component (merged)."""
    tol, share = config["match_surface_tol_m"], config["fragment_share"]
    fragmented, merged = [], []
    for g in gt:
        hits = [p["guid"] for p in pred if not (np.any(p["bbox_min"] > g["bbox_max"] + tol) or np.any(g["bbox_min"] > p["bbox_max"] + tol))
                and _overlap_share(g, p, vox, tol)[0] >= share]
        if len(hits) > 1:
            fragmented.append({"gt_guid": g["guid"], "pred_guids": hits})
    for p in pred:
        hits = [g["guid"] for g in gt if not (np.any(p["bbox_min"] > g["bbox_max"] + tol) or np.any(g["bbox_min"] > p["bbox_max"] + tol))
                and _overlap_share(p, g, vox, tol)[0] >= share]
        if len(hits) > 1:
            merged.append({"pred_guid": p["guid"], "gt_guids": hits})
    return fragmented, merged


def _profile(p, g):
    """Cross-section at the GT centre, perpendicular to the GT main axis."""
    box = g["box"]
    if box is None:
        return {}
    try:
        normal, u_axis, origin = box["axes"][0], box["axes"][1], box["centre"]
        a = m.section_polygons(p["vertices"], p["faces"], origin, normal, u_axis)
        b = m.section_polygons(g["vertices"], g["faces"], origin, normal, u_axis)
    except Exception as error:
        return {"profile_error": str(error)}
    if a is None or b is None:
        return {"profile_iou": None, "profile_note": "no section" + (" (prediction)" if a is None else " (ground truth)")}
    union = a.union(b).area
    return {"profile_iou": float(a.intersection(b).area / union) if union else None,
            "profile_area_error_m2": float(a.area - b.area), "profile_hausdorff_m": float(a.hausdorff_distance(b))}


def pair_metrics(p, g, vox, config):
    out = {}
    pb, gb = p["box"], g["box"]
    out["position_error_m"] = float(np.linalg.norm(p["samples"].mean(axis=0) - g["samples"].mean(axis=0)))
    if pb is not None and gb is not None:
        out["orientation_error_deg"] = m.axis_angle_deg(pb["axes"][0], gb["axes"][0])
        out["secondary_axis_error_deg"] = m.axis_angle_deg(pb["axes"][2], gb["axes"][2])
        for k, name in enumerate(("length", "width", "height")):
            out[f"{name}_error_m"] = float(pb["extents"][k] - gb["extents"][k])
            out[f"{name}_gt_m"] = float(gb["extents"][k])
        if any(g["ifc_class"].startswith(c) for c in config["span_classes"]):
            out["span_length_error_m"] = out["length_error_m"]
        out["cross_section_width_error_m"] = out["width_error_m"]
        out["cross_section_height_error_m"] = out["height_error_m"]
    distance, index = m.nearest(p["samples"], g["samples"])
    acc = m.stats(distance)
    comp = m.stats(m.nearest(g["samples"], p["samples"])[0])
    out.update({f"accuracy_{k}": v for k, v in acc.items() if k != "n"})
    out.update({f"completeness_{k}": v for k, v in comp.items() if k != "n"})
    if len(index) and index.min() >= 0:
        cos = np.abs(np.einsum("ij,ij->i", p["normals"], g["normals"][index]))
        out["normal_deviation_median_deg"] = float(np.degrees(np.arccos(np.clip(np.median(cos), 0, 1))))
    if p["volume_m3"] is not None and g["volume_m3"] is not None:
        out["volume_error_m3"] = p["volume_m3"] - g["volume_m3"]
    out.update(_profile(p, g))
    return out


# ------------------------------------------------------------------ relationships

def derived_relations(components, tol):
    """Geometrically derived relations (identical rule on both models)."""
    rels = []
    for i, a in enumerate(components):
        for b in components[i + 1:]:
            if np.any(a["bbox_min"] > b["bbox_max"] + tol) or np.any(b["bbox_min"] > a["bbox_max"] + tol):
                continue
            if not len(a["samples"]) or not len(b["samples"]):
                continue
            d = cKDTree(b["samples"]).query(a["samples"], workers=-1)[0].min()
            if d > tol + 0.75 * DEFAULTS["surface_spacing_m"]:
                continue
            rels.append((a["guid"], "adjacent", b["guid"], "geometric"))
            plan = not (np.any(a["bbox_min"][:2] > b["bbox_max"][:2]) or np.any(b["bbox_min"][:2] > a["bbox_max"][:2]))
            za, zb = a["samples"][:, 2].mean(), b["samples"][:, 2].mean()
            if plan and abs(za - zb) > tol:
                upper, lower = (a, b) if za > zb else (b, a)
                if upper["bbox_min"][2] >= lower["bbox_max"][2] - 2 * tol:
                    rels.append((upper["guid"], "above", lower["guid"], "geometric"))
                    rels.append((lower["guid"], "supports", upper["guid"], "geometric_proxy"))
    return rels


def relation_scores(pred_rels, ref_rels, mapping):
    def key(a, r, b):
        return (r, *sorted((a, b))) if r in SYMMETRIC else (r, a, b)
    ref = {key(a, r, b) for a, r, b, *_ in ref_rels}
    mapped = {key(mapping[a], r, mapping[b]) for a, r, b, *_ in pred_rels if a in mapping and b in mapping}
    unmapped = sum(1 for a, r, b, *_ in pred_rels if a not in mapping or b not in mapping)
    rows = []
    for rel in sorted({k[0] for k in ref}):
        tp = len({k for k in mapped if k[0] == rel} & {k for k in ref if k[0] == rel})
        pred_n = len({k for k in mapped if k[0] == rel}) + sum(1 for a, r, b, *_ in pred_rels
                                                              if r == rel and (a not in mapping or b not in mapping))
        ref_n = len({k for k in ref if k[0] == rel})
        precision = tp / pred_n if pred_n else None
        recall = tp / ref_n if ref_n else None
        f1 = 2 * tp / (pred_n + ref_n) if pred_n + ref_n else None
        rows.append({"relation": rel, "tp": tp, "predicted": pred_n, "reference": ref_n,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows, unmapped


def _read_ref_relations(path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return [(r["subject_guid"], r["relation"], r["object_guid"], r.get("source", "annotation"))
                for r in csv.DictReader(f)]


# ------------------------------------------------------------------ semantics

def semantic_scores(pred, gt, pairs):
    matched_pred = {c["pred_index"]: c for c in pairs}
    matched_gt = {c["gt_index"]: c for c in pairs}
    confusion = {}
    for c in pairs:
        confusion[(c["gt_class"], c["pred_class"])] = confusion.get((c["gt_class"], c["pred_class"]), 0) + 1
    for j, g in enumerate(gt):
        if j not in matched_gt:
            confusion[(g["label"], "<missing>")] = confusion.get((g["label"], "<missing>"), 0) + 1
    for i, p in enumerate(pred):
        if i not in matched_pred:
            confusion[("<extra>", p["label"])] = confusion.get(("<extra>", p["label"]), 0) + 1
    classes = sorted({g["label"] for g in gt} | {p["label"] for p in pred})
    per_class = []
    for cls in classes:
        tp = sum(1 for c in pairs if c["gt_class"] == cls and c["pred_class"] == cls)
        pred_n = sum(1 for p in pred if p["label"] == cls)
        gt_n = sum(1 for g in gt if g["label"] == cls)
        precision = tp / pred_n if pred_n else None
        recall = tp / gt_n if gt_n else None
        f1 = 2 * tp / (pred_n + gt_n) if pred_n + gt_n else None
        per_class.append({"class": cls, "tp": tp, "predicted": pred_n, "reference": gt_n, "count_error": pred_n - gt_n,
                          "precision": precision, "recall": recall, "f1": f1})
    f1s = [r["f1"] for r in per_class if r["reference"] and r["f1"] is not None]
    class_correct = sum(1 for c in pairs if c["gt_class"] == c["pred_class"])
    predefined = [(pred[c["pred_index"]].get("predefined_type"), gt[c["gt_index"]].get("predefined_type"))
                  for c in pairs if c["gt_class"] == c["pred_class"] and gt[c["gt_index"]].get("predefined_type")]
    containers = [(pred[c["pred_index"]].get("container"), gt[c["gt_index"]].get("container")) for c in pairs
                  if gt[c["gt_index"]].get("container")]
    summary = {
        "matched_class_accuracy": class_correct / len(pairs) if pairs else None,
        "matched_pairs": len(pairs),
        "predefined_type_accuracy": (sum(a == b for a, b in predefined) / len(predefined)) if predefined else None,
        "predefined_type_eligible": len(predefined),
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "missing_classes": sorted({g["label"] for g in gt} - {p["label"] for p in pred}),
        "additional_classes": sorted({p["label"] for p in pred} - {g["label"] for g in gt}),
        "spatial_container_accuracy": (sum(bool(a) and a["class"] == b["class"] and a.get("predefined_type") == b.get("predefined_type")
                                           for a, b in containers) / len(containers)) if containers else None,
        "spatial_container_eligible": len(containers),
    }
    return summary, per_class, confusion


def information_requirements(components, rules):
    rows = []
    for rule in rules or []:
        applies = [c for c in components if rule.get("applies_to", "*") == "*" or c["ifc_class"] == rule["applies_to"]]
        for c in applies:
            failures = [a for a in rule.get("attributes", []) if not c.get(a.lower()) and not c.get(a)]
            for pset, prop in rule.get("properties", []):
                if c["psets"].get(pset, {}).get(prop) in (None, ""):
                    failures.append(f"{pset}.{prop}")
            if rule.get("predefined_type") and not c.get("predefined_type"):
                failures.append("PredefinedType")
            rows.append({"rule": rule.get("id", rule.get("applies_to", "*")), "guid": c["guid"], "class": c["ifc_class"],
                         "passed": not failures, "failures": failures})
    return rows


# ------------------------------------------------------------------ main

def evaluate(pred_ifc, out_dir, *, scan=None, ground_truth=None, config=None, write_raw=True):
    """Evaluate one IFC file. ground_truth: directory with reference.ifc (and optional labels)."""
    started = time.time()
    config = {**copy.deepcopy(DEFAULTS), **(config or {})}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    thresholds = config["thresholds_m"]
    report = {"evaluator_version": EVALUATOR_VERSION, "config": config, "inputs": {}, "availability": {},
              "geometry": {}, "warnings": []}
    geometry_rows, component_rows = [], {}

    predicted = load_ifc_components(pred_ifc, config["exclude_classes"])
    report["inputs"]["prediction"] = {"file": str(pred_ifc), "sha256": file_sha256(pred_ifc), "schema": predicted["schema"]}
    pred = [c for c in predicted["components"] if _in_region(c, config["region"])]
    report["prediction_geometry_failures"] = predicted["failures"]
    report["excluded_by_region"] = {"prediction": len(predicted["components"]) - len(pred)}
    _prepare(pred, config, 0)
    schema_issues = validate_schema(predicted["model"])
    report["ifc"] = {"schema": predicted["schema"], "schema_valid": not schema_issues, "schema_issue_count": len(schema_issues),
                     "schema_issues": schema_issues[:200], "component_count": len(pred),
                     "representation_types": {}, "parametric_representation_rate": None}
    for c in pred:
        for t in c["representation_types"] or ["<none>"]:
            report["ifc"]["representation_types"][t] = report["ifc"]["representation_types"].get(t, 0) + 1
    if pred:
        report["ifc"]["parametric_representation_rate"] = sum(c["parametric"] for c in pred) / len(pred)
    ir = information_requirements(pred, config["information_requirements"])
    report["ifc"]["information_requirements"] = {"checks": len(ir), "passed": sum(r["passed"] for r in ir),
                                                 "pass_rate": (sum(r["passed"] for r in ir) / len(ir)) if ir else None}
    _w(out / "information_requirements.csv", ir, ["rule", "guid", "class", "passed", "failures"])
    pv, pf, owner = _union(pred)
    ps, pn, ps_owner = _samples(pred)
    for i, c in enumerate(pred):
        component_rows[c["guid"]] = {"guid": c["guid"], "name": c["name"], "ifc_class": c["ifc_class"],
                                     "predefined_type": c["predefined_type"], "label": c["label"],
                                     "representation": "+".join(c["representation_types"]), "parametric": c["parametric"],
                                     "closed_solid": c["closed"], "area_m2": c["area_m2"], "volume_m3": c["volume_m3"],
                                     "samples": len(c["samples"]), "geometry_sha": c["geometry_sha"],
                                     "centroid": np.round(c["samples"].mean(axis=0), 4).tolist() if len(c["samples"]) else None,
                                     "length_m": float(c["box"]["extents"][0]) if c["box"] else None,
                                     "width_m": float(c["box"]["extents"][1]) if c["box"] else None,
                                     "height_m": float(c["box"]["extents"][2]) if c["box"] else None}

    # ---------------- scan-based metrics (always)
    scan_points = None
    if scan is not None:
        scan_points, colors, scan_index, scan_total = load_points(scan, config["scan_max_points"], config["seed"])
        if config["region"]:
            keep = np.all((scan_points >= config["region"]["min"]) & (scan_points <= config["region"]["max"]), axis=1)
            scan_points, scan_index = scan_points[keep], scan_index[keep]
            colors = None if colors is None else colors[keep]
        report["inputs"]["scan"] = {"source": str(scan), "points_total": int(scan_total),
                                    "points_evaluated": int(len(scan_points)), "sampling": "uniform random without replacement",
                                    "seed": config["seed"]}
        report["availability"]["scan"] = True
        if len(pf):
            c2m = m.point_to_mesh(scan_points, pv, pf)
            m2c, _ = m.nearest(ps, scan_points)
            nearest_comp = _nearest_component(scan_points, pred, pv, pf, owner, max(thresholds))
            g = {**m.stats(c2m), **m.coverage(c2m, thresholds), **m.filtered(c2m, thresholds)}
            geometry_rows += _metric_rows("model", "scan", "cloud_to_mesh: scan points to nearest reconstructed triangle (exact)", g)
            g2 = {**m.stats(m2c), **m.coverage(m2c, thresholds), **m.filtered(m2c, thresholds)}
            geometry_rows += _metric_rows("model", "scan", "mesh_to_cloud: reconstructed surface samples to nearest scan point", g2)
            supported = float(np.mean(m2c <= config["observed_radius_m"])) if len(m2c) else None
            geometry_rows += _metric_rows("model", "scan", f"share of reconstructed surface within {config['observed_radius_m']} m of a scan point (scan-supported)",
                                          {"scan_supported_surface_share": supported})
            report["geometry"]["cloud_to_mesh"] = g
            report["geometry"]["mesh_to_cloud"] = g2
            report["geometry"]["scan_supported_surface_share"] = supported
            for i, c in enumerate(pred):
                own = m2c[ps_owner == i]
                assigned = c2m[(nearest_comp == i) & (c2m <= max(thresholds))]
                row = component_rows[c["guid"]]
                row.update({"m2c_rmse_m": m.stats(own)["rmse_m"], "m2c_p95_m": m.stats(own)["p95_m"],
                            "scan_supported_share": float(np.mean(own <= config["observed_radius_m"])) if len(own) else None,
                            "assigned_scan_points": int(len(assigned)), "c2m_assigned_rmse_m": m.stats(assigned)["rmse_m"]})
            if write_raw:
                raw = out / "raw_distances"
                raw.mkdir(exist_ok=True)
                np.savez(raw / "scan_to_model.npz", source_index=scan_index, points=scan_points,
                                    distance_m=c2m, nearest_component=nearest_comp)
                np.savez(raw / "model_to_scan.npz", points=ps, distance_m=m2c, component=ps_owner)
                guids = [c["guid"] for c in pred]
                _w(raw / "scan_to_model_sample.csv",
                   ({"source_index": int(scan_index[k]), "x": scan_points[k, 0], "y": scan_points[k, 1], "z": scan_points[k, 2],
                     "distance_m": float(c2m[k]), "nearest_component_guid": guids[nearest_comp[k]]}
                    for k in range(min(config["raw_csv_rows"], len(c2m)))))
                heat = out / "heatmaps"
                heat.mkdir(exist_ok=True)
                write_ply(heat / "scan_to_model_distance.ply", scan_points, colors, {"distance_m": c2m})
                write_ply(heat / "model_to_scan_distance.ply", ps, None, {"distance_m": m2c, "component": ps_owner})
        else:
            report["warnings"].append("Prediction has no evaluable geometry; scan metrics unavailable (not zero).")
    else:
        report["availability"]["scan"] = False

    # ---------------- ground truth
    gt_dir = Path(ground_truth) if ground_truth else None
    gt_ifc = gt_dir / "reference.ifc" if gt_dir else None
    pairs, candidates, sem, per_class, confusion, rel_rows = [], [], None, [], {}, []
    if gt_ifc and gt_ifc.is_file():
        reference = load_ifc_components(gt_ifc, config["exclude_classes"])
        gt = [c for c in reference["components"] if _in_region(c, config["region"])]
        labels_csv = gt_dir / "component_labels.csv"
        if labels_csv.is_file():
            with labels_csv.open(encoding="utf-8") as f:
                annotations = {r["guid"]: r for r in csv.DictReader(f)}
            annotated = {g for g, r in annotations.items() if str(r.get("annotated", "true")).lower() != "false"}
            report["excluded_by_annotation"] = sum(1 for c in gt if c["guid"] not in annotated)
            gt = [c for c in gt if c["guid"] in annotated]
            for c in gt:
                if annotations[c["guid"]].get("class"):
                    c["ifc_class"] = annotations[c["guid"]]["class"]
        report["inputs"]["ground_truth"] = {"file": "reference.ifc", "sha256": file_sha256(gt_ifc),
                                            "components": len(gt), "schema": reference["schema"]}
        report["availability"]["gt_model"] = True
        _prepare(gt, config, 100_000)
        gv, gf, gowner = _union(gt)
        gs, gn, gs_owner = _samples(gt)
        origin = np.minimum(pv.min(axis=0) if len(pv) else gv.min(axis=0), gv.min(axis=0)) - config["voxel_m"]
        # small fixed offset keeps voxel centres off axis-aligned model faces (fewer degenerate ties)
        grid = m.VoxelGrid(origin + 0.0137 * config["voxel_m"], config["voxel_m"])
        if len(pf):
            acc = m.point_to_mesh(ps, gv, gf)
            comp = m.point_to_mesh(gs, pv, pf)
        else:
            acc, comp = np.empty(0), np.full(len(gs), np.inf)
        a_stats, c_stats = m.stats(acc), m.stats(comp)
        geometry_rows += _metric_rows("model", "gt_model", "accuracy: reconstructed surface samples to GT mesh (exact)",
                                      {**a_stats, **m.coverage(acc, thresholds), **m.filtered(acc, thresholds)})
        geometry_rows += _metric_rows("model", "gt_model", "completeness: GT surface samples to reconstructed mesh (exact)",
                                      {**c_stats, **m.coverage(comp, thresholds), **m.filtered(comp, thresholds)})
        fscore = {}
        for t in thresholds:
            p_ = float(np.mean(acc <= t)) if len(acc) else None
            r_ = float(np.mean(comp <= t)) if len(comp) else None
            tag = f"{round(t * 1000)}mm"
            fscore[f"precision_{tag}"] = p_
            fscore[f"recall_{tag}"] = r_
            fscore[f"fscore_{tag}"] = (2 * p_ * r_ / (p_ + r_)) if p_ and r_ else (0.0 if p_ is not None and r_ is not None else None)
        gt_area = sum(c["area_m2"] for c in gt)
        pred_area = sum(c["area_m2"] for c in pred)
        tmiss = config["match_surface_tol_m"]
        fscore["missing_geometry_m2"] = float(np.mean(comp > tmiss) * gt_area) if len(comp) else None
        fscore["additional_geometry_m2"] = float(np.mean(acc > tmiss) * pred_area) if len(acc) else None
        fscore["symmetric_mean_distance_m"] = (float((np.sum(acc) + np.sum(comp[np.isfinite(comp)])) /
                                               (len(acc) + np.isfinite(comp).sum())) if len(acc) else None)
        geometry_rows += _metric_rows("model", "gt_model", "surface precision/recall/F-score at threshold; missing/additional area at match tolerance", fscore)
        report["geometry"]["gt_accuracy"], report["geometry"]["gt_completeness"] = a_stats, c_stats
        report["geometry"]["gt_surface_scores"] = fscore
        # visibility split (observed vs unobserved GT surfaces)
        if scan is not None:
            vis_points, _, _, _ = load_points(scan, config["visibility_scan_max_points"], config["seed"] + 1)
            observed = m.nearest(gs, vis_points)[0] <= config["observed_radius_m"]
            report["availability"]["visibility"] = True
            for name, mask in (("observed", observed), ("unobserved", ~observed)):
                geometry_rows += _metric_rows(f"gt_surface_{name}", "visibility",
                                              f"completeness on GT surfaces {name} by the scan (proxy: scan point within {config['observed_radius_m']} m)",
                                              {"gt_surface_share": float(np.mean(mask)) if len(mask) else None,
                                               **m.stats(comp[mask]), **m.coverage(comp[mask], thresholds)})
            if len(ps):
                region_observed = observed[m.nearest(ps, gs)[1]]
                for name, mask in (("observed_region", region_observed), ("inferred_region", ~region_observed)):
                    geometry_rows += _metric_rows(f"prediction_{name}", "visibility",
                                                  f"accuracy of reconstructed surface whose nearest GT surface is {name.split('_')[0]}",
                                                  {"prediction_surface_share": float(np.mean(mask)), **m.stats(acc[mask])})
            if write_raw:
                (out / "heatmaps").mkdir(exist_ok=True)
                write_ply(out / "heatmaps" / "gt_completeness_distance.ply", gs, None,
                          {"distance_m": np.where(np.isfinite(comp), comp, -1), "observed": observed.astype(float)})
        else:
            report["availability"]["visibility"] = False
        if write_raw:
            (out / "raw_distances").mkdir(exist_ok=True)
            np.savez(out / "raw_distances" / "gt_accuracy_completeness.npz", prediction_samples=ps,
                                accuracy_m=acc, gt_samples=gs, completeness_m=comp, gt_component=gs_owner)
        # matching, components, semantics, relations
        pairs, candidates, vox = match_components(pred, gt, config, grid)
        tp, fp, fn = len(pairs), len(pred) - len(pairs), len(gt) - len(pairs)
        detection = {"tp": tp, "fp": fp, "fn": fn, "precision": tp / len(pred) if pred else None,
                     "recall": tp / len(gt) if gt else None}
        detection["f1"] = (2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else None
        assigned = [c for c in candidates if c["assigned"]]
        for level in config["match_threshold_levels"]:
            t_ = sum(c["score"] >= level for c in assigned)
            detection[f"f1_at_{level}"] = (2 * t_ / (len(pred) + len(gt))) if (pred or gt) else None
        fragmented, merged = _fragmentation(pred, gt, config, vox)
        detection.update(fragmented_gt=len(fragmented), merged_pred=len(merged),
                         component_count_error=len(pred) - len(gt))
        report["detection"] = detection
        report["fragmentation"] = {"fragmented": fragmented, "merged": merged}
        sem, per_class, confusion = semantic_scores(pred, gt, pairs)
        report["semantics"] = sem
        guid_map = {c["pred_guid"]: c["gt_guid"] for c in pairs}
        for c in pairs:
            metrics_ = pair_metrics(pred[c["pred_index"]], gt[c["gt_index"]], vox, config)
            c.update(metrics_)
            component_rows[c["pred_guid"]].update({"gt_guid": c["gt_guid"], "gt_class": c["gt_class"],
                                                   "class_correct": c["gt_class"] == c["pred_class"],
                                                   "match_score": c["score"], "match_basis": c["score_basis"], **metrics_})
        for c in pred:
            component_rows[c["guid"]].setdefault("gt_guid", None)
        missing = [{"guid": g["guid"], "name": g["name"], "label": g["label"], "status": "missing"}
                   for j, g in enumerate(gt) if j not in {c["gt_index"] for c in pairs}]
        _w(out / "missing_components.csv", missing, ["guid", "name", "label", "status"])
        derived_gt = derived_relations(gt, config["contact_tol_m"])
        ref_rels = _read_ref_relations(gt_dir / "relationships.csv")
        rel_source = "annotation" if ref_rels is not None else "gt_ifc_explicit+gt_geometric"
        if ref_rels is None:
            ref_rels = [r for r in reference["relations"]] + derived_gt
        pred_explicit = predicted["relations"]
        pred_derived = derived_relations(pred, config["contact_tol_m"])
        for source, rels in (("explicit_ifc", pred_explicit), ("geometric", pred_derived),
                             ("explicit_or_geometric", pred_explicit + pred_derived)):
            rows, unmapped = relation_scores(rels, ref_rels, guid_map)
            for r in rows:
                rel_rows.append({**r, "prediction_source": source, "reference_source": rel_source,
                                 "unmatched_endpoint_relations": unmapped})
        report["relationships"] = {"reference_source": rel_source, "reference_count": len(ref_rels),
                                   "note": "Only relation types present in the reference are scored. "
                                           "'supports' is a geometric proxy (upper component resting on lower), not a structural verification."}
        _w(out / "relationships_reference.csv", [{"subject_guid": a, "relation": r, "object_guid": b, "source": s}
                                                 for a, r, b, s in ref_rels], ["subject_guid", "relation", "object_guid", "source"])
        _w(out / "relationships_predicted.csv", [{"subject_guid": a, "relation": r, "object_guid": b, "source": s}
                                                 for a, r, b, s in pred_explicit + pred_derived],
           ["subject_guid", "relation", "object_guid", "source"])
        # point labels
        labels_path = next((p for p in (gt_dir / "point_labels.npz", gt_dir / "point_labels.csv") if p.is_file()), None)
        if labels_path is not None and scan_points is not None and len(pf):
            labels = load_labels(labels_path)
            sem_labels = np.asarray(labels.get("semantic"))[scan_index]
            labeled = np.array([bool(str(v)) and str(v) not in ("", "unlabeled", "-1") for v in sem_labels])
            within = c2m <= config["match_surface_tol_m"]
            pred_label = np.array([pred[k]["label"] for k in nearest_comp])
            eligible = labeled & within
            point_rows = {"labeled_points": int(labeled.sum()),
                          "labeled_points_covered": float(np.mean(within[labeled])) if labeled.any() else None,
                          "point_semantic_accuracy": float(np.mean(pred_label[eligible] == sem_labels[eligible].astype(str))) if eligible.any() else None}
            per_label = []
            for value in sorted(set(sem_labels[labeled].astype(str))):
                t_ = labeled & (sem_labels.astype(str) == value)
                p_ = within & (pred_label == value)
                inter, union = int((t_ & p_).sum()), int((t_ | p_).sum())
                per_label.append({"label": value, "points": int(t_.sum()), "iou": inter / union if union else None})
            point_rows["mean_iou"] = float(np.mean([r["iou"] for r in per_label if r["iou"] is not None])) if per_label else None
            geometry_rows += _metric_rows("points", "gt_labels", "nearest reconstructed component within match tolerance vs. point label", point_rows)
            _w(out / "point_label_iou.csv", per_label, ["label", "points", "iou"])
            report["availability"]["gt_labels"] = True
        else:
            report["availability"]["gt_labels"] = False
    else:
        report["availability"].update(gt_model=False, gt_labels=False, visibility=False)

    # ---------------- outputs
    _w(out / "geometry_metrics.csv", geometry_rows, ["scope", "reference", "metric", "value", "unit", "basis"])
    _w(out / "component_metrics.csv", component_rows.values())
    _w(out / "component_matching.csv", candidates,
       ["pred_guid", "gt_guid", "pred_class", "gt_class", "volumetric_iou", "surface_precision", "surface_recall",
        "surface_f1", "score", "score_basis", "assigned", "matched", "decision"])
    if sem is not None:
        _w(out / "semantic_metrics.csv", [{"metric": k, "value": v} for k, v in {**report["detection"], **sem}.items()
                                          if not isinstance(v, list)] +
           [{"metric": "missing_classes", "value": ";".join(sem["missing_classes"])},
            {"metric": "additional_classes", "value": ";".join(sem["additional_classes"])}], ["metric", "value"])
        _w(out / "semantic_per_class.csv", per_class)
        labels_ = sorted({a for a, _ in confusion} | {b for _, b in confusion})
        (out / "confusion_matrices").mkdir(exist_ok=True)
        with (out / "confusion_matrices" / "class_confusion.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["reference \\ predicted"] + labels_)
            for a in labels_:
                writer.writerow([a] + [confusion.get((a, b), 0) for b in labels_])
        _w(out / "structural_metrics.csv", rel_rows)
    report["components"] = list(component_rows.values())
    report["elapsed_s"] = round(time.time() - started, 2)
    report["metric_rows"] = geometry_rows
    (out / "evaluation.json").write_text(dumps(report), encoding="utf-8")
    return report
