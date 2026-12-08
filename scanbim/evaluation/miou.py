"""Point-label mIoU of the reconstructed IFC models against the annotated point clouds.

Every IFC element gets a dataset class from its IFC class, PredefinedType and name (``class_of``). Each labelled point
of the original cloud takes the class of the nearest element surface if that surface is closer than the tolerance
(``--tol-cm``, default 10 and 50 cm, matching the RMSE subsets); otherwise the point is "not predicted". Per class:
IoU = TP / (TP + FP + FN) over all labelled points (SemanticBridge label 0 "unlabeled" is ignored; UAV label 0 is
background and counts as false positive where a model element covers it). The mIoU is the mean IoU over the
bridge component classes that occur in the bridge's labels (ground, vegetation and traffic signs are reported per class
but not averaged). For SemanticBridge a second mIoU (``miou_merged``) scores Superstructure + Deck as one class (see
SB_MERGE).

Element surfaces are sampled at ``--spacing-cm`` (default 2 cm) and the nearest sample stands for the nearest surface
point, so a distance is at most about half the spacing too large.

    python -m scanbim.evaluation.miou [data/results/<experiment>/c2m] [--all]

Writes ``<folder>/miou.csv`` (one row per run and tolerance) and ``<folder>/miou_classes.csv`` (one row per run,
tolerance and class). Pairs whose IFC is unchanged are skipped unless ``--all`` is given.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .icc import ROOT, find_cloud, read_rows

# ---------------------------------------------------------------- datasets
SEMANTICBRIDGE = {1: "Ground", 2: "High Vegetation", 3: "Abutment", 4: "Superstructure", 5: "Deck", 6: "Railing",
                  7: "Traffic Sign", 8: "Pillar"}


def semanticbridge_class(ifc_class, predefined, name):
    """SemanticBridge class id of an IFC element, or None (not scored: bearings, plinths, stairs, pipes, lights)."""
    pt, nm = (predefined or "").upper(), (name or "").lower()
    if ifc_class == "IfcGeographicElement":
        return 1
    if ifc_class == "IfcRailing" or (ifc_class == "IfcMember" and (pt in ("POST", "CHORD") or re.search(r"rail|gelaender|guard", nm))):
        return 6
    if ifc_class in ("IfcColumn", "IfcPier") or pt == "PIERCAP" or re.search(r"pier ?cap|pfeilerkopf", nm):
        return 8
    if ifc_class == "IfcFooting":
        return 8 if re.search(r"pier|pfeiler|stuetze", nm) else 3
    if ifc_class == "IfcWall":
        return 6 if pt == "PARAPET" and not re.search(r"widerlager|abutment", nm) else 3
    if ifc_class in ("IfcSlab", "IfcPavement", "IfcCourse", "IfcKerb", "IfcTrackElement", "IfcRail") or pt == "EDGEBEAM":
        return 5
    if ifc_class in ("IfcBeam", "IfcPlate"):
        return 4
    return None


# UAV bridge dataset (Lee et al. 2026, github.com/russel4447/UAV-LiDAR-Dataset): ids are not published; the README class
# point counts match scalar_label 0-4 exactly in this order (e.g. Ssanghak 6974137 / 5164051 / 566678 / 542155 / 974353).
UAV_LEE = {0: "Background", 1: "Superstructure", 2: "Column", 3: "Pier Cap", 4: "Guardrail"}


def uav_lee_class(ifc_class, predefined, name):
    """UAV class id of an IFC element, or None (terrain, abutments, bearings, ...: background, not scored)."""
    pt, nm = (predefined or "").upper(), (name or "").lower()
    if ifc_class == "IfcRailing" or (ifc_class == "IfcMember" and (pt in ("POST", "CHORD") or re.search(r"rail|gelaender|guard", nm))) \
            or (ifc_class == "IfcWall" and pt == "PARAPET"):
        return 4
    if pt == "EDGEBEAM":
        return 1
    if pt == "PIERCAP" or (ifc_class == "IfcBeam" and re.search(r"pier ?cap|cap ?beam|cross ?head|headstock|pfeilerkopf", nm)):
        return 3
    if ifc_class in ("IfcColumn", "IfcPier") or (ifc_class == "IfcFooting" and re.search(r"pier|pfeiler|stuetze", nm)):
        return 2
    if ifc_class in ("IfcSlab", "IfcBeam", "IfcPlate", "IfcKerb", "IfcPavement", "IfcCourse"):
        return 1
    return None


# SemanticBridge labels the body of a slab bridge "Superstructure" and only its top layer "Deck"; on girder bridges the
# girders are "Superstructure" and the slab is "Deck". A reconstructed IfcSlab is one element, so the split cannot be
# reproduced per element: the merged variant scores Superstructure + Deck as one class.
SB_MERGE = {"map": {5: 4}, "names": {4: "Superstructure + Deck"}}


def merged(ds):
    """Dataset definition with the merged classes (None if the dataset has no merge)."""
    m = ds.get("merge")
    if not m:
        return None
    classes = {k: m["names"].get(k, v) for k, v in ds["classes"].items() if k not in m["map"]}
    return {**ds, "classes": classes, "scored": [k for k in ds["scored"] if k not in m["map"]]}


def remap(values, ds):
    out = values.copy()
    for a, b in ds.get("merge", {}).get("map", {}).items():
        out[values == a] = b
    return out


# Chun et al. (figshare 28091453): label.txt in the dataset gives 0 Abutment, 1 Girder, 2 Deck, 3 Parapet, 4 Others.
# No pier class: piers, pier caps, bearings and terrain are "Others" (background, not scored).
CHUN = {0: "Abutment", 1: "Girder", 2: "Deck", 3: "Parapet", 4: "Others"}


def chun_class(ifc_class, predefined, name):
    """Chun class id of an IFC element, or None (piers, pier caps, bearings, terrain: 'Others', not scored)."""
    pt, nm = (predefined or "").upper(), (name or "").lower()
    # Checked against the GT (Bridge_1/5/9, points within 10 cm of each element): edge caps carry Girder (70-95 %),
    # solid edge parapets Parapet (82-90 %), slope paving Abutment (82 %).
    if ifc_class == "IfcRailing" or (ifc_class == "IfcMember" and (pt in ("POST", "CHORD") or re.search(r"rail|gelaender|guard|parapet", nm))) \
            or (ifc_class in ("IfcWall", "IfcBeam") and (pt == "PARAPET" or re.search(r"parapet|bruestung|barrier", nm))):
        return 3
    if ifc_class in ("IfcColumn", "IfcPier", "IfcBearing", "IfcGeographicElement") or pt == "PIERCAP" \
            or re.search(r"pier ?cap|pfeilerkopf", nm):
        return None
    if ifc_class == "IfcFooting":
        return None if re.search(r"pier|pfeiler|stuetze", nm) else 0
    if ifc_class == "IfcWall" or (ifc_class == "IfcCourse" and (pt == "ARMOUR" or re.search(r"boeschung|slope|revetment", nm))):
        return 0
    if pt == "EDGEBEAM" or re.search(r"\bkappe|edge cap", nm):
        return 1
    if ifc_class in ("IfcSlab", "IfcPavement", "IfcCourse", "IfcKerb"):
        return 2
    if ifc_class in ("IfcBeam", "IfcPlate"):
        return 1
    return None


DATASETS = {
    "bridges_chun": {"label_field": "scalar_Classification", "classes": CHUN, "scored": [0, 1, 2, 3], "ignore": [],
                     "class_of": chun_class},
    "bridges_uav_lee": {"label_field": "scalar_label", "classes": UAV_LEE, "scored": [1, 2, 3, 4], "ignore": [], "class_of": uav_lee_class},
    "semanticbridge_mls": {"label_field": "label", "classes": SEMANTICBRIDGE, "scored": [3, 4, 5, 6, 8], "ignore": [0],
                           "class_of": semanticbridge_class, "merge": SB_MERGE},
    "semanticbridge_tls": {"label_field": "label", "classes": SEMANTICBRIDGE, "scored": [3, 4, 5, 6, 8], "ignore": [0],
                           "class_of": semanticbridge_class, "merge": SB_MERGE},
}

FIELDS = ["bridge", "agent", "cohort", "run_id", "ifc", "ifc_mtime", "cloud_file", "tol_cm", "labelled_points",
          "scored_classes", "miou", "scored_classes_merged", "miou_merged", "elements", "elements_scored"]
CLASS_FIELDS = ["bridge", "agent", "cohort", "run_id", "tol_cm", "variant", "class_id", "class", "scored", "gt_points",
                "pred_points", "tp", "iou"]


# ---------------------------------------------------------------- geometry
def sample_surface(vertices, faces, spacing):
    """Area-proportional random points on the triangles (about one per spacing^2, at least the vertices)."""
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    if not len(f):
        return v
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(0)
    n = rng.poisson(area / spacing ** 2)
    idx = np.repeat(np.arange(len(f)), n)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]
    return np.vstack([v, pts])


def element_samples(ifc, class_of, spacing):
    """Surface samples of every IFC element with its class id (-1: element not scored)."""
    from .io import load_ifc_components
    model = load_ifc_components(ifc)
    pts, cls, scored = [], [], 0
    for c in model["components"]:
        k = class_of(c["ifc_class"], c["predefined_type"], c["name"])
        p = sample_surface(c["vertices"], c["faces"], spacing)
        pts.append(p)
        cls.append(np.full(len(p), -1 if k is None else k, np.int16))
        scored += k is not None
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, np.int16), 0, 0
    return np.vstack(pts), np.concatenate(cls), len(model["components"]), scored


def predict(points, samples, sample_cls, max_tol, chunk=2_000_000):
    """Distance to the nearest element surface and that element's class (-2: farther than max_tol)."""
    tree = cKDTree(samples)
    dist = np.full(len(points), np.inf, np.float32)
    cls = np.full(len(points), -2, np.int16)
    for i in range(0, len(points), chunk):
        d, j = tree.query(points[i:i + chunk], distance_upper_bound=max_tol, workers=-1)
        hit = np.isfinite(d)
        dist[i:i + chunk][hit] = d[hit]
        cls[i:i + chunk][hit] = sample_cls[j[hit]]
    return dist, cls


def scores(labels, dist, pred_cls, tol, ds):
    pred = np.where(dist < tol, pred_cls, -2)
    rows = []
    for k, name in ds["classes"].items():
        gt, pr = labels == k, pred == k
        tp, n_gt, n_pr = int((gt & pr).sum()), int(gt.sum()), int(pr.sum())
        union = n_gt + n_pr - tp
        rows.append({"class_id": k, "class": name, "scored": k in ds["scored"] and n_gt > 0, "gt_points": n_gt,
                     "pred_points": n_pr, "tp": tp, "iou": tp / union if union else None})
    vals = [r["iou"] for r in rows if r["scored"]]
    return (float(np.mean(vals)) if vals else None), rows


# ---------------------------------------------------------------- driver
def _write(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, default=None, help="C2M folder; default: every labelled experiment")
    ap.add_argument("--tol-cm", type=float, action="append", default=None, help="tolerance in cm (repeatable; default 10 and 50)")
    ap.add_argument("--spacing-cm", type=float, default=2.0)
    ap.add_argument("--all", action="store_true", help="recompute pairs that are already in miou.csv")
    args = ap.parse_args(argv)
    tols = sorted(args.tol_cm or [10.0, 50.0])
    if args.folder is None:
        folders = [ROOT / "data" / "results" / e / "c2m" for e in DATASETS if (ROOT / "data" / "results" / e / "c2m" / "pairs.csv").is_file()]
        rest = argv if argv is not None else sys.argv[1:]
        return max([main([str(f), *rest]) for f in folders] or [0])
    exp = args.folder.resolve().parent.name
    ds = DATASETS.get(exp)
    if ds is None:
        print(f"{exp}: no label definition (known: {', '.join(DATASETS)})", file=sys.stderr)
        return 1
    out, out_cls = args.folder / "miou.csv", args.folder / "miou_classes.csv"
    rows = [] if args.all else read_rows(out)
    rows_cls = [] if args.all else read_rows(out_cls)
    done = {(r["run_id"], r["ifc"], r["ifc_mtime"]) for r in rows}
    pairs = [p for p in read_rows(args.folder / "pairs.csv") if p.get("ifc") and (args.folder / p["ifc"]).is_file()]
    keep = {p["run_id"] for p in pairs}
    rows = [r for r in rows if r["run_id"] in keep]
    rows_cls = [r for r in rows_cls if r["run_id"] in keep]
    todo = [p for p in pairs if (p["run_id"], p["ifc"], f"{(args.folder / p['ifc']).stat().st_mtime:.0f}") not in done]
    from ..batch.runner import read_cloud
    failed, cache = 0, (None, None, None)
    for i, p in enumerate(sorted(todo, key=lambda q: q["bridge"]), 1):
        ifc = args.folder / p["ifc"]
        src = p.get("source_cloud") or ""
        cloud = Path(src) if src and Path(src).suffix.lower() != ".npy" and Path(src).is_file() \
            else find_cloud(p["bridge"], [ROOT / "datasets_incoming"])
        if cloud is None:
            print(f"[{i}/{len(todo)}] {p['ifc']}: no point cloud", file=sys.stderr)
            failed += 1
            continue
        t0 = time.time()
        if cache[0] != cloud:
            pts, _, labels, info = read_cloud(cloud, ds["label_field"])
            if labels is None:
                print(f"[{i}/{len(todo)}] {cloud.name}: no label field", file=sys.stderr)
                failed += 1
                continue
            keep_pts = ~np.isin(labels, ds["ignore"])
            cache = (cloud, pts[keep_pts], labels[keep_pts])
        _, pts, labels = cache
        samples, sample_cls, n_el, n_scored = element_samples(ifc, ds["class_of"], args.spacing_cm / 100)
        dist, pred_cls = predict(pts, samples, sample_cls, max(tols) / 100) if len(samples) else \
            (np.full(len(pts), np.inf), np.full(len(pts), -2))
        rows = [r for r in rows if r["run_id"] != p["run_id"]]
        rows_cls = [r for r in rows_cls if r["run_id"] != p["run_id"]]
        base = {"bridge": p["bridge"], "agent": p.get("agent"), "cohort": p.get("cohort"), "run_id": p["run_id"]}
        line = []
        for tol in tols:
            miou, per = scores(labels, dist, pred_cls, tol / 100, ds)
            dm = merged(ds)
            miou_m, per_m = scores(remap(labels, ds), dist, remap(pred_cls, ds), tol / 100, dm) if dm else (None, [])
            rows.append({**base, "ifc": p["ifc"], "ifc_mtime": f"{ifc.stat().st_mtime:.0f}", "cloud_file": str(cloud),
                         "tol_cm": tol, "labelled_points": len(labels), "scored_classes": sum(r["scored"] for r in per),
                         "miou": miou, "scored_classes_merged": sum(r["scored"] for r in per_m) if dm else None,
                         "miou_merged": miou_m, "elements": n_el, "elements_scored": n_scored})
            rows_cls += [{**base, "tol_cm": tol, "variant": "classes", **r} for r in per]
            rows_cls += [{**base, "tol_cm": tol, "variant": "merged", **r} for r in per_m]
            line.append(f"mIoU@{tol:g}cm {miou if miou is None else round(miou, 3)}"
                        + (f" / merged {miou_m if miou_m is None else round(miou_m, 3)}" if dm else ""))
        print(f"[{i}/{len(todo)}] {p['ifc']}: {', '.join(line)} ({time.time() - t0:.0f} s)", flush=True)
        _write(out, rows, FIELDS)
        _write(out_cls, rows_cls, CLASS_FIELDS)
    print(out.resolve())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
