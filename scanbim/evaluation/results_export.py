"""Readable result tree for the evaluation: final IFC, CloudCompare mesh and C2M inputs of every reconstruction.

    Evaluation.bat export      (also run automatically by Batch.bat and the Evaluation Monitor)

The agent's working folders ``data/<scene_id>/`` and the research capture ``data/research/`` are the original
logs; they are only read, never changed. This module writes ``data/results/``::

    data/results/
      index.csv                               one row per reconstruction (all experiments)
      README.md
      <experiment>/
        ifc/   <bridge>__<model>__<run8>.ifc  final IFC of the logical run (copy of the research snapshot)
        mesh/  <bridge>__<model>__<run8>.ply  triangulated physical elements, IfcGeographicElement (terrain)
                                              excluded, world coordinates in metres: load it in CloudCompare
                                              together with the point cloud and run cloud-to-mesh distances
        c2m/   pairs.csv                      scan/IFC pairs for Evaluation.bat rmse / c2m
               icc_subsets.csv, c2m_results.csv, c2m_subsets.csv, c2m_results_crops/   (written by those tools)
        _superseded/ifc|mesh/                 attempts the batch archived and replaced (kept for completeness)

Point clouds are not copied: pairs.csv points to the original file in ``datasets_incoming`` (``source_cloud``,
used by icc_cli / CloudCompare) and to the scene's identical point array ``data/<scene>/points.npy`` (``cloud``, Evaluation.bat c2m). A logical run is the
primary batch run plus its continuations (same scene); its IFC is the last IFC snapshot of its last part.
Exports are incremental: an existing file with the same content is left alone, new runs are added.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLOUD_EXT = (".ply", ".las", ".laz", ".e57", ".xyz", ".txt", ".pts")
INDEX_FIELDS = ["experiment", "role", "bridge", "model", "model_label", "harness", "run_id", "parts", "scenes", "status",
                "started_at", "ifc", "mesh", "cloud", "ifc_source", "ifc_sha256", "mesh_triangles", "mesh_terrain_excluded",
                "components", "scan_sha256", "scan_points", "exported_at"]


def _read_json(path):
    try:
        p = Path(path)
        if p.suffix == ".gz":
            return json.loads(gzip.decompress(p.read_bytes()))
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _jsonl(path):
    out = []
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def slug(text):
    return re.sub(r"[^a-z0-9._]+", "-", str(text).lower()).strip("-") or "unknown"


def run_model(folder, record):
    """Model of a recorded run: reported by the harness per request, else the CLI attempt, else the manifest."""
    reported = Counter(r["model"] for r in _jsonl(folder / "llm_requests.jsonl") if r.get("model"))
    if reported:
        return reported.most_common(1)[0][0]
    for a in reversed(record.get("harness_attempts") or []):
        if a.get("model"):
            return a["model"]
    man = _read_json(folder / "manifest.json") or {}
    return ((man.get("model") or {}).get("model")) or None


def recorded_runs(data):
    """Research run records -> dicts for curation.classify (plus what the export needs)."""
    runs = []
    for folder in sorted((data / "research" / "runs").iterdir()) if (data / "research" / "runs").is_dir() else []:
        rec = _read_json(folder / "run.json")
        if not rec or not rec.get("scene_id"):
            continue
        state = _read_json(data / rec["scene_id"] / "state.json") or {}
        attempts = rec.get("harness_attempts") or []
        harness = next((a.get("harness") for a in attempts if a.get("harness")), None) or (_read_json(folder / "manifest.json") or {}).get("harness")
        name = str(state.get("name") or "")
        runs.append({"run_id": rec["run_id"], "scene_id": rec["scene_id"], "dataset": Path(name.split(" [")[0]).stem or rec["scene_id"],
                     "t0": rec.get("started_at") or "", "status": rec.get("status"), "harness": harness,
                     "experiment_id": rec.get("experiment_id"), "repository": None, "folder": folder, "model": run_model(folder, rec)})
    known = {r["scene_id"] for r in runs}
    for state_file in sorted(data.glob("*/state.json")):          # scenes without a research record (older runs)
        scene = state_file.parent.name
        if scene in known or not (state_file.parent / "events.jsonl").is_file():
            continue
        state = _read_json(state_file) or {}
        name = str(state.get("name") or "")
        runs.append({"run_id": f"hist-{scene}", "scene_id": scene, "dataset": Path(name.split(" [")[0]).stem or scene,
                     "t0": "", "status": None, "harness": None, "experiment_id": None, "repository": None,
                     "folder": None, "model": None})
    return runs


def final_ifc(run, data):
    """Last IFC snapshot of a recorded run; for scenes without a record the scene's reconstruction.ifc."""
    if run["folder"] is not None:
        for row in reversed(_jsonl(run["folder"] / "snapshots.jsonl")):
            if row.get("ifc_file") and (run["folder"] / "snapshots" / row["ifc_file"]).is_file():
                return run["folder"] / "snapshots" / row["ifc_file"]
        return None
    scene_ifc = Path(data) / run["scene_id"] / "reconstruction.ifc"
    return scene_ifc if scene_ifc.is_file() else None


def find_cloud(bridge, incoming):
    hits = [p for ext in CLOUD_EXT for p in Path(incoming).rglob(f"{bridge}{ext}")
            if not any(part.startswith("_") and part not in ("_standalone",) for part in p.relative_to(incoming).parts[:-1])]
    return sorted(hits, key=lambda p: len(p.parts))[0] if hits else None


def ply_vertex_count(path):
    try:
        with Path(path).open("rb") as f:
            head = f.read(4096)
        m = re.search(rb"element vertex (\d+)", head)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def write_mesh(ifc, target, exclude=("IfcGeographicElement",)):
    """Binary PLY (double xyz, int faces) of the physical IFC elements in world coordinates (metres)."""
    from .io import load_ifc_components
    model = load_ifc_components(ifc, exclude_classes=exclude)
    verts, faces, off = [], [], 0
    for c in model["components"]:
        verts.append(np.asarray(c["vertices"], dtype="<f8"))
        faces.append(np.asarray(c["faces"], dtype="<i4") + off)
        off += len(c["vertices"])
    v = np.concatenate(verts) if verts else np.zeros((0, 3))
    f = np.concatenate(faces) if faces else np.zeros((0, 3), dtype="<i4")
    head = (f"ply\nformat binary_little_endian 1.0\ncomment ScanBIM mesh of {Path(ifc).name}, excluded: {', '.join(exclude) or 'none'}\n"
            f"element vertex {len(v)}\nproperty double x\nproperty double y\nproperty double z\n"
            f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    rows = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    rows["n"], rows["i"] = 3, f
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(head + v.astype("<f8").tobytes() + rows.tobytes())
    tmp.replace(target)
    return len(f), len(model["components"])


def export(data=ROOT / "data", incoming=ROOT / "datasets_incoming", out=None, log=print):
    """Incremental export; returns the index rows."""
    from ..monitor.curation import batch_index, classify
    from ..monitor.results import model_label
    data, incoming = Path(data), Path(incoming)
    out = Path(out) if out else data / "results"
    out.mkdir(parents=True, exist_ok=True)
    runs = recorded_runs(data)
    cur = classify(runs, batch_index(data.parent))
    by_id = {r["run_id"]: r for r in runs}
    old = {r["run_id"]: r for r in _read_csv(out / "index.csv")}
    index, pairs = [], {}
    for rid, rec in sorted(cur.items()):
        role = rec["role"]
        if role == "continuation":
            continue                                   # exported with its primary run
        parts = [by_id[p] for p in rec["parts"] if p in by_id] if role in ("study", "standalone") else [by_id[rid]]
        if rec.get("batch") is not None and not rec["batch"].get("status") and parts[-1].get("status") == "running":
            continue                                   # live batch run: exported once the batch records its result
        ifc_src = next((f for p in reversed(parts) if (f := final_ifc(p, data))), None)
        if ifc_src is None:
            continue
        first, last = parts[0], parts[-1]
        bridge = rec.get("bridge") or first["dataset"]
        exp = rec.get("experiment_id") or first.get("experiment_id") or "_exploratory"
        model = next((p["model"] for p in parts if p["model"]), None)
        harness = rec.get("harness") or first["harness"]
        label = model_label(model, harness)
        stem = f"{bridge}__{slug(model or harness)}__{rid[5:17] if rid.startswith('hist-') else rid[:8]}"
        base = out / slug(exp) / ("_superseded" if role == "superseded" else "")
        ifc_dst, mesh_dst = base / "ifc" / f"{stem}.ifc", base / "mesh" / f"{stem}.ply"
        ifc_dst.parent.mkdir(parents=True, exist_ok=True)
        mesh_dst.parent.mkdir(parents=True, exist_ok=True)
        sha = _sha(ifc_src)
        prev = old.get(rid) or {}
        if not ifc_dst.is_file() or _sha(ifc_dst) != sha:
            shutil.copyfile(ifc_src, ifc_dst)
            log(f"ifc   {ifc_dst.relative_to(out)}")
        if mesh_dst.is_file() and prev.get("ifc_sha256") == sha and prev.get("mesh_triangles"):
            tris, comps = int(prev["mesh_triangles"]), prev.get("components")
        else:
            tris, comps = write_mesh(ifc_dst, mesh_dst)
            log(f"mesh  {mesh_dst.relative_to(out)} ({tris} triangles)")
        cloud_json = _read_json(data / last["scene_id"] / "cloud.json") or {}
        cloud = find_cloud(bridge, incoming)
        n_ply = ply_vertex_count(cloud) if cloud and cloud.suffix == ".ply" else None
        if cloud is not None and n_ply is not None and cloud_json.get("point_count") not in (None, n_ply):
            log(f"WARNING {bridge}: {cloud} has {n_ply} points, the scene {cloud_json.get('point_count')} - cloud not linked")
            cloud = None
        row = {"experiment": exp, "role": role, "bridge": bridge, "model": model or "", "model_label": label, "harness": harness or "",
               "run_id": rid, "parts": ";".join(p["run_id"] for p in parts), "scenes": ";".join(dict.fromkeys(p["scene_id"] for p in parts)),
               "status": last.get("status") or "", "started_at": first.get("t0") or "",
               "ifc": ifc_dst.relative_to(out).as_posix(), "mesh": mesh_dst.relative_to(out).as_posix(),
               "cloud": str(cloud) if cloud else "", "ifc_source": str(ifc_src.relative_to(data.parent)) if ifc_src.is_relative_to(data.parent) else str(ifc_src),
               "ifc_sha256": sha, "mesh_triangles": tris, "mesh_terrain_excluded": True, "components": comps,
               "scan_sha256": cloud_json.get("source_hash", ""), "scan_points": cloud_json.get("point_count", ""),
               "exported_at": prev.get("exported_at") if prev.get("ifc_sha256") == sha else time.strftime("%Y-%m-%dT%H:%M:%S")}
        index.append(row)
        if role in ("study", "standalone", "exploratory", "superseded"):
            cohort = {"study": "study", "standalone": "standalone"}.get(role, role)
            pairs.setdefault(slug(exp), []).append({
                "bridge": bridge, "agent": harness or "", "model": model or "", "cohort": cohort, "run_id": last["run_id"],
                "logical_run": rid, "scene": last["scene_id"], "scan_sha256": row["scan_sha256"],
                # cloud: the scene's exact point array (read by Evaluation.bat c2m); source_cloud: the original file (icc_cli, CloudCompare)
                "cloud": str(npy) if (npy := data / last["scene_id"] / "points.npy").is_file() else (str(cloud) if cloud else ""),
                "source_cloud": str(cloud) if cloud else "",
                "ifc": Path("..", Path(row["ifc"]).relative_to(slug(exp))).as_posix(),
                "mesh": Path("..", Path(row["mesh"]).relative_to(slug(exp))).as_posix(),
                "status": "ready" if cloud else "no_cloud"})
    for exp, rows in pairs.items():
        c2m = out / exp / "c2m"
        c2m.mkdir(parents=True, exist_ok=True)
        _write_csv(c2m / "pairs.csv", sorted(rows, key=lambda r: (r["cohort"] != "study", r["bridge"], r["model"])))
    _write_csv(out / "index.csv", sorted(index, key=lambda r: (r["experiment"], r["role"] != "study", r["bridge"], r["model"])), INDEX_FIELDS)
    readme = out / "README.md"
    if not readme.is_file():
        readme.write_text(__doc__.split("\n\n", 1)[1], encoding="utf-8")
    return index


def _read_csv(path):
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _write_csv(path, rows, fields=None):
    """Write only when the content changes (the monitor re-runs the export and watches the file times)."""
    import io
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    data = ("﻿" + buf.getvalue()).encode("utf-8")
    path = Path(path)
    try:
        if path.read_bytes() == data:
            return
    except OSError:
        pass
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--incoming", type=Path, default=ROOT / "datasets_incoming")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = export(args.data, args.incoming, args.out)
    print(f"{len(rows)} reconstructions in {(args.out or args.data / 'results').resolve()}")


if __name__ == "__main__":
    main()
