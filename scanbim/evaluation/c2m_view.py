"""Build an offline C2M dashboard from the evaluation CSV and its crop PLYs."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import webbrowser
from collections import defaultdict
from pathlib import Path

import numpy as np

from .c2m_batch import Model, ROOT, load_accelerator, scan_blocks
from .evaluator import _union
from .io import load_ifc_components

POINT_BUDGET = 32_000
METRICS = ("rmse_m", "scan_pct", "within_50mm_pct", "points")


def open_crop(path, expected):
    with path.open("rb") as stream:
        header = []
        for _ in range(30):
            line = stream.readline().strip()
            header.append(line)
            if line == b"end_header":
                break
        offset = stream.tell()
    layout = [b"property double " + field for field in (b"x", b"y", b"z", b"c2m_m")]
    vertex = header[2].split() if len(header) > 2 else []
    if (header[:2] != [b"ply", b"format binary_little_endian 1.0"]
            or header[3:] != layout + [b"end_header"]
            or len(vertex) != 3 or vertex[:2] != [b"element", b"vertex"]
            or not vertex[2].isdigit() or int(vertex[2]) != expected
            or path.stat().st_size != offset + 32 * expected):
        raise ValueError(f"Unexpected crop PLY format or size: {path}")
    return np.memmap(path, mode="r", dtype="<f8", offset=offset, shape=(expected, 4))


def pack(values):
    """Little-endian float32 makes the offline viewer independent of network assets."""
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def mesh_payload(vertices, faces, project):
    xyz = project(vertices)
    used = xyz[np.unique(faces)]
    return {
        "xyz": pack(xyz),
        "indices": base64.b64encode(np.asarray(faces, dtype="<u4").tobytes()).decode("ascii"),
        "bounds": [used.min(axis=0).tolist(), used.max(axis=0).tolist()],
    }


def display_meshes(folder, row, model, project):
    mesh = mesh_payload(model.vertices + model.origin, model.faces, project)
    if row["terrain_included"].lower() != "true":
        terrain = load_ifc_components(folder / row["ifc"], include_classes=("IfcGeographicElement",))
        vertices, faces, _ = _union(terrain["components"])
        if len(faces):
            mesh["context"] = mesh_payload(vertices, faces, project)
        mesh["contextFailures"] = len(terrain["failures"])
    return mesh


def blocks(args, row):
    visited = 0
    for block in scan_blocks(args.folder / row["cloud"]):
        # Keep the complete original scan as the neutral background even for diagnostic strides.
        stride = int(row["scan_stride"])
        first = -visited % stride
        visited += len(block)
        points = np.asarray(block, dtype=float) * {"m": 1., "cm": .01, "mm": .001}[row["scan_unit"]]
        finite = np.isfinite(points).all(axis=1)
        keep = np.zeros(len(points), dtype=bool)
        keep[first::stride] = True
        yield points[finite], keep[finite]


def group_clouds(args, rows, crops):
    sample = np.concatenate([np.asarray(c[::max(1, len(c)//3000), :3]) for c in crops])
    center = (sample.min(axis=0) + sample.max(axis=0)) / 2
    xy = sample[:, :2] - center[:2]
    _, axes = np.linalg.eigh(xy.T @ xy)
    axis = axes[:, -1] * (1 if axes[0, -1] >= 0 else -1)
    cross = np.array([-axis[1], axis[0]])
    basis = np.eye(3)
    basis[:2, :2] = np.column_stack([axis, cross])

    def project(p):
        return (p - center) @ basis

    def stride(n):
        return max(1, (n + POINT_BUDGET - 1) // POINT_BUDGET)

    models = [Model(args.folder / r["ifc"], float(r["crop_margin_m"]),
                    r["terrain_included"].lower() == "true", args.engine) for r in rows]
    shared = len(rows) > 1 and all(r.get("common_rmse_m") for r in rows)
    common_stride = stride(int(rows[0]["common_points"])) if shared else 1
    background_stride = stride(int(rows[0]["scan_points"]))
    background, common_xyz = [], []
    common_values = [[] for _ in rows]
    offsets = [0] * len(rows)
    shared_count = scan_count = 0
    for points, keep in blocks(args, rows[0]):
        bg = points[-scan_count % background_stride::background_stride]
        if len(bg):
            background.append(project(bg))
        scan_count += len(points)
        evaluated = points[keep]
        if not len(evaluated):
            continue
        masks = [m.mask(evaluated) for m in models]
        common = np.logical_and.reduce(masks) if shared else None
        if shared:
            subset = np.flatnonzero(common)[-shared_count % common_stride::common_stride]
            wanted = np.zeros(len(evaluated), dtype=bool)
            wanted[subset] = True
            if len(subset):
                common_xyz.append(project(evaluated[subset]))
            shared_count += int(common.sum())
        for i, (mask, crop) in enumerate(zip(masks, crops)):
            count = int(mask.sum())
            selected = crop[offsets[i]:offsets[i]+count]
            offsets[i] += count
            if not np.array_equal(selected[:, :3], evaluated[mask]):
                raise ValueError(f"Crop points do not match original scan and mask: {rows[i]['ifc']}")
            if shared and len(subset):
                common_values[i].append(selected[wanted[mask], 3] * 1000)
    if offsets != [len(crop) for crop in crops]:
        raise ValueError("At least one crop has extra or missing points")
    if shared and any(shared_count != int(r["common_points"]) for r in rows):
        raise ValueError("The visual comparison does not match the CSV's common point count")
    own = [np.asarray(c[::stride(len(c))]) for c in crops]
    extent = float(np.max(np.linalg.norm(project(sample), axis=1)))
    result = {
        "background": pack(np.concatenate(background)),
        "extent": max(extent, .1),
        "clouds": {"crop": [
            {"xyz": pack(project(c[:, :3])), "mm": pack(c[:, 3] * 1000)} for c in own
        ]},
    }
    if args.mesh:
        result["meshes"] = [display_meshes(args.folder, row, model, project)
                            for row, model in zip(rows, models)]
    if shared:
        xyz = np.concatenate(common_xyz)
        result["commonXYZ"] = pack(xyz)
        result["clouds"]["common"] = []
        for values in common_values:
            distances = np.concatenate(values)
            if len(distances) != len(xyz):
                raise ValueError("Shared visualization samples differ between runs")
            result["clouds"]["common"].append({"mm": pack(distances)})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=None,
                        help="C2M folder; default: the study experiment in data/results")
    parser.add_argument("--csv", type=Path, help="An alternative evaluation CSV")
    parser.add_argument("--output", type=Path, help="An alternative output HTML path")
    parser.add_argument("--open", action="store_true", help="Open the result in the default browser")
    parser.add_argument("--mesh", action="store_true", help="Embed the IFC meshes and terrain context")
    args = parser.parse_args(argv)
    if args.folder is None:
        from .c2m_batch import experiment_folders
        folders = experiment_folders()
        if not folders:
            parser.error("no data/results/<experiment>/c2m folder - run python -m scanbim.evaluation.results_export first")
        args.folder = max(folders, key=lambda f: sum(1 for _ in open(f / "pairs.csv", encoding="utf-8-sig")))
    args.folder = args.folder.resolve()
    source = args.csv or args.folder / "c2m_results.csv"
    name = "c2m_dashboard_3d_ifc.html" if args.mesh else "c2m_dashboard_3d.html"
    output = (args.output or args.folder / name).resolve()
    accelerator = ROOT / "build/c2m/c2m_native.dll"
    args.engine = load_accelerator(accelerator) if accelerator.is_file() else None
    by_group = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            by_group[row["cohort"], row["bridge"]].append(row)
    groups = []
    orders = {"codex": 0, "claude-code": 1, "dsh": 2}
    for (cohort, bridge), rows in sorted(by_group.items(), key=lambda item: (item[0][0] != "study", item[0])):
        rows.sort(key=lambda r: (orders.get(r["agent"], 9), r["ifc"]))
        ready = [r for r in rows if r["status"] in {"ok", "partial_geometry"}]
        print(f"{bridge} / {cohort} ({len(ready)} IFC)", flush=True)
        group = {"bridge": bridge, "cohort": cohort, "runs": [], "missing": [
            {"agent": r["agent"], "status": r["status"]} for r in rows if r not in ready]}
        for r in ready:
            group["runs"].append({
                "agent": r["agent"], "status": r["status"],
                **{scope: {k: float(r[f"{scope}_{k}"]) for k in METRICS}
                   for scope in ("crop", "common") if r.get(f"{scope}_rmse_m")},
            })
        if ready:
            paths = [source.parent / f"{source.stem}_crops" / (Path(r["ifc"]).stem + ".ply") for r in ready]
            if all(p.is_file() for p in paths):
                matching = ("cloud", "scan_sha256", "scan_unit", "scan_stride")
                if any(len({r.get(k) for r in ready}) > 1 for k in matching):
                    raise ValueError(f"Runs for {bridge} do not share the same scan and scan settings")
                crops = [open_crop(p, int(r["crop_points"])) for p, r in zip(paths, ready)]
                group.update(group_clouds(args, ready, crops))
        groups.append(group)
    if not groups:
        parser.error("No evaluation rows found")
    template = Path(__file__).with_name("c2m_dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(groups, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    pending.write_text(template.replace("__C2M_DATA__", payload), encoding="utf-8")
    pending.replace(output)
    print(output, flush=True)
    if args.open:
        webbrowser.open(output.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
