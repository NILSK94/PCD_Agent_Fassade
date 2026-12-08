"""Measure scan-to-IFC distances in two input folders."""
from __future__ import annotations

import argparse
import csv
import ctypes
import itertools
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np

from .. import streaming
from .evaluator import _union
from .io import load_ifc_components
from .metrics import obb, point_to_mesh, triangle_areas

ROOT = Path(__file__).resolve().parents[2]
SCANS = "01_pointclouds"
MODELS = "02_ifc"
BATCH = 131_072
LIMITS_MM = (20, 50, 100)


def experiment_folders(results=None):
    """data/results/<experiment>/c2m folders that have a pairs.csv (written by results_export)."""
    results = Path(results) if results else ROOT / "data" / "results"
    return sorted(p.parent for p in results.glob("*/c2m/pairs.csv"))


def load_accelerator(path):
    library = ctypes.CDLL(str(path.resolve()))
    points = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    mask = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    library.c2m_crop.argtypes = [points, ctypes.c_int, points, ctypes.c_int, mask]
    library.c2m_distances.argtypes = [points, ctypes.c_int, points, ctypes.c_int, points]
    library.c2m_crop.restype = library.c2m_distances.restype = None
    return library


def scan_blocks(path):
    if path.suffix.lower() == ".npy":
        scan = np.load(path, mmap_mode="r", allow_pickle=False)
        if scan.ndim != 2 or scan.shape[1] < 3:
            raise ValueError(f"Expected an N×3 coordinate array: {path}")
        for i in range(0, len(scan), BATCH):
            yield scan[i:i+BATCH, :3]
    elif path.suffix.lower() in {".txt", ".xyz"}:
        with path.open("rb") as stream:
            lines = (line for line in stream if line.strip() and not line.lstrip().startswith(b"#"))
            while batch := list(itertools.islice(lines, BATCH)):
                yield np.loadtxt(batch, usecols=(0, 1, 2), ndmin=2)
    else:
        for xyz, _ in streaming._blocks(streaming.probe(path), BATCH):
            yield xyz


def collect_pairs(folder):
    manifest = folder / "pairs.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    clouds = {}
    for path in sorted((folder / SCANS).iterdir()):
        if path.is_file() and path.suffix.lower() in streaming.SUPPORTED | {".npy"}:
            key = path.stem.casefold()
            if key in clouds:
                raise ValueError(f"Ambiguous scan name: {path.stem}")
            clouds[key] = path
    rows = []
    for path in sorted((folder / MODELS).iterdir()):
        if not path.is_file() or path.suffix.lower() != ".ifc":
            continue
        bridge, _, model = path.stem.partition("__")
        scan = clouds.get(bridge.casefold())
        rows.append({"bridge": bridge, "agent": model, "cohort": "folder",
                     "cloud": scan.relative_to(folder).as_posix() if scan else "",
                     "ifc": path.relative_to(folder).as_posix(),
                     "status": "ready" if scan else "no_cloud"})
    return rows


class DistanceSummary:
    def __init__(self):
        self.count = 0
        self.squared = 0.0
        self.total = 0.0
        self.maximum = 0.0
        self.within = [0] * len(LIMITS_MM)

    def add(self, distances):
        if len(distances):
            self.count += len(distances)
            self.squared += float(np.sum(np.square(distances)))
            self.total += float(distances.sum())
            self.maximum = max(self.maximum, float(distances.max()))
            for k, mm in enumerate(LIMITS_MM):
                self.within[k] += int(np.count_nonzero(distances <= mm / 1000))

    def columns(self, prefix, total_points):
        n = self.count
        return {
            f"{prefix}_points": n,
            f"{prefix}_scan_pct": 100*n/total_points if total_points else None,
            f"{prefix}_rmse_m": math.sqrt(self.squared/n) if n else None,
            f"{prefix}_mean_m": self.total/n if n else None,
            f"{prefix}_max_m": self.maximum if n else None,
            **{f"{prefix}_within_{mm}mm_pct": 100*num/n if n else None
               for mm, num in zip(LIMITS_MM, self.within)},
        }


# Whole-cloud subsets (no crop): what CloudCompare's cloud-to-mesh distance gives for the same scan and IFC.
SUBSETS_CM = (0.1, 0.5, 1, 2, 3, 4, 5, 10, 20, 50, 100)


def subset_table(distances_m):
    """One row per subset 'All points' and 'd < X cm' (strict); statistics in cm, std = population std (as CloudCompare)."""
    d = np.asarray(distances_m, dtype=np.float64) * 100.0
    total = len(d)
    rows = []
    for label, limit in [("All points", None)] + [(f"d < {c:g} cm", c) for c in SUBSETS_CM]:
        s = d if limit is None else d[d < limit]
        n = len(s)
        rows.append({"subset": label, "threshold_cm": limit, "points": n, "share_pct": 100*n/total if total else None,
                     "rmse_cm": float(np.sqrt(np.mean(s*s))) if n else None, "mean_cm": float(s.mean()) if n else None,
                     "std_cm": float(s.std()) if n else None, "median_cm": float(np.median(s)) if n else None,
                     "max_cm": float(s.max()) if n else None})
    return rows


class Model:
    def __init__(self, path, margin, include_terrain, accelerator):
        classes = () if include_terrain else ("IfcGeographicElement",)
        model = load_ifc_components(path, exclude_classes=classes)
        components = []
        for part in model["components"]:
            faces = part["faces"][triangle_areas(part["vertices"], part["faces"]) > 5e-13]
            if len(faces):
                components.append({**part, "faces": faces})
        if not components:
            raise ValueError("No usable physical IFC triangles")
        self.vertices, self.faces, _ = _union(components)
        self.origin = self.vertices[self.faces[0, 0]].copy()
        self.vertices -= self.origin
        boxes = []
        for part in components:
            mesh = part["vertices"][np.unique(part["faces"])]
            frame = obb(mesh)
            if frame is None:
                centre = (mesh.min(axis=0) + mesh.max(axis=0)) / 2
                axes, extents = np.eye(3), np.ptp(mesh, axis=0)
            else:
                centre, axes, extents = frame["centre"], frame["axes"], frame["extents"]
            half = extents / 2 + margin
            world_half = half @ np.abs(axes)
            boxes.append(np.r_[centre - world_half - 1e-9, centre + world_half + 1e-9,
                                centre, half, axes.ravel()])
        self.boxes = np.asarray(sorted(boxes, key=lambda box: np.prod(box[9:12]), reverse=True))
        self.triangles = self.vertices[self.faces]
        self.accelerator = accelerator
        self.schema = model["schema"]
        self.component_count = len(components)
        self.failures = len(model["failures"]) + len(model["components"]) - len(components)
        self.crop, self.common = DistanceSummary(), DistanceSummary()
        self.full = []

    def mask(self, points):
        if self.accelerator is not None:
            mask = np.empty(len(points), dtype=np.uint8)
            self.accelerator.c2m_crop(np.ascontiguousarray(points), len(points), self.boxes, len(self.boxes), mask)
            return mask.view(np.bool_)
        keep = np.zeros(len(points), dtype=bool)
        chunk_min, chunk_max = points.min(axis=0), points.max(axis=0)
        for box in self.boxes:
            lo, hi, centre, half = box[:12].reshape(4, 3)
            if np.any(chunk_min > hi) or np.any(chunk_max < lo):
                continue
            candidates = np.flatnonzero(~keep & np.all((points >= lo) & (points <= hi), axis=1))
            local = (points[candidates] - centre) @ box[12:].reshape(3, 3).T
            keep[candidates] = np.all(np.abs(local) <= half + 1e-9, axis=1)
        return keep

    def distances(self, points):
        if not len(points):
            return np.empty(0)
        local = points - self.origin
        if self.accelerator is not None:
            out = np.empty(len(local))
            self.accelerator.c2m_distances(local, len(local), self.triangles, len(self.triangles), out)
            return out
        return point_to_mesh(local, self.vertices, self.faces)


class CropFile:
    """Stream the crop as an XYZ + C2M binary PLY for visual inspection."""
    def __init__(self, path, stack):
        self.target = path
        self.temporary = path.with_suffix(".ply.tmp")
        self.file = stack.enter_context(self.temporary.open("w+b"))
        self.file.write(b"ply\nformat binary_little_endian 1.0\nelement vertex ")
        self.count_pos = self.file.tell()
        self.file.write(b"00000000000000000000\nproperty double x\nproperty double y\n"
                        b"property double z\nproperty double c2m_m\nend_header\n")

    def append(self, points, distances):
        self.file.write(np.column_stack((points, distances)).astype("<f8", copy=False).tobytes())

    def finish(self, n):
        self.file.seek(self.count_pos)
        self.file.write(f"{n:020d}".encode("ascii"))
        self.file.close()
        self.temporary.replace(self.target)


def evaluate_group(folder, rows, args):
    models = []
    for row in rows:
        try:
            model = Model(folder / row["ifc"], args.margin, args.include_terrain, args.accelerator)
            row.update(ifc_schema=model.schema, components=model.component_count, geometry_failures=model.failures)
            models.append((row, model))
        except (ValueError, OSError, RuntimeError) as exc:
            row.update(status="error", message=str(exc))
    if not models:
        return
    # A failed model would change the common region, so leave that metric empty.
    common_valid = len(models) == len(rows) and len(models) > 1
    total = visited = 0
    last_log = monotonic()
    with ExitStack() as stack:
        crops = {}
        if args.write_crops:
            dest = args.output.parent / f"{args.output.stem}_crops"
            dest.mkdir(parents=True, exist_ok=True)
            for row, _ in models:
                crops[row["ifc"]] = CropFile(dest / (Path(row["ifc"]).stem + ".ply"), stack)
        for block in scan_blocks(folder / rows[0]["cloud"]):
            first = -visited % args.stride
            visited += len(block)
            points = np.asarray(block[first::args.stride], dtype=float) * args.unit_scale
            points = points[np.isfinite(points).all(axis=1)]
            total += len(points)
            if not len(points):
                continue
            masks = [model.mask(points) for _, model in models]
            shared = np.logical_and.reduce(masks) if common_valid else None
            for (row, model), mask in zip(models, masks):
                cropped = points[mask]
                every = model.distances(points)      # whole cloud (CloudCompare cloud-to-mesh); the crop is a subset
                if not np.isfinite(every).all():
                    raise ValueError(f"Nonfinite point-to-triangle distances: {row['ifc']}")
                model.full.append(every.astype(np.float32))
                distances = every[mask]
                model.crop.add(distances)
                if shared is not None:
                    model.common.add(distances[shared[mask]])
                if row["ifc"] in crops:
                    crops[row["ifc"]].append(cropped, distances)
            if monotonic() - last_log >= 20:
                print(f"  {visited:,} scan points read", flush=True)
                last_log = monotonic()
        for row, model in models:
            status = "no_overlap" if not model.crop.count else "partial_geometry" if model.failures else "ok"
            row.update(status=status, scan_points=visited, evaluated_scan_points=total,
                       **model.crop.columns("crop", total))
            if common_valid:
                row.update(**model.common.columns("common", total))
            if row["ifc"] in crops:
                crops[row["ifc"]].finish(model.crop.count)
            if model.full:
                row["_subsets"] = subset_table(np.concatenate(model.full))
                model.full = []


def write_subsets(path, rows):
    """c2m_subsets.csv: the whole-cloud subset table (CloudCompare-reproducible) for every evaluated IFC."""
    out = [{"bridge": r.get("bridge"), "agent": r.get("agent"), "cohort": r.get("cohort"), "run_id": r.get("run_id"),
            "cloud": r.get("cloud"), "ifc": r.get("ifc"), "terrain_included": r.get("terrain_included"), **s}
           for r in rows for s in r.get("_subsets") or []]
    if out:
        write_table(path, out)


def write_table(path, rows):
    rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
    fields = list(dict.fromkeys(field for row in rows for field in row))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=None,
                        help="folder with pairs.csv or 01_pointclouds/02_ifc; default: every data/results/<experiment>/c2m")
    parser.add_argument("--output", type=Path, help="CSV path; default: c2m_results.csv in the input folder")
    parser.add_argument("--margin", type=float, default=0.30, help="Expand each oriented component box by this many metres")
    parser.add_argument("--scan-unit", choices=("m", "cm", "mm"), default="m")
    parser.add_argument("--include-terrain", action="store_true", help="Include IFC geographic elements")
    parser.add_argument("--write-crops", action="store_true", help="Export cropped clouds as PLY with a C2M scalar in metres")
    parser.add_argument("--bridge", action="append", help="Evaluate only this scan name; may be repeated")
    parser.add_argument("--stride", type=int, default=1, help="Diagnostic subsampling; 1 evaluates all points")
    parser.add_argument("--accelerator", type=Path, help="Optional path to the compiled C2M library")
    args = parser.parse_args(argv)
    if args.folder is None:
        folders = experiment_folders()
        if not folders:
            parser.error("no data/results/<experiment>/c2m/pairs.csv - run python -m scanbim.evaluation.results_export first")
        codes = [main([str(f), *(argv if argv is not None else __import__("sys").argv[1:])]) for f in folders]
        return max(codes)
    if args.stride < 1 or not math.isfinite(args.margin) or args.margin < 0:
        parser.error("stride must be >= 1 and margin must be finite and >= 0")
    args.unit_scale = {"m": 1.0, "cm": 0.01, "mm": 0.001}[args.scan_unit]
    args.folder = args.folder.resolve()
    default_accelerator = ROOT / "build/c2m/c2m_native.dll"
    accelerator_path = args.accelerator or (default_accelerator if default_accelerator.is_file() else None)
    try:
        args.accelerator = load_accelerator(accelerator_path) if accelerator_path else None
    except OSError as exc:
        parser.error(f"Could not load the C2M accelerator: {exc}")
    print("Distance engine: " + ("C++ BVH" if args.accelerator else "ScanBIM NumPy"), flush=True)
    filename = "c2m_results.csv" if args.stride == 1 else f"c2m_preview_stride{args.stride}.csv"
    args.output = args.output or args.folder / filename
    rows = collect_pairs(args.folder)
    rows = [row for row in rows if not args.bridge or row["bridge"] in args.bridge]
    if not rows:
        parser.error("No IFC/scan pairs found")
    groups = defaultdict(list)
    for row in rows:
        row.update(crop_margin_m=args.margin, terrain_included=args.include_terrain,
                   crop_strategy="component_obb_union", scan_unit=args.scan_unit, scan_stride=args.stride,
                   distance_engine="cpp_bvh" if args.accelerator else "scanbim_numpy")
        if row["status"] == "ready":
            groups[row["cloud"], row["cohort"]].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_table(args.output, rows)
    for i, ((cloud, cohort), group) in enumerate(groups.items(), 1):
        print(f"[{i}/{len(groups)}] {cloud} / {cohort} ({len(group)} IFCs)", flush=True)
        try:
            evaluate_group(args.folder, group, args)
        except (ValueError, OSError, RuntimeError) as exc:
            for row in group:
                row.update(status="error", message=str(exc))
        write_table(args.output, rows)
        write_subsets(args.output.with_name(args.output.stem.replace("c2m_results", "c2m_subsets") + ".csv"), rows)
    print(args.output.resolve())
    return int(any(row["status"] not in {"ok", "partial_geometry", "no_ifc"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
