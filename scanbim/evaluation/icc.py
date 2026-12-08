"""Run the ifc_cloud_compare CLI (Rust, CloudCompare-equivalent cloud-to-mesh) for every scan/IFC pair.

The result ``<folder>/icc_subsets.csv`` is the reference table for RQ1 in the evaluation monitor: per IFC the
statistics over the whole point cloud for "All points" and "d < X cm" (strict), exactly as icc_cli prints them.

    Evaluation.bat rmse [--all]       (every data/results/<experiment>/c2m)

Pairs come from ``<folder>/pairs.csv`` (written by ``python -m scanbim.evaluation.results_export``): the IFC from
``../ifc`` and the original point cloud in ``datasets_incoming``. ``--clouds`` adds folders that are searched by
name (``<bridge>.ply/.las/...``) when a pair has no cloud. Pairs already in icc_subsets.csv with an unchanged IFC
are skipped (``--all`` recomputes everything).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS_CM = "0.1,0.5,1,2,3,4,5,10,20,50,100"
DEFAULT_ICC = Path.home() / "Desktop" / "Neuer Ordner" / "ifc_cloud_compare" / "target" / "release" / "icc_cli.exe"
CLOUD_EXT = (".ply", ".las", ".laz", ".e57", ".xyz", ".txt", ".pts")
FIELDS = ["bridge", "agent", "cohort", "run_id", "ifc", "cloud", "cloud_file", "terrain_included", "engine", "ifc_mtime",
          "subset", "threshold_cm", "points", "share_pct", "rmse_cm", "mean_cm", "std_cm", "median_cm", "max_cm"]


def default_icc():
    """icc_cli from ICC_CLI or the default build folder; None if not installed."""
    exe = Path(os.environ.get("ICC_CLI", DEFAULT_ICC))
    return exe if exe.is_file() else None


def read_rows(path):
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def find_cloud(bridge, folders):
    for folder in folders:
        for ext in CLOUD_EXT:
            hits = sorted(Path(folder).rglob(f"{bridge}{ext}"))
            if hits:
                return hits[0]
        # file names with spaces ("Banwol Bridge_annotation.ply" -> bridge "Banwol_Bridge_annotation"); originals only
        hits = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in CLOUD_EXT and "_prepared" not in p.parts
                      and p.stem.replace(" ", "_") == bridge)
        if hits:
            return hits[0]
    return None


def parse_results(text):
    """icc_cli results.csv: 'Point cloud: ...' title, header, one row per subset (values in the chosen unit)."""
    rows = []
    for line in text.splitlines():
        cells = line.split(",")
        if len(cells) != 8 or cells[0] == "Subset" or not cells[1].strip().isdigit():
            continue
        label = cells[0].strip()
        thr = None if label == "All points" else float(label.split("<")[1].split()[0])
        num = lambda v: None if v.strip() in ("-", "") else float(v)  # noqa: E731
        rows.append({"subset": label, "threshold_cm": thr, "points": int(cells[1]), "share_pct": num(cells[2]),
                     "rmse_cm": num(cells[3]), "mean_cm": num(cells[4]), "std_cm": num(cells[5]),
                     "median_cm": num(cells[6]), "max_cm": num(cells[7])})
    return rows


def run_pair(icc, ifc, cloud, include_terrain):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(icc), "--ifc", str(ifc), "--cloud", str(cloud), "--unit", "cm", "--thresholds", THRESHOLDS_CM,
               "--out", tmp, "--views", "top", "--size", "16x16"]   # tiny render: we only need results.csv
        if not include_terrain:
            cmd.append("--no-terrain")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-400:])
        return parse_results((Path(tmp) / "results.csv").read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, default=None, help="C2M folder; default: every data/results/<experiment>/c2m")
    ap.add_argument("--clouds", action="append", type=Path, default=[], help="extra folders with point clouds (repeatable)")
    ap.add_argument("--icc", type=Path, default=Path(os.environ.get("ICC_CLI", DEFAULT_ICC)), help="path to icc_cli(.exe)")
    ap.add_argument("--include-terrain", action="store_true", help="do not pass --no-terrain")
    ap.add_argument("--all", action="store_true", help="recompute pairs that are already in icc_subsets.csv")
    args = ap.parse_args(argv)
    if not args.icc.is_file():
        ap.error(f"icc_cli not found: {args.icc} (use --icc or the ICC_CLI environment variable)")
    if args.folder is None:
        folders = sorted(p.parent for p in (ROOT / "data" / "results").glob("*/c2m/pairs.csv"))
        rest = [a for a in (argv if argv is not None else sys.argv[1:])]
        return max([main([str(f), *rest]) for f in folders] or [0])
    out_path = args.folder / "icc_subsets.csv"
    existing = [] if args.all else read_rows(out_path)
    done = {(r["run_id"], r["ifc"], r["ifc_mtime"]) for r in existing}
    pairs = [p for p in read_rows(args.folder / "pairs.csv") if p.get("ifc")]
    keep = {(p["run_id"], p["ifc"]) for p in pairs}
    rows = [r for r in existing if (r["run_id"], r["ifc"]) in keep]
    failed = 0
    for i, p in enumerate(pairs, 1):
        ifc = args.folder / p["ifc"]
        if not ifc.is_file():
            continue
        mtime = f"{ifc.stat().st_mtime:.0f}"
        if (p["run_id"], p["ifc"], mtime) in done:
            continue
        src = p.get("source_cloud") or p.get("cloud") or ""
        cloud = Path(src) if src and Path(src).suffix.lower() != ".npy" and Path(src).is_file() \
            else find_cloud(p["bridge"], args.clouds or [ROOT / "datasets_incoming"])
        if cloud is None:
            print(f"[{i}/{len(pairs)}] {p['ifc']}: no point cloud named {p['bridge']}.* in the --clouds folders", file=sys.stderr)
            failed += 1
            continue
        print(f"[{i}/{len(pairs)}] {p['ifc']}  <->  {cloud.name}", flush=True)
        try:
            table = run_pair(args.icc, ifc, cloud, args.include_terrain)
        except RuntimeError as error:
            print(f"   failed: {error}", file=sys.stderr)
            failed += 1
            continue
        rows = [r for r in rows if (r["run_id"], r["ifc"]) != (p["run_id"], p["ifc"])]
        rows += [{"bridge": p["bridge"], "agent": p.get("agent"), "cohort": p.get("cohort"), "run_id": p["run_id"], "ifc": p["ifc"],
                  "cloud": p.get("cloud"), "cloud_file": str(cloud), "terrain_included": args.include_terrain,
                  "engine": f"icc_cli ({args.icc.name})", "ifc_mtime": mtime, **t} for t in table]
        tmp = out_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out_path)
    print(out_path.resolve())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
