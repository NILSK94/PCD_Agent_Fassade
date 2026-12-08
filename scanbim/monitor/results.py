"""Results views of the monitor (paper evaluation): RQ1 geometric accuracy and RQ2 tool analysis.

Everything is derived deterministically from recorded data; nothing is typed in by hand:

* the run set is the curated study (``curation.py``): one *logical run* per bridge x model, a resumed run is
  merged with its continuations, superseded attempts are excluded;
* RQ1 reads ``<data>/results/<experiment>/c2m/icc_subsets.csv`` (ifc_cloud_compare CLI, ``Evaluation.bat rmse``),
  or, if that is missing, ``c2m_subsets.csv`` of the own C2M engine (``Evaluation.bat c2m``). Both hold, per IFC, the
  cloud-to-mesh distance statistics over the WHOLE scan (no crop, terrain elements excluded) for "All points"
  and the subsets "d < X cm" (strict, X = 0.1 ... 100 cm). This is what CloudCompare reports when the same scan
  and IFC are loaded and a cloud-to-mesh distance is computed (unsigned distance to the nearest triangle;
  std = population std). ``c2m_results.csv`` adds the crop-based figures (model crop = component OBBs + 0.30 m);
* RQ2 reads the scene journals and the tool catalogue of every part of a logical run.

Definitions (also repeated in the API output under ``definitions``):

* tool unit - a framework operation is its operation name (``section_stack``); an execution of agent-written
  code (run_experiment / run_plugin / call_custom_tool) is ``Own code · <method>``, the method being the
  primary algorithm family detected in the executed source (science.algorithms, fallback rules of
  knowledge.py);
* phase - taxonomy.PHASES for framework operations (measurement = "Measure", reconstruction = "Build", ...);
  agent code goes to the phase of its method's domain (IFC geometry -> Build, validation -> Validate,
  memory -> Plan, everything else -> Measure);
* provenance of a new program - ``versioned``: explicit new version of an existing tool id;
  ``iterated``: >= SIMILAR line similarity (difflib) to an earlier program of the same model in the same
  logical run; ``derived``: the same against a program of an earlier logical run of that model;
  ``new``: written without such a predecessor. ``reused``: an existing tool (repository/framework plugin)
  executed without a new version;
* technique - a library call / code pattern found in the executed program (evidence of a non-generic
  algorithm family, e.g. ``gaussian_filter``), counted per execution.
"""
from __future__ import annotations

import csv
import difflib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..research import taxonomy
from ..science.algorithms import WEAK
from .knowledge import DOMAIN_OF, FAMILY_LABEL, fallback_family

PHASES = [("observation", "Observe"), ("measurement", "Measure"), ("reconstruction", "Build"),
          ("validation", "Validate"), ("tool_development", "Tool development"), ("planning", "Plan & decide"),
          ("memory", "Read own results")]
PHASE_LABEL = dict(PHASES)
CHAIN_PHASES = ("observation", "measurement", "reconstruction", "validation")
DOMAIN_PHASE = {"modelling": "reconstruction", "validation": "validation", "memory": "planning"}
EXEC_OPS = {"run_plugin", "run_experiment", "call_custom_tool", "apply_method"}
SIMILAR = 0.6
MIOU_CM = (10, 50)                    # tolerances of the point-label mIoU (scanbim.evaluation.miou)
HEADLINE_CM = (100, 50, 10, 5)        # subsets shown in the RQ1 tables/charts (all subsets stay available)
PROVENANCE = [("new", "New (written from scratch)"), ("iterated", "Iterated in the same run"),
              ("derived", "Derived from an earlier run"), ("versioned", "New version of an existing tool"),
              ("reused", "Existing tool reused")]
HARNESS_NAMES = {"claude-code": "Claude Code", "codex": "Codex", "dsh": "DeepSeek Harness", "deepseek-harness": "DeepSeek Harness"}
GEOMETRY_METRICS = ([(f"rmse_lt{c}", f"RMSE d < {c} cm", "cm") for c in HEADLINE_CM] + [("rmse_all", "RMSE all points", "cm")]
                    + [(f"mean_lt{c}", f"Mean d < {c} cm", "cm") for c in HEADLINE_CM]
                    + [(f"share_lt{c}", f"Points d < {c} cm", "%") for c in HEADLINE_CM]
                    + [("crop_rmse_cm", "RMSE model crop (all crop points)", "cm"), ("crop_scan_pct", "Scan share in model crop", "%")]
                    + [(f"miou_lt{c}", f"mIoU point labels, tolerance {c} cm", "%") for c in MIOU_CM])
# labelled studies for the cross-study table (RQ1): group, sensor, experiment id. A study without results yet (Chun:
# run still to come) stays in the table as an empty row.
LABELLED_STUDIES = [("SemanticBridge", "MLS", "semanticbridge_mls"), ("SemanticBridge", "TLS", "semanticbridge_tls"),
                    ("Lee et al. (UAV)", "UAV LiDAR", "bridges_uav_lee"), ("Chun et al.", "TLS", "bridges_chun")]


# ---------------------------------------------------------------- labels
def model_label(model, harness=None):
    """'claude-code/claude-opus-5-5' -> 'Claude Opus 5.5' (no lookup table: works for new models)."""
    if not model:
        return HARNESS_NAMES.get(harness, harness or "unknown")
    name = model.split("/")[-1]
    out = []
    for part in re.split(r"[-_ ]+", name):
        if not part:
            continue
        if out and re.fullmatch(r"\d+", part) and re.fullmatch(r"[\d.]+", out[-1]):
            out[-1] += "." + part
        elif part.lower() in ("gpt", "glm", "llm"):
            out.append(part.upper())
        elif part.lower() == "deepseek":
            out.append("DeepSeek")
        else:
            out.append(part[:1].upper() + part[1:])
    return " ".join(out) or name


def short_label(label):
    return label.split(" ")[0] if label else label


def harness_key(h):
    return "dsh" if h in ("dsh", "deepseek-harness") else h


def _stats(values):
    xs = sorted(v for v in values if v is not None and isinstance(v, (int, float)) and math.isfinite(v))
    if not xs:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    n = len(xs)
    mean = sum(xs) / n
    median = xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else None
    return {"n": n, "mean": mean, "median": median, "std": std, "min": xs[0], "max": xs[-1]}


# ---------------------------------------------------------------- run set
def study_runs(monitor, experiment=None):
    """Logical study runs (primary run + continuations), each with its model."""
    from .knowledge import _provenance
    out = []
    for rid, rec in monitor.curation().items():
        if rec["role"] != "study" or (experiment and rec.get("experiment_id") != experiment):
            continue
        parts = [monitor.runs[p] for p in rec["parts"] if p in monitor.runs]
        if not parts:
            continue
        models = [_provenance(p.bundle)["model"] for p in parts]
        model = next((m for m in models if m), None)
        h = harness_key(rec.get("harness") or parts[0].bundle.harness)
        first = parts[0].bundle
        out.append({"run_id": rid, "parts": [p.bundle.run_id for p in parts], "bridge": rec.get("bridge") or first.dataset,
                    "experiment_id": rec.get("experiment_id"), "harness": h, "model": model or h,
                    "t0": first.journal[0].get("time") if first.journal else None, "flags": rec.get("flags") or []})
    out.sort(key=lambda r: (r["model"], r["t0"] or 0))
    models = sorted({r["model"] for r in out})
    for r in out:
        r["label"] = model_label(r["model"] if "/" in r["model"] else None, r["harness"])
    for m in models:                       # position in the model's bridge sequence, counted per study
        for exp in {x["experiment_id"] for x in out if x["model"] == m}:
            for k, r in enumerate(x for x in out if x["model"] == m and x["experiment_id"] == exp):
                r["order"] = k + 1
    return out


def model_list(runs):
    seen = {}
    for r in runs:
        seen.setdefault(r["model"], {"key": r["model"], "label": r["label"], "short": short_label(r["label"]),
                                     "harness": r["harness"], "harness_label": HARNESS_NAMES.get(r["harness"], r["harness"]),
                                     "runs": 0, "bridges": []})
        seen[r["model"]]["runs"] += 1
        seen[r["model"]]["bridges"].append(r["bridge"])
    return [seen[k] for k in sorted(seen)]


# ---------------------------------------------------------------- RQ1 geometry (C2M batch)
def read_csv(path):
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    except OSError:
        return []


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def c2m_folders(results_root):
    """Every experiment's C2M folder in data/results (a single folder is accepted as well)."""
    root = Path(results_root)
    return [root] if (root / "pairs.csv").is_file() else sorted(p.parent for p in root.glob("*/c2m/pairs.csv"))


def geometry(runs, results_root):
    folders = c2m_folders(results_root)
    # reference: icc_subsets.csv (ifc_cloud_compare, Rust CLI; Evaluation.bat rmse); fallback: c2m_subsets.csv (Evaluation.bat c2m)
    sources, table_rows, result_rows, miou = [], [], [], {}
    for folder in folders:
        icc = folder / "icc_subsets.csv"
        path = icc if icc.is_file() else folder / "c2m_subsets.csv"
        if path.is_file():
            sources.append(path)
            table_rows += read_csv(path)
        result_rows += read_csv(folder / "c2m_results.csv")
        for row in read_csv(folder / "miou.csv"):
            # headline variant: merged classes where the dataset defines them (SemanticBridge: Superstructure + Deck)
            miou[(row.get("run_id"), _num(row.get("tol_cm")))] = _num(row.get("miou_merged")) if row.get("miou_merged") else _num(row.get("miou"))
    engines = {"ifc_cloud_compare (icc_cli)" if p.name == "icc_subsets.csv" else "ScanBIM C2M engine (Evaluation.bat c2m)" for p in sources}
    engine = " + ".join(sorted(engines)) or "none"
    subsets_path = sources[0] if len(sources) == 1 else Path(results_root)
    subsets = defaultdict(list)
    for row in table_rows:
        subsets[(row.get("run_id"), row.get("ifc"))].append(
            {"subset": row["subset"], "threshold_cm": _num(row.get("threshold_cm")),
             **{k: _num(row.get(k)) for k in ("points", "share_pct", "rmse_cm", "mean_cm", "std_cm", "median_cm", "max_cm")}})
    by_run = defaultdict(list)
    for row in result_rows:
        by_run[row.get("run_id")].append(row)
    pairs = [row for folder in folders for row in read_csv(folder / "pairs.csv")]
    original = {row.get("run_id"): row.get("source_cloud") or row.get("cloud") for row in pairs}   # file in datasets_incoming
    meshes = {row.get("run_id"): row.get("mesh") for row in pairs}
    # runs without an own C2M row (no c2m_results.csv in that study, or newer runs): the pairs alone identify the IFC
    for row in pairs:
        if row.get("run_id") not in by_run and row.get("ifc"):
            by_run[row.get("run_id")].append({**row, "status": "ok"})
    rows = []
    for r in runs:
        hit = next((row for p in reversed(r["parts"]) for row in by_run.get(p, []) if row.get("status") in ("ok", "partial_geometry")), None)
        table = subsets.get((hit.get("run_id"), hit.get("ifc"))) if hit else None
        out = {"run_id": r["run_id"], "bridge": r["bridge"], "model": r["model"], "label": r["label"], "in_c2m": bool(table)}
        if hit:
            crop = _num(hit.get("crop_rmse_m"))
            out.update(ifc=hit.get("ifc"), cloud=original.get(hit.get("run_id")) or hit.get("cloud"), mesh=(meshes.get(hit.get("run_id")) or "").replace("../", ""), ifc_source=hit.get("ifc_source"), components=_num(hit.get("components")),
                       terrain_included=hit.get("terrain_included"), crop_rmse_cm=crop * 100 if crop is not None else None,
                       crop_scan_pct=(_num(hit.get("crop_scan_pct")) or 0) / 100 if hit.get("crop_scan_pct") else None)
        for c in MIOU_CM:
            out[f"miou_lt{c}"] = miou.get((hit.get("run_id"), float(c))) if hit else None
        if table:
            out["subsets"] = table
            by = {t["threshold_cm"]: t for t in table}
            allp = next(t for t in table if t["threshold_cm"] is None)
            out.update(rmse_all=allp["rmse_cm"], points_all=allp["points"])
            for c in HEADLINE_CM:
                t = by.get(float(c)) or {}
                out[f"rmse_lt{c}"], out[f"mean_lt{c}"] = t.get("rmse_cm"), t.get("mean_cm")
                out[f"share_lt{c}"] = t["share_pct"] / 100 if t.get("share_pct") is not None else None
        rows.append(out)
    models = sorted({r["model"] for r in runs})
    summary = {m: {k: _stats([x.get(k) for x in rows if x["model"] == m and x["in_c2m"]]) for k, _, _ in GEOMETRY_METRICS}
               for m in models}
    bridges = sorted({r["bridge"] for r in runs})
    wins = {}
    for c in HEADLINE_CM:
        w = Counter()
        for b in bridges:
            vals = [(x[f"rmse_lt{c}"], x["model"]) for x in rows if x["bridge"] == b and x.get(f"rmse_lt{c}") is not None]
            if len(vals) > 1:
                w[min(vals)[1]] += 1
        wins[c] = dict(w)
    return {"source": str(subsets_path), "engine": engine, "available": bool(subsets),
            "csv_mtime": max((p.stat().st_mtime for p in sources), default=None),
            "rows": rows, "summary": summary, "bridges": bridges, "headline_cm": list(HEADLINE_CM),
            "metrics": [{"key": k, "label": lab, "unit": u} for k, lab, u in GEOMETRY_METRICS],
            "best_on_bridges": wins, "missing": [x["run_id"] for x in rows if not x["in_c2m"]],
            "has_miou": any(x.get("miou_lt10") is not None for x in rows), "miou_cm": list(MIOU_CM)}


def labelled_overview(results_root):
    """mIoU and RMSE per labelled study and agent (all studies, independent of the selected one).

    mIoU: data/results/<exp>/c2m/miou.csv (headline variant as in geometry()); RMSE: icc_subsets.csv (d < 50 / 100 cm).
    Statistics over the study cohort, one value per bridge and agent."""
    root = Path(results_root)
    out = []
    for group, sensor, exp in LABELLED_STUDIES:
        folder = root / exp / "c2m"
        vals = defaultdict(lambda: defaultdict(list))
        bridges = set()
        for row in read_csv(folder / "miou.csv"):
            if row.get("cohort") != "study":
                continue
            v = _num(row.get("miou_merged")) if row.get("miou_merged") else _num(row.get("miou"))
            vals[harness_key(row.get("agent"))][f"miou_lt{_num(row.get('tol_cm')):.0f}"].append(v)
            bridges.add(row.get("bridge"))
            if row.get("miou_merged"):
                vals[harness_key(row.get("agent"))]["_merged"].append(1)
        for row in read_csv(folder / "icc_subsets.csv"):
            t = _num(row.get("threshold_cm"))
            if row.get("cohort") == "study" and t in (50.0, 100.0):
                vals[harness_key(row.get("agent"))][f"rmse_lt{t:.0f}"].append(_num(row.get("rmse_cm")))
        agents = {a: {k: _stats(v) for k, v in d.items() if not k.startswith("_")} for a, d in vals.items()}
        out.append({"group": group, "sensor": sensor, "experiment": exp, "bridges": len(bridges), "agents": agents,
                    "merged_classes": any(d.get("_merged") for d in vals.values()),
                    "pending": not (folder / "miou.csv").is_file()})
    return out


# ---------------------------------------------------------------- RQ2 tools: per part
def _family(row):
    fam = row.get("primary_family") or "unclassified"
    if fam == "unclassified":
        fam, _ = fallback_family(row.get("_code"), row.get("name") or "")
    return fam


def method_label(fam):
    return FAMILY_LABEL.get(fam, fam.replace("_", " ").capitalize())


# pattern hits that are plain domain words (variable/function naming), not algorithm or library calls
NAMING_ONLY = {"faces", "station", "grade", "slope", "section", "slice", "schnitt", "profile", "outline", "contour", "normal",
               "plane", "label", "deck", "pier", "girder", "bearing", "abutment", "kappe", "lager", "pfeiler", "traeger",
               "contact", "adjacen", "mesh", "segment", "classif", "semantic", "circle", "cylinder", "fit_", "gradient",
               "diff", "neigung", "extru", "sweep", "residual", "deviation", "rms", "colors", "overlays", "smooth",
               "triangulat", "marching", "abweich", "label_", "class_", "concave", "voxel", "downsampl"}


def _techniques(row):
    """Library calls / algorithm patterns in the program (evidence of non-generic families), e.g. gaussian_filter."""
    try:
        ev = json.loads(row.get("family_evidence") or "{}")
    except ValueError:
        return []
    hits = {hit.lower() for fam, hs in ev.items() if fam not in WEAK for hit in hs}
    hits = {h for h in hits if len(h) > 2 and h not in NAMING_ONLY}
    return sorted(h for h in hits if not any(h != o and h in o for o in hits))   # kdtree inside ckdtree -> keep ckdtree


def part_tools(monitor, run):
    """Per part of a logical run: tool calls (unit, phase) in order and the agent's programs (cached per run)."""
    rid = run.bundle.run_id
    tl = monitor.timeline(rid)
    monitor.analysis(rid)              # fills run.catalogue / run.executions
    key = (len(tl["events"]), len(getattr(run, "catalogue", None) or []))
    cached = getattr(run, "results_tools", None)
    if cached and cached[0] == key:
        return cached[1]
    catalogue = getattr(run, "catalogue", None) or []
    by_version = {(c["tool_id"], c["version"]): c for c in catalogue}
    by_event = {x["event_id"]: x for x in getattr(run, "executions", None) or []}
    calls = []
    for e in sorted((e for e in tl["events"] if e["lane"] != "human"), key=lambda e: e["t0"]):
        op = e["op"]
        if op in EXEC_OPS:
            x = by_event.get(e["id"])
            row = by_version.get((x["plugin_id"], x["version"])) if x else None
            if row is None:
                calls.append({"unit": "Own code · unresolved", "phase": "measurement", "own": True, "t": e["t1"], "ok": e["status"] == "ok",
                              "tool": None, "techniques": []})
                continue
            fam = _family(row)
            phase = DOMAIN_PHASE.get(DOMAIN_OF.get(fam, "unclassified"), "measurement")
            calls.append({"unit": f"Own code · {method_label(fam)}", "phase": phase, "own": True, "t": e["t1"], "ok": bool(x["ok"]),
                          "tool": f"{row['tool_id']}@{row['version']}", "techniques": _techniques(row), "family": fam})
        else:
            phase = taxonomy.phase(op)
            if phase not in PHASE_LABEL:
                continue
            call = {"unit": op, "phase": phase, "own": False, "t": e["t1"], "ok": e["status"] == "ok"}
            if op == "request_view":
                call["view"] = _view_of(e.get("inputs") or "")
            calls.append(call)
    programs = []
    for c in catalogue:
        if not c["executions"] and not c["created_in_run"]:
            continue
        programs.append({"tool": f"{c['tool_id']}@{c['version']}", "tool_id": c["tool_id"], "name": c.get("name") or c["tool_id"],
                         "origin": c["origin"], "created": bool(c["created_in_run"]), "ad_hoc": bool(c["ad_hoc_experiment"]),
                         "created_by": c.get("created_by_tool"), "time": c.get("first_time"), "executions": c["executions"],
                         "successes": c["successes"], "family": _family(c), "lines": c.get("code_lines"),
                         "code": c.get("_code") or "", "run_id": rid})
    out = {"calls": calls, "programs": programs}
    run.results_tools = (key, out)
    return out


def _view_of(inputs):
    """Camera of a request_view call from its (possibly truncated) JSON inputs: mode, projection, direction class."""
    def vec(key):
        m = re.search(rf'"{key}"\s*:\s*\[\s*([-0-9.eE]+)\s*,\s*([-0-9.eE]+)\s*,\s*([-0-9.eE]+)\s*\]', inputs)
        return [float(v) for v in m.groups()] if m else None
    mode = re.search(r'"mode"\s*:\s*"([^"]+)"', inputs)
    proj = re.search(r'"projection"\s*:\s*"([^"]+)"', inputs)
    pos, tgt = vec("position"), vec("target")
    direction = None
    if pos and tgt:
        d = np.subtract(tgt, pos)
        n = float(np.linalg.norm(d))
        if n > 0:
            z = abs(d[2]) / n
            direction = "top view" if z > 0.9 else "elevation" if z < 0.26 else "oblique"
    preset = re.search(r'"(?:preset|view)"\s*:\s*"([^"]+)"', inputs)
    return {"mode": mode.group(1) if mode else None, "projection": proj.group(1) if proj else None,
            "direction": direction or (preset.group(1) if preset else None)}


# ---------------------------------------------------------------- phase overview (Observe, Plan, Build, Validate)
GERMAN_WORDS = ("traeger", "träger", "stuetze", "stütze", "widerlager", "kappe", "gelaender", "geländer", "fahrbahn", "ueberbau",
                "überbau", "lager", "achse", "pfeiler", "gelaende", "gelände", "fluegel", "flügel", "platte", "wand", "bruecke",
                "brücke", "kammer", "rahmen", "fundament", "boeschung", "böschung", "links", "rechts")
ENGLISH_WORDS = ("girder", "pier", "abutment", "deck", "railing", "column", "cap", "bearing", "diaphragm", "wall", "slab", "terrain",
                 "beam", "barrier", "guardrail", "parapet", "footing", "wing", "shaft", "edge", "north", "south", "east", "west", "left", "right")
_IFC_CACHE = {}


def _ifc_elements(path):
    """(class, predefined type, name) of every IfcElement of a final model (cached by path + mtime)."""
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return None
    if key not in _IFC_CACHE:
        try:
            import ifcopenshell
            model = ifcopenshell.open(str(path))
            _IFC_CACHE[key] = [(e.is_a(), str(getattr(e, "PredefinedType", None) or ""), e.Name or "") for e in model.by_type("IfcElement")]
        except Exception:
            _IFC_CACHE[key] = None
    return _IFC_CACHE[key]


def _name_language(name):
    """German, English, German + English (e.g. 'Kappe links (edge cap)') or other, from a fixed list of bridge terms."""
    low = name.lower()
    de = any(w in low for w in GERMAN_WORDS)
    en = any(re.search(rf"\b{w}", low) for w in ENGLISH_WORDS)
    return "German + English" if de and en else "German" if de else "English" if en else "other"


def phase_overview(monitor, runs):
    """Plain per-model figures of the phases besides Measure, computed from the run logs and the final IFC files."""
    models = sorted({r["model"] for r in runs})
    pairs = {}
    for folder in c2m_folders(monitor.data / "results"):
        for row in read_csv(folder / "pairs.csv"):
            if row.get("ifc"):
                pairs[row.get("run_id")] = (folder / row["ifc"]).resolve()
    per = {m: [] for m in models}
    for r in runs:
        calls = []
        for pid in r["parts"]:
            run = monitor.runs.get(pid)
            if run is not None:
                calls += part_tools(monitor, run)["calls"]
        ifc = next((pairs[p] for p in reversed(r["parts"]) if p in pairs), None)
        first_build = next((i for i, c in enumerate(calls) if c["phase"] == "reconstruction"), len(calls))
        first_plan = next((i for i, c in enumerate(calls) if c["unit"] == "update_reconstruction_plan"), None)
        views = [c for c in calls if c["unit"] == "request_view"]
        per[r["model"]].append({
            "views": views, "views_before_build": sum(1 for c in calls[:first_build] if c["unit"] == "request_view"),
            "plan_updates": sum(1 for c in calls if c["unit"] == "update_reconstruction_plan"),
            "decisions": sum(1 for c in calls if c["unit"] == "record_decision"),
            "plan_before_build": first_plan is not None and first_plan < first_build,
            "build_calls": sum(1 for c in calls if c["phase"] == "reconstruction"),
            "build_own": sum(1 for c in calls if c["phase"] == "reconstruction" and c["own"]),
            "validate_calls": sum(1 for c in calls if c["phase"] == "validation"),
            "elements": _ifc_elements(ifc) if ifc else None})

    def med(xs):
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None

    def shares(counter):
        tot = sum(counter.values()) or 1
        return {k: v / tot for k, v in counter.most_common()}
    out = {"models": models, "observe": {}, "plan": {}, "build": {}, "validate": {}, "ifc_classes": [], "names": {}}
    classes = defaultdict(lambda: {m: {"bridges": 0, "elements": 0} for m in models})
    for m in models:
        rs = per[m]
        n = len(rs)
        v = [c["view"] for x in rs for c in x["views"] if c.get("view")]
        out["observe"][m] = {"bridges": n, "views_per_bridge": med([len(x["views"]) for x in rs]),
                             "views_before_build": med([x["views_before_build"] for x in rs]),
                             "bridges_with_views": sum(1 for x in rs if x["views"]),
                             "mode": shares(Counter(x["mode"] or "default" for x in v)),
                             "direction": shares(Counter(x["direction"] or "n/a" for x in v)),
                             "projection": shares(Counter(x["projection"] or "default" for x in v))}
        out["plan"][m] = {"bridges": n, "bridges_with_plan": sum(1 for x in rs if x["plan_updates"]),
                          "plan_before_build": sum(1 for x in rs if x["plan_before_build"]),
                          "plan_updates_per_bridge": med([x["plan_updates"] for x in rs]),
                          "decisions_per_bridge": med([x["decisions"] for x in rs]),
                          "bridges_with_decisions": sum(1 for x in rs if x["decisions"])}
        el = [x["elements"] for x in rs if x["elements"] is not None]
        own = sum(x["build_own"] for x in rs)
        tot = sum(x["build_calls"] for x in rs)
        out["build"][m] = {"bridges": n, "bridges_with_ifc": len(el), "build_calls_per_bridge": med([x["build_calls"] for x in rs]),
                           "own_code_share": own / tot if tot else None, "elements_per_bridge": med([len(e) for e in el]),
                           "classes_per_bridge": med([len({c for c, _, _ in e}) for e in el])}
        out["validate"][m] = {"bridges": n, "bridges_with_validation": sum(1 for x in rs if x["validate_calls"]),
                              "validation_calls_per_bridge": med([x["validate_calls"] for x in rs])}
        lang = Counter(_name_language(nm) for e in el for _, _, nm in e)
        out["names"][m] = {"language": shares(lang), "elements": sum(lang.values()),
                           "examples": [nm for e in el[:2] for _, _, nm in e[:4]]}
        for e in el:
            for c, k in Counter(c for c, _, _ in e).items():
                classes[c][m]["bridges"] += 1
                classes[c][m]["elements"] += k
    out["ifc_classes"] = sorted(({"class": c, "models": v} for c, v in classes.items()),
                                key=lambda x: -sum(y["elements"] for y in x["models"].values()))
    sets = {m: Counter({c: 1 for c, v in classes.items() if v[m]["bridges"]}) for m in models}
    out["class_jaccard"] = {f"{a}|{b}": _jaccard(sets[a], sets[b]) for i, a in enumerate(models) for b in models[i + 1:]}
    return out


# ---------------------------------------------------------------- provenance of programs (code lineage)
def _similarity(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if sm.real_quick_ratio() < SIMILAR or sm.quick_ratio() < SIMILAR:
        return 0.0
    return sm.ratio()


def classify_programs(programs):
    """programs: chronological list of dicts with model, logical run, code, origin, created. Adds 'provenance' and 'parent'."""
    history = defaultdict(list)   # model -> [(lines, program)]
    for p in sorted(programs, key=lambda p: p.get("time") or 0):
        if not p["created"]:
            p["provenance"] = "reused"
            continue
        lines = [ln.strip() for ln in (p["code"] or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if p["origin"] in ("agent_modified", "agent_adapted"):
            p["provenance"], p["parent"], p["similarity"] = "versioned", p["tool_id"], 1.0
        else:
            best, parent = 0.0, None
            if len(lines) >= 3:
                for other_lines, other in history[p["model"]]:
                    s = _similarity(lines, other_lines)
                    if s > best:
                        best, parent = s, other
            if parent is not None and best >= SIMILAR:
                p["provenance"] = "iterated" if parent["logical_run"] == p["logical_run"] else "derived"
                p["parent"], p["parent_name"], p["similarity"] = parent["tool"], parent["name"], round(best, 3)
            else:
                p["provenance"], p["similarity"] = "new", round(best, 3)
        history[p["model"]].append((lines, p))
    return programs


# ---------------------------------------------------------------- RQ2 aggregation
def _cosine(a, b):
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else None


def _overlap(counters):
    """Share of tool calls the models have in common: each model's calls in a phase as shares per tool; the overlap is the
    sum over the tools of the smallest share (1 = identical tool mix, 0 = no tool in common)."""
    tots = [sum(c.values()) for c in counters]
    if not all(tots):
        return None
    units = set().union(*counters)
    return sum(min(c[u] / t for c, t in zip(counters, tots)) for u in units)


def _jaccard(a, b):
    a, b = {k for k, v in a.items() if v}, {k for k, v in b.items() if v}
    return len(a & b) / len(a | b) if a | b else None


def tools(monitor, runs):
    models = sorted({r["model"] for r in runs})
    per_run, programs = [], []
    phase_units = {m: defaultdict(Counter) for m in models}
    unit_runs = {m: defaultdict(set) for m in models}
    phase_calls = {m: Counter() for m in models}
    transitions = {m: Counter() for m in models}
    patterns = {m: Counter() for m in models}
    bigrams = {m: Counter() for m in models}
    techniques = {m: Counter() for m in models}
    tech_runs = {m: defaultdict(set) for m in models}
    unit_tech = {m: defaultdict(Counter) for m in models}
    own_exec = Counter()
    for r in runs:
        m = r["model"]
        calls = []
        for pid in r["parts"]:
            run = monitor.runs.get(pid)
            if run is None:
                continue
            data = part_tools(monitor, run)
            calls += data["calls"]
            for p in data["programs"]:
                programs.append({**p, "model": m, "logical_run": r["run_id"], "bridge": r["bridge"]})
        for c in calls:
            phase_calls[m][c["phase"]] += 1
            phase_units[m][c["phase"]][c["unit"]] += 1
            unit_runs[m][c["unit"]].add(r["run_id"])
            if c["own"]:
                own_exec[m] += 1
                for t in c.get("techniques") or []:
                    techniques[m][t] += 1
                    unit_tech[m][c["unit"]][t] += 1
                    tech_runs[m][t].add(r["run_id"])
        seq = [c for c in calls if c["phase"] in CHAIN_PHASES]
        for a, b in zip(seq, seq[1:]):
            transitions[m][(a["phase"], b["phase"])] += 1
            if a["unit"] != b["unit"]:
                bigrams[m][(a["unit"], b["unit"])] += 1
        collapsed = [p for k, p in enumerate(c["phase"] for c in seq) if not k or p != seq[k - 1]["phase"]]
        for n in (3, 4):
            for i in range(len(collapsed) - n + 1):
                patterns[m][tuple(collapsed[i:i + n])] += 1
        per_run.append({"run_id": r["run_id"], "bridge": r["bridge"], "model": m, "label": r["label"], "calls": len(calls),
                        "phases": dict(Counter(c["phase"] for c in calls)), "own_executions": sum(1 for c in calls if c["own"]),
                        "failed": sum(1 for c in calls if not c["ok"])})
    classify_programs(programs)
    prov = {m: Counter() for m in models}
    prov_run = defaultdict(Counter)
    for p in programs:
        prov[p["model"]][p["provenance"]] += 1
        prov_run[p["logical_run"]][p["provenance"]] += 1
    for row in per_run:
        row["provenance"] = dict(prov_run[row["run_id"]])
        row["programs_created"] = sum(v for k, v in prov_run[row["run_id"]].items() if k != "reused")
    # phase similarity between models
    phase_sim = []
    for ph, label in PHASES:
        row = {"phase": ph, "label": label, "pairs": {}}
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                A, B = phase_units[a][ph], phase_units[b][ph]
                row["pairs"][f"{a}|{b}"] = {"cosine": _cosine(A, B), "jaccard": _jaccard(A, B), "overlap": _overlap([A, B])}
        vals = [v["cosine"] for v in row["pairs"].values() if v["cosine"] is not None]
        row["mean_cosine"] = sum(vals) / len(vals) if vals else None
        row["overlap_all"] = _overlap([phase_units[m][ph] for m in models])
        both = [set(phase_units[m][ph]) for m in models]
        row["tools_all"] = len(set.intersection(*both)) if both else 0
        row["top"] = {m: (phase_units[m][ph].most_common(1) or [(None, 0)])[0] for m in models}
        row["distinct_tools"] = len({u for m in models for u in phase_units[m][ph]})
        row["calls"] = {m: phase_calls[m][ph] for m in models}
        phase_sim.append(row)
    prog_phase = Counter(DOMAIN_PHASE.get(DOMAIN_OF.get(p["family"], "unclassified"), "measurement")
                         for p in {q["tool"]: q for q in programs}.values())
    for row in phase_sim:
        units = {u for m in models for u in phase_units[m][row["phase"]]}
        row["framework_tools"] = sum(1 for u in units if not u.startswith("Own code"))
        row["method_families"] = len(units) - row["framework_tools"]
        row["own_programs"] = prog_phase.get(row["phase"], 0)
    # measurement tools (and every other phase) with frequencies per model
    runs_of = Counter(r["model"] for r in runs)

    def unit_table(ph):
        units = sorted({u for m in models for u in phase_units[m][ph]},
                       key=lambda u: -sum(phase_units[m][ph][u] for m in models))
        out = []
        for u in units:
            row = {"unit": u, "own": u.startswith("Own code"), "total": sum(phase_units[m][ph][u] for m in models), "models": {}}
            for m in models:
                n, tot = phase_units[m][ph][u], phase_calls[m][ph]
                row["models"][m] = {"calls": n, "share": n / tot if tot else None, "runs": len(unit_runs[m][u] & {r["run_id"] for r in runs if r["model"] == m}),
                                    "of_runs": runs_of[m], "per_run": n / runs_of[m] if runs_of[m] else None}
                if row["own"]:
                    row["models"][m]["techniques"] = unit_tech[m][u].most_common(4)
            users = [m for m in models if row["models"][m]["calls"]]
            row["used_by"] = users
            row["unique_to"] = users[0] if len(users) == 1 and len(models) > 1 else None
            out.append(row)
        return out
    by_phase = {ph: unit_table(ph) for ph, _ in PHASES}
    meas = by_phase["measurement"]
    profile = {}
    for m in models:
        ranked = sorted((x for x in meas if x["models"][m]["calls"]), key=lambda x: -x["models"][m]["calls"])
        others = [o for o in models if o != m]
        distinctive = [x for x in ranked if x["models"][m]["share"] and x["models"][m]["share"] >= 0.03 and
                       all((x["models"][o]["share"] or 0) * 2 <= x["models"][m]["share"] for o in others)]
        tech_total = own_exec[m]
        tech_rows = []
        for t, n in techniques[m].most_common():
            shares = {o: (techniques[o][t] / own_exec[o]) if own_exec[o] else None for o in models}
            tech_rows.append({"technique": t, "executions": n, "share": n / tech_total if tech_total else None,
                              "runs": len(tech_runs[m][t]), "shares": shares,
                              "unique": len(models) > 1 and all(not techniques[o][t] for o in others)})
        profile[m] = {"top": [x["unit"] for x in ranked[:3]], "measurement_calls": phase_calls[m]["measurement"],
                      "tools_used": len(ranked), "unique": [x["unit"] for x in ranked if x["unique_to"] == m],
                      "distinctive": [x["unit"] for x in distinctive], "own_executions": own_exec[m],
                      "techniques": tech_rows[:40],
                      "distinctive_techniques": [t for t in tech_rows if t["share"] and t["share"] >= 0.05 and
                                                 all((t["shares"][o] or 0) * 2 <= t["share"] for o in others)][:6]}
    # technique matrix (union of the most frequent per model)
    tech_union = []
    for m in models:
        for t, _ in techniques[m].most_common(12):
            if t not in tech_union:
                tech_union.append(t)
    tech_matrix = [{"technique": t, "models": {m: {"executions": techniques[m][t], "share": techniques[m][t] / own_exec[m] if own_exec[m] else None,
                                                   "runs": len(tech_runs[m][t])} for m in models}} for t in tech_union]
    lineage = [{k: p.get(k) for k in ("tool", "name", "model", "bridge", "logical_run", "provenance", "parent", "parent_name",
                                      "similarity", "executions", "successes", "family", "ad_hoc", "created_by", "time", "lines")}
               for p in sorted(programs, key=lambda p: p.get("time") or 0)]
    for p in lineage:
        p["method"] = method_label(p["family"])
    return {
        "models": models, "phases": [{"key": k, "label": v} for k, v in PHASES],
        "phase_calls": {m: dict(phase_calls[m]) for m in models}, "by_phase": by_phase, "phase_similarity": phase_sim,
        "provenance": {m: dict(prov[m]) for m in models}, "provenance_kinds": [{"key": k, "label": v} for k, v in PROVENANCE],
        "per_run": per_run, "programs": lineage, "profile": profile, "technique_matrix": tech_matrix,
        "own_executions": dict(own_exec),
        "transitions": {m: [{"from": a, "to": b, "n": n} for (a, b), n in transitions[m].items()] for m in models},
        "patterns": {m: [{"pattern": list(p), "n": n} for p, n in patterns[m].most_common(6)] for m in models},
        "bigrams": {m: [{"from": a, "to": b, "n": n} for (a, b), n in bigrams[m].most_common(8)] for m in models},
    }


# ---------------------------------------------------------------- text building blocks (German, for the paper)
def _join(items):
    items = [i for i in items if i]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " und " + items[-1] if items else "–"


def _de(unit):
    return f"eigener Code ({unit.split(' · ', 1)[1]})" if unit.startswith("Own code · ") else unit


def text_blocks(models, geo, tl):
    lab = {m["key"]: m["label"] for m in models}
    short = {m["key"]: m["short"] for m in models}
    keys = [m["key"] for m in models]
    out = []
    s = geo["summary"]
    if geo["available"]:
        def cm(v):
            return "n/a" if v is None else f"{v:.2f} cm".replace(".", ",")
        parts = {c: [f"{short[k]} {cm(s[k][f'rmse_lt{c}']['mean'])}" for k in keys] for c in (100, 50, 10, 5)}
        wins = geo.get("best_on_bridges", {}).get(100, {})
        n = {k: s[k]["rmse_lt100"]["n"] for k in keys}
        out.append({"section": "RQ1", "title": "Geometrische Genauigkeit (C2M, gesamte Punktwolke)",
                    "text": f"Über alle Brücken ({_join([f'{short[k]} n = {n[k]}' for k in keys])}) liegt der mittlere RMSE der "
                            f"Punkte mit d < 100 cm bei {_join(parts[100])}, bei d < 50 cm bei {_join(parts[50])}. "
                            f"Für d < 10 cm ergeben sich {_join(parts[10])}, für d < 5 cm {_join(parts[5])}. "
                            "Den niedrigsten RMSE (d < 100 cm) pro Brücke erzielte "
                            + _join([f"{short[k]} auf {wins.get(k, 0)} von {len(geo['bridges'])} Brücken" for k in keys])
                            + ". Die Werte sind Cloud-to-Mesh-Abstände der gesamten Punktwolke zum IFC-Modell (ohne Geländeelemente) "
                              "und in CloudCompare reproduzierbar."})
    prof = tl["profile"]
    sim = {r["phase"]: r["mean_cosine"] for r in tl["phase_similarity"]}
    if sim.get("reconstruction") is not None and sim.get("measurement") is not None:
        out.append({"section": "RQ2", "title": "Phasenvergleich",
                    "text": f"Die Werkzeugwahl in der Rekonstruktionsphase (Build) ist zwischen den Modellen sehr ähnlich "
                            f"(mittlere Kosinus-Ähnlichkeit der Aufrufhäufigkeiten {sim['reconstruction']:.2f}), in der Messphase "
                            f"deutlich verschiedener ({sim['measurement']:.2f})."})
    for k in keys:
        p = prof[k]
        top = p["top"]
        txt = f"Bei {lab[k]} ({p['measurement_calls']} Mess-Aufrufe, {p['tools_used']} verschiedene Mess-Tools) " \
              f"wurden am häufigsten {_join([f'{_de(t)} ({i + 1}.)' for i, t in enumerate(top)])} verwendet."
        if p["unique"]:
            txt += f" Nur von {short[k]} verwendet: {_join([_de(u) for u in p['unique'][:4]])}."
        if p["distinctive_techniques"]:
            txt += " Im eigenen Code auffällig häufig (Anteil der Programmausführungen): " + _join([f"{t['technique']} ({100 * t['share']:.0f} %, andere Modelle " + ", ".join(f"{short[o]} {100 * (t['shares'][o] or 0):.0f} %" for o in keys if o != k) + ")"
                                                                   for t in p["distinctive_techniques"][:3]]) + "."
        out.append({"section": "RQ2", "title": f"Mess-Tools · {lab[k]}", "text": txt})
    prov = tl["provenance"]
    parts = []
    for k in keys:
        c = prov.get(k, {})
        created = sum(v for kk, v in c.items() if kk != "reused")
        if created:
            parts.append(f"{short[k]} {c.get('new', 0)} neu / {c.get('iterated', 0) + c.get('derived', 0) + c.get('versioned', 0)} "
                         f"aus früheren Programmen weiterentwickelt / {c.get('reused', 0)} wiederverwendet")
    if parts:
        out.append({"section": "RQ2", "title": "Tool-Entstehung", "text": "Herkunft der vom Agenten ausgeführten Programme: " + _join(parts) + "."})
    return out


# ---------------------------------------------------------------- entry point
def results(monitor, experiment=None):
    runs = study_runs(monitor, experiment)
    models = model_list(runs)
    geo = geometry(runs, monitor.data / "results")
    tl = tools(monitor, runs)
    try:
        geo["labelled"] = labelled_overview(monitor.data / "results")
    except Exception as exc:          # never break the results view
        geo["labelled"] = []
        geo["labelled_error"] = f"{type(exc).__name__}: {exc}"
    try:
        tl["overview"] = phase_overview(monitor, runs)
    except Exception as exc:          # the overview must never break the results view
        tl["overview"] = {"error": f"{type(exc).__name__}: {exc}"}
    experiments = sorted({rec.get("experiment_id") for rec in monitor.curation().values() if rec["role"] == "study" and rec.get("experiment_id")})
    return {"experiment": experiment, "experiments": experiments, "models": models, "runs": runs,
            "bridges": sorted({r["bridge"] for r in runs}), "geometry": geo, "tools": tl,
            "text": text_blocks(models, geo, tl), "definitions": __doc__, "similar_threshold": SIMILAR,
            "generated_at": time.time()}


# ---------------------------------------------------------------- CSV export (tables for the paper)
def csv_export(res, table):
    import io
    models = res["models"]
    lab = {m["key"]: m["label"] for m in models}
    rows = None
    if table == "geometry":
        keys = [m["key"] for m in res["geometry"]["metrics"]]
        rows = [{"bridge": r["bridge"], "model": r["label"], "run_id": r["run_id"], "ifc": r.get("ifc"), **{k: r.get(k) for k in keys}}
                for r in res["geometry"]["rows"]]
    elif table == "cloudcompare":
        rows = [{"bridge": r["bridge"], "model": r["label"], "run_id": r["run_id"], "ifc": r.get("ifc"), "cloud": r.get("cloud"), **t}
                for r in res["geometry"]["rows"] for t in r.get("subsets") or []]
    elif table == "geometry_summary":
        rows = [{"model": lab[m], "metric": met["key"], **res["geometry"]["summary"][m][met["key"]]}
                for m in lab for met in res["geometry"]["metrics"]]
    elif table in ("measurement", "reconstruction", "validation", "observation", "planning", "tool_development", "memory"):
        rows = [{"tool": x["unit"], "own_code": x["own"], "total": x["total"], "unique_to": lab.get(x["unique_to"], ""),
                 **{f"{lab[m]} calls": x["models"][m]["calls"] for m in lab},
                 **{f"{lab[m]} share": x["models"][m]["share"] for m in lab},
                 **{f"{lab[m]} runs": x["models"][m]["runs"] for m in lab}} for x in res["tools"]["by_phase"][table]]
    elif table == "techniques":
        rows = [{"technique": t["technique"], **{f"{lab[m]} executions": t["models"][m]["executions"] for m in lab},
                 **{f"{lab[m]} share": t["models"][m]["share"] for m in lab}} for t in res["tools"]["technique_matrix"]]
    elif table == "programs":
        rows = [{**p, "model": lab.get(p["model"], p["model"])} for p in res["tools"]["programs"]]
    if rows is None:
        return None
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return "﻿" + buf.getvalue()
