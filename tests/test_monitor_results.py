"""Results view of the monitor: model labels, whole-cloud C2M tables, program provenance, techniques, geometry table."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scanbim.monitor import results as R


def test_model_labels_are_derived_without_lookup_table():
    assert R.model_label("claude-code/claude-opus-5-5") == "Claude Opus 5.5"
    assert R.model_label("codex/gpt-6.2-sol") == "GPT 6.2 Sol"
    assert R.model_label("deepseek-account/deepseek-flash") == "DeepSeek Flash"
    assert R.model_label(None, "codex") == "Codex"
    assert R.short_label("GPT 6.2 Sol") == "GPT"


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def _table(run_id, ifc, rmse100, rmse50):
    return [{"run_id": run_id, "ifc": ifc, "subset": "All points", "threshold_cm": "", "points": 100, "share_pct": 100, "rmse_cm": 200},
            {"run_id": run_id, "ifc": ifc, "subset": "d < 50 cm", "threshold_cm": 50, "points": 60, "share_pct": 60, "rmse_cm": rmse50},
            {"run_id": run_id, "ifc": ifc, "subset": "d < 100 cm", "threshold_cm": 100, "points": 70, "share_pct": 70, "rmse_cm": rmse100}]


def test_geometry_prefers_icc_table_and_merges_continuations(tmp_path):
    _write(tmp_path / "pairs.csv", [{"bridge": "b1", "run_id": "run-b"}])
    _write(tmp_path / "c2m_results.csv", [{"bridge": "b1", "run_id": "run-b", "status": "ok", "ifc": "02_ifc/b1__x.ifc", "crop_rmse_m": "0.1"},
                                         {"bridge": "b1", "run_id": "run-c", "status": "ok", "ifc": "02_ifc/b1__y.ifc", "crop_rmse_m": "0.2"}])
    _write(tmp_path / "c2m_subsets.csv", _table("run-b", "02_ifc/b1__x.ifc", 99, 99) + _table("run-c", "02_ifc/b1__y.ifc", 99, 99))
    runs = [{"run_id": "run-a", "parts": ["run-a", "run-b"], "bridge": "b1", "model": "m/x", "label": "X"},   # continuation holds the IFC
            {"run_id": "run-c", "parts": ["run-c"], "bridge": "b1", "model": "m/y", "label": "Y"},
            {"run_id": "run-d", "parts": ["run-d"], "bridge": "b2", "model": "m/y", "label": "Y"}]
    geo = R.geometry(runs, tmp_path)
    assert geo["engine"].startswith("ScanBIM") and geo["rows"][0]["rmse_lt100"] == 99
    _write(tmp_path / "icc_subsets.csv", _table("run-b", "02_ifc/b1__x.ifc", 30.1, 12.6) + _table("run-c", "02_ifc/b1__y.ifc", 20.0, 10.0))
    geo = R.geometry(runs, tmp_path)
    x, y, missing = geo["rows"]
    assert geo["engine"].startswith("ifc_cloud_compare")
    assert x["rmse_lt100"] == 30.1 and x["rmse_lt50"] == 12.6 and x["share_lt100"] == 0.7 and x["rmse_all"] == 200
    assert x["crop_rmse_cm"] == pytest.approx(10) and len(x["subsets"]) == 3
    assert not missing["in_c2m"] and geo["missing"] == ["run-d"]
    assert geo["best_on_bridges"][100] == {"m/y": 1}
    assert geo["summary"]["m/y"]["rmse_lt100"]["n"] == 1


def test_icc_cli_csv_is_parsed():
    from scanbim.evaluation import icc as mod
    rows = mod.parse_results(chr(10).join([
        "Point cloud: a.ply  |  IFC: b.ifc (terrain excluded)",
        "Subset,Points,Share [%],RMSE [cm],Mean [cm],Std. dev. [cm],Median [cm],Max [cm]",
        "All points,3926629,100.0,225.9785,117.7400,192.8800,17.7400,1790.5600",
        "d < 0.1 cm,62068,1.6,0.0600,0.0500,0.0300,0.0500,0.1000",
        "d < 100 cm,0,0.0,-,-,-,-,-"]))
    assert [r["threshold_cm"] for r in rows] == [None, 0.1, 100.0]
    assert rows[0]["points"] == 3926629 and rows[0]["rmse_cm"] == 225.9785 and rows[2]["rmse_cm"] is None


def test_program_provenance_new_iterated_derived_versioned_reused():
    base = "\n".join(f"x{i} = points[:, {i % 3}] * {i}" for i in range(12))
    progs = [
        {"tool": "a@1", "tool_id": "a", "name": "A", "model": "m", "logical_run": "r1", "time": 1, "created": True, "origin": "agent_generated", "code": base},
        {"tool": "b@1", "tool_id": "b", "name": "B", "model": "m", "logical_run": "r1", "time": 2, "created": True, "origin": "agent_generated", "code": base + "\ny = 1"},
        {"tool": "c@1", "tool_id": "c", "name": "C", "model": "m", "logical_run": "r2", "time": 3, "created": True, "origin": "agent_generated", "code": base + "\nz = 2"},
        {"tool": "d@1", "tool_id": "d", "name": "D", "model": "m", "logical_run": "r2", "time": 4, "created": True, "origin": "agent_generated",
         "code": "import scipy\nfrom scipy import ndimage\nh = ndimage.gaussian_filter(grid, 2)\nq = 5\nprint(q)"},
        {"tool": "a@2", "tool_id": "a", "name": "A", "model": "m", "logical_run": "r2", "time": 5, "created": True, "origin": "agent_modified", "code": base},
        {"tool": "e@1", "tool_id": "e", "name": "E", "model": "m", "logical_run": "r2", "time": 6, "created": False, "origin": "agent_reused", "code": ""},
        {"tool": "f@1", "tool_id": "f", "name": "F", "model": "other", "logical_run": "r3", "time": 7, "created": True, "origin": "agent_generated", "code": base},
    ]
    R.classify_programs(progs)
    assert [p["provenance"] for p in progs] == ["new", "iterated", "derived", "new", "versioned", "reused", "new"]
    assert progs[2]["parent"] in ("a@1", "b@1")


def test_techniques_drop_naming_words_and_substrings():
    row = {"family_evidence": json.dumps({"noise_reduction": ["gaussian_filter"], "spatial_relationship_analysis": ["cKDTree", "KDTree"],
                                          "cross_section_analysis": ["section", "station"], "statistics_histogram": ["histogram"]})}
    assert R._techniques(row) == ["ckdtree", "gaussian_filter"]
