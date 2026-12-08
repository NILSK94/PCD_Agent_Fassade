"""Independent evaluator on synthetic data with known errors."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scanbim.evaluation import metrics as m
from scanbim.evaluation import synthetic as s
from scanbim.evaluation.evaluator import evaluate, relation_scores

FAST = {"surface_spacing_m": 0.05, "scan_max_points": 15000, "visibility_scan_max_points": 400000,
        "max_surface_samples": 30000}


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    (root / "gt").mkdir()
    guids = s.write_box_ifc(root / "gt" / "reference.ifc", s.BRIDGE, s.BRIDGE_CONNECTIONS)
    s.write_box_ifc(root / "pred.ifc", s.reconstruction_with_known_errors())
    np.save(root / "scan.npy", s.scan_from_boxes(s.BRIDGE, spacing=0.06))
    report = evaluate(root / "pred.ifc", root / "out", scan=root / "scan.npy", ground_truth=root / "gt", config=FAST)
    return root, report, guids


def test_distance_statistics_and_thresholds():
    d = np.array([0.0, 0.01, 0.02, 0.2])
    st = m.stats(d)
    assert st["n"] == 4 and st["max_m"] == 0.2 and st["rmse_m"] == pytest.approx(np.sqrt(np.mean(d ** 2)))
    cov = m.coverage(d, (0.01, 0.05))
    assert cov == {"within_10mm": 0.5, "within_50mm": 0.75}
    f = m.filtered(d, (0.05,))
    assert f["retained_50mm_pct"] == 75.0 and f["filtered_rmse_50mm_m"] == pytest.approx(np.sqrt((1e-4 + 4e-4) / 3))
    assert m.stats([])["rmse_m"] is None and m.coverage([], (0.01,))["within_10mm"] is None  # unavailable, not 0


def test_exact_point_to_mesh_and_voxel_iou():
    v, f = s.box_mesh([0, 0, 0], [1, 1, 1])
    d = m.point_to_mesh(np.array([[0.5, 0.5, 2.0], [0.5, 0.5, 0.5], [2, 2, 2]]), v, f)
    assert d == pytest.approx([1.0, 0.5, np.sqrt(3)])
    grid = m.VoxelGrid([-1, -1, -1], 0.1)
    a = grid.solid(*s.box_mesh([0, 0, 0], [1, 1, 1]))
    b = grid.solid(*s.box_mesh([0.5, 0, 0], [1.5, 1, 1]))
    assert len(a) == 1000 and m.iou(a, b) == pytest.approx(1 / 3)


def test_object_matching_detection_and_semantics(case):
    root, report, guids = case
    det = report["detection"]
    assert (det["tp"], det["fp"], det["fn"]) == (3, 1, 1)
    assert det["precision"] == det["recall"] == det["f1"] == 0.75
    assert det["fragmented_gt"] == 0 and det["merged_pred"] == 0
    sem = report["semantics"]
    assert sem["matched_class_accuracy"] == pytest.approx(2 / 3)
    assert sem["missing_classes"] == ["IfcColumn"] and sem["additional_classes"] == ["IfcMember", "IfcWall"]
    with (root / "out" / "missing_components.csv").open(encoding="utf-8") as f:
        assert [r["guid"] for r in csv.DictReader(f)] == [guids["Pier"]]
    confusion = (root / "out" / "confusion_matrices" / "class_confusion.csv").read_text(encoding="utf-8")
    assert "IfcColumn" in confusion and "<missing>" in confusion and "<extra>" in confusion


def test_component_errors_match_injected_offsets(case):
    _, report, _ = case
    by_name = {c["name"]: c for c in report["components"]}
    deck, girder = by_name["Deck"], by_name["Girder L"]
    assert deck["length_error_m"] == pytest.approx(-0.2, abs=0.04)
    assert deck["position_error_m"] == pytest.approx(np.hypot(0.1, 0.03), abs=0.03)
    assert deck["profile_iou"] == pytest.approx(0.37 / 0.43, abs=0.02)
    assert 0.65 < deck["match_score"] < 0.9 and deck["match_basis"] == "volumetric_iou"
    assert abs(girder["length_error_m"]) < 0.03 and girder["profile_iou"] == pytest.approx(1, abs=0.01)
    assert by_name["Parapet"]["gt_guid"] is None
    assert by_name["Girder R"]["class_correct"] is False


def test_observed_unobserved_split_and_ifc_checks(case):
    root, report, _ = case
    rows = {(r["scope"], r["metric"]): r["value"] for r in report["metric_rows"]}
    observed = rows[("gt_surface_observed", "gt_surface_share")]
    assert 0.55 < observed < 0.85 and rows[("gt_surface_unobserved", "gt_surface_share")] == pytest.approx(1 - observed)
    assert report["ifc"]["schema_valid"] and report["ifc"]["parametric_representation_rate"] == 1.0
    assert (root / "out" / "heatmaps" / "scan_to_model_distance.ply").stat().st_size > 1000
    assert json.loads((root / "out" / "evaluation.json").read_text(encoding="utf-8"))["evaluator_version"]


def test_relationship_scores_with_mapping():
    ref = [("g1", "connects", "g2"), ("g2", "above", "g3")]
    pred = [("p2", "connects", "p1"), ("p2", "above", "p3"), ("p9", "above", "p1")]
    rows, unmapped = relation_scores(pred, ref, {"p1": "g1", "p2": "g2", "p3": "g3"})
    by = {r["relation"]: r for r in rows}
    assert by["connects"]["tp"] == 1 and by["connects"]["f1"] == 1.0  # symmetric relation
    assert by["above"]["tp"] == 1 and by["above"]["predicted"] == 2 and unmapped == 1


def test_scan_only_evaluation_marks_ground_truth_unavailable(case, tmp_path):
    root, _, _ = case
    report = evaluate(root / "pred.ifc", tmp_path / "scan_only", scan=root / "scan.npy", config=FAST)
    assert report["availability"] == {"scan": True, "gt_model": False, "gt_labels": False, "visibility": False}
    assert "detection" not in report and not (tmp_path / "scan_only" / "semantic_metrics.csv").exists()
    assert report["geometry"]["cloud_to_mesh"]["rmse_m"] > 0.1  # the missing pier is visible in the scan
