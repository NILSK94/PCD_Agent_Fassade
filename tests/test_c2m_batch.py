import csv

import numpy as np
import pytest

from scanbim.evaluation.c2m_batch import main
from scanbim.evaluation.synthetic import write_box_ifc


def test_crop_and_common_region_have_different_denominators(tmp_path):
    scans, models = tmp_path / "01_pointclouds", tmp_path / "02_ifc"
    scans.mkdir()
    models.mkdir()
    np.save(scans / "bridge.npy", [[0.5, 0.5, 1.1], [0.5, 0.5, 1.2],
                                   [2.5, 0.5, 1.1], [5.5, 0.5, 1.25]])
    first = {"name": "First", "ifc_class": "IfcSlab", "min": [0, 0, 0], "max": [1, 1, 1]}
    high = {**first, "max": [1, 1, 1.2]}
    far = {**first, "name": "Far", "min": [5, 0, 0], "max": [6, 1, 1]}
    write_box_ifc(models / "bridge__a.ifc", [first, far])
    write_box_ifc(models / "bridge__b.ifc", [high])

    assert main([str(tmp_path), "--write-crops"]) == 0
    with (tmp_path / "c2m_results.csv").open(encoding="utf-8-sig") as stream:
        a, b = list(csv.DictReader(stream))
    assert [int(r["crop_points"]) for r in (a, b)] == [3, 2]
    assert [int(r["common_points"]) for r in (a, b)] == [2, 2]
    assert float(a["crop_rmse_m"]) == pytest.approx(np.sqrt((0.1**2 + 0.2**2 + 0.25**2) / 3))
    assert float(a["common_rmse_m"]) == pytest.approx(np.sqrt((0.1**2 + 0.2**2) / 2))
    assert (tmp_path / "c2m_results_crops" / "bridge__a.ply").read_bytes().startswith(b"ply\n")


def test_whole_cloud_subsets_match_cloudcompare_definition(tmp_path):
    scans, models = tmp_path / "01_pointclouds", tmp_path / "02_ifc"
    scans.mkdir()
    models.mkdir()
    # distances to the box top (z = 1): 1, 4, 8 cm and a far point (5 m, outside every crop)
    np.save(scans / "bridge.npy", [[0.5, 0.5, 1.01], [0.5, 0.5, 1.04], [0.5, 0.5, 1.08], [0.5, 0.5, 6.0]])
    write_box_ifc(models / "bridge__a.ifc", [{"name": "Box", "ifc_class": "IfcSlab", "min": [0, 0, 0], "max": [1, 1, 1]}])
    assert main([str(tmp_path)]) == 0
    with (tmp_path / "c2m_subsets.csv").open(encoding="utf-8-sig") as stream:
        rows = {r["subset"]: r for r in csv.DictReader(stream)}
    assert int(rows["All points"]["points"]) == 4                     # no crop: the far point counts
    assert float(rows["All points"]["rmse_cm"]) == pytest.approx(np.sqrt((1 + 16 + 64 + 500**2) / 4))
    assert int(rows["d < 5 cm"]["points"]) == 2 and float(rows["d < 5 cm"]["rmse_cm"]) == pytest.approx(np.sqrt(17 / 2))
    assert float(rows["d < 10 cm"]["std_cm"]) == pytest.approx(np.std([1, 4, 8]))
    assert float(rows["d < 10 cm"]["share_pct"]) == pytest.approx(75)
