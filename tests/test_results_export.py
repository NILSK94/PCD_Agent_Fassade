"""data/results export: CloudCompare mesh without terrain, stable file names, idempotent CSV writing."""
import re

import numpy as np

from scanbim.evaluation import results_export as X
from scanbim.evaluation.synthetic import write_box_ifc


def test_mesh_excludes_terrain_and_is_valid_ply(tmp_path):
    ifc = tmp_path / "b.ifc"
    write_box_ifc(ifc, [{"name": "Deck", "ifc_class": "IfcSlab", "min": [0, 0, 0], "max": [4, 2, 0.3]},
                        {"name": "Ground", "ifc_class": "IfcGeographicElement", "min": [-10, -10, -1], "max": [10, 10, 0]}])
    tris, comps = X.write_mesh(ifc, tmp_path / "b.ply")
    raw = (tmp_path / "b.ply").read_bytes()
    head = raw[:raw.index(b"end_header\n") + 11]
    nv = int(re.search(rb"element vertex (\d+)", head).group(1))
    nf = int(re.search(rb"element face (\d+)", head).group(1))
    assert comps == 1 and nf == tris == 12                          # one box, terrain left out
    v = np.frombuffer(raw[len(head):len(head) + nv * 24], dtype="<f8").reshape(-1, 3)
    assert np.allclose(v.min(0), [0, 0, 0]) and np.allclose(v.max(0), [4, 2, 0.3])   # world coordinates in metres
    assert len(raw) == len(head) + nv * 24 + nf * 13


def test_csv_is_only_rewritten_when_the_content_changes(tmp_path):
    path = tmp_path / "x.csv"
    X._write_csv(path, [{"a": 1, "b": "x"}])
    first = path.stat().st_mtime_ns
    X._write_csv(path, [{"a": 1, "b": "x"}])
    assert path.stat().st_mtime_ns == first
    X._write_csv(path, [{"a": 2, "b": "x"}])
    assert "2,x" in path.read_text(encoding="utf-8-sig")


def test_slug_keeps_model_versions_readable():
    assert X.slug("claude-code/claude-opus-5-5".split("/")[-1]) == "claude-opus-5-5"
    assert X.slug("GPT 6.2 Sol") == "gpt-6.2-sol" and X.slug("semanticbridge_mls") == "semanticbridge_mls"
