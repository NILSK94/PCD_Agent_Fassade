import numpy as np

from scanbim.evaluation import miou as M


def test_semanticbridge_mapping():
    c = M.semanticbridge_class
    assert c("IfcSlab", None, "Fahrbahnplatte (deck slab)") == 5
    assert c("IfcBeam", "EDGEBEAM", "Kappe rechts") == 5
    assert c("IfcBeam", None, "longitudinal girder") == 4
    assert c("IfcBeam", "PIERCAP", "Pfeilerkopf P1") == 8
    assert c("IfcColumn", "PIERSTEM", "Stuetze P1") == 8
    assert c("IfcWall", None, "Widerlager Nord") == 3
    assert c("IfcMember", "POST", "east bridge railing post") == 6
    assert c("IfcGeographicElement", "TERRAIN", "Gelaende") == 1
    assert c("IfcBearing", None, "west bearing") is None


def test_uav_mapping():
    c = M.uav_lee_class
    assert c("IfcBeam", "EDGEBEAM", "south edge cap") == 1
    assert c("IfcBeam", "BEAM", "Pier 2 cap beam") == 3
    assert c("IfcColumn", "COLUMN", "pier column") == 2
    assert c("IfcRailing", "GUARDRAIL", "barrier") == 4
    assert c("IfcWall", None, "abutment") is None


def test_scores_iou_and_mean_over_present_classes():
    ds = {"classes": {1: "A", 2: "B", 3: "C"}, "scored": [1, 2, 3]}
    labels = np.array([1, 1, 2, 2])
    dist = np.array([0.0, 0.0, 0.0, 1.0])
    pred = np.array([1, 2, 2, 2])          # point 4 is too far away -> not predicted
    miou, rows = M.scores(labels, dist, pred, 0.5, ds)
    iou = {r["class_id"]: r["iou"] for r in rows}
    assert iou[1] == 0.5 and iou[2] == 1 / 3 and iou[3] is None   # class 3 absent: not averaged
    assert abs(miou - (0.5 + 1 / 3) / 2) < 1e-12


def test_sample_surface_density():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    p = M.sample_surface(v, np.array([[0, 1, 2]]), 0.05)
    assert 150 < len(p) < 260 and np.all(p[:, :2].sum(1) <= 1 + 1e-9)


def test_merged_variant():
    ds = M.DATASETS["semanticbridge_tls"]
    dm = M.merged(ds)
    assert 5 not in dm["classes"] and dm["classes"][4] == "Superstructure + Deck" and dm["scored"] == [3, 4, 6, 8]
    labels = np.array([4, 5, 5]); pred = np.array([5, 5, 4])
    miou, rows = M.scores(M.remap(labels, ds), np.zeros(3), M.remap(pred, ds), 0.1, dm)
    assert miou == 1.0


def test_chun_mapping():
    c = M.chun_class
    assert c("IfcWall", None, "abutment north") == 0
    assert c("IfcBeam", None, "main girder") == 1
    assert c("IfcSlab", None, "deck slab") == 2
    assert c("IfcWall", "PARAPET", "parapet left") == 3
    assert c("IfcColumn", None, "pier") is None
    assert c("IfcBeam", "EDGEBEAM", "Kappe links") == 1
    assert c("IfcBeam", "EDGEBEAM", "Edge cap / parapet east") == 3
    assert c("IfcCourse", "ARMOUR", "Boeschungsbefestigung B") == 0
    assert c("IfcCourse", None, "asphalt wearing course") == 2
