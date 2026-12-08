import numpy as np
import ifcopenshell
import pytest
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim.profile_parts import free_mesh_parts
from scanbim.workflow_feedback import update_feedback

# Deck slab with cantilevers and a chamfered underside, profile in (u across, v up).
PROFILE = [[-4, 0], [4, 0], [4, -.25], [2.5, -.35], [2.5, -1.0], [-2.5, -1.0], [-2.5, -.35], [-4, -.25]]


def deck_points():
    rng = np.random.default_rng(3)
    xs = np.linspace(0, 20, 120)
    top = np.column_stack((np.repeat(xs, 40), np.tile(np.linspace(-4, 4, 40), len(xs)), np.zeros(len(xs) * 40)))
    bottom = top.copy(); bottom[:, 1] *= 2.5 / 4; bottom[:, 2] = -1.0
    return np.vstack((top, bottom)) + rng.normal(0, .002, (len(top) * 2, 3))


def test_profile_part_replaces_free_mesh_with_extruded_ifc_body(tmp_path):
    points = deck_points()
    scene = SceneStore(tmp_path).create(points, np.full(points.shape, 120, dtype=np.uint8), 'Deck', 'hash')
    box = [[0, -4, -1], [20, -4, -1], [20, 4, -1], [0, 4, -1], [0, -4, 0], [20, -4, 0], [20, 4, 0], [0, 4, 0]]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
             [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    scene.state['experiments'].append({'id': 'dense', 'ok': True, 'result': {'vertices': box, 'faces': faces}})
    registry = ToolRegistry()
    dense = registry.call(scene, 'build_and_check_part', {'name': 'Ueberbau dicht', 'semantic': 'slab', 'experiment_id': 'dense'})
    assert [p['id'] for p in free_mesh_parts(scene.state)] == [dense['element_id']]
    feedback = update_feedback(scene, 'build_and_check_part', dense, -1)
    assert feedback['bim_conversion']['free_mesh_count'] == 1

    selection = registry.call(scene, 'crop_points', {'region': {'min': [-1, -5, -2], 'max': [21, 5, 1]}})['selection_id']
    result = registry.call(scene, 'build_profile_part', {
        'name': 'Fahrbahnplatte mit Kragarmen', 'semantic': 'slab', 'profile': {'outer': PROFILE},
        'origin': [0, 0, 0], 'axis': [1, 0, 0], 'length_m': 20, 'selection_id': selection,
        'element_id': dense['element_id'], 'profile_name': 'Regelquerschnitt RQ1'})
    assert result['ok'], result
    assert result['element_id'] == dense['element_id']
    assert result['representation']
    assert result['net_volume_m3'] == pytest.approx(20 * result['parameters']['profile_area_m2'], rel=1e-6)
    assert result['parameters']['profile_vertex_count'] == len(PROFILE)
    assert free_mesh_parts(scene.state) == []
    model = ifcopenshell.open(str(scene.folder / 'reconstruction.ifc'))
    solids = model.by_type('IfcExtrudedAreaSolid')
    assert len(solids) == 1 and solids[0].Depth == pytest.approx(20)
    assert len(solids[0].SweptArea.OuterCurve.Points.CoordList) >= len(PROFILE)
    slab = model.by_type('IfcSlab')[0]
    assert any(rel.RelatingPropertyDefinition.Name == 'ScanBIM_RegularProfile' for rel in slab.IsDefinedBy)


def test_profile_part_rejects_invalid_profile_and_missing_evidence(tmp_path):
    points = deck_points()
    scene = SceneStore(tmp_path).create(points, np.full(points.shape, 120, dtype=np.uint8), 'Deck', 'hash')
    registry = ToolRegistry()
    base = {'name': 'X', 'semantic': 'slab', 'origin': [0, 0, 0], 'axis': [1, 0, 0], 'length_m': 5}
    with pytest.raises(ValueError, match='measurement evidence'):
        registry.call(scene, 'build_profile_part', {**base, 'profile': {'outer': PROFILE}})
    with pytest.raises(ValueError, match='valid simple polygon'):
        registry.call(scene, 'build_profile_part', {**base, 'selection_id': 'x',
                      'profile': {'outer': [[0, 0], [1, 1], [1, 0], [0, 1]]}})
    with pytest.raises(ValueError, match='parallel'):
        registry.call(scene, 'build_profile_part', {**base, 'axis': [0, 0, 1], 'selection_id': 'x',
                      'profile': {'outer': PROFILE}})
