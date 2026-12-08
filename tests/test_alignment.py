import numpy as np
import ifcopenshell
import pytest
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim.profile_parts import free_mesh_parts

# Deck slab with cantilevers, profile in (u across, v up) relative to the top-of-deck axis.
PROFILE = [[-4, 0], [4, 0], [4, -.25], [2.5, -.35], [2.5, -1.0], [-2.5, -1.0], [-2.5, -.35], [-4, -.25]]
R, LENGTH = 300., 40.


def truth(h):
    """Plan arc of radius R, 2.5 % gradient with a crest (vertical radius 1250 m)."""
    angle = h / R
    centre = np.column_stack((R * np.sin(angle), R - R * np.cos(angle)))
    normal = np.column_stack((-np.sin(angle), np.cos(angle)))
    return centre, normal, 3 + .025 * h - .0004 * h ** 2


def curved_deck(radius=R):
    rng = np.random.default_rng(1)
    h = np.linspace(0, LENGTH, 400)
    if radius is None:
        centre, normal, z = np.column_stack((h, np.zeros_like(h))), np.tile([0., 1.], (len(h), 1)), 3 + .02 * h
    else:
        centre, normal, z = truth(h)
    parts = [np.column_stack((centre + normal * u, z - .025 * abs(u))) for u in np.linspace(-4, 4, 33)]
    parts += [np.column_stack((centre + normal * u, z - 1.0)) for u in np.linspace(-2.5, 2.5, 21)]
    points = np.vstack(parts)
    return points + rng.normal(0, .003, points.shape)


def scene_for(tmp_path, points):
    return SceneStore(tmp_path).create(points, np.full(points.shape, 120, dtype=np.uint8), 'Bridge', 'hash')


def test_alignment_follows_horizontal_curve_and_gradient(tmp_path):
    scene = scene_for(tmp_path, curved_deck())
    result = ToolRegistry().call(scene, 'derive_alignment', {'region': {'min': [-10, -10, -5], 'max': [60, 30, 10]}})
    path = np.asarray(result['path'])
    summary = result['summary']
    radial = np.hypot(path[:, 0], path[:, 1] - R) - R
    h = R * np.arctan2(path[:, 0], R - path[:, 1])
    assert np.abs(radial).max() < .01
    assert summary['curved_in_plan'] is True
    assert summary['max_offset_from_straight_chord_m'] == pytest.approx(LENGTH ** 2 / (8 * R), abs=.02)
    assert summary['horizontal_radius_estimate_m'] == pytest.approx(R, rel=.02)
    assert abs(summary['vertical_curve_radius_m']) == pytest.approx(1250, rel=.05)
    # Top reference near the crown (2.5 % cross-fall gives a few millimetres below it).
    assert np.abs(path[:, 2] - truth(h)[2]).max() < .02
    assert result['horizontal_length_m'] == pytest.approx(LENGTH, abs=.3)
    table = np.array([s['xyz'] for s in result['stations']])
    h_table = R * np.arctan2(table[:, 0], R - table[:, 1])
    gradient = np.array([s['gradient_percent'] for s in result['stations']])
    direction = np.sign(h[-1] - h[0])
    assert np.abs(direction * gradient - (2.5 - .08 * h_table)).max() < .3
    # Thinned to 1 mm chord tolerance: every point of the dense truth arc between vertices stays close.
    assert result['path_chord_tolerance_m'] == pytest.approx(.001)
    dense = np.linspace(0, LENGTH, 2001)
    centre, _, _ = truth(dense)
    start, end = path[:-1, :2], path[1:, :2]
    segment = end - start
    t = np.clip(np.einsum('pij,ij->pi', centre[:, None] - start, segment) / np.einsum('ij,ij->i', segment, segment), 0, 1)
    nearest = start + t[..., None] * segment
    distance = np.linalg.norm(centre[:, None] - nearest, axis=2).min(axis=1)
    assert distance.max() < .01
    assert scene.state['overlays'][0]['label'] == 'Measured axis / gradient'


def test_alignment_of_straight_deck_is_straight(tmp_path):
    scene = scene_for(tmp_path, curved_deck(radius=None))
    result = ToolRegistry().call(scene, 'derive_alignment', {'region': {'min': [-10, -10, -5], 'max': [60, 30, 10]}})
    assert result['summary']['curved_in_plan'] is False
    assert result['summary']['max_offset_from_straight_chord_m'] < .01
    assert result['summary']['mean_gradient_percent'] * np.sign(result['path'][-1][0] - result['path'][0][0]) \
        == pytest.approx(2.0, abs=.1)


def test_alignment_requires_local_selection(tmp_path):
    scene = scene_for(tmp_path, curved_deck())
    with pytest.raises(ValueError, match='selection_id or region'):
        ToolRegistry().call(scene, 'derive_alignment', {})


def test_profile_part_follows_measured_curved_alignment(tmp_path):
    scene = scene_for(tmp_path, curved_deck())
    tools = ToolRegistry()
    region = {'min': [-10, -10, -5], 'max': [60, 30, 10]}
    alignment = tools.call(scene, 'derive_alignment', {'region': region})
    selection = tools.call(scene, 'crop_points', {'region': region})['selection_id']
    result = tools.call(scene, 'build_profile_part', {
        'name': 'Fahrbahnplatte gekruemmt', 'semantic': 'slab', 'profile': {'outer': PROFILE},
        'path': alignment['path'], 'selection_id': selection, 'profile_name': 'RQ1'})
    assert result['ok'], result
    params = result['parameters']
    assert params['representation'] == 'regular_profile_sweep'
    assert params['max_offset_from_chord_m'] == pytest.approx(LENGTH ** 2 / (8 * R), abs=.03)
    assert result['net_volume_m3'] == pytest.approx(params['length_m'] * params['profile_area_m2'], rel=.01)
    assert free_mesh_parts(scene.state) == []
    element = next(e for e in scene.state['elements'] if e['id'] == result['element_id'])
    vertices = np.asarray(element['vertices'])
    # The body follows the arc: every vertex stays within the deck's radial band, which a
    # straight extrusion along the chord (sagitta ~0.67 m) would leave.
    radial = np.hypot(vertices[:, 0], vertices[:, 1] - R) - R
    assert np.abs(radial).max() < 4.0 + .03
    model = ifcopenshell.open(str(scene.folder / 'reconstruction.ifc'))
    faceset = model.by_type('IfcTriangulatedFaceSet')
    assert faceset and faceset[0].Closed
    slab = model.by_type('IfcSlab')[0]
    pset = next(rel.RelatingPropertyDefinition for rel in slab.IsDefinedBy
                if rel.RelatingPropertyDefinition.Name == 'ScanBIM_RegularProfile')
    values = {p.Name: p.NominalValue.wrappedValue for p in pset.HasProperties if p.NominalValue}
    assert values['Representation'] == 'regular_profile_sweep' and 'Path' in values


def test_profile_sweep_trims_and_validates(tmp_path):
    scene = scene_for(tmp_path, curved_deck())
    tools = ToolRegistry()
    h = np.linspace(0, LENGTH, 41)
    centre, _, z = truth(h)
    path = np.column_stack((centre, z)).tolist()
    base = {'name': 'Kappe', 'semantic': 'kerb', 'profile': {'outer': PROFILE}, 'selection_id': 'x'}
    result = tools.call(scene, 'build_profile_part', {**base, 'path': path, 'start_m': 5.5, 'end_m': 15.25})
    assert result['parameters']['length_m'] == pytest.approx(9.75, abs=1e-3)
    exact = tools.call(scene, 'build_profile_part', {**base, 'path': path, 'start_m': 5.5, 'end_m': 15.25, 'path_tolerance_m': 0})
    assert exact['parameters']['length_m'] == pytest.approx(9.75, abs=1e-6)
    assert exact['parameters']['path_vertex_count'] >= result['parameters']['path_vertex_count']
    with pytest.raises(ValueError, match='either path'):
        tools.call(scene, 'build_profile_part', {**base, 'path': path, 'axis': [1, 0, 0]})
    with pytest.raises(ValueError, match='start_m/end_m'):
        tools.call(scene, 'build_profile_part', {**base, 'path': path, 'start_m': 30, 'end_m': 10})
    with pytest.raises(ValueError, match='kink'):
        tools.call(scene, 'build_profile_part', {**base, 'path': [[0, 0, 0], [5, 0, 0], [5, 5, 0]]})
    with pytest.raises(ValueError, match='origin/axis/length_m'):
        tools.call(scene, 'build_profile_part', {**base})


def test_alignment_ignores_deviating_end_region_and_stays_straight(tmp_path):
    """Measured on the BIM-Deutschland sample bridge: caps on the wing walls raise the last metres.

    The plan axis must stay straight and the gradient must not swing towards the end region;
    the region is reported as deviating station range instead.
    """
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 60, 60000)
    u = rng.uniform(-3, 3, len(x))
    z = 137 + .03 * x - .0005 * x ** 2 - .02 * np.abs(u)
    z[(x > 54) & (np.abs(u) < 1.5)] += .26
    points = np.column_stack((x, u + .002 * x, z)) + rng.normal(0, .002, (len(x), 3))
    scene = scene_for(tmp_path, points)
    result = ToolRegistry().call(scene, 'derive_alignment', {'region': {'min': [-1, -5, 130], 'max': [61, 5, 140]}})
    summary = result['summary']
    path = np.asarray(result['path'])
    forward = np.sign(path[-1, 0] - path[0, 0])
    table = np.array([s['xyz'] for s in result['stations']])
    gradient = forward * np.array([s['gradient_percent'] for s in result['stations']])
    expected = 3 - .1 * table[:, 0]
    inside = table[:, 0] < 53
    assert summary['curved_in_plan'] is False and summary['horizontal_radius_estimate_m'] is None
    assert np.abs(gradient[inside] - expected[inside]).max() < .3
    assert abs(summary['vertical_curve_radius_m']) == pytest.approx(1000, rel=.15)
    ranges = summary['deviating_station_ranges_horizontal_m']
    as_x = [sorted((path[0, 0] + forward * a, path[0, 0] + forward * b)) for a, b in ranges]
    assert any(lo <= 55 and hi >= 59 for lo, hi in as_x), ranges
