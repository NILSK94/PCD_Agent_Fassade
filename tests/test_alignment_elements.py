import numpy as np
import pytest
from scipy.interpolate import make_lsq_spline

from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim.alignment_elements import _curvature_layout, _project_chain, path_quality
from scanbim.stack_core import _extend


def trace(L0=20., A=100., R=250., total=80., ds=.05):
    """Gerade -> Klothoide (A) -> Kreisbogen R, tangent and curvature continuous (left turn)."""
    s = np.arange(0, total + ds, ds)
    Lk = A ** 2 / R
    k = np.where(s < L0, 0, np.where(s < L0 + Lk, (s - L0) / A ** 2, 1 / R))
    th = np.r_[0, np.cumsum((k[1:] + k[:-1]) / 2 * ds)]
    step = np.column_stack((np.cos((th[1:] + th[:-1]) / 2), np.sin((th[1:] + th[:-1]) / 2))) * ds
    xy = np.vstack([[0., 0.], np.cumsum(step, axis=0)])
    return s, xy, th


def deck(occlude=False, seed=3):
    rng = np.random.default_rng(seed)
    s, xy, th = trace()
    s, xy, th = s[::4], xy[::4], th[::4]
    n = np.column_stack((-np.sin(th), np.cos(th)))
    z = 4 + .03 * s
    parts = []
    for u in np.linspace(-4, 4, 33):
        keep = np.ones(len(s), bool)
        if occlude and u > 2.:  # scan shadow on one cantilever
            keep &= ~((s > 50) & (s < 58))
        parts.append(np.column_stack((xy[keep] + n[keep] * u, z[keep] - .025 * abs(u))))
    points = np.vstack(parts)
    return points + rng.normal(0, .003, points.shape)


def scene_for(tmp_path, points):
    return SceneStore(tmp_path).create(points, np.full(points.shape, 120, dtype=np.uint8), 'Bridge', 'hash')


def test_curvature_layout_shares_curvature_between_neighbours():
    layout, count = _curvature_layout(('gerade', 'klothoide', 'bogen', 'klothoide', 'gerade'))
    assert count == 1                        # one arc value, clothoids take it from their neighbours
    assert layout == [(None, None), (None, 0), (0, 0), (0, None), (None, None)]
    layout, count = _curvature_layout(('bogen', 'klothoide', 'bogen'))
    assert count == 2 and layout[1] == (0, 1)
    layout, count = _curvature_layout(('klothoide',))
    assert count == 2 and layout == [(0, 1)]


def test_element_fit_recovers_straight_clothoid_arc_without_kinks(tmp_path):
    scene = scene_for(tmp_path, deck(occlude=True))
    result = ToolRegistry().call(scene, 'fit_alignment_elements', {'region': {'min': [-20, -20, 0], 'max': [120, 120, 20]}})
    plan = result['lageplan']['elemente']
    types = [e['typ'] for e in plan]
    assert sorted([types, types[::-1]])[0] in (['bogen', 'klothoide', 'gerade'], ['gerade', 'klothoide', 'bogen'])
    arc = next(e for e in plan if e['typ'] == 'bogen')
    clothoid = next(e for e in plan if e['typ'] == 'klothoide')
    assert abs(arc['radius_m']) == pytest.approx(250, rel=.03)
    assert clothoid['parameter_A_m'] == pytest.approx(100, rel=.05)
    assert clothoid['laenge_m'] == pytest.approx(40, abs=2.)
    # Setting-out check of the arc: measured chord sagitta agrees with h = R - sqrt(R^2 - (s/2)^2).
    assert arc['pfeilhoehe_h_gemessen_m'] == pytest.approx(arc['pfeilhoehe_h_modell_m'], abs=.01)
    quality = result['path_quality']
    assert quality['deflection_sign_changes'] == 0 and quality['max_deflection_deg'] < .5
    s, xy, th = trace()
    _, lateral = _project_chain(np.asarray(result['path'])[1:-1, :2], s, xy, th)
    assert np.abs(lateral).max() < .006
    vertical = result['hoehenplan']['elemente']
    assert [e['typ'] for e in vertical] == ['gerade']
    assert abs(vertical[0]['neigung_start_prozent']) == pytest.approx(3, abs=.05)
    assert result['observations'] == 'station_centres'
    assert scene.state['alignments'][-1]['source'] == 'fit_alignment_elements'


def test_parallel_edge_lines_with_offset_give_axis_and_vertical_rounding(tmp_path):
    rng = np.random.default_rng(0)
    R, H = 300., -2500.
    h = np.linspace(0, 40, 60)
    angle = h / R
    centre = np.column_stack((R * np.sin(angle), R - R * np.cos(angle)))
    normal = np.column_stack((-np.sin(angle), np.cos(angle)))
    z = 5 + .01 * h + h ** 2 / (2 * H)
    right = np.column_stack((centre - normal * 4., z - .1)) + rng.normal(0, .003, (60, 3))
    left = np.column_stack((centre + normal * 4., z - .1)) + rng.normal(0, .003, (60, 3))
    scene = scene_for(tmp_path, np.vstack((right, left)))
    result = ToolRegistry().call(scene, 'fit_alignment_elements', {
        'line_points': [right.tolist(), left.tolist()], 'plan_elements': ['bogen'], 'lateral_offset_m': 4.,
        'vertical_elements': ['ausrundung'], 'vertical_offset_m': .1})
    arc = result['lageplan']['elemente'][0]
    assert abs(arc['radius_m']) == pytest.approx(R + 4, rel=.02)          # right edge lies outside
    assert abs(arc['radius_achse_m']) == pytest.approx(R, rel=.02)
    assert result['lageplan']['linien'][1]['versatz_zur_ersten_m'] == pytest.approx(8., abs=.01)
    path = np.asarray(result['path'])
    radial = np.hypot(path[:, 0], path[:, 1] - R) - R
    assert np.abs(radial[1:-1]).max() < .01
    rounding = result['hoehenplan']['elemente'][0]
    assert rounding['art'] == 'Kuppe' and rounding['halbmesser_H_m'] == pytest.approx(H, rel=.1)


def test_hypothesis_is_respected_and_wrong_sequence_shows_systematic_deviation(tmp_path):
    scene = scene_for(tmp_path, deck())
    result = ToolRegistry().call(scene, 'fit_alignment_elements', {
        'region': {'min': [-20, -20, 0], 'max': [120, 120, 20]}, 'plan_elements': ['gerade'], 'vertical_elements': ['gerade']})
    assert [e['typ'] for e in result['lageplan']['elemente']] == ['gerade']
    assert result['lageplan']['systematische_abweichungen']
    assert result['lageplan']['restabweichung_max_m'] > .3
    with pytest.raises(ValueError, match='unknown element'):
        ToolRegistry().call(scene, 'fit_alignment_elements', {'region': {'min': [-20, -20, 0], 'max': [120, 120, 20]},
                                                              'plan_elements': ['spirale']})


def test_one_sided_occlusion_does_not_move_the_measured_centre(tmp_path):
    scene = scene_for(tmp_path, deck(occlude=True))
    result = ToolRegistry().call(scene, 'derive_alignment', {'region': {'min': [-20, -20, 0], 'max': [120, 120, 20]}})
    s, xy, th = trace()
    _, lateral = _project_chain(np.asarray(result['path'])[1:-1, :2], s, xy, th)
    assert np.abs(lateral).max() < .02                   # half the missing width would be 1 m
    assert 'path_quality' in result                      # derive_alignment is the smoothed start axis


def test_correction_beyond_stacked_range_stays_tangent_continuous():
    x = np.linspace(0, 10, 30)
    model = make_lsq_spline(x, .02 * x ** 2, np.r_[[0] * 4, 5, [10] * 4], k=3)
    s = np.array([-1e-3, 0., 1e-3, 10 - 1e-3, 10., 10 + 1e-3, 30.])
    values = _extend(model, 0., 10., s)
    left = (values[1] - values[0]) / 1e-3, (values[2] - values[1]) / 1e-3
    right = (values[4] - values[3]) / 1e-3, (values[5] - values[4]) / 1e-3
    assert left[0] == pytest.approx(left[1], abs=1e-2) and right[0] == pytest.approx(right[1], abs=1e-2)
    assert values[-1] - values[4] < .4 * 5 + 1e-9         # bounded by end slope * tau


def test_path_quality_reports_kinks_and_reversals():
    zigzag = [[0, 0, 0], [1, 0, 0], [2, .02, 0], [3, 0, 0], [4, .02, 0]]
    quality = path_quality(zigzag)
    assert quality['deflection_sign_changes'] == 2 and quality['max_deflection_deg'] > 2


def test_running_surface_ignores_objects_on_deck_and_dense_layers_below(tmp_path):
    rng = np.random.default_rng(5)
    points = deck()
    s, xy, th = trace()
    # Dense terrain 3 m below the deck and a vehicle (1.5 m high block) on the deck at 30-36 m.
    ground = np.column_stack((xy[::2] + rng.normal(0, 3, (len(xy[::2]), 2)), 4 + .03 * s[::2] - 3.))
    ground = np.repeat(ground, 6, axis=0) + rng.normal(0, .05, (len(ground) * 6, 3))
    car = (s > 30) & (s < 36)
    vehicle = np.column_stack((xy[car], 4 + .03 * s[car] + 1.5))
    vehicle = np.repeat(vehicle, 4, axis=0) + rng.normal(0, .3, (len(vehicle) * 4, 3)) * [1, 1, .1]
    scene = scene_for(tmp_path, np.vstack((points, ground, vehicle)))
    result = ToolRegistry().call(scene, 'fit_alignment_elements', {
        'region': {'min': [-20, -20, 0], 'max': [120, 120, 20]}, 'vertical_elements': ['gerade']})
    vertical = result['hoehenplan']
    assert abs(vertical['elemente'][0]['neigung_start_prozent']) == pytest.approx(3, abs=.1)
    assert vertical['restabweichung_rms_m'] < .02


def test_selection_border_is_not_taken_as_deck_edge(tmp_path):
    points = deck()
    scene = scene_for(tmp_path, points)
    tools = ToolRegistry()
    s, xy, th = trace()
    # Straight crop that cuts the inner (left) side of the curved deck (left edge lies at y + 4).
    y_cut = float(xy[-1, 1] - 2.)
    selection = tools.call(scene, 'crop_points', {'region': {'min': [-20, -20, 0], 'max': [120, y_cut, 20]}})['selection_id']
    derived = tools.call(scene, 'derive_alignment', {'selection_id': selection})
    assert sum(derived['summary']['clipped_edge_bins'][k] for k in ('links_in_messrichtung', 'rechts_in_messrichtung')) > 3
    result = tools.call(scene, 'fit_alignment_elements', {'selection_id': selection})
    path = np.asarray(result['path'])
    _, lateral = _project_chain(path[1:-1, :2], s, xy, th)
    assert np.abs(lateral).max() < .03                   # edges taken from the full cloud, not from the crop border
    assert result['observations'] == 'station_centres'


def test_neighbour_chain_ignores_period_jumps_and_drift():
    from scanbim.stack_core import _accumulate
    centres = np.arange(60) * .5
    true = .002 * (centres - 15) ** 2                      # chord on an arc: quadratic misalignment
    steps = np.r_[0., np.diff(true)] + .002                 # plus a small bias per step (drift)
    steps[[10, 25, 40]] += .5                              # false matches one period off
    accumulated = _accumulate(steps, centres, .05)
    curvature = np.polyfit(centres, accumulated, 2)[0]
    assert curvature == pytest.approx(.002, rel=.05)
    residual = accumulated - np.polyval(np.polyfit(centres, accumulated, 2), centres)
    assert np.abs(residual).max() < .02                  # replaced jumps take the median step, not the true one


def test_fitted_axis_is_exported_as_ifc_alignment(tmp_path):
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.validate
    scene = scene_for(tmp_path, deck())
    tools = ToolRegistry()
    tools.call(scene, 'configure_ifc', {'asset': 'bridge', 'schema': 'IFC4X3_ADD2'})
    region = {'min': [-20, -20, 0], 'max': [120, 120, 20]}
    result = tools.call(scene, 'fit_alignment_elements', {'region': region, 'vertical_elements': ['gerade']})
    assert [s['type'] for s in result['ifc_alignment']['horizontal']] in (['LINE', 'CLOTHOID', 'CIRCULARARC'],
                                                                          ['CIRCULARARC', 'CLOTHOID', 'LINE'])
    selection = tools.call(scene, 'crop_points', {'region': region})['selection_id']
    tools.call(scene, 'build_profile_part', {'name': 'Platte', 'semantic': 'fahrbahnplatte', 'path': result['path'],
                                             'profile': {'outer': [[-4, 0], [4, 0], [4, -.3], [-4, -.3]]}, 'selection_id': selection})
    tools.call(scene, 'export_ifc', {})
    model = ifcopenshell.open(str(scene.folder / 'reconstruction.ifc'))
    alignment = model.by_type('IfcAlignment')
    assert len(alignment) == 1
    assert any(alignment[0] in rel.RelatedElements and rel.RelatingStructure.is_a('IfcBridge')
               for rel in model.by_type('IfcRelReferencedInSpatialStructure'))
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model, logger)
    assert not logger.statements
    curve = model.by_type('IfcGradientCurve')[0]
    vertices = np.array(ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), curve).verts).reshape(-1, 3)
    s, xy, th = trace()
    _, lateral = _project_chain(vertices[3:-3, :2], s, xy, th)
    assert np.abs(lateral).max() < .01
    assert np.abs(vertices[:, 2] - (4 + .03 * _project_chain(vertices[:, :2], s, xy, th)[0])).max() < .02
