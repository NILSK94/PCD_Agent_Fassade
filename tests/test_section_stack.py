import numpy as np
import pytest
from pathlib import Path

from scanbim import stack_core
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim import plugins

R, LENGTH, GRADE = 300., 40., .02
# Deck with caps (kerb 0.2 m), cantilevers, web; (u across, v up) relative to the axis on the roadway.
PROFILE = [[-4.5, .2], [-3.5, .2], [-3.5, 0], [3.5, 0], [3.5, .2], [4.5, .2], [4.5, -.3], [2.5, -.35],
           [2.5, -1.0], [-2.5, -1.0], [-2.5, -.35], [-4.5, -.3]]


def axis_at(h):
    """Plan arc of radius R, constant gradient; returns point, sweep frame u and v."""
    angle = h / R
    point = np.column_stack((R * np.sin(angle), R - R * np.cos(angle), 3 + GRADE * h))
    t = np.column_stack((np.cos(angle), np.sin(angle), np.full_like(h, GRADE)))
    t /= np.linalg.norm(t, axis=1)[:, None]
    u = np.cross([0, 0, 1], t)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return point, u, np.cross(t, u)


def deck_points(count=500_000, seed=3):
    rng = np.random.default_rng(seed)
    ring = np.asarray(PROFILE + PROFILE[:1], float)
    edges = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    pick = rng.choice(len(edges), count, p=edges / edges.sum())
    t = rng.random(count)
    uv = ring[pick] + (ring[pick + 1] - ring[pick]) * t[:, None]
    h = rng.random(count) * LENGTH
    point, u, v = axis_at(h)
    deck = point + u * uv[:, :1] + v * uv[:, 1:]
    # Sporadic railing posts (every 2 m, 0.1 m wide) and a continuous handrail on the right cap.
    hp = rng.random(40000) * LENGTH
    hp = hp[(hp % 2.) < .1]
    p, u, v = axis_at(hp)
    posts = p + u * 4.3 + v * (.2 + rng.random(len(hp)))[:, None]
    hr = rng.random(30000) * LENGTH
    angle = rng.random(len(hr)) * 2 * np.pi
    p, u, v = axis_at(hr)
    rail = p + u * (4.3 + .04 * np.cos(angle))[:, None] + v * (1.2 + .04 * np.sin(angle))[:, None]
    points = np.vstack((deck, posts, rail))
    return points + rng.normal(0, .002, points.shape)


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    points = deck_points()
    return SceneStore(tmp_path_factory.mktemp('stack')).create(points, np.full(points.shape, 120, np.uint8), 'Bruecke', 'hash')


def chord():
    ends, _, _ = axis_at(np.array([0., LENGTH]))
    return ends.tolist()


def test_stack_corrects_straight_chord_and_recovers_profile(scene):
    tools = ToolRegistry()
    result = tools.call(scene, 'section_stack', {'path': chord(), 'u_range': [-6, 6], 'v_range': [-1.6, 1.8],
                                                 'cell_m': .03, 'slice_step': .4, 'slice_thickness': .1})
    # The chord deviates by the sagitta (0.67 m) along the deck: reported and corrected from all slices.
    # The corrected axis keeps the mean lateral position of the input axis and follows the curve.
    assert result['axis']['refinement_history'][0]['max_lateral_correction_m'] > .3
    assert any('input axis' in w for w in result['warnings'])
    refined = np.asarray(result['refined_path'])
    radial = np.hypot(refined[:, 0], refined[:, 1] - R) - R
    inside = (refined[:, 0] > 1) & (refined[:, 0] < LENGTH - 1)
    assert np.ptp(radial[inside]) < .03
    offset = float(np.median(radial[inside]))
    h = R * np.arctan2(refined[inside, 0], R - refined[inside, 1])
    assert np.abs(refined[inside, 2] - (3 + GRADE * h)).max() < .03
    # Deck with caps is the main consensus group; posts are not, the handrail is a separate group.
    deck = result['groups'][0]
    # Frame u points to the left of travel, i.e. towards the curve centre: deck centre lies at u = offset.
    assert deck['u_range_m'][0] == pytest.approx(-4.5 + offset, abs=.06) and deck['u_range_m'][1] == pytest.approx(4.5 + offset, abs=.06)
    columns = deck['columns']
    u, top, bottom = (np.asarray(columns[k]) for k in ('u_m', 'top_v_m', 'bottom_v_m'))
    u = u - offset
    cap, road, web = np.abs(u) > 3.6, np.abs(u) < 3.3, np.abs(u) < 2.4
    assert np.median(top[cap]) - np.median(top[road]) == pytest.approx(.2, abs=.02)
    assert np.median(bottom[web]) - np.median(top[road]) == pytest.approx(-1.0, abs=.03)
    assert np.nanmax(top) < .35  # posts and handrail are not part of the deck consensus
    assert any(g['v_range_m'][1] > 1.1 for g in result['groups'][1:])
    # Kerb steps are found in every slice and connected into feature lines along the curve.
    lines = {f['name']: f for f in result['feature_lines']}
    tracked = [f for f in lines.values() if f['lateral_position_tracked'] and not f['name'].startswith('outer')]
    assert tracked and max(f['found_in_slices'] for f in tracked) > .8 * result['slices_used']
    for name in ('outer_edge_left', 'outer_edge_right'):
        edge = np.asarray(lines[name]['world_line_xyz'])
        distance = np.hypot(edge[:, 0], edge[:, 1] - R) - R
        assert np.abs(np.abs(distance) - 4.5).max() < .05
    assert deck['outline_candidate_uv']
    assert (scene.folder / result['image']['file']).exists()
    assert result['plugin']['id'] == 'section_stack'
    # Regularised alternative: design elements from the tracked parallel edges, compared on the same stations.
    element = result['element_axis']
    assert [e['typ'] for e in element['lageplan']] == ['bogen']
    assert abs(element['lageplan'][0]['radius_achse_m']) == pytest.approx(R - offset, rel=.02)
    assert element['path_quality']['deflection_sign_changes'] == 0
    assert element['overlay_sharpness_same_stations']['ratio'] > .9
    assert element['recommended'] in ('element_axis', 'refined_path')
    assert element['ifc_alignment']['horizontal'][0]['type'] == 'CIRCULARARC'
    assert 'refined_path_quality' in result


def test_profile_check_and_alignment_check_on_built_parts(scene):
    tools = ToolRegistry()
    alignment = tools.call(scene, 'derive_alignment', {'region': {'min': [-10, -10, -5], 'max': [60, 30, 10]},
                                                       'path': chord()})
    stack = tools.call(scene, 'section_stack', {'path': alignment['path'], 'u_range': [-6, 6], 'v_range': [-1.6, 1.8],
                                                'cell_m': .03, 'slice_step': .5, 'slice_thickness': .1,
                                                'profile': {'outer': PROFILE}})
    # derive_alignment uses the top of the deck near the axis; the true profile then scores well.
    assert stack['profile_check']['rms_m'] < .05
    measured = stack['refined_path']
    good = tools.call(scene, 'build_profile_part', {'name': 'Ueberbau', 'semantic': 'fahrbahnplatte',
                                                    'profile': {'outer': PROFILE}, 'path': measured,
                                                    'section_selection_ids': ['stack']})
    assert good['alignment_check']['follows_measured_alignment'] is True
    straight = tools.call(scene, 'build_profile_part', {'name': 'Sehne', 'semantic': 'kappe', 'profile': {'outer': PROFILE},
                                                        'path': chord(), 'section_selection_ids': ['stack']})
    check = straight['alignment_check']
    assert check['follows_measured_alignment'] is False
    assert check['lateral_offset_range_m'] == pytest.approx(LENGTH ** 2 / (8 * R), abs=.08)
    assert 'does not follow the measured alignment' in straight['next_action']
    # Built elements are scored slice by slice in their own frame.
    per_good = tools.call(scene, 'section_stack', {'element_id': good['element_id'], 'cell_m': .03, 'slice_step': .5,
                                                   'slice_thickness': .1})
    per_bad = tools.call(scene, 'section_stack', {'element_id': straight['element_id'], 'cell_m': .03, 'slice_step': .5,
                                                  'slice_thickness': .1, 'u_range': [-6, 6], 'v_range': [-1.6, 1.8]})
    assert per_good['profile_check']['rms_m'] < per_bad['profile_check']['rms_m']
    assert any('axis does not follow' in w for w in per_bad['warnings'])


def test_core_runs_as_editable_laboratory_plugin(scene):
    """The plugin source is stack_core itself; emulate the laboratory scope (parameters line prepended)."""
    plugin = plugins.read(scene, 'section_stack')
    assert plugin['code'] == Path(stack_core.__file__).read_text(encoding='utf-8')
    points = np.asarray(scene.points)

    def iter_point_blocks(block_size=131072):
        for start in range(0, len(points), block_size):
            yield points[start:start + block_size], None, None

    parameters = {'path': chord(), 'u_range': [-6, 6], 'v_range': [-1.6, 1.8], 'cell_m': .03, 'slice_step': .8,
                  'slice_thickness': .1}
    program = "parameters = data_info.get('parameters', {})\n" + plugin['code']
    scope = {'data_info': {'parameters': parameters}, 'points': points[::50], 'iter_point_blocks': iter_point_blocks,
             'np': np, '__name__': '__experiment__'}
    exec(compile(program, 'experiment.py', 'exec'), scope)
    result = scope['result']
    assert result['refined_path'] and result['groups'] and result['overlays']
    # A model-authored revision is a new version of the same plugin; the shipped version stays available.
    revised = plugins.create(scene, plugin_id='section_stack', name=plugin['name'], description=plugin['description'],
                             code=plugin['code'] + '\n# model revision: stricter consensus\n')
    assert revised['version'] != plugin['version']
    assert plugins.read(scene, 'section_stack', plugin['version'])['code'] == plugin['code']
