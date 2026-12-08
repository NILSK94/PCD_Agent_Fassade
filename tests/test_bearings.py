"""Bearings: round pier with a round bearing on its head, wall pier with plinths and bearings under girders,
integral pier without bearing."""
import numpy as np
import pytest

from scanbim.bridge_catalog import bridge_catalog
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry

RNG = np.random.default_rng(7)
DENSITY = 25000


def cylinder(cx, cy, r, z0, z1):
    n = int(2 * np.pi * r * (z1 - z0) * DENSITY)
    t = RNG.random(n) * 2 * np.pi
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t), z0 + RNG.random(n) * (z1 - z0)]


def box(lo, hi, faces=('x0', 'x1', 'y0', 'y1', 'z0', 'z1')):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = []
    for f in faces:
        axis = 'xyz'.index(f[0])
        others = [k for k in range(3) if k != axis]
        area = np.prod(hi[others] - lo[others])
        n = max(int(area * DENSITY), 10)
        p = lo + RNG.random((n, 3)) * (hi - lo)
        p[:, axis] = lo[axis] if f[1] == '0' else hi[axis]
        out.append(p)
    return np.vstack(out)


def slab_soffit(z, half=3.5, hole=None):
    n = int((2 * half) ** 2 * DENSITY / 4)
    p = np.c_[RNG.uniform(-half, half, (n, 2)), np.full(n, z)]
    return p


def make_scene(tmp, points):
    points = points + RNG.normal(0, .002, points.shape)
    return SceneStore(tmp).create(points, np.full(points.shape, 120, np.uint8), 'Bearing zone', 'hash')


@pytest.fixture(scope='module')
def tools():
    return ToolRegistry()


def test_round_bearing_directly_on_round_pier_head(tmp_path, tools):
    pier = cylinder(0, 0, .39, 0, 5.)
    head = np.c_[RNG.uniform(-.39, .39, (6000, 2)), np.full(6000, 5.)]
    head = head[np.hypot(head[:, 0], head[:, 1]) <= .39]
    head = head[np.hypot(head[:, 0], head[:, 1]) >= .3]          # ring of the head outside the bearing
    bearing = cylinder(0, 0, .3, 5., 5.12)
    scene = make_scene(tmp_path, np.vstack((pier, head, bearing, slab_soffit(5.12))))
    result = tools.call(scene, 'detect_bearings', {'point': [0, 0, 5.]})
    assert len(result['lager']) == 1
    item = result['lager'][0]
    assert item['form'] == 'rund' and item['durchmesser_m'] == pytest.approx(.6, abs=.04)
    assert item['hoehe_m'] == pytest.approx(.12, abs=.03)
    assert item['lagersockel'] is None and 'pier head' in item['begruendung'][1]
    assert result['unterbau']['oberkante_tiefe_unter_ueberbau_m'] == pytest.approx(.12, abs=.03)
    assert item['unterkante_xyz'][2] == pytest.approx(5., abs=.03)
    assert item['typ_hinweis'].startswith('Elastomer')


def test_wall_pier_with_plinths_and_bearings_under_girders(tmp_path, tools):
    parts = [box([-3, -.4, 0], [3, .4, 5.], ('x0', 'x1', 'y0', 'y1')),
             box([-3, -.4, 5.], [3, .4, 5.], ('z1',))]
    for x in (-1.5, 1.5):
        parts.append(box([x - .35, -.35, 5.], [x + .35, .35, 5.3], ('x0', 'x1', 'y0', 'y1', 'z1')))   # plinth
        parts.append(box([x - .25, -.2, 5.3], [x + .25, .2, 5.45], ('x0', 'x1', 'y0', 'y1')))        # bearing
        parts.append(box([x - .3, -3.5, 5.45], [x + .3, 3.5, 6.45], ('x0', 'x1', 'z0')))            # girder
    parts.append(slab_soffit(6.45))
    scene = make_scene(tmp_path, np.vstack(parts))
    scene.state['ifc'] = {'schema': 'IFC4X3_ADD2', 'asset': 'bridge'}
    result = tools.call(scene, 'detect_bearings', {'point': [0, 0, 5.], 'search_m': 2.5})
    items = sorted(result['lager'], key=lambda b: b['unterkante_xyz'][0])
    assert len(items) == 2
    for item, x in zip(items, (-1.5, 1.5)):
        assert item['form'] == 'rechteckig'
        assert sorted([item['laenge_m'], item['breite_m']]) == pytest.approx([.4, .5], abs=.05)
        assert item['hoehe_m'] == pytest.approx(.15, abs=.04)
        assert item['lagersockel'] and item['lagersockel']['breite_m'] == pytest.approx(.7, abs=.06)
        assert item['unterkante_xyz'][0] == pytest.approx(x, abs=.03) and item['unterkante_xyz'][2] == pytest.approx(5.3, abs=.04)
    built = tools.call(scene, 'build_profile_part', items[0]['bauen']['lager'])
    assert built['ok'] and built['ifc']['issues'] == []
    element = next(e for e in scene.state['elements'] if e['id'] == built['element_id'])
    vertices = np.asarray(element['vertices'])
    assert vertices[:, 2].min() == pytest.approx(5.3, abs=.04) and vertices[:, 2].max() == pytest.approx(5.45, abs=.04)
    assert sorted(np.ptp(vertices[:, :2], axis=0)) == pytest.approx([.4, .5], abs=.06)
    plinth = tools.call(scene, 'build_profile_part', items[0]['bauen']['lagersockel'])
    assert plinth['ok']


def test_integral_pier_without_bearing(tmp_path, tools):
    pier = cylinder(0, 0, .39, 0, 5.)
    scene = make_scene(tmp_path, np.vstack((pier, slab_soffit(5.)[np.hypot(*slab_soffit(5.)[:, :2].T) > .39])))
    result = tools.call(scene, 'detect_bearings', {'point': [0, 0, 4.9]})
    assert result['lager'] == []
    assert 'monolithic' in result['befund'] or 'No distinct' in result['befund']


def test_catalog_explains_bearing_stack():
    found = bridge_catalog(None, ['Auflagerbank'])['components']['auflager']
    assert found['schichtfolge'][0].startswith('Bearing shelf') and 'elastomerlager' in found['typen']
    stacks = [m for m in found['muster'] if m.get('darunter')]
    assert stacks and stacks[0]['darunter']['abmessungen_m'][0] > stacks[0]['abmessungen_m'][0]
    assert 'auflagerung' in bridge_catalog(None, ['lager'])['components']['lager']
