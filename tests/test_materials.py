"""Material hypotheses from true scan colours, D-OK designations and export of Pset_Objektinformation/Pset_Baustoff."""
import ifcopenshell
import ifcopenshell.util.element
import numpy as np
import pytest

from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry

RNG = np.random.default_rng(5)


def lab_to_rgb(L, a, b):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda f: np.where(f ** 3 > .008856, f ** 3, (f - 16 / 116) / 7.787)
    xyz = np.c_[inv(fx) * .95047, inv(fy), inv(fz) * 1.08883]
    rgb = xyz @ np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]).T
    rgb = np.where(rgb > .0031308, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - .055, 12.92 * rgb)
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def box_points(lo, hi, n):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    p = lo + RNG.random((n, 3)) * (hi - lo)
    face = RNG.integers(0, 6, n)
    for k in range(6):
        axis, side = k // 2, k % 2
        m = face == k
        p[m, axis] = hi[axis] if side else lo[axis]
    return p


def coloured(points, L, a, b, noise=2.5):
    n = len(points)
    return lab_to_rgb(L + RNG.normal(0, noise, n), a + RNG.normal(0, 1.5, n), b + RNG.normal(0, 1.5, n))


PARTS = {  # name: (box, Lab, semantic)
    'Kappe': (([0, 0, 0], [10, 1.5, .4]), (55, 0, 1), 'kappe'),
    'Belag': (([0, 1.5, 0], [10, 6, .08]), (42, 1, 5), 'belag'),
    'Traeger gruen beschichtet': (([0, 6.5, -1.2], [10, 7, 0]), (45, -28, 12), 'haupttraeger'),
    'Kappe mit Rost': (([0, 7.5, 0], [10, 9, .4]), (50, 14, 26), 'kappe'),
}


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    pts, cols = [], []
    for name, ((lo, hi), (L, a, b), _) in PARTS.items():
        p = box_points(lo, hi, 60000)
        pts.append(p)
        cols.append(coloured(p, L, a, b))
    # neighbourhood: neutral grey ground and some vegetation
    g = np.c_[RNG.uniform(-5, 15, 80000), RNG.uniform(-5, 14, 80000), np.full(80000, -2.)]
    pts.append(g)
    cols.append(coloured(g, 50, 0, 2, noise=6))
    points = np.vstack(pts) + RNG.normal(0, .002, (sum(len(p) for p in pts), 3))
    scene = SceneStore(tmp_path_factory.mktemp('mat')).create(points, np.vstack(cols), 'Material', 'hash')
    scene.state['color_source'] = 'source_rgb'
    tools = ToolRegistry()
    tools.call(scene, 'configure_ifc', {'asset': 'bridge', 'schema': 'IFC4X3_ADD2'})
    scene.ids = {}
    for name, ((lo, hi), _, semantic) in PARTS.items():
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        w, h = hi[1] - lo[1], hi[2] - lo[2]
        built = tools.call(scene, 'build_profile_part', {
            'name': name, 'semantic': semantic, 'profile': {'outer': [[-w / 2, 0], [w / 2, 0], [w / 2, h], [-w / 2, h]]},
            'origin': [lo[0], (lo[1] + hi[1]) / 2, lo[2]], 'axis': [1, 0, 0], 'length_m': float(hi[0] - lo[0]),
            'section_selection_ids': ['synthetisch']})
        scene.ids[name] = built['element_id']
    return scene


def test_material_hypotheses_from_colour_and_component_prior(scene):
    result = ToolRegistry().call(scene, 'analyze_material', {'element_ids': list(scene.ids.values())})
    by_name = {b['name']: b for b in result['bauteile']}
    assert by_name['Kappe']['baustoff'] == 'Stahlbeton'
    assert by_name['Belag']['baustoff'] == 'Asphalt'
    # A clearly coloured girder overrides the concrete-leaning prior of its component type.
    girder = by_name['Traeger gruen beschichtet']
    assert girder['baustoff'] == 'Stahl beschichtet' and girder['farbbeleg'].startswith('stuetzt')
    rusty = by_name['Kappe mit Rost']
    assert 'rust/rust streaks' in rusty['zustand']
    assert rusty['nur_farbe'][0][0] != 'Stahlbeton' and 'abweichung' in rusty
    assert by_name['Kappe']['Pset_Baustoff'] == {'_Baustoff': 'Stahlbeton'}


def test_store_and_export_objektkatalog_properties(scene):
    tools = ToolRegistry()
    tools.call(scene, 'analyze_material', {'element_ids': [scene.ids['Kappe']], 'store': True})
    tools.call(scene, 'set_ifc_metadata', {'element_id': scene.ids['Belag'],
                                           'changes': {'objektkatalog': ['BelagAbdichtung', 'Belag', 'Wasserlauf']}})
    with pytest.raises(ValueError):
        tools.call(scene, 'set_ifc_metadata', {'element_id': scene.ids['Belag'], 'changes': {'objektkatalog': ['Belag', 'X', 'Y']}})
    exported = tools.call(scene, 'export_ifc', {})
    model = ifcopenshell.open(str(scene.folder / exported['file']))
    psets = {p.Name: ifcopenshell.util.element.get_psets(p) for p in model.by_type('IfcElement')}
    kappe = psets['Kappe']
    assert kappe['Pset_Objektinformation']['_IDEbene1'] == 'Kappe' and kappe['Pset_Baustoff']['_Baustoff'] == 'Stahlbeton'
    assert psets['Belag']['Pset_Objektinformation']['_IDEbene3'] == 'Wasserlauf'
    assert psets['Belag']['Pset_Baustoff']['_Baustoff'] == 'undefiniert'
    assert psets['Traeger gruen beschichtet']['Pset_Objektinformation']['_IDEbene3'] == 'Haupttraeger'


def test_requires_true_source_colours(tmp_path):
    points = RNG.random((2000, 3))
    scene = SceneStore(tmp_path).create(points, np.full(points.shape, 120, np.uint8), 'X', 'hash')
    with pytest.raises(ValueError, match='source colours'):
        ToolRegistry().call(scene, 'analyze_material', {'selection_id': 'a' * 32})


def test_catalog_lists_objektkatalog_designations():
    from scanbim.bridge_catalog import bridge_catalog
    found = bridge_catalog(None, ['pfeiler', 'Kantenschutzwinkel'])['components']
    assert found['pfeiler']['objektkatalog_ingenieurbau']['_IDEbene2'] == 'PfeilerStuetze'
    assert any(row['IDEbene3'] == 'Kantenschutzwinkel' for row in found['objektkatalog:Kantenschutzwinkel']['objektkatalog_ingenieurbau'])
    guard = bridge_catalog(None, ['schutzeinrichtung'])['components']['schutzeinrichtung']['objektkatalog_ingenieurbau']
    assert 'Ausstattungskatalog' in guard['hinweis']


def test_generic_semantics_map_to_catalogue_only_on_bridges():
    from scanbim.objektkatalog import canonical, for_element
    assert canonical('wall', 'Widerlager Suedwest - Fluegelwand') == 'fluegelwand'
    assert canonical('column', 'Zwischenpfeiler') == 'pfeiler' and canonical('pavement', 'Fahrbahn Regelprofil') == 'belag'
    assert canonical('beam', 'Laengstraeger_1') == 'haupttraeger'
    element = {'semantic': 'wall', 'name': 'Widerlager Nord'}
    assert for_element(element) == ('Unterbau', 'Widerlager', 'Widerlager')
    assert for_element(element, bridge=False) is None and canonical('wall', 'Wand', bridge=False) == 'wall'
