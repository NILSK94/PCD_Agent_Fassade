import numpy as np
import ifcopenshell
import pytest
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim import bridge_catalog


@pytest.fixture
def scene(tmp_path):
    rng = np.random.default_rng(0)
    points = rng.random((2000, 3)) * [20, 8, 1]
    return SceneStore(tmp_path).create(points, np.full(points.shape, 120, dtype=np.uint8), 'Bridge', 'hash')


def test_overview_lists_bridge_components_with_ifc4x3_classes(scene):
    result = ToolRegistry().call(scene, 'bridge_catalog', {})
    components = result['components']
    for key in ('kappe', 'fahrbahnplatte', 'haupttraeger', 'quertraeger', 'lager', 'kammerwand', 'fluegelwand', 'pfeiler'):
        assert key in components
    assert components['kappe']['ifc4x3'] == {'class': 'IfcBeam', 'predefined_type': 'EDGEBEAM'}
    assert components['pfahl']['scan_observable'] is False
    assert 'haupttraeger' in components['fahrbahnplatte']['liegt_auf']
    assert result['assembly'] and 'Priors' in result['usage']
    assert all(not source.get('skipped') for source in result['sources'])


def test_lookup_by_german_terms_and_verified_profiles(scene):
    result = ToolRegistry().call(scene, 'bridge_catalog', {
        'components': ['Querträger', 'Brückenlager', 'Lagersockel', 'Kappe', 'Raumschiff'], 'include_profiles': True})
    assert set(result['components']) == {'quertraeger', 'lager', 'lagersockel', 'kappe'}
    assert result['not_found'] == ['Raumschiff']
    assert result['components']['lager']['ifc4x3']['predefined_type'] is None  # bearing type only from evidence
    profiles = result['components']['kappe']['profiles']
    assert 1 <= len(profiles) <= 3
    for profile in profiles:
        outer = np.asarray(profile['outer'])
        assert outer.shape[1] == 2 and len(outer) >= 3
        assert outer[:, 1].max() == pytest.approx(0, abs=1e-3)  # v = 0 at the top edge
        assert profile['area_m2'] == pytest.approx(profile['mean_area_from_volume_m2'], rel=.25)
    compact = ToolRegistry().call(scene, 'bridge_catalog', {'components': ['kappe']})['components']['kappe']['profiles']
    assert compact and 'outer' not in compact[0]


def test_semantic_catalog_key_sets_ifc_class_and_predefined_type():
    assert bridge_catalog.ifc_for_semantic('kappe', 'IFC4X3_ADD2') == ('IfcBeam', 'EDGEBEAM')
    assert bridge_catalog.ifc_for_semantic('Quertraeger', 'IFC4X3_ADD2') == ('IfcBeam', 'DIAPHRAGM')
    assert bridge_catalog.ifc_for_semantic('lager', 'IFC4X3_ADD2') == ('IfcBearing', None)
    assert bridge_catalog.ifc_for_semantic('unbekannt', 'IFC4X3_ADD2') is None
    # IFC4 has no IfcBearing: no recommendation instead of an invalid class.
    assert bridge_catalog.ifc_for_semantic('lager', 'IFC4') is None


def test_exported_part_uses_catalog_class(scene):
    tools = ToolRegistry()
    tools.call(scene, 'configure_ifc', {'asset': 'bridge', 'schema': 'IFC4X3_ADD2'})
    selection = tools.call(scene, 'crop_points', {'region': {'min': [0, 0, 0], 'max': [20, 8, 1]}})['selection_id']
    profile = {'outer': [[-.4, 0], [.4, 0], [.4, -.6], [-.4, -.6]]}
    result = tools.call(scene, 'build_profile_part', {'name': 'Kappe Nord', 'semantic': 'kappe', 'profile': profile,
                        'origin': [0, 7, 1], 'axis': [1, 0, 0], 'length_m': 20, 'selection_id': selection})
    assert result['ok'], result
    model = ifcopenshell.open(str(scene.folder / 'reconstruction.ifc'))
    beam = model.by_type('IfcBeam')[0]
    assert beam.Name == 'Kappe Nord' and beam.PredefinedType == 'EDGEBEAM'


def test_alignment_entry_explains_design_elements_and_sample_axes(scene):
    tools = ToolRegistry()
    overview = tools.call(scene, 'bridge_catalog', {})
    assert overview['components']['achse']['ifc4x3']['class'] == 'IfcAlignment'
    assert any('achse' in line for line in overview['assembly'])
    result = tools.call(scene, 'bridge_catalog', {'components': ['Trassierung', 'Pfeilerachse', 'Klothoide']})
    assert set(result['components']) == {'achse', 'pfeiler'}      # Pfeilerachse stays a pier
    axis = result['components']['achse']
    assert {'kreisbogen', 'klothoide', 'ausrundung'} <= set(axis['elemente'])
    assert any('fit_alignment_elements' in step for step in axis['messung'])
    sample = next(item for item in axis['muster'] if item['file'] == 'ifcbridge-model04.ifc')
    assert [e['typ'] for e in sample['lageplan']] == ['bogen', 'gerade']
    assert abs(sample['lageplan'][0]['radius_m']) == pytest.approx(235.7, abs=.5)     # inch model scaled to metres
    assert sample['hoehenplan'][1]['halbmesser_H_m'] == pytest.approx(914.4, abs=.5)
    assert bridge_catalog.ifc_for_semantic('achse', 'IFC4X3_ADD2') is None             # not a built element
