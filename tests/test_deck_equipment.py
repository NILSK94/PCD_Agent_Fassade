"""Deck equipment: several railings, a guardrail with base plates, a fence, a mast and a vehicle."""
import json

import numpy as np
import pytest

from scanbim import stack_core as core
from scanbim.bridge_catalog import bridge_catalog
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry

R, LENGTH, GRADE = 400., 30., .02
RNG = np.random.default_rng(11)


def surface_v(u):
    """Running surface across: left cap, roadway with cross-fall, kerb at 2.2 m, footway."""
    u = np.asarray(u, float)
    return np.where(u < -4.5, .18, np.where(u < 2.2, .02 * u, .15 + .02 * u))


def axis_path(count=61):
    s = np.linspace(0, LENGTH, count)
    a = s / R
    return np.column_stack((R * np.sin(a), R - R * np.cos(a), 5 + GRADE * s))


def box(s0, s1, u0, u1, h0, h1, density, base=None):
    """Points on the surface of a box given in (s, u, h above the local surface)."""
    du, ds, dh = u1 - u0, s1 - s0, h1 - h0
    faces = [(ds * du, 'h0'), (ds * du, 'h1'), (ds * dh, 'u0'), (ds * dh, 'u1'), (du * dh, 's0'), (du * dh, 's1')]
    total = sum(a for a, _ in faces)
    n = max(int(total * density), 8)
    pick = RNG.choice(6, n, p=[a / total for a, _ in faces])
    s = s0 + RNG.random(n) * ds
    u = u0 + RNG.random(n) * du
    h = h0 + RNG.random(n) * dh
    for k, (_, name) in enumerate(faces):
        m = pick == k
        if name == 'h0': h[m] = h0
        if name == 'h1': h[m] = h1
        if name == 'u0': u[m] = u0
        if name == 'u1': u[m] = u1
        if name == 's0': s[m] = s0
        if name == 's1': s[m] = s1
    ref = surface_v(u if base is None else np.full(n, base))
    return np.column_stack((s, u, ref + h))


def deck_points():
    parts = []
    # Running surface with a scan gap in the roadway (s 8..10): there the soffit is the top layer.
    n = 700_000
    s, u = RNG.random(n) * LENGTH, -6.6 + RNG.random(n) * 13.2
    keep = ~((s > 8) & (s < 10) & (u > -3) & (u < 2))
    parts.append(np.column_stack((s[keep], u[keep], surface_v(u[keep]))))
    s, u = RNG.random(150_000) * LENGTH, -5 + RNG.random(150_000) * 10
    parts.append(np.column_stack((s, u, np.full(len(s), -.85))))  # soffit
    # L1 left railing (u = -6.4): posts every 2.0 m, bars every 0.12 m, handrail and chords.
    for sp in np.arange(1., LENGTH - .5, 2.):
        parts.append(box(sp - .03, sp + .03, -6.43, -6.37, 0, 1.1, 30000, base=-6.4))
    for sb in np.arange(1.06, LENGTH - .5, .12):
        if np.min(np.abs((sb - 1.) % 2. - np.array([0, 2.]))) < .05:
            continue
        parts.append(box(sb - .008, sb + .008, -6.41, -6.39, .1, 1.0, 30000, base=-6.4))
    parts.append(box(0, LENGTH, -6.43, -6.37, 1.04, 1.1, 8000, base=-6.4))
    parts.append(box(0, LENGTH, -6.42, -6.38, .07, .1, 8000, base=-6.4))
    # L2 guardrail on the footway (posts u = 2.62, every 1.33 m, post 5 missing), base plates, beam at h .45-.75.
    posts2 = [1. + 1.33 * k for k in range(21) if k != 5]
    for sp in posts2:
        parts.append(box(sp - .03, sp + .03, 2.57, 2.67, 0, .6, 30000, base=2.62))
        parts.append(box(sp - .15, sp + .15, 2.47, 2.77, 0, .02, 30000, base=2.62))
    parts.append(box(0, LENGTH, 2.42, 2.5, .45, .75, 6000, base=2.62))
    # L3 fence (u = 3.3): mesh panel h .05-2.3 with horizontal wires, posts every 3 m.
    for sp in np.arange(1.5, LENGTH, 3.):
        parts.append(box(sp - .04, sp + .04, 3.26, 3.34, 0, 2.35, 25000, base=3.3))
    m = 250_000
    s, h = RNG.random(m) * LENGTH, .05 + RNG.random(m) * 2.25
    wire = (np.abs((h % .2) - .1) < .02) | (np.abs((s % .05) - .025) < .004)
    s, h = s[wire], h[wire]
    parts.append(np.column_stack((s, 3.3 + RNG.normal(0, .004, len(s)), surface_v(np.full(len(s), 3.3)) + h)))
    # L4 right railing (u = 6.4): pairs of flat posts 0.25 m apart every 1.8 m, bars 0.13 m, handrail.
    for sp in np.arange(1.2, LENGTH - .5, 1.8):
        for dp in (0., .25):
            parts.append(box(sp + dp - .01, sp + dp + .01, 6.37, 6.43, 0, 1.2, 30000, base=6.4))
    for sb in np.arange(1.3, LENGTH - .5, .13):
        parts.append(box(sb - .008, sb + .008, 6.39, 6.41, .1, 1.0, 30000, base=6.4))
    parts.append(box(0, LENGTH, 6.37, 6.43, 1.15, 1.2, 8000, base=6.4))
    parts.append(box(0, LENGTH, 6.38, 6.42, .98, 1.0, 8000, base=6.4))
    # Mast next to the left railing and a vehicle on the roadway (both discrete).
    parts.append(box(14 - .08, 14 + .08, -6.1, -5.94, 0, 5., 4000, base=-6.0))
    parts.append(box(20, 24.5, -3., -1.2, .3, 1.6, 1500, base=-2.))
    suv = np.vstack(parts)
    path = axis_path()
    path, station, frames = core.axis(path)
    world = core.to_world(suv[:, 0], suv[:, 1], suv[:, 2], path, station, frames)
    return world + RNG.normal(0, .002, world.shape), posts2


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    points, posts = deck_points()
    store = SceneStore(tmp_path_factory.mktemp('equipment'))
    scene = store.create(points, np.full(points.shape, 120, np.uint8), 'Ausstattung', 'hash')
    scene.posts2 = posts
    return scene


@pytest.fixture(scope='module')
def detection(scene):
    return ToolRegistry().call(scene, 'detect_deck_equipment', {'path': axis_path().tolist()})


def lane_at(detection, u):
    return min(detection['objekte_laengs'], key=lambda lane: abs(lane['u_m'] - u))


def test_every_longitudinal_object_is_found_and_classified(detection):
    lanes = detection['objekte_laengs']
    assert len(lanes) == 4
    assert [lane_at(detection, u)['klasse'] for u in (-6.4, 2.62, 3.3, 6.4)] == \
        ['gelaender', 'schutzeinrichtung', 'zaun', 'gelaender']
    assert lane_at(detection, 2.62)['ifc'] == {'class': 'IfcRailing', 'predefined_type': 'GUARDRAIL'}
    assert lane_at(detection, 3.3)['ifc']['predefined_type'] == 'FENCE'
    # Heights above the local surface despite the cross-fall, the kerb and the scan gap in the roadway.
    assert lane_at(detection, -6.4)['hoehe_m'] == pytest.approx(1.1, abs=.04)
    assert lane_at(detection, 3.3)['hoehe_m'] == pytest.approx(2.35, abs=.06)
    assert detection['oberflaeche']['ueberbau_u_m'][0] == pytest.approx(-6.6, abs=.1)
    assert any(abs(k['u_m'] - 2.2) < .1 for k in detection['oberflaeche']['bordkanten'])
    hints = [o['hinweis'] for o in detection['einzelobjekte']]
    assert any(h.startswith('mast') for h in hints) and any(h.startswith('fahrzeug') for h in hints)


def test_guardrail_posts_feet_anchors_and_missing_post(scene, detection):
    lane = lane_at(detection, 2.62)
    posts = lane['pfosten']
    assert posts['abstand_m'] == pytest.approx(1.33, abs=.01)
    assert posts['anzahl'] == len(scene.posts2)
    assert any(abs(m - (1. + 1.33 * 5)) < .05 for m in posts['fehlende_pfosten_station_m'])
    found = np.array([p['station_m'] for p in lane['pfosten_einzeln']])
    assert np.abs(found - np.asarray(scene.posts2)).max() < .02
    assert posts['fussplatte_median'] is not None
    plate = posts['fussplatte_median']
    assert plate['s_m'][1] - plate['s_m'][0] == pytest.approx(.3, abs=.05)
    beam = [m for m in lane['durchgehende_teile'] if m['h_m'][1] - m['h_m'][0] > .2][0]
    assert beam['h_m'][0] == pytest.approx(.45, abs=.04) and beam['h_m'][1] == pytest.approx(.75, abs=.04)
    # Anchors: post axis on the surface, world coordinates.
    path, station, frames = core.axis(axis_path())
    truth = core.to_world(np.asarray(scene.posts2), np.full(len(scene.posts2), 2.62), surface_v(np.full(len(scene.posts2), 2.62)),
                          path, station, frames)
    anchors = np.asarray(lane['verankerungen_xyz'])
    assert np.linalg.norm(anchors - truth, axis=1).max() < .03


def test_railings_bars_pairs_and_fence_posts(detection):
    left = lane_at(detection, -6.4)
    assert left['pfosten']['abstand_m'] == pytest.approx(2.0, abs=.01)
    assert left['fuellung']['art'] == 'vertikale Fuellstaebe'
    assert left['fuellung']['stababstand_m'] == pytest.approx(.12, abs=.01)
    right = lane_at(detection, 6.4)
    assert right['pfosten']['abstand_m'] == pytest.approx(1.8, abs=.01)
    pairs = [z for z in right['pfosten']['zusatzglieder_je_feld'] if z['art'].startswith('Pfostenpaar')]
    assert pairs and abs(abs(pairs[0]['versatz_zum_pfosten_m']) - .25) < .03
    fence = lane_at(detection, 3.3)
    assert fence['pfosten']['abstand_m'] == pytest.approx(3.0, abs=.02)
    assert fence['fuellung']['art'] == 'Gitter/Netz'


def test_build_guardrail_as_ifc_railing_with_parts(scene, detection):
    tools = ToolRegistry()
    tools.call(scene, 'configure_ifc', {'asset': 'bridge', 'schema': 'IFC4X3_ADD2'})
    lane = lane_at(detection, 2.62)
    built = tools.call(scene, 'build_deck_equipment', {'lane': lane['id'], 'detection_id': detection['detection_id']})
    assert built['ok'] and built['klasse'] == 'schutzeinrichtung'
    assert built['teile']['pfosten'] == len(scene.posts2) and built['teile']['fussplatte'] == len(scene.posts2)
    assert built['teile']['holm/planke'] == 1
    assert built['fit']['metrics']['median_m'] < .02
    rail = tools.call(scene, 'build_deck_equipment', {'lane': lane_at(detection, -6.4)['id']})
    assert rail['ok'] and rail['teile']['fuellstab'] > 150
    import ifcopenshell
    import ifcopenshell.util.element
    model = ifcopenshell.open(str(scene.folder / built['ifc']['file']))
    guard = [r for r in model.by_type('IfcRailing') if r.PredefinedType == 'GUARDRAIL'][0]
    assert len(guard.Representation.Representations[0].Items) == 2 * len(scene.posts2) + 1
    pset = ifcopenshell.util.element.get_psets(guard)['ScanBIM_Equipment']
    assert len(json.loads(pset['Verankerungen_xyz'])) == len(scene.posts2)


def test_catalog_explains_equipment_structure():
    found = bridge_catalog(None, ['Leitplanke'])['components']['ausstattung']
    assert 'schutzeinrichtung' in found['objekte'] and found['messung']
    samples = {m['typ']: m for m in found['aufbau_muster']}
    plate_rail = samples['SE_SuperRail_aufduebeln']
    roles = [p['rolle'] for p in plate_rail['teile']]
    assert roles[:2] == ['fussplatte', 'pfosten'] and 'planke' in roles
    post = next(p for p in plate_rail['teile'] if p['rolle'] == 'pfosten')
    assert post['abstand_m'] == pytest.approx(1.325, abs=.01)
    guard = bridge_catalog(None, ['schutzeinrichtung'])['components']['schutzeinrichtung']
    assert guard['aufbau_muster'] and 'ausstattung' in guard['ausstattung']
