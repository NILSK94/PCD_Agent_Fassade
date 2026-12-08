import numpy as np
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.shape
from ifcopenshell.util.shape_builder import ShapeBuilder
from scanbim.ifc_export import certainly_separated
from scanbim.profile_parts import profile_polygon, sweep_profile

R = 300.
H = np.linspace(0, 80, 65)
PATH = np.column_stack((R * np.sin(H / R), R - R * np.cos(H / R), 10 + .02 * H))


def sweep(u0, u1, v0, v1):
    return sweep_profile(profile_polygon({'outer': [[u0, v1], [u0, v0], [u1, v0], [u1, v1]]}), PATH)


def box(size, rotation, offset):
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size
    faces = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                      [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return corners @ rotation.T + offset, faces


def exact_volume(a, b):
    model = ifcopenshell.file(schema='IFC4')
    builder = ShapeBuilder(model)
    result = model.create_entity('IfcBooleanResult', 'INTERSECTION',
                                 builder.faceted_brep(*a), builder.faceted_brep(*b))
    return ifcopenshell.util.shape.get_volume(ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), result))


def test_curved_neighbours_are_separated_but_overlap_and_containment_are_kept():
    a = sweep(0, 1, -1, 0)
    assert not certainly_separated(*a, *sweep(.9, 2, -1, 0))        # 10 cm overlap
    assert not certainly_separated(*a, *sweep(.2, .4, -.6, -.4))    # contained along the whole curve
    assert not certainly_separated(*sweep(.2, .4, -.6, -.4), *a)    # same, other order
    assert certainly_separated(*a, *sweep(1.02, 2, -1, 0))          # 2 cm gap on a curved axis (80 m, R=300 m)
    assert certainly_separated(*a, *sweep(0, 1, .05, .3))           # 5 cm above


def test_never_separates_intersecting_boxes():
    rng = np.random.default_rng(7)
    separated = 0
    for _ in range(300):
        rotations = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
        a = box(rng.uniform(.2, 3, 3), rotations[0], rng.uniform(-1, 1, 3))
        b = box(rng.uniform(.2, 3, 3), rotations[1], rng.uniform(-1, 1, 3))
        for first, second in ((a, b), (b, a)):
            if certainly_separated(*first, *second):
                separated += 1
                assert exact_volume(first, second) < 1e-9
    assert separated > 20  # the pre-test actually removes pairs
