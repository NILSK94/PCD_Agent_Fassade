"""Small deterministic synthetic IFC models and scans with known errors (tests and demos)."""
from __future__ import annotations

import numpy as np

from .metrics import sample_surface


def box_mesh(low, high):
    low, high = np.asarray(low, float), np.asarray(high, float)
    v = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    f = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                  [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return v, f


def write_box_ifc(path, components, connections=(), schema="IFC4", name="Synthetic bridge"):
    """components: [{guid?, name, ifc_class, predefined_type?, min, max}] as extruded rectangles (SweptSolid)."""
    import ifcopenshell
    import ifcopenshell.api
    import ifcopenshell.guid
    model = ifcopenshell.file(schema=schema)
    run = lambda op, **kw: ifcopenshell.api.run(op, model, **kw)  # noqa: E731
    project = run("root.create_entity", ifc_class="IfcProject", name=name)
    run("unit.assign_unit", units=[run("unit.add_si_unit", unit_type="LENGTHUNIT")])
    context = run("context.add_context", context_type="Model")
    body = run("context.add_context", context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=context)
    site = run("root.create_entity", ifc_class="IfcSite", name="Site")
    facility = run("root.create_entity", ifc_class="IfcBridge" if schema.startswith("IFC4X3") else "IfcBuilding",
                   name="Structure")
    run("aggregate.assign_object", relating_object=project, products=[site])
    run("aggregate.assign_object", relating_object=site, products=[facility])
    products = {}
    for c in components:
        low, high = np.asarray(c["min"], float), np.asarray(c["max"], float)
        size, centre = high - low, (low + high) / 2
        product = run("root.create_entity", ifc_class=c["ifc_class"], name=c["name"],
                      predefined_type=c.get("predefined_type"))
        # deterministic GlobalIds: identical synthetic models are identical files (reproducible sampling seeds)
        product.GlobalId = c.get("guid") or ifcopenshell.guid.compress(
            __import__("uuid").uuid5(__import__("uuid").NAMESPACE_URL, f"scanbim-synthetic:{name}:{c['name']}").hex)
        point = model.createIfcCartesianPoint([float(centre[0]), float(centre[1]), float(low[2])])
        placement = model.createIfcLocalPlacement(None, model.createIfcAxis2Placement3D(point, None, None))
        product.ObjectPlacement = placement
        profile = model.createIfcRectangleProfileDef("AREA", None, model.createIfcAxis2Placement2D(
            model.createIfcCartesianPoint([0.0, 0.0]), None), float(size[0]), float(size[1]))
        solid = model.createIfcExtrudedAreaSolid(profile, model.createIfcAxis2Placement3D(
            model.createIfcCartesianPoint([0.0, 0.0, 0.0]), None, None), model.createIfcDirection([0.0, 0.0, 1.0]), float(size[2]))
        rep = model.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])
        product.Representation = model.createIfcProductDefinitionShape(None, None, [rep])
        run("spatial.assign_container", relating_structure=facility, products=[product])
        for k, hole in enumerate(c.get("openings", [])):
            olow, ohigh = np.asarray(hole["min"], float), np.asarray(hole["max"], float)
            osize, ocentre = ohigh - olow, (olow + ohigh) / 2
            opening = run("root.create_entity", ifc_class="IfcOpeningElement", name=f"{c['name']} opening {k + 1}")
            opening.ObjectPlacement = model.createIfcLocalPlacement(None, model.createIfcAxis2Placement3D(
                model.createIfcCartesianPoint([float(ocentre[0]), float(ocentre[1]), float(olow[2])]), None, None))
            oprofile = model.createIfcRectangleProfileDef("AREA", None, model.createIfcAxis2Placement2D(
                model.createIfcCartesianPoint([0.0, 0.0]), None), float(osize[0]), float(osize[1]))
            osolid = model.createIfcExtrudedAreaSolid(oprofile, model.createIfcAxis2Placement3D(
                model.createIfcCartesianPoint([0.0, 0.0, 0.0]), None, None), model.createIfcDirection([0.0, 0.0, 1.0]), float(osize[2]))
            opening.Representation = model.createIfcProductDefinitionShape(None, None, [
                model.createIfcShapeRepresentation(body, "Body", "SweptSolid", [osolid])])
            model.createIfcRelVoidsElement(ifcopenshell.guid.new(), None, None, None, product, opening)
        products[c["name"]] = product
    for a, b in connections:
        model.createIfcRelConnectsElements(ifcopenshell.guid.new(), None, None, None, None, products[a], products[b])
    model.write(str(path))
    return {name: p.GlobalId for name, p in products.items()}


def scan_from_boxes(components, spacing=0.03, noise=0.002, seed=0, hide_bottom=True):
    """Simulated scan of the box surfaces; bottom faces optionally unobserved (occlusion)."""
    rng = np.random.default_rng(seed)
    pts = []
    for i, c in enumerate(components):
        v, f = box_mesh(c["min"], c["max"])
        if hide_bottom:
            f = f[~np.all(np.isclose(v[f][:, :, 2], np.asarray(c["min"])[2]), axis=1)]
        p, _, _ = sample_surface(v, f, spacing=spacing, max_samples=60_000, seed=seed + i)
        pts.append(p)
    points = np.vstack(pts)
    return points + rng.normal(0, noise, points.shape)


BRIDGE = [
    {"name": "Deck", "ifc_class": "IfcSlab", "predefined_type": "FLOOR", "min": [0, 0, 4.0], "max": [20, 6, 4.4]},
    {"name": "Girder L", "ifc_class": "IfcBeam", "predefined_type": "BEAM", "min": [0, 1, 3.0], "max": [20, 1.6, 4.0]},
    {"name": "Girder R", "ifc_class": "IfcBeam", "predefined_type": "BEAM", "min": [0, 4.4, 3.0], "max": [20, 5.0, 4.0]},
    {"name": "Pier", "ifc_class": "IfcColumn", "predefined_type": "COLUMN", "min": [9.5, 2.5, 0.0], "max": [10.5, 3.5, 3.0]},
]
BRIDGE_CONNECTIONS = [("Girder L", "Deck"), ("Girder R", "Deck")]


def reconstruction_with_known_errors():
    """Deck offset +0.03 m in z, girder L correct, girder R wrong class (IfcMember), pier missing,
    extra parapet added, deck 0.2 m too short."""
    deck = {"name": "Deck", "ifc_class": "IfcSlab", "predefined_type": "FLOOR", "min": [0, 0, 4.03], "max": [19.8, 6, 4.43]}
    return [deck,
            {"name": "Girder L", "ifc_class": "IfcBeam", "predefined_type": "BEAM", "min": [0, 1, 3.0], "max": [20, 1.6, 4.0]},
            {"name": "Girder R", "ifc_class": "IfcMember", "predefined_type": None, "min": [0, 4.4, 3.0], "max": [20, 5.0, 4.0]},
            {"name": "Parapet", "ifc_class": "IfcWall", "predefined_type": None, "min": [0, 0, 4.4], "max": [20, 0.3, 5.4]}]


T = 0.24  # wall/slab thickness behind the scanned inner faces (unobserved)
ROOM = [
    {"name": "Floor slab", "ifc_class": "IfcSlab", "predefined_type": "FLOOR", "min": [-T, -T, -T], "max": [6 + T, 4.5 + T, 0]},
    {"name": "Roof slab", "ifc_class": "IfcSlab", "predefined_type": "ROOF", "min": [-T, -T, 3], "max": [6 + T, 4.5 + T, 3 + T]},
    {"name": "Wall south", "ifc_class": "IfcWall", "predefined_type": "SOLIDWALL", "min": [0, -T, 0], "max": [6, 0, 3],
     "openings": [{"min": [1.2, -T - .01, 0], "max": [2.2, .01, 2.15]}]},
    {"name": "Wall north", "ifc_class": "IfcWall", "predefined_type": "SOLIDWALL", "min": [0, 4.5, 0], "max": [6, 4.5 + T, 3],
     "openings": [{"min": [3.1, 4.49, .9], "max": [4.7, 4.5 + T + .01, 2.2]}]},
    {"name": "Wall west", "ifc_class": "IfcWall", "predefined_type": "SOLIDWALL", "min": [-T, -T, 0], "max": [0, 4.5 + T, 3]},
    {"name": "Wall east", "ifc_class": "IfcWall", "predefined_type": "SOLIDWALL", "min": [6, -T, 0], "max": [6 + T, 4.5 + T, 3]},
    {"name": "Door", "ifc_class": "IfcDoor", "predefined_type": "DOOR", "min": [1.2, -.14, 0], "max": [2.2, -.1, 2.15]},
    {"name": "Window", "ifc_class": "IfcWindow", "predefined_type": "WINDOW", "min": [3.1, 4.6, .9], "max": [4.7, 4.64, 2.2]},
]
ROOM_CONNECTIONS = [("Wall south", "Floor slab"), ("Wall north", "Floor slab"), ("Wall west", "Floor slab"),
                    ("Wall east", "Floor slab"), ("Roof slab", "Wall south"), ("Roof slab", "Wall north"),
                    ("Roof slab", "Wall west"), ("Roof slab", "Wall east")]


# ---------------------------------------------------------------- synthetic two-span girder bridge
# x along the bridge (two 15 m spans), y across (8 m), z up; classes follow scanbim/data/bridge_catalog.json (IFC4X3).
def _girders(x0=-0.5, x1=30.5):
    return [{"name": "Main girder 1", "ifc_class": "IfcBeam", "min": [x0, 2.6, 5.2], "max": [x1, 3.2, 6.0]},
            {"name": "Main girder 2", "ifc_class": "IfcBeam", "min": [x0, 4.8, 5.2], "max": [x1, 5.4, 6.0]}]


BRIDGE_GT = [
    {"name": "Abutment west", "ifc_class": "IfcWall", "min": [-1.0, 0, 0], "max": [0, 8, 5.0]},
    {"name": "Abutment east", "ifc_class": "IfcWall", "min": [30, 0, 0], "max": [31, 8, 5.0]},
    {"name": "Pier", "ifc_class": "IfcColumn", "predefined_type": "PIERSTEM", "min": [14.4, 2.4, 0], "max": [15.6, 5.6, 5.0]},
    {"name": "Bearing W1", "ifc_class": "IfcBearing", "min": [-0.45, 2.65, 5.0], "max": [-0.05, 3.15, 5.2]},
    {"name": "Bearing W2", "ifc_class": "IfcBearing", "min": [-0.45, 4.85, 5.0], "max": [-0.05, 5.35, 5.2]},
    {"name": "Bearing P1", "ifc_class": "IfcBearing", "min": [14.7, 2.65, 5.0], "max": [15.3, 3.15, 5.2]},
    {"name": "Bearing P2", "ifc_class": "IfcBearing", "min": [14.7, 4.85, 5.0], "max": [15.3, 5.35, 5.2]},
    {"name": "Bearing E1", "ifc_class": "IfcBearing", "min": [30.05, 2.65, 5.0], "max": [30.45, 3.15, 5.2]},
    {"name": "Bearing E2", "ifc_class": "IfcBearing", "min": [30.05, 4.85, 5.0], "max": [30.45, 5.35, 5.2]},
    *_girders(),
    {"name": "Deck slab", "ifc_class": "IfcSlab", "min": [-0.5, 0, 6.0], "max": [30.5, 8, 6.3]},
    {"name": "Edge beam north", "ifc_class": "IfcBeam", "predefined_type": "EDGEBEAM", "min": [-0.5, 7.5, 6.3], "max": [30.5, 8, 6.55]},
    {"name": "Edge beam south", "ifc_class": "IfcBeam", "predefined_type": "EDGEBEAM", "min": [-0.5, 0, 6.3], "max": [30.5, 0.5, 6.55]},
    {"name": "Railing north", "ifc_class": "IfcRailing", "predefined_type": "HANDRAIL", "min": [-0.5, 7.84, 6.55], "max": [30.5, 7.9, 7.55]},
    {"name": "Railing south", "ifc_class": "IfcRailing", "predefined_type": "HANDRAIL", "min": [-0.5, 0.1, 6.55], "max": [30.5, 0.16, 7.55]},
]
BRIDGE_GT_CONNECTIONS = [("Main girder 1", "Deck slab"), ("Main girder 2", "Deck slab"),
                         ("Edge beam north", "Deck slab"), ("Edge beam south", "Deck slab")]


def bridge_scan(spacing=0.05, noise=0.003, seed=3, terrain=True):
    """Simulated TLS-like scan: visible surfaces only (contact faces hidden), plus unmodelled terrain."""
    rng = np.random.default_rng(seed)
    boxes = [(np.asarray(c["min"], float), np.asarray(c["max"], float)) for c in BRIDGE_GT]
    clouds = []
    for i, (low, high) in enumerate(boxes):
        v, f = box_mesh(low, high)
        p, _, _ = sample_surface(v, f, spacing=spacing, max_samples=400_000, seed=seed + i)
        hidden = p[:, 2] < 0.01
        for j, (lo, hi) in enumerate(boxes):
            if j != i:
                hidden |= np.all((p >= lo - 0.01) & (p <= hi + 0.01), axis=1)
        clouds.append(p[~hidden])
    if terrain:
        x, y = np.meshgrid(np.arange(-8, 39, spacing * 2), np.arange(-6, 14, spacing * 2))
        g = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        inside = np.zeros(len(g), bool)
        for lo, hi in boxes:
            inside |= np.all((g[:, :2] >= lo[:2]) & (g[:, :2] <= hi[:2]), axis=1)
        clouds.append(g[~inside] + [0, 0, 0.0])
    points = np.vstack(clouds)
    points = points + rng.normal(0, noise, points.shape)
    colors = np.clip(rng.normal(150, 12, points.shape), 0, 255).astype(np.uint8)
    return points, colors
