"""Extract a bridge component catalog (priors) from example IFC bridge models.

Usage:  python scripts/extract_bridge_catalog.py IFC_Muster_Objektkataloge scanbim/data/bridge_catalog.json

For every product with evaluable geometry the script classifies the component by its name
(German/English patterns below), measures its extent along/across its horizontal main axis,
cuts the cross-section at mid-length for elongated components (frame as in section_series:
u = horizontal across, pointing away from the bridge centre line, v = up, v = 0 at the top of
the section) and derives contacts ("liegt_auf" = rests on, "grenzt_an" = adjoins) between components from sampled
surface points. The output contains priors for semantics, IFC classes, plausible dimensions,
cross-section templates and typical neighbourhoods. It is not a geometry source for any scan.
"""
from __future__ import annotations

import json
import multiprocessing
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.shape
import shapely
from scipy.spatial import cKDTree

# (key, name pattern, label, role, recommended IFC4X3 class, predefined type, scan-observable, note)
# Labels keep the German term in parentheses so German search terms still match; roles are German API values.
RULES = [
    ("fuge", r"fuge", "Joint (Fuge: expansion/dummy/construction joint)", "Ausstattung", "IfcBuildingElementProxy", None, True,
     "Linear detail; visible in the scan as an edge/gap, usually no body of its own."),
    ("kappenabschluss", r"kappenabschluss|[uü]e?bergang_kappe", "Edge beam end piece (Kappenabschluss)", "Ausstattung", "IfcBeam",
     "EDGEBEAM", True, "Short end piece of the edge beam at abutment/wing wall."),
    ("schutzeinrichtung", r"schutzeinrichtung|superrail|guardrail|schutzplanke|se_mittelpfeiler|_se\b|mittelpfeiler_se",
     "Vehicle restraint system / guardrail (Fahrzeug-Rueckhaltesystem / Schutzeinrichtung)", "Ausstattung", "IfcRailing",
     "GUARDRAIL", True, "Posts at regular spacing plus rail; rail as a profile extrusion along the axis."),
    ("gelaender", r"gel[aä]e?nder|handrail|railing|balustrade", "Railing (Gelaender)", "Ausstattung", "IfcRailing", "HANDRAIL", True,
     "Stands on the edge beam; measure the post spacing, handrail as a profile."),
    ("kappe", r"kappe|edge ?beam|cornice", "Edge beam (Kappe, Brueckenkappe)", "Ausstattung", "IfcBeam", "EDGEBEAM", True,
     "Rests on the cantilever of the deck slab; profile with kerb (Schrammbord), cornice, drip groove. Samples use IfcBeam."),
    ("quertraeger", r"quertr[aä]e?ger|diaphragm|cross ?girder|endquertr", "Cross girder (Quertraeger)", "Ueberbau", "IfcBeam",
     "DIAPHRAGM", True, "Above the bearing axes between the main girders; in the scan often visible only from below/at the end face."),
    ("pfeilerkopf", r"piercap|pfeilerkopf|pfeilerriegel", "Pier cap / crossbeam (Pfeilerkopf / Riegel)", "Unterbau", "IfcBeam",
     "PIERCAP", True, ""),
    ("haupttraeger", r"fertigteil(?!.*platte)|girder|haupttr[aä]e?ger|stahltr[aä]e?ger|t-?tr[aä]e?ger",
     "Main girder / precast girder (Haupttraeger / Fertigteiltraeger)", "Ueberbau", "IfcBeam", None, True,
     "Longitudinal girder below the deck slab; identical cross-section, regular axis spacing. PredefinedType candidates "
     "T_BEAM, GIRDER_SEGMENT only from evidence."),
    ("fahrbahnplatte", r"ortbeton|^deck|deck [a-z]$|[uü]e?berbau_(nord|s[uü]e?d)|[uü]e?berbau(?!.*(quertr|fertigteil|kappe|lager))|fahrbahnplatte|^slab( \d+)?$|generalstructure",
     "Deck slab / superstructure, cast in place (Fahrbahnplatte / Ueberbau, Ortbeton)", "Ueberbau", "IfcSlab", None, True,
     "Bridge deck slab with cantilevers and cross-fall; facility part SUPERSTRUCTURE/DECK. No dedicated slab type in IFC4X3."),
    ("belag", r"belag|asphalt|wearing|surfacing", "Surfacing (Fahrbahnbelag)", "Ausstattung", "IfcSlab", "WEARING", True,
     "Thin layer on the deck slab between the edge beams; alternatively IfcCourse PAVEMENT."),
    ("bordstein", r"bordstein|kerb|schrammbord|fahrbahnabschlussprofil", "Kerb / roadway edge profile (Bordstein / Fahrbahnabschluss)",
     "Ausstattung", "IfcKerb", None, True, ""),
    ("fahrbahnuebergang", r"fahrbahn[uü]e?bergang|expansion", "Expansion joint (Fahrbahnuebergang)", "Ausstattung", "IfcDiscreteAccessory",
     "EXPANSION_JOINT_DEVICE", True, "Transverse to the axis at the superstructure ends above the backwall."),
    ("lagersockel", r"lagersockel|pedestal|plinth", "Bearing plinth (Lagersockel)", "Unterbau", "IfcBuildingElementProxy", "ELEMENT", True,
     "Plinth under each bearing on the abutment/pier shelf. No unambiguous IFC4X3 class."),
    ("lager", r"(?<!wider)lager(?!sockel)|bearing", "Bearing (Lager)", "Unterbau", "IfcBearing", None, True,
     "Between bearing plinth and superstructure/cross girder; set the bearing type (ELASTOMERIC, POT, ...) only from evidence."),
    ("kammerwand", r"kammerwand|backwall|ballast", "Backwall (Kammerwand)", "Unterbau", "IfcWall", None, True,
     "Upper closing wall of the abutment behind the superstructure end; facility part ABUTMENT."),
    ("fluegelwand", r"fl[uü]e?gelwand|wing ?wall", "Wing wall (Fluegelwand)", "Unterbau", "IfcWall", "RETAININGWALL", True,
     "Adjoins the abutment laterally and retains the embankment."),
    ("widerlager", r"widerlager|abutment", "Abutment wall (Widerlagerwand)", "Unterbau", "IfcWall", None, True, "Facility part ABUTMENT."),
    ("pfeiler", r"pfeiler|mittelpfeile|pier|^column$|stuetze|st[uü]tze|wand_mitte", "Pier / column (Pfeiler / Stuetze)", "Unterbau",
     "IfcColumn", "PIERSTEM", True, "Wall-type pier or round column; facility part PIER."),
    ("fundament", r"fundament|footing|pfahlkopfplatte|pile ?cap", "Foundation (Fundament)", "Gruendung", "IfcFooting", None, False,
     "Type (PAD_FOOTING, PILE_CAP, STRIP_FOOTING) only from evidence. Mostly below ground; visible in the scan only exceptionally. "
     "Do not add without evidence."),
    ("sauberkeitsschicht", r"sauberkeit|blinding", "Blinding layer (Sauberkeitsschicht)", "Gruendung", "IfcSlab", "BASESLAB", False,
     "Not observable in the scan."),
    ("pfahl", r"pfahl|pile", "Pile (Pfahl)", "Gruendung", "IfcPile", None, False, "Not observable in the scan; samples: bored piles d=0.9 m."),
    ("seil", r"cable|seil|hanger|\b[ms]s\d+", "Cable / hanger (Seil / Haenger)", "Ueberbau", "IfcMember", None, True,
     "Main suspension cable SUSPENSION_CABLE, hanger SUSPENDER; sample 05 uses IfcTendon."),
    ("entwaesserung", r"entw[aä]e?sserung|drain|kerbdrain|rinne|ablauf", "Drainage (Entwaesserung)", "Ausstattung", "IfcPipeSegment",
     None, True, "Gutter (GUTTER) or pipe only from evidence."),
    ("boeschungstreppe", r"b[oö]e?sch(ungs)?_?treppe|treppe_?b[oö]e?sch|^stufe\d*$", "Slope stairs (Boeschungstreppe)", "Umfeld",
     "IfcStair", "STRAIGHT_RUN_STAIR", True, ""),
    ("boeschung", r"b[oö]e?schung|damm|verzeihungsbereich|f[uü]llmassen|mutterboden", "Embankment slope / dam (Boeschung / Damm)", "Umfeld",
     "IfcEarthworksFill", "EMBANKMENT", True, "Terrain surface; surface from the scan, volume only as a hypothesis."),
    ("pflaster", r"pflaster", "Slope paving (Boeschungspflaster)", "Umfeld", "IfcCourse", None, True, ""),
    ("laermschutzwand", r"l[aä]e?rmschutz", "Noise barrier (Laermschutzwand)", "Ausstattung", "IfcWall", None, True, ""),
    ("strasse", r"stra(ss|ß)e|rifa|road", "Road body / approach (Strassenkoerper / Anschluss)", "Umfeld", "IfcPavement", None, True,
     "Adjoining roadway outside the structure."),
]
SKIP = r"^ground$|hilfswand|modelltext|jahreszahl|kritische?r ?punkt|beschriftung|projektnullpunkt|verankerung|kopfplatte|allgemeines modell"
PATTERNS = [(key, re.compile(pattern, re.I)) for key, pattern, *_ in RULES]


def classify(name):
    name = name or ""
    if re.search(SKIP, name, re.I):
        return None
    head = name.split(":")[0]
    for key, pattern in PATTERNS:
        if pattern.search(head) or pattern.search(name):
            return key
    return None


def sample_surface(vertices, faces, density, rng):
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    count = rng.poisson(np.maximum(area * density, 0))
    index = np.repeat(np.arange(len(tri)), count)
    a, b = rng.random((2, len(index)))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    points = tri[index, 0] + a[:, None] * (tri[index, 1] - tri[index, 0]) + b[:, None] * (tri[index, 2] - tri[index, 0])
    return np.vstack((vertices, points))


def main_axes(vertices):
    xy = vertices[:, :2] - vertices[:, :2].mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(xy.T) + np.eye(2) * 1e-12)
    along = vectors[:, 1]
    return along, np.array([-along[1], along[0]])


def mid_section(vertices, faces, along, across_sign):
    """Cross-section polygon at mid-length in (u across, v up), v = 0 at the section top."""
    axis = np.r_[along, 0.]
    station = vertices @ axis
    middle = (station.min() + station.max()) / 2
    distance = station - middle
    tri = faces[np.ptp(np.sign(distance[faces]), axis=1) > 0]
    if not len(tri):
        return None
    segments = []
    for corner in tri:
        d = distance[corner]
        p = vertices[corner]
        crossing = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (d[i] > 0) != (d[j] > 0):
                t = d[i] / (d[i] - d[j])
                crossing.append(p[i] + t * (p[j] - p[i]))
        if len(crossing) == 2:
            segments.append(crossing)
    if not segments:
        return None
    u_axis = np.r_[-along[1], along[0], 0.] * across_sign
    seg = np.asarray(segments)
    uv = np.stack((seg @ u_axis, seg[..., 2]), axis=-1)
    lines = shapely.MultiLineString([line.tolist() for line in np.round(uv, 5)])
    polygons = list(shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.node(lines)))))
    if not polygons:
        return None
    shape = shapely.union_all(polygons)
    shape = max(shapely.get_parts(shape), key=lambda g: g.area) if shape.geom_type != "Polygon" else shape
    if shape.area < 1e-4:
        return None
    shape = shape.simplify(.003)
    minx, miny, maxx, maxy = shape.bounds
    centre_u = (minx + maxx) / 2
    outer = np.asarray(shape.exterior.coords)[:-1] - [centre_u, maxy]
    if len(outer) > 80:
        shape = shape.simplify(.01)
        outer = np.asarray(shape.exterior.coords)[:-1] - [centre_u, maxy]
    return {"outer": np.round(outer, 4).tolist(), "area_m2": round(float(shape.area), 4),
            "width_m": round(maxx - minx, 3), "height_m": round(maxy - miny, 3),
            "hole_count": len(shape.interiors)}


def load(path):
    model = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    iterator = ifcopenshell.geom.iterator(settings, model, multiprocessing.cpu_count())
    items = []
    if iterator.initialize():
        while True:
            shape = iterator.get()
            product = model.by_id(shape.id)
            if product.is_a("IfcElement"):
                vertices = np.asarray(ifcopenshell.util.shape.get_vertices(shape.geometry), float)
                faces = np.asarray(ifcopenshell.util.shape.get_faces(shape.geometry), int)
                if len(vertices) >= 4 and len(faces):
                    items.append({"name": product.Name or "", "class": product.is_a(), "vertices": vertices, "faces": faces})
            if not iterator.next():
                break
    names = Counter((p.is_a(), classify(p.Name)) for p in model.by_type("IfcElement"))
    header = model.header.file_name
    return model.schema, items, names, header


NO_PROFILE = {"gelaender", "schutzeinrichtung", "fuge", "boeschungstreppe", "boeschung", "strasse", "entwaesserung", "seil"}


def closed_volume(vertices, faces):
    """Volume of a closed, consistently oriented triangle mesh (welded first), else None."""
    vertices, index = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        return None
    tri = vertices[faces]
    return abs(float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6)


BRIDGE_FILE = re.compile(r"bruecke|br[uü]cke|bridge", re.I)


def local_side(samples, contact, radius=.6):
    """Median height of an element around contact points minus contact height (+: above)."""
    tree = cKDTree(samples[:, :2])
    offsets = []
    for point in contact[:: max(len(contact) // 60, 1)]:
        near = tree.query_ball_point(point[:2], radius)
        if near:
            offsets.append(np.median(samples[near, 2]) - point[2])
    return float(np.median(offsets)) if offsets else 0.


def extract(folder):
    rng = np.random.default_rng(0)
    rules = {key: rest for key, _, *rest in RULES}
    components = defaultdict(lambda: {"observed_classes": Counter(), "aliases": Counter(), "dims": [], "profiles": [],
                                      "on_top_of": Counter(), "carries": Counter(), "adjacent_to": Counter(), "sources": set()})
    sources, unclassified = [], Counter()
    for path in sorted(Path(folder).glob("*.ifc")):
        if not BRIDGE_FILE.search(path.name):
            sources.append({"file": path.name, "skipped": "not a bridge model (only bridges are used for component priors)"})
            continue
        schema, items, names, header = load(path)
        for (ifc_class, key), count in names.items():
            if key:
                components[key]["observed_classes"][ifc_class] += count
                components[key]["sources"].add(path.name)
        classified = []
        for item in items:
            key = classify(item["name"])
            if key is None:
                if not re.search(SKIP, item["name"], re.I):
                    unclassified[(item["class"], item["name"].split(":")[0][:40])] += 1
                continue
            item["key"] = key
            classified.append(item)
        sources.append({"file": path.name, "schema": schema, "originating_system": header.originating_system,
                        "elements_with_geometry": len(items), "classified": len(classified)})
        if not classified:
            continue
        superstructure = [i["vertices"] for i in classified if rules[i["key"]][1] == "Ueberbau"]
        reference = np.vstack(superstructure or [i["vertices"] for i in classified])
        bridge_along, _ = main_axes(reference)
        bridge_centre = reference[:, :2].mean(axis=0)
        for item in classified:
            v, f = item["vertices"], item["faces"]
            along, across = main_axes(v)
            length = float(np.ptp(v[:, :2] @ along))
            width = float(np.ptp(v[:, :2] @ across))
            height = float(np.ptp(v[:, 2]))
            entry = components[item["key"]]
            entry["aliases"][item["name"].split(":")[0][:60]] += 1
            entry["dims"].append((length, width, height, path.name))
            item["bounds"] = (v.min(axis=0), v.max(axis=0))
            item["samples"] = sample_surface(v, f, 6., rng)
            parallel = abs(along @ bridge_along) > .9
            per_source = sum(1 for known in entry["profiles"] if known["source"] == path.name)
            if item["key"] not in NO_PROFILE and length > 2 and length > 3 * width and per_source < 2:
                side = np.sign((v[:, :2].mean(axis=0) - bridge_centre) @ np.array([-along[1], along[0]])) or 1.
                profile = mid_section(v, f, along, side)
                volume = closed_volume(v, f)
                mean_area = volume / length if volume else None
                # Keep only prismatic, verified sections: the mid-length cut must match volume/length.
                if profile and mean_area and abs(profile["area_m2"] - mean_area) <= .25 * mean_area                         and shapely.Polygon(profile["outer"]).is_valid and not any(
                        abs(known["width_m"] - profile["width_m"]) < .01 and abs(known["height_m"] - profile["height_m"]) < .01
                        and abs(known["area_m2"] - profile["area_m2"]) < .005 for known in entry["profiles"]):
                    profile["mean_area_from_volume_m2"] = round(mean_area, 4)
                    profile.update(source=path.name, name=item["name"].split(":")[0][:60],
                                   length_m=round(length, 2), parallel_to_bridge_axis=bool(parallel))
                    entry["profiles"].append(profile)
        trees = [cKDTree(item["samples"]) for item in classified]
        for i, a in enumerate(classified):
            for j, b in enumerate(classified):
                if j <= i:
                    continue
                lo = np.maximum(a["bounds"][0], b["bounds"][0])
                hi = np.minimum(a["bounds"][1], b["bounds"][1])
                if np.any(lo > hi + .05):
                    continue
                pairs = trees[i].query_ball_tree(trees[j], .05)
                touching = [k for k, near in enumerate(pairs) if near]
                if len(touching) < 3:
                    continue
                contact = a["samples"][touching]
                a_side, b_side = local_side(a["samples"], contact), local_side(b["samples"], contact)
                if a_side > .02 and b_side < -.02:
                    components[a["key"]]["on_top_of"][b["key"]] += 1
                    components[b["key"]]["carries"][a["key"]] += 1
                elif b_side > .02 and a_side < -.02:
                    components[b["key"]]["on_top_of"][a["key"]] += 1
                    components[a["key"]]["carries"][b["key"]] += 1
                elif a["key"] != b["key"]:
                    components[a["key"]]["adjacent_to"][b["key"]] += 1
                    components[b["key"]]["adjacent_to"][a["key"]] += 1
        print(f"{path.name}: {schema}, {len(items)} bodies, {len(classified)} classified", file=sys.stderr)

    catalog = {}
    for key, label, role, ifc_class, predefined, observable, note in [(k, *r) for k, _, *r in RULES]:
        if key not in components:
            continue
        entry = components[key]
        dims = np.array([d[:3] for d in entry["dims"]]) if entry["dims"] else np.zeros((0, 3))
        stats = {}
        for index, label_dim in enumerate(("length_m", "width_m", "height_m")):
            if len(dims):
                stats[label_dim] = [round(float(x), 3) for x in np.quantile(dims[:, index], [0, .5, 1])]
        catalog[key] = {
            "label": label, "role": role, "scan_observable": observable,
            "ifc4x3": {"class": ifc_class, "predefined_type": predefined},
            "observed_ifc_classes": dict(entry["observed_classes"].most_common()),
            "aliases": [name for name, _ in entry["aliases"].most_common(8)],
            "sample_count": int(len(dims)), "sources": sorted(entry["sources"]),
            "dimensions_min_median_max": stats,
            "relations": {"liegt_auf": dict(entry["on_top_of"].most_common(6)),
                          "traegt": dict(entry["carries"].most_common(6)),
                          "grenzt_an": dict(entry["adjacent_to"].most_common(8))},
            "profiles": entry["profiles"],
            "note": note,
        }
    return {"version": 1,
            "description": "Priors from sample IFC bridges: component terms, IFC4X3 classes, dimension ranges, "
                           "cross-section templates (u lateral outwards, v up, v=0 top edge) and typical neighbourhoods. "
                           "Not a geometry source for a scan.",
            "sources": sources, "components": catalog,
            "unclassified": [{"class": c, "name": n, "count": k} for (c, n), k in unclassified.most_common(40)]}


def extract_alignments(folder):
    """Alignment segments (plan and vertical) of the sample bridges, metres.

    IFC4X2 IfcAlignmentCurve (IfcLineSegment2D, IfcCircularArcSegment2D, IfcTransitionCurveSegment2D,
    IfcAlignment2DVerSeg*) and IFC4X3 IfcAlignmentHorizontalSegment/IfcAlignmentVerticalSegment
    design parameters. Priors for typical element sequences, radii and gradients only.
    """
    import ifcopenshell.util.unit
    out = []
    for path in sorted(Path(folder).glob("*.ifc")):
        model = ifcopenshell.open(str(path))
        scale = ifcopenshell.util.unit.calculate_unit_scale(model)
        horizontal, vertical = [], []
        kinds = {"IfcLineSegment2D": "gerade", "IfcCircularArcSegment2D": "bogen", "IfcTransitionCurveSegment2D": "uebergangsbogen"}
        try:
            curves = model.by_type("IfcAlignmentCurve")
        except RuntimeError:
            curves = []
        for curve in curves:  # IFC4X2: segments in alignment order
            for segment in curve.Horizontal.Segments:
                seg = segment.CurveGeometry
                item = {"typ": kinds.get(seg.is_a(), seg.is_a()), "laenge_m": round(seg.SegmentLength * scale, 3)}
                if seg.is_a("IfcCircularArcSegment2D"):
                    item["radius_m"] = round(seg.Radius * scale * (1 if seg.IsCCW else -1), 3)
                if seg.is_a("IfcTransitionCurveSegment2D"):
                    item["kurventyp"] = str(seg.TransitionCurveType)
                horizontal.append(item)
            for seg in (curve.Vertical.Segments if curve.Vertical else []):
                item = {"typ": "gerade" if seg.is_a("IfcAlignment2DVerSegLine") else "ausrundung",
                        "laenge_m": round(seg.HorizontalLength * scale, 3),
                        "neigung_start_prozent": round(seg.StartGradient * 100, 3)}
                if seg.is_a("IfcAlignment2DVerSegParabolicArc"):
                    item["halbmesser_H_m"] = round(seg.ParabolaConstant * scale * (-1 if seg.IsConvex else 1), 1)
                if seg.is_a("IfcAlignment2DVerSegCircularArc"):
                    item["halbmesser_H_m"] = round(seg.Radius * scale * (-1 if seg.IsConvex else 1), 1)
                vertical.append(item)
        for kind, target in (("IfcAlignmentHorizontalSegment", horizontal), ("IfcAlignmentVerticalSegment", vertical)):
            try:
                segments = model.by_type(kind)
            except RuntimeError:
                continue
            for seg in segments:
                item = {"typ": str(seg.PredefinedType), "laenge_m": round(seg.SegmentLength * scale, 3)}
                if kind.endswith("HorizontalSegment"):
                    for attr, label in (("StartRadiusOfCurvature", "radius_start_m"), ("EndRadiusOfCurvature", "radius_ende_m")):
                        if getattr(seg, attr):
                            item[label] = round(getattr(seg, attr) * scale, 3)
                else:
                    item["neigung_start_prozent"] = round(seg.StartGradient * 100, 3)
                    if seg.RadiusOfCurvature:
                        item["halbmesser_H_m"] = round(seg.RadiusOfCurvature * scale, 1)
                target.append(item)
        if horizontal or vertical:
            bridge = [b.PredefinedType for b in model.by_type("IfcBridge")] if model.schema != "IFC2X3" else []
            out.append({"file": path.name, "schema": model.schema, "bridge_type": bridge[0] if bridge else None,
                        "lageplan": horizontal, "hoehenplan": vertical})
    return out


EQUIPMENT = re.compile(r"(?i)gel[aä]e?nder|railing|guardrail|schutzplanke|schutzeinrichtung|superrail|zaun|fence")


def _equipment_parts(vertices, faces):
    """Split one railing body into connected parts and name them by shape, size and repetition."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    key = np.round(vertices, 4)
    _, merged = np.unique(key, axis=0, return_inverse=True)
    merged = merged.ravel()
    a, b = merged[faces[:, [0, 1, 2]].ravel()], merged[faces[:, [1, 2, 0]].ravel()]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(merged.max() + 1,) * 2)
    _, label = connected_components(graph, directed=False)
    label = label[merged]
    centre = vertices[:, :2].mean(0)
    xy = vertices[:, :2] - centre
    w, v = np.linalg.eigh(np.cov(xy.T))
    along, across = v[:, 1], np.array([-v[1, 1], v[0, 1]])
    s, n, z = xy @ along, xy @ across, vertices[:, 2]
    # Bottom line z_b(s) of the whole railing (gradient), heights relative to it.
    bins = np.linspace(s.min(), s.max(), 20)
    idx = np.clip(np.digitize(s, bins) - 1, 0, len(bins) - 2)
    lows = np.array([[s[idx == i].mean(), z[idx == i].min()] for i in range(len(bins) - 1) if np.any(idx == i)])
    slope, offset = np.polyfit(lows[:, 0], lows[:, 1], 1)
    h = z - (offset + slope * s)
    length = float(np.ptp(s))
    groups = defaultdict(list)
    for k in np.unique(label):
        m = label == k
        dims = (float(np.ptp(s[m])), float(np.ptp(n[m])), float(np.ptp(h[m])))
        if dims[0] >= .5 * length:
            # Longitudinal member: height across at mid length.
            mid = m & (np.abs(s - np.median(s[m])) < .3)
            dims = (dims[0], float(np.ptp(n[mid])) if mid.any() else dims[1], float(np.ptp(h[mid])) if mid.any() else dims[2])
            low = float(np.min(h[mid])) if mid.any() else float(h[m].min())
            groups[("laengs", round(dims[1], 2), round(dims[2], 2), round(low, 2))].append((float(s[m].mean()), float(n[m].mean()), low))
        else:
            groups[("kurz", round(dims[0], 3), round(dims[1], 3), round(dims[2], 3))].append(
                (float(s[m].mean()), float(n[m].mean()), float(h[m].min())))
    posts_n = None
    parts = []
    for (kind, d0, d1, d2), items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        items = np.asarray(items)
        spacing = float(np.median(np.diff(np.sort(items[:, 0])))) if len(items) > 2 else None
        # Role values (planke = rail, gurt/holm = chord/top rail, fussplatte = base plate, pfosten = post,
        # fuellstab = infill bar, abstandhalter/halter = spacer/bracket) are German catalog API values.
        if kind == "laengs":  # key: across width, height, bottom above the railing foot
            for item in items:
                role = "planke" if d1 >= .25 and .3 <= item[2] <= .7 else "gurt/holm"
                parts.append({"rolle": role, "anzahl": 1, "breite_quer_m": d0, "hoehe_m": d1,
                              "h_von_m": round(float(item[2]), 3), "quer_m": round(float(item[1]), 3)})
            continue
        if len(items) < 3:
            continue
        if d0 >= .8:
            role = "gurt/holm (je Feld)"
        elif d2 <= .03:
            role = "fussplatte"
        elif d2 >= .5 and spacing and spacing >= .8:
            role = "pfosten"
        elif d2 >= .3 and spacing and spacing < .3:
            role = "fuellstab"
        else:
            role = "abstandhalter/halter"
        parts.append({"rolle": role, "anzahl": len(items), "abmessungen_m": [d0, d1, d2],
                      "h_von_m": round(float(np.median(items[:, 2])), 3), "abstand_m": round(spacing, 3) if spacing else None,
                      "quer_m": round(float(np.median(items[:, 1])), 3)})
        if role == "pfosten" and posts_n is None:
            posts_n = float(np.median(items[:, 1]))
    if posts_n is not None:
        for part in parts:
            part["quer_zum_pfosten_m"] = round(part.pop("quer_m") - posts_n, 3)
    order = {"fussplatte": 0, "pfosten": 1, "abstandhalter/halter": 2, "planke": 3, "fuellstab": 4, "gurt/holm": 5,
             "gurt/holm (je Feld)": 6}
    return round(length, 2), round(float(np.ptp(h)), 3), sorted(parts, key=lambda p: order.get(p["rolle"], 9))


def extract_equipment(folder):
    """Structure of railings / vehicle restraint systems in the samples: parts, sizes, heights, spacing."""
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    out, seen = [], set()
    for path in sorted(Path(folder).glob("*.ifc")):
        model = ifcopenshell.open(str(path))
        for product in model.by_type("IfcProduct"):
            name = product.Name or ""
            type_name = (product.ObjectType or name).split(":")[1] if ":" in (product.ObjectType or name) else name
            if not (product.is_a("IfcRailing") or EQUIPMENT.search(name)) or not product.Representation:
                continue
            if (path.name, type_name) in seen:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, product)
            except RuntimeError:
                continue
            vertices = ifcopenshell.util.shape.get_vertices(shape.geometry)
            faces = ifcopenshell.util.shape.get_faces(shape.geometry)
            if len(faces) < 12:
                continue
            seen.add((path.name, type_name))
            length, height, parts = _equipment_parts(np.asarray(vertices, float), np.asarray(faces, int))
            items = product.Representation.Representations[0].Items
            out.append({"file": path.name, "name": name.split(":")[0] if ":" in name else name, "typ": type_name,
                        "ifc_class": product.is_a(), "predefined_type": getattr(product, "PredefinedType", None),
                        "koerper_items": len(items), "laenge_m": length, "hoehe_m": height, "teile": parts})
    return out


def extract_bearings(folder):
    """Bearing stacks of the samples: bearing size, plinth below, support and superstructure part, gaps."""
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    support = re.compile(r"(?i)pfeiler|widerlager|pier|abutment|unterbau|sockel|lager|quertr|tr.ger|berbau|slab|platte")
    out = []
    for path in sorted(Path(folder).glob("*.ifc")):
        if not BRIDGE_FILE.search(path.name):
            continue
        model = ifcopenshell.open(str(path))
        boxes = []
        for product in model.by_type("IfcProduct"):
            name = (product.Name or "").split(":")[0]
            if not product.Representation or not (product.is_a("IfcBearing") or support.search(name)):
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, product)
            except RuntimeError:
                continue
            vertices = np.asarray(ifcopenshell.util.shape.get_vertices(shape.geometry), float)
            if len(vertices):
                boxes.append((product.is_a(), name, vertices.min(0), vertices.max(0)))
        seen = set()
        for cls, name, lo, hi in boxes:
            is_bearing = cls == "IfcBearing" or (re.search(r"(?i)lager(?!sockel)", name) and not re.search(r"(?i)widerlager", name))
            size = tuple(np.round(hi - lo, 2))
            if not is_bearing or (name.rstrip("0123456789_"), size) in seen:
                continue
            seen.add((name.rstrip("0123456789_"), size))
            c = (lo + hi) / 2
            item = {"file": path.name, "lager": name, "ifc_class": cls, "abmessungen_m": [round(float(v), 3) for v in hi - lo]}
            for cls2, n2, lo2, hi2 in boxes:
                if n2 == name or not (lo2[0] - .05 <= c[0] <= hi2[0] + .05 and lo2[1] - .05 <= c[1] <= hi2[1] + .05):
                    continue
                if hi2[2] <= lo[2] + .02 and lo[2] - hi2[2] < .6 and "darunter" not in item:
                    item["darunter"] = {"bauteil": n2, "ifc_class": cls2, "abmessungen_m": [round(float(v), 3) for v in hi2 - lo2],
                                        "abstand_m": round(float(lo[2] - hi2[2]), 3)}
                elif lo2[2] >= hi[2] - .02 and lo2[2] - hi[2] < 1. and "darueber" not in item:
                    item["darueber"] = {"bauteil": n2, "ifc_class": cls2, "abstand_m": round(float(lo2[2] - hi[2]), 3)}
            out.append(item)
    return out


if __name__ == "__main__":
    folder, target = sys.argv[1], sys.argv[2]
    result = extract(folder)
    result["alignments"] = extract_alignments(folder)
    result["equipment"] = extract_equipment(folder)
    result["bearings"] = extract_bearings(folder)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(result['components'])} component types -> {target}", file=sys.stderr)
