"""Bridge component priors extracted from example IFC bridges (scripts/extract_bridge_catalog.py).

The catalog names typical components, recommended IFC4X3 classes/predefined types, observed
dimension ranges, mid-length cross-section templates and contacts between components. It
supports semantic naming, IFC classification, measurement planning and plausibility checks.
It is never a geometry source: every dimension and profile of a reconstruction is measured
from the scan, and unobserved components remain hypotheses.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).parent / "data" / "bridge_catalog.json"

# General load path of beam/slab bridges; the extracted contacts show which links the samples contain.
ASSEMBLY = [
    "Foundation: piles/footing (usually invisible) -> pier or abutment wall with backwall (Kammerwand) and wing walls",
    "Support: bearing shelf (pier head/abutment) -> bearing plinth (often omitted on round pier heads) -> mortar bed "
    "-> bearing -> cross girder, main girder or slab soffit; frames/integral structures have no bearings - catalog key auflager",
    "Superstructure: main girders (precast, identical cross-section, regular spacing) -> deck slab (cast-in-place topping) with cantilevers",
    "Equipment: edge beams (Kappen) on the cantilever ends; railing or vehicle restraint system on/at the edge beams, often several "
    "longitudinal objects side by side (edge railing, guardrail between roadway and footway, fence) - catalog key "
    "ausstattung; surfacing between the edge beams; "
    "expansion joints at the superstructure ends above the backwall; drainage along edge beam/surfacing",
    "Surroundings: embankment slope/dam, slope stairs, paving, adjoining road",
    "Reference: alignment axis (horizontal: tangent/clothoid/circular arc, vertical: constant gradient/vertical curve, tangent "
    "continuous); superstructure, edge beams, cornice and railing run parallel to the axis - catalog key achse",
]

# Reference axis: not a body but the line every longitudinal component follows. Design rules are
# general road alignment geometry; the samples come from the IFC alignments of the example bridges.
ALIGNMENT_TERMS = ("achse", "trasse", "trassierung", "alignment", "gradiente", "lageplan", "hoehenplan", "klothoide",
                   "clothoid", "kreisbogen", "radius", "kuppe", "wanne", "ausrundung", "laengsneigung", "kruemmung")
ALIGNMENT = {
    "label": "Alignment axis (horizontal and vertical alignment)", "role": "Bezug", "scan_observable": True,
    "beobachtbar_ueber": "no geometry of its own: measured from the lateral centre of the superstructure per station or - more "
                         "precisely, and the only correct way with widening/narrowing - from edge lines parallel to the axis "
                         "(edge beam edge, kerb, cantilever tip, cornice) at a constant lateral offset from the axis.",
    "ifc4x3": {"class": "IfcAlignment", "predefined_type": None,
               "lageplan": "IfcAlignmentHorizontal -> IfcAlignmentHorizontalSegment.PredefinedType LINE | CLOTHOID | CIRCULARARC",
               "hoehenplan": "IfcAlignmentVertical -> IfcAlignmentVerticalSegment.PredefinedType CONSTANTGRADIENT | PARABOLICARC",
               "hinweis": "export_ifc (IFC4X3) writes the most recently fitted axis (fit_alignment_elements or section_stack "
                          "element_axis) as IfcAlignment with horizontal and vertical alignment, referenced in the structure; the "
                          "components additionally follow the path."},
    "elemente": {
        "gerade": "Tangent (straight): curvature 0, constant direction.",
        "kreisbogen": "Circular arc: constant curvature 1/R. Versine (chord height) over chord s: h = R - sqrt(R^2 - (s/2)^2) "
                      "~ s^2/(8R); offset from the tangent at x: y = R - sqrt(R^2 - x^2) ~ x^2/(2R); tangent length "
                      "T = R tan(alpha/2), point of intersection PI (TS); beginning of curve BC (BA) and end of curve EC (BE) "
                      "with continuous tangent.",
        "klothoide": "Clothoid (transition curve): curvature linear in station; A^2 = R * L (from/to a tangent), in general "
                     "A^2 = L / |delta kappa|.",
        "hoehe_gerade": "Constant gradient.",
        "ausrundung": "Vertical curve: crest (H < 0) or sag (H > 0), quadratic parabola z'' = 1/H; tangent length "
                      "T = |H * delta g| / 2, external ordinate f = T^2 / (2|H|), grade change (NW) at the tangent intersection.",
    },
    "regeln": [
        "Tangent in plan and gradient is always continuous: kinks or direction changes within an element are measurement errors.",
        "Curvature changes only at element boundaries; between tangent and arc usually a clothoid, on old or "
        "constrained alignments also directly (curvature jump).",
        "A superstructure of a few dozen metres usually lies on 1 to 3 elements; among equivalent sequences take the simplest.",
        "A straight selection box on a curved superstructure clips it: a selection border is not a component edge "
        "(auswahlgrenze_statt_kante); check any apparent widening/narrowing.",
        "Implausible: arc R < 30 m or vertical curve |H| < 250 m for a superstructure; an element at minimum length between "
        "two others is often just a kink or a local disturbance.",
    ],
    "messung": [
        "derive_alignment: first measured axis (freely smoothed, start hypothesis).",
        "section_stack: section stack along this axis, feature_lines[..].world_line_xyz of the edges parallel to the axis; "
        "element_axis is already the element axis regularised from them, with sharpness comparison and recommendation.",
        "fit_alignment_elements: axis as an element chain; line_points = edge lines, lateral_offset_m = offset edge -> axis; "
        "check kandidaten, systematische_abweichungen, pfeilhoehe (versine) measured vs. model and warnings.",
        "section_stack(path=element axis, refine_axis=false): compare overlay_sharpness against refined_path.",
        "build_profile_part(path=element axis) for all longitudinal components; mind path_quality (kink angles, sign changes).",
    ],
}
# Deck equipment: several longitudinal objects may stand side by side (edge railings, a guardrail between
# roadway and footway, a fence or noise barrier on the footway). Structure from the sample IFC railings.
EQUIPMENT_TERMS = ("ausstattung", "leitplanke", "schutzplanke", "zaun", "laermschutzzaun", "schutzzaun", "pfosten",
                   "verankerung", "verankerungen", "fussplatte", "rueckhaltesystem", "fahrzeugrueckhaltesystem", "fuellstab",
                   "handlauf", "equipment", "guardrail", "fence")
EQUIPMENT = {
    "label": "Deck equipment on the superstructure (longitudinal objects)", "role": "Ausstattung", "scan_observable": True,
    "objekte": {
        "gelaender": "Railing - IfcRailing HANDRAIL (IFC4X3; BALUSTRADE for parapets): posts (flat bar/tube, also in pairs) "
                     "at regular spacing (samples 2.0-2.2 m), handrail on top, top/bottom chord, infill bars "
                     "(samples 0.10-0.12 m) or mesh; mounted on top of the edge beam (base plate, dowels) or fixed laterally "
                     "to the edge beam/cornice face (post reaches below the edge beam surface).",
        "schutzeinrichtung": "Vehicle restraint system (guardrail/crash barrier, spaced guardrail, Super-Rail): IfcRailing "
                             "GUARDRAIL. Sigma/C posts (samples 0.063 x 0.125 m) every 1.33 / 2.0 / 4.0 m, on bridges "
                             "doweled with a base plate (samples 0.30 x 0.30 x 0.02 m), driven into soil elsewhere; spacer "
                             "blocks (samples 0.10 x 0.20 x 0.17 m) between post and rail; W-beam rail (A/B profile, ~0.30 m "
                             "high, top edge ~0.7-0.8 m) on the traffic side; optional top rail/tube.",
        "zaun": "Fence - protective, noise or anti-contact fence of mesh/bar-grid panels: IfcRailing FENCE (IFC4X3; NOTDEFINED "
                "in IFC4), posts (sample scan 4.0 m), mesh surface, often inclined, plinth/base plate.",
        "laermschutzwand": "Noise barrier - closed panels (coverage >= 85 %) between posts: IfcWall; tall (> 1.5 m).",
        "betonschutzwand": "Concrete barrier - solid body without posts (width >= 0.25 m, height ~0.8-1.2 m): IfcWall PARAPET.",
        "einzelobjekte": "Masts (lighting, signs) stand in or next to a railing lane but are separate components; "
                         "vehicles, people and vegetation are temporary or not part of the structure.",
    },
    "regeln": [
        "Each longitudinal object has its own lateral position (lane) parallel to the axis; several can stand close side "
        "by side (guardrail 0.1 m in front of a fence): measure and build separately, do not merge.",
        "Posts only at measured stations; posts missing from the grid are occluded OR really missing - do not "
        "add them without a visual check. Irregular bays (splice, joint, adjustment bay) are real.",
        "Anchorage = post axis on the surface (top-mounted) or the zone at the edge beam face below the surface "
        "(side-mounted); base plate only where a raised surface was measured.",
        "Always measure heights above the local roadway/edge beam surface, not absolute.",
        "Rail and handrail are thin-walled: the measured envelope cross-section is a simplification.",
    ],
    "messung": [
        "Alignment axis first (fit_alignment_elements or section_stack element_axis).",
        "detect_deck_equipment: all longitudinal objects with class, post grid, foot/base plate, verankerungen_xyz, infill; "
        "check the image (cross-section, station-height elevation view with posts).",
        "build_deck_equipment(lane=...) per object; then fit, request_view mode=comparison at posts and anchorages.",
    ],
    "ifc4x3": {"class": "IfcRailing", "predefined_type": "GUARDRAIL | HANDRAIL | FENCE | BALUSTRADE",
               "aufbau": "As in the samples (ifcbridge-model01): ONE IfcRailing per object whose Body holds a separate closed "
                         "solid per part (post, base plate, spacer block, rail, top rail, infill bar) "
                         "(model01 SuperRail doweled: 147 solids). Anchorages and post stations in Pset "
                         "ScanBIM_Equipment."},
}
# Bearings: layer sequence and types (RiZ-ING Lag 6/9-11, VHFL RiLi 2 2024-02 Einbaurichtlinie, sample IFCs).
BEARING_TERMS = ("auflager", "auflagerbank", "lagerung", "elastomerlager", "topflager", "kalottenlager", "gleitlager",
                 "betongelenk", "pressenansatz", "pressenansatzpunkt", "lagerplatte", "bearing", "bearings")
BEARINGS = {
    "label": "Bearing support (bearing shelf, bearing plinth, bearing, connection to the superstructure)", "role": "Auflager",
    "scan_observable": True,
    "schichtfolge": [
        "Bearing shelf: top of pier head/abutment, usually with a cross-fall for drainage.",
        "Bearing plinth: cast in advance, horizontal top, a few cm larger than the bearing (sample 0.69 x 0.69 x 0.33 m "
        "under a 0.525 x 0.525 m bearing), with marked axis cross.",
        "Mortar bed under the bearing 2-5 cm (DIN EN 1337-11, Lag 9-11), thicker only if reinforced.",
        "Bearing installed horizontally (inclination error <= 0.3 %, elastomeric 0.5 %); superstructure gradient compensated "
        "by a tapered plate or the mortar bed.",
        "Top connection: anchor plate/dowels into the superstructure; for steel superstructures a packing plate >= 18 mm or a weld.",
        "Alongside: jacking points for bearing replacement (Lag 6), often free areas on the shelf.",
    ],
    "typen": {
        "elastomerlager": "Elastomeric bearing (deformation bearing), rectangular or round, low (~0.05-0.25 m); sample "
                          "0.525 x 0.525 x 0.19 m. Often directly on round pier heads without a plinth of its own.",
        "topflager": "Pot bearing: round pot with lid and plates, ~0.15-0.6 m high; fixed, guided or free sliding.",
        "kalottenlager": "Spherical bearing: spherical cap with sliding plates, ~0.15-0.6 m; sample bearing 0.83 x 0.83 x 0.55 m "
                         "(ifcbridge-model01).",
        "betongelenk": "Concrete hinge: short, strongly necked concrete layer (throat a few cm high, < 45 % of the substructure width).",
        "keines": "None - frames and integral structures: the substructure runs rigidly into the superstructure.",
    },
    "regeln": [
        "Bearing type and IfcBearing PredefinedType only from evidence; the internal build-up is not visible in the scan.",
        "Each bearing is its own component (IfcBearing) with its own bearing plinth if present; contact below with the shelf, "
        "above with the superstructure.",
        "At abutments the bearing zone is often hidden behind the front edge of the shelf: do not add it, report the finding.",
        "Substructure top = top of bearing shelf, not soffit of superstructure: shorten piers/abutments accordingly.",
    ],
    "messung": [
        "Build piers/abutments, then detect_bearings(element_id=...) per substructure element.",
        "Check layers, shape and height (request_view with section), then build_profile_part(**bauen.lager) and, if present, "
        "bauen.lagersockel.",
    ],
    "ifc4x3": {"class": "IfcBearing", "predefined_type": "only from evidence: ELASTOMERIC, POT, SPHERICAL, ...",
               "lagersockel": "IfcBuildingElementProxy (catalog key lagersockel)"},
}
USAGE = ("Priors from sample IFC bridges (see sources), not measurements of this scan. Use them for terminology, "
         "IFC class/PredefinedType (semantic=<key> sets them automatically on export, ifc.class/predefined_type "
         "overrides), measurement planning, plausibility and comparing measured cross-sections with templates. Always "
         "measure dimensions and profiles from the scan; scan_observable=false means: do not add without evidence. Profiles: "
         "u lateral (positive from the structure centre outwards), v upwards, v=0 top edge, u=0 centre of the profile width; "
         "mirror if necessary.")


@lru_cache(maxsize=1)
def load():
    return json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {"components": {}, "sources": []}


def ifc_for_semantic(semantic, schema):
    """(class, predefined_type) recommended for a catalog key, validated against the schema."""
    entry = load()["components"].get(str(semantic or "").strip().lower())
    if not entry:
        return None
    from .ifc_export import declaration
    from .ifc_tools import predefined_values
    ifc_class = entry["ifc4x3"]["class"]
    if not declaration(schema, ifc_class):
        return None
    values = predefined_values(schema, ifc_class)
    predefined = entry["ifc4x3"].get("predefined_type")
    return ifc_class, predefined if predefined in values else None


def _plain(text):
    text = str(text).strip().lower().replace("ß", "ss")
    for umlaut, plain in (("ä", "ae"), ("ö", "oe"), ("ü", "ue")):
        text = text.replace(umlaut, plain)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _match(term, key, entry):
    """Score: exact key > key inside the term (longest wins) > term inside label or alias."""
    term = _plain(term)
    if not term:
        return 0
    if term.replace(" ", "") == key:
        return 4
    if key in term.replace(" ", ""):
        return 3 + len(key) / 100
    texts = [_plain(entry["label"]), *[_plain(alias) for alias in entry["aliases"]]]
    return 2 if any(term in text for text in texts) else 0


def bridge_catalog(scene=None, components=None, include_profiles=False, max_profiles=3):
    catalog = load()
    entries = catalog["components"]
    if not entries:
        raise ValueError("Bridge catalog missing: run scripts/extract_bridge_catalog.py.")
    sources = [s for s in catalog["sources"] if not s.get("skipped")]
    if not components:
        overview = {}
        for key, entry in entries.items():
            dims = entry["dimensions_min_median_max"]
            overview[key] = {
                "label": entry["label"], "role": entry["role"], "ifc4x3": entry["ifc4x3"],
                "scan_observable": entry["scan_observable"],
                "median_dims_m": {name: values[1] for name, values in dims.items()},
                "liegt_auf": list(entry["relations"]["liegt_auf"])[:3], "traegt": list(entry["relations"]["traegt"])[:3],
                "profile_count": len(entry["profiles"]), "samples": entry["sample_count"]}
        overview["achse"] = {"label": ALIGNMENT["label"], "role": "Bezug", "ifc4x3": {"class": "IfcAlignment", "predefined_type": None},
                             "scan_observable": True, "samples": len(catalog.get("alignments", [])),
                             "hinweis": "Reference line of all longitudinal components; details with components:[\"achse\"]."}
        overview["ausstattung"] = {"label": EQUIPMENT["label"], "role": "Ausstattung",
                                   "ifc4x3": {"class": "IfcRailing", "predefined_type": "GUARDRAIL|HANDRAIL|FENCE"},
                                   "scan_observable": True, "samples": len(catalog.get("equipment", [])),
                                   "hinweis": 'Railing, guardrail, fence: build-up, posts, anchorages - components:["ausstattung"].'}
        return {"components": overview, "assembly": ASSEMBLY, "sources": sources, "usage": USAGE,
                "next": "Details with components:[key or term], include_profiles:true for cross-section templates."}
    if isinstance(components, str):
        components = [components]
    if not isinstance(components, list) or not 1 <= len(components) <= 12:
        raise ValueError("components: 1 to 12 keys or terms.")
    limit = max(0, min(int(max_profiles), 6))
    found, missing = {}, []
    for term in components:
        if any(word in ALIGNMENT_TERMS for word in _plain(term).split()):
            found["achse"] = dict(ALIGNMENT, muster=catalog.get("alignments", []))
            continue
        if any(word in BEARING_TERMS for word in _plain(term).split()):
            found["auflager"] = dict(BEARINGS, muster=catalog.get("bearings", []))
            continue
        if any(word in EQUIPMENT_TERMS for word in _plain(term).split()):
            found["ausstattung"] = dict(EQUIPMENT, aufbau_muster=catalog.get("equipment", []))
            continue
        scored = sorted(((_match(str(term), key, entry), key) for key, entry in entries.items()), reverse=True)
        if not scored or scored[0][0] == 0:
            from . import objektkatalog
            rows = objektkatalog.search(term)
            if rows:
                found[f"objektkatalog:{term}"] = {"objektkatalog_ingenieurbau": rows,
                                                  "hinweis": "Designations _IDEbene1/2/3 for set_ifc_metadata changes.objektkatalog."}
            else:
                missing.append(term)
            continue
        key = scored[0][1]
        entry = dict(entries[key])
        entry["profiles"] = entry["profiles"][:limit] if include_profiles else [
            {k: p[k] for k in ("name", "source", "width_m", "height_m", "area_m2", "length_m")} for p in entry["profiles"][:limit]]
        from . import objektkatalog
        dok = objektkatalog.describe(key)
        if dok:
            entry["objektkatalog_ingenieurbau"] = dok
        if key in ("lager", "lagersockel"):
            entry["auflagerung"] = dict(BEARINGS, muster=catalog.get("bearings", []))
        if key in ("schutzeinrichtung", "gelaender", "laermschutzwand"):
            wanted = {"schutzeinrichtung": ("superrail", "schutz", "planke"), "gelaender": ("gel", "safety"),
                      "laermschutzwand": ("laerm",)}[key]
            entry["aufbau_muster"] = [m for m in catalog.get("equipment", [])
                                      if any(w in _plain(m["typ"] + " " + m["name"]) for w in wanted)]
            entry["ausstattung"] = 'Rules, measurement workflow and IFC build-up: components:["ausstattung"].'
        found[key] = entry
    return {"components": found, "not_found": missing, "available": [*entries, "achse", "ausstattung"], "usage": USAGE}
