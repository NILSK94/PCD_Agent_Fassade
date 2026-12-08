"""BIM.Hamburg Objektkatalog Ingenieurbau V005 (D-OK): designations, IFC classes and required properties.

Every object is identified by _IDEbene1/_IDEbene2/_IDEbene3 (Pset_Objektinformation) and carries
Pset_Baustoff/_Baustoff. Property names follow the catalogue convention (no umlauts, CamelCase, leading
underscore; text properties without value: "undefiniert"). Railings and vehicle restraint systems are not
part of this catalogue (equipment catalogue); they keep the bridge_catalog semantics only.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).parent / "data" / "objektkatalog_ingenieurbau.json"

# bridge_catalog / scene semantics -> (_IDEbene1, _IDEbene2, _IDEbene3)
SEMANTIC = {
    "kappe": ("Kappe", "Kappe", "Kappe"), "kappenabschluss": ("Kappe", "Kappe", "Kappe"),
    "bordstein": ("Kappe", "Bordstein", "Bordstein"), "gesims": ("Kappe", "Gesims", "Gesims"),
    "fahrbahnplatte": ("Ueberbau", "Platte", "Platte"), "kragarm": ("Ueberbau", "Kragarm", "Kragarm"),
    "haupttraeger": ("Ueberbau", "Traeger", "Haupttraeger"), "quertraeger": ("Ueberbau", "Traeger", "Quertraeger"),
    "belag": ("BelagAbdichtung", "Belag", "Deckschicht"),
    "fahrbahnuebergang": ("Fahrbahnuebergang", "Fahrbahnuebergang", "Fahrbahnuebergang"),
    "lager": ("Lager", "Lager", "Lager"),
    "lagersockel": ("Unterbau", "PfeilerStuetze", "Lagersockel"),
    "pfeiler": ("Unterbau", "PfeilerStuetze", "PfeilerStuetze"), "pfeilerkopf": ("Unterbau", "PfeilerStuetze", "Kopf"),
    "auflagerbank": ("Unterbau", "PfeilerStuetze", "Auflagerbank"),
    "widerlager": ("Unterbau", "Widerlager", "Widerlager"), "widerlagerwand": ("Unterbau", "Widerlager", "Widerlager"),
    "kammerwand": ("Unterbau", "Widerlager", "Kammerwand"), "fluegelwand": ("Unterbau", "Widerlager", "Fluegel"),
    "fundament": ("Gruendung", "Flachgruendung", "Flachgruendung"),
    "sauberkeitsschicht": ("Gruendung", "Flachgruendung", "Sauberkeitsschicht"),
    "pfahl": ("Gruendung", "Pfahlgruendung", "Pfahlschaft"),
    "laermschutzwand": ("Laermschutzelement", "Wandelement", "Wandelement"),
    "zaun": ("Laermschutzelement", "Wandelement", "Drahtgitterelement"),
}
# Generic (IFC-like / English) semantics and name keywords -> catalogue keys, so that scenes modelled with
# slab/beam/wall/column get the same designations and material priors.
GENERIC = {"slab": "fahrbahnplatte", "deck": "fahrbahnplatte", "beam": "haupttraeger", "girder": "haupttraeger",
           "column": "pfeiler", "pier": "pfeiler", "pavement": "belag", "surfacing": "belag", "kerb": "bordstein",
           "railing": "gelaender", "guardrail": "schutzeinrichtung", "bearing": "lager", "footing": "fundament",
           "pile": "pfahl", "abutment": "widerlager", "wall": "widerlager"}
NAME_KEYS = [("fluegel", "fluegelwand"), ("flugel", "fluegelwand"), ("wing", "fluegelwand"), ("kammer", "kammerwand"),
             ("lagersockel", "lagersockel"), ("sockel", "lagersockel"), ("quertr", "quertraeger"), ("haupttr", "haupttraeger"),
             ("laengstr", "haupttraeger"), ("kappe", "kappe"), ("gesims", "gesims"), ("bord", "bordstein"),
             ("belag", "belag"), ("fahrbahn", "belag"), ("pfeilerkopf", "pfeilerkopf"), ("pfeiler", "pfeiler"),
             ("stuetze", "pfeiler"), ("widerlager", "widerlager"), ("laerm", "laermschutzwand"), ("gelaender", "gelaender"),
             ("schutzplanke", "schutzeinrichtung"), ("leitplanke", "schutzeinrichtung"), ("lager", "lager"),
             ("fundament", "fundament"), ("pfahl", "pfahl"), ("platte", "fahrbahnplatte"), ("ueberbau", "fahrbahnplatte")]


def canonical(semantic, name="", bridge=True):
    """Catalogue key for a semantic; generic semantics are refined by the component name (bridges only)."""
    key = str(semantic or "").strip().lower()
    if key in SEMANTIC or key in NOT_IN_CATALOGUE or not bridge:
        return key or None
    plain = str(name or "").lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    plain = re.sub(r"[^a-z]", "", plain)
    if key in GENERIC or key in ("", "mesh", "other"):
        for word, target in NAME_KEYS:
            if word in plain:
                # a pavement named "Fahrbahn" is surfacing, a slab named "...platte" the deck slab
                if key == "pavement" and target == "fahrbahnplatte":
                    continue
                return target
    return GENERIC.get(key, key or None)


NOT_IN_CATALOGUE = {"gelaender", "schutzeinrichtung", "betonschutzwand", "entwaesserung", "boeschung", "boeschungstreppe",
                    "pflaster", "strasse", "terrain"}


@lru_cache(maxsize=1)
def load():
    return json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {"objekte": [], "merkmalsgruppen": {}}


def valid(ids):
    ids = tuple(ids)
    return any((o["IDEbene1"], o["IDEbene2"], o["IDEbene3"]) == ids for o in load()["objekte"])


def required(level1, loi=200):
    """Required properties of the class group at a level of information (100..500)."""
    group = load()["merkmalsgruppen"].get(level1)
    if not group:
        return []
    column = {100: 0, 200: 1, 300: 2, 400: 3, 500: 4}.get(int(loi), 1)
    return [{"pset": m["pset"], "merkmal": m["merkmal"], "datentyp": m["datentyp"], "beispiel": m["beispiel"]}
            for m in group["merkmale"] if len(m["loi_100_500"]) > column and m["loi_100_500"][column] == "X"]


def for_element(element, bridge=True):
    """(_IDEbene1..3) of an element: explicit ifc.objektkatalog, else the semantic mapping, else None."""
    explicit = (element.get("ifc") or {}).get("objektkatalog")
    if explicit:
        return tuple(explicit)
    return SEMANTIC.get(canonical(element.get("semantic"), element.get("name"), bridge)) if bridge else None


def describe(semantic):
    key = canonical(semantic)
    ids = SEMANTIC.get(key)
    if ids is None:
        return ({"hinweis": "Not in the Objektkatalog Ingenieurbau (equipment catalogue, Ausstattungskatalog); bridge_catalog semantics only."}
                if key in NOT_IN_CATALOGUE else None)
    row = next((o for o in load()["objekte"] if (o["IDEbene1"], o["IDEbene2"], o["IDEbene3"]) == ids), None)
    return {"_IDEbene1": ids[0], "_IDEbene2": ids[1], "_IDEbene3": ids[2], "ifc_klasse_katalog": row["ifc"] if row else None,
            "alternativen_IDEbene2_3": sorted({f"{o['IDEbene2']}/{o['IDEbene3']}" for o in load()["objekte"]
                                                if o["IDEbene1"] == ids[0] and "nur" not in o})[:40],
            "pflichtmerkmale_loi200": required(ids[0], 200)}


def search(term):
    """Catalogue rows whose designations contain the term (umlauts folded)."""
    plain = re.sub(r"[^a-z0-9]", "", str(term).lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss"))
    if len(plain) < 3:
        return []
    hits = [o for o in load()["objekte"]
            if any(plain in o[k].lower() for k in ("IDEbene2", "IDEbene3"))]
    return hits[:30]
