"""Object catalogue Ingenieurbau (BIM.Hamburg, D-OK, V005) -> scanbim/data/objektkatalog_ingenieurbau.json.

Usage:  python scripts/extract_objektkatalog.py "Straßenbau_formeln/d-ok-ingenieurbau-data.pdf" scanbim/data/objektkatalog_ingenieurbau.json

Needs pdftotext (xpdf/poppler) with -table. Extracts the object overview (_IDEbene1/2/3 -> IFC class) and the
property tables per group (Merkmalsgruppe "Klasse"/"Domaene": property set, property, data type, unit, LoI
100..500 required, example value).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROW = re.compile(r"^\s*ING(?:\s*\((\w+)\))?\s+(\S+)\s+(\S+)\s+(\S+)\s+(Ifc\w+)\s*$")
GROUP = re.compile(r'^Merkmalsgruppe\s+"(Klasse|Dom\S*)"\s+(\S+)')
IFC = re.compile(r"^IFC-Klassifikation\s+(.+?)\s{2,}")
PROP = re.compile(r"^(Pset_\w+)\s+(_\w+)\s+(Text|Real|Integer|Boolean|Laenge|Länge|Flaeche|Fläche|\w+)\s+(\S+)\s+(\S+)\s+(.*)$")


def extract(pdf):
    text = subprocess.run(["pdftotext", "-table", "-enc", "UTF-8", str(pdf), "-"], capture_output=True,
                          check=True).stdout.decode("utf-8", "replace")
    objects, groups, current = [], {}, None
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            scope, e1, e2, e3, ifc = m.groups()
            objects.append({"IDEbene1": e1, "IDEbene2": e2, "IDEbene3": e3, "ifc": ifc, **({"nur": scope} if scope else {})})
            continue
        m = GROUP.match(line.strip())
        if m:
            current = {"art": "Klasse" if m.group(1) == "Klasse" else "Domaene", "ifc": None, "merkmale": []}
            groups[m.group(2)] = current
            continue
        if current is None:
            continue
        m = IFC.match(line.strip() + "  ")
        if m and current["ifc"] is None:
            current["ifc"] = [c.strip() for c in m.group(1).split("/")]
            continue
        m = PROP.match(line.strip())
        if m:
            pset, name, dtype, fmt, unit, rest = m.groups()
            cells = rest.split()
            loi = [c for c in cells[:5] if c in ("X", "-")]
            example = " ".join(cells[len(loi):]).strip()
            current["merkmale"].append({"pset": pset, "merkmal": name, "datentyp": dtype, "einheit": unit,
                                        "loi_100_500": "".join(loi), "beispiel": example})
    return {"quelle": "BIM.Hamburg Objektkatalog Ingenieurbau V005 (D-OK), Objektuebersicht Stand 16.05.2023",
            "namenskonvention": "Merkmale ohne Umlaute/Leer-/Sonderzeichen, CamelCase, mit Unterstrich beginnend "
                                "(z. B. _FertigteilMitOrtbetonImVerbund). Text-Pflichtmerkmale ohne Wert: 'undefiniert'.",
            "objekte": objects, "merkmalsgruppen": groups}


if __name__ == "__main__":
    pdf, target = Path(sys.argv[1]), Path(sys.argv[2])
    data = extract(pdf)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(data['objekte'])} objects, {len(data['merkmalsgruppen'])} property groups -> {target}", file=sys.stderr)
