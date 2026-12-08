# Erweiterung: Fassaden und MCP-Anbindung an Revit

Dieses Dokument ist der Einstieg ins Projekt. Es ist ein Leitfaden, keine feste Spezifikation. Entscheidungen
bitte mit der Betreuung abstimmen. Aufbau und Datenfluss des Codes: README, Abschnitt „Kurzeinweisung“.

## Ausgangslage

- Der Agent (Codex) sieht nur die `scanbim_*`-Werkzeuge. Sie kommen aus `CATALOG` in `scanbim/tools.py`.
  **Ein neues Werkzeug im Katalog ist automatisch ein neues Werkzeug für Codex.**
- Was der Agent grundsätzlich tun soll, steht in `scanbim/harness_contract.py` (allgemein) und
  `scanbim/engineering_guidance.py` (fachlich). Beide sind derzeit allgemein gehalten, nicht fassadenspezifisch.
- Der IFC-Export kann schon Gebäude (`asset="building"`, Geschosse) und Klassen wie `IfcWall`, `IfcSlab`,
  `IfcWindow`, `IfcDoor`, `IfcRoof`, `IfcBeam`, `IfcRailing` (siehe `CLASSES` in `scanbim/ifc_export.py`).
  Öffnungen in Wänden: Werkzeuge `find_openings` und `create_opening`.
- Vorhandene allgemeine Werkzeuge: Ebenen (`detect_planes`), Cluster (`cluster_points`), PCA, Normalen,
  Ausschnitte (`crop_points`), Schnitte (`section_profile`, `section_series`), Profilbauteile
  (`build_profile_part`), eigene Plugins des Agenten (`create_plugin`, `run_plugin`).

## 1. Fassaden

Vorschlag für die Reihenfolge:

1. **Daten.** Einige Fassaden-Scans besorgen (TLS/MLS/UAV, am besten mit Referenzgeometrie oder Labels).
   Außerhalb des Repositories ablegen oder in `datasets/` (wird von git ignoriert).
2. **Erster Lauf.** Codex mit dem unveränderten Stand auf eine Fassade ansetzen (README, Schritt 5). Beobachten:
   Was macht der Agent, welche Werkzeuge fehlen, wo ist das IFC falsch? Diesen Lauf als Vergleichsbasis behalten.
3. **Fachliche Anleitung.** `engineering_guidance.py` um Fassadenwissen ergänzen: Fassadenebenen und Geschosse,
   Öffnungsraster, Fenster- und Türtypen, Laibungen, Gesimse, Balkone, Materialien. Ziele und Prüfungen
   beschreiben, keine feste Abfolge vorschreiben.
4. **Fassaden-Werkzeuge** in einem eigenen Modul (z. B. `scanbim/facade.py`), zum Beispiel:
   - Fassadenebene(n) und Geschosslinien (robuste Ebenenanpassung, Höhenhistogramme),
   - Öffnungen finden (Lücken oder Tiefensprünge in der Fassadenebene, regelmäßiges Raster, Laibungstiefe),
   - Fenster und Türen gliedern (Rahmen, Pfosten, Riegel) und als `IfcWindow`/`IfcDoor` mit `IfcOpeningElement` bauen,
   - Vorsprünge (Balkone, Gesimse, Lisenen) als eigene Bauteile.
   Registrieren wie in der README beschrieben (`CATALOG`, `_execute`, Test).
5. **Auswertung.** Eine Bewertung gegen Referenzdaten aufbauen, z. B. Abstand Punktwolke ↔ IFC-Oberfläche oder
   Fenster gefunden / verfehlt. Die Auswertung läuft getrennt vom Agenten; der Agent sieht keine Referenzdaten.
   Die Auswertung aus dem Brückenprojekt liegt im ersten Commit (`scanbim/evaluation/`) und kann als Vorlage dienen.

## 2. MCP-Anbindung an Revit

Ziel: Die rekonstruierten Bauteile landen als echte Revit-Elemente (Wände, Fenster, Türen ...) in Revit, nicht nur als IFC.

Was man über die Revit-API wissen muss:

- Die Revit-API ist .NET (C#) und läuft **nur im Revit-Prozess** als Add-in.
- Änderungen am Modell sind nur in einem gültigen API-Kontext erlaubt (z. B. über `ExternalEvent`) und nur in
  einer `Transaction`. Ein externes Programm kann die API nicht direkt aufrufen.

Mögliche Architekturen (im Projekt entscheiden):

| Variante | Idee | Vor- und Nachteile |
|---|---|---|
| A. IFC-Import | Revit öffnet oder verknüpft die exportierte IFC | kein Code nötig, aber keine echten, editierbaren Familien; gut als Vergleich |
| B. Revit-Add-in + MCP-Server | C#-Add-in mit kleinem lokalem Server (HTTP/Named Pipe), führt Aufträge über `ExternalEvent` aus; ein MCP-Server (Python, wie `scanbim/mcp_server.py`) bietet Werkzeuge wie `revit_create_wall`, `revit_place_window`, `revit_list_types` an | echte Revit-Elemente, der Agent arbeitet direkt in Revit; mehr Aufwand |
| C. Konverter | ScanBIM-Bauteilliste (JSON) → Add-in legt alle Revit-Elemente auf einmal an | reproduzierbar und gut testbar; der Agent sieht Revit nicht |

Hinweise:

- Revit-Code in eigene Ordner, z. B. `revit/` (C#-Projekt, `.addin`-Manifest) und `revit_mcp/` (Python).
  `bin/`, `obj/` und `.rvt`-Dateien sind schon in `.gitignore`.
- Codex kann mehrere MCP-Server gleichzeitig nutzen: den Revit-Server zusätzlich zu `scanbim` in
  `%USERPROFILE%\.codex\config.toml` eintragen. Der Hintergrundlauf (`scanbim/codex_headless.py`) erlaubt derzeit
  **nur** `scanbim`; ein zweiter Server muss dort in `command()` freigeschaltet werden.
- Abbildung: ScanBIM-Bauteile (`scene.state["elements"]`: IFC-Klasse, Profil/Achse, Öffnungen) → Revit-Kategorien,
  Familien und Typen. Mit Wänden und rechteckigen Öffnungen/Fenstern anfangen, dann erweitern.
- Vorher nach bestehenden Open-Source-Projekten für Revit und MCP suchen.

## Arbeiten mit Git

- Auf Branches arbeiten (`feature/fassade-oeffnungen`, `feature/revit-mcp`, ...) und per Merge Request zusammenführen.
- Nie committen: `data/`, Punktwolken, `.venv/`, API-Schlüssel, Revit-Modelle (steht in `.gitignore`).
- Vor jedem Merge die Tests laufen lassen: `.\.venv\Scripts\python.exe -m pytest -q`.
