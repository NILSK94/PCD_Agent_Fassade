# PCD Agent Fassade

Ein KI-Agent (OpenAI **Codex**) baut aus einer Punktwolke Schritt für Schritt ein IFC-Modell auf. Er misst
selbst, schreibt eigene Analyse-Programme und prüft seine Bauteile gegen die Punkte.

Das Repository ist das Grundgerüst für ein Studierendenprojekt:

1. **Fassaden** rekonstruieren: Wände, Öffnungen, Fenster, Türen, Gesimse, Balkone ...
2. **MCP-Anbindung an Revit**: die rekonstruierten Bauteile direkt in Revit anlegen.

Hinweise zu beiden Erweiterungen stehen in [`docs/EXTENDING.md`](docs/EXTENDING.md).

---

## 1. Was du brauchst

| Programm | Wofür | Installation |
|---|---|---|
| Windows 10/11 | | |
| Git | Code holen | https://git-scm.com |
| Python **3.12** mit Python Launcher (`py`) | Studio (Server) | https://www.python.org/downloads/ (Haken bei „py launcher“) |
| Docker Desktop (Linux-Container) | führt den Code des Agenten isoliert aus | https://www.docker.com/products/docker-desktop |
| Node.js (LTS) | nur zum Installieren von Codex | https://nodejs.org |
| Codex CLI + ChatGPT-Konto | der Agent | siehe Schritt 3 |

## 2. Projekt holen und Studio starten

```powershell
git clone <URL dieses Repositories>
cd PCD_Agent_Fassade
.\Start.bat
```

`Start.bat` macht beim ersten Mal alles selbst: Es legt `.venv` an, installiert die Python-Pakete, startet Docker
und baut das Analyse-Image. Danach öffnet sich das **Studio** unter http://127.0.0.1:8766.

- Das Startfenster offen lassen. **Strg+C** beendet das Studio.
- Nach Änderungen am Python-Code: Fenster schließen, `Start.bat` neu starten, Browser neu laden.
- Nur prüfen, ob alles da ist: `.\Start.bat -CheckOnly`
- Logs liegen in `data\logs\`.

## 3. Codex installieren und anmelden

```powershell
npm install -g @openai/codex
codex login
```

`codex login` öffnet den Browser; dort mit dem ChatGPT-Konto anmelden. Danach mit `codex --version` prüfen, ob es geht.

## 4. Codex mit dem Studio verbinden (einmalig)

Codex spricht über **MCP** mit dem Studio. Der MCP-Server ist `scanbim/mcp_server.py`; Codex startet ihn selbst.
Dafür in der Codex-Konfiguration `%USERPROFILE%\.codex\config.toml` diesen Block eintragen (Datei anlegen, falls
sie fehlt) und **beide Pfade** an deinen Ordner anpassen, mit `/` statt `\`:

```toml
[mcp_servers.scanbim]
command = "C:/Pfad/zu/PCD_Agent_Fassade/.venv/Scripts/python.exe"
args = ["-m", "scanbim.mcp_server", "--harness", "codex"]
env = { PYTHONPATH = "C:/Pfad/zu/PCD_Agent_Fassade", PYTHONIOENCODING = "utf-8" }
startup_timeout_sec = 60
tool_timeout_sec = 3600
default_tools_approval_mode = "approve"
```

- `.venv` existiert erst nach dem ersten `Start.bat` (Schritt 2).
- `default_tools_approval_mode = "approve"` erspart das Bestätigen jedes einzelnen Werkzeugaufrufs.
- Prüfen: `codex mcp list` muss `scanbim` zeigen.

## 5. Eine Rekonstruktion starten

1. `Start.bat` läuft, das Studio ist offen.
2. Im Studio eine Punktwolke laden (`.ply`, `.las`, `.laz`, `.pcd`, `.xyz` ...) oder zum Ausprobieren den
   **Referenzraum** laden.
3. **▶ Start investigation** klicken und die Aufgabe kopieren. Sie enthält die Szenen-ID.
4. In einem **leeren Ordner** (nicht im Repository, damit der Agent nur die Laborwerkzeuge sieht) Codex starten:
   ```powershell
   mkdir C:\codex-lauf; cd C:\codex-lauf
   codex
   ```
   Die Aufgabe einfügen und abschicken.
5. Im Studio siehst du live, was der Agent tut: Ansichten, Messungen, Plugins, Bauteile, Plan. Du kannst pausieren,
   stoppen oder Hinweise schicken („Guide the agent“). Am Ende gibt es eine IFC-Datei zum Herunterladen.

**Ohne Codex-Fenster** (Hintergrundlauf, nur mit den ScanBIM-Werkzeugen, ohne Shell und ohne Internet):

```powershell
.\.venv\Scripts\python.exe -m scanbim.codex_headless <szenen-id> [--model NAME] [--max-steps N]
```

## 6. Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Die Tests schicken keine Anfragen an ein Sprachmodell. Echte Docker-Tests laufen nur mit `SCANBIM_TEST_DOCKER=1`.
**Stand:** Nach dem Umbau (Brücken-Teile entfernt) sind die Tests auf diesem Stand noch nicht gelaufen. Bitte zuerst
ausführen und reparieren, was fehlt.

---

## Kurzeinweisung für Coding-Agenten (Codex, Claude Code, ...)

> Diesen Abschnitt kannst du deinem Coding-Agenten als Einstieg geben: *„Lies README.md, Abschnitt
> Kurzeinweisung, und docs/EXTENDING.md.“* `AGENTS.md` verweist automatisch hierher.

**Was das System ist.** Eine FastAPI-App (das „Studio“, `scanbim/app.py`, Port 8766) hält pro geladener
Punktwolke eine *Szene*: Punkte, Bauteile, Experimente, Ereignisprotokoll. Ein externer KI-Agent (Codex) arbeitet
an einer Szene **nur über Werkzeuge**. Diese kommen per MCP (`scanbim/mcp_server.py`) und heißen dort `scanbim_<name>`.

**Ablauf eines Werkzeugaufrufs:**

```
Codex ──MCP(stdio)──> mcp_server.py ──HTTP──> app.py /api/scenes/{id}/harness/action
                                                └─> external_harness.execute()
                                                      └─> tools.ToolRegistry.call()  (Implementierung in tools.py)
                                                            └─> scene.event() → data/<szene>/events.jsonl
```

**Wo was liegt:**

| Datei / Ordner | Inhalt |
|---|---|
| `scanbim/tools.py` | **Werkzeugkatalog** `CATALOG` (Name → Beschreibung für den Agenten) und Implementierung in `ToolRegistry._execute` |
| `scanbim/tool_contracts.py` | typisierte Argument-Schemas für einzelne Werkzeuge (`native_parameters()`) |
| `scanbim/harness_contract.py` | Systemanweisungen für den Agenten (werden bei `scanbim_connect` übergeben) |
| `scanbim/engineering_guidance.py` | fachliche Anweisungen, hier die **Fassaden-Anleitung ergänzen** |
| `scanbim/mcp_server.py` | MCP-Server = Codex-Adapter |
| `scanbim/codex_headless.py` | Codex im Hintergrund starten (`codex exec`) |
| `scanbim/external_harness.py` | Verbindung Agent ↔ Szene (connect, action, finish) |
| `scanbim/model.py` | Szene: Zustand, Sperren, Speichern, Ereignisse |
| `scanbim/cloud.py`, `streaming.py`, `imports.py` | Punktwolken einlesen (auch sehr große, speicherschonend) |
| `scanbim/geometry.py`, `segmentation.py`, `sections.py` | Ebenen (RANSAC), Cluster, PCA, Schnitte, Punktauswahlen |
| `scanbim/views.py`, `analysis_visuals.py` | Bilder/Ansichten für den Agenten, Überlagerungen |
| `scanbim/ifc_export.py`, `ifc_tools.py`, `solids.py`, `profile_parts.py` | IFC-Modell bauen und exportieren (IfcOpenShell) |
| `scanbim/fit.py`, `review.py` | Bauteil gegen Punktwolke prüfen, Abnahme |
| `scanbim/plugins.py`, `experiments.py`, `sandbox/` | vom Agenten geschriebener Python-Code, läuft nur in Docker |
| `scanbim/research/` | Aufzeichnung jedes Agentenlaufs (Tokens, IFC-Stände, Werkzeuge) |
| `web/` | Studio-Oberfläche (Three.js) |
| `tests/` | pytest-Tests |
| `scripts/launch.ps1` | wird von `Start.bat` aufgerufen |

**Ein neues Werkzeug hinzufügen** (z. B. `detect_facade_openings`):

1. In `scanbim/tools.py` einen Eintrag in `CATALOG` mit klarer Beschreibung und Argumenten (der Agent liest nur diesen Text).
2. In `ToolRegistry._execute` einen Zweig `if name=="detect_facade_openings": return <modul>.<funktion>(s, **a)`;
   die Logik in ein eigenes Modul, z. B. `scanbim/facade.py`.
3. Optional typisierte Argumente in `tool_contracts.native_parameters()`.
4. Einen Test in `tests/` schreiben.
5. Das Werkzeug erscheint automatisch als `scanbim_detect_facade_openings` in Codex (nach Neustart von `Start.bat`).

**Regeln für Änderungen:**

- Koordinaten sind Weltkoordinaten in **Metern**. Werkzeuge geben Zahlen und `selection_id`s zurück, keine Rohdaten-Arrays.
- Werkzeuge ändern den Szenenzustand nur unter `scene.lock` (das macht `ToolRegistry` bereits).
- Vom Agenten erzeugter Code läuft **nur** in Docker (`experiments.py`), nie auf dem Host.
- Laufzeitdaten (`data/`), Punktwolken, `.venv` und Schlüssel gehören nicht ins Git.
- Code, Kommentare und Werkzeugtexte auf Englisch; Dokumentation auf Deutsch.

## Daten und Ports

- Studio: http://127.0.0.1:8766
- Laufzeitdaten: `data/` (Szenen, Logs, Läufe; nicht im Git). Anderer Ort über die Umgebungsvariable `SCANBIM_DATA_DIR`.
- Pro Szene arbeitet immer nur ein Agent.

## Herkunft

Entstanden aus einem Rekonstruktions-Framework für Brücken (ScanBIM Studio V2). Die brückenspezifischen Werkzeuge,
die Studien-Auswertung und der Batch-Runner wurden entfernt. Der alte Stand liegt im ersten Commit der
Git-Historie (`git show 487d632 --stat`), falls etwas davon als Vorlage gebraucht wird.

Lizenz: Für den eigenen Code ist noch keine Open-Source-Lizenz gewählt. Three.js: `web/vendor/THREE-LICENSE.txt`.
