# PCD Agent Fassade (ScanBIM Studio)

Agentic Scan-to-BIM lab: an LLM agent reconstructs point clouds as semantic IFC, one building component at a
time. ScanBIM provides views, measurements, sections, IFC tools and a Docker sandbox in which the agent develops and
versions its own analysis plugins. The agent is **OpenAI Codex** (CLI), connected through the ScanBIM **MCP server**.

This repository is the starting point for two extensions (see [`docs/EXTENDING.md`](docs/EXTENDING.md)):

1. **Facades**: reconstructing building facades (walls, openings, windows/doors, cornices, balconies ...)
   instead of bridges.
2. **MCP to Revit**: writing the reconstructed components into Revit, in addition to or instead of IFC.

The framework was developed for bridges. The bridge-specific modules (`alignment*`, `bearings`, `deck_equipment`,
`bridge_catalog`, `objektkatalog`, `section_stack`, ...) are kept as reference implementations of domain tools.

## Requirements

Windows, Git, Python 3.12 with the Python Launcher (`py`), Docker Desktop with Linux containers, and the
[Codex CLI](https://github.com/openai/codex) signed in with a ChatGPT account (`codex login`).

## Start

**Run `Start.bat`.** On the first start it creates `.venv`, installs `requirements.txt`, starts Docker and builds
the analysis image `scanbim-experiment:pi-v3` (from `sandbox/`). It then starts

- the Studio (point cloud lab, web UI) at http://127.0.0.1:8766 and
- the Evaluation Monitor at http://127.0.0.1:8770 (separate, read-only process).

Keep the start window open; Ctrl+C stops both. Logs: `data/logs/`. Check without starting: `Start.bat -CheckOnly`.
After Python code changes, close the start window, run `Start.bat` again and reload the Studio.

## Codex (the agent adapter)

The only agent adapter is `scanbim/mcp_server.py`: an MCP stdio server that offers the Studio's laboratory tools
(`/api/harness/catalog`) as `scanbim_*` tools and forwards every call to `/api/scenes/{id}/harness/action`.
A run starts with `scanbim_connect` and ends with `scanbim_finish` or `scanbim_disconnect`.

Register the server once in Codex (`~/.codex/config.toml`; adjust the two paths):

```toml
[mcp_servers.scanbim]
command = "C:/path/to/PCD_Agent_Fassade/.venv/Scripts/python.exe"
args = ["-m", "scanbim.mcp_server", "--harness", "codex"]
env = { PYTHONPATH = "C:/path/to/PCD_Agent_Fassade", PYTHONIOENCODING = "utf-8" }
startup_timeout_sec = 60
tool_timeout_sec = 3600
```

or on the command line:
`codex mcp add scanbim --env PYTHONPATH=<repo> -- <repo>\.venv\Scripts\python.exe -m scanbim.mcp_server --harness codex`.

Interactive run:

1. `Start.bat`, then load a point cloud (or the reference room) in the Studio.
2. Click **Start investigation** and copy the task (it contains the scene ID).
3. Start `codex` in an **empty working folder** (not in this repository, so the agent only sees the lab tools), paste
   the task and send it.
4. The Studio shows components, views, plugin versions, plan, findings and fit reports and offers pause, resume, stop
   and further hints. The final result is a downloadable IFC file.

Headless batch runs (`Batch.bat`, see below) start `codex exec` themselves with only the ScanBIM MCP server enabled
(no shell, browser or other MCP servers; `scanbim/batch/runner.py`, `run_codex`). Token usage is forwarded to the
research log. Another agent (e.g. a different MCP client) can be added later via `scanbim/external_harness.py`
(`HARNESSES`), `scanbim/mcp_server.py` (`--harness`) and `RUNNERS` in `scanbim/batch/runner.py`.

## Reconstruction workflow

The model connects with `scanbim_connect`, requests views, reviews the plugin catalog and derives structure type and
geometry from the data. It activates suitable procedures, adapts them or develops new plugins. It then works component
by component: investigate, measure, build a semantic IFC component, compare its actual IFC geometry with the points,
improve and continue.

The model chooses methods, views, order and checks itself. A successful program run is not a geometric quality
approval. Open reconstruction work is documented as `partial`.

The shared agent guidance (`scanbim/engineering_guidance.py`, `scanbim/harness_contract.py`) follows how a
structural engineer reconstructs an existing structure. **For facades this guidance is the first place to adapt.**

## Code map

| Path | Content |
|---|---|
| `scanbim/app.py` | FastAPI Studio (REST API, web UI, harness endpoints) |
| `scanbim/tools.py`, `tool_contracts.py` | laboratory tool catalog offered to the agent |
| `scanbim/mcp_server.py` | MCP server = Codex adapter |
| `scanbim/external_harness.py`, `harness_contract.py` | scene ownership of an external agent, system instructions |
| `scanbim/engineering_guidance.py`, `guidance.py` | domain guidance for the agent (currently bridges) |
| `scanbim/ifc_export.py`, `ifc_tools.py`, `solids.py`, `profile_parts.py` | IFC building and export (IfcOpenShell) |
| `scanbim/fit.py`, `review.py`, `model_tests.py` | comparison of IFC geometry with the scan |
| `scanbim/views.py`, `sections.py`, `segmentation.py`, `geometry.py` | views, sections, point selections |
| `scanbim/plugins.py`, `experiments.py`, `sandbox/` | agent-written plugins, Docker execution |
| `scanbim/alignment*.py`, `bearings.py`, `deck_equipment.py`, `bridge_catalog.py`, `materials.py` | bridge domain tools (reference) |
| `scanbim/research/`, `science/` | research recording of every run |
| `scanbim/batch/` | batch runs over dataset folders (`Batch.bat`) |
| `scanbim/evaluation/`, `monitor/` | evaluation (cloud-to-mesh, mIoU) and Evaluation Monitor |
| `web/` | Studio web UI (Three.js) |

## Lab tools in detail

`crop_points` cuts world AABBs or oriented bounding boxes along the component's own axes directly from the source data before drawing a bounded sample. `section_profile` returns numeric sections in freely chosen planes, 2D occupancy and point profiles. Both return a stored `selection_id` for reuse in clustering, PCA, plane fitting or custom plugins and show their selection in the viewer. Grids/quantiles are not finished component outlines. The agent should investigate local details such as webs, cap profiles and open railings rather than replacing them wholesale with closed boxes.

`configure_ifc` accepts `IFC4X3` and `IFC4.3` as aliases for `IFC4X3_ADD2`; invalid asset/type values return correction hints instead of a silent schema change.

The agent gets native argument fields for IFC configuration and views instead of only an untyped JSON string. Other tools accept `arguments` as an object; `arguments_json` remains compatible. `ifc_capabilities` reads the IFC enums that are actually installed, including facility and facility-part types. `IfcBridge` is recognised as an unambiguous alias for `asset=bridge`; invalid optional types are never invented.

`request_view(mode='comparison', element_ids=[...])` shows the scan on the left and the same scan with the edges of the actual IFC geometry on the right, with an identical camera. For `section`, the IFC triangles are cut exactly in the mid-plane; the scan points come from the section band. It is a wireframe rendering without hidden-line removal. Component IDs and local crops limit detail views. `span_m` is accepted as an alias for the input field `span`; other invalid image arguments return correctable errors instead of HTTP 500 text.

Local fit checks can keep the same stored point selection via `selection_id` and `baseline_id`. `build_and_check_part` automatically takes over a selection from the geometry experiment for checking and evidence. The agent receives progress feedback and the current scene state as a structured object. The model still decides on procedures, tolerances and revisions; there is no rigid approval threshold.

### Dense IFC working geometry

Components may first be built as detailed tessellated IFC geometry and then improved, re-meshed or simplified with justification under the same `element_id`. Up to 50,000 vertices and 100,000 triangles per mesh are allowed; this is an application budget, not an IFC format limit. The plugin result limit is 15 MB, the transport limit 16 MB. Dense arrays stay in the local result archive; the model can adopt them by experiment ID. Open measured surfaces remain working geometry; the final BIM deliverable still requires suitable solids. The worker image `scanbim-experiment:pi-v3` is built on the next start.

### Local sections along the structure axis

The open investigation task is the core of the workflow. The V2 addition describes available capabilities instead of a mandatory section or bridge pipeline. The model may explore tools, select scene-specific plugins, develop and version its own, and compare variants on the same data basis. Code execution returns a result or an error synchronously before dependent steps follow. Progress feedback does not prescribe a particular method. The reconstruction quality achieved must be checked in new runs.

`section_series` examines several stations along a 3D reference line measured by the agent (`path`, world coordinates in metres). `stations` are strictly increasing 3D arc lengths along this line, at most 24 per call. Section normals follow the local tangent; at a kink the angle bisector is used. The line is a hypothesis and does not detect structure ends automatically. Each section is filtered individually from the source before a local sample is drawn. An already sampled `selection_id` cannot recover lost detail.

`derive_alignment` measures this reference line from the source points of an elongated component (e.g. a bridge superstructure): horizontal curvature and gradient including crests/sags. A straight PCA axis with a pure height fit places sections too straight on a slight curve. The tool therefore iteratively projects the points onto the current axis, measures the transverse centre (robust transverse extent) and height (`elevation: top|middle`) per station, smooths robustly (smoothing spline with outlier weighting) and shifts the axis until convergence. The result is `path` (for `section_series` and `build_profile_part`), radius, gradient and deviation from the chord per station, plus residuals. Instead of `origin`/`axis`/`length_m`, `build_profile_part` accepts this `path` (optionally `start_m`/`end_m`) and sweeps the identical profile with mitre joints along each tangent; the closed body is exported as `IfcTriangulatedFaceSet` (fast to evaluate; the axis is thinned beforehand with `path_tolerance_m`, default 2 mm). Profile and axis are stored in the pset `ScanBIM_RegularProfile`.

`derive_alignment` describes plan and gradient each with the simplest sufficient model (line, quadratic, cubic or regression spline with `min_knot_spacing_m`, selected by BIC). Outlier stations are determined first with stiff models; deviating station ranges (e.g. caps on wing walls, joints, cross girders) are reported in `deviating_station_ranges_horizontal_m`. Tested on surface samplings of the sample bridges: straight superstructures stay straight (cap edges parallel within ±1 cm), the axis height follows the top of the surfacing within a few millimetres, crest radius about 1080 m against about 1000–1100 m in the IFC.

`derive_alignment` and `section_stack` (`refined_path`) return freely smoothed axes. They can contain tangent kinks and direction changes the scan does not support; `path_quality` and `refined_path_quality` report kink angles, sign changes and the smallest radius from the support points. The final axis is determined by `fit_alignment_elements` as a chain of alignment elements with continuous tangent: plan line/clothoid/circular arc, profile line/vertical curve (quadratic parabola). Observables are either the transverse centre per station (an edge occluded on one side is corrected from the reliable edge) or, more precisely and the only correct choice for widening/narrowing, axis-parallel edge lines from `section_stack` (`line_points`; several lines as parallels with a shared element chain, `lateral_offset_m` to the axis). The tool returns the curvature diagram, compares the usual element sequences by BIC with an effective station count (correlated station deviations count once; on a tie the simplest sequence wins), reports element tables (start/end station, R, A, tangent points, tangent length, versine model vs. measurement, gradients, H, offset), systematic residuals and plausibility warnings, and samples `path` from the elements (each element boundary is a support point, uniform kink angle per element). The station measurement takes the highest dense height level as the roadway surface (vehicles and people on it, terrain or girders below do not count) and searches for the edges in the full point cloud around the selection as the first density gap at roadway height: a straight selection box on a curved superstructure would otherwise cut it off, and the selection boundary would appear as an edge or as an apparent narrowing (message `auswahlgrenze_statt_kante`). Stations with regular width determine the centre; at disturbed stations the edge whose centre matches the neighbours counts. `observable` chooses the centre or an edge (auto on width changes). Sequences with R < 30 m are considered implausible. `section_stack` additionally returns `element_axis`: the element axis regularised from the tracked edges, compared with `refined_path` on the same stations and recommended; neighbour registration only searches within the physically possible offset and no longer drifts. On IFC4X3 export the most recently fitted axis is written as `IfcAlignment` (horizontal LINE/CLOTHOID/CIRCULARARC, vertical CONSTANTGRADIENT/PARABOLICARC, referenced in the structure). Tested on a synthetic line-clothoid-arc alignment (R = 400 m, A = 150 to within 0.3 %, lateral deviation <= 1 mm, also with scan shadows and vegetation) and on a bridge scan: the element axis from the outer edges gave a sharper section overlay than the kinked `refined_path` (0.407 vs. 0.380) with 0 instead of 10 direction changes.

### Deck equipment: railings, guardrails, fences

`detect_deck_equipment` finds ALL axis-parallel longitudinal objects on and next to the superstructure along the measured axis, including more than two railings: edge railings, a guardrail between carriageway and footpath, a fence or a noise barrier beside it. Procedure in the axis frame (station s, transverse u, height h above the roadway): surface per section as the highest dense level with a wide transverse median (a second pass only near the median profile, so scan gaps do not turn the underside into the surface), superstructure edge and kerbs; longitudinal objects as transverse ranges that have points above the surface in almost every 0.25 m section; per object the continuous bands (handrail, rail, guardrail beam, mesh, panel) as measured consensus cross-sections and the posts as periodic members in the gaps between the bands. The period comes from autocorrelation, all members of a bay (post pair, intermediate post, spacer) from folding with this period; each post is located individually, missing posts and irregular bays are reported. Per post: cross-section, foot (lower end of the connected post), base plate (raised area) and fixing (top-mounted or side-mounted at the cap edge); anchorages are given as world coordinates. Infill bars are detected with spacing and individually measured stations. Classes: gelaender (IfcRailing HANDRAIL), schutzeinrichtung (GUARDRAIL), zaun (FENCE), laermschutzwand, betonschutzwand; masts, vehicles and people are single objects. `build_deck_equipment(lane=...)` builds an object like the catalog patterns as ONE IfcRailing with one closed body per part (posts, base plates, beam/handrail/rails as a sweep along the object line, infill bars, mesh as a thin panel) and writes post stations and anchorages to the pset `ScanBIM_Equipment`.

Measured on the real bridge (32.6 m, 12.7 million points, 12 s): on the left a bar-infill railing side-mounted at the cap edge (15 posts, 2.283 m, grid deviation RMS 16 mm, bars 0.13 m), a guardrail between carriageway and footpath (beam 0.42-0.74 m, 23 posts, 1.339 m), an inclined 2.5 m mesh fence (8 posts, 4.05 m); on the right a railing with post pairs (17 bays, 1.879 m, RMS 9 mm); a lighting mast as a single object. Built railings: median scan-to-model distance 1.6-1.7 cm.

### Bearings

`detect_bearings(element_id=<pier/abutment>)` measures the support zone in the frame of the substructure: superstructure underside as the dominant plane of the lowest points (RANSAC), plan width per 1 cm height, top of substructure (where the substructure cross-section ends), clear height and visible share of the bearing zone. Several bearings on one bench are separated; for each bearing the layer sequence is read from below (bearing bench -> plinth -> narrowest part = bearing -> next wider part = girder or slab). Result per bearing: shape (circle vs. rectangle fit), diameter or length/width, height, upper plate/joint, plinth, world bottom/top, type hint (elastomeric, pot/spherical, concrete hinge) and ready-made `build_profile_part` arguments for IfcBearing and plinth. Monolithic connections (frame/integral) and occluded bearing zones are reported instead of inventing bearings. Basis: VHFL installation guideline (mortar joint 2-5 cm, bearings horizontal), RiZ-ING Lag 6/9-11, sample IFCs (elastomeric bearing 0.525 x 0.525 x 0.19 m on plinth 0.69 x 0.69 x 0.33 m). On the real bridge: round bearings Ø 0.57-0.64 m directly on all four round pier heads (pier head 0.18-0.19 m below the slab); the bearing zone at the abutment is largely occluded.

### Objektkatalog Ingenieurbau and material

`scanbim/data/objektkatalog_ingenieurbau.json` (from `scripts/extract_objektkatalog.py`, BIM.Hamburg Objektkatalog Ingenieurbau V005) contains the object overview (_IDEbene1/2/3 -> IFC class, 753 rows) and the property tables with mandatory properties per LoI. `bridge_catalog` shows the catalog designation per component and finds free terms (e.g. Kantenschutzwinkel); `set_ifc_metadata changes.objektkatalog` sets another valid designation. The export writes `Pset_Objektinformation` (_IDEbene1-3, _Bemerkung) and `Pset_Baustoff/_Baustoff` (hypothesis or `undefiniert`). Railings and vehicle restraint systems are not part of this catalog.

`analyze_material` determines the construction material as a hypothesis from the real scan colours: colour relative to the 5 m surroundings (exposure, grey balance, shadows discarded), colour texture, shares of vegetation/rust/white, likelihood per class times the prior of the component type (a component type only accepts materials it is built from; a deviating colour is reported as `abweichung` and condition). `farbbeleg` shows whether the colour supports the prior; without colour evidence the confidence is capped. On the real bridge: concrete components reinforced concrete by colour, surfacing asphalt (warmer, b* +3), railings galvanised (colour supports); south abutment rather natural stone/masonry by colour (visual check).

### Bridge component catalog

`bridge_catalog` provides priors from sample IFC bridges: component terms, recommended IFC4X3 class and PredefinedType, observed dimension ranges, contacts between components (`liegt_auf`, `traegt`, `grenzt_an`), observability in the scan and checked cross-section templates at mid-component (section area consistent with volume/length). If `semantic` is set to a catalog key when building (e.g. `kappe`, `quertraeger`, `lager`), the IFC export uses the recommended class and PredefinedType if the schema knows them; `ifc.class`/`ifc.predefined_type` override this. PredefinedTypes that require a finding (bearing type, foundation type) stay open. The catalog is not a geometry source: dimensions and profiles are always measured from the scan. The key `achse` describes the reference line of all longitudinal components: alignment elements, setting-out formulas (versine, tangent length, A^2 = R*L), plausibility rules, IfcAlignment mapping, measuring procedure and the axes of the sample IFCs (`alignments`, read from IfcAlignmentCurve by the extraction script).

The key `ausstattung` (terms Leitplanke, Schutzplanke, Zaun, Pfosten, Verankerung ...) provides rules, measuring procedure, IFC structure and `aufbau_muster`: the railings and restraint systems decomposed from the sample IFCs with parts, dimensions, height levels and spacings (e.g. Super-Rail dowelled on top: base plate 0.30 x 0.30 m, sigma post 0.063 x 0.125 m every 1.325 m, spacer, beam 0.31 m high).

Regenerate: `python scripts/extract_bridge_catalog.py <folder with IFC bridges> scanbim/data/bridge_catalog.json`. Files without "Bruecke/Bridge" in the name are skipped. IFC4X2 models with `IfcAlignmentCurve`/`IfcSectionedSolidHorizontal` only yield classes and names with IfcOpenShell 0.8.5, no geometry.

Each station returns local axes, occupancy grids, a point preview, point counts, its own source point selection and `view_arguments` for `request_view`. Empty sections stay explicitly empty. The agent can segment the selection, develop a local diagnostic mesh and analyse contours with plugins. Component assignment and meshing are not automatic. The surfaces of an analysis mesh must be checked against the source points; gaps must not be closed wholesale.

The shared working instructions offer tracking observed component profiles along their own axes, ends and offsets as one possible method. Cross-section contours can be compared against the actual IFC geometry. Completely unobserved components remain hypotheses in the plan unless a hypothetical completion was requested. Number, position and evaluation of sections and the geometry algorithms are chosen by the model. This is no automatic quality guarantee.

### Self-developed tools as plugins

The model receives `create_plugin`, `list_plugins`, `read_plugin`, `set_plugin_enabled`, `run_plugin` and `import_plugin` as `scanbim_*` tools. Active versions are run with `scanbim_run_plugin`. They accept plugin parameters, local regions, stored point selections and time limits. Disabling and version changes remove the old registrations; parallel scenes keep their respective versions.

All self-developed analysis, geometry, validation and visualisation procedures are versioned. The legacy paths `run_experiment`, `define_tool` and code in `build_and_check_part` also store a plugin first. Existing candidates are selected per scene by their assumptions and suitability. There is no rigid filter by building type and no manual approval step.

An immutable version consists of `plugin.json`, `main.py` and a fixed `index.mjs` entry (kept for portability). Generated Python code runs exclusively in Docker, without network and with resource limits. It receives `parameters`, `points`, `colors`, `data_info` and `iter_point_blocks()`; results are stored in `result`. Points are world coordinates in metres.

Packages live in `data/.scanbim-plugins/<id>/versions/<version>/` and survive a scene reset. The **Plugins** tab offers enable/disable, version selection and ZIP export. Syntax errors are kept as revisable drafts. Plugin version, experiment and source data are linked through to the component evidence. Candidates are not activated automatically in other scenes. An automatic A/B learner is not implemented.

## Evaluation

### Folder structure

```
datasets_incoming/<dataset>/      input only: original point clouds, batch.yaml, batch_state.json (Batch.bat)
data/<scene_id>/                  agent working folders = original logs (events.jsonl, state.json, experiments, views)
data/research/runs/<run_id>/      research capture of every run (manifest, events, tokens, IFC snapshots, tools)
data/research/monitor/            evaluation cache and knowledge checkpoints of the Evaluation Monitor
data/results/                     readable results, rebuilt and extended automatically (never edit by hand)
  index.csv                       one row per reconstruction: experiment, bridge, model, run, scene, files, scan
  <experiment>/ifc/               final IFC per reconstruction: <bridge>__<model>__<run8>.ifc
  <experiment>/mesh/              same model as binary PLY mesh (terrain excluded) for CloudCompare
  <experiment>/c2m/               pairs.csv, icc_subsets.csv (RQ1 reference), c2m_results.csv, c2m_subsets.csv, crops
  <experiment>/_superseded/       attempts the batch archived and replaced
data/logs/                        studio/ (start logs), batch/, monitor and harness logs
data/_archive/                    older states, kept unchanged
```

The folders `data/<scene_id>/` and `data/research/` are the original logs and are never modified by the evaluation.

### Recording

Every agent run is recorded as a research run (`scanbim/research`): manifest (Git state, versions, model, prompts,
input hash, tool repository), events with parent IDs and phase, token usage per model request, IFC snapshots,
image inputs, tool provenance and termination reason. Configurations and ablations for hand-prepared experiments:
`python scripts/experiment.py arm|prepare|matrix` (Batch.bat prepares its runs itself).

**Batch reconstruction:** put point clouds and a `batch.yaml` into `datasets_incoming/<dataset>/` and, while
`Start.bat` is running, run `Batch.bat "<folder>"` (template: `datasets_incoming/facade_example/`). Without a
folder argument every dataset folder that has a `batch.yaml` is run (folders without one are skipped). Per-point labels in the clouds are stripped before the agent sees the data and are not stored. Ctrl+C or a file `STOP` in the dataset folder pauses the
batch; running `Batch.bat` again resumes from `batch_state.json` (`--retry-failed`, `--rerun <bridge>`). After every
finished run it updates `data/results` (IFC and meshes); at the end of the batch also the RQ1 table.

### Evaluation Monitor

`Start.bat` also starts the Evaluation Monitor at http://127.0.0.1:8770 (alone: `Evaluation.bat`, options `--port`,
`--data`, `--no-browser`; `Evaluation.bat help` lists the other evaluation steps). It runs as a separate low-priority process and cannot influence the agent.

- **Results:** RQ1 geometric accuracy, RQ2 tool analysis (tool provenance, tools per phase, measurement tools per
  model, techniques in the agents' code, tool chains) and German text building blocks, all derived from the logs
  and the C2M tables; CSV/LaTeX/PNG export.
- **Bridges and runs:** live checkpoint evaluation (C2M, coverage, components, tool timeline, tokens) on a shared
  time axis; resumed runs are shown as one run.
- **Learning & knowledge graph**, **knowledge graph clusters**.

When no run is live, the monitor brings `data/results` up to date for finished runs (IFC, mesh, pairs) and, if
`icc_cli` is installed, computes the RQ1 table for new reconstructions.

### RQ1: cloud-to-mesh accuracy (CloudCompare-reproducible)

RMSE, mean, std (population), median and max of the unsigned distance of **every** point of the original scan to
the nearest triangle of the IFC model, with `IfcGeographicElement` (terrain) excluded, for "All points" and the
subsets `d < X cm` (X = 0.1, 0.5, 1, 2, 3, 4, 5, 10, 20, 50, 100). The reference values come from
ifc_cloud_compare (`icc_cli`, Rust, separate project):

```powershell
.\Evaluation.bat update                 # IFC + mesh + pairs + icc table for new reconstructions (Batch.bat and the monitor do this too)
.\Evaluation.bat rmse --all             # recompute the whole icc table
.\Evaluation.bat c2m --write-crops      # optional: own engine, crops, c2m_results.csv
.\Evaluation.bat view --open            # optional: 3D dashboard of the crops
```

`icc_cli` (separate Rust project ifc_cloud_compare, not part of this repository; ask your supervisor) is found via the
environment variable `ICC_CLI`. Without it, the RQ1 table is skipped.
To check a value in CloudCompare: load the point cloud from `datasets_incoming` and the mesh from
`data/results/<experiment>/mesh/` (terrain is already removed), compute cloud-to-mesh distances with *signed
distances* switched off and filter the scalar field (e.g. 0 to 1 m for d < 100 cm). Loading the IFC directly in
CloudCompare includes the terrain and gives different values.

## Data and paths

Ports 8766 (Studio) and 8770 (Evaluation Monitor), runtime data in `data/` (not in git), Python environment in
`.venv`. The variable `SCANBIM_DATA_DIR` overrides the data path. A scene can only have one active agent run.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
Start.bat -CheckOnly
```

In the automated workflow test the Docker output is simulated; no model requests are sent. Real container tests need
`SCANBIM_TEST_DOCKER=1` and a reachable Docker Engine.

**Status of this handover copy:** derived from the bridge version (ScanBIM Studio V2). The DeepSeek Harness and the
Claude Code adapter were removed; Codex via MCP is the only agent. The test suite has **not** been run on this copy
yet; run it first and fix what the removal broke.

## Licence

No open-source license has been chosen for the project's own code. Three.js: `web/vendor/THREE-LICENSE.txt`;
dependencies keep their respective licenses.
