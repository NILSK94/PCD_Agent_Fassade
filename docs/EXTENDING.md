# Extending the framework: facades and an MCP bridge to Revit

This document is the starting point for the student project. It describes where the framework currently
stands and where the two extensions plug in. It is a guide, not a fixed specification. Discuss the decisions
with your supervisor.

## Starting point

- The agent is OpenAI Codex. It sees only the `scanbim_*` tools of the MCP server `scanbim/mcp_server.py`.
  The tool list comes from the Studio (`/api/harness/catalog`, built from `CATALOG` in `scanbim/tools.py` plus the
  plugin contract). **A new tool in the catalog automatically becomes a new MCP tool for Codex.**
- The system instructions the agent receives on `scanbim_connect` come from `scanbim/harness_contract.py`
  (`LAB_INSTRUCTIONS`, `INSTRUCTIONS`) and `scanbim/engineering_guidance.py` (`ENGINEERING_GUIDANCE`).
  Both are currently written for bridges / civil structures.
- The IFC export (`scanbim/ifc_export.py`, `scanbim/ifc_tools.py`) already supports `asset="building"`
  (`IfcBuilding`, storeys) and the classes `IfcWall`, `IfcSlab`, `IfcRoof`, `IfcBeam`, `IfcDoor`, `IfcWindow`, ...
  (see `ASSETS` and the class table in `ifc_export.py`).
- Domain tools for bridges (`alignment*.py`, `bearings.py`, `deck_equipment.py`, `bridge_catalog.py`,
  `section_stack.py`, `materials.py`) show how a domain tool is built: measure from the point cloud,
  return numbers and point selections, build an IFC element, document the evidence.

## 1. Facades

Suggested order:

1. **Data.** Collect a few facade scans (TLS/MLS/UAV, ideally with known reference geometry or labels) and put them
   into `datasets_incoming/<name>/` (template: `datasets_incoming/facade_example/`). Do not commit the point clouds.
2. **Baseline run.** Run Codex with the unchanged framework on one facade (interactive or `Batch.bat`). Look at what
   the agent does, which tools it lacks and where the IFC is wrong. Keep this run as the baseline for comparison.
3. **Agent guidance.** Adapt `engineering_guidance.py` / `harness_contract.py` to facades (facade planes and
   storeys, opening grid, window/door types, reveals, cornices, balconies, materials). Keep the open,
   evidence-based style: describe goals and checks, do not prescribe a fixed pipeline.
4. **Domain tools.** Add facade tools analogous to the bridge tools, e.g.
   - facade plane(s) and storey lines (robust plane fitting, height histograms),
   - opening detection (gaps or depth jumps in the facade plane, regular grid, reveal depth),
   - window/door subdivision (frame, mullions/transoms) and `IfcWindow`/`IfcDoor` with `IfcOpeningElement`,
   - projections (balconies, cornices, pilasters) as separate elements.
   Register each tool in `CATALOG` (`scanbim/tools.py`), optionally with typed arguments in `native_parameters()`
   (`scanbim/tool_contracts.py`), and write a test in `tests/`.
5. **Catalog / semantics.** Optional: a facade component catalog analogous to `bridge_catalog.py`
   (terms -> IFC class/PredefinedType, typical dimension ranges, relations).
6. **Evaluation.** Use the existing evaluation (`scanbim/evaluation/`, `Evaluation.bat`): cloud-to-mesh distance,
   and mIoU if per-point labels exist. Compare against the baseline from step 2.

## 2. MCP bridge to Revit

Goal: the reconstructed components end up as native Revit elements (walls, windows, doors, ...), not only as IFC.

Constraints of the Revit API (important for the architecture):

- The Revit API is .NET (C#) and runs **only inside the Revit process**, as an add-in.
- Model changes are only allowed in a valid API context (e.g. via `IExternalEventHandler` / `ExternalEvent`) and
  inside a `Transaction`. An external process cannot call the API directly.

Possible architectures (to decide in the project):

| Variant | Idea | Pro / con |
|---|---|---|
| A. IFC import | Revit opens/links the exported IFC | no code needed, but no native, editable families; baseline for comparison |
| B. Revit add-in + MCP server | C# add-in hosts a small local server (HTTP/named pipe) and runs requests via `ExternalEvent`; an MCP server (Python, like `scanbim/mcp_server.py`) offers tools such as `revit_create_wall`, `revit_place_window`, `revit_query_types` and forwards them to the add-in | native elements, the agent can use Revit directly; more effort |
| C. Converter | ScanBIM element list (JSON) -> add-in creates Revit elements in one batch | deterministic and testable; the agent does not see Revit |

Notes for variant B/C:

- Put the Revit code into its own folder, e.g. `revit/` (C# solution, add-in manifest `.addin`) and, for the MCP
  part, e.g. `revit_mcp/` (Python). Build outputs (`bin/`, `obj/`) and `.rvt` files are excluded in `.gitignore`.
- Codex can use several MCP servers at the same time: register the Revit MCP server next to `scanbim` in
  `~/.codex/config.toml`. For batch runs, `run_codex` in `scanbim/batch/runner.py` currently allows **only** the
  `scanbim` server; a second server has to be enabled there explicitly (`-c mcp_servers.<name>...`).
- Mapping: ScanBIM elements (`state["elements"]`, IFC class, profile/axis, openings) -> Revit categories, families and
  types. Start with walls and rectangular openings / windows, then extend.
- Check existing open-source Revit MCP projects before building everything yourself.

## Working with git

- Work on branches (`feature/facade-openings`, `feature/revit-mcp`, ...) and merge via merge requests.
- Never commit: `data/`, point clouds, `.venv/`, API keys, Revit models. These are already in `.gitignore`.
- Run the tests before every merge: `.\.venv\Scripts\python.exe -m pytest -q`.
