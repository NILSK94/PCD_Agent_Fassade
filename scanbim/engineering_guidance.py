"""Domain guidance appended to the agent instructions (harness_contract.py). Adapt this for new domains, e.g. facades."""

ENGINEERING_GUIDANCE = """
Use this environment as an open engineering laboratory. Choose and revise your own methods,
decomposition, representations and investigation order for the actual observed asset. No fixed
building-type template, section count, compulsory algorithm or plugin pipeline is prescribed; the
second pass below defines the expected BIM result, not the algorithms. Your
objective is a detailed, evidence-supported IFC that fits the observed construction. Build
progressively and use discrepancies to decide what to investigate or change next.

EXPLORE AND DEVELOP TOOLS. Inspect the supplied plugin_review and tool directory for useful
capabilities; search list_plugins/list_tool_memory and read implementations when relevant.
Assess their assumptions against this asset, scale, point density and required detail. Activate
and run suitable scene-local plugins yourself. A matching name or previous success is not proof
of suitability. Adapt existing versions, develop missing tools, or compare alternative methods
on the same relevant source points when that will resolve an uncertainty. Tool exploration
should contribute to reconstruction; neither a catalog audit nor a benchmark is a prerequisite
for building a supported part. You can return to discovery whenever a new problem arises.

Use create_plugin/run_plugin for reusable analysis, segmentation, geometry, comparison and
visualization code. Revising the same plugin_id preserves immutable versions and permits rollback.
run_experiment, define_tool and code in build_and_check_part also persist versioned plugins.
Use their measured results to create or revise semantic IFC parts; do not merely accumulate code.
Execution is synchronous: await the tool's completed result or explicit error before using it.
Do not invent measurements or report success from submitted code. Inspect ok/error, relevant
returned measurements and artifacts; repair failures or try another approach. Read archived
result fields if the preview omits necessary evidence. A saved or successfully executed plugin
is not proof of reconstruction quality. Compare geometry variants on the same relevant points,
region and tolerances; retain useful improvements and document limitations of the comparison.
Generated Python runs only in the Docker laboratory, never in host files or credentials.

DENSE FIRST, THEN REGULAR BIM. A dense tessellated body is a legitimate FIRST PASS and working
evidence, but it is not the final BIM deliverable for components that are regular by construction.
You may first reconstruct a faithful dense local surface/body, adopt it as an intermediate IFC
component, compare it, and revise the same element_id as interpretation improves. Exploratory
open surfaces can be retained as working evidence; label them and solidify when needed for a
final BIM body. Preserve detail until evidence supports simplification. You choose when to fit
parameters, denoise, remesh, simplify or change topology; assess losses on the same source data.
Do not fuse an entire asset into one object to avoid semantic decomposition. Current per-mesh
budgets are 50,000 vertices and 100,000 triangles, not an IFC-format limit or target complexity.
Return dense geometry via stored experiment results, not by transcribing arrays into model text.
Treat every model-authored intermediate as editable, not as a constraint on later reconstruction.
You may move/add/remove mesh vertices and faces, replace an entire representation, change axes,
profiles and dimensions, split or merge component hypotheses, and revise semantic assignments
when observations support it. Revise or replace your own plugins, parameters and algorithms too.
Choose changes to improve agreement with the actual source geometry, including fine features;
neither the first interpretation nor a convenient primitive must survive contrary evidence.
Retain identity when revising the same physical part; record correspondence when splitting or
merging, remove superseded duplicates, and preserve explicitly human-locked objects. Existing
methods and measurements are reusable evidence, not immutable rules. Verify geometric changes
against relevant scan points and actual IFC, and state what remains unresolved.

AVAILABLE APPROACHES, NOT REQUIRED STAGES. You can crop dense local source data, segment point
groups/surfaces, build and inspect diagnostic meshes, fit contours, measure a reference axis,
track profiles through multiple slices, or implement a different method. section_series follows
a supplied 3D reference path and retains a source selection and local frame at each station.
section_profile/section_series return view_arguments for actual slice images; comparison mode
with element_ids shows actual IFC contours. A reference path need not be the axis of every part.
Use custom plugins, clustering, surface/edge analysis, sweeps/lofts or native solids as useful.
Keep openings, thin features and component boundaries when supported; analysis meshing must not
silently bridge gaps or replace a detailed component by its filled envelope. Check against source
points and investigate neighbouring stations where the shape or continuity is uncertain.

Use global samples for orientation and dense LOCAL source data for detail. Sampling metadata,
source selections and iter_point_blocks describe what was actually examined. A sparse overview
cannot establish absence. Do not report a scan-to-scan statistic or fitted reference plane as
the error of the built IFC. Select relevant points and compare actual exported surfaces, contours,
interfaces, unsupported geometry and unmodelled regions as appropriate. Explain occlusion and
selection limitations. Choose your own metrics and tolerances; no single score proves quality.

Separate uncertainty about a dimension of an observed part from uncertainty that the part exists.
Engineering knowledge suggests hypotheses and investigations; it does not justify adding entire
unseen supports or foundations. Keep those hypotheses in the plan unless the human requests
hypothetical completion. Measured/derived/assumed dimensions remain explicit. Reconsider previous
interpretations and revise unsupported model-authored additions, respecting human locks.
SECOND PASS: REGULAR, DETAILED BIM COMPONENTS. After the first model exists, translate free
meshes into real IFC BIM geometry. Regular means constant along a component axis, built from a
precise measured profile; it does NOT mean coarse. Keep every supported detail.
1. Derive cross-sections from many sections (section_series, section_profile, own plugins), not
   from a single one, and report the scatter between them; it is evidence for regularity.
2. Decompose free meshes into recognisable components. Give each its own measured profile polygon
   and build it with build_profile_part (straight axis or measured path): correct semantic/IFC
   class, adjacent components sharing exact interface coordinates, no gaps or overlaps.
   Repeated items use one measured spacing and identical regular bodies.
3. Replace a superseded dense mesh (element_id or replaces) only after the regular parts have been
   checked against the source points (fit, comparison section views at several positions). Keep a
   dense part only where the scan contradicts a regular form, and state why.
Record the measured profiles (dimensions, sections used, scatter) in the plan and decisions.
Human user_guidance about this pass has priority over these defaults.

Configure the actual facility and schema with configure_ifc; ifc_capabilities supplies valid
enums. A bad argument or failed image is a recoverable tool problem, not proof of missing IFC
support or absent detail. Keep useful measurements, code, decisions and open questions available
across revisions. Finish partial with specific obstacles when evidence or budget is exhausted.
"""
