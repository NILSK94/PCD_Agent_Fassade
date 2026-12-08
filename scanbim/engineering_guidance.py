"""Compact V2 capabilities supplement to the open V1 investigation contract."""

ENGINEERING_GUIDANCE = """
Use this environment as an open engineering laboratory. Choose and revise your own methods,
decomposition, representations and investigation order for the actual observed asset. No fixed
bridge template, section count, compulsory algorithm or plugin pipeline is prescribed; the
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
groups/surfaces, build and inspect diagnostic meshes, fit contours, derive an axis/gradient (derive_alignment),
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
SECOND PASS: REGULAR CROSS-SECTION AND DETAILED BIM COMPONENTS. After the first model exists,
translate free meshes into real IFC BIM geometry. Regular means constant along the component axis,
built from a precise measured profile; it does NOT mean coarse. Keep every supported detail.
1. Re-slice the superstructure precisely along an axis that really follows it (horizontal curve AND
   gradient/crest). A straight PCA line, a z-only fit or a hand-made straight path makes curved
   components too straight; build_profile_part reports alignment_check when a component does not
   follow the latest measured axis. derive_alignment gives a first measured axis; on a narrow or
   straight crop it is biased towards that crop, so give it the whole deck width.
   A profile read from one or a few sections carries their local noise and occlusion. section_stack
   is a native tool for this: it reads full-density points, overlays many thin slices along the
   axis, registers whole slice images to correct the axis (refined_path) and tracks the same
   breakpoints (cap edge, kerb, cantilever tip, haunch) through every slice into 3D feature lines.
   Its overlay_sharpness compares axes objectively in the same corridor: higher means the slices
   coincide better. Judge its outputs like any evidence: inspect the stack image, check feature
   outliers and deviating_station_ranges (ends, wing caps, joints), stack regular stretches
   separately (start_m/end_m) where the section changes, and use section_series/section_profile
   single slices for detail images. When the method does not fit the structure, change it: it is
   the editable plugin section_stack (read_plugin, create_plugin with plugin_id=section_stack,
   set_plugin_enabled, run_plugin without selection_id for full density), or write your own.
   A road or bridge axis is DESIGNED from elements: plan Gerade, Klothoide, Kreisbogen; vertical
   constant gradient and parabolic Ausrundung (Kuppe/Wanne); the tangent is continuous everywhere.
   derive_alignment and refined_path are freely smoothed and can carry tangent kinks and direction
   reversals that the scan does not support (path_quality, refined_path_quality). Before building,
   fit the final axis with fit_alignment_elements: preferably on line_points = feature_lines
   world_line_xyz of edges parallel to the axis (outer edges, cap edge, kerb; small
   du_peak_to_peak_m) with lateral_offset_m to the axis; station centres only when the width is
   constant. Read the curvature diagram, compare element-sequence hypotheses (plan_elements,
   kandidaten delta_bic; take the simplest when they are equivalent), check systematische_abweichungen,
   measured vs. modelled chord sagitta per arc and warnings, and confirm the element axis with
   section_stack(refine_axis=false): its overlay_sharpness should match or beat refined_path.
   section_stack already returns element_axis (edges regularised as elements, compared with
   refined_path on the same stations, recommended). A selection that cuts the deck (straight box on
   a curve) is detected (auswahlgrenze_statt_kante); edges then come from the full cloud. With IFC4X3
   the latest fitted axis is exported as IfcAlignment, referenced in the bridge.
   bridge_catalog components ["achse"] lists the element rules, formulas and IfcAlignment mapping.
2. Derive the Regelquerschnitt from many stations (e.g. the section_stack consensus: groups,
   top/bottom breakpoints, outline_candidate_uv, scatter over slices), not from a single station:
   deck slab, cantilevers, cross-fall,
   edge beams/caps (Kappen), cornices, drip notches, chamfers, webs/main girders, haunches,
   surfacing/roadway (Fahrbahn), footway, kerb (Schrammbord), railing posts and handrail.
   Report the scatter between stations; it is evidence for regularity. Per-slice residuals of a
   candidate profile (section_stack profile=...) or of a built part (section_stack element_id=...)
   show where it fails along the axis (ends, curves) and which vertices are off.
   bridge_catalog lists typical components, IFC4X3 classes, dimension ranges, contacts and
   cross-section templates from example bridges: use it to name, classify and plan, and to compare
   measured profiles; never copy its dimensions or profiles into the model without scan evidence.
3. Decompose the superstructure into these recognizable components. Give each its own profile
   polygon with all measured vertices, and build it with build_profile_part (IfcExtrudedAreaSolid)
   along the measured axis: correct semantic/IFC class (IfcSlab, IfcBeam, IfcKerb, IfcPavement,
   IfcRailing, IfcMember ...; semantic=<bridge_catalog key> sets class and predefined type), adjacent components sharing exact interface coordinates, no gaps or
   overlaps. Curved or graded alignments: build_profile_part with path (fit_alignment_elements path,
   start_m/end_m per component) so the identical profile follows the curve,
   not straight chord segments. Caps and edges whose feature lines leave the axis (wing caps, flares)
   end where the regular section ends; model the deviating stretch separately along its own line.
   Repeated items (railing posts, cross-girders) use one measured spacing and identical regular
   bodies; handrails and rails are profile extrusions.
   Deck equipment: there may be MORE than two railings - e.g. edge railings plus a guardrail
   (Schutzplanke) between roadway and footway and a fence or noise barrier next to it. Run
   detect_deck_equipment along the final axis: it separates every longitudinal object by its own
   lateral lane, classifies it (gelaender, schutzeinrichtung, zaun, laermschutzwand,
   betonschutzwand), measures continuous members, the post grid (each post located; missing posts
   and irregular fields reported, never invented), post section, foot, base plate and mounting, and
   returns the anchor positions (verankerungen_xyz). Check its image, then build every object with
   build_deck_equipment(lane=...): one IfcRailing per object with one closed body per part (posts,
   base plates, rails, bars) as in the catalog samples. Masts in a railing lane are separate items;
   vehicles and people are temporary. bridge_catalog components ["ausstattung"] lists the sample
   structures (post sections, spacing, base plates, spacers, beam heights).
4. Replace the superseded dense mesh (element_id or replaces) only after the regular parts have been
   checked against the source points (fit, comparison section views at several stations). Keep a
   dense part only where the scan contradicts a regular form, and state why.
5. Bearings: run detect_bearings(element_id=<pier or abutment>) for every support. It reads the
   layers between support top and superstructure (Auflagerbank -> Lagersockel -> Lager -> girder or
   slab), separates several bearings on one bench, reports shape, size, height and a type hint, and
   says when the connection is monolithic (frame/integral: no bearing) or the bearing zone is hidden
   (do not invent bearings). Build each with build_profile_part(**bauen.lager / bauen.lagersockel)
   and cut the support back to the measured bench top. bridge_catalog components ["auflager"].
   Naming and properties follow the Objektkatalog Ingenieurbau (D-OK): bridge_catalog shows
   _IDEbene1/2/3 per component (set_ifc_metadata changes.objektkatalog for other designations); the
   export writes Pset_Objektinformation and Pset_Baustoff. Building material: analyze_material
   (true RGB only) gives a hypothesis with farbbeleg; store it only with that evidence.
6. Then adapt the other components to the superstructure: abutments, wing walls, piers, bearings
   and terrain interfaces get regular profile/extrusion bodies too, aligned to the same axis, with
   consistent levels and contact surfaces to the superstructure.
Record the Regelquerschnitt (dimensions, stations used, scatter) in the plan and decisions.
Human user_guidance about this pass has priority over these defaults.

For infrastructure, configure the actual facility and IFC4X3_ADD2; ifc_capabilities supplies valid
enums. A bad argument or failed image is a recoverable tool problem, not proof of missing IFC
support or absent detail. Keep useful measurements, code, decisions and open questions available
across revisions. Finish partial with specific obstacles when evidence or budget is exhausted.
"""
