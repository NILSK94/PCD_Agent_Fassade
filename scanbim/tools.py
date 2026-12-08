"""Shared tool boundary for human actions, open-ended VLM and reference demo."""
from __future__ import annotations
import copy
import hashlib
import json
import time
import uuid
from pathlib import Path
import numpy as np
from scipy import ndimage
from . import geometry as g
from .ifc_export import bim_state, export_ifc, inspect_ifc
from .ifc_tools import add_opening, add_terrain, change_join, configure_model, parse_mesh, set_metadata, ifc_capabilities
from .methods import apply_method, evaluate_method, list_methods
from .model import clean
from .views import render_view
from .review import review_model,model_signature
from .solids import build_available_solids, open_structural_surfaces, probe_thickness, solidify
from . import tool_memory
from .fit import inspect_fit
from . import segmentation
from .analysis_visuals import analysis_overlays
from .token_context import read_result
from . import plugins
from . import sections
from . import profile_parts
from . import alignment
from . import alignment_elements
from . import bridge_catalog
from . import section_stack
from . import deck_equipment
from . import bearings
from . import materials
from . import objektkatalog

CATALOG={
 "derive_alignment":"MEASURE the curved 3D axis/gradient (plan curvature AND longitudinal slope/crest/sag) of an elongated component, e.g. a bridge superstructure, from source points instead of a straight PCA line or a plain z fit. args:{selection_id?:string,region?:{min,max},path?:[[x,y(,z)],...] start hypothesis,station_step?:m,elevation?:top|middle,min_knot_spacing_m?:10,min_bin_points?:30,max_path_points?:128,path_tolerance_m?:.001,sample_limit?:200000}. Iteratively projects points onto the axis, measures per station the lateral centre (robust lateral extent) and height (top: surface near the axis; middle: middle of the vertical extent), picks the simplest sufficient model for each (straight, arc, cubic, spline; BIC, robust against outlier stations) and shifts the axis until convergence. Deviating station ranges (cross-section changes) are reported. For short, wide bridges pass a start hypothesis path in the longitudinal direction. Returns path (world coordinates, directly usable for section_series and build_profile_part.path), stations with direction, radius, gradient, deviation from the chord, circle radius, crest/sag radius, residuals and outlier stations. Restrict the selection to the superstructure. The result is a freely smoothed start hypothesis (path_quality: kink angles, direction reversals); determine the final axis as alignment elements with fit_alignment_elements.",
 "fit_alignment_elements":"Axis from ALIGNMENT ELEMENTS instead of a free curve: horizontal alignment as a chain of line/clothoid/circular arc, vertical alignment as constant gradient/vertical curve (crest, sag), tangent always continuous. Avoids the kinks and direction reversals of freely smoothed axes (derive_alignment, section_stack refined_path). args:{selection_id?|region? (superstructure points: lateral centre per station) OR line_points?:[[[x,y,z],...],...] edge lines parallel to the axis (section_stack feature_lines[..].world_line_xyz, e.g. outer_edge_left/right; more precise, and the only correct option where the deck widens or narrows; several lines = parallels sharing one element chain),lateral_offset_m?:0 (shift path from the first line to the axis, left positive),vertical_offset_m?:0,path?:start axis,plan_elements?:[\"gerade\",\"klothoide\",\"bogen\",...] hypothesis in measuring direction (gerade=line, klothoide=clothoid, bogen=arc; omitted: compare the usual sequences up to line-clothoid-arc-clothoid-line),vertical_elements?:[\"gerade\",\"ausrundung\",...] (ausrundung=vertical curve),min_element_length_m?,station_step?,elevation?:top|middle,curvature_window_m?,path_tolerance_m?:.001,max_path_points?:128}. Station measurement: running surface = highest dense height level (vehicles/people on it and terrain below do not count); edges come from the FULL point cloud around the selection (first density gap at running-surface height), so that a too narrow or straight selection on a curved superstructure does not yield a cut boundary as component edge (auswahlgrenze_statt_kante, warnings); stations with the regular width determine the centre, at disturbed stations (vegetation, scan shadow, attachment on one side) the edge that matches the neighbouring centre counts. observable?:auto|mitte|kante_links|kante_rechts (centre, left edge, right edge; auto: on width change fit the centre and both edges and choose the cleanest; beobachtungsvergleich). Sequences with R < 30 m are considered implausible. Returns the curvature diagram (kappa=1/R per station: constant=arc/line, linear=clothoid), lageplan/hoehenplan.elemente (horizontal/vertical elements: stations BA/BE (begin/end), R, A, tangent intersection point TS, tangent length, versine model vs. measured, gradients, H, sagitta, gradient change), kandidaten (candidates) with delta_bic (BIC with effective station count; for delta_bic <= 2 the simplest sequence), systematische_abweichungen (systematic deviations: missing element?), warnings (curvature jump, implausible R/H, element at minimum length, width change), path_quality and path (sampled from the elements, every element boundary is a vertex) directly for section_stack/section_series/build_profile_part. Check the element axis against other axes with section_stack(refine_axis=false) (overlay_sharpness). ifc_alignment: IFC4X3 segment parameters; export_ifc writes the most recently fitted axis as IfcAlignment (horizontal, vertical, referenced in the facility). Rules and formulas: bridge_catalog components:[\"achse\"].",
 "bridge_catalog":"Bridge component catalogue (priors from sample IFC bridges, NOT measurements of this scan) with designations of the Objektkatalog Ingenieurbau (D-OK, BIM.Hamburg V005: _IDEbene1/2/3, mandatory properties; export writes Pset_Objektinformation and Pset_Baustoff): terms (deck equipment: Gelaender (railing), Schutzplanke/Leitplanke (guardrail), Zaun (fence), built from Pfosten (posts), Fussplatte (base plate), Abstandhalter (spacer), Planke (rail beam), Holm (top rail) - key ausstattung; Kappe (edge cap), Fahrbahnplatte (deck slab), Haupttraeger (main girder), Quertraeger (cross girder), Lager (bearing), Lagersockel (bearing plinth), Kammerwand (ballast wall), Fluegelwand (wing wall), Pfeiler (pier), Fundament (foundation), Fahrbahnuebergang (expansion joint) ...), recommended IFC4X3 class/PredefinedType, observed dimension ranges, typical neighbourhoods (liegt_auf/traegt/grenzt_an = rests on/carries/adjoins), whether observable in a scan, and checked cross-section templates at mid-component; key achse (axis): alignment elements (Gerade, Klothoide, Kreisbogen, Ausrundung = line, clothoid, circular arc, vertical curve), formulas (versine, tangent length, A^2=R*L), plausibility rules, IfcAlignment mapping, measurement workflow and sample axes. args:{components?:[key or term],include_profiles?:false,max_profiles?:3}. Without components: overview and structural system. semantic=<catalogue key> when building sets the IFC class and PredefinedType automatically (ifc.class/predefined_type overrides). For naming, measurement planning, plausibility and comparison of measured profiles; geometry always comes from the scan.",
 "section_stack":"Overlay MANY thin cross-sections along a measured (curved) axis and derive the position AND shape of the profile from ALL slices instead of a single section. args:{path?:[[x,y,z],...] (derive_alignment path) OR element_id?:string (checks a built profile part slice by slice),selection_id?|region?|u_range?+v_range? (lateral/vertical corridor in the axis frame),start_m?,end_m?,slice_step?:m (default length/150, 0.1..1),slice_thickness?:m (<=0.08),cell_m?:0.02,consensus?:0.5,profile?:{outer,holes?} (score a candidate),refine_axis?:true,max_iterations?:3,min_knot_spacing_m?:10,simplify_m?:0.01,up?}. Reads source points at FULL density in the axis corridor (selections are thinned), projects them into the sweep frame of build_profile_part (u across, v up, station = 3D arc length), computes the occupancy share per cell across all slices, separates consensus groups (superstructure with edge caps, handrail) from sporadic content (posts, vegetation) and returns per group the top/bottom edge (median, spread), break points and outline_candidate_uv. Tracks the SAME break points/edges (cap edge, kerb, cantilever tip, haunch, outer edges) in every slice and links them into 3D edge lines (feature_lines.world_line_xyz) with a robust longitudinal model and outlier stations. Corrects the axis by registering whole slice images (FFT, against the mean image and the neighbouring slice) and fine feature tracking; each step is only accepted if the overlay becomes sharper (refined_path, axis.overlay_sharpness: higher = slices more congruent, compares axes objectively). Reports deviating station ranges (ends, joints, widening, edge cap on wing wall) and warnings, and returns a stack image. With profile/element_id: deviation per slice and worst profile locations. refined_path is a freely smoothed correction and may keep kinks/direction reversals of the input axis (refined_path_quality). element_axis additionally returns the axis as alignment elements derived from the tracked edges parallel to the axis (height from the slice registration as constant gradient/vertical curve), compares both on the same stations (overlay_sharpness_same_stations) and recommends one (recommended; element axis from 95 % of the sharpness of a kinked refined_path). The neighbour registration only searches within the physically possible offset (no period jumps on identical girders/posts) and does not drift. Build components with build_profile_part(path=element axis, profile from this stack). The algorithm is the editable plugin section_stack: read it with read_plugin, refine it as a new version with create_plugin(plugin_id=section_stack), execute it with run_plugin (without selection_id for full density).",
 "section_series":"Several local cross-sections along a 3D axis/gradient you measured yourself (preferably path from derive_alignment). args:{path:[[x,y,z],...],stations:[s,...],thickness?:.1,up?:[0,0,1],region?:{min,max},selection_id?:string,sample_limit?:200000,bins?:48}. path: 2..128 vertices; stations: 1..24 strictly increasing 3D arc lengths in metres between 0 and the path length. Each section follows the local tangent and is filtered from the source BEFORE sampling. Returns frame, contour points/occupancy and selection_id per station, empty sections explicitly. Determine the axis, structure ends and component assignment yourself from evidence; this is neither automatic segmentation nor a finished bridge model. Investigate section selections further with cluster_points, run_plugin and request_view.",
 "ifc_capabilities":"Read valid IFC values from the installed library. args:{asset?:building|bridge|road|railway|facility|site,schema?:IFC4|IFC4X3_ADD2}. Returns available facility types, asset_type, part.type and usage values, and a minimal bridge configuration. Use before guessing enum values.",
 "crop_points":"Save a LOCAL component crop from source data (filter BEFORE sampling). args:{region?:{min,max},box?:{origin:[x,y,z],axes:[[ux,uy,uz],[vx,vy,vz],[wx,wy,wz]],min:[u,v,w],max:[u,v,w]},selection_id?:string,sample_limit?:200000}. box: right-handed orthonormal local axes; region: world AABB. Returns selection_id, point counts and a sampling note. Investigate the selection further with PCA, clustering, planes, sections or your own plugin; not a finished classifier.",
 "section_profile":"NUMERIC local cross/longitudinal section from source data instead of just a plane fit. args:{origin:[x,y,z],normal:[nx,ny,nz],thickness?:.1,u_axis?:[x,y,z],region?:{min,max},box?:{origin,axes,min,max},selection_id?:string,sample_limit?:200000,bins?:48}. Returns local 2D points, occupancy grid, strip quantiles, exact selection_id and a section overlay. Choose axes and thickness yourself; investigate multi-layer cross-sections, webs, edge caps and gaps; do not treat quantiles as a finished contour.",
 "build_and_check_part":"Build a measured part directly as an IFC component AND check it against the point cloud. args:{name,semantic,experiment_id?:string,code?:string,selection_id?:string,region?:{min,max},element_id?:string,uncertainty?:string,tolerance?:.03,baseline_id?:string}. Your own code returns result={vertices,faces}; alternatively pass a successful experiment. A closed solid is required (terrain may be a surface). element_id revises the same component. Returns the IFC export and local fit feedback, no automatic quality approval.",
 "detect_deck_equipment":"Find, separate and measure DECK EQUIPMENT on the superstructure: ALL longitudinal objects parallel to the axis (any number of railings, guardrails, fences/noise fences, noise barrier walls, concrete safety barriers), including several side by side and between carriageway and footway, plus single objects (masts, signs; vehicles/people as temporary). args:{path?:axis (default: most recently measured axis, preferably fit_alignment_elements/section_stack element_axis),start_m?,end_m?,u_range?:[-20,20] across,max_height_m?:6,slice_step?:0.5,min_lane_share?:0.5}. Reads source points at full density in the axis frame (s station, u across with left positive, h above the running surface), measures the surface per slice (highest dense level, scan gaps handled), superstructure edge and kerb edges. Per longitudinal object (lane): lateral position u, height, continuous parts (handrail, chord, rail beam/top rail, mesh, panel) as measured consensus cross-sections including inclination, POSTS as periodic members in the gaps between the bands (period via autocorrelation, bay members via convolution: post pair, intermediate post, spacer; every post located individually, missing posts and irregular bays reported, never invented), per post its cross-section, foot, base plate (raised surface) and fixing (top-mounted / side-mounted at the cap edge), ANCHORAGES as world coordinates (verankerungen_xyz), infill (infill bars with spacing and measured bar stations, mesh, closed), class with justification and IFC class. Returns an image (cross-section with all objects, per object a station-height view with posts) and detection_id for build_deck_equipment. Structure of the IFC samples: bridge_catalog components:[\"ausstattung\"].",
 "build_deck_equipment":"Build a detected longitudinal object from detect_deck_equipment as a BIM component like the catalogue samples: ONE IfcRailing (GUARDRAIL/HANDRAIL/FENCE; wall for noise barrier/concrete safety barrier) with one closed solid per part: continuous parts as a sweep along the measured object line, posts at the measured stations with measured cross-section and foot, base plates where evidenced, infill bars at measured stations (chords derived), mesh as a thin panel. Pset ScanBIM_Equipment: post stations, Verankerungen_xyz, fixing, infill. args:{lane:string (id from objekte_laengs, required),detection_id?:string (default latest detection),name?,parts?:[durchgehende_teile,pfosten,fussplatten,fuellung] (continuous parts, posts, base plates, infill),start_m?,end_m?,element_id? (rebuild the same component),tolerance?:.03}. Returns element_id, parts, IFC check and fit; afterwards check deviations (request_view mode=comparison).",
 "detect_bearings":"Find and measure BEARINGS between substructure and superstructure: layer sequence bearing shelf/pier head -> bearing plinth -> bearing -> superstructure (girder, cross girder or slab soffit). args:{element_id?:pier/abutment (built component) OR point?:[x,y,z] on its top, up?:axis (default component axis or vertical), search_m?:1.5 (margin around the substructure), max_gap_m?:2.5}. Measures in the substructure frame: superstructure soffit (dominant plane of the lowest points, RANSAC), plan width per 1 cm of height, substructure top (where the substructure cross-section ends), clear height and visible share of the bearing zone; separates several bearings on one shelf and reads the layers of each bearing from below (shelf -> plinth -> narrowest part = bearing -> next wider part = superstructure). Per bearing: shape (round/rectangular by fit), diameter or length/width and direction, height, top plate/joint, bearing plinth, bottom and top level (world), type hint (elastomeric / pot-spherical / concrete hinge / strip bearing) and bauen.lager or bauen.lagersockel as ready build_profile_part arguments (IfcBearing; PredefinedType only from evidence). Reports monolithic connections (frame/integral: no bearing) and hidden bearing zones (do not complete them). Rules and samples: bridge_catalog components:[\"lager\"].",
 "analyze_material":"Determine the MATERIAL (Baustoff) of components from the real scan colours, as a hypothesis. args:{element_ids?:[id,...] built components (points <= tolerance_m from their surface),selection_id? (e.g. selection_id of a longitudinal object from detect_deck_equipment),semantic? (component type for the selection),tolerance_m?:0.03,store?:false}. Only with color_source=source_rgb. Colour relative to the 5 m surroundings (exposure normalisation, grey balance; shadow points discarded), colour texture, shares of vegetation/rust/white; likelihood per class (Stahlbeton, Asphalt, Stahl verzinkt, Stahl beschichtet, Stahl korrodiert, Elastomer, Holz, Naturstein/Mauerwerk = reinforced concrete, asphalt, galvanised/coated/corroded steel, elastomer, timber, natural stone/masonry) x prior of the component type. Returns baustoff (value for Pset_Baustoff/_Baustoff of the Objektkatalog), konfidenz (confidence), farbbeleg (colour evidence: supports/neutral/contradicts the prior), nur_farbe ranking (colour only), abweichung (colour suggests otherwise), zustand (condition: vegetation, rust, efflorescence) and features. store=true saves the hypothesis on the component (exported as Pset_Baustoff with _Bemerkung). Colour does not prove a material: state the evidence and a visual check.",
 "build_profile_part":"Build a REGULAR BIM component from a measured cross-section (straight: IfcExtrudedAreaSolid; curved/inclined along a measured axis path: closed mitred sweep as IfcTriangulatedFaceSet; profile of any detail) AND check it against the point cloud. For converting free meshes into real BIM geometry: deck slab, cantilevers, edge caps, girders/webs, surfacing, cornices, handrail, safety kerb, abutment wall etc. args:{name,semantic,profile:{outer:[[u,v],...],holes?:[[[u,v],...]]},origin:[x,y,z],axis:[x,y,z],length_m OR path:[[x,y,z],...] with start_m?/end_m?/path_tolerance_m?:.002,up?:[0,0,1],selection_id?:string,section_selection_ids?:[string],experiment_id?:string,element_id?:string,replaces?:[element_id],profile_name?:string,profile_status?:measured|derived|assumed,ifc?:{class?,predefined_type?,part?,material?},tolerance?:.03,baseline_id?:string,uncertainty?:string}. Profile frame as in section_series: u=unit(up x axis) across, v=axis x u upward, frame origin = origin (station at the component start); straight: extrusion by length_m along axis. Curved or inclined axis (plan curve, gradient, crest): pass path from derive_alignment (the same axis as section_series), optionally start_m/end_m as 3D arc length; the identical profile then follows every tangent with mitres instead of the chord. Derive profile points exactly from measured/overlaid sections; keep chamfers, slopes, haunches and drip noses. element_id replaces an existing free mesh under the same ID; replaces deletes superseded meshes after a successful build. Returns IFC check and fit.",
 "update_reconstruction_plan":"Create/update your own structure plan. args:{overview?:string,items?:[{id:string,label:string,status:unexamined|measuring|modeling|checking|improving|done|blocked,method?:string,next_action?:string,evidence?:[string],element_ids?:[string],uncertainty?:string}]}. Stable IDs update individual tasks; others are kept. No predefined component classes.",
 "tool_help":"Look up the arguments and description of individual tools. args:{names:[string]}. At most 6 names.",
 "read_agent_result":"Read a complete local result. args:{result_id?:string,pointer?:string,offset?:0,limit?:8}. Without an ID: archive list. JSON Pointer e.g. /elements/0 or /result/code; max. 100 list entries or 4000 string characters. Measurements unrounded.",
 "inspect_scene":"Scene memory, point count, bounds and findings so far. args: {}",
 "get_points":"LOCAL numeric point sample with RGB, colour source and global source indices. args:{region?:{min:[x,y,z],max:[x,y,z]},selection_id?:string,limit?:1..10000}. For compact samples; run large computations locally with run_experiment.",
 "set_region":"Region for selection and later analyses. args: {region:{min,max}|null}",
 "request_view":"Camera/section as PNG. args:{position?,target?,up?,projection?:orthographic|perspective,span?:m,region?:{min,max},box?:{origin,axes,min,max},selection_id?:string,section?:{origin,normal,thickness},mode?:scan|ifc|overlay|comparison,element_ids?:[string],label?,image_detail?:low|high}. comparison: scan on the left, scan with the actual IFC edges on the right, identical camera. section returns the exact IFC mid-section; scan within the section band. The default high preserves details. span_m is a compatible alias for span; vectors [x,y,z].",
 "pca":"LOCAL PCA and oriented bounds. args:{region?:{min,max},selection_id?:string,sample_limit?:200000}",
 "estimate_normals":"LOCAL neighbourhood normals and curvature from PCA; returns a normals overlay for orientation. args:{region?:{min,max},k?:16}. Up to 3000 normals, analysis on a regional point sample. Usable for curved or inclined surfaces and your own segmentation.",
 "detect_planes":"LOCAL RANSAC plane analysis (no API/Docker): normals, bounds, RMS and a saved inlier point selection per plane. args:{region?:{min,max},selection_id?:string,sample_limit?:200000,threshold?:.025,iterations?:180,max_planes?:12,min_points?:180,seed?:17}. Cluster separate coplanar components beforehand or cluster the inliers afterwards; plane bounds are hypotheses.",
 "cluster_points":"LOCAL DBSCAN with SciPy (no API/Docker). Groups points geometrically; compact bounds/PCA and selection_id per cluster for further analysis/your own code. args:{region?:{min,max},selection_id?:string,eps?:.08,min_samples?:8,min_cluster_points?:30,sample_limit?:30000}. Adjust eps in metres to the point spacing. Clusters are not semantic classes; you choose region/parameters and interpret the result.",
 "measure":"Exact point data measurement between source point indices, or the angle between two planes. args: {indices:[i,j]} or {plane_ids:[id,id]}",
 "model_plane":"Adopt a planar hypothesis as a parametric component. args: {plane_id:string,thickness?:.18,name?:string,depth_direction?:-1|1}. Thickness is marked as assumed.",
 "find_openings":"Optional analysis of empty wall grid cells. args: {element_id:string,cell?:.08}. Returns uncertain opening hypotheses.",
 "create_opening":"Create an arbitrary IFC opening in an existing solid. args: {element_id,experiment_id,status?:measured|derived|hypothesis,semantic_hint?,uncertainty?}. The experiment provides a closed mesh of vertices and faces.",
 "run_experiment":"Run YOUR OWN Python code. points/colors: at most 200000 real points as a working sample. source_indices: global source indices. For ALL point data use iter_point_blocks(block_size=131072); it yields (points,colors,source_indices) per block in the chosen region. data_info contains the full point count and sample size. With selection_id only the saved cluster/plane points are provided (also via iter_point_blocks). NumPy/SciPy available. Set result as a JSON object; optional overlays=[{kind:points|lines|mesh,vertices,faces?,label?}]. args:{name,code,region?:{min,max},selection_id?:string}. Choose the method freely, fix errors.",
 "read_experiment":"Re-read a saved experiment including source code, result or error, also after a restart. args: {experiment_id:string,include_code?:false}",
 "define_tool":"Save or revise your own reusable Python tool. No fixed analysis sequence. args:{name,description,code,parameter_help?:string,tool_id?:string}. The code receives parameters as a free-form JSON object plus points, colors, data_info, iter_point_blocks. Set result. Revisions stay in the log.",
 "call_custom_tool":"Run a self-defined tool in the isolated experiment sandbox. args:{tool_id,parameters?:{},region?:{min,max},selection_id?:string}. Returns an experiment with measurement evidence for adopting geometry.",
 "list_methods":"Show the cross-project method library and its status. args: {}",
 "list_tool_memory":"Search saved custom tools with versions, execution errors and measurements across all scenes. args:{query?:string,limit?:1..30}. Execution success does not prove geometric quality.",
 "recall_tool":"Load a tool version from persistent memory into this scene. args:{memory_id:string,version?:string}. The response contains the code, the local tool_id as id and the parameter description. Check suitability for this scan before use.",
 "evaluate_method":"Numerically evaluate a successful mesh method and learn it as a version. args: {experiment_id,baseline_experiment_id?,method_id?,name?,scope?,tolerance?:.03}. Pass scope for new methods; test new versions against the checked version. Two different source scans are required for approval.",
 "apply_method":"Apply a library method in isolation to the chosen region. args: {method_id,version?,region?}. Without version the latest checked version is used.",
 "read_custom_tool":"Read your own tool code and parameter description. args:{tool_id:string}.",
 "record_decision":"Save a short public decision with justification and measurement evidence. args:{decision,reason,evidence:[string],confidence:0..1,supersedes?:id}. No internal chain of thought.",
 "annotate_material":"Save a material hypothesis for a component. args:{element_id,label,experiment_id,confidence:0..1,uncertainty:string}. RGB-based only with real source colours; colour alone does not prove a material.",
 "create_element":"Adopt your own planar geometry from a successful experiment. args: {experiment_id:string,element:{name,kind:wall|slab,origin,u,v,normal,width,height,thickness,parameter_status,uncertainty}}. The frame must be orthonormal/right-handed; dimensions must come from the experiment.",
 "create_mesh":"Adopt a free, possibly dense IFC mesh (up to 50,000 vertices/100,000 triangles per mesh; application limit) from an experiment, or revise it under the same ID with element_id. args: {experiment_id,name?,semantic?,geometry_role?:auto|surface|solid,geometry_status?:measured|derived|assumed,anchor_id?,element_id?,vertices?,faces?,parameters?,uncertainty?}. Without vertices/faces taken directly from experiment.result. Hypotheses need anchor_id and a justification.",
 "model_terrain":"Build terrain from the lowest points in a grid. args: {region?,cell?:.25,max_slope?:.8,name?}. If needed, adopt your own method with semantic:terrain.",
 "configure_ifc":"Project structure. args: {asset?:building|bridge|road|railway|facility|site,schema?:IFC4|IFC4X3_ADD2,site_name?,asset_name?,asset_type?,levels?:[{id,name,elevation}],parts?:[{id,name,type,usage?,parent?}],map?}. Infrastructure: asset='bridge',schema='IFC4X3_ADD2'; IFC4X3 is an alias. asset_type optional: only use a valid IFC enum value, not 'bridge'/'BRIDGE'. Bridge parts e.g. DECK, ABUTMENT, PIER. Do not create parts without evidence.",
 "set_ifc_metadata":"Describe an IFC component. args: {element_id,changes:{class?,predefined_type?,type_name?,material?,layers?:[{name,thickness_m}],level?,part?,fills?:'hostId:1',bounds?:[element_id]}}. Material, layers and fills need evidence. null removes an entry.",
 "solidify_mesh":"Convert a measured surface into a checked IFC solid. args: {element_id,opposite_id?,mode?:paired|paired_extend|paired_profile|planar|offset,direction?:[x,y,z],thickness_m?,min_depth_m?,max_depth_m?,cell?,extension_m?,tolerance?,name?,reason?}. Merge a pair from the same component. For one-sided surfaces state direction, thickness and justification. Terrain stays a surface.",
 "probe_thickness":"Search the scan behind a measured surface for spatially supported parallel back faces. args: {element_id,direction?,max_depth_m?:2,bin_m?:.04}. Returns candidates for thickness and material direction.",
 "build_bim":"Automatically process designated opposite faces and documented thicknesses into BIM solids. Returns open components for targeted rework. args: {}",
 "join_elements":"Volumetrically cut two components (subtract) or link a checked joint (contact). args: {element_id,target_id,mode?:subtract|contact,remove?:false}. The target is the continuous component.",
 "check_ifc":"Re-read the IFC working state and check solids, schema and intersection volumes. args: {tolerance?:.002}. Returns defects for rework.",
 "update_element":"Revise parameters or orientation. args: {element_id,changes:{width?,height?,thickness?,depth_direction?:-1|1,name?,origin?,u?,v?,normal?,locked?},evidence?:{experiment_id?}}. Position, dimensions and orientation need a successful experiment. u,v,normal must form an orthonormal right-handed frame.",
 "delete_element":"Delete a component. args: {element_id:string}. Manually locked elements are protected.",
 "remember":"Save a finding, open question and uncertainty. args: {observation?:string,question?:string,uncertainty?:string}",
 "validate":"LOCAL global/regional comparison. region:null checks the whole scene regardless of the active region. Point-to-finite-surface and model-to-point support. args: {region?:{min,max}|null,tolerance?:.03}",
 "inspect_fit":"Check a component locally against scan points. Returns RMS, median, P95, surface support and coordinates of the largest deviations. args:{element_id,region?:{min,max},selection_id?:string,padding?:.25,tolerance?:.03,baseline_id?:string,ifc_geometry?:false}. ifc_geometry:true checks the actual IFC triangles. selection_id restricts to measured component points instead of a mixed AABB. baseline_id keeps region, selection, points and tolerance for before/after comparison. No geometry change.",
 "export_ifc":"Write the current IFC working state as an IFC file. args: {expected_model_revision?,bim_only?:false}. BIM contains solids and terrain.",
 "review_model":"Check the whole model for evidence, identical duplicate geometry, degenerate triangles and a current global validation. Choose and justify acceptance criteria that fit the data and task. args:{assessment:string,unresolved:[string],max_rms_m:number,min_coverage:0..1}. No room, roof or level sequence is prescribed.",
 "finish":"End the investigation. args:{summary:string,status:complete|partial}. complete requires a passed, current review_model check and writes IFC. partial explicitly names open work. Finishing does not confirm invisible components."
}

CATALOG.update(plugins.CONTRACT)

class ToolRegistry:
    def call(self,scene,name,args=None,actor="human"):
        if name not in CATALOG: raise ValueError("Unknown tool: "+name)
        if not isinstance(args or {},dict): raise ValueError("Tool arguments must be an object.")
        args=copy.deepcopy(args or {})
        from .research import hooks
        with hooks.action(scene,name,actor):
            refused=hooks.gate(scene,self,name,args,actor)
            if refused is not None:
                scene.event(name,args,refused,"error",0,actor)
                return refused
            return self._call(scene,name,args,actor)

    def _call(self,scene,name,args,actor):
        start=time.monotonic()
        previous=scene.activity_snapshot()
        message=previous.get("message",name) if actor=="agent" else CATALOG[name].split(". ")[0]
        scene.set_activity(status="working",tool=name,message=message,
                           region=args.get("region",scene.state["region"]),element_id=args.get("element_id"),actor=actor)
        # One atomic tool mutation at a time. Stop/pause endpoints do not take this lock.
        with scene.lock:
            try:
                result=clean(self._execute(scene,name,args,actor))
                analysis_overlays(scene,name,result)
                status="error" if isinstance(result,dict) and result.get("ok") is False else "ok"
                scene.set_activity(status="error" if status=="error" else "done",tool=name,message=message,
                    region=args.get("region",scene.state["region"]),element_id=(result or {}).get("id") if name in ("create_mesh","create_element","model_plane","model_terrain","solidify_mesh") else args.get("element_id"),actor=actor)
                scene.event(name,args,result,status,time.monotonic()-start,actor)
                return result
            except Exception as error:
                scene.set_activity(status="error",tool=name,message=str(error),actor=actor)
                scene.event(name,args,{"error":str(error)},"error",time.monotonic()-start,actor)
                raise

    def _execute(self,s,name,a,actor):
        region=a.get("region",s.state["region"])
        if name in ('crop_points','section_profile','section_series'):
            return getattr(sections,name)(s,**dict(a,region=region))
        if name=='bridge_catalog':
            return bridge_catalog.bridge_catalog(s,**a)
        if name=='derive_alignment':
            result=alignment.derive_alignment(s,**dict(a,region=region))
            alignment.remember_alignment(s,result,'derive_alignment',a.get('selection_id'))
            return result
        if name=='fit_alignment_elements':
            result=alignment_elements.fit_alignment_elements(s,**dict(a,region=region))
            result.pop('_plan',None)
            alignment.remember_alignment(s,result,'fit_alignment_elements',a.get('selection_id'))
            return result
        if name=='section_stack':
            result=section_stack.section_stack(s,**dict(a,region=region))
            if result.get('refined_path'):
                alignment.remember_alignment(s,result,'section_stack',a.get('selection_id'))
            element_axis=result.get('element_axis') or {}
            if element_axis.get('recommended')=='element_axis' and element_axis.get('path'):
                alignment.remember_alignment(s,element_axis,'section_stack_elements',a.get('selection_id'))
            return result
        if name=='analyze_material':
            return materials.analyze_material(s,**a)
        if name=='detect_bearings':
            return bearings.detect_bearings(s,**a)
        if name=='detect_deck_equipment':
            return deck_equipment.detect_deck_equipment(s,**a)
        if name=='build_deck_equipment':
            if not a.get('lane'):raise ValueError('lane: id of a longitudinal object from detect_deck_equipment (e.g. L1).')
            old=self.element(s,a["element_id"],actor) if a.get("element_id") else None
            if old is not None and old["kind"]!="mesh":raise ValueError("element_id must be a mesh component.")
            e=deck_equipment.build_deck_equipment(s,a.get('detection_id'),a['lane'],a.get('name'),a.get('parts'),a.get('start_m'),a.get('end_m'))
            ifc=e.pop('ifc',{})
            e.update(parse_mesh(e['vertices'],e['faces'],'solid'))
            if old is not None:
                keep={k:old[k] for k in ('id','locked','openings') if k in old}
                old.clear();old.update(e);old.update(keep);e=old
            else:
                e.update(id=uuid.uuid4().hex[:10],locked=False,openings=[])
                s.state["elements"].append(e)
            s.invalidate_quality()
            from .ifc_tools import predefined_values
            schema=s.state.get('ifc',{}).get('schema','IFC4')
            if ifc.get('predefined_type') and ifc['predefined_type'] not in predefined_values(schema,ifc.get('class')):
                ifc.pop('predefined_type')
            counts={}
            for part in e['parameters']['parts']:counts[part['rolle']]=counts.get(part['rolle'],0)+1
            result={'element_id':e['id'],'klasse':e['semantic'],'teile':counts,'pfosten':len(e['parameters']['pfosten_stationen_m']),
                    'verankerungen':len(e['parameters']['verankerungen_xyz']),'quality_accepted':False}
            if ifc:result['ifc_metadata']=self.call(s,"set_ifc_metadata",{"element_id":e["id"],"changes":ifc},actor)
            vertices=np.asarray(e['vertices']);fit_region={'min':(vertices.min(0)-.15).tolist(),'max':(vertices.max(0)+.15).tolist()}
            try:
                result["ifc"]=self.call(s,"export_ifc",{},actor)
                result["fit"]=self.call(s,"inspect_fit",{"element_id":e["id"],"region":fit_region,"tolerance":a.get("tolerance",.03),
                                                         "ifc_geometry":True,"selection_id":e['evidence'].get('selection_id')},actor)
                result["ok"]=True
                result["next_action"]=("Check the fit and largest deviations (request_view mode=comparison at posts/anchorages). "
                    "Rail beam/handrail are measured envelope cross-sections; add missing posts only after a visual check.")
            except (ValueError,RuntimeError) as error:
                result.update(ok=False,error=str(error),stage="export_or_comparison",geometry_retained=True)
            return result
        if name=="create_plugin":
            return plugins.create(s, **a)
        if name=="import_plugin":
            return plugins.import_plugin(s, **a)
        if name=="list_plugins":
            return plugins.list_plugins(s, **a)
        if name=="read_plugin":
            return plugins.read(s, **a)
        if name=="set_plugin_enabled":
            return plugins.set_enabled(s, **a)
        if name=="run_plugin":
            return plugins.run(s, **{**a, "region": region})
        if name=="build_and_check_part":
            if a.get("code") and a.get("experiment_id"):raise ValueError("Pass code OR an experiment ID.")
            if a.get("code"):
                exp=self.call(s,"run_experiment",{"name":a["name"],"code":a["code"],"region":region,"timeout_s":a.get("timeout_s",20),**({"selection_id":a["selection_id"]} if a.get("selection_id") else {})},actor)
                if not exp.get("ok"):return {"ok":False,"experiment":exp,"stage":"measurement"}
                eid=exp["id"]
            else:eid=a.get("experiment_id")
            if not eid:raise ValueError("Pass your own geometry code or a successful experiment.")
            source_experiment=self.experiment(s,eid)
            fit_selection=a.get('selection_id') or source_experiment.get('data_info',{}).get('selection_id')
            fit_region=region if region is not None else source_experiment.get('region')
            mesh={"experiment_id":eid,"name":a["name"],"semantic":a["semantic"],
                  "geometry_role":"surface" if a["semantic"]=="terrain" else "solid",
                  "geometry_status":"derived","uncertainty":a.get("uncertainty","")}
            if a.get("element_id"):mesh["element_id"]=a["element_id"]
            element=self.call(s,"create_mesh",mesh,actor)
            result={"element_id":element["id"],"experiment_id":eid,"measurement_selection_id":fit_selection,"quality_accepted":False}
            try:
                result["ifc"]=self.call(s,"export_ifc",{},actor)
                result["fit"]=self.call(s,"inspect_fit",{"element_id":element["id"],"region":fit_region,
                    "tolerance":a.get("tolerance",.03),"baseline_id":a.get("baseline_id"),"ifc_geometry":True,
                    "selection_id":fit_selection},actor)
                result["ok"]=True
                result["next_action"]="Assess the fit and deviation locations; improve the same element_id if needed. ok means execution success, not sufficient reconstruction quality."
            except (ValueError,RuntimeError) as error:
                result.update(ok=False,error=str(error),stage="export_or_comparison",geometry_retained=True)
            return result
        if name=="build_profile_part":
            old=self.element(s,a["element_id"],actor) if a.get("element_id") else None
            if old is not None and old["kind"]!="mesh":
                raise ValueError("element_id must be a mesh component; revise a parametric wall/slab with update_element.")
            for key in ("name","semantic","profile")+(() if a.get("path") is not None else ("origin","axis","length_m")):
                if key not in a:raise ValueError(key+" is missing (straight: origin/axis/length_m; curved: path).")
            if a.get("experiment_id"):self.experiment(s,a["experiment_id"])
            replaced=[self.element(s,rid,actor) for rid in a.get("replaces") or [] if not old or rid!=old["id"]]
            e=profile_parts.build_profile_element(s,a,copy.deepcopy(old) if old else None)
            e.setdefault("id",uuid.uuid4().hex[:10]);e.setdefault("locked",False);e.setdefault("openings",[])
            body=profile_parts.check_profile_element(s,e)
            if old is not None:old.clear();old.update(e);e=old
            else:s.state["elements"].append(e)
            for item in replaced:
                if item in s.state["elements"]:s.state["elements"].remove(item)
            s.invalidate_quality()
            result={"element_id":e["id"],"representation":body.get("representation"),"net_volume_m3":body.get("net_volume_m3"),
                    "parameters":e["parameters"],"replaced_ids":[item["id"] for item in replaced],"quality_accepted":False}
            if a.get("ifc"):
                result["ifc_metadata"]=self.call(s,"set_ifc_metadata",{"element_id":e["id"],"changes":a["ifc"]},actor)
            component_axis=e["parameters"].get("path") or [e["parameters"]["origin"],
                (np.asarray(e["parameters"]["origin"])+np.asarray(e["parameters"]["axis"])*e["parameters"]["length_m"]).tolist()]
            follow=alignment.follow_check(s.state,component_axis)
            if follow:result["alignment_check"]=follow
            fit_selection=a.get("selection_id")
            try:
                result["ifc"]=self.call(s,"export_ifc",{},actor)
                result["fit"]=self.call(s,"inspect_fit",{"element_id":e["id"],"region":None if fit_selection else region,
                    "tolerance":a.get("tolerance",.03),"baseline_id":a.get("baseline_id"),"ifc_geometry":True,
                    "selection_id":fit_selection},actor)
                result["ok"]=True
                result["next_action"]=(((follow or {}).get("warning","")+" ") if follow and not follow["follows_measured_alignment"] else "")+("Check the fit, the largest deviations per station (section_stack with element_id) and a comparison section (request_view mode=comparison with section). "
                    "Correct profile points if needed and rebuild the same element_id. Adapt adjoining components to this profile.")
            except (ValueError,RuntimeError) as error:
                result.update(ok=False,error=str(error),stage="export_or_comparison",geometry_retained=True)
            return result
        if name=="update_reconstruction_plan":
            plan=copy.deepcopy(s.state.get("reconstruction_plan",{"overview":"","items":[]}))
            if "overview" in a:
                if not isinstance(a["overview"],str) or len(a["overview"])>2000:raise ValueError("Overview: at most 2000 characters.")
                plan["overview"]=a["overview"]
            items=a.get("items",[])
            if not isinstance(items,list) or len(items)>100:raise ValueError("At most 100 tasks per update.")
            for item in items:
                if not isinstance(item,dict):raise ValueError("A plan task must be an object.")
                if not set(item)<=set("id label status method next_action evidence element_ids uncertainty".split()):raise ValueError("Unknown plan field.")
                for field in ("id","label","status"):
                    if not isinstance(item.get(field),str) or not item[field].strip():raise ValueError("id, label and status are required.")
                if item["status"] not in {"unexamined","measuring","modeling","checking","improving","done","blocked"}:raise ValueError("Invalid task status.")
                for field in ("method","next_action","uncertainty"):
                    if field in item and (not isinstance(item[field],str) or len(item[field])>1000):raise ValueError("Plan text: at most 1000 characters.")
                for field in ("evidence","element_ids"):
                    if field in item and (not isinstance(item[field],list) or not all(isinstance(v,str) for v in item[field])):raise ValueError("Evidence/element IDs must be a list of strings.")
                if any(eid not in {e["id"] for e in s.state["elements"]} for eid in item.get("element_ids",[])):raise ValueError("Linked element is missing.")
                previous=next((p for p in plan["items"] if p["id"]==item["id"]),None)
                if previous is None:plan["items"].append(copy.deepcopy(item))
                else:previous.update(copy.deepcopy(item))
            s.state["reconstruction_plan"]=plan
            return {"saved":True,"tasks":len(plan["items"]),"updated":[i["id"] for i in items]}
        if name=="tool_help":
            names=a.get("names",[])
            if not isinstance(names,list) or not 1<=len(names)<=6 or any(n not in CATALOG for n in names):
                raise ValueError("Pass 1 to 6 valid tool names.")
            return {n:CATALOG[n] for n in names}
        if name=="read_agent_result":
            return read_result(s,a)
        if name=="inspect_scene":
            state=s.public();state.pop("overlays",None)
            if actor=="agent":
                state["fit_reports"]=[{k:v for k,v in report.items() if k!="worst_points"}
                                      for report in state["fit_reports"][-8:]]
            if actor=="agent":
                for e in state["elements"]:
                    if e["kind"]=="mesh":
                        e["mesh_size"]=[len(e.pop("vertices")),len(e.pop("faces"))]
            if state["quality"]: state["quality"]={k:v for k,v in state["quality"].items() if k not in ("sample_ids","distances_m")}
            for experiment in state["experiments"]:
                experiment.pop("code",None)
                result=experiment.get("result")
                if isinstance(result,dict):
                    result.pop("overlays",None)
                    if actor=="agent" and isinstance(result.get("vertices"),list) and isinstance(result.get("faces"),list):
                        result["mesh_size"]=[len(result.pop("vertices")),len(result.pop("faces"))]
            for tool in state["custom_tools"]:tool.pop("code",None)
            return state
        if name=="get_points":
            limit=int(a.get("limit",3000))
            if not 1<=limit<=10000: raise ValueError("Sample: 1 to 10,000 points.")
            p,c,ids,total,sampled=segmentation.sample_selection(s,region,limit,a.get("selection_id"))
            return {"points":p,"colors":c,"color_source":s.public()["color_source"],"source_indices":ids,"total":total,"unit":"m","source_hash":s.state["source_hash"],"sampled":sampled}
        if name=="set_region":
            if a.get("region"):
                low,high=g.vector(a["region"]["min"]),g.vector(a["region"]["max"])
                if np.any(low>=high):raise ValueError("Invalid region.")
            s.state["region"]=a.get("region");return {"region":s.state["region"]}
        if name=="request_view":
            if 'span_m' in a:
                if 'span' in a and a['span']!=a['span_m']:raise ValueError('span and span_m contradict each other; pass only span.')
                a['span']=a.pop('span_m')
            unknown=set(a)-{'position','target','up','projection','span','region','section','width','height','label','image_detail','mode','element_ids','box','selection_id'}
            if unknown:raise ValueError('Unknown request_view arguments: '+', '.join(sorted(unknown))+'. tool_help returns the contract.')
            detail=a.pop("image_detail","high")
            if detail not in ("low","high"):raise ValueError("Choose image detail low or high.")
            a.setdefault("region",region)
            view=render_view(s,**a)
            view["model_image_detail"]=detail
            return view
        if name=="cluster_points":
            return segmentation.cluster_points(s,**dict(a,region=region))
        if name=="pca":
            p,_,_,total,sampled=segmentation.sample_selection(s,region,a.get("sample_limit",200000),a.get("selection_id"));r=g.pca(p)
            r["sampling"]={"analyzed":len(p),"region_total":total,"sampled":sampled};return r
        if name=="estimate_normals":
            p,_,_,total=s.sample(region);r=g.normals(p,int(a.get("k",16)),limit=3000)
            r["sampling"]={"analyzed":len(p),"region_total":total,"sampled":len(p)<total}
            s.state["overlays"]=[{"kind":"lines","label":"Normals","vertices":np.stack([r["points"],np.asarray(r["points"])+np.asarray(r["normals"])*.12],axis=1).reshape(-1,3).tolist()}]
            return r
        if name=="detect_planes":
            params={k:v for k,v in a.items() if k not in {"region","selection_id"}}
            sample_limit=params.pop("sample_limit",200000)
            p,_,ids,total,sampled=segmentation.sample_selection(s,region,sample_limit,a.get("selection_id"))
            if len(p)<3:raise ValueError("Plane analysis requires at least three points.")
            planes=g.detect_planes(p,**params)
            # Never silently invalidate references held by existing model elements.
            offset=len(s.state["planes"])
            for i,plane in enumerate(planes):
                plane["id"]=f"plane-{offset+i+1}"
                plane["sampling"]={"analyzed":len(p),"region_total":total,"sampled":sampled,"region":region}
                inliers=np.abs((p-np.asarray(plane["origin"]))@np.asarray(plane["normal"]))<plane["threshold_m"]
                plane["selection_id"]=segmentation.save_selection(s,ids[inliers],sampled)
            s.state["planes"].extend(planes);return {"planes":planes}
        if name=="measure":
            if "indices" in a:
                ids=np.asarray(a["indices"],int)
                if ids.shape!=(2,) or ids.min()<0 or ids.max()>=len(s.points): raise ValueError("Two valid source point indices are required.")
                p=s.points[ids];delta=p[1]-p[0]
                return {"indices":ids,"coordinates":p,"distance_m":np.linalg.norm(delta),"delta_m":delta,"source_hash":s.state["source_hash"]}
            planes=[self.plane(s,i) for i in a["plane_ids"]]
            if len(planes)!=2: raise ValueError("Two planes are required.")
            return {"angle_degrees":float(np.degrees(np.arccos(np.clip(abs(np.dot(planes[0]["normal"],planes[1]["normal"])),0,1)))),"plane_ids":a["plane_ids"]}
        if name=="model_plane":
            p=self.plane(s,a["plane_id"])
            if any(e.get("evidence",{}).get("plane_id")==p["id"] for e in s.state["elements"]): raise ValueError("Plane is already modelled.")
            e={k:copy.deepcopy(p[k]) for k in ("origin","u","v","normal","width","height")}
            e.update(id=uuid.uuid4().hex[:10],kind="wall" if p["kind"]=="wall" else "slab",
                name=a.get("name",("Wall" if p["kind"]=="wall" else "Surface")+f" {len(s.state['elements'])+1:02}"),
                thickness=float(a.get("thickness",.18)),depth_direction=a.get("depth_direction",-1),openings=[],locked=False,
                evidence={"plane_id":p["id"],"support":p["support"],"source_hash":s.state["source_hash"],"method":"RANSAC + SVD","sampling":p.get("sampling")},
                parameter_status={"origin":"measured","width":"measured","height":"measured","thickness":"assumed"},
                uncertainty="Thickness and material build-up not measured; cannot be determined from a one-sided surface.")
            self.check_element(e);s.state["elements"].append(e);s.invalidate_quality();return e
        if name=="find_openings":
            e=self.element(s,a["element_id"],actor)
            if any("vertices" in o for o in e.get("openings",[])):
                raise ValueError("Existing free openings are not replaced by the grid search.")
            if any(other.get("ifc",{}).get("fills","").startswith(e["id"]+":") for other in s.state["elements"]):
                raise ValueError("Release the existing fill assignments before a new opening search.")
            p,_,_,total=s.sample(region)
            e["openings"]=g.find_openings(p,e,float(a.get("cell",.08)));s.invalidate_quality()
            return {"element_id":e["id"],"openings":e["openings"],"sampling":{"analyzed":len(p),"region_total":total,"sampled":len(p)<total}}
        if name=="create_opening":
            return add_opening(s,self.element(s,a["element_id"],actor),self.experiment(s,a["experiment_id"]),a)
        if name=="run_experiment":
            code=a["code"]
            if not isinstance(code,str) or not 1<=len(code.encode())<=64000:
                raise ValueError("Program: at most 64 KB.")
            tool={"name":str(a.get("name","Custom method"))[:120],
                  "description":"Free experiment. Check its scope of validity before reuse.",
                  "parameter_help":"","code":code,
                  "memory_id":hashlib.sha256(code.encode()).hexdigest()[:12]}
            extra={"selection_id":a["selection_id"]} if a.get("selection_id") else {}
            return tool_memory.run_tool(s,tool,region,int(a.get("timeout_s",20)),a.get("parameters",{}),**extra)
        if name=="list_methods":
            return list_methods(s)
        if name=="list_tool_memory":
            return tool_memory.list_tool_memory(s,a.get("query",""),a.get("limit",12))
        if name=="recall_tool":
            return tool_memory.recall_tool(s,a["memory_id"],a.get("version"))
        if name=="evaluate_method":
            candidate=self.experiment(s,a["experiment_id"])
            baseline=self.experiment(s,a["baseline_experiment_id"]) if a.get("baseline_experiment_id") else None
            return evaluate_method(s,candidate,baseline,a)
        if name=="apply_method":
            return apply_method(s,a,region)
        if name=="read_experiment":
            experiment=next((e for e in s.state["experiments"] if e["id"]==a["experiment_id"]),None)
            if experiment is None: raise ValueError("Experiment not found.")
            return {k:v for k,v in experiment.items() if k not in {"code","image_id","limits"} or a.get("include_code",False)}
        if name=="define_tool":
            code=a["code"]
            if not isinstance(code,str) or not 1<=len(code.encode())<=64000:raise ValueError("Tool code: 1 to 64,000 bytes.")
            tool=next((t for t in s.state["custom_tools"] if t["id"]==a.get("tool_id")),None)
            if a.get("tool_id") and tool is None:raise ValueError("Custom tool not found.")
            is_new=tool is None
            if is_new:
                if len(s.state["custom_tools"])>=40:raise ValueError("At most 40 custom tools per scene.")
                tool={"id":uuid.uuid4().hex[:10],"revision":0}
            updated={**tool,"name":str(a["name"])[:120],"description":str(a["description"])[:2000],
                     "code":code,"parameter_help":str(a.get("parameter_help",""))[:2000],
                     "revision":tool["revision"]+1}
            manifest=plugins.create(s,name=updated["name"],description=updated["description"] or "Custom tool",
                                    code=code,input_help=updated["parameter_help"] or "parameters: JSON object",
                                    plugin_id=tool.get("plugin",{}).get("id"))
            updated["plugin"]={"id":manifest["id"],"version":manifest["version"]}
            updated.update(tool_memory.remember_tool(s,updated))
            tool.update(updated)
            if is_new:s.state["custom_tools"].append(tool)
            return tool
        if name in ("call_custom_tool","read_custom_tool"):
            tool=next((t for t in s.state["custom_tools"] if t["id"]==a["tool_id"]),None)
            if tool is None:raise ValueError("Custom tool not found.")
            if name=="read_custom_tool":return tool
            extra={"selection_id":a["selection_id"]} if a.get("selection_id") else {}
            result=tool_memory.run_tool(s,tool,region,int(a.get("timeout_s",20)),a.get("parameters",{}),**extra)
            result["custom_tool"]={"id":tool["id"],"revision":tool["revision"]}
            return result
        if name=="record_decision":
            confidence=float(a["confidence"])
            if not np.isfinite(confidence) or not 0<=confidence<=1:raise ValueError("Confidence: 0 to 1.")
            if not isinstance(a["evidence"],list) or not all(isinstance(v,str) for v in a["evidence"]):raise ValueError("Pass evidence as a list of strings.")
            if a.get("supersedes") and not any(d["id"]==a["supersedes"] for d in s.state["decisions"]):raise ValueError("Previous decision not found.")
            decision={"id":uuid.uuid4().hex[:10],"decision":str(a["decision"])[:2000],"reason":str(a["reason"])[:4000],
                      "evidence":a["evidence"],"confidence":confidence,"supersedes":a.get("supersedes"),"time":time.time()}
            s.state["decisions"].append(decision);return decision
        if name=="annotate_material":
            e=self.element(s,a["element_id"],actor);exp=self.experiment(s,a["experiment_id"])
            if s.public()["color_source"]!="source_rgb":raise ValueError("Real source colours are not evidenced. Re-import with RGB for material detection.")
            confidence=float(a["confidence"])
            if not np.isfinite(confidence) or not 0<=confidence<=1:raise ValueError("Confidence: 0 to 1.")
            e["material"]={"label":str(a["label"])[:160],"status":"hypothesis","confidence":confidence,
                "experiment_id":exp["id"],"uncertainty":str(a["uncertainty"])[:2000],"basis":"source_rgb"}
            s.state["review"]=None;s.state["completion"]=None;return e["material"]
        if name in ("create_element","create_mesh"):
            exp=self.experiment(s,a["experiment_id"])
            if name=="create_mesh":
                old=self.element(s,a["element_id"],actor) if a.get("element_id") else None
                if old is not None and old["kind"]!="mesh":
                    raise ValueError("Only an existing mesh can be revised as a mesh.")
                e=copy.deepcopy(old) if old is not None else {}
                result=exp.get("result")
                if not isinstance(result,dict):result={}
                e.update(parse_mesh(a.get("vertices",result.get("vertices")),a.get("faces",result.get("faces")),
                                    a.get("geometry_role",e.get("geometry_role","auto"))))
                status=a.get("geometry_status",e.get("parameter_status",{}).get("geometry","measured"))
                anchor=a.get("anchor_id",e.get("evidence",{}).get("anchor_id"))
                uncertainty=str(a.get("uncertainty",e.get("uncertainty",""))).strip()
                if status not in ("measured","derived","assumed"):
                    raise ValueError("Geometry status must be measured, derived or assumed.")
                if anchor and not any(v["id"]==anchor and v["id"]!=e.get("id") and
                                      v.get("parameter_status",{}).get("geometry")!="assumed" for v in s.state["elements"]):
                    raise ValueError("The anchor must be a different component supported by measurement.")
                if status=="assumed" and not (anchor and uncertainty):
                    raise ValueError("Assumed geometry needs an anchor and a justification.")
                e.update(kind="mesh",name=str(a.get("name",e.get("name","Free mesh")))[:120],
                         semantic=str(a.get("semantic",e.get("semantic","other")))[:120],
                         parameters=a.get("parameters",e.get("parameters",{})),uncertainty=uncertainty[:2000],
                         parameter_status={"geometry":status,"semantic":"assumed"})
                e["evidence"]={"experiment_id":exp["id"],"source_hash":s.state["source_hash"],"region":exp.get("region"),
                               "selection_id":exp.get('data_info',{}).get('selection_id')}
                if exp.get("plugin"):e["evidence"]["plugin"]=copy.deepcopy(exp["plugin"])
                if anchor:e["evidence"]["anchor_id"]=anchor
                if old is not None:
                    if (e.get("cuts") or any(old["id"] in v.get("cuts",[]) for v in s.state["elements"])) and e["geometry_role"]!="solid":
                        raise ValueError("A joined mesh must be revised as solid.")
                    old.clear();old.update(e);s.invalidate_quality()
                    return old
            else:
                e=copy.deepcopy(a["element"]);e["openings"]=[]
                self.check_element(e)
                e.setdefault("parameter_status",{"geometry":"measured","thickness":"assumed"})
                e["evidence"]={"experiment_id":exp["id"],"source_hash":s.state["source_hash"],"region":exp.get("region")}
                if exp.get("plugin"):e["evidence"]["plugin"]=copy.deepcopy(exp["plugin"])
            e.update(id=uuid.uuid4().hex[:10],locked=False)
            s.state["elements"].append(e);s.invalidate_quality();return e
        if name=="model_terrain":
            return add_terrain(s,a,region)
        if name=="solidify_mesh":
            element=self.element(s,a["element_id"],actor)
            other=self.element(s,a["opposite_id"],actor) if a.get("opposite_id") else None
            return solidify(s,element,other,a)
        if name=="build_bim":
            return build_available_solids(s,actor)
        if name=="probe_thickness":
            return probe_thickness(s,self.element(s,a["element_id"],"human"),a)
        if name=="configure_ifc":
            return configure_model(s,a)
        if name=='ifc_capabilities':
            return ifc_capabilities(s,**a)
        if name=="set_ifc_metadata":
            e=self.element(s,a["element_id"],actor)
            return set_metadata(s,e,a["changes"])
        if name=="join_elements":
            e=self.element(s,a["element_id"],actor)
            target=self.element(s,a["target_id"],"human")
            return change_join(s,e,target,a.get("remove",False),a.get("mode","subtract"))
        if name=="check_ifc":
            tolerance=float(a.get("tolerance",.002))
            if not .0001<=tolerance<=.02:raise ValueError("IFC check tolerance: 0.1 to 20 mm.")
            _,report=inspect_ifc(s.state,check=True,tolerance=tolerance)
            s.state["coordination"]=report
            return report
        if name=="update_element":
            e=self.element(s,a["element_id"],actor);changes=a["changes"]
            allowed={"width","height","thickness","depth_direction","name","origin","u","v","normal","locked"}
            if not set(changes)<=allowed: raise ValueError("Unsupported parameter change.")
            if e["kind"]=="mesh" and set(changes)-{"name","locked"}:raise ValueError("Revise mesh geometry with create_mesh.")
            if actor!="human" and "locked" in changes: raise ValueError("Only users may change locks.")
            if actor!="human" and set(changes)&{"width","height","origin","u","v","normal"}:
                self.experiment(s,a.get("evidence",{}).get("experiment_id"))
            revised=copy.deepcopy(e);revised.update(changes)
            if revised["kind"]!="mesh": self.check_element(revised)
            if "thickness" in changes and e.get("ifc",{}).get("layers"):
                raise ValueError("Release the existing material layers before changing the thickness.")
            if actor=="human":
                revised["locked"]=changes.get("locked",True)
                for key in changes:
                    if key!="locked": revised.setdefault("parameter_status",{})[key]="manual"
            else:
                revised.setdefault("evidence",{})["revision"]=a.get("evidence",{})
            e.clear();e.update(revised);s.invalidate_quality();return e
        if name=="delete_element":
            e=self.element(s,a["element_id"],actor)
            if any(v is not e and (e["id"] in v.get("cuts",[]) or e["id"] in v.get("contacts",[]) or e["id"] in v.get("ifc",{}).get("bounds",[]) or
                   v.get("ifc",{}).get("fills","").startswith(e["id"]+":") or v.get("evidence",{}).get("anchor_id")==e["id"])
                   for v in s.state["elements"]):
                raise ValueError("First release cuts, space boundaries, fill assignments or derived geometries.")
            s.state["elements"].remove(e);s.invalidate_quality();return {"deleted":e["id"]}
        if name=="remember":
            for key,dest in [("observation","observations"),("question","questions"),("uncertainty","uncertainties")]:
                if a.get(key): s.state[dest].append({"text":str(a[key])[:4000],"time":time.time(),"actor":actor})
            return {"saved":True}
        if name=="validate":
            p,_,ids,total=s.sample(region,80000)
            if not len(p):raise ValueError("The check region contains no points.")
            elements=s.state["elements"]
            evaluated_ids={e["id"] for e in elements if e.get("cuts") or any("vertices" in o for o in e.get("openings",[]))}
            if evaluated_ids:
                _,evaluated=inspect_ifc(s.state,meshes=True)
                elements=[{**e,**evaluated["elements"][e["id"]],"kind":"mesh"} if e["id"] in evaluated_ids and
                          e["id"] in evaluated["elements"] else e for e in elements]
            quality=g.validate(p,elements,float(a.get("tolerance",.03)))
            quality["sample_ids"]=ids[np.asarray(quality["sample_ids"],int)].tolist()
            quality["source_point_count"]=len(s.points);quality["region_point_count"]=total
            quality["sampled"]=len(p)<total;s.state["quality"]=quality
            quality["region"]=region;quality["model_signature"]=model_signature(s.state["elements"])
            s.state["review"]=None;s.state["completion"]=None
            return {k:v for k,v in quality.items() if k not in ("sample_ids","distances_m")}
        if name=="inspect_fit":
            return inspect_fit(s,**a)
        if name=="export_ifc":
            if not s.state["elements"]: raise ValueError("No model to export.")
            if a.get("expected_model_revision",s.state["model_revision"])!=s.state["model_revision"]:
                raise ValueError("The working state has just changed. Restart the export after refreshing.")
            bim=bool(a.get("bim_only"))
            if bim and not bim_state(s.state)["elements"]:
                raise ValueError("The BIM export lacks checked solids or terrain.")
            filename="bim.ifc" if bim else "reconstruction.ifc"
            r=export_ifc(s,s.folder/filename,bim_only=bim)
            revision=s.state["model_revision"]
            s.state["exported_bim_revision" if bim else "exported_ifc_revision"]=revision
            r["url"]=f"/api/scenes/{s.state['id']}/artifacts/{filename}?revision={revision}"
            r["model_revision"]=revision
            return r
        if name=="review_model":return review_model(s,**a)
        if name=="finish":
            status=a.get("status","partial")
            if status not in ("complete","partial"):raise ValueError("Completion status complete or partial is required.")
            review=s.state["review"]
            if status=="complete" and (not review or not review["accepted"] or review["model_signature"]!=model_signature(s.state["elements"])):
                raise ValueError("First review the whole model and fix open defects, or finish with status partial.")
            bim=s.state["agent"].get("bim",False) or bool(a.get("bim"))
            if status=="complete" and bim and open_structural_surfaces(s.state):
                raise ValueError("For BIM completion, convert open measured component surfaces into solids.")
            result={"finished":True,"status":status,"summary":str(a["summary"])[:4000]}
            if not result["summary"].strip():raise ValueError("Completion summary is missing.")
            if s.state["elements"]:result["ifc"]=self._execute(s,"export_ifc",{},actor)
            if bim and bim_state(s.state)["elements"]:
                result["bim"]=self._execute(s,"export_ifc",{"bim_only":True},actor)
            s.state["completion"]=result;return result
        raise ValueError("Not implemented.")

    @staticmethod
    def plane(s,pid):
        return next((p for p in s.state["planes"] if p["id"]==pid),None) or (_ for _ in ()).throw(ValueError("Plane not found."))

    @staticmethod
    def element(s,eid,actor):
        e=next((e for e in s.state["elements"] if e["id"]==eid),None)
        if e is None: raise ValueError("Component not found.")
        if actor!="human" and e.get("locked"): raise ValueError("Component is locked by a manual edit.")
        return e

    @staticmethod
    def experiment(s,eid):
        exp=next((e for e in s.state["experiments"] if e["id"]==eid and e.get("ok")),None)
        if exp is None: raise ValueError("A successful experiment is required as measurement evidence.")
        return exp

    @staticmethod
    def check_element(e):
        if e["kind"] not in ("wall","slab"): raise ValueError("Planar component type wall or slab is required.")
        g.vector(e["origin"])
        frame=np.array([g.vector(e[k]) for k in ("u","v","normal")])
        if not np.allclose(frame@frame.T,np.eye(3),atol=.001) or np.linalg.det(frame)<.999:
            raise ValueError("The component frame must be orthonormal and right-handed (u x v = normal).")
        for key in ("width","height","thickness"):
            value=float(e[key])
            if not np.isfinite(value) or not .001<=value<=10000: raise ValueError("Invalid value for "+key)
        if e.get("depth_direction",-1) not in (-1,1):raise ValueError("Material side must be -1 or 1.")
