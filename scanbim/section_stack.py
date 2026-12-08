"""Native tool section_stack: host wrapper around stack_core plus the editable plugin of the same code.

The algorithm lives in stack_core.py, which is also registered as the laboratory plugin
"section_stack". The native tool runs the trusted host version (never model-written code);
the language model refines the method by reading the plugin, saving a new version with
create_plugin(plugin_id="section_stack") and running it with run_plugin in Docker.
This wrapper adds what the laboratory image cannot: element_id resolution, shapely validation
of outline candidates, the stack image for the model and plugin provenance.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw

from . import plugins
from . import stack_core as core
from .profile_parts import profile_polygon
from .segmentation import load_selection

PLUGIN_ID = 'section_stack'
COLORS = [(31, 119, 180), (44, 160, 44), (255, 127, 14), (148, 103, 189), (140, 86, 75),
          (227, 119, 194), (23, 190, 207), (188, 189, 34)]


def ensure_plugin(scene):
    """Register the shipped stack_core source as a plugin version (idempotent).

    Never activates anything: the agent decides whether to enable, revise or ignore it. A version
    or activation the agent already chose for this scene is kept.
    """
    code = Path(core.__file__).read_text(encoding='utf-8')
    prior = scene.state.get('plugins', {}).get(PLUGIN_ID)
    manifest = plugins.create(
        scene, plugin_id=PLUGIN_ID, kind='analysis', code=code,
        name='Section stack: profile, edge lines and axis from many sections',
        description='Overlay many thin cross-sections along a (curved) axis; consensus profile, '
                    'track and connect the same breakpoints/edges in every section, correct the axis from all '
                    'feature lines, score a candidate profile per section. Same code as the '
                    'native tool section_stack; can be refined as a new version (e.g. own features, '
                    'thresholds, group separation, curve models).',
        input_help='parameters: {path:[[x,y,z],...] (required), up?, start_m?, end_m?, slice_step?, slice_thickness?, '
                   'cell_m?:0.02, consensus?:0.5, u_range?:[min,max], v_range?:[min,max], profile?:{outer,holes?}, '
                   'refine_axis?:true, max_iterations?:5, min_knot_spacing_m?:10, simplify_m?:0.01, min_slice_points?:30}. '
                   'Run without selection_id so that iter_point_blocks reads the full source density; without '
                   'u_range/v_range the corridor follows the points of the region.',
        output_help='result: groups (consensus profiles, breakpoints, outline_candidate_uv), feature_lines (world_line_xyz), '
                    'refined_path, deviating_station_ranges, warnings, slices, profile_check?, overlays.')
    binding = dict(prior) if prior else {'version': manifest['version'], 'enabled': False}
    scene.state['plugins'][PLUGIN_ID] = binding
    return {'id': PLUGIN_ID, 'shipped_version': manifest['version'], 'scene_version': binding['version'],
            'enabled': binding['enabled'],
            'how_to_refine': 'read_plugin(plugin_id=section_stack) -> create_plugin(plugin_id=section_stack, code=...) '
                             '-> set_plugin_enabled(enabled=true) -> run_plugin(parameters={path,...}) without selection_id'}


def _blocks(scene, low=None, high=None):
    points = scene.points
    meta = getattr(scene, 'cloud_metadata', None)
    chunks = meta['chunks'] if meta else [{'start': i, 'count': min(262144, len(points) - i)}
                                         for i in range(0, len(points), 262144)]
    for chunk in chunks:
        if low is not None and 'min' in chunk and (np.any(np.asarray(chunk['max']) < low) or np.any(np.asarray(chunk['min']) > high)):
            continue
        start = chunk['start']
        yield np.asarray(points[start:start + chunk['count']], dtype=float), None, None


def section_stack(scene, path=None, element_id=None, selection_id=None, region=None, start_m=None, end_m=None,
                  slice_step=None, slice_thickness=None, cell_m=.02, u_range=None, v_range=None, consensus=.5,
                  profile=None, up=None, simplify_m=.01, min_slice_points=30, refine_axis=True,
                  min_knot_spacing_m=10., max_iterations=5):
    element = None
    if element_id:
        element = next((e for e in scene.state['elements'] if e['id'] == element_id), None)
        solid = ((element or {}).get('solidification') or {}).get('profile')
        if not solid:
            raise ValueError('element_id: only profile elements from build_profile_part (sweep or extrusion).')
        if path is not None:
            raise ValueError('Provide either path OR element_id (uses the axis and profile of the element).')
        if solid.get('path'):
            path = solid['path']
            up = element['parameters'].get('up') if up is None else up
        else:
            origin, direction = np.asarray(solid['origin']), np.asarray(solid['direction'])
            path = [origin.tolist(), (origin + direction * solid['depth_m']).tolist()]
            up = np.cross(direction, solid['x_axis']).tolist() if up is None else up
        profile = {'outer': solid['outer'], 'holes': solid.get('holes') or []} if profile is None else profile
        refine_axis = False  # evaluate the built element in its own frame
    if path is None:
        raise ValueError('Provide path (measured axis, e.g. derive_alignment) or element_id.')
    if profile is not None:
        profile_polygon(profile)  # validated with shapely before use
    axis_path, station, frames = core.axis(path, up)
    cfg = core.settings(float(station[-1]), start_m, end_m)
    ranges = core.check_ranges(u_range, v_range)
    if len(ranges) < 2:
        if selection_id:
            ids, _ = load_selection(scene, selection_id)
            sample = np.asarray(scene.points[ids[np.linspace(0, len(ids) - 1, min(len(ids), 60000), dtype=int)]], float)
        elif region:
            sample = scene.sample(region, limit=60000)[0]
        elif profile is not None:
            b = profile_polygon(profile).bounds
            sample = None
            ranges.setdefault('u', [b[0] - .5, b[2] + .5])
            ranges.setdefault('v', [b[1] - .5, b[3] + .5])
        else:
            raise ValueError('Provide a corridor: selection_id or region of the element points, or u_range and v_range.')
        if sample is not None:
            for key, value in core.ranges_from_points(sample, axis_path, station, frames, cfg['start'], cfg['end']).items():
                ranges.setdefault(key, value)
    low = high = None
    if region:
        low, high = np.asarray(region['min'], float), np.asarray(region['max'], float)
    options = {'start_m': start_m, 'end_m': end_m, 'slice_step': slice_step, 'slice_thickness': slice_thickness,
               'cell_m': cell_m, 'consensus': consensus, 'min_knot_spacing_m': min_knot_spacing_m, 'simplify_m': simplify_m}
    blocks = _blocks(scene, low, high)
    if region:
        blocks = ((b[np.all((b >= low) & (b <= high), axis=1)], c, i) for b, c, i in blocks)
    result = core.stack(blocks, axis_path, ranges, up=up, refine_axis=refine_axis, max_iterations=max_iterations,
                        min_slice_points=min_slice_points, profile=profile, **options)
    analysis = result.pop('_analysis')
    score = result.pop('_score', None)
    if refine_axis and result.get('refined_path') and score is not None:
        element_axis = _element_axis(result, score, cfg)
        if element_axis:
            result['element_axis'] = element_axis
    result['source']['full_density_corridor'] = True
    for group in result['groups']:
        outline = group.get('outline_candidate_uv')
        if outline and not shapely.Polygon(outline).is_valid:
            group['outline_candidate_uv'] = None
            group['outline_note'] = ('Outline invalid after simplification; use top_breakpoints_uv/bottom_breakpoints_uv '
                                     'or reduce simplify_m.')
        elif outline:
            group['outline_note'] = ('Top/bottom outline per u column over all sections (median). Hidden interfaces '
                                     'to neighbouring elements and undercuts are not included; split into elements.')
    if element is not None:
        result['element_id'] = element_id
    result['plugin'] = ensure_plugin(scene)
    result['image'] = _render(scene, analysis, result, profile,
                              f"Section stack {cfg['start']:.1f}-{cfg['end']:.1f} m, {analysis['n_valid']} slices")
    result['note'] = (
        'Many thin sections along the axis overlaid in the sweep frame of build_profile_part. Position AND shape come '
        'from all sections: feature_lines track the same breakpoints/edges in every section (world_line_xyz = '
        'measured edge line), refined_path is the axis corrected from all sections (axis.overlay_sharpness: input vs. result axis). Build elements with refined_path and the profiles '
        'of this stack (same frame); then check each element with section_stack(element_id=...). '
        'outline_candidate_uv/top_breakpoints_uv are candidates (median over sections): split into deck slab (Fahrbahnplatte), caps (Kappen), '
        'surfacing ... and mark hidden interfaces as derived. deviating_station_ranges, '
        'feature outliers and warnings show where the standard cross-section does not apply (ends, joints, widenings, caps at '
        'wing walls); limit start_m/end_m there and stack separately. Refine the method: read_plugin '
        '(plugin_id=section_stack), create_plugin(plugin_id=section_stack, code=...) as a new version, run_plugin.')
    return result


def _element_axis(result, score, cfg):
    """Refined axis regularised as design elements from the tracked edges, compared by sharpness.

    refined_path is the input axis plus a smooth correction in the frames of its segments: kinks
    of the input polyline survive. Edges that run parallel to the axis (lateral tracked, small
    du_peak_to_peak) are fitted as offset curves of one element chain (fit_alignment_elements);
    the chain shifted by the edges' consensus (u, v) is the axis. Both axes are scored over the
    same stacked stations; the sharper one is recommended.
    """
    from . import alignment_elements
    lines = [f for f in result['feature_lines'] if f.get('lateral_position_tracked') and len(f.get('world_line_xyz') or []) >= 6
             and f.get('du_peak_to_peak_m', 1.) <= .15]
    if not lines:
        return None
    left = min(lines, key=lambda f: f['consensus_uv'][0])
    right = max(lines, key=lambda f: f['consensus_uv'][0])
    chosen = [left] if left is right or right['consensus_uv'][0] - left['consensus_uv'][0] < 1. else [left, right]
    u0, v0 = chosen[0]['consensus_uv']
    try:
        fit = alignment_elements.fit_alignment_elements(None, line_points=[f['world_line_xyz'] for f in chosen],
                                                        lateral_offset_m=-u0, vertical_offset_m=-v0)
    except ValueError as error:
        return {'status': 'not_fitted', 'reason': str(error)}
    refined = np.asarray(result['refined_path'], float)
    # Height from the slice registration (refined_path), regularised as gradient elements: edge
    # heights carry cap/kerb variations and cross-fall changes.
    plan_model, plan_p, d_lat = fit.pop('_plan')
    try:
        candidate, vertical, vfit = alignment_elements.vertical_from_path(fit['path'], refined)
        # vertical_from_path works in the stations of the offset axis path itself.
        design = alignment_elements.ifc_alignment(plan_model, plan_p, vfit, d_lat, 0., vertical_on_axis=True,
                                                  name='Measured alignment (section_stack, elements)')
    except ValueError:
        candidate, vertical, design = np.asarray(fit['path'], float), fit['hoehenplan']['elemente'], fit['ifc_alignment']
    # Same stations: the stacked range of refined_path, mapped onto the candidate by projection.
    ref_path, ref_station, ref_frames = core.axis(refined)
    ends = core.to_world(np.array([cfg['start'], cfg['end']]), 0., 0., ref_path, ref_station, ref_frames)
    cand_path, cand_station, cand_frames = core.axis(candidate)
    s_ends, _, _ = core.project(ends, cand_path, cand_station, cand_frames)
    lo, hi = float(max(s_ends.min(), 0.)), float(min(s_ends.max(), cand_station[-1]))
    if hi - lo < 1.:
        return {'status': 'not_compared', 'reason': 'Edge lines do not cover the stacked range.'}
    ref_lo, ref_hi = core.project(core.to_world(np.array([lo, hi]), 0., 0., cand_path, cand_station, cand_frames),
                                  ref_path, ref_station, ref_frames)[0]
    sharp_element = score(candidate, lo, hi)
    sharp_refined = score(refined, float(min(ref_lo, ref_hi)), float(max(ref_lo, ref_hi)))
    # Design elements cannot follow centimetre deviations of the built structure (deflection,
    # tolerances) that the 2 cm sharpness grid rewards; within 5 % the kink-free axis is preferred.
    ratio = sharp_element / max(sharp_refined, 1e-9)
    refined_quality = core.path_quality(refined)
    kinked = refined_quality.get('deflection_sign_changes', 0) > 0 or refined_quality.get('max_deflection_deg', 0) > .5
    better = ratio >= (.95 if kinked else 1.)
    return {
        'path': np.round(candidate, 5).tolist(), 'covers_station_m_of_path': [round(lo, 3), round(hi, 3)],
        'edges_used': [f['name'] for f in chosen], 'lageplan': fit['lageplan']['elemente'],
        'hoehenplan': vertical, 'path_quality': core.path_quality(candidate), 'ifc_alignment': design,
        'overlay_sharpness_same_stations': {'element_axis': round(sharp_element, 4), 'refined_path': round(sharp_refined, 4),
                                            'ratio': round(ratio, 3)},
        'refined_path_quality': refined_quality,
        'recommended': 'element_axis' if better else 'refined_path',
        'note': ('Axis as alignment elements from the tracked axis-parallel edges (fit_alignment_elements, '
                 'offset = consensus u of the first edge; height from refined_path as straight grade/vertical curve). Tangent-continuous without '
                 'kinks; valid within the extent of the edge lines '
                 '(stacked range). Recommended when the overlay is at least 95 % as sharp as with a kinked '
                 'refined_path (without kinks: at least equally sharp); a small remainder are centimetre deviations of the '
                 'structure that alignment elements do not follow. '
                 'For the full element length run fit_alignment_elements over the full length.'),
    }


def _render(scene, analysis, result, profile, label):
    u0, v0, cell = analysis['grid']
    fraction = analysis['fraction']
    nu, nv = fraction.shape
    width = 1400
    scale = min((width - 80) / (nu * cell), 520 / (nv * cell))
    panel_h = int(nv * cell * scale) + 40
    plot_h = 220
    image = Image.new('RGB', (width, panel_h + plot_h + 30), 'white')
    draw = ImageDraw.Draw(image)
    heat = (255 - np.clip(fraction.T[::-1] * 255 * 1.4, 0, 255)).astype(np.uint8)
    tile = Image.fromarray(heat, 'L').resize((max(int(nu * cell * scale), 1), max(int(nv * cell * scale), 1)), Image.NEAREST)
    image.paste(tile.convert('RGB'), (40, 20))

    def xy(points):
        p = np.asarray(points, float).reshape(-1, 2)
        return [(40 + (a - u0) * scale, 20 + (nv * cell - (b - v0)) * scale) for a, b in p]

    for group in result['groups']:
        color = COLORS[group['group'] % len(COLORS)]
        ring = (group['outline_candidate_uv'] + group['outline_candidate_uv'][:1]) if group.get('outline_candidate_uv') \
            else group['top_breakpoints_uv']
        if len(ring) > 1:
            draw.line(xy(ring), fill=color, width=2)
    for i, feature in enumerate(analysis['features']):
        x, y = xy([feature['consensus_uv']])[0]
        color = COLORS[i % len(COLORS)]
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=color, width=2)
        draw.text((x + 5, y - 12), str(i), fill=color)
    if profile is not None:
        draw.line(xy(np.asarray(profile_polygon(profile).exterior.coords)), fill=(214, 39, 40), width=2)
    draw.text((40, 3), label + ' | grey: share of slices with points; lines: consensus outline; circles: tracked '
              'features (index = feature_lines order); red: candidate profile', fill=(0, 0, 0))
    top = panel_h + 10
    st = analysis['st']
    series = []
    for i, feature in enumerate(analysis['features'][:8]):
        values = feature['series']['du'] if feature['lateral_position_tracked'] else feature['series']['dv']
        series.append((np.asarray(values, float), COLORS[i % len(COLORS)]))
    if result.get('profile_check'):
        series.append((np.asarray(result['profile_check']['per_slice']['rms_m'], float), (214, 39, 40)))
    finite = np.concatenate([np.abs(sv[np.isfinite(sv)]) for sv, _ in series] + [np.array([.01])])
    amp = max(float(np.quantile(finite, .98)), .01)
    x = 40 + (st - st.min()) / max(np.ptp(st), 1e-9) * (width - 80)
    mid = top + plot_h / 2
    draw.rectangle([40, top, width - 40, top + plot_h], outline=(180, 180, 180))
    draw.line([(40, mid), (width - 40, mid)], fill=(200, 200, 200))
    for values, color in series:
        pts = [(a, mid - np.clip(b / amp, -1.1, 1.1) * plot_h / 2.2) for a, b in zip(x, values) if np.isfinite(b)]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=1)
    draw.text((44, top + 2), f"station {st.min():.1f}..{st.max():.1f} m, scale +/-{amp:.3f} m: per-slice offset of each "
              "tracked feature (lateral if tracked, else vertical); red = candidate profile rms", fill=(0, 0, 0))
    name = f'stack-{uuid.uuid4().hex[:10]}.png'
    image.save(scene.folder / name)
    return {'file': name, 'label': label, 'model_image_detail': 'high',
            'note': 'Top: overlay of all sections (u lateral, v up, same scale) with tracked features. '
                    'Bottom: offset of each feature per station.'}
