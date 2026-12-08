"""Measured 3D reference axis (horizontal alignment + vertical gradient) of an elongated part.

A straight PCA line plus a z-fit cannot represent a slightly curved bridge: the lateral
offset of the real centre line from the chord (sagitta) is then baked into every profile
and component. This module tracks the centre line station by station instead:

1. start from a supplied path hypothesis or the horizontal principal direction,
2. project all selected source points onto the current polyline (station s, lateral t),
3. per station bin measure the lateral centre (midpoint of robust lateral extents) and a
   robust elevation (top surface near the centre, or vertical mid height),
4. fit centre offset and elevation with the simplest adequate model, chosen by BIC among
   straight/linear, quadratic (circular arc, parabolic crest/sag), cubic (transition) and
   cubic regression splines with a minimum knot spacing, with robust outlier re-weighting.
   Station values of a real structure are not independent noise (cap ends, joints,
   precast seams): a freely smoothed spline would follow them and let the axis wobble,
5. move the polyline by the fitted offsets and repeat until the offsets vanish.

The result is a measured hypothesis for section_series and build_profile_part, not an
automatically recognised asset axis; bins, scatter and gaps are reported explicitly.
"""
from __future__ import annotations

import uuid

import numpy as np
from scipy.spatial import cKDTree

from .profile_parts import simplify_path
from .sections import _points
from .stack_core import path_quality, robust_fit as _robust_fit

UP = np.array([0., 0., 1.])


def _arc(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _resample(path, spacing):
    """Polyline points at uniform arc-length spacing, ends retained."""
    s = _arc(path)
    count = max(int(np.ceil(s[-1] / spacing)) + 1, 2)
    t = np.linspace(0., s[-1], count)
    return np.column_stack([np.interp(t, s, path[:, k]) for k in range(path.shape[1])]), t


def _project(xy, line):
    """Station and signed lateral (left of travel direction) offset to a dense 2D polyline."""
    s = _arc(line)
    tangent = np.gradient(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    _, nearest = cKDTree(line).query(xy)
    delta = xy - line[nearest]
    T = tangent[nearest]
    station = s[nearest] + np.einsum('ij,ij->i', delta, T)
    lateral = T[:, 0] * delta[:, 1] - T[:, 1] * delta[:, 0]
    return station, lateral


def _along(line, s_line, s):
    """Points of a 2D polyline at stations s, extrapolated along the end tangents."""
    point = np.column_stack([np.interp(s, s_line, line[:, k]) for k in range(2)])
    for end, mask in ((0, s < s_line[0]), (-1, s > s_line[-1])):
        if mask.any():
            tangent = line[1] - line[0] if end == 0 else line[-1] - line[-2]
            point[mask] = line[end] + np.outer(s[mask] - s_line[end], tangent / np.linalg.norm(tangent))
    return point


def _offset(base, shift):
    tangent = np.gradient(base, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    return base + np.column_stack((-tangent[:, 1], tangent[:, 0])) * shift[:, None]


def clip_notice(rows):
    """Warning when the selection border, not the deck edge, bounds many stations."""
    if not len(rows):
        return None
    share_low, share_high = float(np.mean(rows[:, 10])), float(np.mean(rows[:, 11]))
    if max(share_low, share_high) < .2:
        return None
    return (f'The point selection clips the superstructure laterally (selection border instead of component edge at '
            f'{share_high:.0%} of the stations on the left, {share_low:.0%} on the right in measuring direction; further '
            'source points lie outside at roadway level). Lateral centre, width and any apparent widening/narrowing are '
            'then artefacts of the crop. Choose a wider selection/region (full superstructure width plus margin) or '
            'determine the axis from section_stack edge lines (line_points).')


def _surroundings(scene, points, limit=250000):
    """Full-cloud sample around the selected points (selection borders are not physical edges)."""
    low, high = points.min(axis=0) - [5., 5., 1.], points.max(axis=0) + [5., 5., 1.]
    try:
        sample, *_ = scene.sample({'min': low.tolist(), 'max': high.tolist()}, limit=limit)
    except Exception:  # noqa: BLE001 - the check is optional evidence, never a reason to fail
        return None
    return np.asarray(sample, float)[:, :3] if len(sample) else None


def _bins(station, lateral, z, step, min_count, elevation, knot_spacing=10., outside=None):
    """Per-station centre, height, width and edges.

    outside: (station, lateral, z) of full-cloud points around the selection. An edge with as many
    full-cloud points just beyond it (at deck height) as just inside is a selection/crop border,
    not the physical deck edge, and is flagged as clipped.
    """
    lo, hi = float(station.min()), float(station.max())
    edges = np.arange(lo, hi + step, step)
    if len(edges) < 2:
        edges = np.array([lo, hi])
    index = np.clip(np.searchsorted(edges, station, side='right') - 1, 0, len(edges) - 2)
    order = np.argsort(index, kind='stable')
    splits = np.flatnonzero(np.diff(index[order])) + 1
    rows, layers = [], []
    out_groups = {}
    if outside is not None:
        o_station, o_lateral, o_z = outside
        o_index = np.searchsorted(edges, o_station, side='right') - 1
        inside_range = (o_index >= 0) & (o_index <= len(edges) - 2)
        o_order = np.flatnonzero(inside_range)[np.argsort(o_index[inside_range], kind='stable')]
        if len(o_order):
            o_split = np.flatnonzero(np.diff(o_index[o_order])) + 1
            for chunk in np.split(o_order, o_split):
                out_groups[int(o_index[chunk[0]])] = chunk
    for group in np.split(order, splits):
        if len(group) < min_count:
            continue
        t = lateral[group]
        left, right = np.quantile(t, [.02, .98])
        centre = (left + right) / 2
        width = right - left
        if elevation == 'top':
            band = group[np.abs(t - centre) <= max(width * .2, step * .25)]
            if len(band) < max(min_count // 4, 5):
                continue
            candidates = _surface_layers(z[band])
            height = candidates[0]
            # Edges from points near the deck surface only: terrain, vegetation and embankments
            # below and tall objects above do not belong to the lateral extent of the deck.
            near = group[(z[group] >= height - .8) & (z[group] <= height + .4)]
            if len(near) >= max(min_count // 2, 5):
                left, right = np.quantile(lateral[near], [.02, .98])
                centre, width = (left + right) / 2, right - left
        else:
            low, high = np.quantile(z[group], [.02, .98])
            height = float((low + high) / 2)
            candidates = [height]
        clip_low = clip_high = 0.
        chunk = out_groups.get(int(index[group[0]]))
        if chunk is not None and elevation == 'top':
            near = chunk[(o_z[chunk] >= height - .8) & (o_z[chunk] <= height + .4)]
            t_o = o_lateral[near]
            for side, edge_value, sign in (('low', left, -1.), ('high', right, 1.)):
                beyond = int(np.sum((sign * (t_o - edge_value) > 0) & (sign * (t_o - edge_value) <= .3)))
                within = int(np.sum((sign * (t_o - edge_value) <= 0) & (sign * (t_o - edge_value) > -.3)))
                if beyond >= 5 and beyond >= .4 * max(within, 1):
                    if side == 'low':
                        clip_low = 1.
                    else:
                        clip_high = 1.
        rows.append((float(np.median(station[group])), float(centre), height, float(width), len(group),
                     float(left), float(right), 0., 0., 0., clip_low, clip_high))
        layers.append(candidates)
    rows = np.asarray(rows, float).reshape(-1, 12)
    if elevation == 'top':
        rows = _continuous_surface(rows, layers, knot_spacing)
    return _one_sided(rows, knot_spacing), edges


def _surface_layers(z, cell=.05):
    """Top-surface candidates near the axis, highest dense layer first.

    A high quantile of all heights lands on whatever stands on the deck (vehicles, people, signs,
    railing ends) or on a backwall at the deck end; the densest layer can be terrain or girders
    below the deck. The running surface is the HIGHEST DENSE layer: local maxima of a smoothed
    height histogram with >= 20 % of the densest (sparse objects on the deck stay below that),
    each refined to the upper edge of its own points (crown/cross-fall within the band). The other
    layers remain candidates for the continuity check along the axis.
    """
    if len(z) < 5 or np.ptp(z) < 2 * cell:
        return [float(np.quantile(z, .9))]
    edges = np.arange(z.min(), z.max() + cell, cell)
    hist, _ = np.histogram(z, bins=edges)
    smooth = np.convolve(hist, [1, 2, 1], mode='same')
    peaks = [i for i in range(len(smooth)) if smooth[i] >= .2 * smooth.max()
             and smooth[i] >= (smooth[i - 1] if i else 0) and smooth[i] >= (smooth[i + 1] if i + 1 < len(smooth) else 0)]
    peaks.sort(key=lambda i: -smooth[i])
    out = []
    for i in peaks[:3]:
        centre = (edges[i] + edges[i + 1]) / 2
        near = z[np.abs(z - centre) <= 2 * cell]
        value = float(np.quantile(near, .9)) if len(near) >= 3 else float(centre)
        if all(abs(value - other) > 2 * cell for other in out):
            out.append(value)
    return sorted(out, reverse=True) or [float(np.quantile(z, .9))]


def _continuous_surface(rows, layers, knot_spacing):
    """Choose, per station, the surface layer that continues the robust course of its neighbours."""
    if len(rows) < 6 or not any(len(c) > 1 for c in layers):
        return rows
    rows = rows.copy()
    for _ in range(2):
        model, residual, outlier, _ = _robust_fit(rows[:, 0], rows[:, 2], np.sqrt(rows[:, 4]), knot_spacing * 2)
        expected = model(rows[:, 0])
        changed = False
        for i, candidates in enumerate(layers):
            best = min(candidates, key=lambda value: abs(value - expected[i]))
            if abs(best - rows[i, 2]) > 1e-9 and abs(best - expected[i]) < abs(rows[i, 2] - expected[i]) - .02:
                rows[i, 2] = best
                changed = True
        if not changed:
            break
    return rows


def _one_sided(rows, knot_spacing):
    """Centre from the reliable edge where only ONE lateral edge is not the physical deck edge.

    Columns: station, centre, height, width, count, low edge, high edge, flag (0 ok, 1 centre from
    one edge, 2 centre unreliable), low_bad, high_bad, low_clipped, high_clipped. An edge is bad when
    it leaves its smooth course (scan shadow, cap, vegetation) or is a selection border (clipped).
    The centre is the midpoint of the extents; with one bad edge it is taken from the other edge
    and the width measured where both edges are physical. Without such a width it is unreliable.
    """
    if len(rows) < 6:
        rows = rows.copy()
        rows[:, 8], rows[:, 9] = rows[:, 10], rows[:, 11]
        rows[(rows[:, 10] + rows[:, 11]) > 0, 7] = 2.
        return rows
    s, left, right = rows[:, 0], rows[:, 5], rows[:, 6]
    clip_l, clip_r = rows[:, 10] > 0, rows[:, 11] > 0
    weights = np.sqrt(rows[:, 4])
    width_all = right - left
    tol = max(.03, .01 * float(np.median(width_all)))
    rows = rows.copy()
    rows[:, 7] = 0.

    def deviating(values, usable):
        bad = ~usable.copy()
        if usable.sum() >= 6:
            model, _, _, _ = _robust_fit(s[usable], values[usable], weights[usable], knot_spacing)
            inner = np.clip(s, s[usable].min(), s[usable].max())
            bad |= np.abs(values - model(inner)) > tol
        return bad

    # A regular cross-section has a constant (or linearly changing) width. Stations with the regular
    # width trust both edges; only they define the course of each edge. Elsewhere the edge that
    # leaves its course is the disturbed one (vegetation or a structure at deck height on one side,
    # scan shadow). A smooth edge model alone follows a long plateau and misses it.
    usable = ~clip_l & ~clip_r
    trusted = np.zeros(len(s), bool)
    if usable.sum() >= 6:
        i, j = np.triu_indices(int(usable.sum()), 1)
        su, wu = s[usable], width_all[usable]
        ok = su[j] - su[i] > 1e-6
        slope = float(np.median((wu[j] - wu[i])[ok] / (su[j] - su[i])[ok])) if ok.any() else 0.
        trend = float(np.median(wu - slope * su)) + slope * s
        trusted = usable & (np.abs(width_all - trend) <= max(.1, .01 * float(np.median(wu))))
    if trusted.sum() >= 6:
        # Each disturbed station offers two centres: low edge + half the regular width, or high edge
        # minus it. The one continuing the centres of the neighbouring trusted stations wins; the two
        # differ by the width excess (often a metre), so the choice does not depend on a smooth model.
        centre_trusted = np.interp(s, s[trusted], ((left + right) / 2)[trusted])
        from_low, from_high = left + trend / 2, right - trend / 2
        miss_low, miss_high = np.abs(from_low - centre_trusted), np.abs(from_high - centre_trusted)
        limit = max(.3, 3 * tol)
        l_bad = clip_l | (~trusted & (miss_high <= miss_low) & (miss_high <= limit))
        r_bad = clip_r | (~trusted & (miss_low < miss_high) & (miss_low <= limit))
        lost = ~trusted & (np.minimum(miss_low, miss_high) > limit)
        l_bad |= lost
        r_bad |= lost
    else:
        l_bad, r_bad = deviating(left, ~clip_l), deviating(right, ~clip_r)
    both = ~l_bad & ~r_bad
    if both.sum() >= 6:
        model, _, _, _ = _robust_fit(s[both], (right - left)[both], weights[both], knot_spacing)
        width = model(np.clip(s, s[both].min(), s[both].max()))
    elif both.sum() >= 1:
        width = np.full(len(s), float(np.median((right - left)[both])))
    else:
        width = None
    only_left = l_bad & ~r_bad
    only_right = r_bad & ~l_bad
    if width is not None:
        rows[only_left, 1] = right[only_left] - width[only_left] / 2
        rows[only_right, 1] = left[only_right] + width[only_right] / 2
        rows[only_left | only_right, 7] = 1.
        rows[l_bad & r_bad, 7] = 2.
    else:
        rows[l_bad | r_bad, 7] = 2.
    rows[:, 8], rows[:, 9] = l_bad, r_bad
    return rows


def _horizontal_circle(xy):
    """Algebraic circle fit (Kasa) for an overall horizontal radius estimate."""
    centre = xy.mean(axis=0)
    p = xy - centre
    A = np.column_stack((2 * p, np.ones(len(p))))
    b = (p ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    radius = float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.)))
    return centre + sol[:2], radius


def derive_alignment(scene, selection_id=None, region=None, path=None, station_step=None,
                     elevation='top', sample_limit=200000, min_bin_points=30, max_path_points=128, path_tolerance_m=.001,
                     min_knot_spacing_m=10., iterations=6):
    """Measure a smooth 3D reference axis (plan curve and gradient) from source points."""
    if not selection_id and not region:
        raise ValueError('Provide selection_id or region of the superstructure points (local source data, not the whole scene).')
    if elevation not in ('top', 'middle'):
        raise ValueError("elevation: 'top' (surface near the axis) or 'middle' (middle of the vertical extent).")
    max_path_points = int(max_path_points)
    if not 4 <= max_path_points <= 128:
        raise ValueError('max_path_points: 4 to 128.')
    path_tolerance = float(path_tolerance_m)
    if not np.isfinite(path_tolerance) or not .0001 <= path_tolerance <= .05:
        raise ValueError('path_tolerance_m: 0.0001 to 0.05 metres.')
    knot_spacing = float(min_knot_spacing_m)
    if not np.isfinite(knot_spacing) or not 1 <= knot_spacing <= 1000:
        raise ValueError('min_knot_spacing_m: 1 to 1000 metres.')
    min_bin_points = int(min_bin_points)
    if not 5 <= min_bin_points <= 100000:
        raise ValueError('min_bin_points: 5 to 100000.')
    points, ids, total, sampled = _points(scene, region, None, None, selection_id, sample_limit)
    if len(points) < 50:
        raise ValueError('Too few points for an axis measurement (at least 50).')
    xy, z = points[:, :2], points[:, 2]
    around = _surroundings(scene, points) if elevation == 'top' else None

    if path is not None:
        guess = np.asarray(path, float)
        if guess.ndim != 2 or guess.shape[1] not in (2, 3) or not 2 <= len(guess) <= 128 or not np.isfinite(guess).all():
            raise ValueError('path: 2 to 128 finite vertices as start hypothesis.')
        line = guess[:, :2]
        if np.any(np.linalg.norm(np.diff(line, axis=0), axis=1) < 1e-6):
            raise ValueError('path: consecutive vertices must differ in plan.')
    else:
        centre = xy.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov((xy - centre).T))
        direction = vectors[:, np.argmax(values)]
        along = (xy - centre) @ direction
        line = centre + np.outer(np.quantile(along, [.001, .999]), direction)
        if values.max() < 4 * max(values.min(), 1e-12):
            raise ValueError('Point selection is not elongated in plan; provide a start hypothesis path.')

    extent = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    step = float(station_step) if station_step else float(np.clip(extent / 60, .25, 5.))
    if not np.isfinite(step) or not .05 <= step <= 50:
        raise ValueError('station_step: 0.05 to 50 metres.')
    dense_spacing = min(step / 4, .25)
    history, labels = [], []

    def measure(line):
        dense, _ = _resample(line, dense_spacing)
        station, lateral = _project(xy, dense)
        outside = None
        if around is not None:
            outside = (*_project(around[:, :2], dense), around[:, 2])
        rows, _ = _bins(station, lateral, z, step, min_bin_points, elevation, knot_spacing, outside)
        if len(rows) < 3:
            raise ValueError('Too few occupied stations; increase station_step or decrease min_bin_points.')
        s_bin, c_bin, z_bin, width, count = rows.T[:5]
        weights = np.sqrt(count) * np.where(rows[:, 7] == 2, .2, 1.)
        fits = _robust_fit(s_bin, c_bin, weights, knot_spacing), _robust_fit(s_bin, z_bin, weights, knot_spacing)
        # Axis spans the measured part, not only the bin medians; beyond the outer bins the
        # fitted values continue linearly (no free spline extrapolation).
        lo, hi = np.quantile(station, [.001, .999])
        s_eval = np.linspace(lo, hi, max(int(np.ceil((hi - lo) / dense_spacing)) + 1, 4))
        return dense, rows, fits, s_eval

    def evaluate(fit, s, s_bin):
        # Only the range supported by inlier stations is evaluated; beyond it (and beyond
        # the outer bins) the fitted values continue linearly instead of a free spline.
        model, _, outlier, _ = fit
        valid = s_bin[~outlier] if (~outlier).sum() >= 2 else s_bin
        lo, hi = valid[0], valid[-1]
        inner = np.clip(s, lo, hi)
        slope = np.where(s < lo, model.derivative()(lo), np.where(s > hi, model.derivative()(hi), 0.))
        return model(inner) + slope * (s - inner)

    for iteration in range(int(np.clip(iterations, 1, 12))):
        dense, rows, (c_fit, _), s_eval = measure(line)
        labels.append(c_fit[3])
        shift = evaluate(c_fit, s_eval, rows[:, 0])
        line = _offset(_along(dense, _arc(dense), s_eval), shift)
        movement = float(np.max(np.abs(shift)))
        history.append(round(movement, 5))
        if movement < 5e-4 and iteration:
            break

    # Final 3D axis on the converged plan line with smoothed elevation.
    dense, rows, (c_fit, z_fit), s_eval = measure(line)
    (_, c_res, c_out, c_model), (_, z_res, z_out, z_model) = c_fit, z_fit
    s_bin, c_bin, z_bin, width, count = rows.T[:5]
    plan = _offset(_along(dense, _arc(dense), s_eval), evaluate(c_fit, s_eval, s_bin))
    axis3 = np.column_stack((plan, evaluate(z_fit, s_eval, s_bin)))
    # Station ranges whose centre or elevation deviates from the regular axis: often a change
    # of cross-section (ends, wing walls, joints, cross girders) or foreign points in the selection.
    flagged = c_out | z_out
    ranges = []
    for index in np.flatnonzero(flagged):
        low, high = s_bin[index] - step / 2 - s_eval[0], s_bin[index] + step / 2 - s_eval[0]
        if ranges and low <= ranges[-1][1] + step * .51:
            ranges[-1][1] = high
        else:
            ranges.append([low, high])

    # Output path: the dense axis thinned to the given chord tolerance (few vertices on straights,
    # as many as needed in curves); tolerance grows only if max_path_points would be exceeded.
    achieved = path_tolerance
    path_out = simplify_path(axis3, achieved)
    while len(path_out) > max_path_points:
        achieved *= 1.5
        path_out = simplify_path(axis3, achieved)
    # Station table: uniform spacing following the measured bin step.
    horizontal = _arc(plan)
    count_out = int(np.clip(np.ceil(horizontal[-1] / step) + 1, 2, 64))
    h_out = np.linspace(0., horizontal[-1], count_out)
    out = np.column_stack([np.interp(h_out, horizontal, axis3[:, k]) for k in range(3)])
    chord_dir = (out[-1, :2] - out[0, :2]) / max(np.linalg.norm(out[-1, :2] - out[0, :2]), 1e-12)
    chord_normal = np.array([-chord_dir[1], chord_dir[0]])
    sagitta = (out[:, :2] - out[0, :2]) @ chord_normal
    arc3 = _arc(out)

    # Local geometry per output vertex: bearing, signed horizontal radius, gradient.
    edge = 2 if len(h_out) >= 3 else 1
    d_plan = np.gradient(out[:, :2], h_out, axis=0, edge_order=edge)
    # Curvature from local least-squares parabolas over several stations: a second finite
    # difference of the sampled axis amplifies millimetre noise into radii of alternating sign.
    from .alignment_elements import curvature_diagram
    curvature = np.nan_to_num(curvature_diagram(out[:, :2], np.ones(len(out)), max(5 * step, min(horizontal[-1] / 4, 20.)))[:, 1])
    gradient = np.gradient(out[:, 2], h_out, edge_order=edge)
    circle_centre, circle_radius = _horizontal_circle(out[:, :2])
    circle_rms = float(np.sqrt(np.mean((np.linalg.norm(out[:, :2] - circle_centre, axis=1) - circle_radius) ** 2)))
    # Vertical: parabola z(h) gives mean gradient and crest/sag radius.
    vertical = np.polyfit(h_out, out[:, 2], 2) if len(h_out) >= 3 else np.r_[0., np.polyfit(h_out, out[:, 2], 1)]
    vertical_radius = float(1 / (2 * vertical[0])) if abs(vertical[0]) > 1e-9 else None
    sagitta_max = float(np.max(np.abs(sagitta)))
    stations = []
    for i in range(len(out)):
        stations.append({'station_m': float(arc3[i]), 'horizontal_station_m': float(h_out[i]),
                         'xyz': out[i].tolist(),
                         'bearing_deg': float(np.degrees(np.arctan2(d_plan[i, 1], d_plan[i, 0]))),
                         'horizontal_radius_m': float(1 / curvature[i]) if abs(curvature[i]) > 1e-6 else None,
                         'gradient_percent': float(gradient[i] * 100),
                         'offset_from_chord_m': float(sagitta[i])})
    gaps = np.diff(s_bin)
    return {
        'path': path_out.tolist(), 'path_vertex_count': int(len(path_out)), 'path_quality': path_quality(path_out),
        'path_chord_tolerance_m': float(achieved), 'path_length_m': float(_arc(path_out)[-1]), 'horizontal_length_m': float(h_out[-1]),
        'path_status': 'measured_alignment_hypothesis', 'elevation_reference': elevation,
        'station_definition': '3D arc length along returned path, metres (same as section_series); '
                              'stations table sampled uniformly on the dense axis',
        'stations': stations,
        'summary': {
            'max_offset_from_straight_chord_m': sagitta_max,
            'curved_in_plan': bool(sagitta_max > max(.01, 3 * float(np.std(c_res[~c_out]) if (~c_out).any() else 0.))),
            'horizontal_radius_estimate_m': circle_radius if sagitta_max > .005 and circle_radius < 1e5 else None,
            'horizontal_circle_rms_m': circle_rms if sagitta_max > .005 else None,
            'mean_gradient_percent': float((out[-1, 2] - out[0, 2]) / max(h_out[-1], 1e-9) * 100),
            'vertical_curve_radius_m': vertical_radius,
            'gradient_range_percent': [float(gradient.min() * 100), float(gradient.max() * 100)],
            'centre_residual_rms_m': float(np.sqrt(np.mean(c_res[~c_out] ** 2))) if (~c_out).any() else None,
            'elevation_residual_rms_m': float(np.sqrt(np.mean(z_res[~z_out] ** 2))) if (~z_out).any() else None,
            'plan_offset_model_vs_start_line': labels[0], 'elevation_model': z_model,
            'deviating_station_ranges_horizontal_m': [[round(float(a), 3), round(float(b), 3)] for a, b in ranges],
            'outlier_bins_centre': int(c_out.sum()), 'outlier_bins_elevation': int(z_out.sum()),
            'median_width_m': float(np.median(width)),
            'largest_station_gap_m': float(gaps.max()) if len(gaps) else 0.,
            'iterations_max_shift_m': history,
            'clipped_edge_bins': {'rechts_in_messrichtung': int(rows[:, 10].sum()), 'links_in_messrichtung': int(rows[:, 11].sum()),
                                  'mitte_unzuverlaessig': int((rows[:, 7] == 2).sum())},
            'selection_clips_deck': clip_notice(rows),
        },
        'bins': {'station_step_m': step, 'count': int(len(s_bin)),
                 'horizontal_station_m': s_bin.tolist(), 'centre_offset_m': c_bin.tolist(),
                 'centre_fit_residual_m': c_res.tolist(), 'elevation_m': z_bin.tolist(),
                 'elevation_fit_residual_m': z_res.tolist(), 'width_m': width.tolist(),
                 'point_count': count.astype(int).tolist()},
        'point_count': int(len(points)), 'matching_point_count': int(total), 'sampled': bool(sampled),
        'note': 'Measured axis (plan curvature AND gradient) from the lateral centre and height per station, '
                'robustly smoothed. Use path directly for section_series and build_profile_part(path=...) '
                'so that sections and components follow the curvature. A straight PCA axis or a pure z fit '
                'produces components that are too straight when max_offset_from_straight_chord_m > tolerance. Restrict the '
                'selection to the superstructure (abutments, piers, terrain distort centre/height); check outlier stations '
                'and gaps: deviating_station_ranges_horizontal_m marks stations with deviating centre/height '
                '(often a change of cross-section: ends, wing wall caps, joints, cross girders) - cut sections there. '
                'Plan and gradient are each described with the simplest adequate model '
                '(linear, quadratic, cubic, regression spline with min_knot_spacing_m). Reference height: top = surface near the axis, middle = middle of the vertical extent.',
    }


def remember_alignment(scene, result, source, selection_id=None):
    """Keep the latest measured axes so component builds can be checked against them."""
    key = 'refined_path' if source == 'section_stack' else 'path'
    if not isinstance(result, dict) or not result.get(key):
        return None
    alignment_id = uuid.uuid4().hex[:10]
    items = scene.state.setdefault('alignments', [])
    items.append({'id': alignment_id, 'source': source, 'path': result[key], 'selection_id': selection_id,
                  'max_offset_from_straight_chord_m': (result.get('summary') or {}).get('max_offset_from_straight_chord_m'),
                  'design': result.get('ifc_alignment')})
    del items[:-6]
    result['alignment_id'] = alignment_id
    return alignment_id


def follow_check(state, component_path, tolerance=.03):
    """Does a component axis follow the latest measured alignment (constant lateral offset)?

    Only for components roughly parallel to the alignment in plan (superstructure parts); piers
    and other cross components are skipped. A straight chord on a curved bridge shows a varying
    lateral offset equal to the sagitta.
    """
    items = state.get('alignments') or []
    if not items:
        return None
    reference = np.asarray(items[-1]['path'], float)
    component = np.asarray(component_path, float)
    plan_length = float(np.linalg.norm(np.diff(component[:, :2], axis=0), axis=1).sum())
    if plan_length < 2 or len(reference) < 2:
        return None
    line, _ = _resample(reference[:, :2], .25)
    dense, _ = _resample(component[:, :2], .5)
    station, lateral = _project(dense, line)
    total = _arc(line)[-1]
    inside = (station >= -1) & (station <= total + 1)
    if inside.sum() < 3:
        return None
    direction = (dense[-1] - dense[0]) / max(np.linalg.norm(dense[-1] - dense[0]), 1e-9)
    nearest = np.clip(np.searchsorted(_arc(line), station[inside].mean()), 1, len(line) - 1)
    tangent = (line[nearest] - line[nearest - 1]) / np.linalg.norm(line[nearest] - line[nearest - 1])
    if abs(direction @ tangent) < np.cos(np.radians(15)):
        return None
    spread = float(np.ptp(lateral[inside]))
    follows = spread <= tolerance
    check = {'alignment_id': items[-1]['id'], 'alignment_source': items[-1]['source'],
             'lateral_offset_range_m': spread, 'mean_lateral_offset_m': float(lateral[inside].mean()),
             'follows_measured_alignment': follows}
    if not follows:
        check['warning'] = (f'Component axis does not follow the measured alignment {items[-1]["id"]}: the lateral offset varies by '
                            f'{spread:.3f} m along the component (e.g. a straight chord on a curved bridge). Rebuild with path='
                            'measured axis (derive_alignment path or section_stack refined_path) and derive the '
                            'profile in the same frame (section_stack).')
    return check
