"""Section stack core: profile, feature lines and axis from MANY thin slices along a measured axis.

This file is BOTH the trusted host implementation of the native tool section_stack AND the
source of the editable laboratory plugin "section_stack" (numpy/scipy only, no other imports,
no __future__ import: the laboratory prepends a parameters line). The language model can read
it (read_plugin), save a modified version (create_plugin with plugin_id="section_stack") and
run it in Docker (run_plugin) with the parameters documented in plugin_main.

Method
1. Read FULL-density source points in a corridor around the axis, block by block.
2. Project them into the frame build_profile_part sweeps along the path: station s (3D arc
   length), u = unit(up x t) across, v = t x u, per path segment.
3. Cut many thin slices and overlay them in (u, v): occupancy share per cell over all slices
   (consensus = regular section), connected consensus groups (deck with caps, handrail ...)
   separated from sporadic content (posts, vegetation, vehicles), per u column the top/bottom
   surface of every slice, median and scatter over slices, simplified outline candidate.
4. Find the SAME characteristic points in every slice: each consensus breakpoint (kerb, cap
   edge, cantilever tip, haunch) and the outer edges are located per slice by a local shift
   search against the consensus and connected along the axis into 3D feature lines with a
   robust smooth fit and deviating station ranges.
5. Correct the axis from all slices: whole slice images are registered (FFT cross-correlation
   against the mean image and slice-to-neighbour), the smooth displacement along the axis moves
   the path, then tracked breakpoints refine it. Every step is accepted only if the overlay gets
   sharper (sum(f^2)/sum(f) of the per-cell occupancy share), with a step-size search.
6. Optionally score a candidate profile per slice (point distance to the outline).
"""
import numpy as np
from scipy import ndimage
from scipy.interpolate import make_lsq_spline
from scipy.spatial import cKDTree

MAX_POINTS = 4_000_000
MAX_SLICES = 600
MAX_CELLS = 800_000
MAX_FEATURES = 24


# ---------------------------------------------------------------- robust 1D models along the axis
class _Poly(np.poly1d):
    """Low-degree model with the BSpline derivative interface."""

    def derivative(self):
        return _Poly(self.deriv().coeffs)


def _candidates(x, y, w, min_knot_spacing, rigid=False):
    """Least-squares models from simple to flexible: (callable, parameter count, label)."""
    models = []
    degrees = ((1, 'linear'), (2, 'quadratic')) + (() if rigid else ((3, 'cubic'),))
    for degree, label in degrees:
        if len(x) >= degree + 3:
            models.append((_Poly(np.polyfit(x, y, degree, w=np.sqrt(w))), degree + 1, label))
    span = x[-1] - x[0]
    for inner in range(1, 25):
        if span / (inner + 1) < min_knot_spacing or len(x) < inner + 8:
            break
        knots = np.r_[[x[0]] * 4, np.linspace(x[0], x[-1], inner + 2)[1:-1], [x[-1]] * 4]
        try:
            models.append((make_lsq_spline(x, y, knots, k=3, w=w), inner + 4, f'spline_{inner}_knots'))
        except (ValueError, np.linalg.LinAlgError):
            break
    return models


def robust_fit(x, y, weights, min_knot_spacing):
    """BIC model selection with iterative down-weighting of outlying stations.

    Outliers are first identified with rigid models (at most quadratic, splines only with five
    times the knot spacing): a flexible model would bend towards a deviating end region (e.g.
    caps on wing walls) and hide it. Flexible models are admitted afterwards.
    """
    base = np.asarray(weights, float)
    w = base.copy()
    outlier = np.zeros(len(x), bool)
    for rigid in [True] * 4 + [False] * 4:
        models = _candidates(x, y, w, min_knot_spacing * (5 if rigid else 1), rigid)
        if not models:
            coef = np.polyfit(x, y, min(len(x) - 1, 1), w=np.sqrt(w))
            models = [(_Poly(coef), len(coef), 'linear')]
        inlier = ~outlier
        n = max(int(inlier.sum()), 1)
        scale = np.mean(base[inlier])
        best = None
        for model, k, label in models:
            rss = float(np.sum(w[inlier] / scale * (y[inlier] - model(x[inlier])) ** 2))
            bic = n * np.log(max(rss / n, 1e-12)) + k * np.log(n)
            if best is None or bic < best[0] - 1e-9:
                best = (bic, model, label)
        _, model, label = best
        residual = y - model(x)
        mad = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-5
        new = np.abs(residual) > max(3.5 * mad, .01)  # structural deviations, not millimetre noise
        if np.array_equal(new, outlier):
            if not rigid:
                break
            continue
        outlier = new
        w = np.where(outlier, base * 1e-6, base)
    return model, residual, outlier, label


# ---------------------------------------------------------------- geometry helpers
def simplify_path(path, tolerance):
    """Douglas-Peucker in 3D."""
    path = np.asarray(path, float)
    if tolerance <= 0 or len(path) <= 2:
        return path
    keep = np.zeros(len(path), bool)
    keep[[0, -1]] = True
    stack = [(0, len(path) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        chord = path[last] - path[first]
        length = np.linalg.norm(chord)
        relative = path[first + 1:last] - path[first]
        distance = (np.linalg.norm(relative, axis=1) if length < 1e-12
                    else np.linalg.norm(np.cross(relative, chord / length), axis=1))
        index = int(np.argmax(distance))
        if distance[index] > tolerance:
            middle = first + 1 + index
            keep[middle] = True
            stack += [(first, middle), (middle, last)]
    return path[keep]


def path_quality(path):
    """Deflection angles at the vertices of a polyline axis: kinks and direction reversals."""
    p = np.asarray(path, float)
    if len(p) < 3:
        return {'vertex_count': int(len(p))}
    seg = np.diff(p[:, :2], axis=0)
    L = np.linalg.norm(seg, axis=1)
    bearing = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    defl = np.degrees(np.diff(bearing))
    kappa = np.radians(defl) / np.maximum((L[1:] + L[:-1]) / 2, 1e-9)
    grade = np.diff(p[:, 2]) / np.maximum(L, 1e-9) * 100
    sig = np.sign(defl[np.abs(defl) > 1e-3])
    return {'vertex_count': int(len(p)), 'max_deflection_deg': round(float(np.max(np.abs(defl))), 4),
            'deflection_sign_changes': int(np.sum(np.diff(sig) != 0)),
            'min_radius_from_vertices_m': round(float(1 / max(np.max(np.abs(kappa)), 1e-9)), 1),
            'max_gradient_jump_percent': round(float(np.max(np.abs(np.diff(grade)))) if len(grade) > 1 else 0., 3)}


def _simplify2d(line, tolerance):
    if len(line) < 3:
        return np.asarray(line, float)
    return simplify_path(np.column_stack((line, np.zeros(len(line)))), tolerance)[:, :2]


def frame(axis, up=None):
    """Sweep frame of build_profile_part / section_series: t, u = unit(up x t), v = t x u."""
    t = np.asarray(axis, float) / np.linalg.norm(axis)
    up = np.array([0., 0., 1.]) if up is None else np.asarray(up, float) / np.linalg.norm(up)
    side = np.cross(up, t)
    if np.linalg.norm(side) < 1e-6:
        raise ValueError('up must not be parallel to the axis.')
    u = side / np.linalg.norm(side)
    return np.array([t, u, np.cross(t, u)])


def axis(path, up=None):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or not 2 <= len(path) <= 512 or not np.isfinite(path).all():
        raise ValueError('path: 2 to 512 finite 3D vertices [x,y,z] (preferably the derive_alignment path).')
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-4):
        raise ValueError('path: consecutive vertices must be at least 0.1 mm apart.')
    return path, np.r_[0., np.cumsum(lengths)], np.array([frame(d, up) for d in delta])


def project(points, path, station, frames):
    """(s, u, v) of points in the sweep frame of the nearest path segment (unclipped at the ends)."""
    lengths = np.diff(station)
    count = np.maximum(np.ceil(lengths / .1).astype(int), 1)
    seg = np.repeat(np.arange(len(lengths)), count + 1)
    frac = np.concatenate([np.linspace(0, 1, c + 1) for c in count])
    samples = path[seg] + (path[seg + 1] - path[seg]) * frac[:, None]
    _, nearest = cKDTree(samples).query(points)
    first = seg[nearest]
    best = np.full(len(points), np.inf)
    chosen = first.copy()
    for shift in (-1, 0, 1):
        c = np.clip(first + shift, 0, len(lengths) - 1)
        d = points - path[c]
        along = np.clip(np.einsum('ij,ij->i', d, frames[c, 0]), 0, lengths[c])
        dist = np.linalg.norm(d - along[:, None] * frames[c, 0], axis=1)
        better = dist < best - 1e-12
        best[better], chosen[better] = dist[better], c[better]
    d = points - path[chosen]
    s = station[chosen] + np.einsum('ij,ij->i', d, frames[chosen, 0])
    return s, np.einsum('ij,ij->i', d, frames[chosen, 1]), np.einsum('ij,ij->i', d, frames[chosen, 2])


def to_world(s, u, v, path, station, frames):
    s, u, v = (np.atleast_1d(np.asarray(x, float)) for x in (s, u, v))
    u, v = np.broadcast_to(u, s.shape), np.broadcast_to(v, s.shape)
    seg = np.clip(np.searchsorted(station, s, side='right') - 1, 0, len(frames) - 1)
    f = frames[seg]
    return path[seg] + f[:, 0] * (s - station[seg])[:, None] + f[:, 1] * u[:, None] + f[:, 2] * v[:, None]


def profile_rings(profile):
    if not isinstance(profile, dict) or 'outer' not in profile:
        raise ValueError('profile: {outer:[[u,v],...], holes?:[[[u,v],...]]}.')
    rings = []
    for ring in [profile['outer']] + list(profile.get('holes') or []):
        ring = np.asarray(ring, float)
        if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 or not np.isfinite(ring).all():
            raise ValueError('profile: rings of at least 3 finite [u,v] points.')
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        rings.append(ring)
    return rings


def inside_polygon(u, v, rings):
    inside = np.zeros(len(u), bool)
    for ring in rings:
        nxt = np.roll(ring, -1, axis=0)
        for (x1, y1), (x2, y2) in zip(ring, nxt):
            if y1 == y2:
                continue
            cross = (y1 > v) != (y2 > v)
            x_at = x1 + (v - y1) * (x2 - x1) / (y2 - y1)
            inside ^= cross & (u < x_at)
    return inside


def boundary_distance(u, v, rings):
    best = np.full(len(u), np.inf)
    for ring in rings:
        nxt = np.roll(ring, -1, axis=0)
        for (x1, y1), (x2, y2) in zip(ring, nxt):
            dx, dy = x2 - x1, y2 - y1
            length2 = dx * dx + dy * dy
            t = np.clip(((u - x1) * dx + (v - y1) * dy) / length2, 0, 1) if length2 > 0 else 0.
            best = np.minimum(best, np.hypot(u - (x1 + t * dx), v - (y1 + t * dy)))
    return best


# ---------------------------------------------------------------- corridor
def corridor(blocks, path, station, frames, s_range, u_range, v_range):
    """All points inside the (s, u, v) corridor; blocks yields (points, colors, ids) like iter_point_blocks."""
    margin = max(abs(u_range[0]), abs(u_range[1])) + max(abs(v_range[0]), abs(v_range[1])) + .1
    low, high = path.min(axis=0) - margin, path.max(axis=0) + margin
    keep, total = [], 0
    for block in blocks:
        p = np.asarray(block[0], dtype=float)
        box = np.all((p >= low) & (p <= high), axis=1)
        if not box.any():
            continue
        p = p[box]
        s, u, v = project(p, path, station, frames)
        inside = ((s >= s_range[0]) & (s <= s_range[1]) & (u >= u_range[0]) & (u <= u_range[1])
                  & (v >= v_range[0]) & (v <= v_range[1]))
        total += int(inside.sum())
        if inside.any():
            keep.append(p[inside])
    data = np.vstack(keep) if keep else np.empty((0, 3))
    sampled = len(data) > MAX_POINTS
    if sampled:
        data = data[np.sort(np.random.default_rng(5).choice(len(data), MAX_POINTS, replace=False))]
    return data, total, sampled


def ranges_from_points(points, path, station, frames, start, end):
    s, u, v = project(np.asarray(points, float), path, station, frames)
    inside = (s >= start) & (s <= end)
    if inside.sum() < 50:
        raise ValueError('Selection barely lies within the station range of the axis; check the axis or start_m/end_m.')
    out = {}
    for key, values in (('u', u[inside]), ('v', v[inside])):
        lo, hi = np.quantile(values, [.0005, .9995])
        out[key] = [float(lo - .1), float(hi + .1)]
    return out


# ---------------------------------------------------------------- analysis
def _runs(mask, values, gap):
    ranges = []
    for value in values[mask]:
        if ranges and value - ranges[-1][1] <= gap:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return ranges


def _robust(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med)))


def _smooth(st, values, knot):
    ok = np.isfinite(values)
    if ok.sum() < 5:
        return None
    model, residual, outlier, label = robust_fit(st[ok], values[ok], np.ones(ok.sum()), knot)
    lo, hi = st[ok][0], st[ok][-1]
    return {'model': model, 'label': label, 'station': st[ok], 'residual': residual, 'outlier': outlier,
            'eval': lambda s: _extend(model, lo, hi, s)}


def _extend(model, lo, hi, s, tau=5.):
    """Model inside [lo, hi]; beyond it the end value continues with the end slope, decaying over
    tau metres. Tangent continuous and bounded (|slope| * tau): a constant continuation (clip)
    puts a tangent kink into a corrected axis wherever the stacked station range ends."""
    s = np.asarray(s, float)
    inner = np.clip(s, lo, hi)
    out = model(inner)
    slope = model.derivative()
    for end, mask in ((lo, s < lo), (hi, s > hi)):
        if np.any(mask):
            d = np.abs(s[mask] - end)
            out[mask] += float(slope(end)) * np.sign(s[mask] - end) * tau * (1 - np.exp(-d / tau))
    return out


def track(top, med, cols_u, breakpoint, window, cell):
    """Locate one consensus breakpoint in every slice by a local shift search.

    top: (slices, cols) surface heights per slice; med: consensus heights. Returns per-slice
    (du, dv, cost, u_determined). A straight consensus in the window cannot fix u (only v).
    """
    ub = breakpoint[0]
    win = np.abs(cols_u - ub) <= window
    if win.sum() < 4:
        return None
    u_w, f_w = cols_u[win], med[win]
    finite = np.isfinite(f_w)
    if finite.sum() < 4:
        return None
    line = np.polyval(np.polyfit(u_w[finite], f_w[finite], 1), u_w[finite])
    u_determined = bool(np.max(np.abs(f_w[finite] - line)) > max(1.5 * cell, .01))
    shifts = np.arange(-window / 2, window / 2 + cell / 4, cell / 2) if u_determined else np.zeros(1)
    g = top[:, win]
    costs = np.full((len(top), len(shifts)), np.inf)
    dvs = np.full((len(top), len(shifts)), np.nan)
    for i, du in enumerate(shifts):
        ref = np.interp(u_w - du, u_w[finite], f_w[finite], left=np.nan, right=np.nan)
        diff = g - ref
        valid = np.isfinite(diff)
        enough = valid.sum(axis=1) >= max(3, win.sum() // 3)
        if not enough.any():
            continue
        dv = np.nanmedian(np.where(valid[enough], diff[enough], np.nan), axis=1)
        costs[enough, i] = np.nanmedian(np.abs(diff[enough] - dv[:, None]), axis=1)
        dvs[enough, i] = dv
    best = np.argmin(costs, axis=1)
    rows = np.arange(len(top))
    du = shifts[best].astype(float)
    if u_determined and len(shifts) > 2:
        inner = (best > 0) & (best < len(shifts) - 1)
        a, b, c = costs[rows, np.maximum(best - 1, 0)], costs[rows, best], costs[rows, np.minimum(best + 1, len(shifts) - 1)]
        with np.errstate(invalid='ignore'):
            denom = a - 2 * b + c
        ok = inner & np.isfinite(denom) & (denom > 1e-12)
        du[ok] += (a[ok] - c[ok]) / (2 * denom[ok]) * (shifts[1] - shifts[0])
    cost = costs[rows, best]
    dv = dvs[rows, best]
    bad = ~np.isfinite(cost)
    du[bad], dv[bad] = np.nan, np.nan
    return du, dv, cost, u_determined


def analyse(P, path, up, start, end, ranges, cell, consensus, step, thickness, min_slice_points, simplify_m, knot):
    path, station, frames = axis(path, up)
    s, u, v = project(P, path, station, frames)
    inside = ((s >= start) & (s <= end) & (u >= ranges['u'][0]) & (u <= ranges['u'][1])
              & (v >= ranges['v'][0]) & (v <= ranges['v'][1]))
    s, u, v = s[inside], u[inside], v[inside]
    centres = start + step / 2 + step * np.arange(max(int(np.floor((end - start) / step)), 1))
    k = np.clip(np.round((s - centres[0]) / step).astype(int), 0, len(centres) - 1)
    in_slice = np.abs(s - centres[k]) <= thickness / 2
    s, u, v, k = s[in_slice], u[in_slice], v[in_slice], k[in_slice]
    slice_count = np.bincount(k, minlength=len(centres))
    valid = slice_count >= int(min_slice_points)
    if valid.sum() < 3:
        raise ValueError('Fewer than three sufficiently populated slices; increase slice_thickness or lower min_slice_points.')
    keep = valid[k]
    s, u, v, k = s[keep], u[keep], v[keep], k[keep]
    slice_ids = np.flatnonzero(valid)
    n_valid = len(slice_ids)
    j_of = np.searchsorted(slice_ids, k)
    st = centres[slice_ids]

    u0, u1 = ranges['u']
    v0, v1 = ranges['v']
    nu, nv = int(np.ceil((u1 - u0) / cell)), int(np.ceil((v1 - v0) / cell))
    iu = np.clip(((u - u0) / cell).astype(int), 0, nu - 1)
    iv = np.clip(((v - v0) / cell).astype(int), 0, nv - 1)
    fraction = occupancy(j_of, iu, iv, nu, nv, n_valid)

    # Consensus groups: cells occupied in at least `consensus` of all slices, joined over one empty cell.
    mask = fraction >= consensus
    labels, count = ndimage.label(ndimage.binary_dilation(mask, np.ones((3, 3), bool)), np.ones((3, 3), bool))
    labels = np.where(mask, labels, 0)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    order = [g for g in np.argsort(-sizes) if g and sizes[g] >= 6][:8]
    point_group = ndimage.grey_dilation(labels, size=(3, 3))[iu, iv]
    u_centres = u0 + (np.arange(nu) + .5) * cell

    groups, internals = [], []
    for g in order:
        sel = point_group == g
        key = j_of[sel] * nu + iu[sel]
        top = np.full(n_valid * nu, -np.inf)
        bottom = np.full(n_valid * nu, np.inf)
        np.maximum.at(top, key, v[sel])
        np.minimum.at(bottom, key, v[sel])
        top, bottom = top.reshape(n_valid, nu), bottom.reshape(n_valid, nu)
        top[~np.isfinite(top)] = np.nan
        bottom[~np.isfinite(bottom)] = np.nan
        coverage = np.mean(np.isfinite(top), axis=0)
        cols = np.flatnonzero(coverage >= consensus * .5)
        if len(cols) < 2:
            continue
        top, bottom = top[:, cols], bottom[:, cols]
        top_med, bot_med = np.nanmedian(top, axis=0), np.nanmedian(bottom, axis=0)
        top_mad = 1.4826 * np.nanmedian(np.abs(top - top_med), axis=0)
        bot_mad = 1.4826 * np.nanmedian(np.abs(bottom - bot_med), axis=0)
        uc = u_centres[cols]
        thick = top_med - bot_med
        surface_only = bool(np.median(thick) < 2.5 * cell)
        top_line = _simplify2d(np.column_stack((uc, top_med)), simplify_m)
        bottom_line = _simplify2d(np.column_stack((uc, bot_med)), simplify_m)
        outline = None
        if not surface_only:
            # Upper/lower envelope per column; closed over the outer columns (x-monotone, simple).
            ring = np.vstack((np.column_stack((uc, top_med)), np.column_stack((uc, bot_med))[::-1]))
            outline = np.round(_simplify2d(np.vstack((ring, ring[:1])), simplify_m)[:-1], 4).tolist()
        gaps = np.flatnonzero(np.diff(cols) > 1)
        groups.append({
            'group': len(groups), 'u_range_m': [float(uc[0] - cell / 2), float(uc[-1] + cell / 2)],
            'v_range_m': [float(np.nanmin(bot_med)), float(np.nanmax(top_med))],
            'consensus_cells': int(sizes[g]), 'surface_only': surface_only,
            'median_observed_thickness_m': float(np.median(thick)),
            'top_breakpoints_uv': np.round(top_line, 4).tolist(),
            'bottom_breakpoints_uv': np.round(bottom_line, 4).tolist(),
            'outline_candidate_uv': outline,
            'top_scatter_over_slices_m': {'median': float(np.nanmedian(top_mad)), 'p90': float(np.nanquantile(top_mad, .9))},
            'bottom_scatter_over_slices_m': {'median': float(np.nanmedian(bot_mad)), 'p90': float(np.nanquantile(bot_mad, .9))},
            'u_gaps_m': [[float(uc[i] + cell / 2), float(uc[i + 1] - cell / 2)] for i in gaps][:20],
            'columns': {'u_m': np.round(uc, 4).tolist(), 'top_v_m': np.round(top_med, 4).tolist(),
                        'bottom_v_m': np.round(bot_med, 4).tolist(), 'top_mad_m': np.round(top_mad, 4).tolist(),
                        'coverage': np.round(coverage[cols], 3).tolist()}})
        internals.append({'sel': sel, 'top': top, 'bottom': bottom, 'top_med': top_med, 'bot_med': bot_med, 'uc': uc})
    if not groups:
        raise ValueError('No cell is occupied in enough slices; lower consensus, increase cell_m or slice_thickness.')

    # The same characteristic points in every slice, connected along the axis (main group).
    main, g0 = internals[0], groups[0]
    sel = main['sel']
    edges = np.full((n_valid, 2), np.nan)
    for j in range(n_valid):
        uu = u[sel][j_of[sel] == j]
        if len(uu) >= 10:
            edges[j] = np.quantile(uu, [.003, .997])
    window = max(.15, 6 * cell)
    candidates = []
    for side, column in (('left', 0), ('right', 1)):
        ue = edges[:, column]
        ve = np.interp(ue, main['uc'], main['top_med'])
        candidates.append((f'outer_edge_{side}', [float(np.nanmedian(ue)), float(np.nanmedian(ve))],
                           ue - np.nanmedian(ue), np.full(n_valid, np.nan), True))
    for surface, line, data, med in (('top', g0['top_breakpoints_uv'], main['top'], main['top_med']),
                                     ('bottom', g0['bottom_breakpoints_uv'], main['bottom'], main['bot_med'])):
        for index, point in enumerate(line):
            if len(candidates) >= MAX_FEATURES:
                break
            tracked = track(data, med, main['uc'], point, window, cell)
            if tracked is None:
                continue
            du, dv, _, determined = tracked
            candidates.append((f'{surface}_breakpoint_{index}', point, du if determined else np.full(n_valid, np.nan),
                               dv, determined))

    features, lateral, vertical, edge_fits = [], [], [], []
    for name, (ub, vb), du, dv, determined in candidates:
        item = {'name': name, 'consensus_uv': [round(float(ub), 4), round(float(vb), 4)],
                'lateral_position_tracked': bool(determined),
                'found_in_slices': int(np.sum(np.isfinite(du) | np.isfinite(dv)))}
        fits = {}
        for key, values in (('u', du), ('v', dv)):
            fit = _smooth(st, values, knot)
            if fit is None:
                continue
            fits[key] = fit
            item[f'd{key}_model'] = fit['label']
            item[f'd{key}_peak_to_peak_m'] = float(np.ptp(fit['eval'](st)))
            inl = ~fit['outlier']
            item[f'd{key}_residual_rms_m'] = float(np.sqrt(np.mean(fit['residual'][inl] ** 2))) if inl.any() else None
            item[f'd{key}_deviating_station_ranges_m'] = [
                [round(a - step / 2, 3), round(b + step / 2, 3)] for a, b in _runs(fit['outlier'], fit['station'], step * 1.6)][:10]
        if not fits:
            continue
        us = ub + (fits['u']['eval'](st) if 'u' in fits else 0.)
        vs = vb + (fits['v']['eval'](st) if 'v' in fits else 0.)
        world = simplify_path(to_world(st, us, vs, path, station, frames), .002)
        if len(world) > 40:
            world = world[np.linspace(0, len(world) - 1, 40).astype(int)]
        item['world_line_xyz'] = np.round(world, 4).tolist()
        item['series'] = {'du': du, 'dv': dv}
        features.append(item)
        if 'u' in fits:
            (edge_fits if name.startswith('outer_edge') else lateral).append(fits['u'])
        if 'v' in fits and name.startswith('top'):
            vertical.append(fits['v'])

    diff = main['top'] - main['top_med']
    dv_slice = np.nanmedian(diff, axis=1)
    rms = np.sqrt(np.nanmean((diff - dv_slice[:, None]) ** 2, axis=1))
    centre = edges.mean(axis=1)
    width = edges[:, 1] - edges[:, 0]
    return {'path': path, 'station': station, 'frames': frames, 'fraction': fraction, 'grid': (u0, v0, cell),
            'groups': groups, 'features': features, 'lateral': lateral, 'vertical': vertical,
            'edge_fits': edge_fits, 'window': window,
            'st': st, 'edges': edges, 'centre_dev': centre - np.nanmedian(centre), 'width_dev': width - np.nanmedian(width),
            'dv_dev': dv_slice - np.nanmedian(dv_slice), 'rms': rms, 'points_per_slice': slice_count[valid],
            'slices_total': len(centres), 'n_valid': n_valid, 'suv': (u, v, j_of)}


def corrected_path(analysis, start, end):
    """Axis shifted by the common smooth displacement of all tracked feature lines."""
    path, station, frames = analysis['path'], analysis['station'], analysis['frames']
    dense = np.linspace(0., station[-1], max(int(np.ceil(station[-1] / .25)) + 1, 3))

    def common(fits):
        # A pointwise median of several smooth curves switches between them where they cross and
        # puts tangent kinks into the axis. Whole curves that deviate from the median are dropped
        # instead and the remaining smooth curves are averaged (a mean of smooth curves is smooth).
        if not fits:
            return np.zeros(len(dense))
        curves = np.vstack([f['eval'](dense) for f in fits])
        if len(curves) >= 3:
            deviation = np.sqrt(np.mean((curves - np.median(curves, axis=0)) ** 2, axis=1))
            keep = deviation <= max(2 * float(np.median(deviation)), 1e-4)
            curves = curves[keep]
        return curves.mean(axis=0)

    def bounded(values, limit):
        # Scale the whole correction instead of clipping it: clipping flattens a smooth curve
        # and leaves a tangent kink where it enters the bound.
        peak = float(np.max(np.abs(values))) if len(values) else 0.
        return values * (limit / peak) if peak > limit else values

    # Fine correction from tracked breakpoints only: outer edges are disturbed by vegetation,
    # posts and terrain on real scans. Bounded by the tracking window; the caller accepts the
    # step only when the overlay becomes sharper.
    limit = analysis['window'] / 3
    du = bounded(common(analysis['lateral']), limit)
    dv = bounded(common(analysis['vertical']), limit)
    return (lambda alpha: _shifted(dense, alpha * du, alpha * dv, path, station, frames)), \
        float(np.max(np.abs(du))), float(np.max(np.abs(dv)))


def occupancy(slice_index, iu, iv, nu, nv, n_slices, tolerance=1):
    """Share of slices in which each cell (or a neighbour within `tolerance` cells) carries points.

    A scanned surface in thin slices falls into one or the neighbouring cell from slice to slice
    (noise, sampling pattern); counting exact cells would split its consensus.
    """
    base = slice_index.astype(np.int64) * (nu * nv)
    keys = []
    for du in range(-tolerance, tolerance + 1):
        for dv in range(-tolerance, tolerance + 1):
            a, b = iu + du, iv + dv
            ok = (a >= 0) & (a < nu) & (b >= 0) & (b < nv)
            keys.append(base[ok] + a[ok] * nv + b[ok])
    pairs = np.unique(np.concatenate(keys))
    return (np.bincount(pairs % (nu * nv), minlength=nu * nv) / n_slices).reshape(nu, nv)


def sharpness(P, path, up, start, end, ranges, step, thickness, cell):
    """How well all slices coincide: sum(f^2)/sum(f) of the exact per-cell occupancy share f.

    1 means every occupied cell is occupied in every slice; smearing by a wrong axis spreads the
    same surfaces over more cells and lowers it. Comparable only for the same corridor/settings.
    """
    path, station, frames = axis(path, up)
    s, u, v = project(P, path, station, frames)
    keep = ((s >= start) & (s <= end) & (u >= ranges['u'][0]) & (u < ranges['u'][1])
            & (v >= ranges['v'][0]) & (v < ranges['v'][1]))
    s, u, v = s[keep], u[keep], v[keep]
    centres = start + step / 2 + step * np.arange(max(int(np.floor((end - start) / step)), 1))
    k = np.clip(np.round((s - centres[0]) / step).astype(int), 0, len(centres) - 1)
    inside = np.abs(s - centres[k]) <= thickness / 2
    nu = int(np.ceil((ranges['u'][1] - ranges['u'][0]) / cell))
    nv = int(np.ceil((ranges['v'][1] - ranges['v'][0]) / cell))
    iu = np.clip(((u[inside] - ranges['u'][0]) / cell).astype(int), 0, nu - 1)
    iv = np.clip(((v[inside] - ranges['v'][0]) / cell).astype(int), 0, nv - 1)
    n = max(int(np.sum(np.bincount(k[inside], minlength=len(centres)) > 0)), 1)
    f = occupancy(k[inside], iu, iv, nu, nv, n, tolerance=0)
    return float((f ** 2).sum() / max(f.sum(), 1e-12))


def _peak(corr, max_u, max_v):
    """Sub-cell shift (cells) of the correlation maximum within +/- max shifts; FFT layout is wrapped.

    corr = irfft2(F(slice) * conj(F(reference))): a peak at (du, dv) means the slice content lies
    shifted by +du/+dv relative to the reference.
    """
    nu, nv = corr.shape
    su, sv = np.arange(-max_u, max_u + 1), np.arange(-max_v, max_v + 1)
    window = corr[np.ix_(su % nu, sv % nv)]
    i, j = np.unravel_index(np.argmax(window), window.shape)

    def refine(values, index, shifts):
        shift = float(shifts[index])
        if 0 < index < len(values) - 1:
            a, b, c = values[index - 1], values[index], values[index + 1]
            denom = a - 2 * b + c
            if denom < 0:
                shift += .5 * (a - c) / denom
        return shift

    return refine(window[:, j], i, su), refine(window[i, :], j, sv), float(window[i, j])


def prealign(P, path, up, start, end, ranges, step, thickness, min_slice_points, knot, cell,
             max_shift_u=1.5, max_shift_v=.6, iterations=5, score=None):
    """Coarse alignment by registering whole slice images (FFT cross-correlation).

    With a badly fitting axis (straight chord on a curve, wrong gradient) the overlay is
    smeared, vertical faces form no consensus and local breakpoint tracking cannot recover.
    Each slice's (u, v) occupancy image is registered against the mean image of all slices;
    the shape of the whole cross-section decides, so terrain, vegetation or traffic that vary
    between slices barely influence the shift. The smooth shift along the axis corrects the
    path; the mean position of the input axis is kept. A step is kept only if the overlay
    becomes sharper (score); otherwise the best axis so far is returned.
    """
    best = score(path) if score else None
    coarse = max(2.5 * cell, .05)
    u0, v0 = ranges['u'][0], ranges['v'][0]
    nu = int(np.ceil((ranges['u'][1] - u0) / coarse))
    nv = int(np.ceil((ranges['v'][1] - v0) / coarse))
    mu, mv = min(int(max_shift_u / coarse), nu // 2 - 1), min(int(max_shift_v / coarse), nv // 2 - 1)
    history = []
    for _ in range(iterations):
        path, station, frames = axis(path, up)
        s, u, v = project(P, path, station, frames)
        keep = (s >= start) & (s <= end) & (u >= ranges['u'][0]) & (u < ranges['u'][1]) & (v >= v0) & (v < ranges['v'][1])
        s, u, v = s[keep], u[keep], v[keep]
        centres = start + step / 2 + step * np.arange(max(int(np.floor((end - start) / step)), 1))
        k = np.clip(np.round((s - centres[0]) / step).astype(int), 0, len(centres) - 1)
        inside = np.abs(s - centres[k]) <= thickness / 2
        k, iu, iv = k[inside], ((u[inside] - u0) / coarse).astype(int), ((v[inside] - v0) / coarse).astype(int)
        counts = np.bincount(k, minlength=len(centres))
        slices = np.flatnonzero(counts >= min_slice_points)
        if len(slices) < 3:
            break
        images = np.zeros((len(centres), nu, nv), np.float32)
        np.add.at(images, (k, iu, iv), 1.)
        images = np.log1p(images[slices])          # dense surfaces must not dominate thin ones
        images -= images.mean(axis=(1, 2), keepdims=True)
        spectra = [np.fft.rfft2(image, s=(2 * nu, 2 * nv)) for image in images]

        def shifts(reference_of, window_u=mu, window_v=mv):
            du = np.full(len(centres), np.nan)
            dv = np.full(len(centres), np.nan)
            for index, j in enumerate(slices):
                ref = reference_of(index)
                if ref is None:
                    du[j] = dv[j] = 0.
                    continue
                corr = np.fft.irfft2(spectra[index] * np.conj(ref), s=(2 * nu, 2 * nv))
                su, sv, _ = _peak(corr, window_u, window_v)
                du[j], dv[j] = su * coarse, sv * coarse
            return du, dv

        # Two registrations: against the mean image of all slices (absolute, but the reference is
        # smeared while the axis is poor) and slice-to-neighbour, accumulated along the axis
        # (neighbours look almost identical, robust for large smooth misalignment such as a chord).
        mean = np.fft.rfft2(images.mean(axis=0), s=(2 * nu, 2 * nv))
        variants = {'mean_reference': shifts(lambda index: mean)}
        # Neighbouring slices can only move by the axis direction error times their distance; a wide
        # search window lets periodic cross-sections (equal girders, posts, sample lines) match one
        # period off. Window: 15 % of the slice spacing (about 8.5 degrees) plus one cell.
        reach = max(1, int(np.ceil(.15 * step / coarse)) + 1)
        chain_u, chain_v = shifts(lambda index: spectra[index - 1] if index else None, min(reach, mu), min(reach, mv))
        variants['neighbour_chain'] = (_accumulate(chain_u, centres, coarse), _accumulate(chain_v, centres, coarse))
        dense = np.linspace(0., station[-1], max(int(np.ceil(station[-1] / .25)) + 1, 3))
        entry = {'stage': 'slice_registration'}
        history.append(entry)
        trials = []
        for name, (du, dv) in variants.items():
            # The accumulated chain carries a random walk; model it stiffer than the absolute variant.
            stiff = knot * (3 if name == 'neighbour_chain' else 1)
            fits = [_smooth(centres, values - np.nanmedian(values), stiff) for values in (du, dv)]
            if fits[0] is None:
                continue
            shift_u = fits[0]['eval'](dense)
            shift_v = fits[1]['eval'](dense) if fits[1] is not None else np.zeros(len(dense))
            if max(np.max(np.abs(shift_u)), np.max(np.abs(shift_v))) < coarse / 2:
                continue
            # Step-size search: a full step can overshoot; keep the sharpest of 1, 1/2, 1/4 steps.
            for alpha in ((1., .5, .25) if score else (1.,)):
                candidate = _shifted(dense, alpha * shift_u, alpha * shift_v, path, station, frames)
                value = score(candidate) if score else np.inf
                trials.append((value, name, alpha, candidate, shift_u, shift_v))
        if not trials:
            entry.update(accepted=False, note='Residual shift below half the cell size')
            break
        value, name, alpha, candidate, shift_u, shift_v = max(trials, key=lambda item: item[0])
        entry.update(method=name, step_fraction=alpha,
                     max_lateral_correction_m=round(float(np.max(np.abs(alpha * shift_u))), 4),
                     max_vertical_correction_m=round(float(np.max(np.abs(alpha * shift_v))), 4))
        if score:
            entry['sharpness'] = round(value, 4)
            if value <= best + 1e-4:
                entry['accepted'] = False
                break
            best = value
        entry['accepted'] = True
        path = candidate
    return np.asarray(path, float), history


def _accumulate(steps, centres, cell):
    """Slice-to-neighbour shifts summed along the axis without drift.

    Summing raw neighbour shifts turns single false matches (posts, vegetation, traffic in one slice)
    into steps and small biases into a linear drift (a rotation of the whole axis) that the chain
    cannot tell from a real misalignment. Outlying steps are replaced by the median step, and the
    linear part of the sum is removed: rotation and offset are determined absolutely by the
    registration against the mean image; the chain contributes the curvature (e.g. chord on arc).
    """
    steps = np.asarray(steps, float)
    ok = np.isfinite(steps)
    if ok.sum() < 4:
        return np.where(ok, np.nancumsum(steps), np.nan)
    d = steps.copy()
    med = float(np.median(d[ok]))
    mad = 1.4826 * float(np.median(np.abs(d[ok] - med)))
    jump = ok & (np.abs(d - med) > max(4 * mad, cell / 2))
    d[jump] = med
    total = np.where(ok, np.nancumsum(d), np.nan)
    line = np.polyfit(centres[ok], total[ok], 1)
    return total - np.polyval(line, centres)


def _shifted(dense, du, dv, path, station, frames):
    """Axis moved by (du, dv) in its own frame at stations dense, thinned to <= 256 vertices."""
    new = to_world(dense, du, dv, path, station, frames)
    tolerance = .001
    out = simplify_path(new, tolerance)
    while len(out) > 256:
        tolerance *= 1.5
        out = simplify_path(new, tolerance)
    return out


def settings(path_length, start_m=None, end_m=None, slice_step=None, slice_thickness=None, cell_m=.02,
             consensus=.5, min_knot_spacing_m=10., simplify_m=.01):
    start = 0. if start_m is None else float(start_m)
    end = path_length if end_m is None else float(end_m)
    if not (np.isfinite(start) and np.isfinite(end) and -50 <= start < end <= path_length + 50):
        raise ValueError('start_m/end_m: stations (3D arc length) with start_m < end_m; up to 50 m beyond the axis ends.')
    cell = float(cell_m)
    if not np.isfinite(cell) or not .005 <= cell <= .2:
        raise ValueError('cell_m: 0.005 to 0.2 m.')
    consensus = float(consensus)
    if not .1 <= consensus <= .95:
        raise ValueError('consensus: 0.1 to 0.95 (share of slices in which a cell must be occupied).')
    span = end - start
    step = float(slice_step) if slice_step else float(np.clip(span / 150, .1, 1.))
    if not np.isfinite(step) or not .02 <= step <= 20:
        raise ValueError('slice_step: 0.02 to 20 m.')
    step = max(step, span / MAX_SLICES)
    thickness = float(slice_thickness) if slice_thickness else min(step, .08)
    if not np.isfinite(thickness) or not .005 <= thickness <= step + 1e-9:
        raise ValueError('slice_thickness: 0.005 m to slice_step.')
    knot = float(min_knot_spacing_m)
    if not np.isfinite(knot) or not 1 <= knot <= 1000:
        raise ValueError('min_knot_spacing_m: 1 to 1000 m.')
    simplify = float(simplify_m)
    if not np.isfinite(simplify) or not .001 <= simplify <= .1:
        raise ValueError('simplify_m: 0.001 to 0.1 m.')
    return {'start': start, 'end': end, 'cell': cell, 'consensus': consensus, 'step': step,
            'thickness': thickness, 'knot': knot, 'simplify': simplify}


def check_ranges(u_range, v_range):
    ranges = {}
    for key, given in (('u', u_range), ('v', v_range)):
        if given is not None:
            given = [float(x) for x in given]
            if len(given) != 2 or not given[0] < given[1] or given[1] - given[0] > 60:
                raise ValueError(f'{key}_range: [min,max] in metres, span up to 60 m.')
            ranges[key] = given
    return ranges


def stack(blocks, path, ranges, up=None, refine_axis=True, max_iterations=5, min_slice_points=30, profile=None, **options):
    """Full method on a block iterator; returns the JSON result plus internals for rendering (key '_analysis')."""
    path, station, frames = axis(path, up)
    cfg = settings(float(station[-1]), **options)
    start, end, cell = cfg['start'], cfg['end'], cfg['cell']
    while np.ceil((ranges['u'][1] - ranges['u'][0]) / cell) * np.ceil((ranges['v'][1] - ranges['v'][0]) / cell) > MAX_CELLS:
        cell *= 1.25
    margin = .6 if refine_axis else 0.
    P, total, sampled = corridor(blocks, path, station, frames, (start - margin, end + margin),
                                 [ranges['u'][0] - margin, ranges['u'][1] + margin],
                                 [ranges['v'][0] - margin, ranges['v'][1] + margin])
    if len(P) < 200:
        raise ValueError('Too few source points in the axis corridor; check the axis, stations or u_range/v_range.')
    args = (start, end, ranges, cell, cfg['consensus'], cfg['step'], cfg['thickness'], min_slice_points,
            cfg['simplify'], cfg['knot'])
    history = []

    def score(candidate):
        return sharpness(P, candidate, up, start, end, ranges, cfg['step'], cfg['thickness'], cell)

    input_sharpness = score(path)
    current = input_sharpness
    if refine_axis:
        path, history = prealign(P, path, up, start, end, ranges, cfg['step'], cfg['thickness'], min_slice_points,
                                 cfg['knot'], cell, iterations=int(np.clip(max_iterations, 1, 8)), score=score)
        current = score(path)
    result_analysis = analyse(P, path, up, *args)
    if refine_axis:
        for _ in range(int(np.clip(max_iterations, 1, 8))):
            make_path, shift_u, shift_v = corrected_path(result_analysis, start, end)
            entry = {'stage': 'feature_lines', 'max_lateral_correction_m': round(shift_u, 4),
                     'max_vertical_correction_m': round(shift_v, 4)}
            history.append(entry)
            if max(shift_u, shift_v) < cell / 4:
                entry['accepted'] = False
                break
            new_path = None
            for alpha in (1., .5, .25):
                candidate = make_path(alpha)
                value = score(candidate)
                if value > current + 1e-4:
                    new_path, current = candidate, value
                    entry.update(step_fraction=alpha, sharpness=round(value, 4))
                    break
            entry['accepted'] = new_path is not None
            if new_path is None:
                break
            result_analysis = analyse(P, new_path, up, *args)
    a = result_analysis
    st, step = a['st'], cfg['step']
    tol = max(2 * cell, .02)

    reasons = []
    for name, values in (('lateral_shift', a['centre_dev']), ('width_change', a['width_dev']),
                         ('height_offset', a['dv_dev']), ('surface_shape', a['rms'])):
        med, mad = _robust(values)
        if name == 'surface_shape':
            bad = np.isfinite(values) & (values > max(med + 4 * mad, 2 * tol))
        else:
            bad = np.isfinite(values) & (np.abs(values) > max(4 * mad, tol))
        for lo, hi in _runs(bad, st, step * 1.6):
            reasons.append({'station_m': [round(lo - step / 2, 3), round(hi + step / 2, 3)], 'type': name,
                            'max_m': round(float(np.nanmax(np.abs(values[bad & (st >= lo) & (st <= hi)]))), 4)})
    reasons.sort(key=lambda r: r['station_m'][0])

    warnings = []
    accepted = [h for h in history if h.get('accepted', True)]
    if accepted and accepted[0]['max_lateral_correction_m'] > tol:
        warnings.append(f"The input axis was up to {accepted[0]['max_lateral_correction_m']:.3f} m laterally off the position "
                        "that all tracked element edges show together (e.g. a straight chord on a curved bridge). "
                        "Use refined_path; a profile from the input axis would be smeared.")
    if accepted and accepted[0]['max_vertical_correction_m'] > tol:
        warnings.append(f"Height/gradient of the input axis deviated by up to {accepted[0]['max_vertical_correction_m']:.3f} m; use refined_path.")
    for item in a['features']:
        if item.get('du_peak_to_peak_m', 0) > tol:
            warnings.append(f"{item['name']} (u={item['consensus_uv'][0]:.2f}) drifts by {item['du_peak_to_peak_m']:.3f} m "
                            "relative to the axis: not axis-parallel (widening, cap/edge follows another line) "
                            "or the axis does not fit yet; world_line_xyz shows the measured course.")
    if not refine_axis and np.nanmax(a['centre_dev']) - np.nanmin(a['centre_dev']) > tol:
        warnings.append('Element edges shift along the axis: the axis does not follow the element (curve?).')

    result = {
        'axis': {'input_vertex_count': len(path), 'path_length_m': float(a['station'][-1]),
                 'frame': 'identical to build_profile_part(path): u=unit(up x t) lateral, v=t x u, station = 3D arc length',
                 'refined': bool(refine_axis), 'refinement_history': history,
                 'overlay_sharpness': {'input_axis': round(input_sharpness, 4), 'result_axis': round(current, 4),
                                       'meaning': 'sum(f^2)/sum(f) of the cell occupancy over all slices: higher = slices '
                                                  'more congruent. Compares axes objectively within the same corridor.'}},
        'station_range_m': [start, end], 'slice_step_m': step, 'slice_thickness_m': cfg['thickness'],
        'slices_total': int(a['slices_total']), 'slices_used': int(a['n_valid']),
        'median_points_per_slice': float(np.median(a['points_per_slice'])),
        'cell_m': cell, 'consensus': cfg['consensus'], 'u_range_m': ranges['u'], 'v_range_m': ranges['v'],
        'source': {'corridor_point_count': int(total), 'used_point_count': int(len(P)), 'sampled': bool(sampled)},
        'groups': a['groups'],
        'feature_lines': [{k: v for k, v in f.items() if k != 'series'} for f in a['features']],
        'deviating_station_ranges': reasons[:40], 'warnings': warnings[:12],
        'slices': {'station_m': np.round(st, 3).tolist(), 'points': a['points_per_slice'].astype(int).tolist(),
                   'left_edge_u_m': np.round(a['edges'][:, 0], 4).tolist(),
                   'right_edge_u_m': np.round(a['edges'][:, 1], 4).tolist(),
                   'lateral_shift_m': np.round(a['centre_dev'], 4).tolist(),
                   'width_change_m': np.round(a['width_dev'], 4).tolist(),
                   'height_offset_m': np.round(a['dv_dev'], 4).tolist(),
                   'top_surface_rms_m': np.round(a['rms'], 4).tolist()},
    }
    if refine_axis:
        result['refined_path'] = np.round(a['path'], 5).tolist()
        result['refined_path_vertex_count'] = len(a['path'])
        quality = path_quality(a['path'])
        result['refined_path_quality'] = quality
        if quality.get('deflection_sign_changes', 0) or quality.get('max_deflection_deg', 0) > .5:
            warnings.append(f"refined_path has kinks of up to {quality['max_deflection_deg']:.2f} degrees and "
                            f"{quality.get('deflection_sign_changes', 0)} direction changes (freely smoothed correction). "
                            "Regularise before building: fit_alignment_elements with line_points = feature_lines[..].world_line_xyz "
                            "of axis-parallel edges (small du_peak_to_peak_m) and lateral_offset_m to the axis; compare the element axis "
                            "against refined_path with section_stack(refine_axis=false) (overlay_sharpness).")
            result['warnings'] = warnings[:12]
    if profile is not None:
        result['profile_check'] = profile_check(a, profile, step, tol)
    result['overlays'] = overlays(a, refine_axis)
    result['_analysis'] = a
    # Internal: overlay sharpness of another axis over a station window in the same corridor.
    result['_score'] = lambda candidate, lo, hi: sharpness(P, candidate, up, lo, hi, ranges, cfg['step'],
                                                           cfg['thickness'], cell)
    return result


def profile_check(a, profile, step, tol):
    rings = profile_rings(profile)
    u, v, j_of = a['suv']
    allp = np.vstack(rings)
    lo, hi = allp.min(axis=0) - .25, allp.max(axis=0) + .25
    box = (u >= lo[0]) & (u <= hi[0]) & (v >= lo[1]) & (v <= hi[1])
    uu, vv, jj = u[box], v[box], j_of[box]
    dist = boundary_distance(uu, vv, rings)
    inside = inside_polygon(uu, vv, rings)
    near = inside | (dist <= .25)
    dist = np.where(inside, -dist, dist)[near]
    jj = jj[near]
    st = a['st']
    per = np.full((len(st), 2), np.nan)
    for j in range(len(st)):
        d = np.abs(dist[jj == j])
        if len(d):
            per[j] = np.sqrt(np.mean(d ** 2)), np.quantile(d, .95)
    g0 = a['groups'][0]['columns']
    cu, ct = np.asarray(g0['u_m']), np.asarray(g0['top_v_m'])
    span = (cu >= allp[:, 0].min()) & (cu <= allp[:, 0].max())
    off = boundary_distance(cu[span], ct[span], rings) if span.any() else np.array([])
    worst = np.argsort(-off)[:8]
    bad = per[:, 0] > np.nanmedian(per[:, 0]) + max(3 * _robust(per[:, 0])[1], tol / 2)
    return {
        'rms_m': float(np.sqrt(np.mean(dist ** 2))) if len(dist) else None,
        'p95_abs_m': float(np.quantile(np.abs(dist), .95)) if len(dist) else None,
        'outside_share': float(np.mean(dist > tol / 2)) if len(dist) else None, 'points': int(len(dist)),
        'per_slice': {'station_m': np.round(st, 3).tolist(), 'rms_m': np.round(per[:, 0], 4).tolist(),
                      'p95_m': np.round(per[:, 1], 4).tolist()},
        'worse_station_ranges_m': [[round(x - step / 2, 3), round(y + step / 2, 3)] for x, y in _runs(bad, st, step * 1.6)][:20],
        'consensus_top_vs_profile_worst': [{'u_m': float(cu[span][i]), 'consensus_top_v_m': float(ct[span][i]),
                                            'distance_to_profile_m': float(off[i])} for i in worst],
        'note': 'Points within 0.25 m around the profile; negative distances lie inside the profile. Elevated stations = ends, '
                'cross-section changes or axis deviation (curve). Correct profile corners at consensus_top_vs_profile_worst.'}


def overlays(a, refined):
    def segments(points):
        p = np.asarray(points, float)
        return np.stack([p[:-1], p[1:]], axis=1).reshape(-1, 3).tolist() if len(p) > 1 else []
    out = []
    if refined:
        out.append({'kind': 'lines', 'label': 'Section stack: axis from all slices', 'vertices': segments(a['path'])})
    for feature in a['features'][:20]:
        out.append({'kind': 'lines', 'label': 'Tracked ' + feature['name'], 'vertices': segments(feature['world_line_xyz'])})
    return [o for o in out if o['vertices']]


def plugin_main(parameters, points, iter_point_blocks):
    """Laboratory entry. parameters: {path (required), up?, start_m?, end_m?, slice_step?, slice_thickness?,
    cell_m?, consensus?, u_range?, v_range?, profile?, refine_axis?, max_iterations?, min_knot_spacing_m?,
    simplify_m?, min_slice_points?}. Without u_range/v_range the corridor follows the supplied
    points (region/selection sample). Run WITHOUT selection_id to read full-density source blocks."""
    p = dict(parameters or {})
    if 'path' not in p:
        raise ValueError('parameters.path is missing (measured axis, e.g. the derive_alignment path).')
    path, station, frames = axis(p['path'], p.get('up'))
    ranges = check_ranges(p.get('u_range'), p.get('v_range'))
    cfg = settings(float(station[-1]), p.get('start_m'), p.get('end_m'))
    if len(ranges) < 2:
        if p.get('profile') is not None:
            allp = np.vstack(profile_rings(p['profile']))
            ranges.setdefault('u', [float(allp[:, 0].min() - .5), float(allp[:, 0].max() + .5)])
            ranges.setdefault('v', [float(allp[:, 1].min() - .5), float(allp[:, 1].max() + .5)])
        else:
            for key, value in ranges_from_points(points, path, station, frames, cfg['start'], cfg['end']).items():
                ranges.setdefault(key, value)
    options = {key: p[key] for key in ('start_m', 'end_m', 'slice_step', 'slice_thickness', 'cell_m', 'consensus',
                                        'min_knot_spacing_m', 'simplify_m') if p.get(key) is not None}
    out = stack(iter_point_blocks(), path, ranges, up=p.get('up'), refine_axis=bool(p.get('refine_axis', True)),
                max_iterations=int(p.get('max_iterations', 5)), min_slice_points=int(p.get('min_slice_points', 30)),
                profile=p.get('profile'), **options)
    out.pop('_analysis')
    out.pop('_score', None)
    return out


if __name__ == '__experiment__':
    result = plugin_main(parameters, points, iter_point_blocks)  # noqa: F821 (laboratory scope)
