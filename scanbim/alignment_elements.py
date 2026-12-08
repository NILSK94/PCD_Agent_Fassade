"""Alignment from road design elements (Trassierungselemente) instead of a free smooth curve.

A road or bridge axis is designed from a few elements with a continuous tangent:

* plan (horizontal alignment, 'lageplan'): tangent/straight ('gerade', curvature 0), circular arc
  ('bogen', constant curvature 1/R) and clothoid transition curve ('klothoide', curvature linear in
  the station, A^2 = L / |delta kappa|, A^2 = R * L from or to a straight),
* vertical (vertical alignment, 'hoehenplan'): constant gradient ('gerade') and vertical curve
  ('ausrundung', quadratic parabola, z'' = 1/H; H > 0 sag, H < 0 crest).

A free spline through measured station centres follows scan shadow, caps and joints and lets
the curvature change sign inside a straight or an arc. Here the axis is a chain of such elements:
the tangent is continuous by construction, the curvature only changes where an element changes
(continuous through a clothoid, a jump at straight->arc or arc->arc as allowed for old or
constrained alignments). Element lengths, radii and clothoid parameters are fitted by robust
least squares to the measured lateral centres and elevations per station.

Steps
1. Measured stations: points projected on a measured reference (derive_alignment), per station
   the lateral centre (one-sided occlusion corrected from the reliable edge) and the elevation,
   as world positions.
2. Curvature diagram ('kruemmungsbild'): local weighted quadratic fits give kappa(s) with its
   standard error; constant stretches indicate arcs/straights, linear stretches clothoids.
3. Element fit for a given hypothesis sequence, or automatic comparison of the usual sequences
   with a BIC that counts correlated station residuals only once (effective sample size).
4. Checks from the setting-out formulas: versine (chord height) h = R - sqrt(R^2 - (s/2)^2) of every arc,
   measured against the station centres, point of tangent intersection (TS), tangent length T = R tan(a/2);
   vertical tangent intersection, T = |H dg| / 2 and the external ordinate f = T^2 / (2|H|).

The result is a measured hypothesis; candidates, residual runs and continuity are reported so the
choice of the sequence stays checkable.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import alignment as _al
from .sections import _points
from .stack_core import path_quality, robust_fit as _robust_fit

PLAN = {'gerade': 'gerade', 'line': 'gerade', 'straight': 'gerade', 'g': 'gerade',
        'bogen': 'bogen', 'kreisbogen': 'bogen', 'arc': 'bogen', 'circulararc': 'bogen', 'b': 'bogen',
        'klothoide': 'klothoide', 'clothoid': 'klothoide', 'uebergangsbogen': 'klothoide', 'k': 'klothoide'}
VERTICAL = {'gerade': 'gerade', 'line': 'gerade', 'constantgradient': 'gerade', 'g': 'gerade',
            'ausrundung': 'ausrundung', 'kuppe': 'ausrundung', 'wanne': 'ausrundung', 'parabel': 'ausrundung',
            'parabolicarc': 'ausrundung', 'a': 'ausrundung'}
PLAN_CANDIDATES = [('gerade',), ('bogen',), ('klothoide',), ('gerade', 'bogen'), ('bogen', 'gerade'),
                   ('gerade', 'klothoide'), ('klothoide', 'gerade'), ('klothoide', 'bogen'), ('bogen', 'klothoide'),
                   ('bogen', 'bogen'), ('gerade', 'bogen', 'gerade'), ('gerade', 'klothoide', 'bogen'),
                   ('bogen', 'klothoide', 'gerade'), ('bogen', 'klothoide', 'bogen'),
                   ('gerade', 'klothoide', 'bogen', 'klothoide', 'gerade')]
VERTICAL_CANDIDATES = [('gerade',), ('ausrundung',), ('gerade', 'ausrundung'), ('ausrundung', 'gerade'),
                       ('ausrundung', 'ausrundung'), ('gerade', 'ausrundung', 'gerade'),
                       ('ausrundung', 'gerade', 'ausrundung')]
DS = .05  # integration step of the plan chain, metres


# ---------------------------------------------------------------- element chains
def _normalise(sequence, names, kind):
    if isinstance(sequence, str):
        sequence = [part for part in sequence.replace('-', ',').replace('>', ',').split(',') if part.strip()]
    out = []
    for item in sequence:
        key = str(item).strip().lower().replace('ü', 'ue').replace('ä', 'ae').replace('ö', 'oe').replace('_', '').replace(' ', '')
        if key not in names:
            raise ValueError(f'{kind}: unknown element {item!r}; allowed: {sorted(set(names.values()))}.')
        out.append(names[key])
    if not 1 <= len(out) <= 7:
        raise ValueError(f'{kind}: 1 to 7 elements.')
    return tuple(out)


def _curvature_layout(types):
    """Per element (start, end) curvature spec: None = 0, int = index of a free curvature value.

    Arcs own one value; a clothoid takes the curvature of the neighbouring straight/arc and owns a
    free value only at a chain end or between two clothoids (reverse/apex clothoid).
    """
    count = 0
    arc = {}
    for i, t in enumerate(types):
        if t == 'bogen':
            arc[i] = count
            count += 1
    layout, shared = [], {}
    for i, t in enumerate(types):
        if t == 'gerade':
            layout.append((None, None))
        elif t == 'bogen':
            layout.append((arc[i], arc[i]))
        else:
            if i == 0:
                a = count
                count += 1
            elif types[i - 1] == 'gerade':
                a = None
            elif types[i - 1] == 'bogen':
                a = arc[i - 1]
            else:
                a = shared[i - 1]
            if i == len(types) - 1:
                b = count
                count += 1
            elif types[i + 1] == 'gerade':
                b = None
            elif types[i + 1] == 'bogen':
                b = arc[i + 1]
            else:
                b = shared[i] = count
                count += 1
            layout.append((a, b))
    return layout, count


def _lengths(u, total, minimum):
    if not len(u):
        return np.array([total])
    e = np.exp(np.r_[0., u] - np.max(np.r_[0., u]))
    return minimum + (total - minimum * len(e)) * e / e.sum()


def _ends(layout, kappas):
    return np.array([[0. if a is None else kappas[a], 0. if b is None else kappas[b]] for a, b in layout])


_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(3)


def _plan_chain(origin, theta0, lengths, ends, ds=DS):
    """Chain vertices: station, xy, bearing, curvature; tangent continuous by construction.

    Cells end exactly on element boundaries; inside one element the bearing is a quadratic
    polynomial, so 3-point Gauss-Legendre integration of (cos, sin) is accurate to ~ (k ds)^6 per
    cell and the chain is a smooth function of the element parameters.
    """
    lengths = np.asarray(lengths, float)
    bounds = np.r_[0., np.cumsum(lengths)]
    counts = np.maximum(np.ceil(lengths / ds).astype(int), 1)
    element = np.repeat(np.arange(len(lengths)), counts)
    first = np.r_[0, np.cumsum(counts)[:-1]]
    local = (np.arange(int(counts.sum())) - first[element]) / counts[element]   # cell start as fraction of element
    width = (lengths / counts)[element]
    ka, kb = ends[element, 0], ends[element, 1]
    grad = (kb - ka) / lengths[element]
    theta_start = theta0 + np.r_[0., np.cumsum((ends[:, 0] + ends[:, 1]) / 2 * lengths)]
    t0 = local * lengths[element]

    def theta_at(t):
        return theta_start[element][:, None] + ka[:, None] * t + grad[:, None] * t * t / 2 if t.ndim == 2 else             theta_start[element] + ka * t + grad * t * t / 2

    nodes = t0[:, None] + (width[:, None] / 2) * (_GAUSS_X[None, :] + 1)
    th = theta_at(nodes)
    step = np.column_stack(((np.cos(th) * _GAUSS_W).sum(axis=1), (np.sin(th) * _GAUSS_W).sum(axis=1))) * (width / 2)[:, None]
    xy = origin + np.vstack([[0., 0.], np.cumsum(step, axis=0)])
    s = np.r_[bounds[element] + t0, bounds[-1]]
    theta = np.r_[theta_at(t0), theta_start[-1]]
    kappa = np.r_[ka + grad * t0, ends[-1, 1]]
    return s, xy, theta, kappa, bounds


def _project_chain(points, s, xy, theta):
    """Station and signed lateral (left positive) offset of points to a dense chain, ends extended."""
    _, i = cKDTree(xy).query(points)
    t = np.column_stack((np.cos(theta[i]), np.sin(theta[i])))
    d = points - xy[i]
    along = np.einsum('ij,ij->i', d, t)
    return s[i] + along, t[:, 0] * d[:, 1] - t[:, 1] * d[:, 0]


def _lateral_fast(points, s, xy, theta, kappa, guess):
    """Lateral offsets to a uniformly sampled chain, starting from station guesses (updated in place).

    The nearest grid vertex comes from the station guess instead of a KD-tree; the local curve is
    X(s_k + a) ~ X_k + T_k a + N_k kappa_k a^2 / 2, so lateral = N_k.(P - X_k) - kappa_k a^2 / 2 with
    |a| <= ds/2 (error kappa' a^3 / 6). Two index corrections cover moves of the chain between calls.
    """
    mid = (s[1:] + s[:-1]) / 2

    def nearest(x):
        return np.searchsorted(mid, x)

    k = nearest(guess)
    for _ in range(3):
        d = points - xy[k]
        c, sn = np.cos(theta[k]), np.sin(theta[k])
        a = d[:, 0] * c + d[:, 1] * sn
        k_new = nearest(s[k] + a)
        if np.array_equal(k_new, k):
            break
        k = k_new
        d = points - xy[k]
        c, sn = np.cos(theta[k]), np.sin(theta[k])
        a = d[:, 0] * c + d[:, 1] * sn
    inside = (k > 0) & (k < len(s) - 1)
    guess[:] = s[k] + a
    return c * d[:, 1] - sn * d[:, 0] - np.where(inside, kappa[k] * a * a / 2, 0.)


def _vertical_profile(z0, g0, lengths, curv, h):
    """z(h) of a chain of constant-gradient lines and parabolic roundings (z'' = curv)."""
    bounds = np.r_[0., np.cumsum(lengths)]
    zs, gs = [z0], [g0]
    for L, c in zip(lengths, curv):
        zs.append(zs[-1] + gs[-1] * L + c * L * L / 2)
        gs.append(gs[-1] + c * L)
    i = np.clip(np.searchsorted(bounds, h, side='right') - 1, 0, len(lengths) - 1)
    t = h - bounds[i]
    zs, gs = np.asarray(zs), np.asarray(gs)
    c = np.asarray(curv)[i]
    # Beyond the chain the end gradient continues (no extrapolated rounding).
    t_in = np.clip(t, 0, np.asarray(lengths)[i])
    z = zs[i] + gs[i] * t_in + c * t_in * t_in / 2 + (gs[i] + c * t_in) * (t - t_in)
    return z, gs[i] + c * t_in, bounds, zs, gs


# ---------------------------------------------------------------- measurement
def measure(scene, selection_id=None, region=None, path=None, station_step=None, elevation='top',
            sample_limit=200000, min_bin_points=30, min_knot_spacing_m=10.):
    """Measured station centres (world XY), elevations and weights along a measured reference."""
    ref = _al.derive_alignment(scene, selection_id=selection_id, region=region, path=path, station_step=station_step,
                               elevation=elevation, sample_limit=sample_limit, min_bin_points=min_bin_points,
                               min_knot_spacing_m=min_knot_spacing_m)
    points, *_ = _points(scene, region, None, None, selection_id, sample_limit)
    step = ref['bins']['station_step_m']
    line = np.asarray(ref['path'], float)[:, :2]
    dense, _ = _al._resample(line, min(step / 4, .25))
    station, lateral = _al._project(points[:, :2], dense)
    around = _al._surroundings(scene, points) if elevation == 'top' else None
    outside = None if around is None else (*_al._project(around[:, :2], dense), around[:, 2])
    rows, _ = _al._bins(station, lateral, points[:, 2], step, min_bin_points, elevation, min_knot_spacing_m, outside)
    if outside is not None:
        rows = _physical_edges(rows, outside, step, min_knot_spacing_m)
    if len(rows) < 4:
        raise ValueError('Too few occupied stations for an element fit.')
    s_line = _al._arc(dense)
    tangent = np.gradient(dense, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    base = _al._along(dense, s_line, rows[:, 0])
    t = np.column_stack([np.interp(rows[:, 0], s_line, tangent[:, k]) for k in range(2)])
    t /= np.linalg.norm(t, axis=1)[:, None]
    centre = base + np.column_stack((-t[:, 1], t[:, 0])) * rows[:, 1][:, None]
    normal = np.column_stack((-t[:, 1], t[:, 0]))
    base_weight = np.sqrt(rows[:, 4] / np.median(rows[:, 4]))
    weight = base_weight * np.select([rows[:, 7] == 1, rows[:, 7] == 2], [.7, .1], 1.)
    lo, hi = np.quantile(station, [.001, .999])
    start = _al._along(dense, s_line, np.array([lo]))[0]
    t0 = _al._along(dense, s_line, np.array([lo + .5]))[0] - start
    n0 = np.array([-t0[1], t0[0]]) / max(np.linalg.norm(t0), 1e-12)
    # Edges named in the measuring direction: kante_links = left of travel (larger lateral offset).
    edges = {'kante_links': (base + normal * rows[:, 6][:, None], rows[:, 9], rows[:, 6]),
             'kante_rechts': (base + normal * rows[:, 5][:, None], rows[:, 8], rows[:, 5])}
    return {'reference': ref, 'xy': centre, 'z': rows[:, 2], 'weight': weight, 'flag': rows[:, 7].astype(int),
            'width': rows[:, 3], 'step': step, 'start': start, 'bearing0': float(np.arctan2(t0[1], t0[0])),
            'length': float(hi - lo), 'points': points, 'edges': edges, 'base_weight': base_weight, 'normal0': n0,
            'line_id': np.zeros(len(rows), int), 'clipped': rows[:, 10:12].astype(bool), 'clip_notice': _al.clip_notice(rows)}


def _physical_edges(rows, outside, step, knot_spacing, cell=.2, gap=2, reach=8.):
    """Deck edges from the FULL cloud around the selection: first gap at deck height going outward.

    A selection (straight box on a curved deck, hand crop) can cut the deck; its border is then
    measured as the edge. Here the selection only supplies the station, the running-surface height
    and the centre guess. In the full-cloud points of the station at deck height (h - 0.8 .. h + 0.4)
    the edge is the last occupied lateral cell before `gap` empty cells, searched outward from the
    centre up to the selection edge + `reach`. Without a gap (terrain, approach road, wing wall at
    deck height) the edge stays flagged as not physical.
    """
    o_station, o_lateral, o_z = outside
    rows = rows.copy()
    order = np.argsort(o_station)
    o_station, o_lateral, o_z = o_station[order], o_lateral[order], o_z[order]
    for i, row in enumerate(rows):
        s0, centre, height, low, high = row[0], row[1], row[2], row[5], row[6]
        a, b = np.searchsorted(o_station, [s0 - step / 2, s0 + step / 2])
        t_o = o_lateral[a:b][(o_z[a:b] >= height - .8) & (o_z[a:b] <= height + .4)]
        found = []
        for sign, edge, limit in ((-1., low, abs(low - centre) + reach), (1., high, abs(high - centre) + reach)):
            d = sign * (t_o - centre)
            d = d[(d >= 0) & (d <= limit)]
            if len(d) < 10:
                found.append(None)
                continue
            n_cells = int(limit / cell)              # only whole cells inside the searched range
            counts = np.bincount((d / cell).astype(int), minlength=n_cells + 1)[:n_cells]
            # Deck cells are dense; sparse vegetation or posts beside the edge must not bridge the gap.
            inner = counts[:max(int(.5 * abs(edge - centre) / cell), 1)]
            level = float(np.median(inner[inner > 0])) if np.any(inner > 0) else 1.
            occupied = counts >= max(1., .15 * level)
            empty_run, last, free = 0, None, False
            for k, filled in enumerate(occupied):
                if filled:
                    last, empty_run = k, 0
                else:
                    empty_run += 1
                    if empty_run >= gap and last is not None and (last + 1) * cell >= .5 * abs(edge - centre):
                        free = True
                        break
            if not free:
                last = None                      # no gap inside the searched range: not a free edge
            if last is None:
                found.append(None)
                continue
            # Refine within the outermost occupied cells: robust extreme of the actual points.
            outer = d[(d < (last + 1) * cell) & (d >= (last + 1) * cell - .5)]
            reach_d = float(np.quantile(outer, .98)) if len(outer) >= 3 else (last + 1) * cell
            found.append(centre + sign * reach_d)
        for column, clip_column, value in ((5, 10, found[0]), (6, 11, found[1])):
            if value is None:
                rows[i, clip_column] = 1.
            else:
                rows[i, column], rows[i, clip_column] = value, 0.
        rows[i, 1] = (rows[i, 5] + rows[i, 6]) / 2
        rows[i, 3] = rows[i, 6] - rows[i, 5]
    return _al._one_sided(rows, knot_spacing)


def _edge_observation(m, which):
    """Station observation along one deck edge instead of the centre."""
    xy, bad, lateral = m['edges'][which]
    edge = dict(m)
    good = lateral[bad == 0] if (bad == 0).sum() > 4 else lateral
    noise = float(np.median(np.abs(np.diff(good, 2)))) / np.sqrt(6) * 1.4826 if len(good) > 3 else .005
    edge.update(xy=xy, weight=m['base_weight'] * np.where(bad > 0, .1, 1.), flag=(bad > 0).astype(int),
                start=m['start'] + m['normal0'] * float(np.median(lateral)), noise=noise)
    return edge


def _taper(m):
    """Robust change of the deck width along the measured length (widening/narrowing), metres."""
    width, s = m['width'], np.r_[0., np.cumsum(np.linalg.norm(np.diff(m['xy'], axis=0), axis=1))]
    physical = ~m['clipped'].any(axis=1)
    width, s = width[physical], s[physical]
    if len(width) < 6:
        return 0.
    # Theil-Sen slope: a real widening is a sustained trend; single stations where an edge runs
    # into a railing, cornice or embankment must not create one.
    i, j = np.triu_indices(len(s), 1)
    ok = s[j] - s[i] > 1e-6
    slope = float(np.median((width[j] - width[i])[ok] / (s[j] - s[i])[ok]))
    return abs(slope) * float(s[-1] - s[0])


def curvature_diagram(xy, weight, window):
    """Curvature diagram: kappa, standard error and bearing per station from local quadratic fits."""
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    out = []
    for i in range(len(xy)):
        near = np.flatnonzero(np.abs(s - s[i]) <= window / 2)
        if len(near) < 5:
            out.append((s[i], np.nan, np.nan, np.nan))
            continue
        a, b = xy[near[0]], xy[near[-1]]
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        n = np.array([-d[1], d[0]])
        x, y = (xy[near] - xy[i]) @ d, (xy[near] - xy[i]) @ n
        w = weight[near]
        A = np.column_stack((np.ones_like(x), x, x * x)) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
        dof = max(len(x) - 3, 1)
        sigma2 = float(np.sum(w * (y - np.column_stack((np.ones_like(x), x, x * x)) @ coef) ** 2) / dof / np.mean(w))
        cov = sigma2 * np.linalg.pinv(A.T @ A / np.mean(w))
        slope = coef[1]
        kappa = 2 * coef[2] / (1 + slope ** 2) ** 1.5
        out.append((s[i], kappa, 2 * np.sqrt(max(cov[2, 2], 0.)), np.arctan2(d[1], d[0]) + np.arctan(slope)))
    return np.asarray(out, float)


# ---------------------------------------------------------------- fits
class _PlanModel:
    def __init__(self, types, total, minimum, start, bearing0):
        self.types, self.total, self.minimum = types, total, minimum
        self.layout, self.n_kappa = _curvature_layout(types)
        self.start = np.asarray(start, float)
        self.normal = np.array([-np.sin(bearing0), np.cos(bearing0)])
        self.bearing0 = bearing0
        self.n_len = len(types) - 1

    def unpack(self, p):
        d0, dtheta = p[0], p[1]
        u = p[2:2 + self.n_len]
        kappas = p[2 + self.n_len:]
        return (self.start + self.normal * d0, self.bearing0 + dtheta,
                _lengths(u, self.total, self.minimum), _ends(self.layout, kappas))

    def chain(self, p, ds=DS):
        return _plan_chain(*self.unpack(p), ds=ds)

    @property
    def size(self):
        return 2 + self.n_len + self.n_kappa


def _kappa_init(model, s_meas, kappa_meas, sigma, rng, starts=12):
    """Lengths and curvatures from the curvature diagram (multi-start, cheap)."""
    ok = np.isfinite(kappa_meas)
    s_k, k_k = s_meas[ok], kappa_meas[ok]
    w = 1 / np.maximum(sigma[ok], np.nanmedian(sigma[ok]) * .3 if ok.any() else 1e-4)
    if len(s_k) < 3:
        return [np.zeros(model.size)]

    def kappa_at(p, x):
        lengths = _lengths(p[:model.n_len], model.total, model.minimum)
        ends = _ends(model.layout, p[model.n_len:])
        bounds = np.r_[0., np.cumsum(lengths)]
        i = np.clip(np.searchsorted(bounds, x, side='right') - 1, 0, len(lengths) - 1)
        return ends[i, 0] + (ends[i, 1] - ends[i, 0]) * (x - bounds[i]) / lengths[i]

    results = []
    k_mean = float(np.median(k_k))
    for trial in range(starts):
        u0 = np.zeros(model.n_len) if trial == 0 else rng.normal(0, 1, model.n_len)
        p0 = np.r_[u0, np.full(model.n_kappa, k_mean)]
        try:
            fit = least_squares(lambda p: (kappa_at(p, s_k) - k_k) * w, p0, loss='soft_l1', max_nfev=400)
        except ValueError:
            continue
        results.append((fit.cost, fit.x))
    results.sort(key=lambda item: item[0])
    return [np.r_[0., 0., x] for _, x in results[:2]] or [np.zeros(model.size)]


def fit_plan(types, xy, weight, s_meas, kappa, sigma, total, minimum, start, bearing0, scale, line_id=None):
    """Chain fitted to observed positions; with several parallel lines each further line gets a
    constant lateral offset (offset curves keep a constant distance to the chain)."""
    model = _PlanModel(types, total, minimum, start, bearing0)
    line_id = np.zeros(len(xy), int) if line_id is None else np.asarray(line_id, int)
    n_extra = int(line_id.max())
    rng = np.random.default_rng(0)
    best = None
    s0, c0, t0, _, _ = model.chain(np.zeros(model.size))
    _, lat0 = _project_chain(xy, s0, c0, t0)
    offsets0 = np.array([np.median(lat0[line_id == j]) - np.median(lat0[line_id == 0]) for j in range(1, n_extra + 1)])

    def split(p):
        off = np.r_[0., p[model.size:]]
        return p[:model.size], off

    ds_fit = float(np.clip(total / 400, .1, .25))
    sw = np.sqrt(weight)
    for p0 in _kappa_init(model, s_meas, kappa, sigma, rng):
        s_i, c_i, t_i, _, _ = model.chain(p0[:model.size], ds=ds_fit)
        guess = _project_chain(xy, s_i, c_i, t_i)[0]

        def residual(p, guess=guess):
            # Fresh copy of the start guesses per call: the residual must be a deterministic
            # function of the parameters for the finite-difference Jacobian.
            chain_p, off = split(p)
            s, c, theta, k, _ = model.chain(chain_p, ds=ds_fit)
            return (_lateral_fast(xy, s, c, theta, k, guess.copy()) - off[line_id]) * sw
        try:
            fit = least_squares(residual, np.r_[p0, offsets0], loss='soft_l1', f_scale=scale, x_scale='jac', max_nfev=200,
                                ftol=1e-6, xtol=1e-7)
        except ValueError:
            continue
        if best is None or fit.cost < best.cost:
            best = fit
    chain_p, off = split(best.x)
    s, c, theta, k, bounds = model.chain(chain_p)
    _, lat = _project_chain(xy, s, c, theta)
    return {'types': types, 'model': model, 'p': chain_p, 'offsets': off, 'residual': lat - off[line_id],
            'k': model.size + n_extra}


def fit_vertical(types, h, z, weight, total, minimum, scale):
    n_len = len(types) - 1
    rounding = [i for i, t in enumerate(types) if t == 'ausrundung']

    def unpack(p):
        curv = np.zeros(len(types))
        curv[rounding] = p[2 + n_len:]
        return p[0], p[1], _lengths(p[2:2 + n_len], total, minimum), curv

    g_lin = np.polyfit(h, z, 1, w=np.sqrt(weight))
    c_quad = np.polyfit(h, z, 2, w=np.sqrt(weight))[0] * 2 if len(h) >= 4 else 0.
    best = None
    rng = np.random.default_rng(1)
    for trial in range(5 if n_len else 1):
        u0 = np.zeros(n_len) if trial == 0 else rng.normal(0, 1, n_len)
        p0 = np.r_[np.polyval(g_lin, 0.), g_lin[0], u0, np.full(len(rounding), c_quad * len(types))]
        try:
            fit = least_squares(lambda p: (_vertical_profile(*unpack(p), h)[0] - z) * np.sqrt(weight), p0,
                                loss='soft_l1', f_scale=scale, x_scale='jac', max_nfev=400)
        except ValueError:
            continue
        if best is None or fit.cost < best.cost:
            best = fit
    z0, g0, lengths, curv = unpack(best.x)
    return {'types': types, 'z0': z0, 'g0': g0, 'lengths': lengths, 'curv': curv,
            'residual': _vertical_profile(z0, g0, lengths, curv, h)[0] - z, 'k': 2 + n_len + len(rounding)}


def _lag1(r):
    r = r - np.mean(r)
    den = float(np.sum(r * r))
    return float(np.sum(r[1:] * r[:-1]) / den) if den > 0 and len(r) > 2 else 0.


MIN_RADIUS = 30.   # below this a fitted radius is no design element of a superstructure


def _implausible(fit):
    model = fit.get('model')
    if model is None:
        return False
    ends = model.unpack(fit['p'])[3]
    return bool(np.max(np.abs(ends)) > 1 / MIN_RADIUS)


def _rank(fits, weight):
    """BIC with an effective sample size: correlated station residuals count once per correlation length."""
    # Residuals are truncated at a common robust bound: a few stations with foreign points
    # (vegetation, posts, wing walls) must not decide between element sequences.
    n = len(weight)
    best = min(fits, key=lambda f: float(np.sum(weight * f['residual'] ** 2)))
    r = best['residual']
    bound = max(3 * 1.4826 * float(np.median(np.abs(r - np.median(r)))), .01)
    inlier = np.abs(r) <= bound
    rho = float(np.clip(_lag1(r[inlier]) if inlier.sum() > 3 else _lag1(r), 0., .95))
    n_eff = max(n * (1 - rho) / (1 + rho), 4.)
    for f in fits:
        clipped = np.minimum(f['residual'] ** 2, bound ** 2)
        rss = float(np.sum(weight * clipped) / np.mean(weight))
        f['rms_m'] = float(np.sqrt(rss / n))
        f['outlier_stations'] = int(np.sum(np.abs(f['residual']) > bound))
        f['bic'] = n_eff * np.log(max(rss / n, 1e-12)) + f['k'] * np.log(n_eff)
    for f in fits:
        f['implausible'] = _implausible(f)
    # Sequences with a radius below MIN_RADIUS (end effects, foreign points at a deck end) rank
    # behind every plausible one.
    fits.sort(key=lambda f: (f['implausible'], f['bic']))
    # Parsimony: within delta BIC <= 2 the data cannot tell the sequences apart; take the one with
    # the fewest parameters (a single arc before a clothoid, a straight before an arc).
    b0 = fits[0]['bic']
    pool = [f for f in fits if f['bic'] - b0 <= 2 and f['implausible'] == fits[0]['implausible']]
    chosen = min(pool, key=lambda f: (f['k'], f['bic']))
    fits.remove(chosen)
    fits.insert(0, chosen)
    return n_eff, rho


def _runs(residual, station, threshold):
    """Station ranges where residuals keep one sign and exceed the threshold (missing element?)."""
    out, start = [], None
    sign = np.sign(residual) * (np.abs(residual) > threshold)
    for i in range(len(residual) + 1):
        current = sign[i] if i < len(residual) else 0
        if start is not None and (current != sign[start]):
            if i - start >= 3:
                out.append({'station_m': [round(float(station[start]), 2), round(float(station[i - 1]), 2)],
                            'side': 'links' if sign[start] > 0 else 'rechts',   # API values: links = left, rechts = right
                            'max_m': round(float(np.max(np.abs(residual[start:i]))), 4)})
            start = None
        if start is None and current != 0:
            start = i
    return out


# ---------------------------------------------------------------- reports
def _plan_report(fit, xy, s_meas):
    model, p = fit['model'], fit['p']
    origin, theta0, lengths, ends = model.unpack(p)
    s, c, theta, kappa, bounds = model.chain(p)
    elements, warnings = [], []
    for i, (t, L) in enumerate(zip(model.types, lengths)):
        a, b = bounds[i], bounds[i + 1]
        ia, ib = np.searchsorted(s, a), min(np.searchsorted(s, b), len(s) - 1)
        ka, kb = ends[i]
        item = {'typ': t, 'station_start_m': round(float(a), 3), 'station_ende_m': round(float(b), 3),
                'laenge_m': round(float(L), 3), 'start_xy': np.round(c[ia], 4).tolist(), 'ende_xy': np.round(c[ib], 4).tolist(),
                'richtung_start_deg': round(float(np.degrees(theta[ia])), 4), 'richtung_ende_deg': round(float(np.degrees(theta[ib])), 4)}
        if t == 'bogen':
            R = 1 / ka if abs(ka) > 1e-9 else None
            item.update(radius_m=None if R is None else round(float(R), 2),
                        drehsinn='links' if ka > 0 else 'rechts')
            if R is not None:
                alpha = abs(ka) * L
                chord = 2 * abs(R) * np.sin(alpha / 2)
                h_model = abs(R) - np.sqrt(max(R * R - chord * chord / 4, 0.))
                inside = (s_meas >= a) & (s_meas <= b)
                item.update(zentriwinkel_gon=round(float(alpha * 200 / np.pi), 4), sehne_m=round(float(chord), 3),
                            tangentenlaenge_T_m=round(float(abs(R) * np.tan(alpha / 2)), 3),
                            pfeilhoehe_h_modell_m=round(float(h_model), 4))
                ta = np.array([np.cos(theta[ia]), np.sin(theta[ia])])
                tb = np.array([np.cos(theta[ib]), np.sin(theta[ib])])
                cross = ta[0] * tb[1] - ta[1] * tb[0]
                if abs(cross) > 1e-9:
                    lam = ((c[ib] - c[ia])[0] * tb[1] - (c[ib] - c[ia])[1] * tb[0]) / cross
                    item['tangentenschnittpunkt_TS_xy'] = np.round(c[ia] + lam * ta, 4).tolist()
                if inside.sum() >= 3 and chord > 1:
                    d = (c[ib] - c[ia]) / chord
                    off = np.abs((xy[inside] - c[ia]) @ np.array([-d[1], d[0]]))
                    along = (xy[inside] - c[ia]) @ d
                    centre = np.abs(along - chord / 2) <= max(chord * .1, 1.)
                    if centre.any():
                        h_meas = float(np.median(off[centre]))
                        item['pfeilhoehe_h_gemessen_m'] = round(h_meas, 4)
                        if h_meas > 1e-3:
                            item['radius_aus_pfeilhoehe_m'] = round(float((chord * chord / 4 + h_meas * h_meas) / (2 * h_meas)), 2)
        elif t == 'klothoide':
            dk = abs(kb - ka)
            item.update(radius_start_m=None if abs(ka) < 1e-9 else round(float(1 / ka), 2),
                        radius_ende_m=None if abs(kb) < 1e-9 else round(float(1 / kb), 2),
                        parameter_A_m=None if dk < 1e-12 else round(float(np.sqrt(L / dk)), 2))
            if ka * kb < 0:
                item['hinweis'] = 'Reverse clothoid (curvature changes sign).'
        elements.append(item)
        if i and abs(ends[i - 1, 1] - ka) > 1e-6:
            jump = ends[i - 1, 1] - ka
            warnings.append(f'Curvature jump at station {a:.2f} m ({model.types[i - 1]} -> {t}): '
                            f'delta kappa = {jump:.5f} 1/m. Tangent continuous; without a clothoid this is usual only on old or '
                            'constrained alignments - check a hypothesis with a clothoid.')
        if t == 'bogen' and abs(ka) > 1 / 30:
            warnings.append(f'Arc from station {a:.2f} m with R < 30 m: implausible for a superstructure, check the measurement.')
    return elements, warnings, (s, c, theta, kappa, bounds)


def _vertical_report(fit):
    z0, g0, lengths, curv = fit['z0'], fit['g0'], fit['lengths'], fit['curv']
    bounds = np.r_[0., np.cumsum(lengths)]
    z_b, g_b = _vertical_profile(z0, g0, lengths, curv, bounds)[:2]
    elements = []
    for i, (t, L) in enumerate(zip(fit['types'], lengths)):
        g_start, g_end = g0 + float(np.sum(curv[:i] * lengths[:i])), g0 + float(np.sum(curv[:i + 1] * lengths[:i + 1]))
        item = {'typ': t, 'station_start_m': round(float(bounds[i]), 3), 'station_ende_m': round(float(bounds[i + 1]), 3),
                'laenge_m': round(float(L), 3), 'z_start_m': round(float(z_b[i]), 4), 'z_ende_m': round(float(z_b[i + 1]), 4),
                'neigung_start_prozent': round(g_start * 100, 3), 'neigung_ende_prozent': round(g_end * 100, 3)}
        if t == 'ausrundung' and abs(curv[i]) > 1e-9:
            H = 1 / curv[i]
            T = abs(H * (g_end - g_start)) / 2
            item.update(halbmesser_H_m=round(float(H), 1), art='Wanne' if H > 0 else 'Kuppe',
                        tangentenlaenge_T_m=round(float(T), 3), stichmass_f_m=round(float(T * T / (2 * abs(H))), 4))
            if abs(g_end - g_start) > 1e-9:
                # Grade change point (Neigungswechsel, tangent intersection) of the two adjoining gradients.
                s_nw = (z_b[i + 1] - z_b[i] + g_start * bounds[i] - g_end * bounds[i + 1]) / (g_start - g_end)
                item['neigungswechsel_station_m'] = round(float(s_nw), 3)
                item['neigungswechsel_z_m'] = round(float(z_b[i] + g_start * (s_nw - bounds[i])), 4)
        elements.append(item)
    return elements


def _sample_path(model_plan, p, vfit, tolerance, max_points):
    """3D polyline from the elements: every element boundary is a vertex, uniform spacing inside.

    Chord c with sagitta <= tolerance: c = sqrt(8 R tolerance), so the deflection angle is equal
    at every vertex of one element and no vertex lies between the chain and a neighbouring element.
    """
    origin, theta0, lengths, ends = model_plan.unpack(p)
    s, xy, theta, kappa, bounds = _plan_chain(origin, theta0, lengths, ends, ds=.01)
    v_bounds = np.r_[0., np.cumsum(vfit['lengths'])]
    cuts = np.unique(np.r_[bounds, v_bounds[(v_bounds > 0) & (v_bounds < bounds[-1])]])
    while True:
        stations = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            mask = (s >= a) & (s <= b)
            k = float(np.max(np.abs(kappa[mask]))) if mask.any() else 0.
            iv = np.clip(np.searchsorted(v_bounds, (a + b) / 2, side='right') - 1, 0, len(vfit['curv']) - 1)
            k = max(k, abs(float(vfit['curv'][iv])))
            n = 1 if k < 1e-9 else int(np.ceil((b - a) / np.sqrt(8 * tolerance / k)))
            stations.append(np.linspace(a, b, n + 1)[:-1])
        stations = np.r_[np.concatenate(stations), cuts[-1]]
        if len(stations) <= max_points:
            break
        tolerance *= 1.5
    plan = np.column_stack([np.interp(stations, s, xy[:, k]) for k in range(2)])
    z = _vertical_profile(vfit['z0'], vfit['g0'], vfit['lengths'], vfit['curv'], stations)[0]
    return np.column_stack((plan, z)), stations, tolerance


# ---------------------------------------------------------------- tool
def _line_observations(line_points):
    """Observed lines parallel to the axis (e.g. section_stack feature_lines world_line_xyz)."""
    first = line_points[0]
    if len(first) in (2, 3) and all(np.isscalar(v) for v in first):
        line_points = [line_points]
    lines = []
    for line in line_points:
        a = np.asarray(line, float)
        if a.ndim != 2 or a.shape[1] != 3 or len(a) < 4 or not np.isfinite(a).all():
            raise ValueError('line_points: at least 4 finite world points [x,y,z] per line.')
        lines.append(a)
    if not 1 <= len(lines) <= 6:
        raise ValueError('line_points: 1 to 6 lines.')
    allxy = np.vstack([l[:, :2] for l in lines])
    centre = allxy.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((allxy - centre).T))
    direction = vectors[:, np.argmax(values)]
    if (lines[0][-1, :2] - lines[0][0, :2]) @ direction < 0:
        direction = -direction
    xy, z, line_id = [], [], []
    for j, l in enumerate(lines):
        l = l[np.argsort((l[:, :2] - centre) @ direction)]
        xy.append(l[:, :2])
        z.append(l[:, 2])
        line_id.append(np.full(len(l), j))
    xy, z, line_id = np.vstack(xy), np.concatenate(z), np.concatenate(line_id)
    along = (xy - centre) @ direction
    l0 = xy[line_id == 0]
    a0 = (l0 - centre) @ direction
    lo, hi = float(along.min()), float(along.max())
    head = l0[min(len(l0) - 1, 3)] - l0[0]
    bearing = float(np.arctan2(head[1], head[0]))
    start = l0[0] - np.array([np.cos(bearing), np.sin(bearing)]) * (a0[0] - lo)
    step = float(np.median(np.diff(a0))) if len(a0) > 1 else 1.
    return {'xy': xy, 'z': z, 'weight': np.ones(len(xy)), 'line_id': line_id, 'start': start, 'bearing0': bearing,
            'length': float((hi - lo) * 1.002), 'step': max(step, .1), 'flag': np.zeros(len(xy), int),
            'width': None, 'reference': None}


def _search_plan(m, plan_elements, min_element_length_m, curvature_window_m, max_candidates):
    """Curvature diagram and staged element-sequence search for one observation set."""
    xy, z, weight, total, line_id = m['xy'], m['z'], m['weight'], m['length'], m['line_id']
    main = line_id == 0
    xy0 = xy[main]
    s_meas = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy0, axis=0), axis=1))]
    s_meas += float(np.dot(xy0[0] - m['start'], [np.cos(m['bearing0']), np.sin(m['bearing0'])]))
    minimum = float(min_element_length_m) if min_element_length_m else max(2 * m['step'], min(.08 * total, 10.))
    if not np.isfinite(minimum) or not .5 <= minimum <= total:
        raise ValueError('min_element_length_m: 0.5 m up to the component length.')
    window = float(curvature_window_m) if curvature_window_m else float(np.clip(total / 4, 5 * m['step'], 30.))
    diagram = curvature_diagram(xy0, weight[main], window)
    if m.get('noise') is not None:
        noise = m['noise']
    elif m['reference'] is not None:
        noise = float(np.median(np.abs(np.diff(m['reference']['bins']['centre_fit_residual_m'])))) / np.sqrt(2) * 1.4826
    else:
        noise = float(np.median(np.linalg.norm(np.diff(xy0, 2, axis=0), axis=1))) / 2 if len(xy0) > 3 else .005
    scale = max(.005, 2 * noise)

    if plan_elements:
        plan_candidates = [_normalise(plan_elements, PLAN, 'plan_elements')]
    else:
        plan_candidates = [c for c in PLAN_CANDIDATES if len(c) * minimum <= total]
    if max_candidates:
        plan_candidates = plan_candidates[:int(max_candidates)]
    if not plan_candidates or any(len(c) * minimum > total for c in plan_candidates):
        raise ValueError('Element sequence does not fit into the measured length with min_element_length_m.')

    # Staged search from simple to complex sequences: once the best fit reaches the measurement
    # noise, more elements cannot be supported by the data and are not computed.
    noise_floor = max(1.5 * noise, .002)
    plan_fits, skipped = [], []
    for size in sorted({len(c) for c in plan_candidates}):
        stage = [c for c in plan_candidates if len(c) == size]
        if plan_fits and len(plan_candidates) > 1:
            done = [f for f in plan_fits]
            _rank(done, weight)
            if done[0]['rms_m'] <= noise_floor and not _runs(done[0]['residual'][main], np.arange(main.sum()), max(1.5 * scale, .01)):
                skipped += ['-'.join(c) for c in stage]
                continue
        plan_fits += [fit_plan(c, xy, weight, diagram[:, 0] + s_meas[0], diagram[:, 1], diagram[:, 2], total, minimum,
                               m['start'], m['bearing0'], scale, line_id) for c in stage]
    n_eff, rho = _rank(plan_fits, weight)
    return {'m': m, 'fits': plan_fits, 'n_eff': n_eff, 'rho': rho, 'diagram': diagram, 's_meas': s_meas,
            'minimum': minimum, 'scale': scale, 'noise_floor': noise_floor, 'skipped': skipped, 'window': window}


def fit_alignment_elements(scene, selection_id=None, region=None, path=None, line_points=None, plan_elements=None,
                           vertical_elements=None, station_step=None, elevation='top', min_element_length_m=None,
                           curvature_window_m=None, lateral_offset_m=None, vertical_offset_m=0., path_tolerance_m=.001,
                           max_path_points=128, sample_limit=200000, min_bin_points=30, max_candidates=None,
                           observable='auto'):
    """Fit plan and vertical alignment as chains of design elements to measured stations or lines."""
    if observable not in ('auto', 'mitte', 'kante_links', 'kante_rechts'):
        raise ValueError("observable: auto, mitte (centre), kante_links (left edge) or kante_rechts (right edge), side in measuring direction.")
    if not selection_id and not region and not line_points:
        raise ValueError('Provide selection_id or region of the superstructure points, or line_points (measured edge lines).')
    tolerance = float(path_tolerance_m)
    if not np.isfinite(tolerance) or not .0002 <= tolerance <= .05:
        raise ValueError('path_tolerance_m: 0.0002 to 0.05 metres.')
    max_path_points = int(max_path_points)
    if not 4 <= max_path_points <= 512:
        raise ValueError('max_path_points: 4 to 512.')
    d_lat, d_z = float(lateral_offset_m or 0.), float(vertical_offset_m or 0.)
    if not (np.isfinite(d_lat) and np.isfinite(d_z) and abs(d_lat) <= 50 and abs(d_z) <= 50):
        raise ValueError('lateral_offset_m/vertical_offset_m: -50 to 50 metres.')
    if line_points:
        m = _line_observations(line_points)
        source = 'line_points'
    else:
        m = measure(scene, selection_id, region, path, station_step, elevation, sample_limit, min_bin_points)
        source = 'station_centres'
    taper, chosen = 0., None
    if line_points:
        search = _search_plan(m, plan_elements, min_element_length_m, curvature_window_m, max_candidates)
        observations = None
    else:
        candidates = [observable] if observable != 'auto' else ['mitte']
        taper = _taper(m)
        clipped_share = {'kante_rechts': float(np.mean(m['clipped'][:, 0])), 'kante_links': float(np.mean(m['clipped'][:, 1]))}
        if observable == 'auto':
            usable_edges = [name for name, share in clipped_share.items() if share <= .3]
            centre_ok = float(np.mean(m['flag'] == 2)) <= .5
            if taper > max(.1, .02 * float(np.median(m['width']))) or not centre_ok:
                candidates = (['mitte'] if centre_ok else []) + sorted(usable_edges)
            if not candidates:
                candidates = ['mitte']
        observations = {}
        for name in candidates:
            obs = m if name == 'mitte' else _edge_observation(m, name)
            found = _search_plan(obs, plan_elements, min_element_length_m, curvature_window_m, max_candidates)
            rms = found['fits'][0]['rms_m']
            # The centre averages two edges: its noise is smaller by sqrt(2); compare on edge scale.
            observations[name] = {'search': found, 'score_m': rms * (np.sqrt(2) if name == 'mitte' else 1.),
                                  'elemente': list(found['fits'][0]['types']), 'rms_m': round(rms, 4)}
        chosen = min(observations, key=lambda name: observations[name]['score_m'])
        search = observations[chosen]['search']
        source = 'station_centres' if chosen == 'mitte' else 'station_' + chosen
        if chosen != 'mitte' and lateral_offset_m is None:
            ok = m['flag'] == 0
            half = float(np.median(m['width'][ok] if ok.sum() >= 3 else m['width'])) / 2
            lateral_offset_m = -half if chosen == 'kante_links' else half
        m = search['m']
    plan_fits, n_eff, rho, diagram, s_meas = search['fits'], search['n_eff'], search['rho'], search['diagram'], search['s_meas']
    minimum, scale, noise_floor, skipped, window = (search[k] for k in ('minimum', 'scale', 'noise_floor', 'skipped', 'window'))
    xy, z, weight, total, line_id = m['xy'], m['z'], m['weight'], m['length'], m['line_id']
    main = line_id == 0
    xy0 = xy[main]
    d_lat = float(lateral_offset_m or 0.)
    if vertical_elements:
        vertical_candidates = [_normalise(vertical_elements, VERTICAL, 'vertical_elements')]
    else:
        vertical_candidates = [c for c in VERTICAL_CANDIDATES if len(c) * minimum <= total]
    if not vertical_candidates or any(len(c) * minimum > total for c in vertical_candidates):
        raise ValueError('Vertical element sequence does not fit into the measured length with min_element_length_m.')
    best = plan_fits[0]
    s, c, theta, _, _ = best['model'].chain(best['p'])
    h_all, _ = _project_chain(xy, s, c, theta)
    lateral = best['residual']
    h = h_all[main]
    elements, warnings, (s, c, theta, kappa, bounds) = _plan_report(best, xy0, h)
    vertical_fits = [fit_vertical(vc, h, z[main], weight[main], bounds[-1], minimum, max(.005, scale))
                     for vc in vertical_candidates]
    _rank(vertical_fits, weight[main])
    vbest = vertical_fits[0]
    path3, stations, achieved = _sample_path(best['model'], best['p'], vbest, tolerance, max_path_points)
    if d_lat or d_z:
        theta_v = np.interp(stations, s, theta)
        path3 = path3 + np.column_stack((-np.sin(theta_v) * d_lat, np.cos(theta_v) * d_lat, np.full(len(path3), d_z)))
        for e in elements:
            if e.get('radius_m'):
                e['radius_achse_m'] = round(float(e['radius_m'] - d_lat), 2)

    # Run thresholds from the measurement noise (station-to-station scatter), not from the fit:
    # a wrong sequence must not raise its own threshold.
    lat_thr = max(1.5 * scale, .01)
    z_noise = float(np.median(np.abs(np.diff(z[main], 2)))) / 2 if main.sum() > 3 else .005
    z_thr = max(3 * z_noise, .01)

    def table(fits):
        plausible = [f['bic'] for f in fits if not f.get('implausible')]
        b0 = min(plausible) if plausible else min(f['bic'] for f in fits)
        return [{'elemente': list(f['types']), 'rms_m': round(f['rms_m'], 4), 'delta_bic': round(float(f['bic'] - b0), 2),
                 'parameter': f['k'], 'ausreisser_stationen': f['outlier_stations'],
                 **({'unplausibel_R_unter_m': MIN_RADIUS} if f.get('implausible') else {})} for f in fits[:8]]
    short = [e for e in elements if e['laenge_m'] <= minimum * 1.02 and len(elements) > 1]
    for e in short:
        warnings.append(f"{e['typ']} {e['station_start_m']:.1f}-{e['station_ende_m']:.1f} m is at the minimum length "
                        f"({minimum:.1f} m): often only an approximation of a kink or a local disturbance (joint, edge beam end, "
                        'selection border). Compare a simpler sequence with plan_elements and check the measured quantity.')
    b_min = min(f['bic'] for f in plan_fits if not f.get('implausible')) if not best.get('implausible') else best['bic']
    equal = [list(f['types']) for f in plan_fits[1:] if f['bic'] - b_min < 6 and not f.get('implausible')]
    for e in _vertical_report(vbest):
        if e.get('halbmesser_H_m') is not None and abs(e['halbmesser_H_m']) < 250:
            warnings.append(f"Vertical curve {e['station_start_m']:.1f}-{e['station_ende_m']:.1f} m with H = {e['halbmesser_H_m']:.0f} m: "
                            'implausibly small for a gradient (usually several 1000 m); check the height measurement at the component end '
                            '(expansion joint, backwall, railing) or compare vertical_elements=["gerade"].')
    if equal:
        warnings.append('Equivalent horizontal alignment hypotheses (delta_bic < 6): ' + '; '.join('-'.join(e) for e in equal) +
                        '. Compare them specifically with plan_elements; check the curvature diagram and deviation ranges.')
    if m.get('clip_notice'):
        warnings.insert(0, m['clip_notice'])
    flagged_one = int(np.sum(m['flag'] == 1))
    if flagged_one:
        warnings.append(f'{flagged_one} stations with an edge disturbed on one side (scan shadow, edge beam, vegetation): centre '
                        'determined from the reliable edge and the local width.')
    if observations is not None and len(observations) > 1:
        warnings.append(f'Width changes along the component by {taper:.2f} m (widening/narrowing): the lateral centre is '
                        f'then not parallel to the axis. Centre and both edges were fitted; chosen: {chosen} '
                        '(cleanest element description, beobachtungsvergleich). The choice rests on shape alone; '
                        'confirm it with observable or line_points (kerb/edge beam edges from section_stack).')
    elif source == 'station_centres' and observable == 'mitte' and taper > max(.1, .02 * float(np.median(m['width']))):
        warnings.append(f'Width changes along the component by {taper:.2f} m (widening/narrowing): the lateral centre is '
                        'then not parallel to the axis. Use observable=auto or an edge parallel to the axis (kante_links/kante_rechts, '
                        'line_points).')
    lines = []
    for j in range(int(line_id.max()) + 1):
        r = lateral[line_id == j]
        lines.append({'linie': j, 'versatz_zur_ersten_m': round(float(best['offsets'][j]), 4),
                      'rms_m': round(float(np.sqrt(np.mean(r ** 2))), 4), 'max_m': round(float(np.max(np.abs(r))), 4),
                      'punkte': int(len(r))})
    stations_out = {'station_m': np.round(h, 3).tolist(), 'quer_residuum_m': np.round(lateral[main], 4).tolist(),
                    'hoehen_residuum_m': np.round(vbest['residual'], 4).tolist(), 'gewicht': np.round(weight[main], 3).tolist(),
                    'kantenstatus': m['flag'][main].tolist()}
    if m['width'] is not None:
        stations_out['breite_m'] = np.round(m['width'], 3).tolist()
    result = {
        'path': np.round(path3, 5).tolist(), 'path_vertex_count': int(len(path3)), 'path_chord_tolerance_m': achieved,
        'path_status': 'fitted_design_elements', 'path_quality': path_quality(path3), 'observations': source,
        'lateral_offset_m': d_lat, 'vertical_offset_m': d_z,
        'station_definition': 'Element stations: horizontal arc length from the component start along the observed line; path is '
                              'sampled from the elements (every element boundary is a vertex) and shifted by lateral_offset_m '
                              '(left positive) / vertical_offset_m; section_series/build_profile_part use 3D arc length.',
        'lageplan': {'elemente': elements, 'kandidaten': table(plan_fits),
                     'restabweichung_rms_m': round(best['rms_m'], 4),
                     'restabweichung_max_m': round(float(np.max(np.abs(lateral))), 4),
                     'residuen_autokorrelation': round(rho, 3), 'effektive_stationen': round(n_eff, 1),
                     'systematische_abweichungen': _runs(lateral[main], h, lat_thr)},
        'hoehenplan': {'elemente': _vertical_report(vbest), 'kandidaten': table(vertical_fits),
                       'restabweichung_rms_m': round(vbest['rms_m'], 4),
                       'restabweichung_max_m': round(float(np.max(np.abs(vbest['residual']))), 4),
                       'systematische_abweichungen': _runs(vbest['residual'], h, z_thr),
                       'referenzhoehe': elevation if source.startswith('station') else 'height of the first line'},
        'kruemmungsbild': {'fenster_m': window, 'station_m': np.round(diagram[:, 0] + s_meas[0], 3).tolist(),
                           'kappa_1_m': np.round(diagram[:, 1], 6).tolist(), 'kappa_2sigma': np.round(diagram[:, 2], 6).tolist(),
                           'modell_kappa_1_m': np.round(np.interp(diagram[:, 0] + s_meas[0], s, kappa), 6).tolist(),
                           'lesart': 'kappa = 1/R, left positive. Constant = arc (0 = tangent), linear = clothoid. '
                                     'Measured value is smoothed over fenster_m; jumps appear as ramps.'},
        'stationen': stations_out,
        'min_element_length_m': minimum, 'station_step_m': m['step'], 'warnings': warnings,
        'note': 'Axis as a chain of alignment design elements (tangent, clothoid, circular arc; vertical: constant gradient, '
                'vertical curve) with continuous tangent. Candidates ranked by BIC with an effective station count (correlated '
                'deviations count once). Check: systematische_abweichungen (same sign over >= 3 stations indicates a missing '
                'element or a change of cross-section), versine (pfeilhoehe) measured vs. model per arc, curvature jumps in warnings. '
                'Use path directly for section_stack/section_series/build_profile_part.',
    }
    if len(lines) > 1:
        result['lageplan']['linien'] = lines
    if observations:
        result['beobachtungsvergleich'] = {
            name: {'elemente': o['elemente'], 'rms_m': o['rms_m'], 'vergleichswert_m': round(float(o['score_m']), 4),
                   'gewaehlt': ('station_' + name if name != 'mitte' else 'station_centres') == source}
            for name, o in observations.items()}
        result['beobachtungsvergleich']['lesart'] = ('Edges in measuring direction (links = left of the stationing direction). '
                                                     'vergleichswert_m: RMS; the centre is scaled by sqrt(2) to edge noise.')
        result['breitenaenderung_m'] = round(taper, 3)
    if not line_points:
        result['auswahlgrenze_statt_kante'] = {name: round(share, 2) for name, share in clipped_share.items()}
    if skipped:
        result['lageplan']['nicht_gerechnet'] = {'folgen': skipped, 'grund': f'best simpler sequence reaches the measurement noise '
                                                 f'({noise_floor:.4f} m) without systematic deviation'}
    if m['reference'] is not None:
        result['reference_path_quality'] = path_quality(m['reference']['path'])
    result['ifc_alignment'] = ifc_alignment(best['model'], best['p'], vbest, d_lat, d_z)
    result['_plan'] = (best['model'], best['p'], d_lat)
    return result


def vertical_from_path(path, reference, minimum=None):
    """Heights of a plan path from another 3D axis, regularised as gradient elements.

    Used where the plan comes from edge lines but the height is measured better elsewhere (e.g.
    section_stack registers whole slices vertically). The reference heights are read at the
    path's plan stations and fitted with the staged gerade/ausrundung candidates.
    """
    path, reference = np.asarray(path, float), np.asarray(reference, float)
    dense, _ = _al._resample(reference[:, :2], .1)
    s_ref = _al._arc(reference[:, :2])
    h_path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    samples = np.linspace(0., h_path[-1], max(int(h_path[-1] / .5) + 1, 8))
    xy = np.column_stack([np.interp(samples, h_path, path[:, k]) for k in range(2)])
    st, _ = _al._project(xy, dense)
    inside = (st >= 0) & (st <= s_ref[-1])
    h, z = samples[inside], np.interp(st[inside], s_ref, reference[:, 2])
    if len(h) < 6:
        raise ValueError('Reference axis does not cover the path.')
    total = float(h_path[-1])
    minimum = minimum or max(2., min(.08 * total, 10.))
    fits = [fit_vertical(c, h - 0., z, np.ones(len(h)), total, minimum, .005)
            for c in VERTICAL_CANDIDATES if len(c) * minimum <= total]
    _rank(fits, np.ones(len(h)))
    best = fits[0]
    z_path = _vertical_profile(best['z0'], best['g0'], best['lengths'], best['curv'], h_path)[0]
    return np.column_stack((path[:, :2], z_path)), _vertical_report(best), best


# ---------------------------------------------------------------- IFC4X3 alignment parameters
H_TYPES = {'gerade': 'LINE', 'bogen': 'CIRCULARARC', 'klothoide': 'CLOTHOID'}


def _ifc_horizontal(model, p, d_lat):
    """IfcAlignmentHorizontalSegment parameters of the axis = element chain offset by d_lat (left +).

    An offset of a straight or an arc is again a straight or an arc (R_axis = R - d for kappa > 0
    left); the offset of a clothoid is approximated by a clothoid with the offset end radii.
    Radius 0 means infinite (IFC), positive radius turns left (counter-clockwise).
    """
    origin, theta0, lengths, ends = model.unpack(p)
    s, xy, theta, kappa, bounds = _plan_chain(origin, theta0, lengths, ends, ds=.02)
    axis_xy = xy + np.column_stack((-np.sin(theta), np.cos(theta))) * d_lat
    s_axis = np.r_[0., np.cumsum(np.linalg.norm(np.diff(axis_xy, axis=0), axis=1))]

    def radius(k):
        return 0. if abs(k) < 1e-9 else float(1 / k - d_lat)

    out = []
    for i, typ in enumerate(model.types):
        a = int(np.searchsorted(s, bounds[i] - 1e-9))
        b = min(int(np.searchsorted(s, bounds[i + 1] - 1e-9)), len(s) - 1)
        out.append({'type': H_TYPES[typ], 'start_point': axis_xy[a].round(5).tolist(),
                    'start_direction_rad': float(theta[a]), 'start_radius_m': radius(ends[i, 0]),
                    'end_radius_m': radius(ends[i, 1]), 'length_m': float(s_axis[b] - s_axis[a])})

    def to_axis(h):
        return float(np.interp(h, s, s_axis))
    return out, to_axis


def _ifc_vertical(vfit, to_axis, d_z):
    """IfcAlignmentVerticalSegment parameters (distance along the horizontal axis, gradient = tan)."""
    lengths, curv = np.asarray(vfit['lengths'], float), np.asarray(vfit['curv'], float)
    bounds = np.r_[0., np.cumsum(lengths)]
    z_b = _vertical_profile(vfit['z0'], vfit['g0'], lengths, curv, bounds)[0]
    out = []
    for i, typ in enumerate(vfit['types']):
        g_start = vfit['g0'] + float(np.sum(curv[:i] * lengths[:i]))
        g_end = g_start + curv[i] * lengths[i]
        a, b = to_axis(bounds[i]), to_axis(bounds[i + 1])
        scale = (b - a) / lengths[i]          # horizontal length of the offset axis / observed line
        g0, g1 = g_start / scale, g_end / scale
        item = {'type': 'CONSTANTGRADIENT' if typ == 'gerade' else 'PARABOLICARC', 'start_dist_along_m': a,
                'horizontal_length_m': b - a, 'start_height_m': float(z_b[i] + d_z),
                'start_gradient': float(g0), 'end_gradient': float(g1 if typ != 'gerade' else g0), 'radius_m': None}
        if typ != 'gerade' and abs(g1 - g0) > 1e-12:
            item['radius_m'] = float((b - a) / (g1 - g0))   # parabola 1/k, positive = sag
        out.append(item)
    return out


def ifc_alignment(model, p, vfit, d_lat=0., d_z=0., vertical_on_axis=False, name='Measured alignment'):
    """Serializable IFC4X3 segment parameters of a fitted axis (exported as IfcAlignment)."""
    horizontal, chain_to_axis = _ifc_horizontal(model, p, d_lat)
    to_axis = (lambda h: float(h)) if vertical_on_axis else chain_to_axis
    return {'name': name, 'horizontal': horizontal, 'vertical': _ifc_vertical(vfit, to_axis, d_z),
            'note': 'IFC4X3 segment parameters of the axis (world coordinates, metres, direction in rad, radius 0 = straight, '
                    'positive = left-hand curve; vertical: distance along the axis, gradient as tan). Written as IfcAlignment '
                    'on IFC4X3 export.'}
