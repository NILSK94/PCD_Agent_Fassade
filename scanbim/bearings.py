"""Bearings (catalog key lager) between a support and the superstructure: find, layer, classify, prepare the build.

Typical load path (RiZ-ING Lag 6/9-11, VHFL installation guideline 2024, sample IFC bridges):
bearing shelf (pier head / abutment bench, often with a drainage slope) -> bearing plinth (pre-cast
concrete plinth, horizontal top, a few cm wider than the bearing; sample 0.69 x 0.69 x 0.33 m) ->
mortar bed 2-5 cm -> bearing, installed horizontally (elastomeric ~0.05-0.25 m high, sample
0.525 x 0.525 x 0.19 m; pot / spherical bearings with plates ~0.2-0.6 m, sample 0.83 x 0.83 x 0.55 m)
-> superstructure: girder, cross girder or slab soffit, fixed to it (anchor plate, dowels, mortar or
wedge plate where the superstructure is inclined).

The support decides the arrangement: a round pier may carry one bearing directly on its head (no
plinth), a wall pier or abutment carries several bearings on one bench, often each on a plinth and
under a girder; a frame or integral bridge has NO bearing (the support runs into the
superstructure); a concrete hinge is a short narrow neck. Bearings at abutments are often hidden
behind the front edge of the bench.

Everything is measured in the frame of the support (up = support axis or vertical):
1. support body outline from points 0.3..1.0 m below its modelled top; soffit above as the
   dominant plane of the lowest points per cell (RANSAC);
2. plan extent per 1 cm height ("layers"); the support top is where the body outline ends;
3. bearing candidates: compact clusters (<= 1.8 m) just above the support top;
4. per candidate the layers bottom-up: bench -> (plinth) -> bearing (narrowest) -> the next wider
   part above (girder or slab) = contact of the bearing with the superstructure.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .segmentation import save_selection

STEP = .01


def _frame(up):
    up = np.asarray(up, float) / np.linalg.norm(up)
    ref = np.array([1., 0., 0.]) if abs(up[0]) < .9 else np.array([0., 1., 0.])
    ex = ref - up * (ref @ up)
    ex /= np.linalg.norm(ex)
    return up, ex, np.cross(up, ex)


def _points(scene, low, high):
    points = scene.points
    meta = getattr(scene, 'cloud_metadata', None)
    chunks = meta['chunks'] if meta else [{'start': i, 'count': min(262144, len(points) - i)}
                                         for i in range(0, len(points), 262144)]
    keep, index = [], []
    for chunk in chunks:
        if 'min' in chunk and (np.any(np.asarray(chunk['max']) < low) or np.any(np.asarray(chunk['min']) > high)):
            continue
        first = chunk['start']
        p = np.asarray(points[first:first + chunk['count']], float)
        m = np.flatnonzero(np.all((p >= low) & (p <= high), axis=1))
        if len(m):
            keep.append(p[m])
            index.append(first + m)
    if not keep:
        return np.empty((0, 3)), np.empty(0, np.int64)
    return np.vstack(keep), np.concatenate(index)


def _filled(mask):
    """Fill between the outermost occupied cells per row and per column (also for supports cut by the window)."""
    rows = np.zeros_like(mask)
    cols = np.zeros_like(mask)
    for i in np.flatnonzero(mask.any(1)):
        j = np.flatnonzero(mask[i])
        rows[i, j[0]:j[-1] + 1] = True
    for j in np.flatnonzero(mask.any(0)):
        i = np.flatnonzero(mask[:, j])
        cols[i[0]:i[-1] + 1, j] = True
    # Intersection where both directions are closed, else the direction that is (a wall cut by the window).
    both = rows & cols
    return both | mask if both.sum() >= .5 * max(rows.sum(), cols.sum()) else rows | cols


def _soffit(x, y, h, above, cell=.1):
    """Dominant plane h = a + b x + c y of the lowest points per cell above `above` (RANSAC + refit)."""
    m = h > above
    if m.sum() < 50:
        return None
    ij = np.floor(np.c_[x[m], y[m]] / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.lexsort((h[m], key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    X, Y, H = x[m][order][first], y[m][order][first], h[m][order][first]
    if len(H) < 12:
        return None
    A = np.c_[np.ones(len(H)), X, Y]
    rng = np.random.default_rng(3)
    best, keep = -1, None
    for _ in range(400):
        pick = rng.choice(len(H), 3, replace=False)
        try:
            coef = np.linalg.solve(A[pick], H[pick])
        except np.linalg.LinAlgError:
            continue
        if np.hypot(coef[1], coef[2]) > .25:   # a superstructure soffit is not steeper than 25 %
            continue
        inl = np.abs(H - A @ coef) < .02
        if inl.sum() > best:
            best, keep = inl.sum(), inl
    if keep is None or keep.sum() < 8:
        return None
    for _ in range(4):
        coef = np.linalg.lstsq(A[keep], H[keep], rcond=None)[0]
        r = H - A @ coef
        keep = np.abs(r) <= max(3 * 1.4826 * np.median(np.abs(r[keep])), .01)
    return {'coef': coef, 'rms': float(np.sqrt(np.mean(r[keep] ** 2))), 'cells': int(keep.sum()),
            'slope_percent': float(100 * np.hypot(coef[1], coef[2]))}


def _profile(x, y, depth, top, bottom):
    """Plan width per 1 cm of depth below the soffit (NaN where no points)."""
    edges = np.arange(top, bottom + STEP, STEP)
    k = np.floor((depth - top) / STEP).astype(int)
    widths = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        m = k == i
        if m.sum() >= 8:
            qx, qy = np.quantile(x[m], [.02, .98]), np.quantile(y[m], [.02, .98])
            widths[i] = max(qx[1] - qx[0], qy[1] - qy[0])
    return edges[:-1], widths


def _runs(depths, widths, jump=.03):
    """Consecutive depths with the same plan width (median-smoothed) -> layers, top-down."""
    w = ndimage.median_filter(np.nan_to_num(widths, nan=-1.), 5, mode='nearest')
    layers, start = [], 0
    for i in range(1, len(w) + 1):
        if i == len(w) or abs(w[i] - w[start]) > jump or (w[i] < 0) != (w[start] < 0):
            seg = widths[start:i]
            ok = np.isfinite(seg)
            layers.append({'von_m': round(float(depths[start]), 3), 'bis_m': round(float(depths[i - 1] + STEP), 3),
                           'breite_m': round(float(np.median(seg[ok])), 3) if ok.any() and w[start] >= 0 else None})
            start = i
    merged = []
    for layer in layers:   # 1-2 cm slivers belong to the neighbour above
        if merged and layer['bis_m'] - layer['von_m'] <= .02:
            merged[-1]['bis_m'] = layer['bis_m']
            continue
        merged.append(layer)
    return merged


def _shape(x, y):
    """Round or rectangular: compare a circle fit with an oriented rectangle fit of the outline points."""
    cx, cy = float(np.median(x)), float(np.median(y))
    q = np.c_[x - cx, y - cy]
    A = np.c_[2 * q, np.ones(len(q))]
    sol = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
    centre = sol[:2]
    radius = float(np.sqrt(max(sol[2] + centre @ centre, 1e-9)))
    circle_rms = float(np.sqrt(np.mean((np.linalg.norm(q - centre, axis=1) - radius) ** 2)))
    _, vec = np.linalg.eigh(np.cov(q.T))
    p = q @ vec
    lo, hi = np.quantile(p, [.02, .98], axis=0)
    d = np.min(np.abs(np.c_[p[:, 0] - lo[0], hi[0] - p[:, 0], p[:, 1] - lo[1], hi[1] - p[:, 1]]), axis=1)
    rect_rms = float(np.sqrt(np.mean(d ** 2)))
    angle = np.arctan2(q[:, 1] - centre[1], q[:, 0] - centre[0])
    coverage = len(np.unique(np.floor((angle + np.pi) / (np.pi / 18)))) / 36
    if circle_rms <= rect_rms:
        return {'form': 'rund', 'mitte_xy': (cx + centre[0], cy + centre[1]), 'durchmesser_m': round(2 * radius, 3),
                'fit_rms_m': round(circle_rms, 4), 'umfang_sichtbar': round(coverage, 2)}
    mid = (lo + hi) / 2
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) - mid
    return {'form': 'rechteckig', 'mitte_xy': tuple(np.array([cx, cy]) + vec @ mid),
            'laenge_m': round(float(hi[1] - lo[1]), 3), 'breite_m': round(float(hi[0] - lo[0]), 3),
            'fit_rms_m': round(rect_rms, 4), 'umfang_sichtbar': round(coverage, 2), '_ecken_xy': corners @ vec.T}


def detect_bearings(scene, element_id=None, point=None, up=None, search_m=1.5, max_gap_m=2.5):
    """Bearings above one support (pier or abutment) given by element_id or a point on its top."""
    support = None
    if element_id:
        support = next((e for e in scene.state['elements'] if e['id'] == element_id), None)
        if support is None or not support.get('vertices'):
            raise ValueError('element_id: provide a substructure component with a mesh (pier, abutment).')
    if up is None:
        axis = (support or {}).get('parameters', {}).get('axis')
        up = axis if axis is not None and abs(np.asarray(axis, float)[2]) > .9 else [0., 0., 1.]
        up = np.asarray(up, float) * (1 if np.asarray(up, float)[2] > 0 else -1)
    up, ex, ey = _frame(up)
    if support is not None:
        V = np.asarray(support['vertices'], float)
        hv = V @ up
        top_v = V[hv >= hv.max() - .3]
        centre = top_v.mean(axis=0)
        half = np.abs(np.c_[(top_v - centre) @ ex, (top_v - centre) @ ey]).max(axis=0) + search_m
        top_guess = float(hv.max())
    elif point is not None:
        centre = np.asarray(point, float)
        half = np.array([search_m, search_m]) + .5
        top_guess = float(centre @ up)
    else:
        raise ValueError('Provide element_id of the substructure or point (on its top surface).')
    reach = float(np.hypot(*half)) + .2
    P, ids = _points(scene, centre - reach - 1.5, centre + reach + max_gap_m + 1.)
    d = P - centre
    x, y, h = d @ ex, d @ ey, P @ up
    keep = (np.abs(x) <= half[0]) & (np.abs(y) <= half[1]) & (h > top_guess - 1.2) & (h < top_guess + max_gap_m)
    x, y, h, ids = x[keep], y[keep], h[keep], ids[keep]
    if len(x) < 200:
        raise ValueError('Too few points around the top of the substructure.')
    out = {'unterbau': {'element_id': element_id, 'oben': up.round(4).tolist()}, 'lager': [], 'warnings': []}
    # Support outline from its body below the modelled top.
    cell = .05
    shape = (int(2 * half[0] / cell) + 1, int(2 * half[1] / cell) + 1)
    ix = np.clip(((x + half[0]) / cell).astype(int), 0, shape[0] - 1)
    iy = np.clip(((y + half[1]) / cell).astype(int), 0, shape[1] - 1)
    body = (h > top_guess - 1.) & (h < top_guess - .3)
    outline = np.zeros(shape, bool)
    outline[ix[body], iy[body]] = True
    outline = _filled(ndimage.binary_closing(outline, np.ones((3, 3), bool)))
    if outline.sum() < 4:
        raise ValueError('Substructure body below the top not visible; check point/element.')
    zone_cells = ndimage.binary_dilation(outline, np.ones((5, 5), bool))
    zone = zone_cells[ix, iy]
    soffit = _soffit(x, y, h, top_guess - .25)   # whole window: the slab/girder soffit dominates
    if soffit is None:
        raise ValueError('No superstructure soffit found above the substructure (check max_gap_m).')
    a, b, c = soffit['coef']
    depth = a + b * x + c * y - h
    out['ueberbau_unterseite'] = {'neigung_prozent': round(soffit['slope_percent'], 2), 'rms_m': round(soffit['rms'], 4),
                                  'zellen': soffit['cells']}
    # Support top: walk up from the body while the plan width stays that of the body.
    on = outline[ix, iy]
    body_depth = depth[on & body]
    lowest = float(np.quantile(body_depth, .9)) if len(body_depth) else max_gap_m
    depths, widths = _profile(x[on], y[on], depth[on], -.02, lowest)
    tail = widths[-20:]
    body_width = float(np.nanmedian(tail)) if np.isfinite(tail).any() else float('nan')
    i = len(widths) - 1
    while i > 0 and np.isfinite(widths[i - 1]) and widths[i - 1] >= .9 * body_width and depths[i - 1] > 0:
        i -= 1
    support_top_depth = float(depths[i])
    out['unterbau']['oberkante_tiefe_unter_ueberbau_m'] = round(support_top_depth, 3)
    out['unterbau']['breite_m'] = round(body_width, 3)
    out['lichte_hoehe_ueberbau_unterbau_m'] = round(support_top_depth, 3)
    between = (depths > .02) & (depths < support_top_depth - .02)
    out['lagerzone_sichtbar_anteil'] = round(float(np.isfinite(widths[between]).mean()), 2) if between.any() else 0.
    # Candidates: compact clusters just above the support top (bottoms of plinths / bearings).
    band = zone & (depth > support_top_depth - .1) & (depth < support_top_depth - .02)
    grid = np.zeros(shape, int)
    np.add.at(grid, (ix[band], iy[band]), 1)
    # Plinths and bearings are seen as rings of side faces: close the ring and fill its inside.
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(grid >= 2, np.ones((3, 3), bool), iterations=2))
    labels, count = ndimage.label(mask, np.ones((3, 3), bool))
    for k in range(1, count + 1):
        cells = labels == k
        span = np.array([np.ptp(np.flatnonzero(cells.any(1))), np.ptp(np.flatnonzero(cells.any(0)))]) * cell + cell
        if grid[cells].sum() < 20 or span.max() > 1.8:
            continue
        window = ndimage.binary_dilation(cells, np.ones((5, 5), bool))[ix, iy] & (depth > -.02) & (depth < support_top_depth + .3)
        item = _bearing(x[window], y[window], depth[window], ids[window], support_top_depth, body_width)
        if item is None:
            continue
        smallest = item['durchmesser_m'] if item['form'] == 'rund' else min(item['laenge_m'], item['breite_m'])
        rejected = (smallest < .1 or item['fit_rms_m'] > .035 or item['umfang_sichtbar'] < .25
                    or item['nicht_gesehen_oben_m'] > .5 * item['hoehe_m'] or item['hoehe_m'] < .03)
        if rejected:
            out.setdefault('verworfene_kandidaten', []).append(
                {'grund': 'too narrow, blurred shape, hardly any perimeter visible or mostly unseen',
                 'masse': smallest, 'fit_rms_m': item['fit_rms_m'], 'hoehe_m': item['hoehe_m']})
            continue
        if item['typ_hinweis'].startswith('Concrete hinge') and body_width > 2.:
            item['typ_hinweis'] = 'Bearing joint/strip bearing or component joint (low) - visual check'

        item['id'] = f'B{len(out["lager"]) + 1}'
        mx, my = item.pop('_mitte_xy')
        base = centre @ up

        def lift(dd, mx=mx, my=my):
            return centre + ex * mx + ey * my + up * ((a + b * mx + c * my - dd) - base)

        item['unterkante_xyz'] = np.round(lift(item.pop('_unten')), 4).tolist()
        item['oberkante_xyz'] = np.round(lift(item.pop('_oben')), 4).tolist()
        item['selection_id'] = save_selection(scene, item.pop('_ids'), False)
        item['bauen'] = _build_args(item, up, ex)
        out['lager'].append(item)
    if not out['lager']:
        if support_top_depth <= .05:
            out['befund'] = ('Substructure runs into the superstructure without necking: monolithic/rigid (frame, '
                             'integral structure), no bearing.')
        elif out['lagerzone_sichtbar_anteil'] < .5:
            out['befund'] = (f'Bearing zone occluded: {support_top_depth:.2f} m clear height between substructure and '
                             f'superstructure, only {100 * out["lagerzone_sichtbar_anteil"]:.0f} % of the heights visible. Do not '
                             'add bearings; use as-built drawings or a further scan position.')
        else:
            out['befund'] = 'No distinct bearing body found between substructure and superstructure - check a section.'
    out['zusammenfassung'] = [f"{b['id']} {b['typ_hinweis']}, {b['form']} "
                              + (f"D={b['durchmesser_m']:.2f} m" if b['form'] == 'rund' else f"{b['laenge_m']:.2f} x {b['breite_m']:.2f} m")
                              + f", H={b['hoehe_m']:.2f} m, " + ('on bearing plinth' if b['lagersockel'] else 'directly on shelf/pier head')
                              for b in out['lager']] or [out.get('befund', '')]
    out['zusammenfassung'].append(f"Substructure top {support_top_depth:.2f} m below superstructure, bearing zone {100 * out['lagerzone_sichtbar_anteil']:.0f} % visible")
    if soffit['rms'] > .02:
        out['warnings'].append(f"Superstructure soffit uneven (RMS {soffit['rms']:.3f} m) - girders/haunch? Contact per bearing from the layers.")
    out['next'] = ('Per bearing check shape, dimensions and layers (request_view with section through unterkante_xyz). Build with '
                   'build_profile_part(**bauen.lager) and, if present, bauen.lagersockel; bearing type only as a hypothesis, IfcBearing '
                   'PredefinedType only from evidence. Reconcile the substructure top (unterbau.oberkante_tiefe_unter_ueberbau_m) with '
                   'the built pier/abutment. Rules: bridge_catalog components:["lager"].')
    return out


def _bearing(x, y, depth, ids, support_top, support_width):
    """Layers bottom-up in one candidate window: bench -> (plinth) -> bearing -> superstructure."""
    depths, widths = _profile(x, y, depth, -.02, support_top + .3)
    layers = _runs(depths, widths)
    # Layers that start above the support top (their lower end may overlap it by the smoothing).
    run = [dict(l, bis_m=min(l['bis_m'], round(support_top, 3))) for l in layers
           if l['von_m'] < support_top - .02 and l['breite_m'] is not None]
    if not run:
        return None
    # Walk up from the support top: narrower parts stacked on the bench until something wider (superstructure).
    stack = []
    for layer in reversed(run):
        if stack and layer['breite_m'] > min(s['breite_m'] for s in stack) + .06:
            break
        stack.append(layer)
    stack = [s for s in stack if s['bis_m'] - s['von_m'] >= .02]
    if not stack:
        return None
    narrow = min(stack, key=lambda s: s['breite_m'])
    if narrow['breite_m'] > .95 * support_width:
        return None   # nothing narrower than the support: no bearing body
    i = stack.index(narrow)
    plinth = None
    if i > 0 and narrow['breite_m'] + .04 <= stack[i - 1]['breite_m'] < .95 * support_width \
            and stack[i - 1]['bis_m'] - stack[i - 1]['von_m'] >= .06:
        plinth = stack[i - 1]
    # Top contact: the bearing reaches up to the next wider part; unseen strips right above count as bearing.
    top = narrow['von_m']
    k = layers.index(next(l for l in layers if l['von_m'] == narrow['von_m']))
    while k > 0 and layers[k - 1]['breite_m'] is None:
        k -= 1
        top = layers[k]['von_m']
    top = max(top, 0.)
    # Thin layers between the bearing body and the soffit (upper bearing plate, mortar joint) belong to the
    # bearing assembly: up to 8 cm, narrower than the support.
    upper = [l for l in layers if l['bis_m'] <= top + .005 and l['von_m'] >= -.02]
    plate = None
    if top <= .08 and all(l['breite_m'] is None or l['breite_m'] < .95 * support_width for l in upper):
        widths_upper = [l['breite_m'] for l in upper if l['breite_m']]
        if widths_upper and top > .015:
            plate = {'hoehe_m': round(top, 3), 'breite_m': round(float(max(widths_upper)), 3)}
        top = 0.
    sel = (depth >= narrow['von_m'] + .01) & (depth <= narrow['bis_m'] - .01)
    if sel.sum() < 20:
        return None
    form = _shape(x[sel], y[sel])
    height = narrow['bis_m'] - top
    width = narrow['breite_m']
    ratio = width / max(support_width, 1e-6)
    if height <= .1 and ratio < .45:
        kind = 'Concrete hinge (necking)'
    elif height <= .3:
        kind = 'Elastomeric bearing (deformation bearing) likely'
    else:
        kind = 'Pot, spherical or sliding bearing possible'
    return {'typ_hinweis': kind,
            'begruendung': [f'bearing body {height:.2f} m high, {width:.2f} m wide; substructure {support_width:.2f} m wide',
                            'on bearing plinth' if plinth else 'directly on bearing shelf/pier head'],
            **{key: value for key, value in form.items() if key != 'mitte_xy'},
            'hoehe_m': round(float(height), 3),
            'nicht_gesehen_oben_m': round(float(narrow['von_m'] - top), 3) if plate is None else 0.,
            'obere_platte_oder_fuge': plate,
            'lagersockel': ({'hoehe_m': round(plinth['bis_m'] - plinth['von_m'], 3), 'breite_m': plinth['breite_m']}
                            if plinth else None),
            'schichten_unter_ueberbau': layers[:12],
            '_mitte_xy': form['mitte_xy'], '_unten': narrow['bis_m'], '_oben': top, '_ids': ids[sel]}


def _build_args(item, up, ex):
    """Ready arguments for build_profile_part: bearing (semantic lager -> IfcBearing) and plinth."""
    bottom = np.asarray(item['unterkante_xyz'])
    if item['form'] == 'rund':
        r = item['durchmesser_m'] / 2
        t = np.linspace(0, 2 * np.pi, 33)[:-1]
        outline = np.c_[r * np.cos(t), r * np.sin(t)]
    else:
        outline = np.asarray(item.pop('_ecken_xy'), float)
    # build_profile_part frame with up=ex: profile u = ex x axis = -ey, v = ex -> (u, v) = (-y, x)
    outline = np.c_[-outline[:, 1], outline[:, 0]]
    args = {'lager': {'name': f"Bearing {item['id']}", 'semantic': 'lager', 'profile': {'outer': np.round(outline, 4).tolist()},
                      'origin': np.round(bottom, 4).tolist(), 'axis': np.round(up, 6).tolist(),
                      'length_m': round(max(item['hoehe_m'], .02), 4), 'up': np.round(ex, 6).tolist(),
                      'selection_id': item['selection_id'], 'profile_status': 'measured',
                      'uncertainty': f"bearing type only a hint ({item['typ_hinweis']}); internal build-up not visible"
                                     + (f"; top {item['nicht_gesehen_oben_m']:.2f} m up to the superstructure not seen"
                                        if item['nicht_gesehen_oben_m'] > .01 else '')}}
    sockel = item.get('lagersockel')
    if sockel:
        w = sockel['breite_m'] / 2
        so = np.array([[-w, -w], [w, -w], [w, w], [-w, w]])
        args['lagersockel'] = {'name': f"Bearing plinth {item['id']}", 'semantic': 'lagersockel',
                               'profile': {'outer': so.round(4).tolist()},
                               'origin': np.round(bottom - up * sockel['hoehe_m'], 4).tolist(), 'axis': np.round(up, 6).tolist(),
                               'length_m': sockel['hoehe_m'], 'up': np.round(ex, 6).tolist(),
                               'selection_id': item['selection_id'], 'profile_status': 'measured',
                               'uncertainty': 'Plinth assumed square with the measured width.'}
    return args
