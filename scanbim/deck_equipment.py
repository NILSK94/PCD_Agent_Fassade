"""Deck equipment (catalog key ausstattung) on a bridge: find, separate, measure and rebuild.

Railings, vehicle restraint systems (guardrails / crash barriers), fences, noise barriers and the
like run parallel to the axis in their own lateral "lane" above the running surface. Everything is
measured in the sweep frame of the measured axis (s station, u across left positive, v up):

1. Running surface per slice (highest dense layer, lateral median wider than any rail or post),
   deck extent and kerb steps; height above surface h for every point.
2. Lanes: lateral bins whose share of slices with points above the surface is high (continuous
   parts) - every lane is one longitudinal object; short or sparse clusters are discrete objects
   (masts, vehicles, people).
3. Per lane: continuous members as height bands present in (almost) every slice (handrail, rails,
   beam, mesh, panel) with their measured cross section; posts as the periodic elements that bridge
   the gaps between the bands. The period comes from the autocorrelation, all elements of one field
   from folding the evidence with that period (posts, intermediate posts), every single post is
   then located on its own. Missing or irregular posts are reported, never invented.
4. Per post: section, foot height, base plate (raised patch on the surface), anchor point
   (anchorage = post axis at the surface, world coordinates, 'verankerungen_xyz') and mounting (on
   the edge beam or on its side face).
5. Infill (vertical bars with spacing, mesh, closed panel), classification against the catalog
   (schutzeinrichtung, gelaender, zaun, laermschutzwand, betonschutzwand) with the reasons.

build_deck_equipment turns one lane into a BIM component that follows the catalog structure of the
sample IFC bridges: one IfcRailing (or wall) whose body holds one closed item per part (members
swept along the lane line, posts, base plates, infill), posts and anchors at the measured stations.
"""
from __future__ import annotations

import uuid
import warnings

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, signal

from . import stack_core as core

COLORS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189), (140, 86, 75),
          (227, 119, 194), (23, 190, 207)]
MAX_POINTS = 9_000_000
KINDS = {
    'schutzeinrichtung': ('IfcRailing', 'GUARDRAIL', 'Vehicle restraint system (guardrail)'),
    'gelaender': ('IfcRailing', 'HANDRAIL', 'Railing'),
    'zaun': ('IfcRailing', 'FENCE', 'Fence (protective/noise fence, mesh)'),
    'laermschutzwand': ('IfcWall', None, 'Noise barrier (closed wall)'),
    'betonschutzwand': ('IfcWall', 'PARAPET', 'Concrete barrier / parapet'),
    'unklar': ('IfcBuildingElementProxy', None, 'Unclear longitudinal object'),
}


# ------------------------------------------------------------------ points
def _corridor(scene, path, station, frames, s_range, u_range, v_range):
    """(s, u, v) and global source indices of all points in the corridor, full density."""
    margin = max(abs(u_range[0]), abs(u_range[1])) + max(abs(v_range[0]), abs(v_range[1])) + .2
    low, high = path.min(axis=0) - margin, path.max(axis=0) + margin
    points = scene.points
    meta = getattr(scene, 'cloud_metadata', None)
    chunks = meta['chunks'] if meta else [{'start': i, 'count': min(262144, len(points) - i)}
                                         for i in range(0, len(points), 262144)]
    keep, index, total = [], [], 0
    for chunk in chunks:
        if 'min' in chunk and (np.any(np.asarray(chunk['max']) < low) or np.any(np.asarray(chunk['min']) > high)):
            continue
        first = chunk['start']
        p = np.asarray(points[first:first + chunk['count']], dtype=float)
        box = np.flatnonzero(np.all((p >= low) & (p <= high), axis=1))
        if not len(box):
            continue
        s, u, v = core.project(p[box], path, station, frames)
        inside = ((s >= s_range[0]) & (s <= s_range[1]) & (u >= u_range[0]) & (u <= u_range[1])
                  & (v >= v_range[0]) & (v <= v_range[1]))
        if inside.any():
            keep.append(np.column_stack((s[inside], u[inside], v[inside])).astype(np.float32))
            index.append(first + box[inside])
            total += int(inside.sum())
    data = np.vstack(keep) if keep else np.empty((0, 3), np.float32)
    ids = np.concatenate(index) if index else np.empty(0, np.int64)
    if len(data) > MAX_POINTS:
        pick = np.sort(np.random.default_rng(5).choice(len(data), MAX_POINTS, replace=False))
        data, ids = data[pick], ids[pick]
    return data.astype(float), ids, total


# ------------------------------------------------------------------ surface
def _nanmedian_filter(a, width):
    pad = np.pad(a, (width // 2, width // 2), constant_values=np.nan)
    window = np.lib.stride_tricks.sliding_window_view(pad, width)
    count = np.isfinite(window).sum(-1)
    out = np.full(len(a), np.nan)
    ok = count >= max(2, width // 3)
    if ok.any():
        out[ok] = np.nanmedian(window[ok], axis=1)
    return out


def _surface(s, u, v, start, end, step, u_range, v_range, ub=.05, vb=.01):
    """Running surface v(s, u): highest dense layer per slice and lateral bin, lateral median wider than rails."""
    centres = start + step / 2 + step * np.arange(max(int(np.floor((end - start) / step)), 1))
    j = np.clip(((s - start) / step).astype(int), 0, len(centres) - 1)
    nu = int(np.ceil((u_range[1] - u_range[0]) / ub))
    nv = int(np.ceil((v_range[1] - v_range[0]) / vb))
    iu = np.clip(((u - u_range[0]) / ub).astype(int), 0, nu - 1)
    iv = np.clip(((v - v_range[0]) / vb).astype(int), 0, nv - 1)
    order = np.argsort(j, kind='stable')
    bounds = np.searchsorted(j[order], np.arange(len(centres) + 1))
    width = int(.75 / ub) | 1
    levels = v_range[0] + (np.arange(nv) + .5) * vb

    def layers(reference=None):
        lateral = np.full((len(centres), nu), np.nan)
        for k in range(len(centres)):
            idx = order[bounds[k]:bounds[k + 1]]
            if len(idx) < 50:
                continue
            hist = np.bincount(iu[idx] * nv + iv[idx], minlength=nu * nv).reshape(nu, nv).astype(float)
            hist = ndimage.uniform_filter1d(hist, 3, axis=1)
            peak = hist.max(axis=1, keepdims=True)
            strong = (hist >= np.maximum(.2 * peak, 2)) & (hist >= np.roll(hist, 1, 1)) & (hist >= np.roll(hist, -1, 1))
            if reference is not None:
                # Second pass: only layers near the median profile; a scan gap in the roadway of one
                # slice must not turn the deck soffit into the running surface.
                strong &= np.abs(levels[None, :] - np.nan_to_num(reference, nan=1e9)[:, None]) <= .25
            top = np.where(strong.any(1), nv - 1 - np.argmax(strong[:, ::-1], axis=1), -1)
            cand = np.where(top >= 0, levels[np.maximum(top, 0)], np.nan)
            lateral[k] = np.where(np.isfinite(cand), _nanmedian_filter(cand, width), np.nan)  # no surface beyond the edge
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # columns without any surface stay NaN
            return lateral, np.nanmedian(lateral, axis=0)

    lateral, med = layers()
    lateral, med = layers(med)
    uc = u_range[0] + (np.arange(nu) + .5) * ub
    coverage = np.isfinite(lateral).mean(axis=0)
    # Deck: contiguous run around the axis with full coverage and no jump (deck edge, terrain beyond).
    centre = int(np.argmin(np.abs(uc)))
    # Coverage relative to the axis: sparse or partly shadowed scans cover the surface in fewer slices.
    axis_cov = float(np.max(coverage[max(centre - 4, 0):centre + 5])) if nu else 0.
    good = (coverage >= max(.15, .5 * axis_cov)) & np.isfinite(med)
    if not good[max(centre - 2, 0):centre + 3].any():
        raise ValueError('No roadway surface found at the axis; check path (axis on the superstructure).')
    centre = max(range(max(centre - 2, 0), min(centre + 3, nu)), key=lambda i: good[i])

    def walk(i, direction):
        # Continue over short poorly covered stretches (posts, plinths, shadows) at the same height.
        skip = int(.35 / ub)
        while True:
            for jump in range(1, skip + 2):
                j = i + direction * jump
                if not 0 <= j < nu:
                    return i
                if good[j]:
                    break
            else:
                return i
            if abs(med[j] - med[i]) >= .3 * jump ** 0 or (jump > 1 and abs(med[j] - med[i]) >= .15):
                return i
            i = j

    lo, hi = walk(centre, -1), walk(centre, 1)
    deck = np.zeros(nu, bool)
    deck[lo:hi + 1] = True
    # Per slice: offset and cross-fall change relative to the median profile (robust line in u).
    coef = np.zeros((len(centres), 2))
    for k in range(len(centres)):
        d = lateral[k] - med
        ok = deck & np.isfinite(d)
        if ok.sum() < 10:
            coef[k] = np.nan
            continue
        x, y = uc[ok], d[ok]
        keep = np.ones(len(x), bool)
        for _ in range(3):
            b, a = np.polyfit(x[keep], y[keep], 1)
            r = y - (a + b * x)
            keep = np.abs(r) <= max(3 * 1.4826 * np.median(np.abs(r[keep])), .01)
        coef[k] = a, b
    for c in range(2):
        col = coef[:, c]
        bad = ~np.isfinite(col)
        col[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), col[~bad]) if (~bad).any() else 0
        coef[:, c] = ndimage.median_filter(col, 5, mode='nearest')
    edge = (float(uc[lo] - ub / 2), float(uc[hi] + ub / 2))
    profile = np.where(deck, med, np.nan)
    kerbs = []
    smooth = ndimage.median_filter(np.where(deck, med, 0), 3)
    jump = np.diff(smooth)
    for i in np.flatnonzero(deck[:-1] & deck[1:] & (np.abs(jump) >= .02)):
        span = smooth[min(i + 3, hi)] - smooth[max(i - 2, lo)]
        if .05 <= abs(span) <= .45 and (not kerbs or abs(kerbs[-1]['u_m'] - uc[i]) > .3):
            kerbs.append({'u_m': round(float(uc[i] + ub / 2), 3), 'stufe_m': round(float(span), 3)})
    return {'centres': centres, 'uc': uc, 'profile': profile, 'deck': deck, 'edge': edge, 'coef': coef,
            'coverage': coverage, 'kerbs': kerbs, 'ub': ub}


def surface_at(sur, s, u):
    u = np.clip(np.asarray(u, float), *sur['edge'])
    deck = sur['deck']
    base = np.interp(u, sur['uc'][deck], sur['profile'][deck])
    a = np.interp(s, sur['centres'], sur['coef'][:, 0])
    b = np.interp(s, sur['centres'], sur['coef'][:, 1])
    return base + a + b * u


# ------------------------------------------------------------------ lanes
def _lanes(s, u, h, start, end, low, high, cell=.02, slice_len=.25):
    nsl = max(int((end - start) / slice_len), 1)
    nu = int(np.ceil((high - low) / cell))
    iu = np.clip(((u - low) / cell).astype(int), 0, nu - 1)
    js = np.clip(((s - start) / slice_len).astype(int), 0, nsl - 1)
    key = np.unique(js.astype(np.int64) * nu + iu)
    share = np.bincount(key % nu, minlength=nu) / nsl
    centres = low + (np.arange(nu) + .5) * cell
    core_mask = ndimage.binary_closing(share >= .5, np.ones(3, bool))
    labels, count = ndimage.label(core_mask)
    lanes = []
    for k in range(1, count + 1):
        idx = np.flatnonzero(labels == k)
        # Sparse parts of the same object (posts behind a beam, spacers, a plinth) sit next to the
        # continuous core, possibly behind a small empty gap: extend up to 0.3 m over gaps <= 8 cm.
        reach, max_gap = int(.3 / cell), int(.08 / cell)

        def extend(first, step):
            last, gap, j = first, 0, first
            while True:
                j += step
                if not 0 <= j < nu or abs(j - first) > reach or labels[j]:
                    return last
                if share[j] >= .04:
                    last, gap = j, 0
                else:
                    gap += 1
                    if gap > max_gap:
                        return last

        a, b = extend(idx[0], -1), extend(idx[-1], 1)
        lanes.append([centres[a] - cell / 2, centres[b] + cell / 2, float(share[idx].max()),
                      float(centres[idx[np.argmax(share[idx])]])])
    # Neighbouring lanes may share a shoulder: split at the middle.
    for first, second in zip(lanes, lanes[1:]):
        if first[1] > second[0]:
            first[1] = second[0] = (first[1] + second[0]) / 2
    return lanes, {'u': centres, 'share': share}


def _bands(s, u, h, start, end, top_limit, hb=.02, slice_len=.25, consensus=.6):
    nsl = max(int((end - start) / slice_len), 1)
    nh = int(np.ceil(top_limit / hb)) + 1
    ih = np.clip((h / hb).astype(int), 0, nh - 1)
    js = np.clip(((s - start) / slice_len).astype(int), 0, nsl - 1)
    key = np.unique(js.astype(np.int64) * nh + ih)
    share = np.bincount(key % nh, minlength=nh)[:nh] / nsl
    present = np.flatnonzero(share >= .5)
    if not len(present):
        return [], share, 0.
    top = float((present.max() + 1) * hb)
    on = ndimage.binary_closing(share >= consensus, np.ones(3, bool)) & (np.arange(nh) * hb < top)
    labels, count = ndimage.label(on)
    bands = []
    for k in range(1, count + 1):
        idx = np.flatnonzero(labels == k)
        bands.append([float(idx[0] * hb), float((idx[-1] + 1) * hb)])
    return bands, share, top


def _member_profile(s, u, h, band, start, end, hb=.02, ub=.01, slice_len=.25):
    """Cross section of one continuous member: per height row the consensus u-range, linear left/right edges."""
    m = (h >= band[0]) & (h < band[1])
    if m.sum() < 30:
        return None
    nsl = max(int((end - start) / slice_len), 1)
    u0 = float(np.quantile(u[m], .002)) - .02
    nu = int(np.ceil((float(np.quantile(u[m], .998)) + .02 - u0) / ub)) + 1
    nh = int(np.ceil((band[1] - band[0]) / hb)) + 1
    iu = np.clip(((u[m] - u0) / ub).astype(int), 0, nu - 1)
    ih = np.clip(((h[m] - band[0]) / hb).astype(int), 0, nh - 1)
    js = np.clip(((s[m] - start) / slice_len).astype(int), 0, nsl - 1)
    key = np.unique((js.astype(np.int64) * nh + ih) * nu + iu)
    share = np.bincount(key % (nh * nu), minlength=nh * nu).reshape(nh, nu) / nsl
    rows = []
    for r in range(nh):
        row = share[r]
        if row.max() < .3:
            continue
        cols = np.flatnonzero(row >= max(.25, .4 * row.max()))
        rows.append((band[0] + (r + .5) * hb, u0 + cols[0] * ub, u0 + (cols[-1] + 1) * ub))
    if not rows:
        return None
    rows = np.asarray(rows)
    height = band[1] - band[0]
    if height >= .3 and len(rows) >= 5:
        left = np.polyfit(rows[:, 0], rows[:, 1], 1)
        right = np.polyfit(rows[:, 0], rows[:, 2], 1)
        thick = max(float(np.median(rows[:, 2] - rows[:, 1])), .02)
        mid = np.polyval((left + right) / 2, [band[0], band[1]])
        slope = float((left[0] + right[0]) / 2)
        quad = [[mid[0] - thick / 2, band[0]], [mid[0] + thick / 2, band[0]], [mid[1] + thick / 2, band[1]],
                [mid[1] - thick / 2, band[1]]]
        return {'h_m': [round(band[0], 3), round(band[1], 3)], 'u_m': [round(float(min(q[0] for q in quad)), 3),
                round(float(max(q[0] for q in quad)), 3)], 'dicke_m': round(thick, 3),
                'neigung_quer_m_pro_m': round(slope, 3), 'profil_uh': np.round(quad, 4).tolist()}
    ulo, uhi = float(np.median(rows[:, 1])), float(np.median(rows[:, 2]))
    if uhi - ulo < .02:
        ulo, uhi = (ulo + uhi) / 2 - .01, (ulo + uhi) / 2 + .01
    quad = [[ulo, band[0]], [uhi, band[0]], [uhi, band[1]], [ulo, band[1]]]
    return {'h_m': [round(band[0], 3), round(band[1], 3)], 'u_m': [round(ulo, 3), round(uhi, 3)],
            'dicke_m': round(uhi - ulo, 3), 'profil_uh': np.round(quad, 4).tolist()}


# ------------------------------------------------------------------ posts
def _evidence(s, u, h, start, end, bands, top, sb=.02, hb=.02):
    """Signal along s that peaks at posts: occupied cells in the gaps between continuous bands."""
    nh = int(np.ceil(max(top, .1) / hb)) + 1
    ih = np.clip((h / hb).astype(int), 0, nh - 1)
    hbins = (np.arange(nh) + .5) * hb
    gap = (hbins > .03) & (hbins < top)
    for a, b in bands:
        gap &= ~((hbins >= a) & (hbins < b))
    ns = int(np.ceil((end - start) / sb)) + 1
    js = np.clip(((s - start) / sb).astype(int), 0, ns - 1)
    if gap.sum() >= 3:
        g = gap[ih] & (h < top)
        cells = np.unique(js[g].astype(np.int64) * nh + ih[g])
        x = np.bincount(cells // nh, minlength=ns)[:ns].astype(float)
        mode = 'luecken_zwischen_baendern'
    else:
        g = (h > .03) & (h < top)
        iu = ((u[g] - u[g].min()) / .02).astype(np.int64)
        cells = np.unique((js[g].astype(np.int64) * 200 + iu) * nh + ih[g])
        x = np.bincount(cells // (200 * nh), minlength=ns)[:ns].astype(float)
        mode = 'zusaetzliche_belegung'
    x = ndimage.uniform_filter1d(x, 3)
    x = x - ndimage.median_filter(x, int(1. / sb) | 1, mode='nearest')
    return np.clip(x, 0, None), mode, gap


def _period(x, sb, low=.5, high=6.5):
    if len(x) * sb < 2 * low or not np.any(x > 0):
        return None, 0.
    y = x - x.mean()
    n = len(y)
    spec = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    ac = ac / max(ac[0], 1e-12) * n / np.maximum(n - np.arange(n), 1)  # unbiased
    lags = np.arange(n) * sb
    window = (lags >= low) & (lags <= min(high, .5 * n * sb))
    peaks, _ = signal.find_peaks(np.where(window, ac, -1), distance=max(int(.5 * low / sb), 1))
    peaks = [p for p in peaks if window[p] and ac[p] > 0]
    if not peaks:
        return None, 0.
    best = max(ac[p] for p in peaks)
    fundamental = min(p for p in peaks if ac[p] >= .6 * best)  # fundamental, not a common multiple
    return float(lags[fundamental]), float(ac[fundamental])


def _locate(x, sb, start, end, period):
    """All elements of one field from the folded evidence, then every instance located on its own."""
    ns = len(x)
    nphase = max(int(round(period / sb)), 4)
    # Fractional phase: a period that is no multiple of the bin must not smear the fold over the length.
    phase = np.minimum((np.mod(np.arange(ns) * sb, period) / period * nphase).astype(int), nphase - 1)
    folded = np.bincount(phase, weights=x, minlength=nphase) / np.maximum(np.bincount(phase, minlength=nphase), 1)
    wrapped = np.r_[folded[-3:], folded, folded[:3]]
    wrapped = ndimage.uniform_filter1d(wrapped, 3)
    peaks, props = signal.find_peaks(wrapped, prominence=.25 * wrapped.max())
    peaks = sorted({int((p - 3) % nphase) for p in peaks})
    if not peaks:
        peaks = [int(np.argmax(folded))]
    strength = {p: folded[p] for p in peaks}
    main = max(peaks, key=lambda p: strength[p])
    accepted = []
    for p in sorted(peaks, key=lambda q: -strength[q]):
        offset = (p - main) % nphase * period / nphase
        if strength[p] >= .3 * strength[main] and not any(
                min(abs(offset - o), period - abs(offset - o)) < .1 for _, o in accepted):
            accepted.append((p, offset))
    # Search window below half the distance between elements of one field (pairs of posts).
    gaps = [min(abs(a - b), period - abs(a - b)) for i, (_, a) in enumerate(accepted) for _, b in accepted[i + 1:]]
    search = max(int(min(.2 * period, .3, .45 * min(gaps, default=1.)) / sb), 2)
    families = []
    for p, offset in accepted:
        items = []
        k0 = p * period / nphase / sb
        for centre in np.arange(k0, ns, period / sb):
            c = int(round(centre))
            a, b = max(c - search, 0), min(c + search + 1, ns)
            if b - a < 3:
                continue
            m = a + int(np.argmax(x[a:b]))
            w = slice(max(m - 3, 0), min(m + 4, ns))
            weight = x[w]
            pos = float(np.sum(weight * np.arange(w.start, w.stop)) / weight.sum()) if weight.sum() > 0 else float(m)
            items.append([start + (pos + .5) * sb, float(x[m]), c])
        if not items:
            continue
        items = np.asarray(items)
        ref = np.median(np.sort(items[:, 1])[-max(3, len(items) // 2):])
        present = items[:, 1] >= .35 * ref
        families.append({'offset': offset, 'stations': items[:, 0], 'strength': items[:, 1] / max(ref, 1e-9),
                         'present': present, 'expected': start + (items[:, 2] + .5) * sb,
                         'level': float(strength[p] / max(strength[main], 1e-9))})
    return families, folded


def _regular(stations):
    """Spacing statistics of the located posts: regular grid fit, gaps (missing posts), irregular fields."""
    st = np.sort(stations)
    if len(st) < 3:
        return {'anzahl': int(len(st))}
    d = np.diff(st)
    spacing = float(np.median(d))
    k = np.round((st - st[0]) / spacing).astype(int)
    a, b = np.polyfit(k, st, 1)[::-1]
    residual = st - (a + b * k)
    missing = [round(float(a + b * kk), 3) for kk in sorted(set(range(k.max() + 1)) - set(k))]
    irregular = [[round(float(st[i]), 3), round(float(st[i + 1]), 3), round(float(d[i]), 3)]
                 for i in np.flatnonzero(np.abs(d - b * np.round(d / b)) > max(.05, .04 * b))]
    return {'anzahl': int(len(st)), 'abstand_m': round(float(b), 4), 'abstand_median_m': round(spacing, 4),
            'raster_rms_m': round(float(np.sqrt(np.mean(residual ** 2))), 4),
            'raster_max_abweichung_m': round(float(np.abs(residual).max()), 4),
            'fehlende_pfosten_station_m': missing[:40], 'unregelmaessige_felder': irregular[:20]}


def _foot(heights, bin_=.01, gap=.04):
    """Lower end of the continuous post body: walk down from the surface until an empty stretch."""
    low = -1.
    bins = np.arange(low, .2 + bin_, bin_)
    count = np.histogram(heights, bins)[0]
    i = len(count) - 1
    empty = 0
    foot_index = i
    while i >= 0:
        if count[i] > 0:
            empty = 0
            foot_index = i
        else:
            empty += 1
            if empty * bin_ >= gap:
                break
        i -= 1
    return float(round(min(bins[foot_index], 0.), 3))


def _post_details(s, u, h, sv, stations, gap, top, lane, edge, hb=.02):
    """Section, foot, base plate and anchor of every located post."""
    nh = len(gap)
    ih = np.clip((h / hb).astype(int), 0, nh - 1)
    in_gap = gap[ih] & (h > .03) & (h < top)
    posts = []
    order = np.argsort(s)
    ss = s[order]
    for sp in stations:
        a, b = np.searchsorted(ss, [sp - .35, sp + .35])
        idx = order[a:b]
        if len(idx) < 10:
            posts.append(None)
            continue
        ds = s[idx] - sp
        near = idx[np.abs(ds) <= .1]
        body = near[in_gap[near]] if in_gap[near].sum() >= 8 else near[(h[near] > .05) & (h[near] < top)]
        if len(body) < 8:
            posts.append(None)
            continue
        s_lo, s_hi = np.quantile(s[body], [.05, .95])
        u_lo, u_hi = np.quantile(u[body], [.05, .95])
        uc = float(np.median(u[body]))
        sc = float((s_lo + s_hi) / 2)
        column = idx[(np.abs(s[idx] - sc) <= max((s_hi - s_lo) / 2, .02) + .01) & (u[idx] >= u_lo - .02) & (u[idx] <= u_hi + .02)]
        foot = _foot(h[column]) if len(column) else 0.
        head = float(np.quantile(h[column][h[column] < top + .15], .995)) if np.any(h[column] < top + .15) else top
        # Raised patch on the surface around the foot (base plate, 1..6 cm above the surface).
        ring = idx[(np.abs(s[idx] - sc) <= .25) & (np.abs(u[idx] - uc) <= .25)]
        raised = ring[(h[ring] > .012) & (h[ring] < .07)]
        far = idx[(np.abs(s[idx] - sc) > .3) & (np.abs(u[idx] - uc) <= .25) & (h[idx] > .012) & (h[idx] < .07)]
        plate = None
        if len(raised) >= 15:
            area_near = (.5 * .5)
            density_near = len(raised) / area_near
            density_far = len(far) / max(.1 * .5, 1e-9)
            if density_near > 2.5 * density_far:
                ps = np.quantile(s[raised], [.05, .95])
                pu = np.quantile(u[raised], [.05, .95])
                if ps[1] - ps[0] > (s_hi - s_lo) + .04 and pu[1] - pu[0] > (u_hi - u_lo) + .04:
                    plate = {'s_m': [round(float(ps[0] - sp), 3), round(float(ps[1] - sp), 3)],
                             'u_m': [round(float(pu[0]), 3), round(float(pu[1]), 3)],
                             'dicke_m': round(float(np.quantile(h[raised], .9)), 3)}
        # Mounting values are categorical API values (German; 'seitlich...' = side-mounted at the
        # superstructure/edge beam face, 'aufgesetzt...' = top-mounted with base plate, 'auf der
        # Oberflaeche...' = on the surface without detected base plate); logic tests the prefix.
        mounting = ('seitlich am Ueberbau-/Kappenrand (Pfosten reicht unter die Oberflaeche)' if foot < -.06 else
                    'aufgesetzt mit Fussplatte' if plate else
                    'auf der Oberflaeche (Fussplatte nicht nachgewiesen: einbetoniert, Huelse oder verdeckt)')
        posts.append({'station_m': round(sc, 4), 'u_m': round(uc, 4),
                      'querschnitt_m': [round(float(s_hi - s_lo), 3), round(float(u_hi - u_lo), 3)],
                      'fuss_h_m': round(foot, 3), 'kopf_h_m': round(head, 3), 'fussplatte': plate, 'befestigung': mounting})
    return posts


def _infill(s, u, h, band, start, end, sb=.01, hb=.02):
    """Vertical bars (short period), mesh or closed panel inside a tall band."""
    a, b = band[0] + .04, band[1] - .04
    m = (h >= a) & (h < b)
    if band[1] - band[0] < .45 or m.sum() < 200:
        return None
    ns = int(np.ceil((end - start) / sb)) + 1
    nh = int(np.ceil((b - a) / hb))
    js = np.clip(((s[m] - start) / sb).astype(int), 0, ns - 1)
    ih = np.clip(((h[m] - a) / hb).astype(int), 0, nh - 1)
    cells = np.unique(js.astype(np.int64) * nh + ih)
    occupied = np.bincount(cells // nh, minlength=ns)[:ns].astype(float)
    covered = np.flatnonzero(occupied > 0)
    if len(covered) < 20:
        return None
    span = slice(covered[0], covered[-1] + 1)
    fill = float(len(cells) / max((span.stop - span.start) * nh, 1))
    period, strength = _period(occupied[span] - ndimage.uniform_filter1d(occupied[span], int(.5 / sb) | 1), sb, .06, .45)
    # Infill kinds are categorical API values: closed (wall/panel), vertical infill bars, mesh.
    if fill >= .85:
        kind = 'geschlossen (Wand/Paneel)'
    elif period and strength >= .45:
        kind = 'vertikale Fuellstaebe'
    else:
        kind = 'Gitter/Netz'
    out = {'art': kind, 'belegung': round(fill, 3), 'h_m': [round(band[0], 3), round(band[1], 3)]}
    if kind == 'vertikale Fuellstaebe':
        bar = (occupied[span] > .5 * nh).mean() * period
        smooth = ndimage.uniform_filter1d(occupied, 3)
        peaks, _ = signal.find_peaks(smooth, distance=max(int(.6 * period / sb), 1), height=.3 * nh)
        stations = []
        for pk in peaks:
            w = slice(max(pk - 2, 0), min(pk + 3, ns))
            weight = smooth[w]
            stations.append(start + (float(np.sum(weight * np.arange(w.start, w.stop)) / weight.sum()) + .5) * sb)
        out.update(stababstand_m=round(period, 3), lichter_abstand_m=round(max(period - bar, 0), 3),
                   periodenstaerke=round(strength, 2), staebe_gemessen=len(stations),
                   stab_stationen_m=np.round(stations, 3).tolist())
    return out


def _classify(top, bands, members, infill, regular, width):
    reasons = []
    tall = [m for m in members if m['h_m'][1] - m['h_m'][0] >= .5]
    beam = [m for m in members if .15 <= m['h_m'][1] - m['h_m'][0] <= .5 and .35 <= m['h_m'][0] and m['h_m'][1] <= 1.05]
    posts = regular.get('anzahl', 0) >= 3
    fill = (infill or {}).get('belegung', 0)
    if tall and fill >= .85 and top >= 1.5:
        reasons.append(f'closed surface up to {top:.2f} m')
        return 'laermschutzwand', reasons
    if tall and fill >= .85 and not posts and width >= .25:
        reasons.append(f'solid body without posts, {width:.2f} m wide, {top:.2f} m high')
        return 'betonschutzwand', reasons
    if beam and top <= 1.5 and posts:
        reasons.append(f'rail/top rail {beam[0]["h_m"][0]:.2f}-{beam[0]["h_m"][1]:.2f} m above the surface, '
                       f'posts every {regular.get("abstand_m", 0):.2f} m, total height {top:.2f} m')
        return 'schutzeinrichtung', reasons
    if top >= 1.6:
        reasons.append(f'height {top:.2f} m, infill {(infill or {}).get("art", "none")}')
        return 'zaun', reasons
    if .8 <= top < 1.6 and posts:
        reasons.append(f'height {top:.2f} m with handrail/rails, posts every {regular.get("abstand_m", 0):.2f} m, '
                       f'infill {(infill or {}).get("art", "none")}')
        return 'gelaender', reasons
    reasons.append(f'height {top:.2f} m, {len(members)} continuous bands, posts {"yes" if posts else "no"}')
    return 'unklar', reasons


def _discrete(s, u, h, lanes_info, path, station, frames, sur, cell=.2):
    """Clusters above the surface not explained by a lane: masts, signs, vehicles, people."""
    keep = h > .3
    for lane in lanes_info:
        inside = (u >= lane['u_range_m'][0] - .1) & (u <= lane['u_range_m'][1] + .1)
        keep &= ~(inside & (h <= lane['hoehe_m'] + .3))
    if keep.sum() < 30:
        return []
    ss, uu, hh = s[keep], u[keep], h[keep]
    s0, u0 = ss.min(), uu.min()
    grid = np.zeros((int((ss.max() - s0) / cell) + 1, int((uu.max() - u0) / cell) + 1), int)
    i, j = ((ss - s0) / cell).astype(int), ((uu - u0) / cell).astype(int)
    np.add.at(grid, (i, j), 1)
    labels, count = ndimage.label(grid >= 3, np.ones((3, 3), bool))
    point_label = labels[i, j]
    objects = []
    for k in range(1, count + 1):
        m = point_label == k
        if m.sum() < 30:
            continue
        sl, sh = np.quantile(ss[m], [.01, .99])
        ul, uh = np.quantile(uu[m], [.01, .99])
        top = float(np.quantile(hh[m], .99))
        ls, lu = sh - sl, uh - ul
        low = float(np.quantile(hh[m], .02))
        if top < .5 or m.sum() < 50:
            continue
        # Hint values are categorical API values (floating, mast/pile, vehicle, person, object).
        hint = ('schwebend (Bewuchs, Ueberhang, Leitung)' if low > .6 else
                'mast/pfahl' if max(ls, lu) <= .7 and top >= 2.5 else
                'fahrzeug (temporaer)' if 2.5 <= max(ls, lu) <= 8 and 1.3 <= min(ls, lu) <= 2.8 and top <= 3.8 else
                'person/beweglich (temporaer)' if max(ls, lu) <= 1.2 and 1. <= top <= 2.2 else 'objekt')
        sc, ucen = float((sl + sh) / 2), float((ul + uh) / 2)
        world = core.to_world(np.array([sc]), np.array([ucen]), surface_at(sur, np.array([sc]), np.array([ucen])),
                              path, station, frames)[0]
        objects.append({'station_m': [round(float(sl), 2), round(float(sh), 2)], 'u_m': [round(float(ul), 2), round(float(uh), 2)],
                        'hoehe_m': round(top, 2), 'punkte': int(m.sum()), 'hinweis': hint,
                        'fusspunkt_xyz': np.round(world, 3).tolist()})
    return sorted(objects, key=lambda o: -o['punkte'])[:20]


# ------------------------------------------------------------------ main
def detect_deck_equipment(scene, path=None, start_m=None, end_m=None, u_range=None, max_height_m=6.,
                          slice_step=.5, min_lane_share=.5):
    if path is None:
        items = scene.state.get('alignments') or []
        if not items:
            raise ValueError('Provide path (measured axis) or run derive_alignment / fit_alignment_elements first.')
        path = items[-1]['path']
    path, station, frames = core.axis(path)
    length = float(station[-1])
    start = 0. if start_m is None else max(float(start_m), 0.)
    end = length if end_m is None else min(float(end_m), length)
    if end - start < 3:
        raise ValueError('Station range must be at least 3 m.')
    if u_range is None:
        u_range = [-20., 20.]
    u_range = [float(u_range[0]), float(u_range[1])]
    max_height = float(np.clip(max_height_m, 1., 8.))
    v_range = [-1.2, max_height + 1.]
    data, source_ids, total = _corridor(scene, path, station, frames, (start, end), u_range, v_range)
    if len(data) < 5000:
        raise ValueError('Too few points in the axis corridor; check path and u_range.')
    s, u, v = data.T
    notes = []
    if start_m is None and end_m is None:
        # The axis may run past the bridge ends (approach roads, a long fit): use the longest stretch with
        # running surface near the axis (gaps up to 2 m bridged).
        near_axis = (np.abs(u) < 1.5) & (np.abs(v) < .4)
        bins = np.zeros(int(np.ceil((end - start) / .5)) + 1, bool)
        bins[np.clip(((s[near_axis] - start) / .5).astype(int), 0, len(bins) - 1)] = True
        filled = ndimage.binary_closing(bins, np.ones(5, bool))
        labels, count = ndimage.label(filled)
        if count:
            sizes = np.bincount(labels.ravel())[1:]
            k = int(np.argmax(sizes)) + 1
            idx = np.flatnonzero(labels == k)
            new_start, new_end = start + idx[0] * .5, min(start + (idx[-1] + 1) * .5, end)
            if new_end - new_start >= 3 and (new_start > start + 1 or new_end < end - 1):
                notes.append(f'Station range limited to the roadway at the axis: {new_start:.1f}-{new_end:.1f} m '
                             f'(axis {start:.1f}-{end:.1f} m).')
                keep = (s >= new_start) & (s <= new_end)
                s, u, v, source_ids = s[keep], u[keep], v[keep], source_ids[keep]
                data = data[keep]
                start, end = new_start, new_end
    sur = _surface(s, u, v, start, end, float(slice_step), u_range, v_range)
    h = v - surface_at(sur, s, u)
    # Sharpness check: a wrong axis (skewed, offset, too long) smears the slices; then lanes cannot be found.
    on_deck = (u >= sur['edge'][0]) & (u <= sur['edge'][1]) & (np.abs(h) < .15)
    scatter = float(1.4826 * np.median(np.abs(h[on_deck]))) if on_deck.sum() > 100 else float('nan')
    width = sur['edge'][1] - sur['edge'][0]
    if not np.isfinite(scatter) or scatter > .03 or width < 3.:
        notes.append(f'Roadway surface blurred in the axis frame (scatter {scatter:.3f} m, width {width:.1f} m): the axis probably '
                     'does not fit the superstructure (skewed, offset or too long). First improve the axis with derive_alignment + '
                     'fit_alignment_elements or section_stack element_axis, then detect again.')
    edge = sur['edge']
    outside = 1.
    near = (u >= edge[0] - outside) & (u <= edge[1] + outside)
    obj = near & (h > .05) & (h < max_height)
    lanes, lane_profile = _lanes(s[obj], u[obj], h[obj], start, end, edge[0] - outside, edge[1] + outside)
    lanes = [lane for lane in lanes if lane[2] >= min_lane_share]
    results, internals = [], []
    for index, (a, b, share, peak) in enumerate(lanes):
        m = near & (u >= a) & (u <= b) & (h > -1.) & (h < max_height)
        ls, lu, lh, lv, lids = s[m], u[m], h[m], v[m], source_ids[m]
        # Local surface under the lane (the profile is a lateral median): densest layer within +-8 cm.
        wide = near & (u >= a - .3) & (u <= b + .3) & (np.abs(h) < .08)
        dz = 0.
        if wide.sum() >= 200:
            hist, bins_ = np.histogram(h[wide], np.arange(-.08, .0801, .005))
            dz = float(bins_[np.argmax(hist)] + .0025)
            lh = lh - dz
        above = lh > .03
        bands, share_h, top = _bands(ls[above], lu[above], lh[above], start, end, max_height)
        if top < .15:
            continue
        members = [p for p in (_member_profile(ls[above], lu[above], lh[above], band, start, end) for band in bands) if p]
        infill = None
        for band in sorted(bands, key=lambda bb: bb[0] - bb[1]):
            infill = _infill(ls[above], lu[above], lh[above], band, start, end)
            if infill:
                break
        x, mode, gap = _evidence(ls[above], lu[above], lh[above], start, end, bands, top)
        if mode == 'zusaetzliche_belegung' and infill and infill.get('stababstand_m'):
            # Without a gap band the bars dominate: average them out over one bar spacing.
            x = ndimage.uniform_filter1d(x, max(int(round(infill['stababstand_m'] / .02)), 1))
            x = np.clip(x - ndimage.median_filter(x, int(1. / .02) | 1, mode='nearest'), 0, None)
        period, strength = _period(x, .02)
        families, folded = (_locate(x, .02, start, end, period) if period and strength >= .25 else ([], None))
        for _ in range(2):
            # Refine the period from the located posts (the autocorrelation is quantised to the bin).
            if not families or families[0]['present'].sum() < 4:
                break
            st_ = families[0]['stations'][families[0]['present']]
            k_ = np.round((st_ - st_[0]) / period)
            refined = float(np.polyfit(k_, st_, 1)[0])
            if abs(refined - period) < .002 or not .5 <= refined <= 6.5:
                break
            period = refined
            families, folded = _locate(x, .02, start, end, period)
        posts, regular, extra = [], {}, []
        if families:
            main = families[0]
            stations = main['stations'][main['present']]
            posts = [p for p in _post_details(ls, lu, lh, lv, stations, gap, top, (a, b), edge) if p]
            regular = _regular(np.array([p['station_m'] for p in posts]))
            regular['periode_autokorrelation_m'] = round(period, 4)
            regular['periodenstaerke'] = round(strength, 2)
            regular['nachweis'] = mode
            for fam in families[1:]:
                present = fam['present'].mean()
                if present >= .6:
                    offset = fam['offset'] if fam['offset'] <= period / 2 else fam['offset'] - period
                    # Categorical API values: post pair (double post), intermediate post, intermediate member.
                    kind_ = ('Pfostenpaar (Doppelpfosten)' if abs(offset) <= .45 and fam['level'] >= .6 else
                             'Zwischenpfosten' if fam['level'] >= .6 else 'Zwischenglied (Abstandhalter, Stoss, Halter)')
                    members_ = [d for d in _post_details(ls, lu, lh, lv, fam['stations'][fam['present']], gap, top, (a, b), edge) if d]
                    extra.append({'art': kind_, 'versatz_zum_pfosten_m': round(float(offset), 3),
                                  'staerke_relativ': round(fam['level'], 2), 'anteil_der_felder': round(float(present), 2),
                                  'stationen_m': [d['station_m'] for d in members_][:80],
                                  'u_m': round(float(np.median([d['u_m'] for d in members_])), 3) if members_ else None,
                                  'h_m': [round(float(np.median([d['fuss_h_m'] for d in members_])), 3),
                                          round(float(np.median([d['kopf_h_m'] for d in members_])), 3)] if members_ else None,
                                  'querschnitt_m': np.round(np.median([d['querschnitt_m'] for d in members_], axis=0), 3).tolist()
                                  if members_ else None})
        width = float(b - a)
        kind, reasons = _classify(top, bands, members, infill, regular, width)
        ifc_class, predefined, label = KINDS[kind]
        u_ref = float(np.median([p['u_m'] for p in posts])) if posts else float(peak)
        side = 'links' if u_ref > 0 else 'rechts'
        st_line = np.unique(np.r_[np.arange(start, end, 1.), end])
        world = core.to_world(st_line, np.full(len(st_line), u_ref), surface_at(sur, st_line, np.full(len(st_line), u_ref)) + dz,
                              path, station, frames)
        anchors = []
        for p in posts:
            sp = np.array([p['station_m']])
            up = np.array([p['u_m']])
            hp = (p['fuss_h_m'] / 2 if p['befestigung'].startswith('seitlich') else 0.)
            xyz = core.to_world(sp, up, surface_at(sur, sp, up) + dz + hp, path, station, frames)[0]
            anchors.append(np.round(xyz, 4).tolist())
        sections = np.array([p['querschnitt_m'] for p in posts]) if posts else np.zeros((0, 2))
        drift = None
        if len(posts) >= 4:
            ps = np.array([[p['station_m'], p['u_m']] for p in posts])
            slope = np.polyfit(ps[:, 0], ps[:, 1], 1)[0]
            drift = float(slope * np.ptp(ps[:, 0]))
        plates = [p['fussplatte'] for p in posts if p['fussplatte']]
        mountings = {}
        for p in posts:
            mountings[p['befestigung']] = mountings.get(p['befestigung'], 0) + 1
        lane_id = f'L{index + 1}'
        from .segmentation import save_selection
        own = (lh > .03) & (lh < top + .1)
        selection = save_selection(scene, lids[own], len(data) < total) if own.sum() >= 20 else None
        item = {
            'id': lane_id, 'klasse': kind, 'bezeichnung': label, 'begruendung': reasons,
            'ifc': {'class': ifc_class, 'predefined_type': predefined},
            'seite': side, 'u_m': round(u_ref, 3), 'oberflaeche_dz_m': round(dz, 4), 'selection_id': selection, 'u_range_m': [round(a, 3), round(b, 3)],
            'abstand_zur_kante_m': round(float(min(abs(u_ref - edge[0]), abs(u_ref - edge[1]))), 3),
            'auf_ueberbau': bool(edge[0] <= u_ref <= edge[1]), 'belegung_laengs': round(share, 2),
            'querdrift_pfosten_m': round(drift, 3) if drift is not None else None,
            'hoehe_m': round(top, 3), 'baender': [[round(x0, 3), round(x1, 3)] for x0, x1 in bands],
            'durchgehende_teile': members, 'fuellung': infill,
            'pfosten': {**regular, 'querschnitt_median_m': np.round(np.median(sections, axis=0), 3).tolist() if len(sections) else None,
                        'kopf_h_median_m': round(float(np.median([p['kopf_h_m'] for p in posts])), 3) if posts else None,
                        'befestigung': mountings,
                        'fussplatte_median': ({k: np.round(np.median([pl[k] for pl in plates], axis=0), 3).tolist()
                                               for k in ('s_m', 'u_m', 'dicke_m')} if len(plates) >= max(2, .4 * len(posts)) else None),
                        'zusatzglieder_je_feld': extra},
            'verankerungen_xyz': anchors[:120], 'pfosten_einzeln': posts[:120],
            'linie_xyz': np.round(core.simplify_path(world, .003), 4).tolist(),
        }
        results.append(item)
        internals.append({'lane': lane_id, 'x': x, 'folded': folded, 'ls': ls, 'lh': lh, 'lu': lu})
    lanes_info = [{'u_range_m': r['u_range_m'], 'hoehe_m': r['hoehe_m']} for r in results]
    objects = _discrete(s[near], u[near], h[near], lanes_info, path, station, frames, sur)
    detection_id = uuid.uuid4().hex[:10]
    stored = {'id': detection_id, 'path': path.tolist(), 'start_m': start, 'end_m': end,
              'surface': {'centres': sur['centres'].tolist(), 'uc': sur['uc'][sur['deck']].tolist(),
                          'profile': sur['profile'][sur['deck']].tolist(), 'coef': sur['coef'].tolist(), 'edge': list(sur['edge'])},
              'lanes': results}
    memory = scene.state.setdefault('equipment_detections', [])
    memory.append(stored)
    del memory[:-4]
    deck_u = sur['uc'][sur['deck']]
    result = {
        'detection_id': detection_id, 'stationsbereich_m': [round(start, 3), round(end, 3)],
        'punkte': {'im_korridor': int(total), 'ausgewertet': int(len(s))},
        'oberflaeche': {'ueberbau_u_m': [round(edge[0], 3), round(edge[1], 3)], 'bordkanten': sur['kerbs'],
                        'streuung_m': round(scatter, 4) if np.isfinite(scatter) else None,
                        'profil_uv': np.round(np.column_stack((deck_u[::6], sur['profile'][sur['deck']][::6])), 3).tolist()},
        'zusammenfassung': [f"{r['id']} {r['bezeichnung']} u={r['u_m']:.2f} m H={r['hoehe_m']:.2f} m, posts "
                            f"{r['pfosten'].get('anzahl', 0)} x {r['pfosten'].get('abstand_m', '-')} m, "
                            f"{', '.join(f'{k}: {v}' for k, v in r['pfosten'].get('befestigung', {}).items())[:90]}, "
                            f"infill {(r['fuellung'] or {}).get('art', '-')}" for r in results]
                           + [f"Single object {o['hinweis']} H={o['hoehe_m']} m at s={o['station_m']}" for o in objects[:5]],
        'objekte_laengs': results, 'einzelobjekte': objects,
        'image': _render(scene, sur, s, u, v, h, results, internals, objects, start, end),
        'warnings': notes + _warnings(results, objects),
        'next': ('Per longitudinal object check class, post grid (missing/irregular bays), base plates and anchorages '
                 '(image, request_view at verankerungen_xyz). Then build with build_deck_equipment(detection_id, lane=id); '
                 'check deviations with inspect_fit/section_stack. Build-up of the samples: bridge_catalog components:'
                 '["schutzeinrichtung","gelaender","ausstattung"]. Single objects: masts/signs separately if needed; '
                 'vehicles/people are temporary and are not modelled.'),
    }
    return result


def _warnings(lanes, objects):
    out = []
    for lane in lanes:
        posts = lane['pfosten']
        if lane.get('querdrift_pfosten_m') is not None and abs(lane['querdrift_pfosten_m']) > .15:
            out.append(f"{lane['id']}: posts drift {lane['querdrift_pfosten_m']:+.2f} m laterally over the length - axis not "
                       'parallel to the structure (arc instead of tangent?) or object skewed. One object can thus split into two '
                       'lanes. Improve the axis with section_stack element_axis or fit_alignment_elements(line_points=edge lines) '
                       'and detect again.')
        if posts.get('fehlende_pfosten_station_m'):
            out.append(f"{lane['id']} {lane['bezeichnung']}: {len(posts['fehlende_pfosten_station_m'])} posts in the grid not "
                       "found (occluded or really missing) - do not add them without a visual check.")
        if posts.get('unregelmaessige_felder'):
            out.append(f"{lane['id']}: {len(posts['unregelmaessige_felder'])} bays deviate from the post grid (splice, joint, adjustment bay?).")
        if lane['klasse'] == 'unklar':
            out.append(f"{lane['id']}: class unclear - check section/view.")
        if not posts.get('anzahl'):
            out.append(f"{lane['id']}: no regular posts found.")
    if any(o['hinweis'].startswith('mast') for o in objects):
        out.append('Mast/pole found as a single object (lighting, sign?) - not part of the railing.')
    return out


def _render(scene, sur, s, u, v, h, lanes, internals, objects, start, end):
    width = 1500
    u_lo, u_hi = sur['edge'][0] - 1.2, sur['edge'][1] + 1.2
    v_lo = float(np.nanmin(sur['profile'])) - .6
    v_hi = v_lo + 4.5
    scale = min((width - 80) / (u_hi - u_lo), 420 / (v_hi - v_lo))
    cell = .03
    m = (u >= u_lo) & (u < u_hi) & (v >= v_lo) & (v < v_hi)
    nu, nv = int((u_hi - u_lo) / cell), int((v_hi - v_lo) / cell)
    nsl = max(int((end - start) / .5), 1)
    key = np.unique((np.clip(((s[m] - start) / .5).astype(int), 0, nsl - 1).astype(np.int64) * nu
                     + ((u[m] - u_lo) / cell).astype(int)) * nv + ((v[m] - v_lo) / cell).astype(int))
    occ = np.bincount(key % (nu * nv), minlength=nu * nv).reshape(nu, nv) / nsl
    strip_h = 110
    height = int((v_hi - v_lo) * scale) + 50 + len(lanes) * (strip_h + 20) + 20
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    heat = (255 - np.clip(occ.T[::-1] * 255 * 1.6, 0, 255)).astype(np.uint8)
    tile = Image.fromarray(heat, 'L').resize((int(nu * cell * scale), int(nv * cell * scale)), Image.NEAREST)
    image.paste(tile.convert('RGB'), (40, 30))

    def xy(uu, vv):
        return 40 + (uu - u_lo) * scale, 30 + (v_hi - vv) * scale

    deck_u = sur['uc'][sur['deck']]
    base = sur['profile'][sur['deck']]
    draw.line([xy(a, b) for a, b in zip(deck_u, base)], fill=(120, 120, 120), width=2)
    for k, lane in enumerate(lanes):
        color = COLORS[k % len(COLORS)]
        surf = float(np.interp(np.clip(lane['u_m'], *sur['edge']), deck_u, base))
        x0, y0 = xy(lane['u_range_m'][0], surf + lane['hoehe_m'])
        x1, y1 = xy(lane['u_range_m'][1], surf)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        draw.text((x0, y0 - 14), f"{lane['id']} {lane['klasse']}", fill=color)
    draw.text((40, 8), f'Cross-section {start:.1f}-{end:.1f} m (grey: share of slices with points), line: roadway surface, '
              'box: longitudinal object', fill=(0, 0, 0))
    top = int((v_hi - v_lo) * scale) + 45
    for k, (lane, internal) in enumerate(zip(lanes, internals)):
        color = COLORS[k % len(COLORS)]
        y0 = top + k * (strip_h + 20)
        hmax = max(lane['hoehe_m'] + .2, .5)
        sc = (width - 80) / (end - start)
        ls, lh = internal['ls'], internal['lh']
        mm = (lh > -.2) & (lh < hmax)
        ns, nh = int((end - start) / .02), strip_h
        img = np.zeros((nh, ns))
        np.add.at(img, ((nh - 1 - ((lh[mm] + .2) / (hmax + .2) * (nh - 1))).astype(int).clip(0, nh - 1),
                        ((ls[mm] - start) / .02).astype(int).clip(0, ns - 1)), 1)
        img = (255 - np.clip(img / max(np.quantile(img[img > 0], .8), 1) * 255, 0, 255)).astype(np.uint8)
        image.paste(Image.fromarray(img, 'L').resize((width - 80, strip_h)).convert('RGB'), (40, y0 + 14))
        for p in lane['pfosten_einzeln']:
            x = 40 + (p['station_m'] - start) * sc
            draw.line([(x, y0 + 14 + strip_h), (x, y0 + 14 + strip_h + 6)], fill=color, width=2)
        for station_missing in lane['pfosten'].get('fehlende_pfosten_station_m', []):
            x = 40 + (station_missing - start) * sc
            draw.line([(x, y0 + 14 + strip_h), (x, y0 + 14 + strip_h + 6)], fill=(255, 0, 0), width=1)
        pst = lane['pfosten']
        draw.text((40, y0), f"{lane['id']} {lane['bezeichnung']}: u={lane['u_m']:.2f} m, height {lane['hoehe_m']:.2f} m, "
                  f"posts {pst.get('anzahl', 0)} / spacing {pst.get('abstand_m', '-')} m (ticks below; red = missing in grid)",
                  fill=color)
    name = f'equipment-{uuid.uuid4().hex[:10]}.png'
    image.save(scene.folder / name)
    return {'file': name, 'model_image_detail': 'high',
            'note': 'Top: cross-section over all slices with longitudinal objects. Below, per object, the s-h view '
                    '(station against height above the surface) with the posts found.'}


# ------------------------------------------------------------------ build
def _box(corners_suv, path, station, frames):
    """Closed box from 8 corners given as (s, u, v) in the axis frame, outward oriented."""
    c = np.asarray(corners_suv, float)
    world = core.to_world(c[:, 0], c[:, 1], c[:, 2], path, station, frames)
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
             [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return world, np.asarray(faces)


def _cuboid(s0, s1, u0, u1, v0, v1, path, station, frames, top_shift=(0., 0.)):
    du, dv = top_shift
    corners = [[s0, u0, v0], [s1, u0, v0], [s1, u1, v0], [s0, u1, v0],
               [s0, u0 + du, v1], [s1, u0 + du, v1], [s1, u1 + du, v1], [s0, u1 + du, v1]]
    return _box(corners, path, station, frames)


def build_deck_equipment(scene, detection_id=None, lane=None, name=None, parts=None, start_m=None, end_m=None):
    """Element dict (not stored) for one detected lane: one closed item per part, catalog structure."""
    from .profile_parts import profile_polygon, sweep_profile
    items = scene.state.get('equipment_detections') or []
    detection = next((d for d in items if d['id'] == detection_id), None) if detection_id else (items[-1] if items else None)
    if detection is None:
        raise ValueError('detection_id unknown: run detect_deck_equipment first.')
    found = next((x for x in detection['lanes'] if x['id'] == lane), None)
    if found is None:
        raise ValueError('lane: provide an id from objekte_laengs, e.g. ' + ', '.join(x['id'] for x in detection['lanes']))
    wanted = set(parts or ('durchgehende_teile', 'pfosten', 'fussplatten', 'fuellung'))
    path, station, frames = core.axis(detection['path'])
    sur = detection['surface']
    sur = {'centres': np.asarray(sur['centres']), 'uc': np.asarray(sur['uc']), 'profile': np.asarray(sur['profile']),
           'deck': np.ones(len(sur['uc']), bool), 'coef': np.asarray(sur['coef']), 'edge': tuple(sur['edge'])}
    start = detection['start_m'] if start_m is None else max(float(start_m), detection['start_m'])
    end = detection['end_m'] if end_m is None else min(float(end_m), detection['end_m'])
    posts = [p for p in found['pfosten_einzeln'] if start - .05 <= p['station_m'] <= end + .05]
    u_ref = found['u_m']
    if posts:
        start = min(start, posts[0]['station_m'] - .1) if start_m is None else start
        end = max(end, posts[-1]['station_m'] + .1) if end_m is None else end
        start, end = max(start, detection['start_m']), min(end, detection['end_m'])
    st = np.unique(np.r_[np.arange(start, end, .5), end])
    dz = found.get('oberflaeche_dz_m', 0.)
    line = core.to_world(st, np.full(len(st), u_ref), surface_at(sur, st, np.full(len(st), u_ref)) + dz, path, station, frames)
    vertices, faces, ranges = [], [], []

    def add(name_, role, v_, f_):
        offset = sum(len(x) for x in vertices)
        start_face = sum(len(x) for x in faces)
        vertices.append(np.asarray(v_, float))
        faces.append(np.asarray(f_, int) + offset)
        ranges.append({'name': name_, 'rolle': role, 'faces': [start_face, len(f_)]})

    infill = found.get('fuellung')
    bars = bool('fuellung' in wanted and infill and infill['art'] == 'vertikale Fuellstaebe' and len(posts) >= 2)
    for member in found['durchgehende_teile']:
        height = member['h_m'][1] - member['h_m'][0]
        role = 'fuellung' if height >= .5 else 'holm/planke' if height >= .12 else 'handlauf/gurt'
        if role == 'fuellung' and (bars or 'fuellung' not in wanted):
            continue  # bars replace the band; without fuellung no panel
        if role != 'fuellung' and 'durchgehende_teile' not in wanted:
            continue
        quad = np.asarray(member['profil_uh'], float)
        label_ = f'{role} {member["h_m"][0]:.2f}-{member["h_m"][1]:.2f} m'
        if role == 'fuellung' and infill and infill['art'] == 'Gitter/Netz':
            # A mesh is no 10 cm block: thin panel in the measured (possibly inclined) mid plane.
            mid = (quad[0, 0] + quad[1, 0]) / 2, (quad[2, 0] + quad[3, 0]) / 2
            quad = np.array([[mid[0] - .01, quad[0, 1]], [mid[0] + .01, quad[1, 1]], [mid[1] + .01, quad[2, 1]],
                             [mid[1] - .01, quad[3, 1]]])
            label_ += ' (mesh surface as 2 cm panel, thickness assumed)'
        # Profile relative to the lane line (u_ref on the surface); sweep frame u = up x t as the axis frame.
        poly = profile_polygon({'outer': np.column_stack((quad[:, 0] - u_ref, quad[:, 1])).tolist()})
        v_, f_ = sweep_profile(poly, line, None)
        add(label_, role, v_, f_)
    section = (found['pfosten'].get('querschnitt_median_m') or [.06, .1])
    plate = found['pfosten'].get('fussplatte_median')
    for p in posts:
        sp, up = p['station_m'], p['u_m']
        ds, du = max(min(p['querschnitt_m'][0], .4), .03), max(min(p['querschnitt_m'][1], .4), .03)
        ds, du = (ds + section[0]) / 2, (du + section[1]) / 2
        base = float(surface_at(sur, np.array([sp]), np.array([up]))[0]) + dz
        foot = p['fuss_h_m'] if p['befestigung'].startswith('seitlich') else 0.
        head = max(p['kopf_h_m'], found['hoehe_m'] - .02) if found['klasse'] != 'schutzeinrichtung' else p['kopf_h_m']
        if 'pfosten' in wanted:
            v_, f_ = _cuboid(sp - ds / 2, sp + ds / 2, up - du / 2, up + du / 2, base + foot + (plate['dicke_m'] if plate else 0.),
                             base + head, path, station, frames)
            add(f'Post s={sp:.2f}', 'pfosten', v_, f_)
        if 'fussplatten' in wanted and plate and not p['befestigung'].startswith('seitlich'):
            v_, f_ = _cuboid(sp + plate['s_m'][0], sp + plate['s_m'][1], plate['u_m'][0] + up - u_ref,
                             plate['u_m'][1] + up - u_ref, base, base + max(plate['dicke_m'], .01), path, station, frames)
            add(f'Base plate s={sp:.2f}', 'fussplatte', v_, f_)
    head_median = found['pfosten'].get('kopf_h_median_m') or found['hoehe_m']
    for extra in found['pfosten'].get('zusatzglieder_je_feld') or []:
        if 'pfosten' not in wanted or not extra['art'].startswith(('Pfostenpaar', 'Zwischenpfosten')):
            continue
        ue = extra.get('u_m') if extra.get('u_m') is not None else u_ref
        h0, h1 = extra.get('h_m') or [0., head_median]
        ds, du = [float(np.clip(x_, .02, .3)) for x_ in (extra.get('querschnitt_m') or section)]
        for sp in extra['stationen_m']:
            if not start - .05 <= sp <= end + .05:
                continue
            base = float(surface_at(sur, np.array([sp]), np.array([ue]))[0]) + dz
            v_, f_ = _cuboid(sp - ds / 2, sp + ds / 2, ue - du / 2, ue + du / 2, base + max(h0, 0.), base + max(h1, h0 + .05),
                             path, station, frames)
            add(f"{extra['art']} s={sp:.2f}", 'pfosten', v_, f_)
    if bars:
        band = next((m for m in found['durchgehende_teile'] if m['h_m'] == infill['h_m']), None)
        if band is not None:
            spacing = infill['stababstand_m']
            bar = float(np.clip(spacing - infill.get('lichter_abstand_m', .7 * spacing), .012, .04))
            depth = float(np.clip(band['dicke_m'], .012, .05))
            uc = (band['u_m'][0] + band['u_m'][1]) / 2
            stations = [p['station_m'] for p in posts]
            # Bars hang between a lower and an upper chord at the band ends (derived, 4 cm high).
            for h0 in (band['h_m'][0], band['h_m'][1] - .04):
                chord = [[uc - u_ref - depth / 2 - .005, h0], [uc - u_ref + depth / 2 + .005, h0],
                         [uc - u_ref + depth / 2 + .005, h0 + .04], [uc - u_ref - depth / 2 - .005, h0 + .04]]
                v_, f_ = sweep_profile(profile_polygon({'outer': chord}), line, None)
                add(f'chord {h0:.2f}-{h0 + .04:.2f} m (derived: bar ends)', 'gurt', v_, f_)
            measured = np.asarray(infill.get('stab_stationen_m') or [], float)
            for a_, b_ in zip(stations, stations[1:]):
                inside = measured[(measured > a_) & (measured < b_)]
                count = int(np.floor((b_ - a_) / spacing))
                if len(inside) < .6 * max(count - 1, 1):
                    # Too few bars seen in this field (occlusion): regular spacing as derived fill.
                    inside = a_ + (b_ - a_ - (count - 1) * spacing) / 2 + spacing * np.arange(max(count, 0))
                for sb_ in inside:
                    if min(sb_ - a_, b_ - sb_) < .5 * spacing:
                        continue
                    base = float(surface_at(sur, np.array([sb_]), np.array([uc]))[0]) + dz
                    v_, f_ = _cuboid(sb_ - bar / 2, sb_ + bar / 2, uc - depth / 2, uc + depth / 2,
                                     base + band['h_m'][0], base + band['h_m'][1], path, station, frames)
                    add(f'Infill bar s={sb_:.2f}', 'fuellstab', v_, f_)
    if not vertices:
        raise ValueError('No buildable parts for this selection (check parts, start_m/end_m).')
    vertices = np.vstack(vertices)
    faces = np.vstack(faces)
    if len(vertices) > 50000 or len(faces) > 100000:
        raise ValueError('Too many parts for one mesh: split the range with start_m/end_m or build parts without fuellung.')
    kind = found['klasse']
    ifc_class, predefined, label = KINDS[kind]
    anchors = [a for a, p in zip(found['verankerungen_xyz'], found['pfosten_einzeln']) if start - .05 <= p['station_m'] <= end + .05]
    element = {
        'kind': 'mesh', 'name': str(name or f"{label} {found['seite']} ({found['id']})")[:120], 'semantic': kind,
        'vertices': vertices.tolist(), 'faces': faces.tolist(), 'geometry_role': 'solid',
        'evidence': {'source_hash': scene.state['source_hash'], 'method': 'deck_equipment', 'detection_id': detection['id'],
                     'lane': found['id'], 'selection_id': found.get('selection_id')},
        'parameter_status': {'geometry': 'derived', 'semantic': 'derived', 'posts': 'measured', 'members': 'measured'},
        'uncertainty': ('Continuous parts as measured consensus cross-sections (rectangle/trapezoid), posts as cuboids with '
                        'measured cross-section at measured stations; rail/handrail profile shape simplified.'),
        'parameters': {'representation': 'equipment_assembly', 'klasse': kind, 'lane': found['id'], 'u_m': u_ref,
                       'start_m': start, 'end_m': end, 'parts': ranges,
                       'pfosten_stationen_m': [p['station_m'] for p in posts], 'verankerungen_xyz': anchors,
                       'pfostenabstand_m': found['pfosten'].get('abstand_m'), 'hoehe_m': found['hoehe_m'],
                       'befestigung': found['pfosten'].get('befestigung'), 'fuellung': infill, 'line_xyz': line.tolist()},
        'ifc': {k: v for k, v in (('class', ifc_class), ('predefined_type', predefined)) if v},
    }
    return element
