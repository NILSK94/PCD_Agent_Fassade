"""Material hypotheses of bridge components from the scan colours (true source RGB only).

Colour in a scan depends on exposure, shadow, wetness, dirt and the camera, so the colour is never read
absolutely. Per component the points on its surface (<= tolerance from the built body, or a saved
selection) are compared with their surroundings:
  - lightness relative to the neighbourhood (exposure-normalised; shadow points L* < 8 dropped),
  - chroma and hue after a grey-world balance of the neighbourhood (a*, b* minus neighbourhood medians),
  - colour texture: median |L*| difference to the nearest neighbours within 3 cm (grainy asphalt and
    natural stone vs. smooth concrete and coated steel),
  - shares of vegetation green, rust, white markings and very dark points (condition indicators).
A coarse likelihood per material class is combined with the prior of the component type (a cap is
concrete, a surfacing is asphalt, a railing is steel ...). The result states how much the colour
moved the prior (farbbeleg) so a weak colour evidence is never sold as a finding. Material names
follow Pset_Baustoff/_Baustoff of the Objektkatalog Ingenieurbau (Stahlbeton, Asphalt, Stahl, ...).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# Feature centres and spreads: lightness relative to the neighbourhood, balanced chroma, balanced b*,
# colour texture (L* units). Deliberately broad - they separate classes only where colour differs.
CLASSES = {
    # Vertical concrete under sky light turns bluish (b* < 0): broad b* tolerance for concrete.
    "Stahlbeton": {"L": (1.05, .25), "C": (3., 4.), "b": (0., 5.), "tex": (2.5, 4.)},
    "Asphalt": {"L": (.9, .2), "C": (4., 3.), "b": (3., 2.5), "tex": (2.5, 4.)},
    "Stahl verzinkt": {"L": (1.3, .35), "C": (2., 2.5), "b": (-1., 4.), "tex": (4., 4.)},
    "Stahl beschichtet": {"L": (1., .4), "C": (18., 6.), "b": (0., 14.), "tex": (2., 4.)},
    "Stahl korrodiert": {"L": (.9, .3), "C": (14., 6.), "b": (12., 5.), "tex": (4., 4.)},
    "Elastomer": {"L": (.5, .2), "C": (2., 2.), "b": (0., 3.), "tex": (1.5, 4.)},
    "Holz": {"L": (1., .3), "C": (15., 6.), "b": (12., 6.), "tex": (3., 4.)},
    "Naturstein/Mauerwerk": {"L": (1.15, .3), "C": (8., 4.), "b": (5., 5.), "tex": (5., 4.)},
}
# Component priors (bridge_catalog semantics); unknown components get a flat prior.
PRIORS = {
    "kappe": {"Stahlbeton": .9, "Naturstein/Mauerwerk": .05},
    "fahrbahnplatte": {"Stahlbeton": .95}, "haupttraeger": {"Stahlbeton": .7, "Stahl beschichtet": .25},
    "quertraeger": {"Stahlbeton": .8, "Stahl beschichtet": .15}, "pfeiler": {"Stahlbeton": .85, "Naturstein/Mauerwerk": .1},
    "widerlager": {"Stahlbeton": .8, "Naturstein/Mauerwerk": .15}, "widerlagerwand": {"Stahlbeton": .8, "Naturstein/Mauerwerk": .15},
    "fluegelwand": {"Stahlbeton": .75, "Naturstein/Mauerwerk": .2}, "kammerwand": {"Stahlbeton": .9},
    "lagersockel": {"Stahlbeton": .9}, "lager": {"Elastomer": .5, "Stahl beschichtet": .3, "Stahl verzinkt": .1},
    "belag": {"Asphalt": .9, "Stahlbeton": .08}, "bordstein": {"Naturstein/Mauerwerk": .6, "Stahlbeton": .35},
    "gelaender": {"Stahl verzinkt": .55, "Stahl beschichtet": .35, "Holz": .05},
    "schutzeinrichtung": {"Stahl verzinkt": .85, "Stahl beschichtet": .1},
    "zaun": {"Stahl verzinkt": .6, "Stahl beschichtet": .3}, "laermschutzwand": {"Stahlbeton": .3, "Holz": .2, "Stahl beschichtet": .3},
    "betonschutzwand": {"Stahlbeton": .95}, "fundament": {"Stahlbeton": .95},
}
FLOOR = .02


def lab(rgb):
    c = np.asarray(rgb, float) / 255.
    c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]).T / np.array([.95047, 1., 1.08883])
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.c_[116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])]


def _surface_samples(element, step=1e-3):
    V, F = np.asarray(element['vertices'], float), np.asarray(element['faces'], int)
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    n = np.clip((area / step).astype(int), 1, 400)
    idx = np.repeat(np.arange(len(F)), n)
    if len(idx) > 400_000:
        idx = idx[np.random.default_rng(0).choice(len(idx), 400_000, replace=False)]
    r1, r2 = np.random.default_rng(1).random((2, len(idx)))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    return tri[idx, 0] + r1[:, None] * (tri[idx, 1] - tri[idx, 0]) + r2[:, None] * (tri[idx, 2] - tri[idx, 0])


def _region(scene, low, high, limit=1_500_000):
    pts = scene.points
    meta = getattr(scene, 'cloud_metadata', None)
    chunks = meta['chunks'] if meta else [{'start': i, 'count': min(262144, len(pts) - i)} for i in range(0, len(pts), 262144)]
    ids = []
    for chunk in chunks:
        if 'min' in chunk and (np.any(np.asarray(chunk['max']) < low) or np.any(np.asarray(chunk['min']) > high)):
            continue
        p = np.asarray(pts[chunk['start']:chunk['start'] + chunk['count']], float)
        m = np.flatnonzero(np.all((p >= low) & (p <= high), axis=1))
        ids.append(chunk['start'] + m)
    ids = np.concatenate(ids) if ids else np.empty(0, np.int64)
    if len(ids) > limit:
        ids = np.sort(np.random.default_rng(2).choice(ids, limit, replace=False))
    return ids


def features(points, colors, neighbourhood_colors):
    L = lab(colors)
    ref = lab(neighbourhood_colors)
    lit = L[:, 0] >= 8.
    ref_lit = ref[ref[:, 0] >= 8.]
    if lit.sum() < 30 or len(ref_lit) < 30:
        return None
    shadow = lit
    L, P = L[lit], points[lit]
    # White balance from the least chromatic neighbourhood points (grey surfaces), not from the mean colour:
    # vegetation or terrain around a bridge would otherwise tint grey concrete.
    ref_chroma = np.hypot(ref_lit[:, 1], ref_lit[:, 2])
    grey = ref_lit[ref_chroma <= np.quantile(ref_chroma, .2)]
    a0, b0, l0 = np.median(grey[:, 1]), np.median(grey[:, 2]), np.median(ref_lit[:, 0])
    a, b = L[:, 1] - a0, L[:, 2] - b0
    chroma = np.hypot(a, b)
    k = min(9, len(P))
    d, j = cKDTree(P).query(P, k=k)
    near = d[:, 1:] <= .03
    diff = np.abs(L[j[:, 1:], 0] - L[:, :1])
    masked = np.where(near, diff, np.nan)
    texture = float(np.nanmedian(masked)) if near.any() else float('nan')
    raw_chroma = np.hypot(L[:, 1], L[:, 2])
    return {'L_rel': float(np.median(L[:, 0]) / max(l0, 1.)), 'L_median': float(np.median(L[:, 0])),
            'chroma_bal': float(np.median(chroma)), 'b_bal': float(np.median(b)), 'a_bal': float(np.median(a)),
            'hue_bal_deg': float(np.degrees(np.arctan2(np.median(b), np.median(a))) % 360), 'textur_L': texture,
            'anteil_bewuchs': float(np.mean((L[:, 1] < -6) & (raw_chroma > 8))),
            'anteil_rost': float(np.mean((L[:, 1] > 6) & (L[:, 2] > 12))),
            'anteil_weiss': float(np.mean((L[:, 0] > 80) & (raw_chroma < 10))),
            'anteil_schatten': float(1 - shadow.mean()),
            'punkte': int(len(L))}


def classify(feat, semantic):
    like = {}
    for name, c in CLASSES.items():
        z = ((feat['L_rel'] - c['L'][0]) / c['L'][1]) ** 2 + ((feat['chroma_bal'] - c['C'][0]) / c['C'][1]) ** 2 \
            + ((feat['b_bal'] - c['b'][0]) / c['b'][1]) ** 2
        if np.isfinite(feat['textur_L']):
            z += ((feat['textur_L'] - c['tex'][0]) / c['tex'][1]) ** 2
        like[name] = float(np.exp(-z / 2))
    prior = PRIORS.get(str(semantic or '').lower())
    prior = {n: (prior or {}).get(n, FLOOR if prior else 1. / len(CLASSES)) for n in CLASSES}
    total_prior = sum(prior.values())
    post = {n: like[n] * prior[n] / total_prior for n in CLASSES}
    norm = sum(post.values()) or 1.
    post = {n: v / norm for n, v in post.items()}
    like_norm = sum(like.values()) or 1.
    colour_only = {n: v / like_norm for n, v in like.items()}
    ranking = sorted(post.items(), key=lambda kv: -kv[1])
    allowed = set(PRIORS.get(str(semantic or '').lower()) or CLASSES)  # semantic already canonical
    # A component type only takes materials it is built from; other colours are reported as deviation.
    ranking = [kv for kv in ranking if kv[0] in allowed] + [kv for kv in ranking if kv[0] not in allowed]
    norm_allowed = sum(p for n, p in ranking if n in allowed) or 1.
    ranking = [(n, p / norm_allowed if n in allowed else p) for n, p in ranking]
    best = ranking[0][0]
    prior_best = prior[best] / total_prior
    return ranking, colour_only, best, float(post[best] / max(prior_best, 1e-9)), prior


def analyze_material(scene, element_ids=None, selection_id=None, tolerance_m=.03, store=False, semantic=None):
    if scene.public().get('color_source') != 'source_rgb':
        raise ValueError('No genuine source colours (color_source != source_rgb): material estimation from RGB is not possible.')
    if not element_ids and not selection_id:
        raise ValueError('Provide element_ids (built elements) or selection_id.')
    targets = []
    for eid in element_ids or []:
        element = next((e for e in scene.state['elements'] if e['id'] == eid), None)
        if element is None or not element.get('vertices'):
            raise ValueError(f'Element {eid} is missing or has no mesh.')
        targets.append(('element', eid, element))
    if selection_id:
        targets.append(('selection', selection_id, None))
    bridge = scene.state.get('ifc', {}).get('asset', 'building') == 'bridge'   # same default as the export
    results = []
    for kind, key, element in targets:
        if kind == 'element':
            samples = _surface_samples(element)
            low, high = samples.min(0) - tolerance_m, samples.max(0) + tolerance_m
            ids = _region(scene, low, high)
            pts = np.asarray(scene.points[ids], float)
            d, _ = cKDTree(samples).query(pts, distance_upper_bound=2 * tolerance_m)
            own = ids[d <= tolerance_m]
            from .objektkatalog import canonical
            name = element.get('name')
            sem = canonical(semantic or element.get('semantic'), name, bridge)
        else:
            from .segmentation import load_selection
            own, _ = load_selection(scene, key)
            pts = np.asarray(scene.points[own], float)
            low, high = pts.min(0), pts.max(0)
            from .objektkatalog import canonical
            sem, name = canonical(semantic, '', bridge), f'Selection {key[:8]}'
        if len(own) > 300_000:
            own = np.sort(np.random.default_rng(3).choice(own, 300_000, replace=False))
        neighbourhood = _region(scene, low - 5., high + 5., limit=400_000)
        feat = features(np.asarray(scene.points[own], float), np.asarray(scene.colors[own]),
                        np.asarray(scene.colors[neighbourhood]))
        item = {'ziel': key, 'name': name, 'semantik': sem}
        if feat is None:
            item['befund'] = 'Too few lit points on the surface - no colour finding.'
            results.append(item)
            continue
        ranking, colour_only, best, ratio, prior = classify(feat, sem)
        # Without colour support the type prior alone decides: cap the confidence accordingly.
        confidence = float(min(ranking[0][1], .95 if ratio >= 1.3 else .8 if ratio >= .8 else .5))
        item.update({
            'baustoff': best, 'konfidenz': round(confidence, 2),
            'farbbeleg': ('stuetzt' if ratio >= 1.3 else 'neutral' if ratio >= .8 else 'widerspricht') + f' (factor {ratio:.2f})',
            'rangfolge': [[n, round(p, 3)] for n, p in ranking[:4]],
            'nur_farbe': sorted([[n, round(p, 3)] for n, p in colour_only.items()], key=lambda kv: -kv[1])[:4],
            'merkmale': {k: (round(v, 3) if isinstance(v, float) else v) for k, v in feat.items() if v is not None},
            'zustand': [text for share, text in ((feat['anteil_bewuchs'], 'vegetation/moss'), (feat['anteil_rost'], 'rust/rust streaks'),
                                                 (feat['anteil_weiss'], 'light coating/marking/efflorescence'))
                        if share >= .05],
            'Pset_Baustoff': {'_Baustoff': best},
        })
        colour_best = dict(colour_only).get(best, 0.)
        if item['nur_farbe'][0][0] != best and item['nur_farbe'][0][1] >= max(.3, 1.5 * colour_best) and colour_best < .2:
            item['abweichung'] = (f"Colour alone points to {item['nur_farbe'][0][0]} - the element prior keeps {best}; "
                                  'inspect visually (request_view mode=scan) and check semantic if needed.')
        if colour_only and max(p for _, p in item['nur_farbe']) < .35:
            item['hinweis'] = 'Colour alone barely separates the classes here (dark/achromatic colours); result mainly from the element type.'
        if store and kind == 'element':
            element['material'] = {'label': best, 'status': 'hypothesis', 'confidence': round(confidence, 2), 'basis': 'source_rgb',
                                   'method': 'analyze_material', 'farbbeleg': item['farbbeleg'], 'rangfolge': item['rangfolge'],
                                   'uncertainty': 'Scan RGB (exposure, shadow, dirt) plus element prior; no material test.'}
            scene.state['review'] = None
            scene.state['completion'] = None
            item['gespeichert'] = True
        results.append(item)
    summary = [f"{r['name'][:40]}: {r.get('baustoff', '-')} ({r.get('konfidenz', '-')}, colour {r.get('farbbeleg', '-')})"
               + (f"; {r['abweichung']}" if r.get('abweichung') else '') + (f"; condition {', '.join(r['zustand'])}" if r.get('zustand') else '')
               for r in results]
    return {'zusammenfassung': summary, 'bauteile': results,
            'methode': ('Colour relative to the 5 m neighbourhood (exposure, grey balance), colour texture, shares of vegetation/rust/white; '
                        'class likelihood x element prior. farbbeleg shows whether the colour supports the prior '
                        '(stuetzt = supports, neutral, widerspricht = contradicts).'),
            'next': 'On "widerspricht" or low confidence, check request_view mode=scan of the element; store=true saves '
                    'the hypothesis (export: Pset_Baustoff/_Baustoff with _Bemerkung).'}
