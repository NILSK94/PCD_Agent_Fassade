"""Deterministic geometric primitives: sampling, distances, statistics, voxels, boxes, sections."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_THRESHOLDS_M = (0.005, 0.01, 0.02, 0.05, 0.1)


def triangle_areas(vertices, faces):
    t = np.asarray(vertices, float)[np.asarray(faces, int)]
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


def sample_surface(vertices, faces, spacing=0.02, max_samples=200_000, min_samples=64, seed=0):
    """Area-weighted uniform surface samples and their (unit) face normals.

    Sample count = area / spacing^2, clipped to [min_samples, max_samples]."""
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, int)
    t = vertices[faces]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    total = float(area.sum())
    if total <= 0:
        return np.empty((0, 3)), np.empty((0, 3)), 0.0
    count = int(np.clip(total / spacing ** 2, min_samples, max_samples))
    rng = np.random.default_rng(seed)
    index = rng.choice(len(faces), size=count, p=area / total)
    uv = rng.random((count, 2))
    flip = uv.sum(axis=1) > 1
    uv[flip] = 1 - uv[flip]
    tri = t[index]
    points = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    normals = cross[index] / np.maximum(np.linalg.norm(cross[index], axis=1, keepdims=True), 1e-12)
    return points, normals, total


def point_to_mesh(points, vertices, faces, bound_spacing=0.05):
    """Exact Euclidean point-to-triangle distances.

    An upper bound from dense surface samples prunes triangles by box distance; meshes with
    many small triangles use the pruned BVH traversal of ``geometry.triangle_distance``."""
    from ..geometry import triangle_distance, triangle_distances
    points, vertices, faces = np.asarray(points, float), np.asarray(vertices, float), np.asarray(faces, int)
    if not len(points) or not len(faces):
        return np.full(len(points), np.nan)
    if len(faces) > 3000:
        return np.asarray(triangle_distance(points, vertices, faces))
    samples, _, _ = sample_surface(vertices, faces, spacing=bound_spacing, max_samples=400_000, min_samples=16, seed=7)
    best = cKDTree(np.vstack([samples, vertices])).query(points, workers=-1)[0]
    tri = vertices[faces]
    lower, upper = tri.min(axis=1), tri.max(axis=1)
    for k in range(len(faces)):
        gap = np.maximum(np.maximum(lower[k] - points, points - upper[k]), 0)
        candidates = np.flatnonzero(np.einsum("ij,ij->i", gap, gap) <= best ** 2 + 1e-18)
        if len(candidates):
            best[candidates] = np.minimum(best[candidates], triangle_distances(points[candidates], tri[k]))
    return best


def nearest(points, reference):
    if not len(reference):
        return np.full(len(points), np.nan), np.full(len(points), -1)
    distance, index = cKDTree(reference).query(points, workers=-1)
    return distance, index


def stats(distances):
    """Distance statistics; empty/missing input gives None values (never 0)."""
    d = np.asarray(distances, float)
    d = d[np.isfinite(d)]
    keys = ("n", "mean_m", "median_m", "std_m", "rmse_m", "p90_m", "p95_m", "p99_m", "max_m")
    if not len(d):
        return {k: (0 if k == "n" else None) for k in keys}
    return {"n": int(len(d)), "mean_m": float(d.mean()), "median_m": float(np.median(d)), "std_m": float(d.std()),
            "rmse_m": float(np.sqrt(np.mean(d ** 2))), "p90_m": float(np.percentile(d, 90)),
            "p95_m": float(np.percentile(d, 95)), "p99_m": float(np.percentile(d, 99)), "max_m": float(d.max())}


def coverage(distances, thresholds=DEFAULT_THRESHOLDS_M):
    d = np.asarray(distances, float)
    finite = d[np.isfinite(d)]
    if not len(finite):
        return {f"within_{round(t * 1000)}mm": None for t in thresholds}
    return {f"within_{round(t * 1000)}mm": float(np.mean(finite <= t)) for t in thresholds}


def filtered(distances, thresholds=DEFAULT_THRESHOLDS_M):
    """RMSE over distances <= threshold, ALWAYS reported with the retained percentage."""
    d = np.asarray(distances, float)
    d = d[np.isfinite(d)]
    out = {}
    for t in thresholds:
        kept = d[d <= t]
        tag = f"{round(t * 1000)}mm"
        out[f"filtered_rmse_{tag}_m"] = float(np.sqrt(np.mean(kept ** 2))) if len(kept) else None
        out[f"retained_{tag}_pct"] = float(100 * len(kept) / len(d)) if len(d) else None
    return out


def obb(points):
    """Principal-axis bounding box (extents descending, deterministic axis signs)."""
    p = np.asarray(points, float)
    if len(p) < 4:
        return None
    centre = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - centre, full_matrices=False)
    local = (p - centre) @ vt.T
    low, high = local.min(axis=0), local.max(axis=0)
    extents = high - low
    order = np.argsort(-extents)
    axes = vt[order].copy()
    for i in range(3):
        k = int(np.argmax(np.abs(axes[i])))
        if axes[i][k] < 0:
            axes[i] = -axes[i]
    return {"centre": centre + ((low + high) / 2) @ vt, "extents": extents[order], "axes": axes}


def axis_angle_deg(a, b):
    """Unsigned angle between two lines (direction sign ignored)."""
    c = abs(float(np.dot(a, b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))))


def is_closed(faces):
    faces = np.asarray(faces, int)
    if not len(faces):
        return False
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def mesh_volume(vertices, faces):
    t = np.asarray(vertices, float)[np.asarray(faces, int)]
    return float(abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6)


class VoxelGrid:
    """A shared, axis-aligned grid (common origin) so voxel sets of different models align."""

    def __init__(self, origin, voxel):
        self.origin, self.voxel = np.asarray(origin, float), float(voxel)

    def keys(self, ijk):
        ijk = np.asarray(ijk, np.int64)
        return (ijk[:, 0] << 42) ^ (ijk[:, 1] << 21) ^ ijk[:, 2]

    def solid(self, vertices, faces, max_voxels=4_000_000):
        """Voxel centres inside a closed mesh (z-ray parity per column). None if too large."""
        v, f = np.asarray(vertices, float), np.asarray(faces, int)
        lo = np.floor((v.min(axis=0) - self.origin) / self.voxel).astype(int)
        hi = np.ceil((v.max(axis=0) - self.origin) / self.voxel).astype(int)
        dims = hi - lo + 1
        if int(np.prod(dims.astype(np.int64))) > max_voxels:
            return None
        tri = v[f]
        cols_i, cols_j, zs = [], [], []
        for a, b, c in tri:
            (x0, y0), (x1, y1), (x2, y2) = a[:2], b[:2], c[:2]
            det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(det) < 1e-14:
                continue
            xs, ys = (min(x0, x1, x2), max(x0, x1, x2)), (min(y0, y1, y2), max(y0, y1, y2))
            i0 = int(np.ceil((xs[0] - self.origin[0]) / self.voxel - .5))
            i1 = int(np.floor((xs[1] - self.origin[0]) / self.voxel - .5))
            j0 = int(np.ceil((ys[0] - self.origin[1]) / self.voxel - .5))
            j1 = int(np.floor((ys[1] - self.origin[1]) / self.voxel - .5))
            if i1 < i0 or j1 < j0:
                continue
            ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
            px = self.origin[0] + (ii.ravel() + .5) * self.voxel
            py = self.origin[1] + (jj.ravel() + .5) * self.voxel
            l1 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
            l2 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
            l3 = 1 - l1 - l2
            # half-open edge rule avoids double counting on shared edges
            inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0) & ~((l1 == 0) & (l2 == 0)) & ~((l2 == 0) & (l3 == 0))
            if not inside.any():
                continue
            cols_i.append(ii.ravel()[inside])
            cols_j.append(jj.ravel()[inside])
            zs.append(l1[inside] * a[2] + l2[inside] * b[2] + l3[inside] * c[2])
        if not zs:
            return np.empty(0, np.int64)
        ci, cj, z = np.concatenate(cols_i), np.concatenate(cols_j), np.concatenate(zs)
        order = np.lexsort((z, cj, ci))
        ci, cj, z = ci[order], cj[order], z[order]
        column = ci.astype(np.int64) * 10_000_019 + cj
        starts = np.flatnonzero(np.r_[True, column[1:] != column[:-1]])
        ends = np.r_[starts[1:], len(column)]
        out = []
        for s, e in zip(starts, ends):
            zz = z[s:e]
            if len(zz) > 1:  # a column through a shared edge hits both triangles: count that crossing once
                zz = zz[np.r_[True, np.diff(zz) > 1e-9]]
            if len(zz) % 2:
                zz = zz[:-1]  # non-manifold column: ignore the unpaired crossing
            for z0, z1 in zip(zz[0::2], zz[1::2]):
                k0 = int(np.ceil((z0 - self.origin[2]) / self.voxel - .5))
                k1 = int(np.floor((z1 - self.origin[2]) / self.voxel - .5))
                if k1 >= k0:
                    k = np.arange(k0, k1 + 1)
                    out.append(np.c_[np.full(len(k), ci[s]), np.full(len(k), cj[s]), k])
        if not out:
            return np.empty(0, np.int64)
        return np.unique(self.keys(np.concatenate(out)))

    def shell(self, points):
        ijk = np.floor((np.asarray(points, float) - self.origin) / self.voxel).astype(np.int64)
        return np.unique(self.keys(ijk))


def iou(a, b):
    if a is None or b is None:
        return None
    union = len(np.union1d(a, b))
    return float(len(np.intersect1d(a, b, assume_unique=True)) / union) if union else None


def section_polygons(vertices, faces, origin, normal, u_axis):
    """Planar mesh section as shapely geometry in (u, v) coordinates."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union
    from ..timelapse import mesh_section
    segments = mesh_section(vertices, faces, origin, normal)
    if not len(segments):
        return None
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.asarray(u_axis, float) - np.dot(u_axis, n) * n
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(n, u)
    # snap to 1 micrometre so segments from neighbouring triangles share exact end points
    snap = lambda q: (round(float((q - origin) @ u), 6), round(float((q - origin) @ v), 6))  # noqa: E731
    lines = [LineString([snap(s[0]), snap(s[1])]) for s in segments if snap(s[0]) != snap(s[1])]
    if not lines:
        return None
    faces_2d = list(polygonize(unary_union(lines)))
    if not faces_2d:
        return None
    # even-odd rule: a face is solid when an odd number of section rings encloses it (keeps box-girder voids)
    rings = [face.exterior for face in faces_2d]
    from shapely.geometry import Polygon
    ring_polys = [Polygon(r) for r in rings]
    solid = [face for face in faces_2d
             if sum(p.contains(face.representative_point()) for p in ring_polys) % 2 == 1]
    return unary_union(solid) if solid else None
