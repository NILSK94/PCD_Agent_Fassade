"""Regular BIM components from a measured cross-section, exported as IfcExtrudedAreaSolid.

The agent measures the profile (e.g. a standard cross-section, Regelquerschnitt, from several section_series
stations) and supplies it in the same local frame that section_series uses:
u = unit(up x axis), v = axis x u. The profile is kept exactly as supplied; no
simplification to boxes or standard sections happens here.

Straight components are exported as IfcExtrudedAreaSolid. Curved or graded components follow
a measured 3D reference path (e.g. from derive_alignment): the identical profile is swept
along every path segment with mitred joints (bisector planes), so the body follows the
horizontal curve and the gradient instead of a straight chord. The sweep is the exact union
of the mitred segment prisms and is exported as a closed IfcTriangulatedFaceSet with the
profile and the path recorded as parameters.
"""
from __future__ import annotations

import numpy as np
import shapely

from .geometry import unit, vector
from .ifc_export import inspect_ifc
from .ifc_tools import parse_mesh
from .solids import closed_caps, projected_area


def _ring(points, label):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 4000 or not np.isfinite(points).all():
        raise ValueError(f"{label}: 3 to 4000 finite 2D points [u,v] in metres required.")
    return points


def profile_frame(axis, up=None):
    axis = unit(axis)
    up = unit([0, 0, 1] if up is None else up)
    side = np.cross(up, axis)
    if np.linalg.norm(side) < 1e-6:
        raise ValueError("up must not be parallel to the element axis.")
    u = unit(side)
    return axis, u, np.cross(axis, u)


def profile_polygon(profile):
    if not isinstance(profile, dict) or "outer" not in profile:
        raise ValueError("Provide profile: {outer:[[u,v],...], holes?:[[[u,v],...]]}.")
    outer = _ring(profile["outer"], "profile.outer")
    holes = [_ring(ring, "profile.holes") for ring in profile.get("holes") or []]
    if len(holes) > 64:
        raise ValueError("profile.holes: at most 64 voids.")
    polygon = shapely.Polygon(outer, holes)
    if not polygon.is_valid:
        raise ValueError("Profile is not a valid simple polygon (self-intersection or void outside the outline): "
                         + shapely.is_valid_reason(polygon))
    if polygon.area < 1e-6:
        raise ValueError("Profile area is too small.")
    return shapely.orient_polygons(polygon)


def extrude_profile(polygon, origin, axis, u, v, length):
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    uv, indices = np.unique(shapely.get_coordinates(triangles), axis=0, return_inverse=True)
    caps = indices.reshape(-1, 4)[:, :3]
    flat = np.column_stack((uv, np.zeros(len(uv))))
    area = projected_area(flat, caps)
    caps = caps[np.abs(area) > 1e-12]
    reverse = projected_area(flat, caps) < 0
    caps[reverse] = caps[reverse, ::-1]
    low = origin + np.outer(uv[:, 0], u) + np.outer(uv[:, 1], v)
    return closed_caps(low + axis * length, low, caps)


def simplify_path(path, tolerance):
    """Douglas-Peucker in 3D: drop axis vertices whose removal moves the polyline < tolerance.

    A measured alignment is sampled densely (about one vertex per metre); for gentle curves
    most vertices add no geometric information but multiply the body size (R=800 m: a 3.6 m
    chord deviates 2 mm from the arc).
    """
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
        if length < 1e-12:
            distance = np.linalg.norm(relative, axis=1)
        else:
            distance = np.linalg.norm(np.cross(relative, chord / length), axis=1)
        index = int(np.argmax(distance))
        if distance[index] > tolerance:
            middle = first + 1 + index
            keep[middle] = True
            stack += [(first, middle), (middle, last)]
    return path[keep]


def sweep_path(path, start_m=None, end_m=None, tolerance=.002):
    """Validated 3D polyline, trimmed to [start_m, end_m] (3D arc length) and simplified."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or not 2 <= len(path) <= 512 or not np.isfinite(path).all():
        raise ValueError("path: 2 to 512 finite 3D vertices [x,y,z] in metres required.")
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if np.any(lengths < 1e-4):
        raise ValueError("path: consecutive vertices must be at least 0.1 mm apart.")
    station = np.r_[0., np.cumsum(lengths)]
    start = 0. if start_m is None else float(start_m)
    end = station[-1] if end_m is None else float(end_m)
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end <= station[-1] + 1e-6):
        raise ValueError("start_m/end_m: 0 <= start_m < end_m <= path length (3D arc length).")
    end = min(end, station[-1])
    if not .005 <= end - start <= 2000:
        raise ValueError("Element length along path: 0.005 to 2000 metres.")
    inner = (station > start + 1e-6) & (station < end - 1e-6)
    at = lambda s: np.array([np.interp(s, station, path[:, k]) for k in range(3)])
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or not 0 <= tolerance <= .05:
        raise ValueError("path_tolerance_m: 0 to 0.05 metres.")
    return simplify_path(np.vstack([at(start), path[inner], at(end)]), tolerance)


def sweep_profile(polygon, path, up=None):
    """Closed mesh of the profile swept along a polyline with mitred joints.

    Each segment carries the section_series frame u=unit(up x t), v=t x u. At an interior
    vertex the ring lies in the bisector plane: the intersection of that plane with the
    generator lines of the neighbouring prisms (averaged; identical for pure plan or pure
    vertical curvature).
    """
    path = np.asarray(path, dtype=float)
    tangents = np.diff(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    frames = [profile_frame(t, up) for t in tangents]
    if np.any(np.einsum("ij,ij->i", tangents[:-1], tangents[1:]) < np.cos(np.radians(45))):
        raise ValueError("path: kink > 45 degrees between segments; provide a finer/smoother axis.")
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    uv, indices = np.unique(shapely.get_coordinates(triangles), axis=0, return_inverse=True)
    caps = indices.reshape(-1, 4)[:, :3]
    flat = np.column_stack((uv, np.zeros(len(uv))))
    caps = caps[np.abs(projected_area(flat, caps)) > 1e-12]
    reverse = projected_area(flat, caps) < 0
    caps[reverse] = caps[reverse, ::-1]
    edges = caps[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    a, b = edges[counts[inverse] == 1].T

    def ring(point, frame, plane):
        t, u, v = frame
        offset = np.outer(uv[:, 0], u) + np.outer(uv[:, 1], v)
        return point + offset - np.outer(offset @ plane / (t @ plane), t)

    rings = [ring(path[0], frames[0], frames[0][0])]
    for i in range(1, len(path) - 1):
        plane = tangents[i - 1] + tangents[i]
        plane /= np.linalg.norm(plane)
        rings.append((ring(path[i], frames[i - 1], plane) + ring(path[i], frames[i], plane)) / 2)
    rings.append(ring(path[-1], frames[-1], frames[-1][0]))
    size = len(uv)
    faces = [caps[:, ::-1], caps + size * (len(rings) - 1)]
    for j in range(len(rings) - 1):
        low, high = j * size, (j + 1) * size
        faces += [np.column_stack((b + high, a + high, a + low)), np.column_stack((b + high, a + low, b + low))]
    return np.vstack(rings), np.vstack(faces)


def build_profile_element(scene, args, old=None):
    """Return an element dict (not yet stored) for a regular profile extrusion or path sweep."""
    polygon = profile_polygon(args["profile"])
    outer = [list(p) for p in polygon.exterior.coords]
    holes = [[list(p) for p in ring.coords] for ring in polygon.interiors]
    swept = args.get("path") is not None
    if swept:
        if any(args.get(key) is not None for key in ("origin", "axis", "length_m")):
            raise ValueError("Provide either path (measured curved/inclined axis) OR origin/axis/length_m (straight).")
        tolerance = args.get("path_tolerance_m", .002)
        path = sweep_path(args["path"], args.get("start_m"), args.get("end_m"), tolerance)
        vertices, faces = sweep_profile(polygon, path, args.get("up"))
        origin = path[0]
        axis, u, v = profile_frame(path[1] - path[0], args.get("up"))
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        chord = (path[-1] - path[0]) / np.linalg.norm(path[-1] - path[0])
        relative = path - path[0]
        deviation = float(np.linalg.norm(relative - np.outer(relative @ chord, chord), axis=1).max())
        profile = {"origin": origin.tolist(), "direction": axis.tolist(), "x_axis": u.tolist(),
                   "outer": outer, "holes": holes, "depth_m": length, "path": path.tolist()}
    else:
        for key in ("origin", "axis", "length_m"):
            if args.get(key) is None:
                raise ValueError(key + " is missing (or provide path for a curved/inclined axis).")
        origin = vector(args["origin"])
        length = float(args["length_m"])
        if not np.isfinite(length) or not .005 <= length <= 1000:
            raise ValueError("length_m: 0.005 to 1000 metres.")
        axis, u, v = profile_frame(args["axis"], args.get("up"))
        vertices, faces = extrude_profile(polygon, origin, axis, u, v, length)
        profile = {"origin": origin.tolist(), "direction": axis.tolist(), "x_axis": u.tolist(),
                   "outer": outer, "holes": holes, "depth_m": length}
    mesh = parse_mesh(vertices, faces, "solid")
    bounds = polygon.bounds
    sources = [s for s in args.get("section_selection_ids") or [] if isinstance(s, str)][:64]
    evidence = {"source_hash": scene.state["source_hash"], "method": ("regular_profile_sweep" if swept else "regular_profile_extrusion"),
                "selection_id": args.get("selection_id"), "section_selection_ids": sources}
    if args.get("experiment_id"):
        evidence["experiment_id"] = args["experiment_id"]
    if args.get("replaces"):
        evidence["replaces"] = [str(r) for r in args["replaces"]][:32]
    if not (evidence["selection_id"] or sources or evidence.get("experiment_id")):
        raise ValueError("Provide measurement evidence: selection_id of the element points, section_selection_ids of the "
                         "sections or experiment_id of the profile derivation.")
    element = dict(old or {})
    element.pop("solidification", None)
    element.update(mesh)
    element.update(
        kind="mesh",
        name=str(args["name"])[:120],
        semantic=str(args.get("semantic", element.get("semantic", "other")))[:120],
        evidence=evidence,
        uncertainty=str(args.get("uncertainty", ""))[:2000],
        parameter_status={"geometry": "derived", "profile": args.get("profile_status", "measured"),
                          "semantic": "assumed"},
        parameters={"representation": ("regular_profile_sweep" if swept else "regular_profile_extrusion"),
                    "profile_name": str(args.get("profile_name", ""))[:120],
                    "origin": origin.tolist(), "axis": axis.tolist(), "u_axis": u.tolist(), "v_axis": v.tolist(),
                    "length_m": length, "profile_area_m2": float(polygon.area),
                    "profile_width_m": float(bounds[2] - bounds[0]), "profile_height_m": float(bounds[3] - bounds[1]),
                    "profile_vertex_count": len(outer) - 1, "profile_hole_count": len(holes),
                    "up": (np.asarray(args.get("up") or [0, 0, 1], float) / np.linalg.norm(args.get("up") or [0, 0, 1])).tolist(),
                    **({"path": profile["path"], "path_vertex_count": len(profile["path"]),
                        "path_input_vertex_count": len(args["path"]), "path_tolerance_m": float(tolerance),
                        "max_offset_from_chord_m": deviation} if swept else {})},
        solidification={"mode": ("regular_profile_sweep" if swept else "regular_profile_extrusion"), "profile": profile,
                        "thickness_status": "measured", "thickness_min_m": length, "thickness_max_m": length,
                        "source_surfaces": []},
    )
    if args.get("profile_status") not in (None, "measured", "derived", "assumed"):
        raise ValueError("profile_status: measured, derived or assumed.")
    return element


def check_profile_element(scene, element):
    _, report = inspect_ifc({**scene.state, "elements": [element]})
    body = report["elements"].get(element["id"], {})
    if report["issues"] or not body.get("closed") or not body.get("net_volume_m3"):
        raise ValueError("Profile body could not be read back as a closed IFC body: "
                         + "; ".join(report["issues"])[:500])
    return body


def free_mesh_parts(state):
    """Non-terrain components that are still free tessellations, not regular BIM bodies."""
    from .ifc_export import is_terrain
    return [{"id": e["id"], "name": e["name"], "semantic": e.get("semantic")}
            for e in state["elements"]
            if e["kind"] == "mesh" and not is_terrain(state, e)
            and not (e.get("solidification") or {}).get("profile")]
