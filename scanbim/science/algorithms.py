"""Deterministic algorithm classification of agent-written code (AST + call evidence).

The agent's own description is recorded but NOT used for classification. Every
assigned family lists the code evidence (imports, calls, names) that triggered it.
"""
from __future__ import annotations

import ast
import difflib
import re

# family -> patterns matched against dotted call names / attribute names / imports
FAMILIES = {
    "point_cloud_preprocessing": [r"iter_point_blocks", r"\bastype\b", r"source_indices"],
    "filtering": [r"percentile", r"quantile", r"\bisfinite\b", r"median_abs", r"mask"],
    "noise_reduction": [r"gaussian_filter", r"median_filter", r"savgol", r"uniform_filter", r"smooth"],
    "downsampling": [r"voxel", r"\bunique\b.*axis", r"downsampl", r"linspace\(0,\s*len"],
    "clustering": [r"DBSCAN", r"dbscan", r"fcluster", r"linkage", r"kmeans", r"connected_components", r"\blabel\b"],
    "segmentation": [r"segment", r"region_grow", r"watershed", r"ndimage\.label"],
    "plane_detection": [r"ransac", r"RANSAC", r"plane", r"\bsvd\b", r"normal"],
    "primitive_fitting": [r"lstsq", r"least_squares", r"\bminimize\b", r"circle", r"cylinder", r"fit_"],
    "profile_detection": [r"profile", r"outline", r"contour", r"convex_hull", r"ConvexHull", r"alpha_shape", r"concave"],
    "gradient_analysis": [r"gradient", r"\bdiff\b", r"slope", r"grade", r"neigung"],
    "cross_section_analysis": [r"section", r"slice", r"schnitt", r"station"],
    "curve_fitting": [r"polyfit", r"UnivariateSpline", r"splprep", r"CubicSpline", r"interp1d", r"clothoid", r"spline"],
    "surface_reconstruction": [r"Delaunay", r"triangulat", r"griddata", r"marching", r"faces"],
    "spatial_relationship_analysis": [r"cKDTree", r"KDTree", r"query_ball", r"distance_matrix", r"cdist", r"adjacen", r"contact"],
    "semantic_classification": [r"classif", r"semantic", r"\bclass_", r"label_"],
    "structural_interpretation": [r"girder", r"pier", r"deck", r"bearing", r"abutment", r"traeger", r"pfeiler", r"lager", r"kappe"],
    "visualisation": [r"overlays", r"matplotlib", r"imshow", r"PIL", r"colors"],
    "ifc_geometry_generation": [r"vertices", r"\bfaces\b", r"extru", r"sweep", r"mesh"],
    "geometric_validation": [r"rms", r"residual", r"deviation", r"abweich", r"within_tol", r"hausdorff"],
    "statistics_histogram": [r"histogram", r"bincount", r"\bmean\b", r"\bstd\b"],
}
# keep only strong evidence for weak, generic families
WEAK = {"filtering", "statistics_histogram", "point_cloud_preprocessing", "visualisation", "ifc_geometry_generation"}


def analyse_code(code):
    """Imports, called names and families with evidence. Syntax errors are reported, not guessed."""
    result = {"syntax_ok": True, "imports": [], "calls": [], "functions": [], "loops": 0, "lines": code.count("\n") + 1,
              "families": {}, "primary_family": "unclassified"}
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        result.update(syntax_ok=False, syntax_error=f"line {error.lineno}: {error.msg}")
        tree = None
    names = []
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                result["imports"] += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                result["imports"] += [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Call):
                names.append(_dotted(node.func))
            elif isinstance(node, ast.FunctionDef):
                result["functions"].append(node.name)
            elif isinstance(node, (ast.For, ast.While)):
                result["loops"] += 1
            elif isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
    result["calls"] = sorted({n for n in names if n})
    haystack = "\n".join(result["imports"] + result["calls"] + result["functions"])
    for family, patterns in FAMILIES.items():
        hits = sorted({m.group(0) for p in patterns for m in re.finditer(p, haystack, flags=re.IGNORECASE)})
        if hits and (family not in WEAK or len(hits) >= 2):
            result["families"][family] = hits[:8]
    strong = [f for f in result["families"] if f not in WEAK]
    ranked = sorted(strong or result["families"], key=lambda f: -len(result["families"][f]))
    result["primary_family"] = ranked[0] if ranked else "unclassified"
    result["scene_specific"] = scene_specific_literals(tree) if tree is not None else []
    return result


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def scene_specific_literals(tree):
    """Hard-coded coordinates/dimensions/filenames that may leak scene geometry into a tool."""
    flags = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 3 and all(
                isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) for e in node.elts):
            values = [e.value for e in node.elts]
            if max(abs(v) for v in values) > 50:
                flags.append({"kind": "absolute_coordinate", "value": values, "line": node.lineno})
        elif isinstance(node, ast.Constant) and isinstance(node.value, float) and abs(node.value) > 100:
            flags.append({"kind": "large_constant", "value": node.value, "line": node.lineno})
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(
                r"\.(ply|pcd|las|laz|e57|ifc|xyz)\b|[A-Za-z]:\\\\", node.value):
            flags.append({"kind": "filename", "value": node.value[:80], "line": node.lineno})
        elif isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            if "min" in keys and "max" in keys:
                flags.append({"kind": "region_literal", "line": node.lineno})
    return flags[:20]


def code_diff(old, new, context=2):
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "previous", "new", n=context))


def change_type(previous, current, previous_failed, previous_syntax_error):
    """Classify the change between two versions of the same tool (observable evidence only)."""
    if previous is None:
        return "initial_strategy"
    a, b = set(previous["families"]), set(current["families"])
    if previous_syntax_error and current["syntax_ok"]:
        return "code_syntax_repair"
    if a == b:
        return "runtime_error_repair" if previous_failed else "algorithm_implementation_change"
    overlap = len(a & b) / max(len(a | b), 1)
    if b > a:
        return "algorithm_extension"
    if overlap < 0.5:
        return "algorithm_replacement"
    return "algorithm_implementation_repair" if previous_failed else "algorithm_modification"
