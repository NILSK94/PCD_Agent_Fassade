"""IFC component extraction and point-cloud input/output in open formats."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

PARAMETRIC = {"SweptSolid", "AdvancedSweptSolid", "CSG", "Clipping", "Curve2D", "Curve3D", "SectionedSpine"}
TESSELLATED = {"Tessellation", "Brep", "AdvancedBrep", "SurfaceModel", "AdvancedSurface"}
EXCLUDED = ("IfcOpeningElement", "IfcVirtualElement", "IfcSpatialElement", "IfcAnnotation", "IfcGrid", "IfcPort")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _container(product):
    for rel in getattr(product, "ContainedInStructure", ()) or ():
        s = rel.RelatingStructure
        return {"guid": s.GlobalId, "class": s.is_a(), "name": s.Name,
                "predefined_type": getattr(s, "PredefinedType", None)}
    for rel in getattr(product, "Decomposes", ()) or ():
        parent = rel.RelatingObject
        if parent.is_a("IfcSpatialElement"):
            return {"guid": parent.GlobalId, "class": parent.is_a(), "name": parent.Name,
                    "predefined_type": getattr(parent, "PredefinedType", None)}
    return None


def _explicit_relations(model, guids):
    rels = []
    for rel in model.by_type("IfcRelConnectsElements"):
        a, b = rel.RelatingElement, rel.RelatedElement
        if a and b and a.GlobalId in guids and b.GlobalId in guids:
            rels.append((a.GlobalId, "connects", b.GlobalId, rel.is_a()))
    for cls, relation in (("IfcRelAggregates", "part_of"), ("IfcRelNests", "part_of")):
        for rel in model.by_type(cls):
            parent = rel.RelatingObject
            for child in rel.RelatedObjects:
                if parent.GlobalId in guids and child.GlobalId in guids:
                    rels.append((child.GlobalId, relation, parent.GlobalId, cls))
    for rel in model.by_type("IfcRelFillsElement"):
        filler = rel.RelatedBuildingElement
        host = rel.RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement if rel.RelatingOpeningElement.VoidsElements else None
        if host and filler.GlobalId in guids and host.GlobalId in guids:
            rels.append((filler.GlobalId, "fills", host.GlobalId, "IfcRelFillsElement"))
    return rels


def load_ifc_components(path, exclude_classes=(), include_classes=None):
    """Triangulated world-coordinate geometry and semantics for every physical element."""
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.util.element as element_util
    model = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    components, failures = [], []
    for product in model.by_type("IfcElement"):
        if any(product.is_a(c) for c in EXCLUDED) or any(product.is_a(c) for c in exclude_classes):
            continue
        if include_classes and not any(product.is_a(c) for c in include_classes):
            continue
        if not product.Representation:
            failures.append({"guid": product.GlobalId, "reason": "no representation"})
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, product)
            vertices = np.asarray(shape.geometry.verts, float).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces, int).reshape(-1, 3)
        except Exception as error:  # a geometry the kernel cannot evaluate is reported, not skipped silently
            failures.append({"guid": product.GlobalId, "reason": f"geometry: {error}"})
            continue
        if not len(faces):
            failures.append({"guid": product.GlobalId, "reason": "empty geometry"})
            continue
        rep_types = sorted({r.RepresentationType for r in product.Representation.Representations
                            if r.RepresentationIdentifier in (None, "Body") and r.RepresentationType})
        try:
            psets = element_util.get_psets(product)
        except Exception:
            psets = {}
        components.append({
            "guid": product.GlobalId, "name": product.Name, "ifc_class": product.is_a(),
            "predefined_type": element_util.get_predefined_type(product), "object_type": getattr(product, "ObjectType", None),
            "tag": getattr(product, "Tag", None), "vertices": vertices, "faces": faces,
            "representation_types": rep_types,
            "parametric": bool(rep_types) and all(t in PARAMETRIC for t in rep_types),
            "container": _container(product), "psets": psets,
        })
    guids = {c["guid"] for c in components}
    return {"schema": model.schema_identifier, "components": components, "failures": failures,
            "relations": _explicit_relations(model, guids), "model": model}


def validate_schema(path_or_model):
    import ifcopenshell
    import ifcopenshell.validate
    model = ifcopenshell.open(str(path_or_model)) if isinstance(path_or_model, (str, Path)) else path_or_model
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model, logger)
    return [{"message": str(s.get("message")), "instance": str(s.get("instance"))[:200]} for s in logger.statements]


# ------------------------------------------------------------------ point clouds

def load_points(source, max_points=None, seed=0):
    """Points (and colors if available) from a scene folder, .npy, .npz, .ply (ascii/binary) or .xyz/.txt."""
    source = Path(source)
    colors = None
    if source.is_dir():
        if (source / "points.npy").is_file():
            points = np.load(source / "points.npy", mmap_mode="r", allow_pickle=False)
            colors = np.load(source / "colors.npy", mmap_mode="r", allow_pickle=False) if (source / "colors.npy").is_file() else None
        else:
            with np.load(source / "source.npz", allow_pickle=False) as data:
                points, colors = data["points"], data["colors"]
    elif source.suffix == ".npy":
        points = np.load(source, mmap_mode="r", allow_pickle=False)
    elif source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            points = data["points"]
            colors = data["colors"] if "colors" in data else None
    elif source.suffix == ".ply":
        points, colors = read_ply(source)
    else:
        data = np.loadtxt(source, comments="#", ndmin=2)
        points = data[:, :3]
        colors = data[:, 3:6] if data.shape[1] >= 6 else None
    total = len(points)
    if max_points and total > max_points:
        index = np.sort(np.random.default_rng(seed).choice(total, max_points, replace=False))
    else:
        index = np.arange(total)
    points = np.asarray(points[index], float)
    colors = None if colors is None else np.asarray(colors[index])
    return points, colors, index, total


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
              "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
              "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = next(l.split()[1] for l in header if l.startswith("format"))
        count, props, in_vertex = 0, [], False
        for line in header:
            parts = line.split()
            if parts[:2] == ["element", "vertex"]:
                count, in_vertex = int(parts[2]), True
            elif parts and parts[0] == "element":
                in_vertex = False
            elif in_vertex and parts and parts[0] == "property":
                props.append((parts[-1], _PLY_TYPES[parts[1]]))
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=count, ndmin=2)
            columns = {name: data[:, i] for i, (name, _) in enumerate(props)}
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + t) for name, t in props])
            array = np.frombuffer(f.read(dtype.itemsize * count), dtype=dtype, count=count)
            columns = {name: array[name] for name, _ in props}
    points = np.stack([columns["x"], columns["y"], columns["z"]], axis=1).astype(float)
    colors = np.stack([columns[c] for c in ("red", "green", "blue")], axis=1) if "red" in columns else None
    return points, colors


def write_ply(path, points, colors=None, scalars=None):
    """Binary little-endian PLY readable by CloudCompare; scalars become extra float fields."""
    points = np.asarray(points, float)
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    for name in (scalars or {}):
        fields.append((name, "<f4"))
    data = np.empty(len(points), dtype=fields)
    data["x"], data["y"], data["z"] = points.T
    if colors is not None:
        colors = np.clip(np.asarray(colors), 0, 255).astype("u1")
        data["red"], data["green"], data["blue"] = colors.T
    for name, values in (scalars or {}).items():
        data[name] = np.asarray(values, float)
    names = {"<f8": "double", "u1": "uchar", "<f4": "float"}
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(points)}\n" + \
             "".join(f"property {names[t]} {n}\n" for n, t in fields) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def load_labels(path):
    """Optional synthetic point labels aligned with the full cloud: npz(semantic, instance) or CSV."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    import csv
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {"semantic": np.array([r.get("semantic", "") for r in rows]),
            "instance": np.array([r.get("instance", "") for r in rows])}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
