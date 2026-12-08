"""Author and inspect the same IFC working model used by the studio and export."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import ifcopenshell
import ifcopenshell.api
import ifcopenshell.geom
import ifcopenshell.util.element
import ifcopenshell.util.shape
import ifcopenshell.validate
import numpy as np
from ifcopenshell.util.shape_builder import ShapeBuilder

from . import bridge_catalog
from . import objektkatalog

ASSETS = {"building": "IfcBuilding", "bridge": "IfcBridge", "road": "IfcRoad",
          "railway": "IfcRailway", "facility": "IfcFacility", "site": None}
PART_CLASSES = {"bridge":"IfcBridgePart","road":"IfcRoadPart","railway":"IfcRailwayPart",
                "facility":"IfcFacilityPartCommon"}
CLASSES = {
    "wall": "IfcWall", "slab": "IfcSlab", "roof": "IfcRoof", "beam": "IfcBeam",
    "column": "IfcColumn", "member": "IfcMember", "plate": "IfcPlate",
    "footing": "IfcFooting", "pile": "IfcPile", "railing": "IfcRailing",
    "stair": "IfcStair", "ramp": "IfcRamp", "covering": "IfcCovering",
    "door": "IfcDoor", "window": "IfcWindow", "space": "IfcSpace",
    "terrain": "IfcGeographicElement", "bearing": "IfcBearing",
    "pavement": "IfcPavement", "kerb": "IfcKerb", "earthworks": "IfcEarthworksFill",
}
QUANTITIES = {
    "IfcWall": "Qto_WallBaseQuantities", "IfcSlab": "Qto_SlabBaseQuantities",
    "IfcBeam": "Qto_BeamBaseQuantities",
    "IfcColumn": "Qto_ColumnBaseQuantities", "IfcFooting": "Qto_FootingBaseQuantities",
}


def model_schema(state):
    return state.get("ifc", {}).get("schema", "IFC4")


def global_id(state, key):
    uid = uuid.uuid5(uuid.NAMESPACE_URL, f"scanbim:{state['id']}:{key}")
    return ifcopenshell.guid.compress(uid.hex)


def declaration(schema, ifc_class):
    try:
        entity = ifcopenshell.ifcopenshell_wrapper.schema_by_name(schema).declaration_by_name(ifc_class).as_entity()
    except RuntimeError:
        entity = None
    return entity


def product_class(element, schema):
    ifc_class = element.get("ifc", {}).get("class")
    if ifc_class:
        return ifc_class
    semantic = str(element.get("semantic", element["kind"])).lower()
    candidate = CLASSES.get(semantic) or next((name for name in CLASSES.values() if name.lower()==semantic),None)
    if not candidate:
        catalog = bridge_catalog.ifc_for_semantic(semantic, schema)
        candidate = catalog[0] if catalog else None
    return candidate if candidate and declaration(schema, candidate) else "IfcBuildingElementProxy"


def is_terrain(state, element):
    return (str(element.get("semantic","")).lower()=="terrain" or
            (product_class(element,model_schema(state))=="IfcGeographicElement" and
             element.get("ifc",{}).get("predefined_type")=="TERRAIN"))


def has_volume(element):
    if element["kind"] != "mesh":
        return True
    return element.get("geometry_role")!="surface" and mesh_topology(
        np.asarray(element["vertices"]),np.asarray(element["faces"]))[0]


def bim_state(state):
    selected=[element for element in state["elements"] if has_volume(element) or is_terrain(state,element)]
    keys={element["id"] for element in selected}
    elements=[]
    for element in selected:
        item={**element}
        ifc={**item.get("ifc",{})}
        if ifc.get("fills","").partition(":")[0] not in keys:
            ifc.pop("fills",None)
        item["ifc"]=ifc
        for name in ("contacts","cuts"):
            if name in item:
                item[name]=[key for key in item[name] if key in keys]
        elements.append(item)
    return {**state,"elements":elements}


def mesh_topology(vertices, faces):
    """Check boundary, winding and signed volume before claiming a closed shell."""
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    keys = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    triangles = vertices[faces] - vertices[faces[0, 0]]
    volume = float(np.einsum("ij,ij->", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6)
    return bool(np.all(counts == 2) and np.all(winding == 0) and abs(volume) > 1e-12), volume


def placement(element):
    matrix = np.eye(4)
    normal = np.asarray(element["normal"])
    matrix[:3, 3] = element["origin"]
    if element["kind"] == "slab":
        matrix[:3, :3] = np.column_stack([element["u"], element["v"], normal])
        if element.get("depth_direction") != 1:
            matrix[:3, 3] -= normal * element["thickness"]
    else:
        matrix[:3, :3] = np.column_stack([element["u"], -normal, element["v"]])
        if element.get("depth_direction") == 1:
            matrix[:3, 3] += normal * element["thickness"]
    return matrix


def latest_design(state):
    """Most recent measured axis with design-element parameters (fit_alignment_elements, section_stack)."""
    for item in reversed(state.get("alignments") or []):
        if item.get("design") and item["design"].get("horizontal"):
            return item
    return None


def add_alignment(model, state, facility, api):
    """IfcAlignment (IFC4X3) from the latest fitted design elements of the measured axis.

    Horizontal LINE/CIRCULARARC/CLOTHOID and vertical CONSTANTGRADIENT/PARABOLICARC segments with
    the geometric representation (IfcCompositeCurve, IfcGradientCurve) built by IfcOpenShell. The
    alignment is aggregated to the project and referenced in the facility. IFC4 has no IfcAlignment
    layouts: nothing is written there.
    """
    item = latest_design(state)
    if item is None or not model.schema.startswith("IFC4X3"):
        return None
    import ifcopenshell.api.alignment as alignment_api
    design = item["design"]
    entity = alignment_api.create(model, design.get("name", "Measured alignment"), include_vertical=bool(design.get("vertical")),
                                  start_station=0.0)
    entity.GlobalId = global_id(state, "alignment:" + item["id"])
    entity.Description = "Measured from the scan (" + item["source"] + "), alignment elements with continuous tangent"
    horizontal = alignment_api.get_horizontal_layout(entity)
    for seg in design["horizontal"]:
        parameters = model.createIfcAlignmentHorizontalSegment(
            StartTag=None, EndTag=None, StartPoint=model.createIfcCartesianPoint(tuple(float(v) for v in seg["start_point"])),
            StartDirection=float(seg["start_direction_rad"]), StartRadiusOfCurvature=float(seg["start_radius_m"]),
            EndRadiusOfCurvature=float(seg["end_radius_m"]), SegmentLength=float(seg["length_m"]),
            GravityCenterLineHeight=None, PredefinedType=seg["type"])
        alignment_api.create_layout_segment(model, horizontal, parameters)
    if design.get("vertical"):
        vertical = alignment_api.get_vertical_layout(entity)
        for seg in design["vertical"]:
            parameters = model.createIfcAlignmentVerticalSegment(
                StartTag=None, EndTag=None, StartDistAlong=float(seg["start_dist_along_m"]),
                HorizontalLength=float(seg["horizontal_length_m"]), StartHeight=float(seg["start_height_m"]),
                StartGradient=float(seg["start_gradient"]), EndGradient=float(seg["end_gradient"]),
                RadiusOfCurvature=None if seg.get("radius_m") is None else float(seg["radius_m"]),
                PredefinedType=seg["type"])
            alignment_api.create_layout_segment(model, vertical, parameters)
    if facility is not None and not facility.is_a("IfcSite"):
        api("spatial.reference_structure", products=[entity], relating_structure=facility)
    pset = api("pset.add_pset", product=entity, name="ScanBIM_MeasuredAlignment")
    api("pset.edit_pset", pset=pset, properties={"Source": item["source"], "AlignmentId": item["id"],
                                                "Status": "measured_design_elements"})
    return entity


def build_ifc(state):
    schema = model_schema(state)
    model = ifcopenshell.file(schema=schema)

    def api(operation, **kwargs):
        return ifcopenshell.api.run(operation, model, **kwargs)

    def root(ifc_class, key, name, predefined_type=None):
        entity = api("root.create_entity", ifc_class=ifc_class, name=name, predefined_type=predefined_type)
        entity.GlobalId = global_id(state, key)
        return entity

    project = root("IfcProject", "project", state["name"])
    api("unit.assign_unit", units=[api("unit.add_si_unit", unit_type=kind)
                                 for kind in ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT")])
    context = api("context.add_context", context_type="Model")
    body = api("context.add_context", context_type="Model", context_identifier="Body",
               target_view="MODEL_VIEW", parent=context)
    config = state.get("ifc", {})
    if config.get("map"):
        georef = config["map"]
        crs = model.create_entity("IfcProjectedCRS", Name=georef["crs"])
        model.create_entity("IfcMapConversion", SourceCRS=context, TargetCRS=crs,
                            Eastings=georef["eastings"], Northings=georef["northings"],
                            OrthogonalHeight=georef["height"], XAxisAbscissa=georef["x_axis_abscissa"],
                            XAxisOrdinate=georef["x_axis_ordinate"], Scale=georef["scale"])
    site = root("IfcSite", "site", config.get("site_name", "Scan site"))
    api("aggregate.assign_object", products=[site], relating_object=project)
    asset = config.get("asset", "building")
    facility = site
    if ASSETS[asset]:
        facility = root(ASSETS[asset], "facility", config.get("asset_name", state["name"]), config.get("asset_type"))
        api("aggregate.assign_object", products=[facility], relating_object=site)
    add_alignment(model, state, facility, api)
    containers = {}
    if asset == "building":
        for level in config.get("levels", [{"id": "default", "name": "Reconstructed level", "elevation": 0.0}]):
            storey = root("IfcBuildingStorey", "storey:" + level["id"], level["name"])
            storey.Elevation = level["elevation"]
            api("aggregate.assign_object", products=[storey], relating_object=facility)
            matrix = np.eye(4)
            matrix[2, 3] = level["elevation"]
            api("geometry.edit_object_placement", product=storey, matrix=matrix)
            containers[level["id"]] = storey
    parts = {}
    for item in config.get("parts", []):
        part = root(PART_CLASSES[asset],"part:"+item["id"],item["name"],item["type"])
        part.UsageType = item["usage"]
        api("aggregate.assign_object",products=[part],relating_object=parts.get(item.get("parent"),facility))
        parts[item["id"]] = part
    types, materials, openings = {}, {}, {}
    products = {}
    elements = {element["id"]: element for element in state["elements"]}

    def block(width, height, thickness):
        return api("geometry.add_wall_representation", context=body, length=width, height=height, thickness=thickness)

    def slab(width, height, thickness):
        profile = [(0., 0.), (width, 0.), (width, height), (0., height), (0., 0.)]
        return api("geometry.add_slab_representation", context=body, depth=thickness, polyline=profile)

    def planar_body(element, width, height, thickness):
        return (slab if element["kind"] == "slab" else block)(width, height, thickness)

    def rectangular_opening(element, opening):
        hole = planar_body(element, opening["width"], opening["height"], element["thickness"] + .04)
        offset = [opening["x"], opening["y"], -.02] if element["kind"] == "slab" else [opening["x"], -.02, opening["y"]]
        return hole, offset

    def set_pset(product, name, properties):
        if properties:
            pset = api("pset.add_pset", product=product, name=name)
            api("pset.edit_pset", pset=pset, properties=properties)

    def place_solid(item, transform):
        pos = item.Position
        origin = np.array(pos.Location.Coordinates) if pos else np.zeros(3)
        point = tuple(float(v) for v in (transform[:3, :3] @ origin + transform[:3, 3]))
        axis = tuple(float(v) for v in transform[:3, 2])
        reference = tuple(float(v) for v in transform[:3, 0])
        item.Position = model.createIfcAxis2Placement3D(model.createIfcCartesianPoint(point),
                        model.createIfcDirection(axis), model.createIfcDirection(reference))
        if pos:
            ifcopenshell.util.element.remove_deep2(model, pos)

    def mesh_body(element, matrix, allow_items=False):
        profile = element.get("solidification",{}).get("profile")
        if profile and not profile.get("path"):
            origin = matrix[:3,:3].T @ (np.array(profile["origin"])-matrix[:3,3])
            normal = matrix[:3,:3].T @ profile["direction"]
            axis = matrix[:3,:3].T @ profile["x_axis"]
            coordinates = lambda values: tuple(float(v) for v in values)
            position = model.createIfcAxis2Placement3D(model.createIfcCartesianPoint(coordinates(origin)),
                         model.createIfcDirection(coordinates(normal)),model.createIfcDirection(coordinates(axis)))

            def ring(points):
                return model.createIfcIndexedPolyCurve(model.createIfcCartesianPointList2D(points))

            outer = ring(profile["outer"])
            holes = [ring(points) for points in profile["holes"]]
            if holes:
                section = model.createIfcArbitraryProfileDefWithVoids("AREA",None,outer,holes)
            else:
                section = model.createIfcArbitraryClosedProfileDef("AREA",None,outer)
            return model.createIfcExtrudedAreaSolid(section,position,model.createIfcDirection((0.,0.,1.)),
                                                     profile["depth_m"])
        vertices = np.asarray(element["vertices"], dtype=float)
        faces = np.asarray(element["faces"], dtype=int)
        closed, signed = mesh_topology(vertices, faces)
        closed = closed and element.get("geometry_role") != "surface"
        if closed and signed < 0:
            faces = faces[:, ::-1]
        local = (vertices - matrix[:3, 3]) @ matrix[:3, :3]
        parts = (element.get("parameters") or {}).get("parts")
        if (allow_items and closed and parts and not element.get("cuts")
                and (element.get("parameters") or {}).get("representation") == "equipment_assembly"):
            # Deck equipment (railing, guardrail, fence): one closed item per part - posts, base plates,
            # rails, infill - like the catalog samples; the product body is their set.
            items = []
            for part in parts:
                first, count = part["faces"]
                sub_faces = faces[first:first + count]
                used, inverse = np.unique(sub_faces, return_inverse=True)
                points = model.createIfcCartesianPointList3D([tuple(float(v) for v in point) for point in local[used]])
                items.append(model.createIfcTriangulatedFaceSet(points, None, True,
                                                                (inverse.reshape(-1, 3) + 1).tolist(), None))
            return items
        if closed and profile and profile.get("path"):
            # Profile swept along a measured axis: an exact closed tessellation. Far cheaper to
            # write and evaluate than a faceted B-rep with thousands of planar faces.
            points = model.createIfcCartesianPointList3D([tuple(float(v) for v in point) for point in local])
            return model.createIfcTriangulatedFaceSet(points, None, True, (faces + 1).tolist(), None)
        if closed and element.get("solidification"):
            return ShapeBuilder(model).faceted_brep(local,faces.tolist())
        item = ShapeBuilder(model).polygonal_face_set(local, faces.tolist())
        item.Closed = closed
        return item

    def solid_operand(element, host):
        if element["kind"] == "mesh":
            item = mesh_body(element, host)
        else:
            transform = np.linalg.solve(host, placement(element))
            raw = planar_body(element, element["width"], element["height"], element["thickness"])
            item = raw.Items[0]
            place_solid(item, transform)
            model.remove(raw)
        for opening in element.get("openings", []):
            if "vertices" in opening:
                cutter = mesh_body(opening, host)
            else:
                hole, shift = rectangular_opening(element, opening)
                offset = transform.copy()
                offset[:3, 3] += transform[:3, :3] @ shift
                cutter = hole.Items[0]
                place_solid(cutter, offset)
                model.remove(hole)
            item = model.create_entity("IfcBooleanResult", "DIFFERENCE", item, cutter)
        for key in element.get("cuts", []):
            item = model.create_entity("IfcBooleanResult", "DIFFERENCE", item, solid_operand(elements[key], host))
        return item

    for key, element in elements.items():
        meta = element.get("ifc", {})
        ifc_class = product_class(element, schema)
        predefined = meta.get("predefined_type") or ("TERRAIN" if ifc_class == "IfcGeographicElement"
                                                     and element.get("semantic") == "terrain" else None)
        if not predefined and not meta.get("class"):
            catalog = bridge_catalog.ifc_for_semantic(element.get("semantic"), schema)
            if catalog and catalog[0] == ifc_class:
                predefined = catalog[1]
        product = root(ifc_class, "element:" + key, element["name"], predefined)
        products[key] = product
        default_container = next(iter(containers.values()),facility)
        container = site if predefined == "TERRAIN" else parts.get(meta.get("part"),containers.get(meta.get("level"),default_container))
        if product.is_a("IfcSpatialElement"):
            api("aggregate.assign_object", products=[product], relating_object=container)
        else:
            api("spatial.assign_container", products=[product], relating_structure=container)
        matrix = np.eye(4)
        if element["kind"] == "mesh":
            matrix[:3, 3] = element["vertices"][0]
            item = mesh_body(element, matrix, True)
            items = item if isinstance(item, list) else [item]
            kind = {"IfcFacetedBrep":"Brep","IfcExtrudedAreaSolid":"SweptSolid"}.get(items[0].is_a(),"Tessellation")
            rep = model.create_entity("IfcShapeRepresentation", body, "Body", kind, items)
        else:
            matrix = placement(element)
            rep = planar_body(element, element["width"], element["height"], element["thickness"])
        for target_id in element.get("cuts", []):
            cutter = solid_operand(elements[target_id], matrix)
            rep.Items = [model.create_entity("IfcBooleanResult", "DIFFERENCE", rep.Items[0], cutter)]
            rep.RepresentationType = "CSG"

        api("geometry.assign_representation", product=product, representation=rep)
        api("geometry.edit_object_placement", product=product, matrix=matrix)
        for index, opening in enumerate(element.get("openings", [])):
            number = index + 1
            opening_key = f"{key}:{number}"
            void = root("IfcOpeningElement", "opening:" + opening_key,
                        f"{element['name']} / Opening {number}", "OPENING")
            if "vertices" in opening:
                location = np.eye(4)
                location[:3, 3] = opening["vertices"][0]
                item = mesh_body(opening, location)
                void_rep = model.create_entity("IfcShapeRepresentation", body, "Body", "Tessellation", [item])
            else:
                void_rep, shift = rectangular_opening(element, opening)
                location = matrix.copy()
                location[:3, 3] += matrix[:3, :3] @ shift
            api("geometry.assign_representation", product=void, representation=void_rep)
            api("geometry.edit_object_placement", product=void, matrix=location)
            api("feature.add_feature", feature=void, element=product)
            openings[opening_key] = void
            set_pset(void, "ScanBIM_Evidence", {"Status": opening.get("status", "hypothesis"),
                     "SemanticHint": opening.get("semantic_hint"), "ExperimentId": opening.get("experiment_id"),
                     "Uncertainty": opening.get("uncertainty"), "Resolution_m": opening.get("resolution_m")})

        type_class = product.is_a() + "Type"
        if meta.get("type_name") and declaration(schema, type_class):
            type_key = (type_class, meta["type_name"], predefined)
            if type_key not in types:
                types[type_key] = root(type_class, "type:" + str(type_key), meta["type_name"], predefined)
            api("type.assign_type", related_objects=[product], relating_type=types[type_key],
                should_map_representations=False)
        if meta.get("material"):
            label = meta["material"]
            if label not in materials:
                materials[label] = api("material.add_material", name=label)
            api("material.assign_material", products=[product], material=materials[label])
        if meta.get("layers"):
            layers = []
            for layer in meta["layers"]:
                label = layer["name"]
                if label not in materials:
                    materials[label] = api("material.add_material", name=label)
                layers.append(model.create_entity("IfcMaterialLayer", Material=materials[label],
                                                  LayerThickness=layer["thickness_m"]))
            layer_set = model.create_entity("IfcMaterialLayerSet", MaterialLayers=layers)
            usage = model.create_entity("IfcMaterialLayerSetUsage", ForLayerSet=layer_set,
                        LayerSetDirection="AXIS3" if element["kind"]=="slab" else "AXIS2",
                        DirectionSense="POSITIVE", OffsetFromReferenceLine=0.)
            model.create_entity("IfcRelAssociatesMaterial", GlobalId=global_id(state,"layers:"+key),
                                RelatedObjects=[product], RelatingMaterial=usage)
        set_pset(product, "ScanBIM_Evidence", {
            "ElementId": key, "SourceSHA256": state["source_hash"],
            "SemanticHypothesis": str(element.get("semantic", element["kind"])),
            "Evidence": json.dumps(element.get("evidence", {}), ensure_ascii=False),
            "ParameterStatus": json.dumps(element.get("parameter_status", {}), ensure_ascii=False),
            "Uncertainty": str(element.get("uncertainty", "")),
            "ThicknessAssumed": element.get("parameter_status", {}).get("thickness", "assumed") == "assumed"
            if element["kind"] != "mesh" or element.get("solidification") else False,
        })
        if element.get("solidification"):
            source = element["solidification"]
            set_pset(product,"ScanBIM_Solidification",{
                "Method":source["mode"],"ThicknessStatus":source["thickness_status"],
                "MinimumThickness_m":source["thickness_min_m"],"MaximumThickness_m":source["thickness_max_m"],
                "SourceSurfaces":json.dumps(source["source_surfaces"],ensure_ascii=False),
                "InferredCounterfaceFraction":source.get("inferred_vertex_fraction"),
                "Extension_m":source.get("extension_m"),"PlaneFitP95_m":source.get("plane_p95_m"),
                "SmallFootprintGapsClosed":source.get("small_gaps_closed"),
            })
        if element.get("parameters",{}).get("representation") in ("regular_profile_extrusion","regular_profile_sweep"):
            p=element["parameters"]
            set_pset(product,"ScanBIM_RegularProfile",{
                "ProfileName":p.get("profile_name") or None,"Length_m":p["length_m"],"ProfileArea_m2":p["profile_area_m2"],
                "ProfileWidth_m":p["profile_width_m"],"ProfileHeight_m":p["profile_height_m"],
                "Axis":json.dumps(p["axis"]),"Origin":json.dumps(p["origin"]),
                "ProfileStatus":element.get("parameter_status",{}).get("profile"),
                "Representation":p["representation"],"Path":json.dumps(p["path"]) if p.get("path") else None,
                "MaxOffsetFromChord_m":p.get("max_offset_from_chord_m"),
            })
        if element.get("parameters",{}).get("representation") == "equipment_assembly":
            p=element["parameters"]
            counts={}
            for part in p.get("parts",[]):
                counts[part["rolle"]]=counts.get(part["rolle"],0)+1
            set_pset(product,"ScanBIM_Equipment",{
                "Klasse":p.get("klasse"),"Lane":p.get("lane"),"Hoehe_m":p.get("hoehe_m"),
                "Pfostenabstand_m":p.get("pfostenabstand_m"),"PfostenAnzahl":len(p.get("pfosten_stationen_m") or []),
                "PfostenStationen_m":json.dumps(p.get("pfosten_stationen_m") or []),
                "Verankerungen_xyz":json.dumps(p.get("verankerungen_xyz") or []),
                "Befestigung":json.dumps(p.get("befestigung") or {},ensure_ascii=False),
                "Fuellung":json.dumps(p.get("fuellung"),ensure_ascii=False) if p.get("fuellung") else None,
                "Teile":json.dumps(counts,ensure_ascii=False),
            })
        ids = objektkatalog.for_element(element, bridge=config.get("asset") == "bridge")
        if ids:
            # Objektkatalog Ingenieurbau (D-OK): designation and building material; text without a value: "undefiniert".
            # Designation values and the 'undefiniert' placeholder follow the (German) catalogue; the remark is free text.
            set_pset(product, "Pset_Objektinformation", {
                "_IDEbene1": ids[0], "_IDEbene2": ids[1], "_IDEbene3": ids[2],
                "_Bemerkung": "Reconstructed from point cloud (ScanBIM); geometry status "
                              + str(element.get("parameter_status", {}).get("geometry", "undefiniert"))})
            material = element.get("material") or {}
            set_pset(product, "Pset_Baustoff", {"_Baustoff": material.get("label") or meta.get("material") or "undefiniert"})
        if element.get("material"):
            set_pset(product, "ScanBIM_MaterialHypothesis", {
                "Hypothesis": json.dumps(element["material"], ensure_ascii=False), "Status": "Unconfirmed"})

    connected = set()
    for key, element in elements.items():
        for target in [*element.get("cuts", []), *element.get("contacts", [])]:
            pair = tuple(sorted((key, target)))
            if target in products and pair not in connected:
                model.create_entity("IfcRelConnectsElements", GlobalId=global_id(state, "join:" + ":".join(pair)),
                                    RelatingElement=products[target], RelatedElement=products[key])
                connected.add(pair)
        filling = element.get("ifc", {}).get("fills")
        if filling in openings:
            api("feature.add_filling", opening=openings[filling], element=products[key])
        if products[key].is_a("IfcSpace"):
            for boundary in element.get("ifc", {}).get("bounds", []):
                if boundary not in products:
                    continue
                model.create_entity("IfcRelSpaceBoundary", GlobalId=global_id(state, "boundary:" + key + ":" + boundary),
                                    RelatingSpace=products[key], RelatedBuildingElement=products[boundary],
                                    PhysicalOrVirtualBoundary="PHYSICAL", InternalOrExternalBoundary="NOTDEFINED")
    return model, products


def inspect_ifc(state, *, meshes=False, check=False, tolerance=.002):
    """IFC working-state report. check=True (solids, clashes, joints) runs in a child process: on some agent geometry the
    IfcOpenShell/OpenCASCADE kernel recurses without end and dies with a native stack overflow (0xC00000FD), which no
    Python handler can catch and which took the whole Studio - and every parallel batch run - down with it. The child
    returns the same report; the IFC model is built here (entities only, no geometry kernel involved)."""
    if check and not os.environ.get("SCANBIM_IFC_CHECK_CHILD"):
        report = _inspect_isolated(state, meshes, tolerance)
        return build_ifc(state)[0], report
    return _inspect_ifc(state, meshes=meshes, check=check, tolerance=tolerance)


IFC_CHECK_TIMEOUT_S = 1800


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _inspect_isolated(state, meshes, tolerance):
    payload = json.dumps({"state": state, "meshes": meshes, "tolerance": tolerance}, default=_json_default)
    env = {**os.environ, "SCANBIM_IFC_CHECK_CHILD": "1"}
    try:
        done = subprocess.run([sys.executable, "-m", "scanbim.ifc_check_worker"], input=payload.encode("utf-8"),
                              capture_output=True, timeout=IFC_CHECK_TIMEOUT_S, env=env, cwd=str(Path(__file__).resolve().parents[1]))
        if done.returncode == 0:
            return json.loads(done.stdout.decode("utf-8"))
        reason = (f"the geometry kernel crashed (exit 0x{done.returncode & 0xFFFFFFFF:08X})"
                  + (": " + done.stderr.decode("utf-8", "replace").strip().splitlines()[-1][:300] if done.stderr.strip() else ""))
    except subprocess.TimeoutExpired:
        reason = f"the geometry kernel did not finish within {IFC_CHECK_TIMEOUT_S} s"
    return {"schema": None, "elements": {}, "tree": None, "clashes": [], "tolerance_m": tolerance, "check_aborted": True,
            "issues": [f"IFC check aborted: {reason} while reading the solids and intersections of this model state. "
                       "One of the recently created or changed bodies is geometrically degenerate for the IFC kernel; "
                       "simplify, rebuild or remove it and run check_ifc again."]}


def _inspect_ifc(state, *, meshes=False, check=False, tolerance=.002):
    model, products = build_ifc(state)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    issues, data, solids = [], {}, {}
    by_id = {element["id"]: element for element in state["elements"]}
    tree = ifcopenshell.geom.tree() if check else None

    for key, product in products.items():
        source = by_id[key]
        try:
            # Plain closed tessellations need no B-rep kernel; cgal-simple evaluates them about
            # 20x faster with identical triangles. Everything else keeps OpenCASCADE.
            first = product.Representation.Representations[0].Items[0]
            library = "cgal-simple" if first.is_a("IfcTriangulatedFaceSet") and first.Closed else "opencascade"
            shape = ifcopenshell.geom.create_shape(settings, product, geometry_library=library)
            vertices = ifcopenshell.util.shape.get_vertices(shape.geometry)
            faces = ifcopenshell.util.shape.get_faces(shape.geometry)
        except (RuntimeError, ValueError) as error:
            issues.append(f"{product.Name}: IFC body cannot be read ({error}).")
            continue
        if not len(faces):
            issues.append(f"{product.Name}: IFC body is empty.")
            continue
        closed, volume = mesh_topology(vertices, faces)
        representation_item=product.Representation.Representations[0].Items[0]
        while representation_item.is_a("IfcBooleanResult"):
            representation_item=representation_item.FirstOperand
        expected_solid = source["kind"] != "mesh" or source.get("geometry_role") == "solid" or bool(
            getattr(representation_item,"Closed",False))
        if expected_solid and not closed:
            issues.append(f"{product.Name}: IFC body is open or degenerate.")
        data[key] = {"class": product.is_a(), "global_id": product.GlobalId, "closed": closed and expected_solid,
                     "net_volume_m3": abs(volume) if closed and expected_solid else None, "type_name": source.get("ifc", {}).get("type_name"),
                     "material": source.get("ifc", {}).get("material"), "layers": source.get("ifc", {}).get("layers"),
                     "predefined_type": ifcopenshell.util.element.get_predefined_type(product),
                     "representation": product.Representation.Representations[0].RepresentationType}
        if product.is_a("IfcElement"):
            data[key]["connections"] = [*source.get("cuts", []), *source.get("contacts", [])]
        if meshes:
            data[key].update(vertices=vertices.tolist(), faces=faces.tolist())
        if tree is not None:
            tree.add_element(shape)
        if closed and expected_solid and not product.is_a("IfcSpace"):
            solids[key] = (vertices, faces, volume)
        if closed and expected_solid and product.is_a() in QUANTITIES:
            qto = ifcopenshell.api.run("pset.add_qto", model, product=product, name=QUANTITIES[product.is_a()])
            quantities = {"NetVolume": abs(volume)}
            if source["kind"] == "wall" and product.is_a("IfcWall"):
                quantities.update(Length=source["width"], Height=source["height"], Width=source["thickness"])
            if source["kind"] == "slab" and product.is_a("IfcSlab"):
                quantities.update(Length=source["width"], Width=source["height"], Depth=source["thickness"])
            ifcopenshell.api.run("pset.edit_qto", model, qto=qto, properties=quantities)

    clashes = []
    if check:
        logger = ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(model, logger)
        issues.extend(f"IFC schema: {issue['message']}" for issue in logger.statements)
        if len(solids) >= 2:
            clashes, failures = check_intersections(solids, by_id, tolerance)
            issues.extend(failures)
        for key, element in by_id.items():
            connections = [*element.get("cuts", []), *element.get("contacts", [])]
            anchor = element.get("evidence", {}).get("anchor_id")
            if anchor:
                connections.append(anchor)
            for target in connections:
                if key in data and target in data and not tree.clash_clearance_many(
                        [products[key]], [products[target]], clearance=.03 if target==anchor else .005, check_all=False):
                    issues.append("Joint without contact: " + element["name"] + " / " + by_id[target]["name"])
    ids = {product.id():key for key,product in products.items()}

    def node(entity):
        child_spatial=[child for relation in getattr(entity,"IsDecomposedBy",()) for child in relation.RelatedObjects]
        child_elements=[child for relation in getattr(entity,"ContainsElements",()) for child in relation.RelatedElements]
        return {"name":entity.Name,"class":entity.is_a(),"type":getattr(entity,"PredefinedType",None),
                "element_id":ids.get(entity.id()),"children":[node(child) for child in child_spatial+child_elements]}

    return model, {"schema": model.schema_identifier, "elements": data, "issues": issues,
                   "tree": node(model.by_type("IfcProject")[0]),
                   "clashes": clashes, "tolerance_m": tolerance}


def _slab_boxes(triangles, edges):
    """Cross-section boxes per slab along local axis 0 of triangles (n,3,3) in a local frame.

    Each triangle is clipped exactly to every slab it crosses, so a box bounds the surface
    inside that slab; for a closed body it therefore also bounds the body's cross-section.
    Returns (has, low, high) with low/high over local axes 1 and 2.
    """
    count = len(edges) - 1
    step = edges[1] - edges[0]
    along = triangles[..., 0]
    first = np.floor((along.min(axis=1) - edges[0]) / step).astype(int)
    last = np.floor((along.max(axis=1) - edges[0]) / step).astype(int)
    valid = (last >= 0) & (first <= count - 1)
    first, last = np.clip(first[valid], 0, count - 1), np.clip(last[valid], 0, count - 1)
    triangles = triangles[valid]
    span = last - first + 1
    index = np.repeat(np.arange(len(triangles)), span)
    slab = np.repeat(first, span) + (np.arange(span.sum()) - np.repeat(np.cumsum(span) - span, span))
    tri = triangles[index]
    s0, s1 = edges[slab][:, None], edges[slab + 1][:, None]
    a = tri[..., 0]
    inside = (a >= s0) & (a <= s1)
    candidates = [np.where(inside[..., None], tri[..., 1:], np.nan)]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = tri[:, i], tri[:, j]
        delta = q[:, 0] - p[:, 0]
        for plane in (s0[:, 0], s1[:, 0]):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (plane - p[:, 0]) / delta
                ok = (delta != 0) & (t >= 0) & (t <= 1)
                point = p[:, 1:] + np.where(ok, t, 0.)[:, None] * (q[:, 1:] - p[:, 1:])
            candidates.append(np.where(ok[:, None], point, np.nan)[:, None])
    points = np.concatenate(candidates, axis=1)
    low_pair, high_pair = np.nanmin(points, axis=1), np.nanmax(points, axis=1)
    low = np.full((count, 2), np.inf)
    high = np.full((count, 2), -np.inf)
    np.minimum.at(low, slab, low_pair)
    np.maximum.at(high, slab, high_pair)
    return np.isfinite(low[:, 0]), low, high


def certainly_separated(a_vertices, a_faces, b_vertices, b_faces, max_pairs=3_000_000):
    """Conservative pre-test: True only if two closed bodies cannot share positive volume.

    Both bodies are cut into thin slabs along the principal axis of the first one; per slab
    the exact cross-section boxes are compared. Curved neighbours whose axis-aligned world
    boxes overlap (parallel girders, caps on a curved deck) are then separated cheaply; any
    doubt (overlap, containment, oversized meshes) leaves the decision to the exact boolean.
    """
    centre = a_vertices.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((a_vertices - centre).T))
    frame = vectors[:, ::-1]
    ta = (a_vertices[a_faces] - centre) @ frame
    tb = (b_vertices[b_faces] - centre) @ frame
    low = max(ta[..., 0].min(), tb[..., 0].min())
    high = min(ta[..., 0].max(), tb[..., 0].max())
    if low >= high:
        return True
    step = max((high - low) / 1024, .01)
    edges = np.arange(low, high + step, step)
    if len(edges) < 2:
        return False
    def pairs(triangles):
        along = triangles[..., 0]
        return np.clip((along.max(axis=1) - along.min(axis=1)) / step + 2, 1, None).sum()
    if pairs(ta) + pairs(tb) > max_pairs:
        return False
    has_a, low_a, high_a = _slab_boxes(ta, edges)
    has_b, low_b, high_b = _slab_boxes(tb, edges)
    overlap = np.minimum(high_a, high_b) - np.maximum(low_a, low_b)
    return not np.any(has_a & has_b & np.all(overlap > 1e-9, axis=1))


def check_intersections(solids, by_id, tolerance):
    """Sweep boxes first, then calculate actual intersection even for coplanar faces."""
    bounds = {key: (verts.min(axis=0), verts.max(axis=0)) for key, (verts, _, _) in solids.items()}
    origin = next(iter(bounds.values()))[0]
    axis = np.argmax(np.ptp([low for low, _ in bounds.values()], axis=0))
    ordered = sorted(bounds, key=lambda key: bounds[key][0][axis])
    scratch = ifcopenshell.file(schema="IFC4")
    builder = ShapeBuilder(scratch)
    settings = ifcopenshell.geom.settings()
    operands = {}
    clashes, issues = [], []
    for index, a in enumerate(ordered):
        a_low, a_high = bounds[a]
        for b in ordered[index + 1:]:
            b_low, b_high = bounds[b]
            if b_low[axis] >= a_high[axis] - tolerance:
                break
            size = np.minimum(a_high,b_high) - np.maximum(a_low,b_low)
            if np.any(size <= tolerance):
                continue
            if certainly_separated(solids[a][0], solids[a][1], solids[b][0], solids[b][1]):
                continue
            names = [by_id[key]["name"] for key in (a,b)]
            for key in (a,b):
                if key not in operands:
                    vertices, faces, signed = solids[key]
                    operands[key] = builder.faceted_brep(vertices-origin, faces if signed > 0 else faces[:, ::-1])
            result = scratch.create_entity("IfcBooleanResult", "INTERSECTION", operands[a], operands[b])
            try:
                mesh = ifcopenshell.geom.create_shape(settings, result)
                volume = ifcopenshell.util.shape.get_volume(mesh)
            except RuntimeError:
                issues.append("Intersection volume could not be checked: " + " / ".join(names))
                continue
            if volume > 1e-8:
                vertices = ifcopenshell.util.shape.get_vertices(mesh)
                clashes.append({"elements": [a,b], "names": names, "volume_m3": volume,
                                "depth_m": float(np.ptp(vertices,axis=0).min()),
                                "point": (vertices.mean(axis=0)+origin).tolist()})
    return sorted(clashes, key=lambda clash: -clash["volume_m3"]), issues


def export_ifc(scene, path, *, bim_only=False):
    state=bim_state(scene.state) if bim_only else scene.state
    model, report = inspect_ifc(state)
    temporary = path.with_suffix(".ifc.tmp")
    try:
        model.write(str(temporary))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"file": path.name, "elements": len(state["elements"]), "schema": model.schema_identifier,
            "openings": sum(len(e.get("openings", [])) for e in state["elements"]),
            "issues": report["issues"], "note": "IFC working model with measurement evidence and declared assumptions."}
