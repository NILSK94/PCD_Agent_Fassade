"""Model-facing native argument schemas for commonly confused contracts."""
from .ifc_export import ASSETS

VECTOR={'type':'array','items':{'type':'number'}}
REGION={'type':'object','additionalProperties':False,'properties':{
    'min':{**VECTOR,'required':True},'max':{**VECTOR,'required':True}}}


def native_parameters():
    return {
        'bridge_catalog':{
            'components':{'type':'array','items':{'type':'string'},'description':'Catalog keys (e.g. kappe, quertraeger, lager) or German/English terms; omit for the overview.'},
            'include_profiles':{'type':'boolean','description':'Return cross-section templates (u across outward, v up, v=0 top).'},
            'max_profiles':{'type':'number'}},
        'derive_alignment':{
            'selection_id':{'type':'string','description':'Source points of the elongated part only (e.g. superstructure), not piers/abutments/terrain.'},
            'region':REGION,
            'path':{'type':'array','items':VECTOR,'description':'Optional start hypothesis, 2..128 WORLD points; default horizontal principal direction.'},
            'station_step':{'type':'number','description':'Bin length along the axis in metres; default length/60 within 0.25..5.'},
            'elevation':{'type':'string','enum':['top','middle'],'description':'Reference height: top surface near the axis, or middle of the vertical extent.'},
            'min_knot_spacing_m':{'type':'number','description':'Smallest knot spacing of spline models for plan offset and elevation, default 10 m; larger = stiffer axis.'},
            'path_tolerance_m':{'type':'number','description':'Max deviation of the returned polyline from the dense measured axis, default 0.001 m.'},
            'min_bin_points':{'type':'number'},'max_path_points':{'type':'number','description':'Default and max 128.'},'sample_limit':{'type':'number'}},
        'fit_alignment_elements':{
            'selection_id':{'type':'string','description':'Source points of the superstructure only (not piers/abutments/terrain).'},
            'region':REGION,
            'path':{'type':'array','items':VECTOR,'description':'Optional start axis for station centres, WORLD points (e.g. derive_alignment path).'},
            'line_points':{'type':'array','items':{'type':'array','items':VECTOR},
                           'description':'Instead of station centres: 1..6 measured lines parallel to the axis, each [[x,y,z],...] (section_stack feature_lines[..].world_line_xyz, e.g. outer edges). Fitted as offset curves of one element chain; path follows the first line.'},
            'lateral_offset_m':{'type':'number','description':'Shift the returned path across, left positive, e.g. from an edge line to the axis. With observable kante_* the default is half the regular width.'},
            'observable':{'type':'string','enum':['auto','mitte','kante_links','kante_rechts'],'description':'Station measurement: deck centre or one edge (side in measuring direction); auto compares them when the width changes.'},
            'vertical_offset_m':{'type':'number','description':'Shift the returned path vertically.'},
            'plan_elements':{'type':'array','items':{'type':'string','enum':['gerade','klothoide','bogen']},
                             'description':'Hypothesis sequence along the measured direction, e.g. ["gerade","klothoide","bogen"]; omit to compare the usual sequences.'},
            'vertical_elements':{'type':'array','items':{'type':'string','enum':['gerade','ausrundung']},
                                 'description':'Vertical sequence: gerade = constant gradient, ausrundung = parabolic crest/sag; omit to compare.'},
            'min_element_length_m':{'type':'number','description':'Shortest element; default max(2 station steps, min(8 % of length, 10 m)).'},
            'station_step':{'type':'number'},'elevation':{'type':'string','enum':['top','middle']},
            'curvature_window_m':{'type':'number','description':'Window of the measured curvature diagram; default length/4 within 5 steps..30 m.'},
            'path_tolerance_m':{'type':'number','description':'Chord sagitta of the sampled path, default 0.001 m.'},
            'max_path_points':{'type':'number','description':'Default 128, max 512.'},
            'min_bin_points':{'type':'number'},'sample_limit':{'type':'number'}},
        'section_stack':{
            'path':{'type':'array','items':VECTOR,'description':'Measured WORLD XYZ axis (derive_alignment path); omit when element_id is given.'},
            'element_id':{'type':'string','description':'Built profile part: evaluate its profile in its own frame slice by slice.'},
            'selection_id':{'type':'string','description':'Component points defining the cross/vertical corridor; full-density source points inside it are read.'},
            'region':REGION,
            'u_range':{'type':'array','items':{'type':'number'},'description':'[min,max] across the axis in metres (frame u).'},
            'v_range':{'type':'array','items':{'type':'number'},'description':'[min,max] up in metres (frame v).'},
            'start_m':{'type':'number'},'end_m':{'type':'number'},
            'slice_step':{'type':'number','description':'Distance between slices, default length/150 within 0.1..1 m.'},
            'slice_thickness':{'type':'number','description':'Slice band thickness, default min(step, 0.08) m.'},
            'cell_m':{'type':'number','description':'Grid cell in the (u,v) overlay, default 0.02 m.'},
            'consensus':{'type':'number','description':'Share of slices a cell must be occupied in to belong to the regular section, default 0.5.'},
            'profile':{'type':'object','additionalProperties':False,'description':'Candidate profile to score per slice.','properties':{
                'outer':{'type':'array','items':VECTOR,'description':'Closed outline [[u,v],...] in the stack frame.'},
                'holes':{'type':'array','items':{'type':'array','items':VECTOR}}}},
            'refine_axis':{'type':'boolean','description':'Correct the axis from all tracked feature lines (default true).'},
            'max_iterations':{'type':'number'},'min_knot_spacing_m':{'type':'number'},'simplify_m':{'type':'number'},
            'min_slice_points':{'type':'number'},'up':VECTOR},
        'analyze_material':{
            'element_ids':{'type':'array','items':{'type':'string'},'description':'Built components; their surface points are analysed.'},
            'selection_id':{'type':'string','description':'Instead: saved point selection, e.g. of a deck equipment lane.'},
            'semantic':{'type':'string','description':'Component type for the prior when analysing a selection.'},
            'tolerance_m':{'type':'number','description':'Distance of points to the component surface, default 0.03 m.'},
            'store':{'type':'boolean','description':'Save the hypothesis on the component (exported as Pset_Baustoff).'}},
        'detect_bearings':{
            'element_id':{'type':'string','description':'Built support (pier, abutment) whose top carries the bearings.'},
            'point':{**VECTOR,'description':'Instead of element_id: WORLD point on the support top.'},
            'up':{**VECTOR,'description':'Support axis; default the element axis or vertical.'},
            'search_m':{'type':'number','description':'Margin around the support outline, default 1.5 m.'},
            'max_gap_m':{'type':'number','description':'Largest expected height from support top to superstructure, default 2.5 m.'}},
        'detect_deck_equipment':{
            'path':{'type':'array','items':VECTOR,'description':'Measured WORLD XYZ axis; default the latest measured axis (fit_alignment_elements / section_stack element_axis).'},
            'start_m':{'type':'number'},'end_m':{'type':'number'},
            'u_range':{'type':'array','items':{'type':'number'},'description':'[min,max] across the axis, left positive, default [-20,20].'},
            'max_height_m':{'type':'number','description':'Highest object height above the running surface, default 6.'},
            'slice_step':{'type':'number','description':'Slice length of the running-surface measurement, default 0.5 m.'},
            'min_lane_share':{'type':'number','description':'Share of 0.25 m slices with points a lane core needs, default 0.5.'}},
        'build_deck_equipment':{
            'lane':{'type':'string','required':True,'description':'Lane id from detect_deck_equipment objekte_laengs, e.g. L2.'},
            'detection_id':{'type':'string','description':'Default: latest detection.'},
            'name':{'type':'string'},
            'parts':{'type':'array','items':{'type':'string','enum':['durchgehende_teile','pfosten','fussplatten','fuellung']}},
            'start_m':{'type':'number'},'end_m':{'type':'number'},
            'element_id':{'type':'string','description':'Rebuild this element under the same ID.'},
            'tolerance':{'type':'number'}},
        'section_series':{
            'path':{'type':'array','items':VECTOR,'description':'2..128 measured WORLD XYZ reference points (preferably derive_alignment path); 3D axis/gradient, metres.','required':True},
            'stations':{'type':'array','items':{'type':'number'},'description':'1..24 increasing 3D arc-length stations between zero and path length.','required':True},
            'thickness':{'type':'number'},'up':VECTOR,'region':REGION,
            'selection_id':{'type':'string'},'sample_limit':{'type':'number'},'bins':{'type':'number'}},
        'build_profile_part':{
            'name':{'type':'string','required':True},'semantic':{'type':'string','required':True},
            'profile':{'type':'object','required':True,'additionalProperties':False,'properties':{
                'outer':{'type':'array','items':VECTOR,'description':'Closed outline [[u,v],...] in metres; u across (unit(up x axis)), v up (axis x u).','required':True},
                'holes':{'type':'array','items':{'type':'array','items':VECTOR}}}},
            'origin':{**VECTOR,'description':'Straight part: WORLD XYZ of the profile frame origin at the component start station.'},
            'axis':{**VECTOR,'description':'Straight part: extrusion direction (measured component axis).'},
            'length_m':{'type':'number','description':'Straight part: extrusion length.'},
            'path':{'type':'array','items':VECTOR,'description':'Curved/graded part instead of origin/axis/length_m: measured WORLD XYZ axis (derive_alignment path, same as section_series); profile follows every tangent with mitred joints.'},
            'start_m':{'type':'number','description':'With path: component start as 3D arc length along path.'},
            'end_m':{'type':'number','description':'With path: component end as 3D arc length along path.'},
            'path_tolerance_m':{'type':'number','description':'With path: axis vertices closer than this to the simplified axis are dropped (default 0.002 m, 0 keeps all).'},
            'up':VECTOR,
            'selection_id':{'type':'string','description':'Source points of this component for the fit.'},
            'section_selection_ids':{'type':'array','items':{'type':'string'}},'experiment_id':{'type':'string'},
            'element_id':{'type':'string','description':'Existing free mesh to replace under the same ID.'},
            'replaces':{'type':'array','items':{'type':'string'}},'profile_name':{'type':'string'},
            'profile_status':{'type':'string','enum':['measured','derived','assumed']},
            'ifc':{'type':'object','additionalProperties':True},'tolerance':{'type':'number'},
            'baseline_id':{'type':'string'},'uncertainty':{'type':'string'}},
        'ifc_capabilities':{'asset':{'type':'string','enum':list(ASSETS)},'schema':{'type':'string','enum':['IFC4','IFC4X3_ADD2','IFC4X3']}},
        'configure_ifc':{
            'asset':{'type':'string','enum':list(ASSETS),'description':'Facility kind, e.g. bridge. Not the IFC entity or predefined type.'},
            'schema':{'type':'string','enum':['IFC4','IFC4X3_ADD2','IFC4X3'],'description':'Use IFC4X3_ADD2 for infrastructure.'},
            'site_name':{'type':'string'},'asset_name':{'type':'string'},
            'asset_type':{'type':'string','description':'Optional IFC PredefinedType; obtain exact allowed values from ifc_capabilities. Omit if unknown.'},
            'parts':{'type':'array','items':{'type':'object','additionalProperties':False,'properties':{
                'id':{'type':'string','required':True},'name':{'type':'string'},'parent':{'type':'string'},
                'type':{'type':'string','required':True,'description':'Exact IFC facility-part enum from ifc_capabilities.'},
                'usage':{'type':'string','enum':['REGION','LATERAL','LONGITUDINAL','VERTICAL','NOTDEFINED']}}}},
            'levels':{'type':'array','items':{'type':'object','additionalProperties':False,'properties':{
                'id':{'type':'string','required':True},'name':{'type':'string','required':True},'elevation':{'type':'number','required':True}}}},
            'map':{'type':'object','additionalProperties':True}},
        'request_view':{
            'position':VECTOR,'target':VECTOR,'up':VECTOR,'projection':{'type':'string','enum':['orthographic','perspective']},
            'span':{'type':'number','description':'View span in metres; request field is span, response field is span_m.'},
            'region':REGION,'label':{'type':'string'},'image_detail':{'type':'string','enum':['high','low']},
            'mode':{'type':'string','enum':['scan','ifc','overlay','comparison'],'description':'comparison shows scan left and actual IFC wireframe over scan right, using one camera.'},
            'element_ids':{'type':'array','items':{'type':'string'}},'selection_id':{'type':'string'},
            'box':{'type':'object','additionalProperties':True,'description':'Oriented source crop: origin, axes, local min and max.'},
            'width':{'type':'number'},'height':{'type':'number'},
            'section':{'type':'object','additionalProperties':False,'properties':{
                'origin':{**VECTOR,'required':True},'normal':{**VECTOR,'required':True},'thickness':{'type':'number'}}}},
    }
