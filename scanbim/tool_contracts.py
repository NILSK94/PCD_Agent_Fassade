"""Model-facing native argument schemas for commonly confused contracts."""
from .ifc_export import ASSETS

VECTOR={'type':'array','items':{'type':'number'}}
REGION={'type':'object','additionalProperties':False,'properties':{
    'min':{**VECTOR,'required':True},'max':{**VECTOR,'required':True}}}


def native_parameters():
    return {
        'section_series':{
            'path':{'type':'array','items':VECTOR,'description':'2..128 measured WORLD XYZ reference points; 3D axis, metres.','required':True},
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
            'path':{'type':'array','items':VECTOR,'description':'Curved/graded part instead of origin/axis/length_m: measured WORLD XYZ axis (same as section_series); profile follows every tangent with mitred joints.'},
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
            'asset':{'type':'string','enum':list(ASSETS),'description':'Facility kind, e.g. building. Not the IFC entity or predefined type.'},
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
