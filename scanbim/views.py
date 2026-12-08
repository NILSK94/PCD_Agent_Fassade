"""Deterministic software point renderer with explicit camera metadata."""
from __future__ import annotations
import uuid
import numpy as np
from PIL import Image, ImageDraw
from .geometry import unit, vector

def render_view(scene, position=None, target=None, up=None, projection="orthographic",
                span=None, region=None, section=None, width=960, height=640, label="Agentenansicht",
                mode='scan',element_ids=None,box=None,selection_id=None):
    if mode not in ('scan','ifc','overlay','comparison'):raise ValueError('mode: scan, ifc, overlay or comparison.')
    if projection not in ("orthographic","perspective"): raise ValueError("Invalid projection.")
    width,height=int(width),int(height)
    if not 128<=width<=1600 or not 128<=height<=1200: raise ValueError("Invalid image size.")
    if selection_id:
        if box:raise ValueError('Use box or selection_id, not both.')
        from .segmentation import sample_selection
        p,c,source_ids,total,selection_sampled=sample_selection(scene,region,180000,selection_id)
        if section:
            mask=np.abs((p-vector(section['origin']))@unit(section['normal']))<=float(section.get('thickness',.1))/2
            p,c,source_ids=p[mask],c[mask],source_ids[mask]
    else:
        p,c,source_ids,total=scene.sample(region,180000,section=section,box=box)
        selection_sampled=len(p)<total
    if not len(p): raise ValueError("The selected view contains no points.")
    if len(p)>180000:
        idx=np.linspace(0,len(p)-1,180000,dtype=int);p,c=p[idx],c[idx]
    bounds=np.array([p.min(axis=0),p.max(axis=0)]);center=bounds.mean(axis=0)
    extent=max(float(np.max(bounds[1]-bounds[0])),.1)
    target=vector(target if target is not None else center)
    position=vector(position if position is not None else target+extent*np.array([1.1,-1.4,1.]))
    forward=unit(target-position);up=unit(up if up is not None else [0,0,1])
    if abs(up@forward)>.999: up=np.array([0.,1.,0.])
    right=unit(np.cross(forward,up));up=unit(np.cross(right,forward))
    rotation=np.array([right,up,forward]);q=(p-position)@rotation.T
    span=float(span if span is not None else extent*1.45)
    if not .001<span<1e9: raise ValueError("Invalid view span.")
    fx=width/span
    if projection=="perspective":
        fx=width/(2*np.tan(np.radians(50)/2));scale=fx/np.maximum(q[:,2],1e-9)
    else: scale=np.full(len(p),fx)
    px=np.rint(width/2+q[:,0]*scale).astype(int)
    py=np.rint(height/2-q[:,1]*scale).astype(int)
    visible=(q[:,2]>0)&(px>=0)&(px<width)&(py>=0)&(py<height)
    idx=np.where(visible)[0];idx=idx[np.argsort(q[idx,2])[::-1]]
    pixels=np.empty((height,width,3),dtype=np.uint8);pixels[:]=[15,25,36]
    pixels[py[idx],px[idx]]=c[idx]
    img=Image.fromarray(pixels);ifc_info=None
    if mode!='scan':
        from .ifc_export import inspect_ifc
        from .timelapse import mesh_section
        _,report=inspect_ifc(scene.state,meshes=True)
        if element_ids is not None and (not isinstance(element_ids,list) or not element_ids or
                any(key not in report['elements'] for key in element_ids)):
            raise ValueError('element_ids: give existing IFC elements.')
        shapes={k:s for k,s in report['elements'].items() if element_ids is None or k in element_ids}
        if not shapes:raise ValueError('No renderable IFC geometry; create model elements first.')
        overlay=img.copy() if mode!='ifc' else Image.new('RGB',(width,height),(15,25,36))
        painter=ImageDraw.Draw(overlay);segments_drawn=0;segments_total=0
        for shape in shapes.values():
            vertices,faces=np.asarray(shape['vertices']),np.asarray(shape['faces'],int)
            if section:
                segments=mesh_section(vertices,faces,vector(section['origin']),unit(section['normal']))
            else:
                edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
                segments=vertices[edges]
            if region and len(segments):
                lo,hi=vector(region['min']),vector(region['max'])
                segments=segments[np.all(segments.max(axis=1)>=lo,axis=1)&np.all(segments.min(axis=1)<=hi,axis=1)]
            segments_total+=len(segments)
            if len(segments)>12000:segments=segments[np.linspace(0,len(segments)-1,12000,dtype=int)]
            camera=(segments-position)@rotation.T
            for edge in camera:
                if np.any(edge[:,2]<=0):continue
                scale=fx/edge[:,2] if projection=='perspective' else np.full(2,fx)
                xy=np.column_stack([width/2+edge[:,0]*scale,height/2-edge[:,1]*scale])
                if np.any(xy.max(axis=0)<0) or xy[:,0].min()>=width or xy[:,1].min()>=height:continue
                painter.line([tuple(point) for point in xy],fill=(89,229,203),width=2)
                segments_drawn+=1
        painter.text((18,40),'IFC actual geometry | green wireframe'+(' | exact central section' if section else ''),fill=(89,229,203))
        if mode=='comparison':
            combined=Image.new('RGB',(width*2,height));combined.paste(img,(0,0));combined.paste(overlay,(width,0));img=combined
        else:img=overlay
        ifc_info={'element_ids':list(shapes),'segments_drawn':segments_drawn,'segments_total':segments_total,
                  'edge_limit_per_element':12000,'issues':report['issues'],
                  'note':'Actual IFC wireframe, no hidden-line removal. Comparison uses identical camera: scan left, scan + IFC right. Section contours intersect IFC triangles at the central plane; scan points lie within the requested slab thickness.'}
    draw=ImageDraw.Draw(img)
    draw.text((18,18),str(label)[:100],fill=(190,216,222))
    draw.text((18,height-28),f"{projection} | Z up | metres | {len(p):,} points",fill=(133,161,172))
    vid=uuid.uuid4().hex[:10];filename=f"view-{vid}.png";img.save(scene.folder/filename)
    metadata={"id":vid,"label":label,"file":filename,"position":position.tolist(),"target":target.tolist(),
              "up":up.tolist(),"rotation_world_to_camera":rotation.tolist(),"projection":projection,
              "span_m":span,"fov_degrees":50 if projection=="perspective" else None,
              "image_size":list(img.size),"panel_image_size":[width,height],"pixel_focal_scale":fx,"region":region,"section":section,
              "coordinate_system":"right-handed Z-up, metres, source coordinates","source_hash":scene.state["source_hash"],
              "point_count":len(p),"visible_points":int(visible.sum()),"region_point_count":total,"sampled":selection_sampled,
              "selection_id":selection_id,"box":box,"mode":mode,"ifc_comparison":ifc_info,
              "url":f"/api/scenes/{scene.state['id']}/artifacts/{filename}"}
    scene.state["views"].append(metadata)
    return metadata
