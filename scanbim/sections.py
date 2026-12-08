"""Local crop and section evidence; no prescribed asset shape or fitting method."""
import numpy as np
from .geometry import vector, unit
from .segmentation import save_selection, load_selection


def section_series(scene, path, stations, thickness=.1, up=None, region=None,
                   selection_id=None, sample_limit=200000, bins=48):
    """Measure source sections along a model-selected 3D reference polyline.

    The path is an investigation hypothesis, never an automatically fitted asset axis.
    Stations use 3D arc length; corners use the bisector of neighbouring tangents.
    """
    path=np.asarray(path,dtype=float)
    if path.ndim!=2 or path.shape[1]!=3 or not 2<=len(path)<=128 or not np.isfinite(path).all():
        raise ValueError('path: 2 to 128 finite 3D vertices required.')
    delta=np.diff(path,axis=0);lengths=np.linalg.norm(delta,axis=1)
    if np.any(lengths<1e-8):raise ValueError('path: consecutive vertices must differ.')
    cumulative=np.r_[0.,np.cumsum(lengths)];tangents=delta/lengths[:,None]
    stations=np.asarray(stations,dtype=float)
    if stations.ndim!=1 or not 1<=len(stations)<=24 or not np.isfinite(stations).all():
        raise ValueError('stations: 1 to 24 finite stations in metres required.')
    if np.any(stations<0) or np.any(stations>cumulative[-1]) or np.any(np.diff(stations)<=0):
        raise ValueError('stations: give strictly increasing values between 0 and the path length (3D).')
    up=unit([0,0,1] if up is None else up)
    # Validate every frame before measuring or persisting any source selections.
    frames=[]
    for station in stations:
        i=min(int(np.searchsorted(cumulative,station,side='right')-1),len(lengths)-1)
        origin=path[i]+tangents[i]*(station-cumulative[i]);normal=tangents[i]
        if i>0 and abs(station-cumulative[i])<1e-8:
            normal=unit(tangents[i-1]+tangents[i])
        u=unit(np.cross(up,normal))
        frames.append((origin,normal,u))
    profiles=[]
    for station,(origin,normal,u) in zip(stations,frames):
        try:
            profile=section_profile(scene,origin,normal,thickness,u,region=region,
                selection_id=selection_id,sample_limit=sample_limit,bins=bins)
            profile['status']='measured'
        except ValueError as error:
            if not str(error).startswith('Section contains no points'):raise
            profile={'status':'empty','point_count':0,'matching_point_count':0,
                'origin':origin.tolist(),'normal':normal.tolist(),'u_axis':u.tolist(),
                'v_axis':np.cross(normal,u).tolist(),
                'note':'No points in the examined section band; this is no evidence of an element boundary or opening.'}
        profile['station_m']=float(station)
        profiles.append(profile)
    return {'path':path.tolist(),'path_length_m':float(cumulative[-1]),
        'station_definition':'3D arc length along supplied reference polyline, metres',
        'path_status':'agent_supplied_hypothesis','sections':profiles,
        'note':'Each section filtered separately from the source data, then sampled locally. '
               'Use the per-section selection_id for segmentation/plugins/views. '
               'Determine element outlines and their assignment along the axis yourself; '
               'the end points of the reference are not automatically detected structure ends. '
               'Do not automatically connect empty sections and data gaps.'}


def _points(scene, region, box, section, selection_id, sample_limit):
    limit=int(sample_limit)
    if not 1<=limit<=200000:raise ValueError('sample_limit: 1 to 200000.')
    if selection_id:
        ids,sampled=load_selection(scene,selection_id)
        points=scene.points[ids];mask=np.ones(len(ids),bool)
        if region:
            lo,hi=vector(region['min']),vector(region['max'])
            if np.any(lo>=hi):raise ValueError('Region: min < max required.')
            mask &= np.all((points>=lo)&(points<=hi),axis=1)
        if box:raise ValueError('Select an oriented box directly from the source; alternatively use selection_id.')
        if section:mask &= np.abs((points-vector(section['origin']))@unit(section['normal']))<=section['thickness']/2
        ids=ids[mask];total=len(ids)
        if total>limit:ids=ids[np.linspace(0,total-1,limit,dtype=int)]
        return scene.points[ids],ids,total,sampled or len(ids)<total
    points,_,ids,total=scene.sample(region,limit=limit,section=section,box=box)
    return points,ids,total,len(points)<total


def crop_points(scene, region=None, box=None, selection_id=None, sample_limit=200000):
    if not region and not box and not selection_id:
        raise ValueError('Provide region, an oriented box or selection_id for a local crop.')
    points,ids,total,sampled=_points(scene,region,box,None,selection_id,sample_limit)
    if not len(points):raise ValueError('Crop contains no points.')
    key=save_selection(scene,ids,sampled)
    return {'selection_id':key,'point_count':len(ids),'matching_point_count':total,'sampled':sampled,
            'count_scope':'previous_selection' if selection_id else 'full_source',
            'source_point_count':len(scene.points),'bounds':{'min':points.min(axis=0).tolist(),'max':points.max(axis=0).tolist()},
            'region':region,'box':box,
            'note':'Filter applied to the source data before sampling; use selection_id for local analysis and run_plugin. A crop is not yet an element segmentation.'}


def section_profile(scene, origin, normal, thickness=.1, u_axis=None, region=None, box=None,
                    selection_id=None, sample_limit=200000, bins=48):
    origin=vector(origin);normal=unit(normal);thickness=float(thickness);bins=int(bins)
    if not np.isfinite(thickness) or not .001<=thickness<=10:raise ValueError('Section thickness: 0.001 to 10 metres.')
    if not 4<=bins<=128:raise ValueError('bins: 4 to 128.')
    candidate=vector(u_axis) if u_axis is not None else np.eye(3)[np.argmin(np.abs(normal))]
    u=unit(candidate-normal*np.dot(candidate,normal));v=np.cross(normal,u)
    section={'origin':origin.tolist(),'normal':normal.tolist(),'thickness':thickness}
    points,ids,total,sampled=_points(scene,region,box,section,selection_id,sample_limit)
    if not len(points):raise ValueError('Section contains no points; adjust position, crop or thickness.')
    uv=np.column_stack(((points-origin)@u,(points-origin)@v))
    grid,ue,ve=np.histogram2d(uv[:,0],uv[:,1],bins=bins)
    occupied=np.argwhere(grid>0)
    profiles=[]
    for i in range(bins):
        mask=(uv[:,0]>=ue[i])&(uv[:,0]<=ue[i+1] if i==bins-1 else uv[:,0]<ue[i+1])
        values=uv[mask,1]
        if len(values):profiles.append({'u':float((ue[i]+ue[i+1])/2),'count':int(len(values)),
                                       'v_quantiles':np.quantile(values,[.05,.5,.95]).tolist()})
    preview=np.linspace(0,len(ids)-1,min(1200,len(ids)),dtype=int)
    selection=save_selection(scene,ids,sampled)
    span=max(float(np.ptp(uv,axis=0).max())*1.2,.1)
    return {'selection_id':selection,'point_count':len(ids),'matching_point_count':total,
            'sampled':sampled,'count_scope':'previous_selection' if selection_id else 'full_source',
            'origin':origin.tolist(),'normal':normal.tolist(),'u_axis':u.tolist(),'v_axis':v.tolist(),
            'thickness_m':thickness,'region':region,'box':box,'unit':'m',
            'profile':profiles,'occupancy':{'u_edges':ue.tolist(),'v_edges':ve.tolist(),
                'cells':[[int(i),int(j),int(grid[i,j])] for i,j in occupied]},
            'preview_uv':uv[preview].tolist(),'preview_source_indices':ids[preview].tolist(),
            'view_arguments':{'selection_id':selection,'position':(origin+normal*span).tolist(),
                'target':origin.tolist(),'up':v.tolist(),'projection':'orthographic','span':span,
                'section':section,'mode':'scan','label':'Measured transverse section'},
            'note':'Numerical section through the source data. Quantiles and grid are descriptions, not finished element outlines. Watch for gaps and multiple layers; analyse the exact selected points via selection_id.'}
