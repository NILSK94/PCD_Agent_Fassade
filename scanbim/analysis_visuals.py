"""Bounded, measured analysis overlays shared by live views and recordings."""
import numpy as np

COLORS=((89,229,203),(111,168,255),(255,186,105),(195,145,255),(255,125,163),(177,232,117))


def analysis_overlays(scene, tool, result):
    overlays=[]
    def add(kind,vertices,color,label,**extra):
        vertices=np.asarray(vertices,float)
        overlays.append(dict(kind=kind,vertices=vertices.tolist(),colors=[list(color)]*len(vertices),
                             label=label,source='local-analysis',**extra))
    if tool=='detect_planes':
        for i,plane in enumerate(result.get('planes',[])[:12]):
            o,u,v=(np.asarray(plane[k]) for k in ('origin','u','v'))
            w,h=plane['width'],plane['height'];color=COLORS[i%len(COLORS)]
            corners=np.array([o,o+u*w,o+u*w+v*h,o+v*h])
            add('mesh',corners,color,plane['id'],faces=[[0,1,2],[0,2,3]])
            add('lines',corners[[0,1,1,2,2,3,3,0]],color,plane['id'])
    elif tool=='pca':
        center=np.asarray(result['center']);axes=np.asarray(result['axes'])
        lo,hi=np.asarray(result['local_min']),np.asarray(result['local_max'])
        corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])@axes+center
        edges=[(i,i^(1<<axis)) for i in range(8) for axis in range(3) if not i&(1<<axis)]
        add('lines',corners[np.array(edges).ravel()],COLORS[0],'PCA bounds')
        for i,axis in enumerate(axes):
            add('lines',[center,center+axis*max((hi[i]-lo[i])*.55,.03)],COLORS[i],'PCA axis')
    elif tool=='crop_points':
        from .segmentation import load_selection
        ids,_=load_selection(scene,result['selection_id'])
        subset=ids[np.linspace(0,len(ids)-1,min(len(ids),2000),dtype=int)]
        add('points',scene.points[subset],COLORS[0],'Local source crop')
        box=result.get('box')
        if box:
            lo,hi=np.asarray(box['min']),np.asarray(box['max'])
            corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])@np.asarray(box['axes'])+box['origin']
        else:
            lo,hi=np.asarray(result['bounds']['min']),np.asarray(result['bounds']['max'])
            corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        edges=[(i,i^(1<<axis)) for i in range(8) for axis in range(3) if not i&(1<<axis)]
        add('lines',corners[np.array(edges).ravel()],COLORS[1],'Source crop bounds')
    elif tool=='derive_alignment':
        path=np.asarray(result['path'])
        add('lines',np.stack([path[:-1],path[1:]],axis=1).reshape(-1,3),COLORS[0],'Measured axis / gradient')
        add('lines',path[[0,-1]],COLORS[2],'Straight chord (comparison)')
    elif tool=='fit_alignment_elements':
        path=np.asarray(result['path'])
        add('lines',np.stack([path[:-1],path[1:]],axis=1).reshape(-1,3),COLORS[0],'Fitted design-element axis')
        ticks=[]
        for e in result['lageplan']['elemente']:
            for key in ('start_xy','ende_xy'):
                xy=np.asarray(e[key]);i=int(np.argmin(np.linalg.norm(path[:,:2]-xy,axis=1)))
                ticks+=[[xy[0],xy[1],path[i,2]-.5],[xy[0],xy[1],path[i,2]+.5]]
        if ticks:add('lines',ticks,COLORS[2],'Element boundaries (BA/BE)')
    elif tool=='detect_bearings':
        for i,item in enumerate(result.get('lager',[])[:12]):
            a,b=np.asarray(item['unterkante_xyz']),np.asarray(item['oberkante_xyz'])
            add('lines',np.stack([a,b])[None].reshape(-1,3),COLORS[i%len(COLORS)],f"{item['id']} {item['typ_hinweis']}")
    elif tool=='detect_deck_equipment':
        for i,lane in enumerate(result.get('objekte_laengs',[])[:10]):
            line=np.asarray(lane['linie_xyz'])
            if len(line)>1:add('lines',np.stack([line[:-1],line[1:]],axis=1).reshape(-1,3),COLORS[i%len(COLORS)],f"{lane['id']} {lane['klasse']}")
            anchors=np.asarray(lane['verankerungen_xyz'])
            if len(anchors):add('lines',np.stack([anchors,anchors+[0,0,lane['hoehe_m']]],axis=1).reshape(-1,3),COLORS[i%len(COLORS)],f"{lane['id']} Pfosten/Verankerungen")
    elif tool=='section_stack':
        for i,overlay in enumerate(result.get('overlays',[])[:12]):
            add('lines',np.asarray(overlay['vertices']),COLORS[i%len(COLORS)],overlay['label'])
    elif tool=='section_series':
        path=np.asarray(result['path'])
        add('lines',np.stack([path[:-1],path[1:]],axis=1).reshape(-1,3),COLORS[0],'Reference axis / gradient hypothesis')
        for i,section in enumerate(result['sections']):
            if section['status']!='measured':continue
            ids=np.asarray(section['preview_source_indices'],int)
            add('points',scene.points[ids],COLORS[i%len(COLORS)],'Measured station %.3f m'%section['station_m'])
            o,u,v=(np.asarray(section[k]) for k in ('origin','u_axis','v_axis'))
            grid=section['occupancy'];a,b=grid['u_edges'],grid['v_edges']
            corners=np.array([o+u*x+v*y for x,y in [(a[0],b[0]),(a[-1],b[0]),(a[-1],b[-1]),(a[0],b[-1])]])
            add('lines',corners[[0,1,1,2,2,3,3,0]],COLORS[i%len(COLORS)],'Section frame %.3f m'%section['station_m'])
    elif tool=='section_profile':
        ids=np.asarray(result['preview_source_indices'],int)
        add('points',scene.points[ids],COLORS[2],'Measured section points')
        o,u,v=(np.asarray(result[k]) for k in ('origin','u_axis','v_axis'))
        grid=result['occupancy'];lo=[grid['u_edges'][0],grid['v_edges'][0]];hi=[grid['u_edges'][-1],grid['v_edges'][-1]]
        corners=np.array([o+u*a+v*b for a,b in [(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])]])
        add('lines',corners[[0,1,1,2,2,3,3,0]],COLORS[1],'Numerical section frame')
    elif tool=='measure' and 'coordinates' in result:
        add('lines',result['coordinates'],COLORS[2],'Measured distance')
        add('points',result['coordinates'],COLORS[2],'Measured endpoints')
    elif tool=='get_points':
        points=np.asarray(result['points']);ids=np.linspace(0,len(points)-1,min(len(points),2000),dtype=int)
        if len(ids):
            overlays.append(dict(kind='points',vertices=points[ids].tolist(),
                colors=np.asarray(result['colors'])[ids].tolist(),label='Source sample',source='local-analysis'))
    elif tool=='validate' and scene.state.get('quality'):
        quality=scene.state['quality'];ids=np.asarray(quality['sample_ids'],int)
        subset=np.linspace(0,len(ids)-1,min(len(ids),10000),dtype=int)
        distance=np.asarray(quality['distances_m'])[subset]
        ratio=np.clip(distance/max(float(result.get('tolerance_m',.03)),1e-9),0,2)/2
        rgb=np.array([89,229,203])*(1-ratio[:,None])+np.array([255,110,124])*ratio[:,None]
        overlays.append(dict(kind='points',vertices=scene.points[ids[subset]].tolist(),
            colors=rgb.astype(int).tolist(),label='Scan / model residuals',source='local-analysis'))
    elif tool=='inspect_fit':
        worst=result.get('worst_points',[])
        if worst:
            # Fit records store explicit world coordinates, never image-derived positions.
            points=[p.get('xyz',p.get('point',p.get('coordinates'))) if isinstance(p,dict) else p for p in worst]
            points=[p for p in points if p is not None]
            if points:add('points',points,(255,110,124),'Fit residuals')
    else:return
    if overlays:
        previous=[o for o in scene.state['overlays'] if o.get('source')!='local-analysis'][-6:]
        scene.state['overlays']=previous+overlays
