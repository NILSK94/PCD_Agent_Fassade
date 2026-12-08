import tempfile
from pathlib import Path
import unittest
import numpy as np
import ifcopenshell
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim.segmentation import load_selection


class SectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # Two separated horizontal profiles: a thin top and a lower member.
        x,z=np.meshgrid(np.linspace(-2,2,81),[0.,1.])
        self.local=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
        self.axes=np.array([[.8,.6,0],[-.6,.8,0],[0,0,1]])
        self.origin=np.array([10.,20.,3.])
        self.points=self.local@self.axes+self.origin
        outside=np.array([[100.,100.,100.],[101.,100.,100.]])
        self.scene=SceneStore(Path(self.temp.name)).create(np.vstack([outside,self.points]),
            np.zeros((len(self.points)+2,3),dtype=np.uint8),'Rotated asset','source')
        self.tools=ToolRegistry()
        self.box={'origin':self.origin.tolist(),'axes':self.axes.tolist(),
                  'min':[-1.01,-.1,-.1],'max':[1.01,.1,1.1]}

    def test_oriented_crop_keeps_only_source_points_inside_box(self):
        result=self.tools.call(self.scene,'crop_points',{'box':self.box})
        ids,sampled=load_selection(self.scene,result['selection_id'])
        expected=np.flatnonzero(np.abs(self.local[:,0])<=1.01)+2
        np.testing.assert_array_equal(ids,expected)
        self.assertFalse(sampled)
        self.assertEqual(result['matching_point_count'],len(expected))
        self.assertTrue(any(o['kind']=='lines' for o in self.scene.state['overlays']))

    def test_section_preserves_layers_coordinates_and_downstream_selection(self):
        result=self.tools.call(self.scene,'section_profile',{'origin':self.origin.tolist(),
            'normal':self.axes[1].tolist(),'u_axis':self.axes[0].tolist(),'thickness':.05,'box':self.box,'bins':32})
        ids,sampled=load_selection(self.scene,result['selection_id'])
        self.assertFalse(sampled)
        uv=np.array(result['preview_uv']);source=np.array(result['preview_source_indices'])
        np.testing.assert_allclose(uv[:,0],(self.scene.points[source]-self.origin)@self.axes[0],atol=1e-12)
        np.testing.assert_allclose(uv[:,1],(self.scene.points[source]-self.origin)@np.array(result['v_axis']),atol=1e-12)
        self.assertEqual(set(np.round(np.abs(uv[:,1]),6)),{0.,1.})
        cells=np.array(result['occupancy']['cells'])
        self.assertEqual(int(cells[:,2].sum()),len(ids))
        cropped=self.tools.call(self.scene,'crop_points',{'selection_id':result['selection_id'],
            'region':{'min':[0,0,3.9],'max':[20,30,4.1]}})
        chosen,_=load_selection(self.scene,cropped['selection_id'])
        np.testing.assert_allclose(self.scene.points[chosen,2],4.)
        self.assertTrue(any(o['label']=='Local source crop' for o in self.scene.state['overlays']))

    def test_filter_precedes_sampling_and_reports_real_local_count(self):
        result=self.tools.call(self.scene,'crop_points',{'box':self.box,'sample_limit':5})
        ids,sampled=load_selection(self.scene,result['selection_id'])
        self.assertEqual(len(ids),5)
        self.assertGreater(result['matching_point_count'],5)
        self.assertTrue(sampled)
        self.assertTrue(np.all(np.abs((self.scene.points[ids]-self.origin)@self.axes[0])<=1.01))

    def test_invalid_frames_and_empty_regions_are_rejected(self):
        bad={**self.box,'axes':[[1,0,0],[1,0,0],[0,0,1]]}
        with self.assertRaises(ValueError):self.tools.call(self.scene,'crop_points',{'box':bad})
        with self.assertRaises(ValueError):self.tools.call(self.scene,'section_profile',{
            'origin':[0,0,0],'normal':[0,1,0],'thickness':float('nan')})
        with self.assertRaises(ValueError):self.tools.call(self.scene,'crop_points',{
            'region':{'min':[-10,-10,-10],'max':[-9,-9,-9]}})

    def test_series_follows_curved_sloping_reference_and_retains_source_identity(self):
        from scanbim.sections import section_series
        path=np.array([[0.,0,0],[3.,0,1],[3.,4,2]])
        lengths=np.linalg.norm(np.diff(path,axis=0),axis=1)
        stations=[0.,lengths[0]/2,lengths[0],lengths[0]+lengths[1]/2,sum(lengths)]
        normals=[(path[1]-path[0])/lengths[0],(path[2]-path[1])/lengths[1]]
        bisector=normals[0]+normals[1];bisector/=np.linalg.norm(bisector)
        expected_origins=[path[0],(path[0]+path[1])/2,path[1],(path[1]+path[2])/2,path[2]]
        expected_normals=[normals[0],normals[0],bisector,normals[1],normals[1]]
        points=[]
        for origin,n in zip(expected_origins,expected_normals):
            u=np.cross([0,0,1],n);u/=np.linalg.norm(u);v=np.cross(n,u)
            points.extend([origin+u*x+v*z for x in [-.2,0,.2] for z in [-.1,.1]])
        scene=SceneStore(Path(self.temp.name)/'series').create(np.array(points),
            np.zeros((len(points),3),dtype=np.uint8),'Curved asset','source')
        result=self.tools.call(scene,'section_series',{'path':path.tolist(),'stations':stations,'thickness':.01})
        self.assertEqual(result['path_status'],'agent_supplied_hypothesis')
        self.assertAlmostEqual(result['path_length_m'],sum(lengths))
        for i,profile in enumerate(result['sections']):
            self.assertEqual(profile['status'],'measured')
            np.testing.assert_allclose(profile['origin'],expected_origins[i],atol=1e-12)
            np.testing.assert_allclose(profile['normal'],expected_normals[i],atol=1e-12)
            frame=np.array([profile['u_axis'],profile['v_axis'],profile['normal']])
            np.testing.assert_allclose(frame@frame.T,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(frame),1.)
            ids,sampled=load_selection(scene,profile['selection_id'])
            self.assertFalse(sampled)
            np.testing.assert_array_equal(ids,np.arange(i*6,(i+1)*6))
        self.assertTrue(any(o['label']=='Reference axis / gradient hypothesis' for o in scene.state['overlays']))
        view=self.tools.call(scene,'request_view',result['sections'][2]['view_arguments'])
        self.assertEqual(view['selection_id'],result['sections'][2]['selection_id'])
        self.assertTrue((scene.folder/view['file']).is_file())
        np.testing.assert_allclose(view['section']['normal'],bisector)

    def test_series_preserves_empty_station_and_filters_before_sampling(self):
        origin=self.origin.tolist()
        path=[origin,(self.origin+self.axes[1]*2).tolist()]
        result=self.tools.call(self.scene,'section_series',{'path':path,'stations':[0.,1.],
            'thickness':.01,'sample_limit':5})
        first,empty=result['sections']
        self.assertEqual(first['status'],'measured')
        self.assertTrue(first['sampled'])
        self.assertEqual(first['point_count'],5)
        self.assertEqual(first['matching_point_count'],len(self.local))
        self.assertEqual(empty['status'],'empty')
        self.assertNotIn('selection_id',empty)
        # A sampled parent remains sampled even if the next slice has fewer points.
        again=self.tools.call(self.scene,'section_series',{'path':path,'stations':[0.],
            'selection_id':first['selection_id'],'thickness':.01})
        self.assertTrue(again['sections'][0]['sampled'])
        self.assertEqual(again['sections'][0]['count_scope'],'previous_selection')

    def test_series_rejects_invalid_paths_stations_and_frames(self):
        valid={'path':[[0,0,0],[1,0,0]],'stations':[0.,1.]}
        for changes in ({'path':[[0,0,0],[0,0,0]]},{'stations':[-1.]},
                        {'stations':[0.,2.]},{'stations':[1.,0.]},{'stations':[0.,0.]},
                        {'path':[[0,0,0],[0,0,1]]},{'stations':[float('nan')]},
                        {'stations':list(np.linspace(0,1,25))}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                self.tools.call(self.scene,'section_series',{**valid,**changes})

    def test_infrastructure_schema_alias_exports_real_ifc43_bridge(self):
        result=self.tools.call(self.scene,'configure_ifc',{'asset':'bridge','schema':'IFC4X3','asset_name':'Measured bridge'})
        self.assertEqual(result['schema'],'IFC4X3_ADD2')
        vertices=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]]
        faces=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        self.scene.state['experiments'].append({'id':'fixture','ok':True,'result':{'vertices':vertices,'faces':faces}})
        self.tools.call(self.scene,'create_mesh',{'experiment_id':'fixture','name':'Measured member','semantic':'beam','geometry_role':'solid'})
        self.tools.call(self.scene,'export_ifc',{})
        model=ifcopenshell.open(str(self.scene.folder/'reconstruction.ifc'))
        self.assertEqual(model.schema_identifier,'IFC4X3_ADD2')
        self.assertEqual(len(model.by_type('IfcBridge')),1)
        self.assertEqual(len(model.by_type('IfcBeam')),1)

    def test_invalid_asset_type_lists_supported_values_instead_of_falling_back(self):
        with self.assertRaisesRegex(ValueError,'asset_type'):
            self.tools.call(self.scene,'configure_ifc',{'asset':'bridge','schema':'IFC4X3','asset_type':'BRIDGE'})
        self.assertNotEqual(self.scene.state['ifc'].get('asset'),'bridge')
