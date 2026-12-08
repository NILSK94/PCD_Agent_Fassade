"""Dense intermediate IFC geometry survives execution, adoption and revision."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scanbim import experiments
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry
from scanbim.ifc_export import build_ifc, mesh_topology
from scanbim.ifc_tools import parse_mesh


class DenseMeshTests(unittest.TestCase):
    def test_dense_plugin_result_becomes_ifc_and_can_be_revised_under_same_id(self):
        n=13000
        theta=np.arange(n)*2*np.pi/n
        ring=np.c_[np.cos(theta),np.sin(theta),np.zeros(n)]
        vertices=np.vstack([ring,ring+[0,0,2],[[0,0,0],[0,0,2]]])
        i=np.arange(n);j=(i+1)%n
        faces=np.vstack([np.c_[i,j,j+n],np.c_[i,j+n,i+n],
                         np.c_[np.full(n,2*n),j,i],np.c_[np.full(n,2*n+1),i+n,j+n]])
        self.assertTrue(mesh_topology(vertices,faces)[0])
        payload=json.dumps({'ok':True,'result':{'vertices':vertices.tolist(),'faces':faces.tolist()}}).encode()
        self.assertGreater(len(payload),2_000_000)
        class Process:
            def __init__(self,*args,**kwargs):
                self.stdout=io.BytesIO(payload);self.stderr=io.BytesIO()
            def poll(self):return 0
        with tempfile.TemporaryDirectory() as folder:
            scene=SceneStore(Path(folder)).create(vertices[:4],np.zeros((4,3),dtype=np.uint8),'Dense part','source')
            tools=ToolRegistry()
            with patch.object(experiments,'docker_status',return_value={'available':True,'image_id':'fixture'}), \
                 patch.object(experiments.subprocess,'Popen',Process),patch.object(experiments.subprocess,'run'):
                result=tools.call(scene,'run_experiment',{'name':'Dense measured part','code':'result = {}'})
            self.assertTrue(result['ok'],result.get('error'))
            part=tools.call(scene,'create_mesh',{'experiment_id':result['id'],'semantic':'column',
                'name':'Dense column','geometry_role':'solid'})
            self.assertEqual(len(part['vertices']),26002)
            self.assertEqual(len(part['faces']),52000)
            model,*_=build_ifc(scene.state)
            self.assertEqual(len(model.by_type('IfcColumn')),1)
            self.assertEqual(len(model.by_type('IfcCartesianPointList3D')[0].CoordList),26002)
            # A geometric refinement keeps identity and detail rather than adding a duplicate.
            refined=vertices.copy();refined[:,0]*=1.01
            part2=tools.call(scene,'create_mesh',{'experiment_id':result['id'],'element_id':part['id'],
                'vertices':refined.tolist(),'faces':faces.tolist(),'semantic':'column','geometry_role':'solid'})
            self.assertEqual(part2['id'],part['id'])
            self.assertEqual(len(scene.state['elements']),1)
            self.assertEqual(len(part2['vertices']),26002)
            self.assertAlmostEqual(part2['vertices'][0][0],1.01)

    def test_dense_mesh_still_requires_valid_indices_and_closed_solid(self):
        with self.assertRaises(ValueError):parse_mesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1,99]],'surface')
        with self.assertRaises(ValueError):parse_mesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]],'solid')
        with self.assertRaises(ValueError):parse_mesh(np.zeros((50001,3)),[[0,1,2]],'surface')
