"""Regression cases taken from the failed reconstruction's actual calls."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from scanbim.app import create_app, StartAgent, HarnessAction
from scanbim.tools import ToolRegistry
from scanbim.ifc_export import build_ifc
from scanbim import runtime_version
from scanbim.tool_contracts import native_parameters
from scanbim.segmentation import save_selection


class WorkflowRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.app=create_app(Path(self.temp.name))
        self.scene=self.app.state.store.create(np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0],[.5,.5,.2]]),
            np.zeros((5,3),dtype=np.uint8),'Observed asset','source')
        self.sid=self.scene.state['id'];self.tools=ToolRegistry()
        self.routes={r.path:r.endpoint for r in self.app.routes if hasattr(r,'endpoint')}

    def test_gpt_and_deepseek_share_tool_feedback_including_recoverable_errors(self):
        from scanbim.agents import AgentRunner
        direct=self.app.state.store.create(self.scene.points.copy(),self.scene.colors.copy(),'Direct V2','source')
        direct.state['agent'].update(status='running',step=0,max_steps=10,bim=True)
        runner=AgentRunner(self.tools)
        run=self.routes['/api/scenes/{sid}/harness/start'](self.sid,StartAgent(max_steps=10))['run_id']
        action=self.routes['/api/scenes/{sid}/harness/action']
        for name,args in [('inspect_scene',{}),('request_view',{'span':3}),
                          ('request_view',{'invalid_camera_argument':True})]:
            try:runner._action(direct,name,args,'V2 parity check')
            except (TypeError,ValueError):pass
            action(self.sid,HarnessAction(run_id=run,tool=name,arguments=args))
            # One feedback update per executed action in either transport, including failures.
            self.assertEqual(direct.state['agent']['workflow_feedback'],self.scene.state['agent']['workflow_feedback'])
        self.assertEqual(direct.state['agent']['workflow_feedback']['actions_since_geometry_change'],3)
        self.assertIn('last_tool_error',direct.state['agent']['workflow_feedback'])

    def test_ifc_capabilities_and_entity_alias_avoid_schema_fallback(self):
        caps=self.tools.call(self.scene,'ifc_capabilities',{'asset':'bridge','schema':'IFC4X3'})
        self.assertTrue(caps['supported'])
        self.assertIn('DECK',caps['part_types'])
        self.assertNotIn('BRIDGE',caps['asset_types'])
        self.tools.call(self.scene,'configure_ifc',{'asset':'IfcBridge','schema':'IFC4X3'})
        model,*_=build_ifc(self.scene.state)
        self.assertEqual(model.schema_identifier,'IFC4X3_ADD2')
        self.assertEqual(len(model.by_type('IfcBridge')),1)

    def test_real_failed_view_alias_now_returns_image_metadata(self):
        view=self.tools.call(self.scene,'request_view',{'span_m':5,'label':'Detailed section'})
        self.assertEqual(view['span_m'],5)
        self.assertTrue((self.scene.folder/view['file']).is_file())

    def test_invalid_view_argument_is_recoverable_and_context_is_structured(self):
        run=self.routes['/api/scenes/{sid}/harness/start'](self.sid,StartAgent(max_steps=4))['run_id']
        action=self.routes['/api/scenes/{sid}/harness/action']
        failed=action(self.sid,HarnessAction(run_id=run,tool='request_view',arguments={'not_a_camera_field':1}))
        self.assertTrue(failed['isError'])
        self.assertIn('tool_help',failed['result']['error'])
        good=action(self.sid,HarnessAction(run_id=run,tool='inspect_scene'))
        context=json.loads(good['content'][1]['text'])['current_scene']
        self.assertIsInstance(context,dict)
        self.assertIn('workflow_feedback',context)
        self.assertFalse(good['isError'])

    def test_loaded_runtime_exposes_staleness_before_starting_another_run(self):
        self.assertFalse(runtime_version.runtime_status()['restart_required'])
        with patch.object(runtime_version,'_source_hash',return_value='edited'):
            self.assertTrue(runtime_version.runtime_status()['restart_required'])
            with self.assertRaisesRegex(ValueError,'Start.bat'):
                self.routes['/api/scenes/{sid}/harness/start'](self.sid,StartAgent())
        self.assertNotEqual(self.scene.state['agent']['status'],'running')

    def test_fit_uses_selected_surface_points_and_keeps_baseline_scope(self):
        self.scene.state['experiments'].append({'id':'fixture','ok':True})
        element=self.tools.call(self.scene,'create_mesh',{'experiment_id':'fixture','vertices':[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
            'faces':[[0,1,2],[0,2,3]],'geometry_role':'surface','semantic':'slab','name':'Measured top'})
        selected=save_selection(self.scene,np.array([0,1,2,3]),False)
        all_points=self.tools.call(self.scene,'inspect_fit',{'element_id':element['id'],'ifc_geometry':True})
        local=self.tools.call(self.scene,'inspect_fit',{'element_id':element['id'],'selection_id':selected,'ifc_geometry':True})
        self.assertGreater(all_points['metrics']['rms_m'],.05)
        self.assertLess(local['metrics']['rms_m'],1e-9)
        self.assertEqual(local['sample_count'],4)
        again=self.tools.call(self.scene,'inspect_fit',{'element_id':element['id'],'baseline_id':local['id'],'ifc_geometry':True})
        self.assertEqual(again['selection_id'],selected)
        self.assertEqual(again['sample_signature'],local['sample_signature'])

    def test_build_part_inherits_its_experiment_point_selection(self):
        selected=save_selection(self.scene,np.array([0,1,2,3]),False)
        vertices=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,.1],[1,0,.1],[1,1,.1],[0,1,.1]]
        faces=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        self.scene.state['experiments'].append({'id':'fixture','ok':True,'data_info':{'selection_id':selected},
            'result':{'vertices':vertices,'faces':faces}})
        result=self.tools.call(self.scene,'build_and_check_part',{'experiment_id':'fixture','semantic':'IfcBeam','name':'Measured beam'})
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['measurement_selection_id'],selected)
        self.assertEqual(result['fit']['sample_count'],4)
        self.assertLess(result['fit']['metrics']['rms_m'],1e-9)
        model,*_=build_ifc(self.scene.state)
        self.assertEqual(len(model.by_type('IfcBeam')),1)
        self.assertEqual(self.scene.state['elements'][0]['evidence']['selection_id'],selected)

    def test_catalog_uses_current_protocol_and_native_contracts(self):
        result=self.routes['/api/harness/catalog']()
        self.assertEqual(result['protocol_revision'],3)
        self.assertIn('bridge',result['parameters']['configure_ifc']['asset']['enum'])
        self.assertIn('ifc_capabilities',result['tools'])

    def test_ifc_scan_comparison_uses_real_geometry_and_matching_camera(self):
        from PIL import Image
        self.scene.state['experiments'].append({'id':'fixture','ok':True})
        element=self.tools.call(self.scene,'create_mesh',{'experiment_id':'fixture','vertices':[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
            'faces':[[0,1,2],[0,2,3]],'geometry_role':'surface','semantic':'slab','name':'Measured top'})
        view=self.tools.call(self.scene,'request_view',{'mode':'comparison','element_ids':[element['id']],
            'position':[.5,.5,4],'target':[.5,.5,0],'span':2,'section':{'origin':[.5,0,0],'normal':[1,0,0],'thickness':1.1}})
        self.assertEqual(view['ifc_comparison']['element_ids'],[element['id']])
        self.assertGreater(view['ifc_comparison']['segments_drawn'],0)
        with Image.open(self.scene.folder/view['file']) as img:
            self.assertEqual(img.size,(1920,640))
            left=np.array(img)[:,:960];right=np.array(img)[:,960:]
            self.assertFalse(np.array_equal(left,right))

    def test_visual_comparison_counts_as_comparison_without_prescribing_next_method(self):
        from scanbim.workflow_feedback import update_feedback
        self.scene.state['agent'].update(max_steps=10,step=2,workflow_feedback={'actions_since_comparison':8})
        feedback=update_feedback(self.scene,'request_view',{'ifc_comparison':{'segments_drawn':12}},
                                 self.scene.state['model_revision'])
        self.assertEqual(feedback['actions_since_comparison'],0)
        self.assertEqual(feedback['remaining_steps'],8)
        self.assertNotIn('section_tracking_guidance',feedback)

