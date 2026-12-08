import base64
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
from scanbim import plugins
from scanbim.app import create_app, StartAgent, HarnessAction


class PluginTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.scene = SimpleNamespace(folder=Path(self.temp.name)/'scene', state={'id':'scene', 'plugins':{}})
        self.scene.folder.mkdir()

    def create(self, code='result = {"count": len(points)}', **kwargs):
        return plugins.create(self.scene,name='Point count',description='Count source points',code=code,**kwargs)

    def test_immutable_versions_and_rollback(self):
        first = self.create()
        second = self.create('result = {"count": 0}', plugin_id=first['id'])
        self.assertNotEqual(first['version'],second['version'])
        self.assertIn('len(points)', plugins.read(self.scene,first['id'],first['version'])['code'])
        plugins.set_enabled(self.scene,first['id'],True,first['version'])
        self.assertEqual(plugins.read(self.scene,first['id'])['version'],first['version'])
        self.assertEqual(len(plugins.list_plugins(self.scene)['plugins'][0]['versions']),2)

    def test_code_is_saved_without_execution(self):
        plugin = self.create('raise RuntimeError("Never execute on host")')
        self.assertIsNone(plugin['syntax_error'])
        self.assertIn('RuntimeError',plugins.read(self.scene,plugin['id'])['code'])

    def test_invalid_code_stays_as_revisable_draft(self):
        plugin = self.create('result = (')
        self.assertTrue(plugin['syntax_error'])
        self.assertEqual(plugins.runtime_manifests(self.scene),[])

    def test_disabled_plugin_never_reaches_executor(self):
        plugin = self.create()
        plugins.set_enabled(self.scene,plugin['id'],False)
        with patch('scanbim.experiments.run_experiment') as execute:
            with self.assertRaisesRegex(ValueError,'disabled'):
                plugins.run(self.scene,plugin['id'])
            execute.assert_not_called()
        self.assertEqual(plugins.runtime_manifests(self.scene),[])

    def test_export_has_cordis_entry_and_no_trial_data(self):
        plugin = self.create()
        with zipfile.ZipFile(io.BytesIO(plugins.export_zip(self.scene,plugin['id']))) as archive:
            self.assertEqual(set(archive.namelist()),{'plugin.json','main.py','index.mjs','package.json'})
            self.assertIn('ctx.effect',archive.read('index.mjs').decode())
            self.assertIn("['scanbim']",archive.read('index.mjs').decode())
            self.assertEqual(json.loads(archive.read('plugin.json'))['version'],plugin['version'])

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):plugins.read(self.scene,'../outside')
        plugin=self.create()
        with self.assertRaises(ValueError):plugins.read(self.scene,plugin['id'],'../../outside')

    def test_import_preserves_version_and_refuses_modified_metadata(self):
        plugin=self.create()
        code=plugins.read(self.scene,plugin['id'])['code']
        imported=plugins.import_plugin(self.scene,plugin,code)
        self.assertEqual(imported['version'],plugin['version'])
        with self.assertRaises(ValueError):plugins.import_plugin(self.scene,{**plugin,'name':'changed'},code)

    def test_candidates_do_not_auto_activate_on_new_scenes(self):
        plugin=self.create()
        other=SimpleNamespace(folder=self.scene.folder.parent/'new-scene',state={'id':'other','plugins':{}})
        other.folder.mkdir()
        self.assertEqual(plugins.read(other,plugin['id'])['quality_status'],'candidate')
        self.assertFalse(plugins.list_plugins(other)['plugins'][0]['enabled'])
        self.assertEqual(plugins.runtime_manifests(other),[])
        with self.assertRaisesRegex(ValueError,'disabled'):plugins.run(other,plugin['id'])

    def test_startup_review_includes_inactive_candidates_without_activating_them(self):
        plugin=self.create()
        plugins.set_enabled(self.scene,plugin['id'],False)
        review=plugins.startup_context(self.scene)
        self.assertEqual(review['catalog']['plugins'][0]['id'],plugin['id'])
        self.assertFalse(review['catalog']['plugins'][0]['enabled'])
        self.assertEqual(plugins.runtime_manifests(self.scene),[])

    def test_tampered_payload_rejected(self):
        plugin=self.create()
        path=self.scene.folder.parent/'.scanbim-plugins'/plugin['id']/'versions'/plugin['version']/'main.py'
        path.write_text('result = 999',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'manifest'):plugins.read(self.scene,plugin['id'])

    def test_plugin_run_preserves_version_at_docker_boundary(self):
        plugin=self.create()
        with patch('scanbim.experiments.run_experiment',return_value={'id':'experiment'}) as execute:
            plugins.run(self.scene,plugin['id'],parameters={'scale':2})
            self.assertEqual(execute.call_args.kwargs['plugin_ref'],{'id':plugin['id'],'version':plugin['version']})

    def test_old_native_tool_cannot_bypass_selected_version(self):
        first = self.create()
        self.create('result = {}', plugin_id=first['id'])
        with patch('scanbim.experiments.run_experiment') as execute:
            with self.assertRaisesRegex(ValueError, 'not active'):
                plugins.run(self.scene, first['id'], first['version'])
            execute.assert_not_called()

    def test_legacy_executor_cannot_bypass_selected_version(self):
        from scanbim.experiments import run_experiment
        first = self.create()
        second = self.create('result = {}', plugin_id=first['id'])
        plugins.set_enabled(self.scene, first['id'], True, first['version'])
        with patch('scanbim.experiments.docker_status') as docker:
            with self.assertRaisesRegex(ValueError, 'not active'):
                run_experiment(self.scene, 'result = {}', plugin_ref={'id':second['id'], 'version':second['version']})
            docker.assert_not_called()


class ExternalHarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app=create_app(Path(self.temp.name))
        scene=self.app.state.store.create(np.array([[0.,0.,0.],[1.,1.,1.]]),np.ones((2,3)), 'test', 'test-source')
        self.sid=scene.state['id']
        # Call registered sync endpoints directly: this environment blocks the
        # Windows socketpair needed even by in-process ASGI TestClient.
        self.routes={route.path:route.endpoint for route in self.app.routes if hasattr(route,'endpoint')}

    def start(self, steps=5):
        return self.routes['/api/scenes/{sid}/harness/start'](self.sid,StartAgent(max_steps=steps))

    def action(self, run_id, tool='inspect_scene', arguments=None):
        return self.routes['/api/scenes/{sid}/harness/action'](self.sid,HarnessAction(run_id=run_id,tool=tool,arguments=arguments or {}))

    def test_exclusive_ownership_and_budget(self):
        run=self.start(1)['run_id']
        with self.assertRaises(ValueError):self.start()
        self.assertIn('content',self.action(run))
        with self.assertRaisesRegex(ValueError,'Step budget'):self.action(run)
        self.assertEqual(self.app.state.store.get(self.sid).state['agent']['status'],'partial')

    def test_run_without_step_budget_runs_tools_until_finish(self):
        # Regression: max_steps=None (agent ends with finish) must not break step checks, feedback or timelapse.
        run=self.routes['/api/scenes/{sid}/harness/start'](self.sid,StartAgent(max_steps=None))['run_id']
        for tool,args in [('inspect_scene',{}),('remember',{'observation':'x'}),('request_view',{'label':'overview'}),('inspect_scene',{})]:
            response=self.action(run,tool,args)
            self.assertFalse(response['isError'],response['result'])
            self.assertNotIn("NoneType",json.dumps(response['result']))
        state=self.app.state.store.get(self.sid).state
        self.assertIsNone(state['agent']['max_steps'])
        self.assertEqual(state['agent']['status'],'running')

    def test_codex_mcp_request_view_delivers_rendered_png(self):
        from PIL import Image
        from scanbim.app import HarnessStart
        from scanbim.mcp_server import Server

        routes, scene_id = self.routes, self.sid

        class LocalStudio:
            def call(self, path, body=None):
                if path.endswith("/harness/start"):
                    return routes["/api/scenes/{sid}/harness/start"](scene_id, HarnessStart(**body))
                return routes["/api/scenes/{sid}/harness/action"](scene_id, HarnessAction(**body))

        server = Server(LocalStudio(), "codex", "gpt-6.2-sol")
        server.call_tool("scanbim_connect", {"scene_id": self.sid}, 1)
        replies = []
        with patch.object(server, "reply", side_effect=lambda _, result: replies.append(result)):
            server._call(2, {"name": "scanbim_request_view", "arguments": {"label": "overview"}})
        self.assertFalse(replies[0]["isError"])
        image, = [part for part in replies[0]["content"] if part["type"] == "image"]
        self.assertEqual(image["mimeType"], "image/png")
        with Image.open(io.BytesIO(base64.b64decode(image["data"], validate=True))) as png:
            self.assertEqual(png.format, "PNG")
            self.assertGreater(png.width, 1)
            png.verify()

    def test_batch_reconnect_preserves_research_run_and_steps(self):
        from scanbim.app import HarnessBatch, HarnessStart, ResearchUsage
        start = self.routes['/api/scenes/{sid}/harness/start']
        phase = self.routes['/api/scenes/{sid}/harness/batch']
        usage = self.routes['/api/scenes/{sid}/research/llm']
        opts = HarnessStart(harness='codex', model='configured-model', batch_id='a'*32)
        run = start(self.sid, opts)['run_id']
        self.action(run)
        phase(self.sid, HarnessBatch(batch_id=opts.batch_id, phase='waiting', retry_at=2000000000))
        with self.assertRaises(ValueError):
            start(self.sid, HarnessStart(harness='codex', batch_id='b'*32))
        phase(self.sid, HarnessBatch(batch_id=opts.batch_id, phase='resuming'))
        self.assertEqual(start(self.sid, opts)['run_id'], run)
        scene = self.app.state.store.get(self.sid)
        self.assertEqual(scene.state['agent']['step'], 1)
        self.assertTrue(self.action(run, 'finish', {'status':'partial', 'summary':'Finished'})['ended'])
        self.assertEqual(phase(self.sid, HarnessBatch(batch_id=opts.batch_id))['completion'], 'partial')
        self.assertTrue(usage(self.sid, ResearchUsage(run_id=run, provider='codex',
            model='configured-model', model_source='configuration', usage={'inputTokens':100}))['recorded'])
        phase(self.sid, HarnessBatch(batch_id=opts.batch_id, phase='report',
                                    report={'attempt':1, 'model':'configured-model', 'model_source':'configuration'}))
        self.assertEqual(phase(self.sid, HarnessBatch(batch_id=opts.batch_id, phase='end'))['status'], 'partial')
        from scanbim.science.bundle import load_scene_runs
        bundle, = load_scene_runs(scene.folder)
        self.assertEqual(bundle.run_info['harness_attempts'][0]['model'], 'configured-model')
        self.assertFalse(usage(self.sid, ResearchUsage(run_id=run, usage={'inputTokens':100}))['recorded'])

    def test_stale_owner_and_stop(self):
        run=self.start()['run_id']
        with self.assertRaises(ValueError):self.action('stale')
        response=self.routes['/api/scenes/{sid}/agent/{command}'](self.sid,'stop')
        self.assertEqual(response['status'],'stopped')
        with self.assertRaises(ValueError):self.action(run)
        self.assertIn('run_id',self.start())

    def test_disconnect_after_stop_and_repeated_disconnect(self):
        from scanbim.app import HarnessEnd
        run = self.start()['run_id']
        self.routes['/api/scenes/{sid}/agent/{command}'](self.sid, 'stop')
        end = self.routes['/api/scenes/{sid}/harness/end']
        self.assertTrue(end(self.sid, HarnessEnd(run_id=run))['ended'])
        self.assertTrue(end(self.sid, HarnessEnd(run_id=run))['ended'])
        self.start()
        with self.assertRaisesRegex(ValueError, 'no longer current'):
            end(self.sid, HarnessEnd(run_id=run))

    def test_external_start_exposes_discoverable_plugins_before_loading(self):
        scene=self.app.state.store.get(self.sid)
        plugin=plugins.create(scene,name='Wall fitter',description='For planar walls only',code='result = {}')
        plugins.set_enabled(scene,plugin['id'],False)
        started=self.start()
        self.assertEqual(started['plugins'],[])
        self.assertEqual(started['plugin_review']['catalog']['plugins'][0]['id'],plugin['id'])

    def test_plugin_creation_and_download_through_same_tool_boundary(self):
        run=self.start()['run_id']
        response=self.action(run,'create_plugin',{'name':'Bounds','description':'Bounds of source points','code':'result = {"min": points.min(axis=0).tolist()}'})
        plugin=json.loads(response['content'][0]['text'])
        download=self.routes['/api/scenes/{sid}/plugins/{plugin_id}/{version}/download'](self.sid,plugin['id'],plugin['version'])
        self.assertEqual(download.status_code,200)
        self.assertTrue(download.body.startswith(b'PK'))
        self.assertEqual(len(response['pluginManifests']),1)

    def test_plugin_to_semantic_ifc_workflow_preserves_provenance(self):
        """Real tool dispatch, persistence, IFC geometry and fit; Docker output simulated."""
        import ifcopenshell
        from scanbim import experiments
        from scanbim.model import SceneStore
        scene = self.app.state.store.get(self.sid)
        vertices = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]]
        faces = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        commands = []
        class Process:
            def __init__(self, command, **kwargs):
                commands.append(command)
                self.stdout = io.BytesIO(json.dumps({'ok':True, 'result':{'vertices':vertices, 'faces':faces}}).encode())
                self.stderr = io.BytesIO()
            def poll(self): return 0
        run = self.start(12)['run_id']
        self.action(run, 'request_view')
        self.action(run, 'update_reconstruction_plan', {'items':[{'id':'part','label':'Measured beam','status':'measuring'}]})
        created = self.action(run, 'create_plugin', {'name':'Measured geometry', 'kind':'geometry',
            'description':'Fit measured local bounds; validate against source points.',
            'code':'result = {"vertices": parameters["vertices"], "faces": parameters["faces"]}'})['result']
        with patch.object(experiments, 'docker_status', return_value={'available':True,'image_id':'fixture-image'}), \
             patch.object(experiments.subprocess, 'Popen', Process), \
             patch.object(experiments.subprocess, 'run'):
            executed = self.action(run, 'run_plugin', {'plugin_id':created['id'], 'parameters':{'vertices':vertices, 'faces':faces}})['result']
        experiment = scene.state['experiments'][-1]
        self.assertTrue(experiment['ok'], executed)
        receipt=scene.state['agent']['workflow_feedback']['last_execution']
        self.assertEqual(receipt['id'],experiment['id'])
        self.assertTrue(receipt['ok'])
        self.assertEqual(receipt['plugin'],{'id':created['id'],'version':created['version']})
        self.assertEqual(executed['result']['vertices'],vertices)
        self.assertEqual(scene.state['elements'],[])  # Execution has returned, geometry is not yet adopted.
        self.assertIn('--network', commands[0])
        built = self.action(run, 'build_and_check_part', {'name':'Measured beam','semantic':'beam','experiment_id':experiment['id']})['result']
        self.assertTrue(built['ok'], built)
        self.assertTrue(built['fit']['ifc_geometry'])
        self.assertLess(built['fit']['metrics']['rms_m'], 1e-8)
        element_id = scene.state['elements'][0]['id']
        revised = self.action(run, 'build_and_check_part', {'name':'Measured beam','semantic':'beam',
            'experiment_id':experiment['id'], 'element_id':element_id})['result']
        self.assertTrue(revised['ok'], revised)
        self.assertEqual(len(scene.state['elements']), 1)
        finished = self.action(run, 'finish', {'status':'partial','summary':'Measured beam reconstructed; remaining scan still open.'})
        self.assertTrue(finished['ended'])
        model = ifcopenshell.open(str(scene.folder/'reconstruction.ifc'))
        self.assertEqual(len(model.by_type('IfcBeam')), 1)
        restored = SceneStore(scene.folder.parent).get(self.sid)
        self.assertEqual(restored.state['elements'][0]['evidence']['plugin'], {'id':created['id'],'version':created['version']})
        self.assertEqual(restored.state['agent']['status'], 'partial')


if __name__=='__main__':unittest.main()
