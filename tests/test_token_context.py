"""Run with unittest as well as pytest; no network or real credentials are used."""
import base64
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from PIL import Image

from scanbim import agents, token_context as tc
from scanbim.model import SceneStore
from scanbim.tools import ToolRegistry


class TokenContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.scene = SimpleNamespace(folder=self.folder)

    def test_full_precision_results_and_code_are_retrievable(self):
        values = {"vertices": [[i + .123456789, 2, 3] for i in range(2000)],
                  "result": {"code": "result = 'exact'\n" * 900}, "rms_m": .000123456789}
        encoded = tc.pack_result(self.scene, values)
        self.assertLess(len(encoded), 5500)
        summary = json.loads(encoded)
        self.assertEqual(summary["preview"]["rms_m"], values["rms_m"])
        result_id = summary["result_id"]
        self.assertEqual(json.loads((self.folder / "agent-results" / (result_id + ".json")).read_text()), values)
        page = tc.read_result(self.scene, {"result_id": result_id, "pointer": "/vertices", "offset": 1200, "limit": 2})
        self.assertEqual(page["value"], values["vertices"][1200:1202])
        code = tc.read_result(self.scene, {"result_id": result_id, "pointer": "/result/code", "offset": 100, "limit": 2000})
        self.assertEqual(code["value"], values["result"]["code"][100:2100])
        with self.assertRaises(ValueError):
            tc.read_result(self.scene, {"result_id": "../../settings"})
        with self.assertRaises(ValueError):
            tc.read_result(self.scene, {"result_id": result_id, "pointer": "/does-not-exist"})

    def test_large_pages_keep_original_handle_and_bounded_preview(self):
        large = {str(i): {"code": "q" * 10000} for i in range(300)}
        result_id = json.loads(tc.pack_result(self.scene, large))["result_id"]
        page = tc.read_result(self.scene, {"result_id": result_id, "limit": 100})
        self.assertEqual(page["result_id"], result_id)
        self.assertLess(len(tc.dumps(page)), 5000)
        index = tc.read_result(self.scene, {})
        self.assertIn(result_id, [item["result_id"] for item in index["results"]])

    def test_large_scene_keeps_all_elements_locally_and_reset_removes_archive(self):
        from scanbim.reset import reset_scene
        scene = SceneStore(self.folder / "scene").create(
            np.array([[0., 0., 0.], [1., 1., 1.]]), np.zeros((2, 3), dtype=np.uint8), "probe", "hash")
        scene.state["elements"] = [{"id": str(i), "name": "Component " + str(i), "kind": "mesh",
                                    "vertices": [[0, 0, 0]] * 100, "faces": [[0, 0, 0]] * 100,
                                    "uncertainty": "Messnachweise vorhanden " * 10} for i in range(100)]
        context = json.loads(tc.scene_context(scene, 20))
        result_id = context["result_id"]
        self.assertEqual(context["remaining_steps"], 20)
        self.assertEqual(len(context["current_elements"]), 100)
        self.assertEqual(len(scene.state["elements"]), 100)
        self.assertEqual(len(scene.state["elements"][99]["vertices"]), 100)
        exact = ToolRegistry()._execute(scene, "read_agent_result", {
            "result_id": result_id, "pointer": "/elements/99/name", "limit": 100}, "agent")
        self.assertEqual(exact["value"], "Component 99")
        reset_scene(scene, scene.state["revision"], confirmed=True)
        self.assertFalse((scene.folder / "agent-results").exists())

    def test_small_image_default_and_explicit_high_detail_preserve_source(self):
        path = self.folder / "view.png"
        Image.new("RGB", (960, 640), (100, 120, 140)).save(path)
        original = path.read_bytes()
        view = {"file": path.name, "image_size": [960, 640]}
        low = tc.image_message(self.scene, {**view, "model_image_detail": "low"})
        high = tc.image_message(self.scene, view)
        def size(message):
            return Image.open(io.BytesIO(base64.b64decode(message["content"][1]["image_url"].split(",")[1]))).size
        self.assertEqual(size(low), (512, 341))
        self.assertEqual(size(high), (960, 640))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(low["content"][1]["detail"], "low")


if __name__ == "__main__":
    unittest.main()
