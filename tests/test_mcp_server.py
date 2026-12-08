"""MCP adapter (Codex): tool list from the Studio catalog, harness recorded per run."""
import json

import pytest

from scanbim import external_harness
from scanbim.mcp_server import Server


class FakeStudio:
    def __init__(self):
        self.calls = []

    def call(self, path, body=None, timeout=0):
        self.calls.append((path, body))
        if path == "/api/harness/catalog":
            return {"protocol_revision": 3, "restart_required": False,
                    "tools": {"measure": "Measure.", "request_view": "View."},
                    "parameters": {"measure": {"region": {"type": "object", "required": True}}}}
        if path.endswith("/harness/start"):
            return {"run_id": "r1", "scene_id": "s1", "instructions": "x"}
        if path.endswith("/harness/action"):
            if body["tool"] == "request_view":
                return {"content": [{"type": "text", "text": "view"}, {"type": "image", "data": "AAAA", "mimeType": "image/png"}]}
            return {"ok": True, "tool": body["tool"], "args": body["arguments"]}
        if path.endswith("/harness/end"):
            return {"ended": True}
        raise AssertionError(path)


def test_tool_list_mirrors_catalog_and_calls_go_through_harness_action():
    studio = FakeStudio()
    s = Server(studio, "codex", "test-model")
    names = [t["name"] for t in s.tools()]
    assert names[:3] == ["scanbim_list_scenes", "scanbim_connect", "scanbim_disconnect"]
    assert {"scanbim_measure", "scanbim_request_view"} <= set(names)
    measure = next(t for t in s.tools() if t["name"] == "scanbim_measure")
    assert "required" not in measure["inputSchema"]["properties"]["region"]
    with pytest.raises(RuntimeError, match="scanbim_connect"):
        s.call_tool("scanbim_measure", {}, 1)
    s.call_tool("scanbim_connect", {"scene_id": "s1", "max_steps": 20}, 2)
    start = next(b for p, b in studio.calls if p.endswith("/harness/start"))
    assert start["harness"] == "codex" and start["max_steps"] == 20
    out = s.call_tool("scanbim_measure", {"region": {"min": [0, 0, 0]}, "rationale": "why"}, 3)
    assert out["args"] == {"region": {"min": [0, 0, 0]}}
    with pytest.raises(RuntimeError, match="do not mix"):
        s.call_tool("scanbim_measure", {"region": {}, "arguments": {}}, 4)
    parts = s.content(s.call_tool("scanbim_request_view", {"arguments": {}}, 5))
    assert parts[1] == {"type": "image", "data": "AAAA", "mimeType": "image/png"}
    assert s.disconnect("done")["ended"] and s.connection is None


def test_studio_knows_the_codex_harness():
    assert {"codex"} == set(external_harness.HARNESSES)
    assert external_harness._external({"harness": "codex"}) and not external_harness._external({"harness": "internal"})
