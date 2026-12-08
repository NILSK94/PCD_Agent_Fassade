"""Evaluation monitor: separate, read-only, incremental checkpoint evaluation and timelines."""
import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from scanbim.agents import AgentRunner
from scanbim.evaluation import synthetic
from scanbim.model import SceneStore
from scanbim.monitor.server import create_app
from scanbim.monitor.service import Monitor
from scanbim.research import hooks
from scanbim.research.usage import normalize_dsh
from scanbim.tools import ToolRegistry


def _box(name, low, high, ifc_class, element_id=None):
    args = {"name": name, "semantic": "fahrbahnplatte", "origin": [low[0], 0, 0], "axis": [1, 0, 0], "length_m": high[0] - low[0],
            "up": [0, 0, 1], "profile": {"outer": [[low[1], low[2]], [high[1], low[2]], [high[1], high[2]], [low[1], high[2]]]},
            "ifc": {"class": ifc_class}}
    return {**args, "element_id": element_id} if element_id else args


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("monitor")
    mp = pytest.MonkeyPatch()
    mp.setenv("SCANBIM_RESEARCH_DIR", str(tmp / "data" / "research"))
    points, colors = synthetic.bridge_scan(spacing=0.12, terrain=False)
    store = SceneStore(tmp / "data")
    scene = store.create(points, colors, "mini_bridge", hashlib.sha256(points.tobytes()).hexdigest())
    runner = AgentRunner(ToolRegistry())
    _, steps, run_id = hooks.begin_run(scene, harness="test", max_steps=30, base_instructions="x")
    scene.state["agent"] = {"status": "running", "step": 0, "max_steps": steps, "research_run_id": run_id, "message": ""}
    scene.event("agent_start", {"harness": "test", "research_run_id": run_id}, {"started": True}, actor="system")
    act = lambda t, a: runner._action(scene, t, a, f"do {t}")  # noqa: E731
    act("request_view", {"label": "overview"})
    hooks.llm(scene, normalize_dsh({"provider": "p", "model": "m", "usage": {"inputTokens": 1000, "outputTokens": 200, "cacheReadTokens": 50}}))
    sel = act("crop_points", {"region": {"min": [-1, -0.1, 5.9], "max": [31, 8.1, 6.4]}})["selection_id"]
    first = act("build_profile_part", {**_box("Deck", [-0.5, 0, 5.85], [30.5, 8, 6.15], "IfcSlab"), "selection_id": sel})
    hooks.llm(scene, normalize_dsh({"provider": "p", "model": "m", "usage": {"inputTokens": 1500, "outputTokens": 300}}))
    act("build_profile_part", {**_box("Deck", [-0.5, 0, 6.0], [30.5, 8, 6.3], "IfcSlab", first["element_id"]), "selection_id": sel})
    scene.event("agent_end", {}, {"status": "partial"}, actor="system")
    hooks.end_run(scene, agent_status="partial")
    monitor = Monitor(tmp / "data", cache_root=tmp / "cache")
    monitor.scan()
    yield monitor, run_id, scene, tmp
    mp.undo()


def test_monitor_evaluates_all_checkpoints_and_builds_timeline(lab):
    monitor, run_id, scene, tmp = lab
    journal = (scene.folder / "events.jsonl").read_bytes()
    while (job := monitor.next_job()) is not None:
        monitor.evaluate_job(*job)
    tl = monitor.timeline(run_id)
    done = [c for c in tl["checkpoints"] if c["status"] == "done" and c["components"]]
    assert len(done) == 2 and all(c["c2m_rmse_m"] is not None and c["within_50mm"] is not None for c in done)
    assert done[1]["m2c_rmse_m"] < done[0]["m2c_rmse_m"]  # the revision moved the deck onto the scan
    assert "gt" not in done[-1] and "labels" not in done[-1]                    # no ground truth in the monitor
    ops = {e["op"]: e for e in tl["events"]}
    assert {"request_view", "crop_points", "build_profile_part"} <= set(ops)
    assert all(e["op"] not in ("export_ifc", "inspect_fit") for e in tl["events"])  # nested framework calls hidden
    builds = [e for e in tl["events"] if e["op"] == "build_profile_part"]
    assert builds[0]["changes"]["added"] and builds[1]["changes"]["modified"]  # nested create/modify attributed to the build
    assert [c["count"] for c in tl["components"]][-1] == 1
    tokens = tl["tokens"]
    assert tokens["available"] and [p["total"] for p in tokens["points"]] == [1250, 3050]
    assert (scene.folder / "events.jsonl").read_bytes() == journal  # read-only with respect to runs
    assert not any((scene.folder).glob("live_r*.json"))


def test_monitor_http_api_is_local_and_read_only(lab):
    monitor, run_id, _, _ = lab
    client = TestClient(create_app(monitor), base_url="http://127.0.0.1")
    datasets = client.get("/api/datasets").json()
    assert datasets[0]["dataset"] == "mini_bridge" and datasets[0]["runs"][0]["run_id"] == run_id
    assert client.get(f"/api/runs/{run_id}").json()["run"]["run_id"] == run_id
    ds = client.get("/api/dataset/mini_bridge").json()
    assert ds["runs"][0]["tokens"]["available"] is True
    assert client.post("/api/status").status_code == 405
    assert client.get("/api/runs/missing").status_code == 404
    assert "Evaluation Monitor" in client.get("/").text
    view = monitor.timeline(run_id)["views"][0]["file"]
    assert client.get(f"/api/runs/{run_id}/views/{view}").status_code == 200
    assert client.get(f"/api/runs/{run_id}/views/..%2Fstate.json").status_code == 404
    assert TestClient(create_app(monitor), base_url="http://example.org").get("/api/status").status_code == 403


def test_monitor_analyses_token_flow_efficiency_landscape_and_decisions(lab):
    monitor, run_id, _, _ = lab
    while (job := monitor.next_job()) is not None:
        monitor.evaluate_job(*job)
    a = monitor.analysis(run_id)
    flow = a["token_flow"]
    assert flow["available"]
    # every token is attributed exactly once: phase -> operation flows sum to the recorded total (1250 + 1800)
    assert sum(f["value"] for f in flow["flows"] if f["source"].startswith("act:")) == 3050
    assert sum(f["value"] for f in flow["flows"] if f["source"].startswith("type:")) == 3050
    assert flow["by_lane"]["measurement"] == 1250 and flow["by_lane"]["reconstruction"] == 1800  # crop_points, build
    assert flow["by_activity"] == {"framework": 3050}                                                 # both are framework algorithms
    assert flow["by_activity"] == {"framework": 3050}                                                 # both are framework algorithms
    eff = a["efficiency"]
    assert eff["unit"] == "tok" and [v for _, v in eff["per_call"]] == [1250, 1800]
    qvt = a["quality_vs_tokens"]
    assert qvt["available"] and qvt["points"][-1]["tokens"] == 3050 and qvt["points"][-1]["c2m_rmse_m"] is not None
    tree = a["decision_tree"]
    actions = [n for g in tree["children"] for n in g.get("children", []) for n in ([n] + n.get("children", [])) if n.get("kind") == "action"]
    assert {"request_view", "crop_points", "build_profile_part"} <= {n["op"] for n in actions}
    assert all(n.get("rationale") for n in actions)
    ov = monitor.overview()
    assert ov["runs"][0]["tokens"] == 3050 and ov["runs"][0]["tokens_per_component"] == 3050
    assert ov["decision_flow"]["count"] == 1 and ov["decision_flow"]["children"][0]["lane"] == "observation"


def test_monitor_knowledge_base_checkpoints_and_api(lab):
    monitor, run_id, _, tmp = lab
    while (job := monitor.next_job()) is not None:
        monitor.evaluate_job(*job)
    kb = monitor.knowledge()
    rec = kb["records"][0]
    assert rec["run_id"] == run_id and rec["k"] == 1
    assert rec["tokens_total"] == 3050 and rec["prov_model"] == "p/m" and rec["prov_model_source"].startswith("per LLM request")
    assert rec["cost"] is None and "not available" in rec["cost_source"]          # never guessed without a price table
    assert rec["vision_calls"] == 1 and rec["framework_calls"] == 3 and rec["q_within_50mm"] is not None
    ids = {n["id"] for n in kb["graph"]["nodes"]}
    # only operations that were actually used appear, mapped root -> capability -> method -> framework op -> evidence
    assert {"kb", "cap:perception", "m:visualisation", "op:request_view", "e:request_view:1", "op:build_profile_part"} <= ids
    assert "op:detect_planes" not in ids
    assert all(n["parent"] in ids for n in kb["graph"]["nodes"] if n["parent"])
    assert kb["summary"] and all(p["k"] == 1 for p in kb["pareto"]["points"])
    index = monitor.write_knowledge()
    assert len(index["checkpoints"]) == 1
    first = index["checkpoints"][0]
    doc = json.loads((monitor.knowledge_dir / "checkpoints" / first["file"]).read_text(encoding="utf-8"))
    assert doc["schema"].startswith("scanbim-knowledge-checkpoint") and doc["provenance"]["model"] == "p/m"
    assert monitor.write_knowledge()["checkpoints"] == index["checkpoints"]       # idempotent: unchanged state, no new revision
    for name in ("runs.csv", "nodes.csv", "relations.csv", "tool_events.csv", "summary.md"):
        assert (monitor.knowledge_dir / name).is_file()
    client = TestClient(create_app(monitor), base_url="http://127.0.0.1")
    body = client.get("/api/knowledge").json()
    assert body["records"][0]["run_id"] == run_id and body["checkpoint_files"][0]["file"] == first["file"]
    assert client.get(f"/api/knowledge/checkpoints/{first['file']}").status_code == 200
    assert client.get("/api/knowledge/checkpoints/..%2Fx.json").status_code == 404
    assert client.get("/api/knowledge/source", params={"tool": "unknown"}).status_code == 404


def test_knowledge_fallback_classification_is_rule_based():
    from scanbim.monitor.knowledge import fallback_family
    mesh = "import numpy as np\nV=[]\nF=[[0,1,2]]\nresult={'vertices':V,'faces':F}"
    profile = "P=np.asarray(points)\nu=np.array([1,0,0])\nfor st in np.arange(0,10,1):\n    m=abs((P@u)-st)<.5\n    z=np.quantile(P[m,2],.5)"
    assert fallback_family(mesh)[0] == "ifc_geometry_generation"
    assert fallback_family(profile)[0] == "cross_section_analysis"
    assert fallback_family("result={'a':1}")[0] == "test_program"
    assert fallback_family(None) == ("unclassified", "source code not available")


def test_monitor_results_api(lab):
    monitor, run_id, scene, tmp = lab
    client = TestClient(create_app(monitor), base_url="http://127.0.0.1")
    resp = client.get("/api/results")
    assert resp.status_code == 200, resp.text[:500]
    body = resp.json()
    assert body["runs"] == [] and body["geometry"]["available"] is False   # interactive run: not part of a study
    assert "RQ1" not in [b["section"] for b in body["text"]]
    summary = client.get("/api/datasets").json()[0]["runs"][0]
    assert summary["role"] == "exploratory" and summary["model_label"]
    assert client.get("/api/results/export.csv", params={"table": "measurement"}).status_code == 200
    assert client.get("/api/results/export.csv", params={"table": "nope"}).status_code == 404
