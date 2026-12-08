"""Scientific run tracking: IDs, events, references, snapshots, usage, ablations, budgets."""
import gzip
import json

import pytest

from scanbim.agents import AgentRunner
from scanbim.cloud import demo_room
from scanbim.engineering_guidance import ENGINEERING_GUIDANCE
from scanbim.model import SceneStore
from scanbim.research import hooks
from scanbim.research.config import normalize_config, PRESETS
from scanbim.research.tracker import arm, tracker_for
from scanbim.research.usage import normalize_dsh, price
from scanbim.tools import ToolRegistry


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANBIM_RESEARCH_DIR", str(tmp_path / "research"))
    store = SceneStore(tmp_path / "data")
    points, colors = demo_room()
    scene = store.create(points, colors, "room", "hash-room")
    return store, scene, AgentRunner(ToolRegistry()), tmp_path


def start(scene, runner, config=None, base="BASE\n" + ENGINEERING_GUIDANCE, max_steps=30):
    if config is not None:
        arm(scene, config)
    instructions, steps, run_id = hooks.begin_run(scene, harness="test", max_steps=max_steps, base_instructions=base,
                                                  provider="openai", model="test-model")
    scene.state["agent"].update(status="running", step=0, max_steps=steps)
    return instructions, steps, run_id


def test_run_ids_manifest_events_and_snapshots(lab):
    store, scene, runner, tmp = lab
    instructions, steps, run_id = start(scene, runner, {"experiment_id": "exp1", "repetition": 2})
    tracker = tracker_for(scene)
    assert tracker.folder.name == run_id and len(run_id) == 32
    manifest = json.loads((tracker.folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["experiment_id"] == "exp1" and manifest["repetition"] == 2
    assert manifest["configuration"] == "A0_full_agent" and manifest["configuration_id"].startswith("A0_full_agent-")
    assert manifest["input"]["source_hash"] == "hash-room"
    assert manifest["prompts"]["engineering_guidance_included"] is True
    assert (tracker.folder / "system_prompt.txt").read_text(encoding="utf-8") == instructions

    planes = runner._action(scene, "detect_planes", {"seed": 17}, "measure planes")["planes"]
    wall = next(p for p in planes if p["kind"] == "wall")
    element = runner._action(scene, "model_plane", {"plane_id": wall["id"]}, "build wall")
    runner._action(scene, "record_decision", {"decision": "wall", "reason": "plane", "evidence": [wall["id"]],
                                              "confidence": .7}, "decide")
    hooks.llm(scene, normalize_dsh({"provider": "openai", "model": "test-model", "latency_ms": 12.5,
                                    "usage": {"inputTokens": 60, "outputTokens": 20, "cacheReadTokens": 40}}))
    hooks.end_run(scene, agent_status="partial", summary="done")

    events = rows(tracker.folder / "events.jsonl")
    for key in ("event_id", "parent_event_id", "run_id", "timestamp", "seq", "actor", "phase", "action_type",
                "tool", "inputs", "outputs", "duration_ms", "status"):
        assert all(key in e for e in events)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    decisions = [e for e in events if e["tool"] == "agent_action"]
    assert [d["operation"] for d in decisions] == ["detect_planes", "model_plane", "record_decision"]
    built = next(e for e in events if e["tool"] == "model_plane")
    parent = next(e for e in events if e["event_id"] == built["parent_event_id"])
    assert parent["tool"] == "agent_action" and parent["operation"] == "model_plane"
    assert built["component_changes"]["added"] == [element["id"]] and built["action_type"] == "reconstruction"
    assert built["global_ids"][0] and built["component_ids"] == [element["id"]]
    decision = next(e for e in events if e["tool"] == "record_decision")
    assert decision["decision"]["kind"] == "decision" and decision["decision"]["confidence"] == .7
    llm = rows(tracker.folder / "llm_requests.jsonl")[0]
    assert (llm["input_tokens"], llm["cached_input_tokens"], llm["output_tokens"]) == (60, 40, 20)
    assert llm["cost"] is None and llm["reasoning_tokens"] is None  # unavailable, never 0
    snaps = rows(tracker.folder / "snapshots.jsonl")
    # default policy: compressed element state per transaction, full IFC + component records for the final model
    assert snaps[0]["ifc_file"] is None and snaps[0]["state_file"]
    state = json.loads(gzip.decompress((tracker.folder / "snapshots" / snaps[0]["state_file"]).read_bytes()))
    assert state["elements"][0]["id"] == element["id"]
    final = snaps[-1]
    assert final["final"] is True and (tracker.folder / "snapshots" / final["ifc_file"]).is_file()
    components = json.loads((tracker.folder / "snapshots" / final["components_file"]).read_text(encoding="utf-8"))
    assert components[0]["component_id"] == element["id"] and components[0]["ifc_class"] and components[0]["global_id"]
    run = json.loads((tracker.folder / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "ended" and run["termination"]["reason"] == "incomplete"
    assert run["totals"]["cost"] is None and run["totals"]["input_tokens"] == 60
    assert tracker_for(scene) is None


def test_ablation_presets_refuse_only_their_capabilities(lab):
    store, scene, runner, tmp = lab
    instructions, _, _ = start(scene, runner, {"configuration": "A2_fixed_tool_agent"})
    assert "EXPERIMENT CONDITIONS" in instructions and "run_experiment" in instructions
    refused = runner._action(scene, "run_experiment", {"name": "x", "code": "result=1"}, "try code")
    assert refused["ok"] is False and refused["unavailable_by_configuration"] is True
    assert runner._action(scene, "inspect_scene", {}, "allowed")["id"] == scene.state["id"]
    hooks.end_run(scene, agent_status="partial")

    instructions, _, _ = start(scene, runner, {"configuration": "A5_no_engineering_guidance"})
    assert ENGINEERING_GUIDANCE not in instructions
    hooks.end_run(scene, agent_status="partial")

    start(scene, runner, {"configuration": "A3_no_fit_feedback"})
    assert runner._action(scene, "validate", {}, "fit")["unavailable_by_configuration"]
    hooks.end_run(scene, agent_status="partial")

    start(scene, runner, {"configuration": "A6_no_visual_reconstruction_feedback"})
    result = runner._action(scene, "request_view", {"mode": "comparison"}, "compare")
    assert result["unavailable_by_configuration"]
    hooks.end_run(scene, agent_status="partial")


def test_all_presets_normalize_and_ids_are_stable():
    ids = {name: normalize_config({"configuration": name})["configuration_id"] for name in PRESETS}
    assert len(set(ids.values())) == len(PRESETS)
    assert normalize_config({"configuration": "A1"})["configuration_id"] == ids["A1_numerical_agent"]
    assert normalize_config({"configuration": "A1", "repetition": 3})["configuration_id"] == ids["A1_numerical_agent"]
    with pytest.raises(ValueError):
        normalize_config({"memory_mode": "warm"})  # warm start needs a repository snapshot


def test_cold_start_repository_is_isolated_and_budget_stops(lab):
    store, scene, runner, tmp = lab
    start(scene, runner, {"configuration": "A4_cold_start", "budget": {"max_consecutive_tool_errors": 1}})
    tracker = tracker_for(scene)
    assert scene.tool_repository == tracker.folder / "tool-repository"
    with pytest.raises(ValueError):
        runner._action(scene, "delete_element", {"element_id": "missing"}, "fail")
    assert hooks.budget_reason(scene) == "tool_failures"
    with pytest.raises(InterruptedError):
        runner._action(scene, "inspect_scene", {}, "next")
    hooks.end_run(scene, agent_status="stopped", reason=runner.termination.pop(scene.state["id"]))
    assert json.loads((tracker.folder / "run.json").read_text())["termination"]["reason"] == "tool_failures"
    assert scene.tool_repository is None


def test_usage_normalisation_and_pricing():
    dsh = normalize_dsh({"provider": "gwdg-saia", "model": "qwen", "usage": {"inputTokens": 900, "outputTokens": 50,
                                                                            "cacheReadTokens": 100}})
    assert (dsh["input_tokens"], dsh["cached_input_tokens"], dsh["reasoning_tokens"]) == (900, 100, None)
    cost, complete = price({"gwdg-saia/qwen": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}, dsh)
    assert complete and cost == pytest.approx((900 + 100) * 1e-6 + 50 * 2e-6)
    assert price({}, dsh) == (None, False)
    missing = normalize_dsh({"provider": "p", "model": "m"})
    assert missing["status"] == "usage_unavailable" and missing["input_tokens"] is None
