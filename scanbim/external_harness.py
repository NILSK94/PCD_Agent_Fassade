"""Exclusive, bounded scene ownership for an external agent harness (OpenAI Codex via MCP)."""
import uuid
import json
import time
from . import plugins, token_context as tc
from .harness_contract import INSTRUCTIONS, image_blocks
from .runtime_version import require_current_runtime
from .research import hooks as research


# External harnesses that may own a scene. All use the same tool contract (catalog + /harness/action).
# Further adapters (e.g. another MCP client) are added here, in mcp_server.py (--harness) and codex_headless.py.
HARNESSES = {"codex": "OpenAI Codex"}


def _external(agent):
    return agent.get("harness") in HARNESSES


def begin(scene, max_steps=None, session=None, harness="codex"):
    require_current_runtime()
    session = session or {}
    if harness not in HARNESSES:
        raise ValueError(f"Unknown harness {harness!r}; one of {sorted(HARNESSES)}.")
    if max_steps is not None and (not isinstance(max_steps, int) or not 1 <= max_steps <= 180):
        raise ValueError("Step budget: 1 to 180, or none (the agent ends the run with finish).")
    with scene.lock:
        agent = scene.state["agent"]
        if agent["status"] in ("running", "paused"):
            raise ValueError("An agent is already working on this scene.")
        scene.stop.clear(); scene.pause.clear()
        scene.state["completion"] = None
        run_id = uuid.uuid4().hex
        instructions, max_steps, _ = research.begin_run(
            scene, harness=harness, max_steps=max_steps, base_instructions=INSTRUCTIONS, run_id=run_id,
            provider=session.get("provider"), model=session.get("model"),
            model_parameters={k: session.get(k) for k in ("session_id", "context_window", "reasoning", "model_source") if session.get(k) is not None})
        scene.state["agent"] = {"status": "running", "mode": "mcp", "harness": harness,
                                "external_run_id": run_id, "research_run_id": run_id, "step": 0, "max_steps": max_steps,
                                "message": f"{HARNESSES[harness]} connected to ScanBIM."}
        scene.event("agent_start", {"harness": harness, "max_steps": max_steps}, {"started": True}, actor="system")
        return _connection(scene, run_id, instructions, max_steps)


def _connection(scene, run_id, instructions, max_steps):
    remaining = None if max_steps is None else max(0, max_steps - scene.state["agent"]["step"])
    return {"run_id": run_id, "scene_id": scene.state["id"], "instructions": instructions,
            "context": json.loads(tc.scene_context(scene, remaining)), "plugins": plugins.runtime_manifests(scene),
            "plugin_review":plugins.startup_context(scene)}


def _check(scene, run_id):
    agent = scene.state["agent"]
    if not _external(agent) or agent.get("external_run_id") != run_id:
        raise ValueError("The external run is no longer current. Reconnect.")
    if scene.stop.is_set() or agent["status"] not in ("running", "paused"):
        raise ValueError("External run ended. Reconnect.")


def end(scene, run_id, tools, summary="External session ended.", reason=None):
    with scene.lock:
        # Ending is also allowed after Studio Stop and is idempotent. A stale
        # connection must never end a newer owner's run.
        agent = scene.state["agent"]
        if not _external(agent) or agent.get("external_run_id") != run_id:
            raise ValueError("The external run is no longer current. Reconnect.")
        if agent["status"] not in ("running", "paused"):
            return {"ended": True}
        if scene.state["elements"] and not scene.state.get("completion"):
            tools.call(scene, "finish", {"status": "partial", "summary": summary}, actor="agent")
        completion = scene.state.get("completion") or {}
        scene.state["agent"].update(status="completed" if completion.get("status") == "complete" else "partial", message=summary)
        scene.event("agent_end", {}, {"summary": summary, "harness": agent.get("harness")}, actor="system")
        research.end_run(scene, agent_status=scene.state["agent"]["status"], reason=reason, summary=summary)
    return {"ended": True}


def execute(scene, run_id, name, arguments, rationale, runner, correlation=None):
    require_current_runtime()
    with scene.lock:
        _check(scene, run_id)
        if scene.pause.is_set():
            raise ValueError("ScanBIM run is paused. Resume it in the Studio interface.")
        limit = scene.state["agent"].get("max_steps")
        exhausted = limit is not None and scene.state["agent"]["step"] >= limit
    if exhausted:
        end(scene, run_id, runner.registry, "Step budget reached; open intermediate state.", reason="step_budget")
        raise ValueError("Step budget reached.")
    budget = research.budget_reason(scene)
    if budget:
        end(scene, run_id, runner.registry, f"Experiment budget exhausted ({budget}); open intermediate state.", reason=budget)
        raise ValueError(f"Experiment budget exhausted ({budget}).")
    research.annotate_next_action(scene, correlation)
    try:
        with scene.lock:
            _check(scene,run_id)
            if scene.pause.is_set():raise ValueError("ScanBIM run is paused.")
            try:
                result = runner._action(scene, name, arguments, rationale)
            except (ValueError,TypeError,KeyError) as error:
                result={'ok':False,'error':str(error),'tool':name,
                        'recovery':'Read tool_help for accepted arguments; for IFC schema/enums use ifc_capabilities. Input errors do not imply unsupported geometry.'}
    except InterruptedError as error:
        raise ValueError(str(error)) from None
    content = [{"type": "text", "text": tc.pack_result(scene, result, label=name)},
               {"type": "text", "text": tc.dumps({"current_scene": json.loads(tc.scene_context(
                   scene, None if scene.state["agent"].get("max_steps") is None
                   else scene.state["agent"]["max_steps"] - scene.state["agent"]["step"]))})}]
    tc.remember_result(scene, name, arguments, result, content[0]["text"])
    if name == "request_view" and isinstance(result, dict) and "file" in result:
        content.extend(image_blocks(scene, result))
    if name == "finish" and result.get("finished"):
        with scene.lock:
            end(scene, run_id, runner.registry, result.get("summary", "Reconstruction finished."))
    return {"result":json.loads(content[0]["text"]),"content": content, "pluginManifests": plugins.runtime_manifests(scene),
            "ended": bool(name == "finish" and result.get("finished")),
            "isError": bool(isinstance(result, dict) and (result.get("ok") is False or result.get("error")))}
