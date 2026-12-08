"""Single integration surface between the reconstruction runtime and research tracking.

Tracking failures are logged (``research/tracking-errors.log``, counted in run.json)
but never break a reconstruction. Configuration refusals are the only hooks that
change what the agent receives, and only under a non-default configuration.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import time
import traceback

from . import ablation, context
from .tracker import effective_config, research_root, start_run, tracker_for


def _log(scene, where):
    try:
        root = research_root(scene)
        root.mkdir(parents=True, exist_ok=True)
        with (root / "tracking-errors.log").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} scene={scene.state.get('id')} {where}\n"
                    f"{traceback.format_exc()}\n")
        tracker = tracker_for(scene)
        if tracker:
            tracker.totals["tracking_errors"] = tracker.totals.get("tracking_errors", 0) + 1
    except Exception:
        pass


def begin_run(scene, *, harness, max_steps, base_instructions=None, run_id=None, provider=None, model=None,
              model_parameters=None):
    """Start tracking. Returns (instructions under the configuration, effective max_steps, run_id)."""
    try:
        config = effective_config(scene)
        if config["budget"].get("max_steps"):
            max_steps = int(config["budget"]["max_steps"])
        instructions = ablation.instructions(config, base_instructions) if base_instructions is not None else None
        tracker = start_run(scene, run_id=run_id, harness=harness, max_steps=max_steps, provider=provider,
                            model=model or config["model"].get("model"),
                            model_parameters=model_parameters or config["model"].get("parameters"),
                            instructions=instructions, config=config)
        return instructions, max_steps, tracker.run_id
    except Exception:
        _log(scene, "begin_run")
        return base_instructions, max_steps, run_id


def scene_event(scene, event):
    tracker = tracker_for(scene)
    if tracker:
        try:
            tracker.on_scene_event(scene, event)
        except Exception:
            _log(scene, "scene_event " + str(event.get("tool")))


@contextlib.contextmanager
def action(scene, tool, actor, llm_request_id=None):
    with context.action(tool, actor, llm_request_id) as frame:
        yield frame
        if frame.depth == 0:
            tracker = tracker_for(scene)
            if tracker:
                try:
                    tracker.end_transaction(scene, frame)
                except Exception:
                    _log(scene, "end_transaction")


def gate(scene, registry, name, args, actor):
    """Refusal result for unavailable capabilities; None when the call may proceed."""
    if actor != "agent":
        return None
    frame = context.current()
    if frame is not None and frame.depth > 1:
        return None  # nested framework call
    reason = ablation.refusal(scene, name, args or {})
    if reason:
        return {"ok": False, "error": reason, "unavailable_by_configuration": True}
    try:
        ablation.prepare(scene, registry, name, args, actor)
    except (ValueError, RuntimeError):
        pass  # the agent's own call will report the actual problem
    return None


def filter_result(scene, name, result):
    return ablation.filter_result(scene, name, result)


def images_allowed(scene):
    return ablation.images_allowed(scene)


def scene_context(scene, context_value):
    return ablation.scene_context_filter(scene, context_value)


def llm(scene, record):
    tracker = tracker_for(scene)
    if tracker:
        try:
            return tracker.llm_request(record)
        except Exception:
            _log(scene, "llm")
    return None


def image_submitted(scene, view, tool, submitted=True, transport_size=None, detail=None):
    """Archive a model-facing (or withheld) image with its view metadata."""
    tracker = tracker_for(scene)
    if not tracker or not isinstance(view, dict) or not view.get("file"):
        return
    try:
        source = scene.folder / view["file"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None
        folder = tracker.folder / "visualisations"
        folder.mkdir(exist_ok=True)
        if digest and not (folder / f"{digest}.png").exists():
            shutil.copy2(source, folder / f"{digest}.png")
        frame = context.current()
        row = {"run_id": tracker.run_id, "time": time.time(), "tool": tool, "file": view.get("file"),
               "image_sha256": digest, "archived_file": f"visualisations/{digest}.png" if digest else None,
               "submitted_to_model": bool(submitted), "transport_size": transport_size, "detail": detail,
               "model_revision": scene.state.get("model_revision"), "event_id": frame.event_id if frame else None,
               "last_llm_request_id": tracker.last_llm_request_id,
               "view": {k: v for k, v in view.items() if k not in ("source_hash",) and not isinstance(v, (bytes,))}}
        tracker._append("visual_inputs.jsonl", row)
    except Exception:
        _log(scene, "image_submitted")


def budget_reason(scene):
    tracker = tracker_for(scene)
    if not tracker:
        return None
    try:
        return tracker.budget_exhausted(scene)
    except Exception:
        _log(scene, "budget")
        return None


def end_run(scene, *, agent_status, reason=None, summary=None):
    tracker = tracker_for(scene)
    if tracker:
        try:
            return tracker.end(scene, agent_status=agent_status, reason=reason, summary=summary)
        except Exception:
            _log(scene, "end_run")
            scene.tool_repository = None
    return None


def run_info(scene):
    tracker = tracker_for(scene)
    return None if not tracker else {"run_id": tracker.run_id, "configuration": tracker.config["configuration"],
                                     "experiment_id": tracker.config["experiment_id"],
                                     "folder": str(tracker.folder)}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def annotate_next_action(scene, correlation):
    """Attach harness correlation IDs (session, call) to the next agent decision event."""
    tracker = tracker_for(scene)
    if tracker and correlation:
        tracker.pending_annotation = {k: v for k, v in correlation.items() if v is not None}
