"""Availability gate for ablation configurations.

For the default configuration A0 every function here is a no-op. Restrictions
apply only to top-level agent actions; nested framework calls (for example the
IFC export inside a build tool) run unchanged and their full results stay in the
raw journal for evaluation. Only what is *returned to the agent* is reduced.
"""
from __future__ import annotations

import copy

from ..engineering_guidance import ENGINEERING_GUIDANCE
from .tracker import tracker_for

WITHHELD = "withheld by experiment configuration"


def _effective(scene):
    tracker = tracker_for(scene)
    return (tracker.config["ablation"]["effective"], tracker) if tracker else (None, None)


def refusal(scene, name, args):
    """Reason string if this top-level agent call is unavailable in the configuration, else None."""
    effective, tracker = _effective(scene)
    if not effective:
        return None
    configuration = tracker.config["configuration"]
    if name in effective["disabled_tools"]:
        return f"Tool {name} is not available in experiment configuration {configuration}."
    for argument, refused in (effective["refused_arguments"].get(name) or {}).items():
        if argument not in args:
            continue
        value = args[argument]
        if refused == "*" or (isinstance(refused, list) and value in refused):
            return (f"Argument {argument}={value!r} of {name} is not available in experiment configuration "
                    f"{configuration}.")
    if effective["frozen_existing_tools"]:
        initial = tracker.initial_repository
        if name in ("create_plugin", "import_plugin"):
            plugin_id = args.get("plugin_id") or (args.get("manifest") or {}).get("id")
            if plugin_id and plugin_id in initial["plugins"]:
                return f"Existing tool {plugin_id} is frozen in this experiment; create a new tool instead."
        if name == "define_tool" and args.get("tool_id"):
            tool = next((t for t in scene.state.get("custom_tools", []) if t["id"] == args["tool_id"]), None)
            if tool and (tool.get("memory_id") in initial["tool_memory"] or
                         (tool.get("plugin") or {}).get("id") in initial["plugins"]):
                return "This transferred tool is frozen in this experiment; define a new tool instead."
    return None


def filter_result(scene, name, result):
    effective, tracker = _effective(scene)
    if not effective or not isinstance(result, dict):
        return result
    keys = effective["withheld_result_keys"].get(name)
    if keys:
        result = copy.copy(result)
        for key in keys:
            if key in result:
                result[key] = {"withheld": WITHHELD}
    if name == "review_model" and effective["review_numeric_detail_withheld"]:
        result = copy.deepcopy(result)
        masked = []
        for issue in result.get("issues", []):
            # German markers keep historical journals classifiable; English markers match current review_model issues.
            if ("RMS" in issue or "Punktabdeckung" in issue or "Flächenstützung" in issue or "Punktstützung" in issue
                    or "Point coverage" in issue or "surface support" in issue or "point support" in issue):
                masked.append("Geometric acceptance criterion not met (numeric detail " + WITHHELD + ").")
            else:
                masked.append(issue)
        result["issues"] = sorted(set(masked), key=masked.index)
    return result


def prepare(scene, registry, name, args, actor):
    """Configuration-required framework steps before a top-level call (A3: silent global validation)."""
    effective, _ = _effective(scene)
    if effective and name == "review_model" and effective["review_numeric_detail_withheld"]:
        registry.call(scene, "validate", {"region": None}, actor="framework")


def images_allowed(scene):
    effective, _ = _effective(scene)
    return True if not effective else effective["images_to_model"]


def scene_context_filter(scene, context):
    """Remove fit feedback from the per-step scene summary in A3."""
    effective, _ = _effective(scene)
    if not effective or not effective["review_numeric_detail_withheld"] or not isinstance(context, dict):
        return context
    context = dict(context)
    for key in ("recent_fit_reports", "quality"):
        if key in context:
            context[key] = {"withheld": WITHHELD}
    if isinstance(context.get("review"), dict):
        context["review"] = filter_result(scene, "review_model", context["review"])
    return context


def instructions(config, text):
    """System prompt under a configuration, with an explicit statement of unavailable capabilities."""
    if config is None:
        return text
    ablation = config["ablation"]
    effective = ablation["effective"]
    if not ablation["engineering_guidance"]:
        text = text.replace(ENGINEERING_GUIDANCE, "")
    notes = []
    if effective["disabled_tools"]:
        notes.append("Unavailable tools: " + ", ".join(effective["disabled_tools"]) + ".")
    for tool, arguments in effective["refused_arguments"].items():
        for argument, values in arguments.items():
            notes.append(f"{tool}: argument {argument}" + ("" if values == "*" else f" values {values}") + " unavailable.")
    if not effective["images_to_model"]:
        notes.append("Rendered images are not provided to you; use numerical tools and tool metadata.")
    if effective["withheld_result_keys"]:
        notes.append("Numerical fit feedback on the reconstruction is withheld; ordinary tool results and errors remain.")
    if effective["frozen_existing_tools"]:
        notes.append("Tools in the supplied repository are frozen: use them unchanged or create new tools.")
    if notes:
        text += "\n\nEXPERIMENT CONDITIONS (" + config["configuration"] + "): " + " ".join(notes) + "\n"
    return text
