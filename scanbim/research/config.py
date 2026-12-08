"""Experiment configurations: presets A0-A6, tool-memory modes, validation and stable IDs.

A configuration describes WHAT the agent may use (inputs, tools, feedback, memory,
guidance, budget). It never prescribes how to reconstruct. Every restriction is
implemented as removed availability (a refused tool/argument, a withheld result
field, a withheld image or guidance text) and is listed in the run manifest.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

# Tools that let the agent author or install new executable code.
TOOL_DEVELOPMENT_TOOLS = ("create_plugin", "import_plugin", "define_tool", "run_experiment")
# Tools whose purpose is numerical geometric fit feedback on the reconstruction.
FIT_FEEDBACK_TOOLS = ("inspect_fit", "validate", "evaluate_method")
# Result keys carrying numerical fit feedback inside build tools.
FIT_RESULT_KEYS = {"build_and_check_part": ["fit"], "build_profile_part": ["fit"], "build_deck_equipment": ["fit"],
                   "inspect_scene": ["fit_reports", "quality"]}
# Views that show the reconstructed IFC model (visual reconstruction feedback).
IFC_VIEW_MODES = ["ifc", "overlay", "comparison"]

DEFAULTS = {
    "experiment_id": "adhoc",
    "configuration": "A0_full_agent",
    "description": "",
    "dataset_id": None,             # defaults to the scene name
    "repetition": None,
    "scenario": None,               # e.g. bridge type label for transfer studies
    "budget": {
        "max_steps": None,          # None: keep the harness/start value
        "max_runtime_s": None,
        "max_llm_tokens": None,     # uncached input + cached input + output tokens over all requests
        "max_cost": None,           # in pricing currency; requires a price entry
        "max_consecutive_tool_errors": None,
    },
    "tool_repository": {
        # shared:     production repository next to the scenes (persistent across all runs)
        # sequential: one repository per experiment_id+memory_key, retained between its runs
        # isolated:   a fresh repository per run, seeded from `seed` (cold or warm start)
        "mode": "shared",
        "seed": "builtin",          # builtin (framework tools only) | path to a repository snapshot
        "memory_key": None,         # sequential mode: repository name (default: configuration)
    },
    "ablation": {
        "visual_inputs": True,                    # A1: images are never submitted to the model
        "tool_development": True,                 # A2: no new or modified executable tools
        "fit_feedback": True,                     # A3: no numerical fit feedback on the reconstruction
        "visual_reconstruction_feedback": True,   # A6: no rendered views of the reconstructed IFC
        "engineering_guidance": True,             # A5: engineering guidance text removed
        "frozen_existing_tools": False,           # frozen transfer: existing tools cannot be modified
        "disabled_tools": [],
        "withheld_result_keys": {},
        "refused_arguments": {},                  # {tool: {argument: [refused values] | "*"}}
    },
    "snapshot_policy": {
        # every_change: after each geometry-changing tool call (including nested calls)
        # transaction:  once after each top-level action that changed geometry
        # every_n:      every n-th geometry-changing transaction (plus final)
        # final_only:   only the final model (element state history is still kept)
        "mode": "transaction",
        "n": 5,
        "write_ifc": False,         # IFC per checkpoint during the run (slower); the final model is always written
        "write_state": True,        # compressed element state per checkpoint: IFC is regenerated offline
    },
    "model": {"provider": None, "model": None, "vision_model": None, "single_multimodal_model": None,
              "endpoint": None, "parameters": {}, "reasoning": None, "context_window": None},
    "pricing": {},                  # {"provider/model": {input_per_mtok, cached_input_per_mtok, output_per_mtok, currency, date}}
    "seeds": {"global": 17},
    "tags": {},
}

PRESETS = {
    "A0_full_agent": {},
    "A1_numerical_agent": {"ablation": {"visual_inputs": False}},
    "A2_fixed_tool_agent": {"ablation": {"tool_development": False}},
    "A3_no_fit_feedback": {"ablation": {"fit_feedback": False}},
    "A4_cold_start": {"tool_repository": {"mode": "isolated", "seed": "builtin"}},
    "A5_no_engineering_guidance": {"ablation": {"engineering_guidance": False}},
    "A6_no_visual_reconstruction_feedback": {"ablation": {"visual_reconstruction_feedback": False}},
}
ALIASES = {"full": "A0_full_agent", "A0": "A0_full_agent", "A1": "A1_numerical_agent", "numerical": "A1_numerical_agent",
           "A2": "A2_fixed_tool_agent", "fixed_tools": "A2_fixed_tool_agent", "A3": "A3_no_fit_feedback",
           "no_fit_feedback": "A3_no_fit_feedback", "A4": "A4_cold_start", "cold_start": "A4_cold_start",
           "no_tool_memory": "A4_cold_start", "A5": "A5_no_engineering_guidance", "no_guidance": "A5_no_engineering_guidance",
           "A6": "A6_no_visual_reconstruction_feedback"}

# Tool-memory study modes (combine with any configuration via tool_repository/ablation overrides)
MEMORY_MODES = {
    "cold": {"tool_repository": {"mode": "isolated", "seed": "builtin"}},
    "warm": {"tool_repository": {"mode": "isolated"}},              # seed: snapshot path required
    "sequential": {"tool_repository": {"mode": "sequential"}},
    "frozen": {"tool_repository": {"mode": "isolated"}, "ablation": {"frozen_existing_tools": True}},
}

_OPAQUE = ("pricing", "tags", "withheld_result_keys", "refused_arguments", "parameters")


def _merge(base, update):
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict) and key not in _OPAQUE:
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def normalize_config(config=None):
    """Return a complete, validated configuration with derived (effective) ablation rules."""
    config = copy.deepcopy(config or {})
    name = ALIASES.get(config.get("configuration", "A0_full_agent"), config.get("configuration", "A0_full_agent"))
    config["configuration"] = name
    if name not in PRESETS and not config.get("custom", False):
        raise ValueError(f"Unknown configuration {name!r}; use one of {sorted(PRESETS)} or set custom=true.")
    result = _merge(copy.deepcopy(DEFAULTS), PRESETS.get(name, {}))
    memory = config.pop("memory_mode", None)
    if memory:
        if memory not in MEMORY_MODES:
            raise ValueError(f"memory_mode: one of {sorted(MEMORY_MODES)}.")
        result = _merge(result, MEMORY_MODES[memory])
        result["memory_mode"] = memory
    result = _merge(result, config)
    result.setdefault("memory_mode", memory)
    budget = result["budget"]
    for key in ("max_steps", "max_runtime_s", "max_llm_tokens", "max_cost", "max_consecutive_tool_errors"):
        value = budget.get(key)
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0):
            raise ValueError(f"budget.{key} must be positive or null.")
    if budget.get("max_steps") is not None and not 1 <= int(budget["max_steps"]) <= 180:
        raise ValueError("budget.max_steps: 1 to 180.")
    repo = result["tool_repository"]
    if repo["mode"] == "experiment":
        repo["mode"] = "sequential"
    if repo["mode"] not in ("shared", "sequential", "isolated"):
        raise ValueError("tool_repository.mode: shared, sequential or isolated.")
    if memory in ("warm", "frozen") and repo.get("seed") in (None, "builtin"):
        raise ValueError(f"memory_mode {memory} requires tool_repository.seed = path of a repository snapshot.")
    policy = result["snapshot_policy"]
    if policy["mode"] not in ("every_change", "transaction", "every_n", "final_only"):
        raise ValueError("snapshot_policy.mode: every_change, transaction, every_n or final_only.")
    if not isinstance(policy.get("n"), int) or policy["n"] < 1:
        raise ValueError("snapshot_policy.n must be a positive integer.")
    ablation = result["ablation"]
    disabled = set(ablation.get("disabled_tools") or [])
    withheld = {k: list(v) for k, v in (ablation.get("withheld_result_keys") or {}).items()}
    refused = copy.deepcopy(ablation.get("refused_arguments") or {})
    if not ablation["tool_development"]:
        disabled.update(TOOL_DEVELOPMENT_TOOLS)
        refused.setdefault("build_and_check_part", {})["code"] = "*"
    if not ablation["fit_feedback"]:
        disabled.update(FIT_FEEDBACK_TOOLS)
        for tool, keys in FIT_RESULT_KEYS.items():
            withheld[tool] = sorted(set(withheld.get(tool, [])) | set(keys))
        refused.setdefault("section_stack", {}).update({"element_id": "*", "profile": "*"})
    if not ablation["visual_reconstruction_feedback"]:
        modes = refused.setdefault("request_view", {}).get("mode", [])
        refused["request_view"]["mode"] = sorted(set(modes if isinstance(modes, list) else []) | set(IFC_VIEW_MODES))
        refused["request_view"]["element_ids"] = "*"
    ablation["effective"] = {"disabled_tools": sorted(disabled), "withheld_result_keys": withheld,
                             "refused_arguments": refused, "images_to_model": bool(ablation["visual_inputs"]),
                             "engineering_guidance": bool(ablation["engineering_guidance"]),
                             "frozen_existing_tools": bool(ablation["frozen_existing_tools"]),
                             "review_numeric_detail_withheld": not ablation["fit_feedback"]}
    result["configuration_id"] = configuration_id(result)
    return result


def configuration_id(config):
    """Stable ID over everything that changes agent conditions (not labels/repetition)."""
    relevant = copy.deepcopy({k: config.get(k) for k in ("configuration", "budget", "tool_repository", "ablation",
                                                         "snapshot_policy", "seeds", "model")})
    relevant.get("ablation", {}).pop("effective", None)
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return f"{config.get('configuration', 'custom')}-{digest}"


def load_config(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        import tomllib
        data = tomllib.loads(text)
    elif path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    return normalize_config(data)
