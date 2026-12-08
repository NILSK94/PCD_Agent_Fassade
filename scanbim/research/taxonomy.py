"""Phase and action-type classification of journal events (descriptive only)."""

PHASES = {
    "observation": {"request_view", "inspect_scene", "get_points", "set_region"},
    "measurement": {"detect_planes", "cluster_points", "pca", "estimate_normals", "measure", "crop_points",
                    "section_profile", "section_series", "section_stack", "derive_alignment",
                    "fit_alignment_elements", "detect_deck_equipment", "detect_bearings", "probe_thickness",
                    "analyze_material", "find_openings", "bridge_catalog", "ifc_capabilities"},
    "tool_development": {"create_plugin", "import_plugin", "define_tool", "set_plugin_enabled", "read_plugin",
                         "list_plugins", "list_tool_memory", "recall_tool", "read_custom_tool", "list_methods"},
    "tool_execution": {"run_plugin", "run_experiment", "call_custom_tool", "apply_method"},
    "reconstruction": {"build_and_check_part", "build_profile_part", "build_deck_equipment", "create_mesh",
                       "create_element", "model_plane", "model_terrain", "solidify_mesh", "update_element",
                       "delete_element", "join_elements", "create_opening", "set_ifc_metadata", "configure_ifc",
                       "build_bim", "annotate_material"},
    "validation": {"inspect_fit", "validate", "check_ifc", "review_model", "evaluate_method", "export_ifc"},
    "planning": {"update_reconstruction_plan", "record_decision", "remember"},
    "memory": {"read_agent_result", "read_experiment", "tool_help"},
    "control": {"agent_start", "agent_end", "agent_action", "agent_control", "harness_start", "finish", "reset",
                "import", "user_guidance", "run_start", "run_end"},
    "llm": {"model_usage", "llm_request"},
}
_PHASE_OF = {tool: phase for phase, tools in PHASES.items() for tool in tools}

TOOL_DEVELOPMENT = {"create_plugin", "import_plugin", "define_tool"}
TOOL_EXECUTION = PHASES["tool_execution"]
DECISIONS = {"record_decision", "update_reconstruction_plan", "remember"}


def phase(tool):
    return _PHASE_OF.get(tool, "other")


def action_type(tool, actor, status, geometry_changed, revised):
    """Most specific single label; the phase keeps the coarse category."""
    if tool in ("model_usage", "llm_request"):
        return "llm_request"
    if actor == "human" and tool not in ("import",):
        return "human_intervention"
    if status == "error":
        return "error"
    if tool == "agent_action":
        return "agent_decision"
    if tool in TOOL_DEVELOPMENT:
        return "tool_development"
    if tool in TOOL_EXECUTION:
        return "tool_execution"
    if tool in DECISIONS:
        return "decision"
    if geometry_changed:
        return "revision" if revised else "reconstruction"
    p = phase(tool)
    return {"measurement": "measurement", "validation": "validation", "observation": "observation",
            "reconstruction": "reconstruction_metadata", "control": "control",
            "tool_development": "tool_inspection", "memory": "memory_access"}.get(p, "tool_invocation")
