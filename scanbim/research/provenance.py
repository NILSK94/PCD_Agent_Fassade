"""Tool provenance at run end: origin class, archived source, execution history."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .repository import trials


def framework_plugin_ids():
    try:
        from ..section_stack import PLUGIN_ID
        return {PLUGIN_ID}
    except ImportError:
        return set()


def _events(tracker):
    path = tracker.folder / "events.jsonl"
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def tool_provenance(tracker, final_repo):
    initial = tracker.initial_repository["plugins"]
    framework = framework_plugin_ids()
    events = _events(tracker)
    created_by = {}
    for row in events:
        if row["tool"] in ("create_plugin", "import_plugin", "define_tool", "run_experiment") and isinstance(row.get("outputs"), dict):
            out = row["outputs"]
            plugin = out.get("plugin") if row["tool"] in ("define_tool", "run_experiment") else {"id": out.get("id"), "version": out.get("version")}
            if isinstance(plugin, dict) and plugin.get("id"):
                created_by.setdefault((plugin["id"], plugin.get("version")), (row["tool"], row["actor"], row["event_id"]))
    rows = []
    for plugin_id, versions in final_repo["plugins"].items():
        run_trials = [t for t in trials(tracker.repository_root, plugin_id)
                      if t.get("scene_id") == tracker.scene_id and t.get("time", 0) >= tracker.started]
        before = initial.get(plugin_id, {})
        ordered = sorted(versions.values(), key=lambda v: v["created_at"])
        for index, record in enumerate(ordered):
            version = record["version"]
            existed = version in before
            used = [t for t in run_trials if t.get("version") == version]
            if not existed and not used and (plugin_id, version) not in created_by:
                continue
            creator = created_by.get((plugin_id, version))
            if plugin_id in framework and existed:
                origin = "framework_provided"
            elif existed:
                origin = "agent_reused" if used else "available_unused"
            elif creator and creator[1] == "human":
                origin = "human_provided"
            elif before:
                origin = "agent_adapted"          # new version of a tool from an earlier run/repository
            elif index > 0:
                origin = "agent_modified"         # new version of a tool created in this run
            else:
                origin = "agent_generated"
            source = tracker.repository_root / ".scanbim-plugins" / plugin_id / "versions" / version / "main.py"
            archive = tracker.folder / "tools" / plugin_id / version
            archive.mkdir(parents=True, exist_ok=True)
            if source.is_file():
                shutil.copy2(source, archive / "source.py")
            (archive / "metadata.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            rows.append({**record, "origin": origin, "parent_version": ordered[index - 1]["version"] if index else None,
                         "created_by_tool": creator[0] if creator else None,
                         "created_by_event": creator[2] if creator else None,
                         "ad_hoc_experiment": bool(creator and creator[0] == "run_experiment"),
                         "run_executions": len(used), "run_successes": sum(1 for t in used if t.get("ok")),
                         "run_failures": sum(1 for t in used if not t.get("ok")),
                         "experiment_ids": [t.get("experiment_id") for t in used],
                         "archived_source": str(Path("tools") / plugin_id / version / "source.py"),
                         "run_id": tracker.run_id})
    return rows
