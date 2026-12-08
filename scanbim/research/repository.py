"""Tool repository location, seeding and content snapshots.

The agent's persistent tool repository consists of three stores next to the scene
folders: ``.scanbim-plugins`` (versioned plugins), ``.scanbim-tools`` (tool memory
with execution trials) and ``.scanbim-methods.json`` (evaluated method library).
Experiments can redirect all three to an isolated directory per run or per
experiment; reconstruction code only asks ``repository_root(scene)``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

STORES = (".scanbim-plugins", ".scanbim-tools", ".scanbim-methods.json")


def repository_root(scene):
    root = getattr(scene, "tool_repository", None)
    return Path(root) if root else scene.folder.parent


def prepare_repository(target, seed, shared_root):
    """Create an isolated repository at target from seed (builtin | empty | snapshot path)."""
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        return target  # resumed/persistent experiment repository
    target.mkdir(parents=True, exist_ok=True)
    if seed in (None, "builtin", "empty"):
        # builtin plugins are registered lazily by plugins.startup_context (ensure_plugin)
        return target
    source = Path(seed)
    if not source.is_dir():
        raise ValueError(f"Tool repository seed not found: {seed}")
    for name in STORES:
        item = source / name
        if item.is_dir():
            shutil.copytree(item, target / name)
        elif item.is_file():
            shutil.copy2(item, target / name)
    return target


def copy_repository(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in STORES:
        item = root / name
        if item.is_dir():
            shutil.copytree(item, destination / name, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, destination / name)
    return destination


def _imports(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    stdlib = getattr(sys, "stdlib_module_names", set())
    return sorted(names), sorted(n for n in names if n not in stdlib)


def plugin_inventory(root):
    """{plugin_id: {version: record}} for every stored plugin version (with code hash)."""
    inventory = {}
    for index_path in sorted((Path(root) / ".scanbim-plugins").glob("*/index.json")):
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        versions = {}
        for version in index.get("versions", []):
            folder = index_path.parent / "versions" / version
            try:
                manifest = json.loads((folder / "plugin.json").read_text(encoding="utf-8"))
                code = (folder / "main.py").read_text(encoding="utf-8")
            except (OSError, ValueError):
                continue
            parsed = _imports(code)
            versions[version] = {
                "plugin_id": index["id"], "version": version, "name": manifest.get("name"),
                "kind": manifest.get("kind"), "description": manifest.get("description"),
                "code_sha256": manifest.get("code_sha256"), "code_bytes": len(code.encode()),
                "code_lines": code.count("\n") + 1, "syntax_error": manifest.get("syntax_error"),
                "imports": parsed[0] if parsed else None,
                "dependencies": parsed[1] if parsed else None,
                "created_at": (folder / "plugin.json").stat().st_mtime,
            }
        inventory[index["id"]] = versions
    return inventory


def trials(root, plugin_id):
    path = Path(root) / ".scanbim-plugins" / plugin_id / "trials.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def tool_memory_inventory(root):
    inventory = {}
    for path in sorted((Path(root) / ".scanbim-tools").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        inventory[data["id"]] = {v["id"]: {"name": v.get("name"), "plugin": v.get("plugin"),
                                           "code_sha256": hashlib.sha256(v.get("code", "").encode()).hexdigest(),
                                           "trials": len(v.get("trials", []))}
                                 for v in data.get("versions", [])}
    return inventory


def repository_snapshot(root):
    plugins = plugin_inventory(root)
    memory = tool_memory_inventory(root)
    methods_path = Path(root) / ".scanbim-methods.json"
    try:
        methods = json.loads(methods_path.read_text(encoding="utf-8")) if methods_path.is_file() else {}
    except (OSError, ValueError):
        methods = {}
    digest = hashlib.sha256(json.dumps({"p": {k: sorted(v) for k, v in plugins.items()},
                                        "m": {k: sorted(v) for k, v in memory.items()},
                                        "l": sorted(methods)}, sort_keys=True).encode()).hexdigest()
    return {"root": str(root), "content_sha256": digest,
            "plugin_count": len(plugins), "plugin_version_count": sum(len(v) for v in plugins.values()),
            "tool_memory_count": len(memory), "method_count": len(methods),
            "plugins": plugins, "tool_memory": memory, "methods": sorted(methods)}
