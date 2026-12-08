"""Versioned model-authored Python plugins with portable Cordis entry points."""
from __future__ import annotations
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import threading
import time
import uuid
import zipfile

_lock = threading.RLock()
KINDS = {"analysis", "geometry", "validation", "visualization", "utility"}
CONTRACT = {"create_plugin": "Save a Python plugin as an immutable version. args:{name,description,code,kind?:analysis|geometry|validation|visualization|utility,input_help?:string,output_help?:string,plugin_id?:string}. The code sets result; parameters, points, colors, iter_point_blocks are available. plugin_id creates a new version of the same plugin. Syntax errors are kept as a draft and can be revised.",
            "list_plugins": "Search reusable plugin packages and versions. args:{query?:string,limit?:1..30}. Execution success does not prove geometric quality.",
            "read_plugin": "Read the manifest and complete Python code. args:{plugin_id,version?:string}.",
            "run_plugin": "Run a saved plugin in Docker. args:{plugin_id,version?:string,parameters?:{},region?:{min,max},selection_id?:string}. Returns experiment_id, result and plugin provenance. Afterwards adopt geometry from the experiment as an IFC component.",
            "set_plugin_enabled": "Enable/disable a plugin for this scene or roll it back to a specific version. args:{plugin_id,version?:string,enabled:boolean}. Older versions are kept.",
            "import_plugin": "Install an exported plugin package. args:{manifest:object,code:string}. Manifest from plugin.json and code from main.py; format and code hash are verified. No execution on import."}


def _root(scene):
    from .research.repository import repository_root
    return repository_root(scene) / ".scanbim-plugins"


def _id(value, version=False):
    pattern = r"[0-9a-f]{16}" if version else r"[a-z][a-z0-9_-]{0,63}"
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("Invalid plugin version." if version else "Invalid plugin ID.")
    return value


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def create(scene, *, name, description, code, kind="analysis", input_help="parameters: JSON object",
           output_help="result: JSON-compatible value", plugin_id=None):
    if not isinstance(code, str) or not 1 <= len(code.encode()) <= 64000:
        raise ValueError("Plugin code: 1 to 64000 bytes.")
    if kind not in KINDS:
        raise ValueError("Unknown plugin kind.")
    for field in (name, description, input_help, output_help):
        if not isinstance(field, str) or not field.strip() or len(field) > 4000:
            raise ValueError("Plugin descriptions: not empty and at most 4000 characters.")
    # Parse only; never evaluate generated Python on the host.
    syntax_error = None
    try:
        ast.parse(code)
    except SyntaxError as error:
        syntax_error = f"Line {error.lineno}: {error.msg}"
    payload = {"format": "scanbim-plugin/v1", "name": name, "description": description, "kind": kind,
               "runtime": "python-docker", "entrypoint": "main.py", "input_help": input_help,
               "output_help": output_help, "inject": ["scanbim"], "code_sha256": hashlib.sha256(code.encode()).hexdigest()}
    version = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    plugin_id = _id(plugin_id or "p_" + hashlib.sha256(code.encode()).hexdigest()[:16])
    manifest = {**payload, "id": plugin_id, "version": version, "syntax_error": syntax_error,
                "quality_status":"candidate", "note":"Saved; not approved as a general improvement."}
    with _lock:
        folder = _root(scene) / plugin_id
        target = folder / "versions" / version
        target.mkdir(parents=True, exist_ok=True)
        if not (target / "plugin.json").exists():
            (target / "main.py").write_text(code, encoding="utf-8")
            # Cordis adapter code is a fixed host template, not model-generated host code.
            (target / "index.mjs").write_text(cordis_entry(manifest), encoding="utf-8")
            _write(target / "plugin.json", manifest)
        index_path = folder / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {"id": plugin_id, "versions": []}
        if version not in index["versions"]:
            index["versions"].append(version)
        index.update(latest=version, name=name, updated_at=time.time())
        _write(index_path, index)
        binding = scene.state.setdefault("plugins", {}).get(plugin_id, {})
        scene.state["plugins"][plugin_id] = {"version": version, "enabled": binding.get("enabled", True)}
    return copy.deepcopy(manifest)


def cordis_entry(manifest):
    return ("// Generated adapter: Python payload executes only in the ScanBIM Docker laboratory.\n"
            "export const name = " + json.dumps("scanbim-" + manifest["id"]) + ";\n"
            "export const inject = ['scanbim'];\n"
            "export const manifest = " + json.dumps(manifest, ensure_ascii=False) + ";\n"
            "export function apply(ctx) {\n"
            "  ctx.effect(() => ctx.scanbim.register(manifest));\n"
            "}\n")


def read(scene, plugin_id, version=None):
    plugin_id = _id(plugin_id)
    folder = _root(scene) / plugin_id
    if version is None:
        binding = scene.state.get("plugins", {}).get(plugin_id)
        if binding:
            version = binding["version"]
        else:
            if not (folder / "index.json").is_file():
                raise ValueError("Plugin not found.")
            version = json.loads((folder / "index.json").read_text(encoding="utf-8"))["latest"]
    target = folder / "versions" / _id(version, True)
    try:
        manifest = json.loads((target / "plugin.json").read_text(encoding="utf-8"))
        code = (target / "main.py").read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError("Plugin version not found.") from None
    if hashlib.sha256(code.encode()).hexdigest() != manifest["code_sha256"]:
        raise ValueError("Plugin code does not match the stored manifest.")
    return {**manifest, "code": code}


def list_plugins(scene, query="", limit=12):
    if not isinstance(query, str) or len(query) > 500 or not 1 <= int(limit) <= 30:
        raise ValueError("Search text at most 500 characters; limit 1 to 30.")
    found = []
    with _lock:
        for path in sorted(_root(scene).glob("*/index.json")):
            index = json.loads(path.read_text(encoding="utf-8"))
            item = read(scene, index["id"])
            if query.casefold() not in (item["name"] + " " + item["description"]).casefold():
                continue
            item.pop("code")
            item["versions"] = index["versions"]
            item["enabled"] = scene.state.get("plugins", {}).get(item["id"], {}).get("enabled", False)
            found.append(item)
    return {"plugins": found[:int(limit)], "total_matches": len(found)}


def set_enabled(scene, plugin_id, enabled, version=None):
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be true or false.")
    plugin = read(scene, plugin_id, version)
    scene.state.setdefault("plugins", {})[plugin_id] = {"version": plugin["version"], "enabled": enabled}
    return {"plugin_id": plugin_id, "version": plugin["version"], "enabled": enabled}


def startup_context(scene):
    from .section_stack import ensure_plugin  # built-in method shipped as an editable plugin
    ensure_plugin(scene)
    return {"catalog":list_plugins(scene,limit=12),
            "task":"Inspect the point cloud and infer the asset type and geometry. Review existing plugin assumptions with read_plugin; search further with list_plugins when this catalog is incomplete. Record your suitability decision, activate useful versions for this scene and use them. Adapt or develop plugins when needed.",
            "selection":"The model chooses suitability; there is no hard-coded building-type filter or human approval step.",
            "scope":"Catalog includes inactive candidates. Loading for this scene is not approval as a generally improved method."}


def runtime_manifests(scene):
    """Only active metadata crosses to Cordis; never the generated host-executable source."""
    result = []
    with _lock:
        for path in sorted(_root(scene).glob("*/index.json")):
            plugin_id = path.parent.name
            if not scene.state.get("plugins", {}).get(plugin_id, {}).get("enabled", False):
                continue
            item = read(scene, plugin_id)
            item.pop("code")
            if not item["syntax_error"]:
                result.append(item)
    return result


def run(scene, plugin_id, version=None, parameters=None, region=None, timeout_s=20, selection_id=None):
    from .experiments import run_experiment
    plugin = read(scene, plugin_id, version)
    if not scene.state.get("plugins", {}).get(plugin_id, {}).get("enabled", False):
        raise ValueError("Plugin is disabled for this scene.")
    if scene.state["plugins"][plugin_id]["version"] != plugin["version"]:
        raise ValueError("This plugin version is not active. First call set_plugin_enabled with the desired version.")
    if plugin["syntax_error"]:
        raise ValueError("Plugin has a syntax error: " + plugin["syntax_error"])
    ref = {"id": plugin_id, "version": plugin["version"]}
    return run_experiment(scene, plugin["code"], plugin["name"], region, timeout_s,
                          parameters, selection_id, plugin_ref=ref)


def record_trial(scene, ref, record):
    record["plugin"] = copy.deepcopy(ref)
    path = _root(scene) / _id(ref["id"]) / "trials.jsonl"
    trial = {"version": ref["version"], "scene_id": scene.state["id"], "experiment_id": record.get("id"),
             "source_hash": scene.state.get("source_hash"), "ok": bool(record.get("ok")),
             "error": str(record.get("error", ""))[:1000], "time": time.time()}
    with _lock, path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(trial, ensure_ascii=False) + "\n")


def export_zip(scene, plugin_id, version=None):
    plugin = read(scene, plugin_id, version)
    manifest = {k: v for k, v in plugin.items() if k != "code"}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("plugin.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("main.py", plugin["code"])
        archive.writestr("index.mjs", cordis_entry(manifest))
        archive.writestr("package.json", json.dumps({"name": "scanbim-" + plugin_id, "version": "0.0.0",
                                                    "type": "module", "main": "index.mjs", "private": True}))
    return stream.getvalue()


def import_plugin(scene, manifest, code):
    if not isinstance(manifest,dict) or manifest.get("format")!="scanbim-plugin/v1":
        raise ValueError("Unknown plugin package format.")
    if not isinstance(code,str) or hashlib.sha256(code.encode()).hexdigest()!=manifest.get("code_sha256"):
        raise ValueError("Plugin code does not match the manifest.")
    required=("name","description","kind","input_help","output_help","id","version","runtime","entrypoint","inject","code_sha256")
    if any(key not in manifest for key in required):raise ValueError("Incomplete plugin manifest.")
    payload={key:manifest[key] for key in ("format","name","description","kind","runtime","entrypoint","input_help","output_help","inject","code_sha256")}
    version=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]
    if version!=manifest["version"] or manifest["runtime"]!="python-docker" or manifest["inject"]!=["scanbim"]:
        raise ValueError("Plugin manifest or version is not compatible.")
    return create(scene,name=manifest["name"],description=manifest["description"],kind=manifest["kind"],
                  code=code,input_help=manifest["input_help"],output_help=manifest["output_help"],plugin_id=manifest["id"])
