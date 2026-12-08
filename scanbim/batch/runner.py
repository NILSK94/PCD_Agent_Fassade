"""Batch reconstruction: one bridge after another, fully automatic (outside the agent runtime).

Drop point clouds into ``datasets_incoming/<dataset>/`` and run ``Batch.bat``. Per file:

1. read the cloud; per-point labels are split off and discarded (only their class counts are logged) - the agent
   only gets xyz(+rgb);
2. import the label-free cloud into the Studio and prepare one isolated, research-armed run scene per
   configuration x repetition (same mechanism as the experiment matrix);
3. start the agent and wait until it finishes. The only harness is ``codex``: OpenAI Codex CLI (``codex exec``,
   ChatGPT sign-in) with the ScanBIM MCP server only; its token usage is forwarded to the research log.
   Further harnesses can be added to ``RUNNERS`` (same prompt and MCP tool contract);
4. record the outcome in ``batch_state.json`` (resumable; Ctrl+C or a file named ``STOP`` suspends the batch).

The Evaluation Monitor picks up the runs and writes knowledge checkpoints as usual.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
import uuid
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from ..streaming import probe
from .quota import QuotaSignal
from .progress import Progress

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "data" / "runtime"
STUDIO = "http://127.0.0.1:8766"
STUDIO_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CLOUD_SUFFIXES = {".ply", ".pcd", ".xyz", ".txt", ".csv", ".pts", ".npy", ".npz", ".las", ".laz"}
STREAMED = {".las"}               # handed to the Studio import as they are (never read whole, never deleted)
LABEL_NAMES = re.compile(r"^(scalar_)?(label|labels|class|classification|semantic|semantic_label|category|segment|gt)$", re.I)
DEFAULTS = {
    "experiment_id": "semanticbridge",
    "configurations": ["A0_full_agent"],
    "repetitions": 1,
    "max_steps": None,                # None: no step budget, the agent works through its own plan and calls finish
    "max_runtime_s": None,            # None: no runtime budget in the Studio
    "safety_timeout_h": 24,           # watchdog only: a harness process still running after this is stopped
    "tool_repository": {"mode": "sequential", "seed": "builtin"},
    "unit": "m",
    "approval_policy": "never",       # headless has no approval dialog; calls needing approval are rejected
    "permission_mode": None,
    "label_field": None,              # force a label column/field name (auto-detected otherwise)
    "class_names": {},                # unused (labels are stripped and not stored)
    "keep_prepared_cloud": False,
    "harnesses": ["codex"],           # only codex (see RUNNERS)
    "parallel": False,                # run the harnesses of one bridge at the same time (each on its own scene clone)
    "models": {"codex": None},        # None: the model from the user's Codex config
}
HARNESS_ID = {"codex": "codex"}


# ---------------------------------------------------------------- reading clouds (labels kept separate)
def _ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PLY header not terminated")
            text = line.decode("ascii", "replace").strip()
            header.append(text)
            if text == "end_header":
                break
        offset = f.tell()
    fmt = next(h.split()[1] for h in header if h.startswith("format"))
    # Elements in file order. Besides the standard single "vertex" element, per-point attributes may be stored
    # as separate elements of equal length (e.g. SemanticBridge MLS: "points" xyz, "color" rgb, "label").
    elements = []
    for h in header:
        p = h.split()
        if p[:1] == ["element"]:
            elements.append({"name": p[1], "count": int(p[2]), "props": [], "list": False})
        elif p[:1] == ["property"] and elements:
            if p[1] == "list":
                elements[-1]["list"] = True
            else:
                elements[-1]["props"].append((p[2], p[1]))
    kinds = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
             "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
    if not elements:
        raise ValueError("PLY without elements")
    first = next((e for e in elements if e["name"] == "vertex"), elements[0])
    n = first["count"]
    if fmt == "ascii":
        if any(e["count"] and e is not first for e in elements[:elements.index(first) + 1]) or len([e for e in elements if e["count"] == n]) > 1:
            raise ValueError("ASCII PLY with several per-point elements is not supported; save it as binary PLY")
        with open(path, "rb") as f:
            f.seek(offset)
            flat = np.loadtxt(f, max_rows=n, ndmin=2)
        return {name: flat[:, i] for i, (name, _) in enumerate(first["props"])}
    endian = "<" if fmt == "binary_little_endian" else ">"
    cols = {}
    for e in elements:
        if e["list"]:
            if e["count"] == n:
                raise ValueError(f"list properties in per-point element {e['name']!r} are not supported")
            break  # e.g. faces after the points: not needed, and their size is unknown without parsing
        dtype = np.dtype([(name, endian + kinds[t]) for name, t in e["props"]])
        if e["count"] == n:
            data = np.fromfile(path, dtype=dtype, count=n, offset=offset)
            for name in dtype.names:
                cols[name if name not in cols else f"{e['name']}_{name}"] = data[name]
        offset += dtype.itemsize * e["count"]
    return cols


def _pcd(path):
    with open(path, "rb") as f:
        meta = {}
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *vals = line.split()
            meta[key.upper()] = vals
            if key.upper() == "DATA":
                break
        offset = f.tell()
    fields, sizes, types = meta["FIELDS"], [int(s) for s in meta["SIZE"]], meta["TYPE"]
    counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
    n = int(meta["POINTS"][0])
    mode = meta["DATA"][0]
    if mode == "ascii":
        with open(path, "rb") as f:
            f.seek(offset)
            flat = np.loadtxt(f, max_rows=n, ndmin=2)
        cols, k = {}, 0
        for name, c in zip(fields, counts):
            cols[name] = flat[:, k] if c == 1 else flat[:, k:k + c]
            k += c
        return cols
    if mode != "binary":
        raise ValueError(f"PCD DATA {mode} is not supported; save the cloud as binary or ascii PCD/PLY")
    dtype = np.dtype([(name, {"F": "f", "I": "i", "U": "u"}[t] + str(s), (c,) if c > 1 else ()) for name, s, t, c in zip(fields, sizes, types, counts)])
    data = np.fromfile(path, dtype=dtype, count=n, offset=offset)
    cols = {name: data[name] for name in dtype.names}
    if "rgb" in cols or "rgba" in cols:
        packed = np.ascontiguousarray(cols.pop("rgb" if "rgb" in cols else "rgba")).view(np.uint32)
        cols.update(red=(packed >> 16) & 255, green=(packed >> 8) & 255, blue=packed & 255)
    return cols


def _text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline()
    delimiter = "," if first.count(",") >= 2 else (";" if first.count(";") >= 2 else None)
    tokens = re.split(r"[,;\s]+", first.strip())
    has_header = any(re.search(r"[A-Za-z_]", t) and not re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", t) for t in tokens)
    names = [t.strip().lower() for t in tokens] if has_header else None
    flat = np.loadtxt(path, delimiter=delimiter, skiprows=1 if has_header else 0, ndmin=2)
    names = names if names and len(names) == flat.shape[1] else [f"c{i}" for i in range(flat.shape[1])]
    return {name: flat[:, i] for i, name in enumerate(names)}


def _las(path):
    try:
        import laspy
    except ImportError as error:
        raise ValueError("LAS/LAZ needs laspy: .venv\\Scripts\\pip install laspy[lazrs]") from error
    las = laspy.read(path)
    cols = {"x": np.asarray(las.x), "y": np.asarray(las.y), "z": np.asarray(las.z), "classification": np.asarray(las.classification)}
    if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
        cols.update(red=np.asarray(las.red), green=np.asarray(las.green), blue=np.asarray(las.blue))
    return cols


def read_cloud(path, label_field=None):
    """xyz (float64), rgb (uint8 or None), labels (int32 or None) and how they were found."""
    path = Path(path)
    s = path.suffix.lower()
    if s == ".ply":
        cols = _ply(path)
    elif s == ".pcd":
        cols = _pcd(path)
    elif s in (".las", ".laz"):
        cols = _las(path)
    elif s in (".npy", ".npz"):
        arr = np.load(path)
        arr = arr[arr.files[0]] if s == ".npz" else arr
        cols = {f"c{i}": arr[:, i] for i in range(arr.shape[1])}
    else:
        cols = _text(path)
    lower = {k.lower(): k for k in cols}
    xyz_keys = [lower.get(k) for k in ("x", "y", "z")]
    if None in xyz_keys:
        xyz_keys = [k for k in cols][:3]  # unnamed columns: first three are x, y, z
    points = np.column_stack([np.asarray(cols[k], float) for k in xyz_keys])
    rest = [k for k in cols if k not in xyz_keys]
    rgb_keys = [lower.get(k) for k in ("red", "green", "blue")]
    if None in rgb_keys:
        rgb_keys = [lower.get(k) for k in ("r", "g", "b")]
    if None in rgb_keys and len(rest) >= 3 and all(k.startswith("c") for k in rest):
        cand = rest[:3]
        vals = np.column_stack([np.asarray(cols[k], float) for k in cand])
        rgb_keys = cand if (vals.min() >= 0 and vals.max() <= 65535) else [None]
    colors = None
    if None not in rgb_keys:
        c = np.column_stack([np.asarray(cols[k], float) for k in rgb_keys])
        colors = np.clip(c / 257.0 if c.max() > 255 else (c * 255.0 if c.max() <= 1.0 else c), 0, 255).astype(np.uint8)
        rest = [k for k in rest if k not in rgb_keys]
    label_key, how = None, None
    if label_field:
        label_key = lower.get(label_field.lower()) or (label_field if label_field in cols else None)
        if label_key is None:
            raise ValueError(f"label_field {label_field!r} not found in {sorted(cols)}")
        how = "configured"
    else:
        label_key = next((k for k in rest if LABEL_NAMES.match(k)), None)
        how = "field name" if label_key else None
        if label_key is None and rest and all(k.startswith("c") for k in rest):
            v = np.asarray(cols[rest[-1]], float)
            if np.all(np.isfinite(v)) and np.allclose(v, np.round(v)) and len(np.unique(v[:200_000])) <= 64:
                label_key, how = rest[-1], "last integer column with <= 64 values"
    labels = np.asarray(cols[label_key]).astype(np.int32) if label_key else None
    ok = np.all(np.isfinite(points), axis=1)
    if not ok.all():
        points, colors = points[ok], (colors[ok] if colors is not None else None)
        labels = labels[ok] if labels is not None else None
    return points, colors, labels, {"fields": sorted(cols), "label_field": label_key, "label_detection": how,
                                    "dropped_nonfinite": int((~ok).sum())}


def bridge_name(path):
    return re.sub(r"[^\w-]+", "_", Path(path).stem).strip("_") or "bridge"


def prepare_cloud(path, work, cfg):
    """Label-free PLY for the agent (labels are never passed on; only their class counts are reported)."""
    from ..evaluation.io import write_ply
    name = bridge_name(path)
    points, colors, labels, info = read_cloud(path, cfg.get("label_field"))
    work.mkdir(parents=True, exist_ok=True)
    agent_file = work / f"{name}.ply"
    write_ply(agent_file, points, colors)
    gt = {"bridge": name, "source_file": str(path), "points": int(len(points)), **info,
          "sha256_xyz_float64": hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()}
    if labels is not None:
        ids, counts = np.unique(labels, return_counts=True)
        gt.update(classes={int(i): {"points": int(c), "name": (cfg.get("class_names") or {}).get(int(i)) or (cfg.get("class_names") or {}).get(str(int(i)))}
                           for i, c in zip(ids, counts)})
    return agent_file, gt


# ---------------------------------------------------------------- studio API
def _http(method, path, body=None, timeout=60):
    req = urllib.request.Request(STUDIO + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-ScanBIM-Client": "studio"})
    with STUDIO_HTTP.open(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def studio_ready():
    try:
        _http("GET", "/api/config", timeout=5)
        return True
    except OSError:
        return False


def import_cloud(path, unit, log):
    job = _http("POST", "/api/imports/local", {"path": str(path), "unit": unit})
    while True:
        job = _http("GET", f"/api/imports/{job['id']}")
        if job["status"] == "completed":
            return job["scene_id"]
        if job["status"] in ("error", "cancelled"):
            raise RuntimeError(f"Import failed: {job.get('error') or job.get('phase')}")
        log(f"  import: {job.get('phase')} {100 * (job.get('progress') or 0):.0f} %")
        time.sleep(3)


def prepare_runs(scene_id, cfg, dataset):
    """One isolated clone per harness x configuration x repetition. Each harness gets its own tool repository
    (memory_key), so knowledge does not leak between agents and every agent has its own learning curve."""
    configs, labels = [], []
    for harness in cfg["harnesses"]:
        for conf in cfg["configurations"]:
            entry = conf if isinstance(conf, dict) else {"configuration": conf}
            repo = {**cfg["tool_repository"]}
            repo.setdefault("memory_key", f"{entry.get('configuration', 'A0_full_agent')}-{harness}")
            for rep in range(1, int(cfg["repetitions"]) + 1):
                configs.append({"experiment_id": cfg["experiment_id"], "dataset_id": dataset, "repetition": rep,
                                "budget": {"max_steps": cfg["max_steps"], "max_runtime_s": cfg["max_runtime_s"]},
                                "tool_repository": repo, "description": f"harness={harness}", **entry})
                labels.append(harness)
    prepared = _http("POST", "/api/research/prepare", {"source_scene": scene_id, "configs": configs}, timeout=600)["prepared"]
    for item, harness in zip(prepared, labels):
        item["harness"] = harness
    return prepared


def _stream(cmd, cwd, env, cfg, log_file, log, on_event):
    """Run one harness process, keep its JSON event log, enforce the runtime limit."""
    started = time.monotonic()
    quota = QuotaSignal()
    stderr_path = Path(str(log_file) + ".stderr")
    with open(log_file, "a", encoding="utf-8") as out, stderr_path.open("a", encoding="utf-8") as err:
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else
                 {"start_new_session": True})
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, **group,
                                text=True, encoding="utf-8", errors="replace")
        if cfg.get("_on_spawn"):
            cfg["_on_spawn"]()

        def terminate():
            if proc.poll() is None:
                try:
                    if os.name == "nt":
                        subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], timeout=5,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if proc.poll() is None:
                    proc.kill()

        limit = cfg["max_runtime_s"]
        timeout = limit + 900 if limit else float(cfg.get("safety_timeout_h") or 24) * 3600
        stop = cfg.get("_stop")
        interrupted = cfg.get("_interrupted")
        finished = threading.Event()

        def supervise():
            while not finished.wait(0.2):
                if stop and stop.exists():
                    interrupted.set()
                    terminate()
                    return
                if time.monotonic() - started >= timeout:
                    terminate()
                    log("  runtime limit exceeded - stopped the harness")
                    return

        watchdog = threading.Thread(target=supervise, daemon=True)
        watchdog.start()
        try:
            with proc.stdout:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        quota.diagnostic(line)
                        continue
                    if isinstance(ev, dict):
                        quota.event(ev)
                        if cfg.get("_progress_event"):
                            cfg["_progress_event"](ev)
                        try:
                            on_event(ev)
                        except Exception as error:  # tracking never stops a run
                            log(f"  (event handling: {error})")
        finally:
            finished.set()
            watchdog.join()
            if proc.poll() is None and sys.exc_info()[0] is not None:
                terminate()
            code = proc.wait()
    if code:
        with stderr_path.open("rb") as err:
            err.seek(max(0, stderr_path.stat().st_size - 32_768))
            quota.diagnostic(err.read().decode("utf-8", "replace"))
    return code, round(time.monotonic() - started, 1), quota.retry_at(cfg.get("_quota_attempt", 0))


class UsageForwarder:
    """Codex reports token usage in its event stream; forward it to the research log."""

    def __init__(self, scene_id, provider, batch_id=None):
        self.scene_id, self.provider, self.batch_id, self.seen = scene_id, provider, batch_id, set()
        self.pending = {}

    def _active(self):
        if self.batch_id:
            # called from the event stream of a live harness: never block it for long (unsent usage is retried)
            return _batch_phase(self.scene_id, self.batch_id, timeout=60).get("run_id")
        return ((_http("GET", f"/api/scenes/{self.scene_id}/research") or {}).get("active_run") or {}).get("run_id")

    def send(self, key, model, usage, session_id=None, model_source=None, scope=None):
        if key in self.seen:
            return
        self.pending.setdefault(key, {"provider": self.provider, "model": model, "model_source": model_source,
                                      "usage": usage, "session_id": session_id, "scope": scope, "time": time.time()})
        self.flush()

    def flush(self):
        if not self.pending:
            return
        run_id = self._active()
        if not run_id:
            return
        for key, body in list(self.pending.items()):
            if not (_http("POST", f"/api/scenes/{self.scene_id}/research/llm", {**body, "run_id": run_id}) or {}).get("recorded"):
                break
            self.seen.add(key)
            del self.pending[key]


def _finish_usage(forwarder, log):
    try:
        forwarder.flush()
    except (OSError, ValueError) as error:
        log(f"  {forwarder.provider}: could not forward remaining usage ({error})")
    return {"records_forwarded": len(forwarder.seen), "records_not_forwarded": len(forwarder.pending)}


PHASE_TIMEOUT_S = 900
SUPERVISION_RETRIES = 6        # waits 30, 60, 120, 240, 480, 600 s between the tries
SAVE_RETRIES = 12              # batch_state.json replace: ~0.2 s doubling to 5 s, about 30 s in all


def _batch_phase(scene_id, batch_id, phase="status", timeout=PHASE_TIMEOUT_S, **fields):
    # The endpoint waits for the scene lock, which the agent's finish (IFC export on clouds with 10+ million
    # points) can hold for minutes while other agents run in parallel; 60 s was not enough between attempts.
    return _http("POST", f"/api/scenes/{scene_id}/harness/batch", {"batch_id": batch_id, "phase": phase, **fields},
                 timeout=timeout)


def _batch_env(scene_id, cfg):
    return {"SCANBIM_BATCH_ID": cfg["_batch_id"], "SCANBIM_BATCH_SCENE": scene_id} if cfg.get("_batch_id") else {}


def _prompt(scene_id, cfg):
    from ..research.scenes import prompt_for
    prompt = prompt_for(scene_id, cfg["max_steps"])
    if cfg.get("_continue"):
        prompt += (" Continue the existing reconstruction. Reconnect first and inspect the current scene, existing IFC, "
                   "tools, and reconstruction plan. Reuse completed work and continue from the remaining tasks.")
    return prompt


def _workspace(scene_id):
    ws = RUNTIME / "agent-workspaces" / scene_id  # empty working folder: no project files in reach of the agent
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _mcp_args(harness, model):
    return ["-m", "scanbim.mcp_server", "--harness", harness] + (["--model", model] if model else [])


_CODEX = None


def codex_exe():
    """Newest installed Codex CLI: the Codex app ships several (an old one may not know the account's models)."""
    global _CODEX
    if _CODEX:
        return _CODEX
    override = os.environ.get("SCANBIM_CODEX_EXE")
    if override:
        return str(Path(override).expanduser().resolve())
    cands = [Path(p) for p in filter(None, [shutil.which("codex")])]
    if os.name == "nt":
        cands += list(Path(os.environ.get("ProgramFiles", r"C:\Program Files"), "WindowsApps").glob("OpenAI.Codex_*/app/resources/codex.exe"))
        for local in {Path(os.environ.get("LOCALAPPDATA", "")), Path.home() / "AppData" / "Local"}:
            cands += list((local / "OpenAI" / "Codex" / "bin").glob("**/codex.exe"))
        if os.environ.get("CODEX_ELECTRON_RESOURCES_PATH"):
            cands.append(Path(os.environ["CODEX_ELECTRON_RESOURCES_PATH"]) / "codex.exe")
    best = (None, ())
    for c in dict.fromkeys(cands):
        try:
            out = subprocess.run([str(c), "--version"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
        version = tuple(int(x) for x in m.groups()) if m else ()
        if version > best[1]:
            best = (str(c), version)
    _CODEX = best[0] or "codex"
    return _CODEX


def codex_default_model():
    """Model from the user's Codex config (recorded with the run when batch.yaml does not set one)."""
    try:
        config = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
        with config.open("rb") as f:
            return tomllib.load(f).get("model")
    except (OSError, ValueError):
        return None


def codex_foreign_mcp():
    """MCP servers from the user's global Codex config (plugins already off); switched off for batch runs."""
    try:
        r = subprocess.run([codex_exe(), "-c", "features.plugins=false", "mcp", "list", "--json"], capture_output=True, text=True,
                           encoding="utf-8", timeout=60)
        return [x["name"] for x in json.loads(r.stdout) if x.get("name") != "scanbim"]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def run_codex(scene_id, cfg, log_file, log):
    model = (cfg.get("models") or {}).get("codex") or codex_default_model()
    ws = _workspace(scene_id)
    py = sys.executable.replace("\\", "/")
    args = json.dumps(_mcp_args("codex", model))
    mcp_env = {"PYTHONPATH": str(ROOT).replace(chr(92), "/"), "PYTHONIOENCODING": "utf-8",
               **_batch_env(scene_id, cfg)}
    env_config = "{" + ", ".join(f"{key}={json.dumps(value)}" for key, value in mcp_env.items()) + "}"
    session_id = cfg.get("_session_id")
    cmd = [codex_exe(), "exec"] + (["resume"] if session_id else ["-C", str(ws)])
    cmd += ["--json", "--skip-git-repo-check", "-c", 'sandbox_mode="read-only"',
           "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
           # only the ScanBIM laboratory tools (no shell, browser, computer use, sub-agents)
           *[x for f in ("shell_tool", "unified_exec", "browser_use", "browser_use_external", "computer_use",
                         "image_generation", "view_image", "multi_agent", "apps", "plugins")
             for x in ("-c", f"features.{f}=false")],
           # GPT-6.2-Sol routes MCP tool calls through the Code Mode host.
           "-c", "features.code_mode_host=true",
           "-c", f'mcp_servers.scanbim.command="{py}"', "-c", f"mcp_servers.scanbim.args={args}",
           "-c", f"mcp_servers.scanbim.env={env_config}",
           "-c", "mcp_servers.scanbim.enabled=true", "-c", "mcp_servers.scanbim.required=true",
           "-c", "mcp_servers.scanbim.disabled_tools=[]",
           "-c", 'mcp_servers.scanbim.default_tools_approval_mode="approve"',
           "-c", "mcp_servers.scanbim.tool_timeout_sec=3600", "-c", "mcp_servers.scanbim.startup_timeout_sec=60",
           *[x for name in codex_foreign_mcp() for x in ("-c", f"mcp_servers.{name}.enabled=false")]] \
        + (["-m", model] if model else []) + ([session_id] if session_id else []) + [_prompt(scene_id, cfg)]
    fwd, info = UsageForwarder(scene_id, "codex", cfg.get("_batch_id")), {"model": model, "model_source": "configuration" if model else None}
    turns = 0

    def on(ev):
        nonlocal turns
        kind = ev.get("type")
        if kind == "thread.started":
            info["session_id"] = ev.get("thread_id")
            if ev.get("model"):
                info.update(model=ev["model"], model_source="CLI event")
        elif kind == "turn.completed":
            turns += 1
            if ev.get("model"):
                info.update(model=ev["model"], model_source="CLI event")
            u = ev.get("usage") or {}
            cached = u.get("cached_input_tokens") or 0
            if u:
                info["cli_usage"] = u
                fwd.send(f"turn-{turns}", info.get("model"), {
                    "inputTokens": max(0, u["input_tokens"] - cached) if u.get("input_tokens") is not None else None,
                    "cacheReadTokens": u.get("cached_input_tokens"), "outputTokens": u.get("output_tokens"),
                    "reasoningTokens": u.get("reasoning_output_tokens")}, info.get("session_id"), info.get("model_source"), "cli_turn")
            info["final_reason"] = "completed"
        elif kind in ("turn.failed", "error"):
            info["final_reason"] = "failed"
            info["error"] = str(ev.get("error") or ev.get("message"))[:400]
        elif kind == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "mcp_tool_call" and item.get("server") == "scanbim" and item.get("status") == "failed":
                error = item.get("error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                if message:
                    info["last_scanbim_tool_error"] = f"{item.get('tool')}: {message}"[:400]
                return
            message = item.get("message") or ""
            detail = str(message).lower()
            if item.get("type") == "error" and ("code mode is unavailable" in detail
                                               or "mcp startup failed" in detail
                                               or ("mcp client" in detail and "failed to start" in detail)):
                info["tool_startup_error"] = message[:400]

    env = dict(os.environ)
    cli_dir = Path(cmd[0]).parent
    if os.name == "nt" and (cli_dir / "codex-code-mode-host.exe").is_file():
        env["PATH"] = str(cli_dir) + os.pathsep + env.get("PATH", "")
    code, dur, retry_at = _stream(cmd, ws, env, cfg, log_file, log, on)
    info.update(_finish_usage(fwd, log), turns=turns)
    return {"harness": "codex", "exit_code": code, "duration_s": dur, "retry_at": retry_at, **info}


RUNNERS = {"codex": run_codex}


def check_harnesses(cfg, log):
    for h in cfg["harnesses"]:
        if h not in RUNNERS:
            raise ValueError(f"Unknown harness {h!r}; available: {', '.join(RUNNERS)}.")
        exe = codex_exe() if h == "codex" else None
        if exe and not Path(exe).is_file():
            raise RuntimeError(f"{h}: executable not found ({exe}).")


# ---------------------------------------------------------------- orchestration
def load_config(folder):
    import yaml
    cfg = dict(DEFAULTS)
    path = folder / "batch.yaml"
    if path.is_file():
        cfg.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return cfg


def cloud_files(folder):
    """Point clouds in the folder and its subfolders (e.g. train / val), alphabetical; generated folders skipped."""
    return sorted((f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in CLOUD_SUFFIXES
                   and not any(part.startswith("_") for part in f.relative_to(folder).parts[:-1])),
                  key=lambda f: (len(f.relative_to(folder).parts), str(f.relative_to(folder)).lower()))


def _recover_attempt(pending):
    """Recover the provider session ID from events already written to disk."""
    result = {**pending, "interrupted": True}
    path = Path(pending["log_file"])
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind in ("thread.started", "session") or (kind == "system" and event.get("subtype") == "init"):
                    session = event.get("thread_id") or event.get("sessionId") or event.get("session_id")
                    if session:
                        result["session_id"] = session
    return result


def run_prepared(run, cfg, log_file, log, stop, checkpoint, progress=None, state_lock=None):
    scene_id = run["scene_id"]
    harness = run.get("harness", "codex")
    state_lock = state_lock if state_lock is not None else nullcontext()
    with state_lock:
        batch_id = run.setdefault("batch_id", uuid.uuid4().hex)
        attempts = run.setdefault("attempts", [])
        if pending := run.get("active_attempt"):
            attempts.append(_recover_attempt(pending))
            run.pop("active_attempt")
        checkpoint()
    while not stop.exists():
        last = attempts[-1] if attempts else {}
        retry_at = run.get("retry_at")
        if retry_at:
            if progress:
                progress.update(harness, phase="quota wait", retry_at=retry_at, model=last.get("model"))
            while not stop.exists() and retry_at > time.time():
                time.sleep(min(2, max(0, retry_at - time.time())))
            if stop.exists():
                break
        status = _batch_phase(scene_id, batch_id, "resuming" if retry_at else "status")
        if status.get("completion"):
            _batch_phase(scene_id, batch_id, "end", summary=status.get("summary") or "Reconstruction finished.")
            with state_lock:
                run.pop("retry_at", None)
            return {**last, "status": "done", "completion": status["completion"], "retry_at": None}
        if status.get("status") == "stopped" and status.get("restart") is not True:
            return {**last, "status": "failed", "error": "ScanBIM run was stopped.", "retry_at": None}
        session_id = next((a["session_id"] for a in reversed(attempts) if a.get("session_id")), None)
        interrupted = threading.Event()
        attempt_cfg = {**cfg, "_batch_id": batch_id, "_quota_attempt": sum(bool(a.get("retry_at")) for a in attempts),
                       "_stop": stop, "_interrupted": interrupted,
                       "_continue": bool(status.get("run_id")), "_session_id": session_id if status.get("run_id") else None}
        if progress:
            progress.update(harness, phase="starting", events=0)
            attempt_cfg["_on_spawn"] = lambda: progress.update(harness, phase="running", started=time.monotonic())
            attempt_cfg["_progress_event"] = lambda event: progress.event(harness, event)
        attempt_log = log_file if not attempts and not log_file.exists() else log_file.with_suffix(
            f".{batch_id[:8]}.attempt-{len(attempts) + 1}.jsonl")
        with state_lock:
            run["active_attempt"] = {"log_file": str(attempt_log), "attempt": len(attempts) + 1}
            checkpoint()
        result = RUNNERS[harness](scene_id, attempt_cfg, attempt_log, log)
        result.update(run["active_attempt"])
        if interrupted.is_set() or stop.exists():
            result["interrupted"] = True
        with state_lock:
            run.pop("active_attempt")
            attempts.append(dict(result))
            if result.get("retry_at"):
                run["retry_at"] = result["retry_at"]
            else:
                run.pop("retry_at", None)
            checkpoint()
        status = _batch_phase(scene_id, batch_id)
        if status.get("model") and not result.get("model"):
            result["model"] = status["model"]
            result["model_source"] = "harness connection"
        if status.get("run_id"):
            _batch_phase(scene_id, batch_id, "report", report=result)
        retry_at = result.get("retry_at")
        # A scene marked for restart (status "stopped", restart True) still waits for the quota instead of failing.
        resumable = status.get("status") != "stopped" or status.get("restart") is True
        if retry_at and not status.get("completion") and resumable:
            with state_lock:
                attempts[-1] = dict(result)
                checkpoint()
            _batch_phase(scene_id, batch_id, "waiting", retry_at=retry_at)
            log(f"  {harness} quota reached; continuing at {time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(retry_at))}")
            continue
        transient = sum(1 for a in attempts if a.get("transient_error"))
        if (result.get("exit_code") and not status.get("completion") and status.get("run_id") and status.get("status") != "stopped"
                and not result.get("interrupted") and transient < TRANSIENT_RETRIES and (cause := _transient_error(attempt_log))):
            # A provider hiccup (e.g. DeepSeek streaming a tool call with invalid JSON) ends the harness process, not the
            # reconstruction: resume the same session on the same scene instead of recording a failed run.
            with state_lock:
                attempts[-1] = {**result, "transient_error": cause}
                checkpoint()
            log(f"  {harness} provider error ({cause}); resuming the same session, retry {transient + 1}/{TRANSIENT_RETRIES}")
            time.sleep(10)
            continue
        if result.get("interrupted") and not status.get("completion"):
            return None
        with state_lock:
            run.pop("retry_at", None)
            attempts[-1] = dict(result)
            checkpoint()
        complete = bool(status.get("completion"))
        _batch_phase(scene_id, batch_id, "end", summary=(status.get("summary") or "Reconstruction finished.") if complete else
                     f"{harness} exited without an accepted finish (exit {result['exit_code']}).")
        if not complete and not result.get("error"):
            result["error"] = (result.get("tool_startup_error") or result.get("last_scanbim_tool_error") or
                               ("Harness exited before connecting to the ScanBIM scene." if not status.get("run_id") else
                                "Harness exited before ScanBIM accepted finish."))
        return {**result, "status": "done" if complete else "failed", "completion": status.get("completion"),
                "retry_at": None}
    return None


TRANSIENT_RETRIES = 3
# Provider errors that end a harness process although the run itself is fine (seen in the stderr of the attempt).
TRANSIENT_PATTERNS = ("MALFORMED_RESPONSE", "tool input is invalid JSON")


def _transient_error(attempt_log):
    """The transient provider error in the tail of an attempt's stderr, or None."""
    path = Path(str(attempt_log) + ".stderr")
    try:
        with path.open("rb") as err:
            err.seek(max(0, path.stat().st_size - 32_768))
            tail = err.read().decode("utf-8", "replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        if any(p in line for p in TRANSIENT_PATTERNS):
            return line.strip()[:200]
    return None


def _run_succeeded(result):
    return result.get("status") == "done" if "status" in result else result.get("exit_code") == 0


class StopRequest:
    def __init__(self, folder):
        self.marker = folder / "STOP"
        self.interrupt = threading.Event()

    def exists(self):
        return self.interrupt.is_set() or self.marker.exists()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="python -m scanbim.batch")
    ap.add_argument("folder", nargs="?", default=None,
                    help="dataset folder (default: every folder in datasets_incoming that contains point clouds)")
    ap.add_argument("--prepare-only", action="store_true", help="convert clouds (labels stripped), do not start agents")
    ap.add_argument("--check", action="store_true", help="only read every cloud and report points, colours and labels")
    recovery = ap.add_mutually_exclusive_group()
    recovery.add_argument("--retry-failed", action="store_true", help="retry unsuccessful attempts on the existing scenes")
    recovery.add_argument("--rerun", metavar="BRIDGE", help="use fresh scenes for this bridge and archive its previous batch entries")
    args = ap.parse_args(argv)
    if args.folder is None:
        incoming = ROOT / "datasets_incoming"
        found = [d for d in sorted(incoming.iterdir()) if d.is_dir() and cloud_files(d)]
        # Only configured studies run unattended: a folder without batch.yaml would start with the defaults (one agent,
        # generic experiment id) and silently resume old, unrelated scenes. Such folders run only when named explicitly.
        folders = [d for d in found if (d / "batch.yaml").is_file()]
        for d in found:
            if d not in folders:
                print(f"Skipped {d.name}: no batch.yaml (run it explicitly: Batch.bat \"{d}\").", flush=True)
        if not folders:
            print(f"No dataset folder with batch.yaml and point clouds in {incoming}.")
            return 1
        code = 0
        for d in folders:
            if not args.rerun or any(bridge_name(f) == args.rerun for f in cloud_files(d)):
                code = max(code, main([str(d), *argv]))
        return code
    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        ap.error(f"Dataset directory does not exist: {folder}")
    if args.check:
        return _run_batch(args, folder, StopRequest(folder), Progress())

    # An OS-held lock is released even if the terminal is closed abruptly.
    with (folder / "batch_state.lock").open("a+b") as lock_file:
        try:
            if os.name == "nt":
                import msvcrt
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"Another batch owns {folder}.", flush=True)
            return 2
        stop = StopRequest(folder)
        handlers = {signal.SIGINT: signal.getsignal(signal.SIGINT)}
        if hasattr(signal, "SIGBREAK"):
            handlers[signal.SIGBREAK] = signal.getsignal(signal.SIGBREAK)
        try:
            for sig in handlers:
                signal.signal(sig, lambda *_: stop.interrupt.set())
            with Progress() as progress:
                return _run_batch(args, folder, stop, progress)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def _run_batch(args, folder, stop, progress):
    cfg = load_config(folder)
    dataset = folder.name
    prepared_dir = folder / "_prepared"
    logs = ROOT / "data" / "logs" / "batch"
    logs.mkdir(parents=True, exist_ok=True)
    state_path = folder / "batch_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"bridges": {}}
    def save():
        # Windows refuses the replace while another process (monitor, results export) has the file open: retry briefly
        pending = state_path.with_suffix(".tmp")
        text = json.dumps(state, indent=1)
        for attempt in range(SAVE_RETRIES):
            try:
                pending.write_text(text, encoding="utf-8")
                pending.replace(state_path)
                return
            except PermissionError:
                if attempt == SAVE_RETRIES - 1:
                    raise
                time.sleep(min(5.0, 0.2 * 2 ** attempt))

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        progress.log(line)
        with open(logs / "batch.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    files = cloud_files(folder)
    if args.rerun:
        files = [f for f in files if bridge_name(f) == args.rerun]
        if not files:
            log(f"{args.rerun}: bridge not found in {folder}")
            return 2
    if args.check:
        for f in files:
            try:
                pts, col, lab, info = read_cloud(f, cfg.get("label_field"))
                classes = {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))} if lab is not None else None
                log(f"OK {f.relative_to(folder)}: {len(pts):,} points, colour {'yes' if col is not None else 'no'}, "
                    f"labels {info['label_field'] or 'NONE'} {classes or ''}, extent {np.round(pts.max(0) - pts.min(0), 1).tolist()} m")
            except Exception as error:
                log(f"FAILED {f.relative_to(folder)}: {type(error).__name__}: {error}")
        return 0
    log(f"{len(files)} point cloud(s) in {folder}")
    if not args.prepare_only:
        if not studio_ready():
            log("Studio not reachable at http://127.0.0.1:8766 - start Start.bat first.")
            return 2
        catalog = _http("GET", "/api/harness/catalog")
        if not catalog.get("batch_quota_resume") or catalog.get("restart_required"):
            log("Restart Start.bat before running the updated batch.")
            return 2
        check_harnesses(cfg, log)
    lock = threading.RLock()

    def checkpoint():
        with lock:
            save()

    bridges = []
    for f in files:
        name = bridge_name(f)
        split = f.parent.relative_to(folder).as_posix() if f.parent != folder else "main"
        entry = state["bridges"].setdefault(name, {"file": str(f.relative_to(folder)), "split": split, "status": "pending", "runs": []})
        if args.rerun and not args.prepare_only and entry.get("prepared"):
            archive = {"archived_at": time.time(), "prepared": entry.pop("prepared")}
            entry.setdefault("archived_runs", []).append(archive)
            entry["status"] = "pending"
            save()
        if args.retry_failed and not args.prepare_only:
            for run in entry.get("prepared", []):
                result = run.get("result")
                if result and not _run_succeeded(result):
                    run.setdefault("previous_results", []).append({
                        "result": result, "batch_id": run.get("batch_id"), "attempts": run.get("attempts", [])})
                    for key in ("result", "batch_id", "attempts", "retry_at", "active_attempt"):
                        run.pop(key, None)
                    entry["status"] = "pending"
            save()
        bridges.append((name, f, entry))

    def finished(entry):
        return entry["status"] == "done" and all(_run_succeeded(r.get("result") or {}) for r in entry.get("prepared", []))

    def prepare_bridge(name, f, entry):
        """Convert, import and split one bridge into runs (once; the first agent that reaches it does the work)."""
        if "source_scene" not in entry and f.suffix.lower() in STREAMED and "agent_file" not in entry:
            # The Studio streams LAS block by block and keeps only xyz + rgb, so the LAS classification never reaches
            # the agent. Reading it here first would hold the whole cloud in memory (hundreds of millions of points).
            spec = probe(f)
            with lock:
                entry.update(agent_file=str(f), streamed_source=True, points=int(spec["count"]), label_field=None,
                             label_detection="not read: streamed import keeps xyz + rgb only", classes=0)
                save()
            log(f"{name}: {spec['count']:,} points ({spec['format']}), streamed import without labels")
        if "source_scene" not in entry and ("agent_file" not in entry or not Path(entry["agent_file"]).is_file()):
            log(f"{name}: reading cloud, separating labels")
            agent_file, gt = prepare_cloud(f, prepared_dir, cfg)
            with lock:
                entry.update(agent_file=str(agent_file), points=gt["points"], label_field=gt.get("label_field"),
                             label_detection=gt.get("label_detection"), classes=len(gt.get("classes") or {}))
                save()
            log(f"{name}: {gt['points']:,} points, labels: {gt.get('label_field') or 'none found'}")
        if args.prepare_only:
            return
        if "source_scene" not in entry:
            source_scene = import_cloud(entry["agent_file"], cfg["unit"], log)
            with lock:
                entry["source_scene"] = source_scene
                save()
            if not cfg.get("keep_prepared_cloud") and not entry.get("streamed_source"):
                Path(entry["agent_file"]).unlink(missing_ok=True)
        if not entry.get("prepared"):
            prepared = prepare_runs(entry["source_scene"], cfg, name)
            with lock:
                entry["prepared"] = prepared
                save()

    if args.prepare_only:
        for name, f, entry in bridges:
            if stop.exists():
                break
            if finished(entry):
                continue
            try:
                prepare_bridge(name, f, entry)
                entry["status"] = "prepared"
            except Exception as error:
                entry.update(status="failed", error=f"{type(error).__name__}: {error}")
                log(f"{name}: FAILED {entry['error']}")
            save()
    else:
        prep_lock = threading.Lock()
        unprepared = set()

        def ensure_bridge(name, f, entry):
            if entry.get("prepared"):
                return True
            with prep_lock:
                if stop.exists():
                    return False
                if name in unprepared:
                    return False
                try:
                    prepare_bridge(name, f, entry)
                except Exception as error:
                    unprepared.add(name)
                    with lock:
                        entry.update(status="failed", error=f"{type(error).__name__}: {error}")
                        save()
                    log(f"{name}: FAILED {entry['error']}")
                    return False
                with lock:
                    if entry["status"] != "running":
                        entry["status"] = "running"
                        entry.pop("error", None)
                        save()
                return True

        def agent_done(h):
            return sum(_run_succeeded(r.get("result") or {}) for _, _, e in bridges
                       for r in e.get("prepared", []) if r.get("harness", "codex") == h)

        def run_runs(name, h, runs):
            """Run one agent's runs on one bridge; False when the batch is paused."""
            for run in runs:
                if run.get("result"):
                    continue
                if stop.exists():
                    return False
                with lock:
                    entry = state["bridges"][name]
                    if entry["status"] != "running":
                        entry["status"] = "running"
                        entry.pop("error", None)
                        save()
                progress.update(h, bridge=name, phase="starting")
                log(f"{name}: {h} {run['configuration']} r{run.get('repetition')} on scene {run['scene_id']}")
                tries = 0
                while True:
                    try:
                        result = run_prepared(run, cfg, logs / f"{name}_{h}_{run['scene_id']}.jsonl", log, stop,
                                              checkpoint, progress, state_lock=lock)
                        break
                    except OSError as error:
                        # Studio busy (scene lock held by a long finish/IFC export) or briefly unreachable. The run is
                        # resumable: run_prepared first asks the scene, so a finished run is only recorded, not repeated.
                        tries += 1
                        if tries > SUPERVISION_RETRIES or stop.exists():
                            result = error
                            break
                        wait = min(600, 30 * 2 ** (tries - 1))
                        progress.update(h, phase="studio busy")
                        log(f"{name}: {h} Studio did not answer ({type(error).__name__}: {error}); "
                            f"retry {tries}/{SUPERVISION_RETRIES} in {wait} s")
                        until = time.time() + wait
                        while time.time() < until and not stop.exists():
                            time.sleep(2)
                    except Exception as error:
                        result = error
                        break
                if isinstance(result, Exception):
                    progress.update(h, phase="supervision error")
                    log(f"{name}: {h} could not be supervised: {type(result).__name__}: {result}")
                    continue
                if result is None:
                    progress.update(h, phase="paused")
                    return False
                with lock:
                    run["result"] = result
                    save()
                    done = agent_done(h)
                progress.update(h, phase=result["status"], model=result.get("model"), done=done)
                log(f"{name}: {h} finished {result}")
                export_soon()
            return True

        export_state = {"thread": None, "again": False}

        def export_soon():
            """data/results after every finished run (background, coalesced): the monitor only exports while no run is
            live, which never happens during a parallel batch, and a batch that stops early never reaches the end."""
            def work():
                while True:
                    try:
                        from ..evaluation.results_export import export
                        rows = export(ROOT / "data", ROOT / "datasets_incoming", log=lambda *a: None)
                        log(f"data/results updated: {len(rows)} reconstructions")
                    except Exception as error:  # noqa: BLE001 - the run result stands; the next run exports again
                        log(f"data/results not updated: {type(error).__name__}: {error}")
                    with lock:
                        if not export_state["again"]:
                            export_state["thread"] = None
                            return
                        export_state["again"] = False

            with lock:
                if export_state["thread"] is not None:
                    export_state["again"] = True
                    return
                export_state["thread"] = threading.Thread(target=work, daemon=True)
                export_state["thread"].start()

        def settle(entry):
            with lock:
                if entry.get("prepared") and all(r.get("result") for r in entry["prepared"]):
                    entry["status"] = "done" if all(_run_succeeded(r["result"]) for r in entry["prepared"]) else "failed"
                    save()

        def lane(harnesses):
            """Each agent works through the bridges at its own pace: a quota wait or a long run holds up only itself."""
            for name, f, entry in bridges:
                if stop.exists():
                    return
                # an unexpected error ends only this bridge for this agent, never the agent's whole queue
                try:
                    if finished(entry) or not ensure_bridge(name, f, entry):
                        continue
                except Exception as error:
                    log(f"{name}: {'/'.join(harnesses)} skipped this bridge: {type(error).__name__}: {error}")
                    continue
                for h in harnesses:
                    try:
                        if not run_runs(name, h, [r for r in entry["prepared"] if r.get("harness", "codex") == h]):
                            return
                    except Exception as error:
                        log(f"{name}: {h} FAILED {type(error).__name__}: {error}")
                try:
                    settle(entry)
                except Exception as error:
                    log(f"{name}: state not saved yet ({type(error).__name__}: {error}); the next save writes it")
            for h in harnesses:
                with lock:
                    completed = agent_done(h)
                phase = "all bridges done" if completed == runs_total else "queue ended with incomplete runs"
                progress.update(h, phase=phase, bridge="-")

        agents = list(dict.fromkeys(list(cfg["harnesses"]) + [r.get("harness", "codex") for _, _, e in bridges
                                                              for r in e.get("prepared", [])]))
        runs_per_bridge = len(cfg.get("configurations") or [1]) * int(cfg.get("repetitions") or 1)
        runs_total = len(bridges) * runs_per_bridge
        progress.reset({h: {"bridge": "-", "model": (cfg.get("models") or {}).get(h), "phase": "queued",
                            "total": runs_total, "done": agent_done(h)} for h in agents})
        lanes = [[h] for h in agents] if cfg.get("parallel") and len(agents) > 1 else [agents]
        threads = [threading.Thread(target=lane, args=(hs,), daemon=True) for hs in lanes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if (pending_export := export_state["thread"]) is not None:
            pending_export.join()
        for name, f, entry in bridges:
            settle(entry)
            incomplete = not entry.get("prepared") or not all(r.get("result") for r in entry["prepared"])
            if incomplete and name not in unprepared:
                entry["status"] = "paused" if stop.exists() else "failed"
        save()
    done = sum(1 for e in state["bridges"].values() if e["status"] == "done")
    if stop.exists():
        log(f"Batch paused: {done}/{len(state['bridges'])} bridges done. Restart the same batch to continue.")
        return 130
    log(f"Batch finished: {done}/{len(state['bridges'])} bridges done.")
    if not args.prepare_only:
        update_results(log)
    return int(any(e["status"] == "failed" for e in state["bridges"].values()))


def update_results(log):
    """data/results: final IFC + mesh + pairs of the new runs and their RQ1 table (Evaluation.bat update)."""
    try:
        from ..evaluation import icc
        from ..evaluation.results_export import export
        rows = export(ROOT / "data", ROOT / "datasets_incoming", log=lambda *a: None)
        log(f"data/results updated: {len(rows)} reconstructions")
        if icc.default_icc() is None:
            log("icc_cli not found: RQ1 table not updated (Evaluation.bat rmse after installing it)")
            return
        for folder in sorted(p.parent for p in (ROOT / "data" / "results").glob("*/c2m/pairs.csv")):
            icc.main([str(folder)])
        log("RQ1 table (icc_subsets.csv) updated")
    except Exception as error:  # noqa: BLE001 - the batch result stands; the monitor retries the export
        log(f"data/results not updated: {type(error).__name__}: {error}")


if __name__ == "__main__":
    sys.exit(main())
