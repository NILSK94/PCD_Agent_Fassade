"""Run one headless Codex session on a loaded scene (no interactive Codex window needed).

    python -m scanbim.codex_headless <scene_id> [--model NAME] [--max-steps N]

The Studio must be running (Start.bat). Codex is started with ``codex exec`` in an empty working folder and gets
ONLY the ScanBIM MCP server: no shell, browser, web search or other MCP servers, so it can act only through the
laboratory tools. Its JSON event stream is written to data/logs/codex/<scene_id>-<time>.jsonl and its token usage
is forwarded to the research log of the run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIO = "http://127.0.0.1:8766"
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# Codex features switched off so that the agent only has the ScanBIM tools.
DISABLED_FEATURES = ("shell_tool", "unified_exec", "browser_use", "browser_use_external", "computer_use",
                     "image_generation", "view_image", "multi_agent", "apps", "plugins")


def studio(method, path, body=None, timeout=60):
    req = urllib.request.Request(STUDIO + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-ScanBIM-Client": "studio"})
    with LOCAL_HTTP.open(req, timeout=timeout) as response:
        return json.loads(response.read() or b"null")


def codex_exe():
    """Newest installed Codex CLI (PATH, Codex app on Windows) or SCANBIM_CODEX_EXE."""
    if os.environ.get("SCANBIM_CODEX_EXE"):
        return str(Path(os.environ["SCANBIM_CODEX_EXE"]).expanduser().resolve())
    candidates = [Path(p) for p in filter(None, [shutil.which("codex")])]
    if os.name == "nt":
        candidates += Path(os.environ.get("ProgramFiles", r"C:\Program Files"), "WindowsApps").glob("OpenAI.Codex_*/app/resources/codex.exe")
        candidates += (Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "OpenAI" / "Codex" / "bin").glob("**/codex.exe")
    best = (None, ())
    for exe in dict.fromkeys(candidates):
        try:
            out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
        version = tuple(int(x) for x in m.groups()) if m else ()
        if version > best[1]:
            best = (str(exe), version)
    return best[0] or "codex"


def default_model():
    """Model from the user's Codex config (~/.codex/config.toml), recorded with the run."""
    try:
        with (Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml").open("rb") as f:
            return tomllib.load(f).get("model")
    except (OSError, ValueError):
        return None


def other_mcp_servers(exe):
    """MCP servers from the user's global Codex config; they are switched off for this run."""
    try:
        r = subprocess.run([exe, "-c", "features.plugins=false", "mcp", "list", "--json"], capture_output=True,
                           text=True, encoding="utf-8", timeout=60)
        return [x["name"] for x in json.loads(r.stdout) if x.get("name") != "scanbim"]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def command(exe, scene_id, prompt, model, workspace):
    py = sys.executable.replace("\\", "/")
    args = json.dumps(["-m", "scanbim.mcp_server", "--harness", "codex"] + (["--model", model] if model else []))
    env = {"PYTHONPATH": str(ROOT).replace("\\", "/"), "PYTHONIOENCODING": "utf-8", "SCANBIM_SCENE": scene_id}
    env_config = "{" + ", ".join(f"{k}={json.dumps(v)}" for k, v in env.items()) + "}"
    cmd = [exe, "exec", "-C", str(workspace), "--json", "--skip-git-repo-check",
           "-c", 'sandbox_mode="read-only"', "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
           *[x for f in DISABLED_FEATURES for x in ("-c", f"features.{f}=false")],
           "-c", "features.code_mode_host=true",
           "-c", f'mcp_servers.scanbim.command="{py}"', "-c", f"mcp_servers.scanbim.args={args}",
           "-c", f"mcp_servers.scanbim.env={env_config}",
           "-c", "mcp_servers.scanbim.enabled=true", "-c", "mcp_servers.scanbim.required=true",
           "-c", 'mcp_servers.scanbim.default_tools_approval_mode="approve"',
           "-c", "mcp_servers.scanbim.tool_timeout_sec=3600", "-c", "mcp_servers.scanbim.startup_timeout_sec=60",
           *[x for name in other_mcp_servers(exe) for x in ("-c", f"mcp_servers.{name}.enabled=false")]]
    return cmd + (["-m", model] if model else []) + [prompt]


def forward_usage(scene_id, model, usage, turn):
    """Token usage of one Codex turn -> research log of the active run (best effort)."""
    try:
        run_id = ((studio("GET", f"/api/scenes/{scene_id}/research") or {}).get("active_run") or {}).get("run_id")
        if not run_id:
            return
        cached = usage.get("cached_input_tokens") or 0
        studio("POST", f"/api/scenes/{scene_id}/research/llm", {
            "run_id": run_id, "provider": "codex", "model": model, "model_source": "configuration" if model else None,
            "scope": "cli_turn", "time": time.time(), "usage": {
                "inputTokens": max(0, usage["input_tokens"] - cached) if usage.get("input_tokens") is not None else None,
                "cacheReadTokens": usage.get("cached_input_tokens"), "outputTokens": usage.get("output_tokens"),
                "reasoningTokens": usage.get("reasoning_output_tokens")}})
    except (OSError, ValueError) as error:
        print(f"(token usage of turn {turn} not recorded: {error})", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m scanbim.codex_headless")
    ap.add_argument("scene_id", help="scene ID from the Studio (shown in the 'Start investigation' task)")
    ap.add_argument("--model", default=None, help="Codex model; default: the model in ~/.codex/config.toml")
    ap.add_argument("--max-steps", type=int, default=None, help="optional step budget (1..180)")
    args = ap.parse_args(argv)

    from .research.scenes import prompt_for
    prompt = prompt_for(args.scene_id, args.max_steps)
    model = args.model or default_model()
    exe = codex_exe()
    workspace = ROOT / "data" / "runtime" / "agent-workspaces" / args.scene_id   # empty: no project files in reach
    workspace.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "data" / "logs" / "codex"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{args.scene_id}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"

    env = dict(os.environ)
    if os.name == "nt" and (Path(exe).parent / "codex-code-mode-host.exe").is_file():
        env["PATH"] = str(Path(exe).parent) + os.pathsep + env.get("PATH", "")
    print(f"Codex: {exe} | model: {model or 'Codex default'} | log: {log_file}")
    turns = 0
    with log_file.open("w", encoding="utf-8") as log, subprocess.Popen(
            command(exe, args.scene_id, prompt, model, workspace), cwd=workspace, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            try:
                event = json.loads(line)
            except ValueError:
                print(line.rstrip())
                continue
            kind = event.get("type") if isinstance(event, dict) else None
            if kind == "turn.completed":
                turns += 1
                if event.get("usage"):
                    forward_usage(args.scene_id, model, event["usage"], turns)
            elif kind in ("turn.failed", "error"):
                print("Codex error:", event.get("error") or event.get("message"))
            elif kind == "item.completed" and (event.get("item") or {}).get("type") == "mcp_tool_call":
                item = event["item"]
                print(f"  {item.get('tool')}: {item.get('status')}")
    print(f"Codex finished (exit code {proc.returncode}, {turns} turns). Result and IFC: see the Studio.")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
