"""Batch input: labels are separated from the agent cloud for every supported format."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from scanbim.evaluation.io import read_ply
from scanbim.batch import runner as batch
from scanbim.batch.quota import QuotaSignal


def _cloud(n=500, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-5, 5, (n, 3))
    rgb = rng.integers(0, 256, (n, 3))
    lab = rng.integers(0, 9, n)
    return xyz, rgb, lab


def test_text_cloud_last_column_is_label(tmp_path):
    xyz, rgb, lab = _cloud()
    np.savetxt(tmp_path / "bridge_a.txt", np.column_stack([xyz, rgb, lab]), fmt="%.6f %.6f %.6f %d %d %d %d")
    p, c, l, info = batch.read_cloud(tmp_path / "bridge_a.txt")
    assert np.allclose(p, xyz, atol=1e-6) and (c == rgb).all() and (l == lab).all()
    assert info["label_detection"].startswith("last integer column")


def test_binary_ply_and_pcd_named_label_fields(tmp_path):
    xyz, rgb, lab = _cloud(seed=1)
    data = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("class", "<i4")])
    data["x"], data["y"], data["z"] = xyz.T
    data["red"], data["green"], data["blue"] = rgb.T
    data["class"] = lab
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int class\nend_header\n" % len(xyz))
    (tmp_path / "b.ply").write_bytes(header.encode() + data.tobytes())
    _, c, l, info = batch.read_cloud(tmp_path / "b.ply")
    assert info["label_field"] == "class" and (l == lab).all() and (c == rgb).all()
    pcd = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("label", "<u4")])
    pcd["x"], pcd["y"], pcd["z"] = xyz.T
    pcd["label"] = lab
    head = ("VERSION .7\nFIELDS x y z label\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\n"
            "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n" % (len(xyz), len(xyz)))
    (tmp_path / "c.pcd").write_bytes(head.encode() + pcd.tobytes())
    _, c, l, info = batch.read_cloud(tmp_path / "c.pcd")
    assert c is None and info["label_field"] == "label" and (l == lab).all()


def test_prepare_writes_label_free_agent_cloud_and_reports_classes(tmp_path):
    xyz, rgb, lab = _cloud(seed=2)
    np.savetxt(tmp_path / "Bridge 7.txt", np.column_stack([xyz, rgb, lab]), fmt="%.6f %.6f %.6f %d %d %d %d", header="x y z r g b label", comments="")
    agent, gt = batch.prepare_cloud(tmp_path / "Bridge 7.txt", tmp_path / "work", {"class_names": {1: "pier"}})
    points, colors = read_ply(agent)
    assert agent.name == "Bridge_7.ply" and len(points) == len(xyz) and colors is not None
    assert b"label" not in agent.read_bytes()[:400]                       # the agent never sees labels
    assert gt["classes"][1]["name"] == "pier" and gt["label_field"] == "label"
    assert sorted(p.name for p in tmp_path.rglob("*.npz")) == []          # labels are not stored anywhere


def test_ply_with_separate_point_color_label_elements(tmp_path):
    """SemanticBridge MLS layout: element points (xyz), element color (rgb), element label."""
    xyz, rgb, lab = _cloud(seed=3)
    n = len(xyz)
    header = (f"ply\nformat binary_little_endian 1.0\nelement points {n}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element color {n}\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element label {n}\nproperty uchar label\nend_header\n")
    body = xyz.astype("<f4").tobytes() + rgb.astype("u1").tobytes() + lab.astype("u1").tobytes()
    (tmp_path / "mls.ply").write_bytes(header.encode() + body)
    p, c, l, info = batch.read_cloud(tmp_path / "mls.ply")
    assert np.allclose(p, xyz, atol=1e-5) and (c == rgb).all() and (l == lab).all() and info["label_field"] == "label"


def test_cloud_files_include_subfolders_but_skip_generated(tmp_path):
    for rel in ("a.ply", "val/b.ply", "_prepared/c.ply", "notes.txt.bak"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert [f.relative_to(tmp_path).as_posix() for f in batch.cloud_files(tmp_path)] == ["a.ply", "val/b.ply"]


@pytest.mark.parametrize("event", [
    {"type": "turn.failed", "error": {"message": '{"error":{"code":"usage_limit_reached","resets_at":2000000000}}'}},
    {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 2000000000}},
    {"type": "final", "reason": {"kind": "error", "code": "ACCOUNT_QUOTA", "retryAfter": 30}},
])
def test_provider_quota_events_are_retryable(event, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1999999000)
    signal = QuotaSignal()
    signal.event(event)
    assert signal.retry_at(0) > time.time()
    assert signal.retry_at(0) == (1999999035 if event["type"] == "final" else 2000000005)


@pytest.mark.parametrize("event", [
    {"type": "turn.failed", "error": {"message": "model_not_found"}},
    {"type": "error", "error": {"code": "insufficient_quota", "status": 429}},
    {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed_warning", "resetsAt": 2000000000}},
    {"type": "item.completed", "item": {"text": "usage limit reached"}},
])
def test_quota_only_retries_temporary_provider_failures(event):
    signal = QuotaSignal()
    signal.event(event)
    assert signal.retry_at(0) is None


def test_claude_uses_blocked_window_and_ignores_stale_text(monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    signal = QuotaSignal()
    signal.event({"type": "rate_limit_event", "rate_limit_info": {
        "status": "rejected", "resetsAt": now + 1200,
        "unifiedWindows": {
            "five_hour": {"status": "rejected", "resetsAt": now + 1200},
            "seven_day": {"status": "allowed", "resetsAt": now + 86400},
        }}})
    signal.event({"type": "result", "subtype": "success", "is_error": True,
                  "result": "You've hit your 5-hour limit. Resets 2:10pm (Europe/Berlin)"})
    assert signal.retry_at(0) == now + 1205


def test_interrupted_attempt_resumes_provider_session_from_log(tmp_path, monkeypatch):
    previous = tmp_path / "previous.jsonl"
    previous.write_text('{"type":"thread.started","thread_id":"saved-thread"}\n{"type":', encoding="utf-8")
    run = {"scene_id": "bridge", "harness": "codex", "active_attempt": {
        "attempt": 1, "log_file": str(previous)}}
    status = {"run_id": "research-run", "status": "running"}
    monkeypatch.setattr(batch, "_batch_phase", lambda *args, **fields: status)

    def cli(scene, cfg, log_file, report):
        assert cfg["_continue"] and cfg["_session_id"] == "saved-thread"
        assert run["active_attempt"]["attempt"] == 2
        status["completion"] = "complete"
        return {"exit_code": 0, "session_id": "saved-thread", "retry_at": None}

    monkeypatch.setitem(batch.RUNNERS, "codex", cli)
    outcome = batch.run_prepared(run, {}, tmp_path / "log.jsonl", lambda line: None,
                                 tmp_path / "STOP", lambda: None)
    assert outcome["status"] == "done"
    assert "active_attempt" not in run and run["attempts"][0]["interrupted"]


def test_quota_wait_survives_stop_and_resumes_same_run(tmp_path, monkeypatch):
    stop = tmp_path / "STOP"
    run = {"scene_id": "bridge", "harness": "codex"}
    log = tmp_path / "log.jsonl"
    phases, launches = [], []
    status = {"run_id": "research-run", "status": "running"}

    def studio(scene_id, batch_id, phase="status", **fields):
        assert scene_id == "bridge" and batch_id == run["batch_id"]
        phases.append(phase)
        if phase == "waiting":
            stop.touch()
        return status

    def cli(scene_id, cfg, log_file, report):
        launches.append((cfg, log_file))
        if len(launches) == 1:
            return {"exit_code": 1, "session_id": "provider-thread", "retry_at": time.time() - 1}
        status["completion"] = "complete"
        return {"exit_code": 0, "session_id": "provider-thread", "retry_at": None}

    monkeypatch.setattr(batch, "_batch_phase", studio)
    monkeypatch.setitem(batch.RUNNERS, "codex", cli)
    assert batch.run_prepared(run, {}, log, lambda line: None, stop, lambda: None) is None
    assert run["retry_at"] and "result" not in run and phases[-1] == "waiting"
    stop.unlink()
    outcome = batch.run_prepared(run, {}, log, lambda line: None, stop, lambda: None)
    assert outcome["status"] == "done" and phases[-1] == "end"
    assert phases.count("resuming") == 1 and len(run["attempts"]) == 2
    assert launches[1][0]["_session_id"] == "provider-thread"
    assert launches[0][0]["_batch_id"] == launches[1][0]["_batch_id"]
    assert launches[0][1] != launches[1][1]


def test_stream_classifies_stderr_and_stops_a_silent_process(tmp_path):
    cfg = {"max_runtime_s": 5}
    script = "import sys; print('dsh: ACCOUNT_QUOTA', file=sys.stderr); sys.exit(1)"
    code, _, retry_at = batch._stream([sys.executable, "-c", script], tmp_path, {}, cfg,
                                     tmp_path / "quota.jsonl", lambda line: None, lambda event: None)
    assert code == 1 and retry_at > time.time()
    code, duration, retry_at = batch._stream([sys.executable, "-c", "import time; time.sleep(10)"],
                                            tmp_path, {}, {"max_runtime_s": None, "safety_timeout_h": 0.2 / 3600}, tmp_path / "silent.jsonl",
                                            lambda line: None, lambda event: None)
    assert code and duration < 5 and retry_at is None


def test_stop_marker_interrupts_running_harness(tmp_path):
    import threading

    stop = tmp_path / "STOP"
    interrupted = threading.Event()
    cfg = {"max_runtime_s": None, "_stop": stop, "_interrupted": interrupted}
    script = "import time; print('{}', flush=True); time.sleep(10)"
    code, duration, retry_at = batch._stream(
        [sys.executable, "-c", script], tmp_path, {}, cfg,
        tmp_path / "paused.jsonl", lambda line: None, lambda event: stop.touch())
    assert code and duration < 5 and interrupted.is_set() and retry_at is None


def test_parallel_batch_advances_other_agents_during_quota_wait(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    folder = tmp_path / "bridges"
    folder.mkdir()
    for name in ("bridge_01_fr_blk", "bridge_02_fr_blk"):
        (folder / f"{name}.ply").touch()
    harnesses = ["dsh", "claude-code", "codex"]
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "load_config", lambda folder: {
        **batch.DEFAULTS, "harnesses": harnesses, "parallel": True, "keep_prepared_cloud": True})
    monkeypatch.setattr(batch, "studio_ready", lambda: True)
    monkeypatch.setattr(batch, "_http", lambda *args: {"batch_quota_resume": True})
    monkeypatch.setattr(batch, "check_harnesses", lambda *args: None)
    monkeypatch.setattr(batch, "prepare_cloud", lambda path, *args: (path, {"points": 1}))
    monkeypatch.setattr(batch, "import_cloud", lambda path, *args: Path(path).stem)
    prepared = []

    def prepare(scene, cfg, name):
        prepared.append(name)
        return [{"scene_id": f"{scene}_{h}", "harness": h, "configuration": "A0_full_agent",
                 "repetition": 1} for h in harnesses]

    monkeypatch.setattr(batch, "prepare_runs", prepare)
    claude_waiting = threading.Event()
    advanced = {h: threading.Event() for h in ("dsh", "codex")}

    def run(run, cfg, log_file, log, stop, checkpoint, progress, state_lock):
        harness = run["harness"]
        first = run["scene_id"].startswith("bridge_01")
        if harness == "claude-code" and first:
            progress.update(harness, phase="quota wait", retry_at=time.time() + 60)
            claude_waiting.set()
            assert all(event.wait(5) for event in advanced.values())
        elif not first and harness in advanced:
            assert claude_waiting.wait(5)
            advanced[harness].set()
        return {"status": "done"}

    monkeypatch.setattr(batch, "run_prepared", run)
    args = SimpleNamespace(rerun=None, retry_failed=False, check=False, prepare_only=False)
    assert batch._run_batch(args, folder, batch.StopRequest(folder), batch.Progress()) == 0
    state = json.loads((folder / "batch_state.json").read_text(encoding="utf-8"))
    assert prepared == ["bridge_01_fr_blk", "bridge_02_fr_blk"]
    assert all(e["status"] == "done" for e in state["bridges"].values())


def test_codex_resume_keeps_model_and_session_in_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "_workspace", lambda scene: tmp_path)
    monkeypatch.setattr(batch, "codex_exe", lambda: "codex.exe")
    monkeypatch.setattr(batch, "codex_foreign_mcp", lambda: [])
    monkeypatch.setattr(batch, "codex_default_model", lambda: "configured-model")
    sent = []

    def http(method, path, body=None, timeout=None):
        if path.endswith("/harness/batch"):
            assert body["batch_id"] == "a" * 32
            return {"run_id": "current-run"}
        sent.append(body)
        return {"recorded": True}

    def stream(cmd, cwd, env, cfg, log_file, log, on):
        assert cmd[:3] == ["codex.exe", "exec", "resume"]
        assert cmd[cmd.index("-m") + 1] == "configured-model"
        assert "features.code_mode_host=true" in cmd and "features.code_mode_host=false" not in cmd
        assert "mcp_servers.scanbim.required=true" in cmd
        assert "mcp_servers.scanbim.enabled=true" in cmd and "mcp_servers.scanbim.disabled_tools=[]" in cmd
        assert 'mcp_servers.scanbim.default_tools_approval_mode="approve"' in cmd
        assert "features.shell_tool=false" in cmd
        assert cmd[-2] == "same-session"
        on({"type": "thread.started", "thread_id": "same-session"})
        on({"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "scanbim",
            "tool": "scanbim_connect", "status": "failed", "error": {"message": "requires approval"}}})
        on({"type": "turn.completed", "usage": {"input_tokens": 150, "cached_input_tokens": 50}})
        return 0, 1, None

    monkeypatch.setattr(batch, "_http", http)
    monkeypatch.setattr(batch, "_stream", stream)
    result = batch.run_codex("bridge", {"max_steps": None, "_session_id": "same-session", "_batch_id": "a" * 32},
                             tmp_path / "codex.jsonl", lambda line: None)
    assert result["model"] == sent[0]["model"] == "configured-model"
    assert result["last_scanbim_tool_error"] == "scanbim_connect: requires approval"
    assert sent[0]["model_source"] == "configuration" and sent[0]["run_id"] == "current-run"
    assert sent[0]["usage"]["inputTokens"] == 100
    assert sent[0]["scope"] == "cli_turn"


def test_batch_continues_with_next_bridge_after_first_one(tmp_path, monkeypatch):
    """Regression: the run-group helper once shadowed the _prepared folder, so every bridge after the first failed."""
    folder = tmp_path / "dataset"
    folder.mkdir()
    for name in ("bridge_a.ply", "bridge_b.ply"):
        (folder / name).write_bytes(b"")
    prepared_dirs = []

    def prepare(path, work, cfg):
        prepared_dirs.append(work)
        return work / path.name, {"points": 1}

    class QuietProgress:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "studio_ready", lambda: True)
    monkeypatch.setattr(batch, "_http", lambda *args, **kwargs: {"batch_quota_resume": True})
    monkeypatch.setattr(batch, "check_harnesses", lambda cfg, log: None)
    monkeypatch.setattr(batch, "prepare_cloud", prepare)
    monkeypatch.setattr(batch, "import_cloud", lambda path, unit, log: f"source-{Path(path).stem}")
    monkeypatch.setattr(batch, "prepare_runs", lambda scene, cfg, name: [{"scene_id": f"{scene}-run", "harness": "codex", "configuration": "A0", "repetition": 1}])
    monkeypatch.setattr(batch, "run_prepared", lambda run, *args, **kwargs: {"status": "done", "exit_code": 0})
    args = type("Args", (), {"rerun": None, "check": False, "prepare_only": False, "retry_failed": False})()
    assert batch._run_batch(args, folder, batch.StopRequest(folder), QuietProgress()) == 0
    assert prepared_dirs == [folder / "_prepared"] * 2
    state = json.loads((folder / "batch_state.json").read_text(encoding="utf-8"))
    assert [entry["status"] for entry in state["bridges"].values()] == ["done", "done"]


def test_transient_provider_error_is_recognised_in_the_attempt_stderr(tmp_path):
    from scanbim.batch.runner import _transient_error
    log = tmp_path / "run.jsonl"
    (tmp_path / "run.jsonl.stderr").write_text("[llm] model listing loaded 2 model(s)\n"
                                               "dsh: MALFORMED_RESPONSE: DeepSeek Messages stream: tool input is invalid JSON\n", encoding="utf-8")
    assert "MALFORMED_RESPONSE" in _transient_error(log)
    (tmp_path / "run.jsonl.stderr").write_text("dsh: unrelated failure\n", encoding="utf-8")
    assert _transient_error(log) is None
    assert _transient_error(tmp_path / "missing.jsonl") is None
