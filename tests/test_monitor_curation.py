from scanbim.monitor.curation import classify


def _index():
    base = {"bridge": "bridge_1", "multi_agent": True, "experiment_id": "exp", "configuration": "A0", "repetition": 1,
            "attempts": [{}], "result": {"status": "done", "completion": "partial"}}
    return {"s_primary": {**base, "current": True, "harness": "claude-code"},
            "s_old": {**base, "current": False, "harness": "dsh", "archive_reason": "batch died"},
            "s_single": {**base, "current": True, "harness": "codex", "multi_agent": False}}


def test_resumed_run_is_merged_and_archived_attempt_superseded():
    seq = r"C:\x\data\research\repositories\exp--A0-claude-code"
    runs = [
        {"run_id": "a", "scene_id": "s_primary", "t0": 1, "status": "interrupted by provider quota", "repository": seq},
        {"run_id": "b", "scene_id": "s_primary", "t0": 2, "status": "partial", "repository": r"C:\x\data"},
        {"run_id": "c", "scene_id": "s_old", "t0": 0, "status": "not closed", "repository": None},
        {"run_id": "d", "scene_id": "s_single", "t0": 3, "status": "completed", "repository": None},
        {"run_id": "e", "scene_id": "s_free", "t0": 4, "status": "ended", "repository": None},
    ]
    cur = classify(runs, _index())
    assert cur["a"]["role"] == "study" and cur["a"]["parts"] == ["a", "b"] and cur["a"]["include"]
    assert cur["b"]["role"] == "continuation" and cur["b"]["primary"] == "a"
    # the shared-repository deviation of the resumed part is carried by the logical run
    assert "shared_repository" in cur["b"]["flags"] and "shared_repository" in cur["a"]["flags"]
    assert "quota_interrupted" in cur["a"]["flags"]
    assert cur["c"]["role"] == "superseded" and "batch died" in cur["c"]["reason"]
    assert cur["d"]["role"] == "standalone" and not cur["d"]["include"]
    assert cur["e"]["role"] == "exploratory"


def test_manual_override():
    runs = [{"run_id": "e", "scene_id": "s_free", "t0": 4, "status": "ended", "repository": None}]
    cur = classify(runs, {}, {"runs": {"e": {"role": "superseded", "note": "test run"}}})
    assert cur["e"]["role"] == "superseded" and cur["e"]["note"] == "test run"
