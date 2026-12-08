import numpy as np

from scanbim.model import Scene


def _scene(folder):
    pts = np.zeros((10, 3)); cols = np.zeros((10, 3), np.uint8)
    return Scene(folder, pts, cols)


def test_journal_is_counted_not_held_and_sequence_survives_reload(tmp_path):
    s = _scene(tmp_path / "s")
    for i in range(3):
        s.event("note", {"i": i}, {"ok": True})
    assert s.event_count == 3 and not hasattr(s, "_events")
    assert [e["seq"] for e in s.events] == [1, 2, 3]
    reloaded = _scene(tmp_path / "s")            # e.g. after a Studio restart
    assert reloaded._event_count is None         # nothing read yet
    assert reloaded.public()["event_count"] == 3
    assert reloaded.event(tool="note", args={}, result={})["seq"] == 4
    assert reloaded.event_at(2)["args"] == {"i": 1}
    assert reloaded.event_at(5) is None and reloaded.event_at(0) is None


def test_equal_snapshots_share_one_object_when_read(tmp_path):
    s = _scene(tmp_path / "s")
    s.event("a", {}, {}); s.event("b", {}, {})
    first, second = s.events
    assert first["snapshot"]["elements"] is second["snapshot"]["elements"]
