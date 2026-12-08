from scanbim.science.clock import ActiveClock


def test_provider_waits_are_removed_from_the_time_axis():
    j = [{"tool": "agent_start", "time": 100.0}, {"tool": "detect_planes", "time": 160.0},
         {"tool": "batch_attempt", "time": 170.0}, {"tool": "batch_waiting", "time": 175.0},
         {"tool": "batch_resuming", "time": 3775.0}, {"tool": "model_plane", "time": 3800.0},
         {"tool": "agent_end", "time": 3810.0}]
    c = ActiveClock(j)
    assert c.waited_total == 3605.0                 # 170 -> 175 (failed attempt) + 175 -> 3775 (quota wait)
    assert c.duration == 3810.0 - 100.0 - 3605.0
    assert c(160.0) == 60.0 and c(3000.0) == 70.0   # inside the wait the clock stands still
    assert c(3800.0) == 95.0


def test_long_tool_calls_stay_work():
    c = ActiveClock([{"tool": "agent_start", "time": 0.0}, {"tool": "section_stack", "time": 900.0}])
    assert c.waited_total == 0.0 and c.duration == 900.0
