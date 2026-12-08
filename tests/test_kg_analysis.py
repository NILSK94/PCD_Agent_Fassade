from scanbim.monitor.kg_analysis import _gauss_calls, _patterns, crosslink_audit


def test_gauss_call_parsing():
    code = "from scipy.ndimage import gaussian_filter1d\n" \
           "score=gaussian_filter1d(np.sum(np.minimum(occ,4),axis=1).astype(float),1.9)\n" \
           "i=find_peaks(score,distance=4)[0]\n" \
           "h=gaussian_filter(h.astype(float), sigma=0.9)\n"
    calls = [c for c in _gauss_calls(code) if "import" not in c["line"]]
    assert [(c["dim"], c["sigma"]) for c in calls] == [("1D", 1.9), ("nD", 0.9)]
    assert calls[0]["capped_occupancy"] and calls[0]["peaks_after"]


def test_crosslink_audit_kinds():
    def tool(run, cross):
        return {"run": run, "harness": "codex", "primary": "statistics_histogram", "cross": cross}
    # run A: 8 tools share the same copied helper -> run preamble; one keyword link; one algorithmic link
    tools = [tool("A", [("surface_reconstruction", ["faces"])]) for _ in range(8)]
    tools.append(tool("B", [("structural_interpretation", ["deck"]), ("curve_fitting", ["polyfit"])]))
    audit = crosslink_audit(tools)
    assert audit["total"] == {"run preamble": 8, "keyword": 1, "algorithmic": 1}
    assert tools[-1]["sig_clean"] == {"statistics_histogram", "curve_fitting"}
    assert _patterns("code patterns ['astype', 'iter_point_blocks']") == ["astype", "iter_point_blocks"]


def _tool(lane, order, label="deck edge profile", sig=("profile_detection",)):
    h, _, exp = lane.partition("|")
    return {"harness": h, "lane": lane, "experiment": exp or "study", "order": order, "label": label, "bridge": f"b{order}",
            "sig_clean": set(sig), "tokens": set(label.split()), "primary": sig[0]}


def test_reinvention_counts_only_earlier_bridges_of_the_same_study():
    from scanbim.monitor.kg_analysis import reinvention_section
    # every study starts its own tool repository: a look-alike from another study was not callable
    tools = [_tool("codex|mls", 1), _tool("codex|tls", 1), _tool("codex|tls", 2)]
    rows = reinvention_section(tools)["rows"]
    assert rows["codex"]["eligible"] == 1          # only the TLS tool on bridge #2; both first bridges are excluded
    assert rows["codex"]["reinvented_own"] == 1    # ... and it re-creates the TLS tool of bridge #1, not the MLS one
    rows = reinvention_section([_tool("codex|mls", 1), _tool("codex|tls", 1)])["rows"]
    assert rows["codex"]["reinvented_own"] == 0


def test_repertoire_has_one_sequence_per_agent_and_study():
    from scanbim.monitor.kg_analysis import repertoire_section
    sec = repertoire_section([_tool("dsh|semanticbridge_mls", 1), _tool("dsh|semanticbridge_mls", 2, sig=("plane_detection",)),
                              _tool("dsh|semanticbridge_tls", 1)])
    assert set(sec["agents"]) == {"dsh|semanticbridge_mls", "dsh|semanticbridge_tls"}
    assert [s["order"] for s in sec["agents"]["dsh|semanticbridge_tls"]["series"]] == [1]
    assert sec["agents"]["dsh|semanticbridge_tls"]["label"] == "DeepSeek Harness · TLS"


def test_reinvention_ignores_tools_made_on_the_shared_repository():
    from scanbim.monitor.kg_analysis import reinvention_section
    # bridge #2 ran on the shared interactive repository: the agent's own bridge-#1 tool was not loaded there
    tools = [_tool("dsh", 1), {**_tool("dsh", 2), "shared_repo": True}, _tool("dsh", 3)]
    rows = reinvention_section(tools)["rows"]["dsh"]
    assert rows["eligible"] == 1 and rows["reinvented_own"] == 1 and rows["excluded_shared_repo"] == 1
    # a shared-repository tool never entered the sequential repository, so it cannot be the re-invented original
    tools = [{**_tool("dsh", 1), "shared_repo": True}, _tool("dsh", 2)]
    assert reinvention_section(tools)["rows"]["dsh"]["reinvented_own"] == 0


def test_bias_corrected_cramers_v():
    from scanbim.monitor.kg_analysis import _cramers_v_bc
    assert _cramers_v_bc([1, 1, 2, 2] * 10, ["a", "a", "b", "b"] * 10) > 0.9
    assert _cramers_v_bc([1, 2] * 20, ["a", "a", "b", "b"] * 10) < 0.1
    assert _cramers_v_bc([1, 1], ["a", "b"]) is None


def test_curation_records_the_repository_of_each_part():
    from scanbim.monitor.curation import classify
    index = {"s1": {"bridge": "b1", "current": True, "experiment_id": "exp", "harness": "dsh", "multi_agent": True, "attempts": []}}
    runs = [{"run_id": "p", "scene_id": "s1", "t0": 1, "status": "not closed", "repository": "C:/x/data/research/repositories/exp-dsh"},
            {"run_id": "c", "scene_id": "s1", "t0": 2, "status": "ended", "repository": "C:/x/data"}]
    out = classify(runs, index)
    assert out["p"]["repository_kind"] == "sequential" and out["c"]["repository_kind"] == "shared"
    assert "shared_repository" in out["p"]["flags"]      # the logical run is affected, the part itself stays 'sequential'


def test_lane_learning_merges_continuations_and_orders_per_sequence():
    from scanbim.monitor.knowledge import lane_learning
    def rec(rid, t0, new, tok=100):
        return {"run_id": rid, "t0": t0, "live": False, "tools_new": new, "tools_modified": 0, "tools_reused": 0, "tokens_total": tok,
                "duration_s": 10, "q_c2m_rmse_m": 0.1, "q_within_50mm": 0.5}
    records = [rec("a1", 1, 5), rec("b1", 2, 7), rec("a2", 3, 4), rec("a2c", 9, 2, tok=None), rec("x", 4, 50)]
    cur = {"a1": {"role": "study", "harness": "codex", "experiment_id": "mls", "bridge": "b1", "primary": "a1"},
           "a2": {"role": "study", "harness": "codex", "experiment_id": "mls", "bridge": "b2", "primary": "a2"},
           "a2c": {"role": "continuation", "harness": "codex", "experiment_id": "mls", "bridge": "b2", "primary": "a2"},
           "b1": {"role": "study", "harness": "deepseek-harness", "experiment_id": "mls", "bridge": "b1", "primary": "b1"},
           "x": {"role": "exploratory", "harness": "codex", "experiment_id": "adhoc", "bridge": "b9", "primary": "x"}}
    lanes = {(l["harness"], l["experiment"]): l for l in lane_learning(records, cur)}
    assert set(lanes) == {("codex", "mls"), ("dsh", "mls")}          # exploratory runs are not a sequence
    codex = lanes[("codex", "mls")]["runs"]
    assert [(r["bridge"], r["position"], r["tools_new"], r["tools_cumulative"], r["parts"]) for r in codex] == [("b1", 1, 5, 5, 1), ("b2", 2, 6, 11, 2)]
    assert codex[1]["tokens_total"] is None                            # a part without recorded tokens makes the run's total unknown
