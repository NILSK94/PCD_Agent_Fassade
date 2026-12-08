"""Evaluation monitor service: watches runs, builds timelines, evaluates checkpoints in the background.

Runs as its own process. Reads scene journals and research capture; writes to ``<data>/research/monitor``
(evaluation cache) and keeps ``<data>/results`` up to date (final IFC, mesh and C2M tables of every finished run).
"""
from __future__ import annotations

import gc
import json
import threading
from collections import OrderedDict
import time
import traceback
from pathlib import Path

from ..research import taxonomy
from ..science.bundle import load_scene_runs, read_jsonl
from ..science.normalize import normalized_events
from ..science.clock import ActiveClock
from .live_eval import EVALUATOR, SceneEvaluator
from .knowledge import _provenance

LANES = [("planning", "Planning & decisions"), ("observation", "Views (visual)"), ("measurement", "Measurement"),
         ("tool_development", "Tool development"), ("tool_execution", "Tool execution (sandbox)"),
         ("reconstruction", "IFC modelling"), ("validation", "Validation"), ("human", "Human")]
LANE_OF = {"memory": "planning", "control": "planning", "other": "measurement"}
COARSE = 24
RESCAN_S = 30
EVALUATOR_CACHE = 2        # scan clouds kept loaded for C2M (each holds samples, reference cloud and KD-tree)


class RunState:
    def __init__(self, bundle):
        self.bundle = bundle
        self.timeline = None
        self.revisions = {}      # revision -> (time, state)
        self.events = None       # normalised events (shared by timeline and analysis)
        self.analysis = None
        self.catalogue = None
        self.knowledge = None    # (key, raw facts) for the knowledge analysis
        self._clock = None       # (journal length, ActiveClock)

    @property
    def clock(self):
        """Active clock of this run (provider waits removed); rebuilt when the journal grew."""
        n = len(self.bundle.journal)
        if self._clock is None or self._clock[0] != n:
            self._clock = (n, ActiveClock(self.bundle.journal))
        return self._clock[1]


class Monitor:
    def __init__(self, data_root, cache_root=None):
        self.data = Path(data_root)
        self.research = self.data / "research"
        self.cache = Path(cache_root) if cache_root else self.research / "monitor"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.runs = {}               # run_id -> RunState
        self.scene_stamp = {}        # scene_id -> (mtime, size)
        self.scene_read_at = {}      # scene_id -> time of the last read (live scenes are re-read at most every RESCAN_S)
        self.evaluators = OrderedDict()  # scan cloud (source hash) -> SceneEvaluator, least recently used first
        self.version = 0
        self.lock = threading.RLock()
        self.queue_info = {"pending": 0, "current": None, "done": 0, "errors": 0}
        self.stop = threading.Event()
        self.knowledge_dir = self.cache / "knowledge"
        self._kb = None              # (key, knowledge base)
        self.prices_file = self.research / "model_prices.json"     # optional price table (USD per 1M tokens)
        self.export_info = {"running": False, "last": None, "error": None, "icc": None}
        self._export_thread = None

    # ---------------------------------------------------------------- discovery
    def scan(self):
        changed = False
        for state in sorted(self.data.glob("*/state.json")):
            folder = state.parent
            journal = folder / "events.jsonl"
            if not journal.is_file():
                continue
            stat = journal.stat()
            stamp = (stat.st_mtime, stat.st_size)
            if self.scene_stamp.get(folder.name) == stamp:
                continue
            # A live scene changes after every agent action. Re-reading its state.json and journal each time keeps the
            # files open so often that the Studio's state.json replace fails (WinError 5/32 -> HTTP 500 for the agent).
            # Changed scenes are re-read at most every RESCAN_S; the change is picked up on a later pass.
            if time.time() - self.scene_read_at.get(folder.name, 0) < RESCAN_S:
                continue
            self.scene_read_at[folder.name] = time.time()
            self.scene_stamp[folder.name] = stamp
            try:
                bundles = load_scene_runs(folder, self.research)
            except Exception:
                traceback.print_exc()
                continue
            with self.lock:
                for b in bundles:
                    run = self.runs.get(b.run_id) or RunState(b)
                    run.bundle = b
                    run.timeline = None
                    run.analysis = None
                    run.revisions = self._revisions(b)
                    self.runs[b.run_id] = run
            changed = True
        if changed:
            self.version += 1
        return changed

    @staticmethod
    def _revisions(bundle):
        out = {}
        for e in bundle.journal:
            snap = e.get("snapshot") or {}
            rev = snap.get("model_revision")
            if rev is None or snap.get("elements") is None:
                continue
            out[rev] = (e.get("time"), {"id": bundle.scene_id, "name": bundle.state.get("name", "scene"),
                                        "source_hash": bundle.state.get("source_hash", ""),
                                        "elements": snap["elements"], "ifc": snap.get("ifc") or {}})
        return out

    # ---------------------------------------------------------------- run info
    def run_status(self, run):
        b = run.bundle
        last = b.journal[-1] if b.journal else {}
        agent = ((last.get("snapshot") or {}).get("agent") or {})
        closed = b.segment.get("closed")
        if not closed and agent.get("quota_retry_at"):
            if time.time() - (last.get("time") or 0) < 6 * 3600 and (agent["quota_retry_at"] or 0) > time.time() - 3600:
                return "waiting for provider quota", True
            return "interrupted by provider quota", False
        live = not closed and agent.get("status") in ("running", "paused") and (time.time() - (last.get("time") or 0) < 6 * 3600)
        if live:
            return agent.get("status"), True
        if not closed:
            return "not closed", False       # no agent_end in the journal (e.g. harness disconnected)
        status = agent.get("status")
        return (status if status not in ("running", "paused", None) else "ended"), False

    def run_summary(self, run):
        b = run.bundle
        status, live = self.run_status(run)
        t0 = b.journal[0].get("time") if b.journal else None
        t1 = b.journal[-1].get("time") if b.journal else None
        done = sum(1 for rev in run.revisions if self._cached(b.scene_id, rev))
        latest = self._latest_metrics(run)
        model = _provenance(b)
        out = {"run_id": b.run_id, "scene_id": b.scene_id, "dataset": b.dataset, "configuration": b.configuration,
               "experiment_id": b.experiment_id, "harness": b.harness, "historical": b.historical, "status": status,
               "live": live, "model": model["model"], "model_source": model["model_source"],
               "harness_attempts": (b.run_info or {}).get("harness_attempts") or [],
               "t0": t0, "t1": t1, "duration_s": run.clock.duration if t0 and t1 else None,
               "waited_s": run.clock.waited_total,
               "checkpoints": len(run.revisions), "evaluated": done,
               "components": len(((b.journal[-1].get("snapshot") or {}).get("elements") or [])) if b.journal else 0,
               "latest": latest, "parts": [b.run_id], "hidden": False}
        rec = self.curation().get(b.run_id) or {}
        from .results import model_label
        out["model_label"] = model_label(model["model"], b.harness)
        out["role"] = rec.get("role") or "exploratory"
        out["bridge"] = rec.get("bridge") or b.dataset
        if rec:
            # cleaned view: a run resumed on the same batch scene is listed once (its parts stay selectable);
            # attempts the batch archived and replaced are not listed (data kept, still reachable by URL)
            out["hidden"] = rec["role"] in ("continuation", "superseded")
            out["parts"] = rec["parts"] if rec["role"] in ("study", "standalone", "continuation") else [b.run_id]
            out["experiment_id"] = rec.get("experiment_id") or out["experiment_id"]
            if rec["role"] == "continuation":
                out["configuration"] = (self.runs[rec["primary"]].bundle.configuration if rec["primary"] in self.runs
                                        else out["configuration"])
            batch = rec.get("batch") or {}
            if rec["role"] in ("study", "standalone") and len(rec["parts"]) > 1 and not live:
                parts = [self.runs[p] for p in rec["parts"] if p in self.runs]
                last = parts[-1].bundle.journal[-1] if parts[-1].bundle.journal else {}
                out["status"] = {"complete": "completed"}.get(batch.get("completion"), batch.get("completion")) or self.run_status(parts[-1])[0]
                out["live"] = self.run_status(parts[-1])[1]
                out["duration_s"] = sum(p.clock.duration for p in parts if p.bundle.journal)
                out["waited_s"] = sum(p.clock.waited_total for p in parts if p.bundle.journal)
                out["t1"] = last.get("time")
                out["components"] = len(((last.get("snapshot") or {}).get("elements") or []))
                out["latest"] = self._latest_metrics(parts[-1]) or latest
        return out

    # ---------------------------------------------------------------- curation (cleaned run list)
    def curation(self):
        from .curation import batch_index, classify, repository_of
        with self.lock:
            if getattr(self, "_curation", None) and self._curation[0] == self.version:
                return self._curation[1]
            runs = [{"run_id": r.bundle.run_id, "scene_id": r.bundle.scene_id, "dataset": r.bundle.dataset,
                     "t0": r.bundle.journal[0].get("time") if r.bundle.journal else 0, "status": self.run_status(r)[0],
                     "harness": r.bundle.harness, "experiment_id": r.bundle.experiment_id, "repository": repository_of(r.bundle)}
                    for r in self.runs.values()]
        overrides = None
        path = self.cache / "curation.json"
        if path.is_file():
            try:
                overrides = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                overrides = None
        result = classify(runs, batch_index(self.data.parent), overrides)
        with self.lock:
            self._curation = (self.version, result)
        return result

    def visible(self, run):
        rec = self.curation().get(run.bundle.run_id) or {}
        return rec.get("role") not in ("continuation", "superseded")

    def _latest_metrics(self, run):
        for rev in sorted(run.revisions, reverse=True):
            cached = self._cached(run.bundle.scene_id, rev)
            if cached:
                return {k: cached.get(k) for k in ("c2m_rmse_m", "within_50mm", "m2c_rmse_m", "components")}
        return None

    # ---------------------------------------------------------------- cache
    def _path(self, scene_id, revision, kind="live"):
        return self.cache / scene_id / f"{kind}_r{revision}.json"

    def _cached(self, scene_id, revision, kind="live"):
        path = self._path(scene_id, revision, kind)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                return None
            if kind == "live" and data.get("evaluator") != EVALUATOR:
                return None   # computed by an older evaluator (e.g. model-dependent reference cloud): re-evaluate
            return data
        return None

    # ---------------------------------------------------------------- timeline
    def timeline(self, run_id):
        with self.lock:
            run = self.runs.get(run_id)
            if run is None:
                raise KeyError(run_id)
            b = run.bundle
            if run.timeline is None:
                run.timeline = self._build_timeline(run)
            tl = dict(run.timeline)
        tl["checkpoints"] = self._checkpoints(run)
        tl["run"] = self.run_summary(run)
        return tl

    def _build_timeline(self, run):
        b = run.bundle
        events = run.events = normalized_events(b)
        t0 = b.journal[0].get("time") if b.journal else 0
        clock = run.clock                      # active seconds: provider waits removed from the time axis
        by_id = {e["event_id"]: e for e in events}
        items, views = [], []

        def top_of(e):
            while e.get("parent_event_id") in by_id and by_id[e["parent_event_id"]]["raw_tool"] != "agent_action":
                e = by_id[e["parent_event_id"]]
            return e["event_id"]
        nested_changes = {}
        for e in events:
            if e["component_changes"]:
                acc = nested_changes.setdefault(top_of(e), {"added": [], "modified": [], "deleted": []})
                for k in acc:
                    acc[k] += e["component_changes"].get(k, [])
        for e in events:
            if e["category"] == "llm_request" or e["raw_tool"] in ("agent_action", "agent_start", "agent_end", "import", "model_usage"):
                continue
            parent = by_id.get(e["parent_event_id"])
            top = parent is None or parent["raw_tool"] == "agent_action"
            if not top:
                continue
            lane = "human" if e["actor"] == "human" else LANE_OF.get(e["phase"], e["phase"])
            if lane not in dict(LANES):
                lane = "measurement"
            t1 = clock(e["time"] or t0)
            dur = (float(e["duration_ms"]) / 1000) if e["duration_ms"] not in (None, "") else 0.0
            items.append({"id": e["event_id"], "lane": lane, "t0": max(0.0, t1 - dur), "t1": t1, "op": e["operation"],
                          "status": e["status"], "rationale": (parent or {}).get("rationale") or e.get("rationale"),
                          "components": e["components"], "changes": nested_changes.get(e["event_id"]), "error": e["error"],
                          "inputs": e["inputs"][:400], "outputs": e["outputs"][:400],
                          "tools": e["ref_tools"], "measurements": e["ref_measurements"]})
            if e["operation"] == "request_view" and e["status"] == "ok" and e["ref_files"]:
                views.append({"t": t1, "file": e["ref_files"][0], "label": (parent or {}).get("rationale")})
        comps, count, prev = [], 0, None
        for ev in b.journal:
            snap = ev.get("snapshot") or {}
            if snap.get("elements") is None:
                continue
            n = len(snap["elements"])
            if n != prev:
                comps.append({"t": clock(ev.get("time") or t0), "count": n})
                prev = n
        changes = [{"t": i["t1"], "created": len((i["changes"] or {}).get("added", [])),
                    "modified": len((i["changes"] or {}).get("modified", [])), "deleted": len((i["changes"] or {}).get("deleted", []))}
                   for i in items if i["changes"]]
        if b.journal:
            comps.append({"t": clock(b.journal[-1].get("time") or t0), "count": prev or 0})
        tokens = self._tokens(b, t0, clock)
        return {"lanes": [{"id": k, "label": v} for k, v in LANES], "events": items, "views": views,
                "components": comps, "component_changes": changes, "tokens": tokens, "t_end": comps[-1]["t"] if comps else 0}

    @staticmethod
    def _tokens(b, t0, clock=None):
        clock = clock or (lambda t: (t or t0) - t0)
        rows = []
        inp = cached = written = out = 0
        cost, have_cost = 0.0, False
        if b.llm_requests:
            for r in sorted(b.llm_requests, key=lambda r: r.get("time") or 0):
                inp += r.get("input_tokens") or 0
                cached += r.get("cached_input_tokens") or 0
                written += r.get("cache_write_tokens") or 0
                out += r.get("output_tokens") or 0
                if r.get("cost") is not None:
                    cost += r["cost"]
                    have_cost = True
                delta = sum(r.get(key) or 0 for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"))
                rows.append({"t": clock(r.get("time") or t0), "input": inp, "cached": cached, "cache_write": written,
                             "output": out, "delta": delta, "d_cache_write": r.get("cache_write_tokens"),
                             "d_input": r.get("input_tokens"), "d_cached": r.get("cached_input_tokens"), "d_output": r.get("output_tokens"),
                             "total": inp + cached + written + out, "cost": cost if have_cost else None,
                             "latency_ms": r.get("latency_ms"), "model": r.get("model"), "scope": r.get("scope")})
            available = any(r.get("input_tokens") is not None for r in b.llm_requests)
            return {"available": available, "source": "recorded usage", "points": rows}
        legacy = [e for e in b.journal if e.get("tool") == "model_usage"]
        for e in legacy:
            res = e.get("result") or {}
            inp += res.get("input_tokens") or 0
            cached += res.get("cached_input_tokens") or 0
            out += res.get("output_tokens") or 0
            rows.append({"t": clock(e.get("time") or t0), "input": inp, "cached": cached, "output": out,
                         "delta": (res.get("input_tokens") or 0) + (res.get("cached_input_tokens") or 0) + (res.get("output_tokens") or 0),
                         "d_input": res.get("input_tokens"), "d_cached": res.get("cached_input_tokens"), "d_output": res.get("output_tokens"),
                         "total": inp + cached + out, "cost": None})
        return {"available": bool(legacy), "source": "model_usage journal events" if legacy else
                "not recorded for this run (historical or untracked harness)", "points": rows}

    def _checkpoints(self, run):
        b = run.bundle
        t0 = b.journal[0].get("time") if b.journal else 0
        out = []
        for rev in sorted(run.revisions):
            t, state = run.revisions[rev]
            live = self._cached(b.scene_id, rev)
            row = {"revision": rev, "t": run.clock(t or t0), "components": len(state["elements"]),
                   "status": "done" if live else "pending"}
            if live:
                row.update({k: live.get(k) for k in ("c2m_rmse_m", "c2m_p95_m", "c2m_median_m", "within_20mm", "within_50mm",
                                                     "within_100mm", "filtered_rmse_100mm_m", "retained_100mm_pct",
                                                     "m2c_rmse_m", "supported_share", "error")})
                row["per_component"] = live.get("per_component")
            out.append(row)
        return out

    # ---------------------------------------------------------------- analyses
    def analysis(self, run_id):
        from .analysis import run_analysis
        tl = self.timeline(run_id)
        run = self.runs[run_id]
        key = (sum(1 for c in tl["checkpoints"] if c.get("status") == "done"), len(tl["events"]))
        with self.lock:
            if run.analysis is not None and run.analysis[0] == key:
                return run.analysis[1]
        result = run_analysis(run, tl)
        with self.lock:
            run.analysis = (key, result)
        return result

    # ---------------------------------------------------------------- agent learning & knowledge
    def knowledge(self):
        """Knowledge base over all runs (cached until a run or an evaluation changes)."""
        from . import knowledge as K
        with self.lock:
            all_runs = list(self.runs.values())
        # Study runs only (same curation as the results view); a continuation is merged into its primary run, so one
        # point = one logical run (bridge x agent). Exploratory, standalone and superseded runs are left out.
        cur = self.curation()
        groups = {}
        for r in all_runs:
            rid = r.bundle.run_id
            c = cur.get(rid) or {}
            if c.get("role") not in ("study", "continuation"):
                continue
            groups.setdefault(c.get("primary") or rid, []).append(rid)
        groups = {p: ids for p, ids in groups.items() if (cur.get(p) or {}).get("role") == "study"}
        part_raw, key = {}, []
        for rid in sorted(r for ids in groups.values() for r in ids):
            an = self.analysis(rid)
            run = self.runs[rid]
            akey = run.analysis[0] if run.analysis else None
            if run.knowledge is None or run.knowledge[0] != akey:
                run.knowledge = (akey, K.collect(run, self.timeline(rid), an))
            part_raw[rid] = run.knowledge[1]
            key.append((rid, akey))
        raws = [K.merge_parts([part_raw[r] for r in ids]) for ids in groups.values()]
        stamp = self.prices_file.stat().st_mtime if self.prices_file.is_file() else None
        key = (tuple(sorted(key)), stamp)
        with self.lock:
            if self._kb is not None and self._kb[0] == key:
                return self._kb[1]
        prices = K.load_prices(self.prices_file)
        kb = K.assemble(raws, prices)
        kb["storage"] = str(self.knowledge_dir)
        try:     # learning per sequence (agent x study); the pooled curves mix agents and study phases
            kb["lanes"] = K.lane_learning(kb["records"], self.curation())
            kb["summary"] = kb["summary"] + K.lane_summary(kb["lanes"])
        except Exception as error:  # reported, never hides the knowledge base
            kb["lanes"], kb["lanes_error"] = [], f"{type(error).__name__}: {error}"
        ordered = sorted(raws, key=lambda r: r["t0"] or 0)
        with self.lock:
            self._kb = (key, kb)
            self._state_at = lambda k: K.assemble(ordered[:k], prices)
        return kb

    def results(self, experiment=None):
        """Paper results (RQ1 geometry, RQ2 tools), cached until a run, the C2M table or the RMSE filter cache changes."""
        from .results import results
        stamps = tuple(sorted((str(f), f.stat().st_mtime) for f in (self.data / "results").glob("*/c2m/*.csv")))
        key = (self.version, experiment, stamps)
        cached = getattr(self, "_results", {}).get(experiment)
        if cached and cached[0] == key:
            return cached[1]
        out = results(self, experiment)
        self._results = {**getattr(self, "_results", {}), experiment: (key, out)}
        return out

    def kg_analysis(self, experiment=None):
        """Cluster analysis of the knowledge graph for one study experiment or all pooled (cached with the knowledge base)."""
        from .kg_analysis import analyse
        kb = self.knowledge()
        key = (self._kb[0] if self._kb else None, experiment)
        cached = getattr(self, "_kga", {})
        if not isinstance(cached, dict):
            cached = {}
        if experiment in cached and cached[experiment][0] == key:
            return cached[experiment][1]
        result = analyse(kb, self.curation(), experiment=experiment)
        self._kga = {**{e: v for e, v in cached.items() if v[0][0] == key[0]}, experiment: (key, result)}
        return result

    def write_knowledge(self):
        """Versioned knowledge checkpoint after every finished, fully evaluated run (monitor side only)."""
        from . import knowledge as K
        kb = self.knowledge()
        def complete(run_id):
            run = self.runs.get(run_id)
            if run is None or self.run_status(run)[1]:
                return False
            return all(self._cached(run.bundle.scene_id, rev) for rev in run.revisions)
        index = K.write_checkpoints(kb, self.knowledge_dir, complete, self._state_at)
        kb["checkpoint_files"] = index["checkpoints"]
        return index

    def overview(self, dataset=None):
        from .analysis import overview
        with self.lock:
            runs = [r for r in self.runs.values() if dataset is None or r.bundle.dataset == dataset]
        ids = [r.bundle.run_id for r in runs if self.visible(r)]
        timelines = [self.timeline(i) for i in ids]
        analyses = {i: self.analysis(i) for i in ids}
        return {"dataset": dataset, **overview(timelines, analyses)}

    # ---------------------------------------------------------------- datasets
    def datasets(self):
        groups = {}
        with self.lock:
            runs = list(self.runs.values())
        for run in runs:
            if self.visible(run):
                groups.setdefault(run.bundle.dataset, []).append(self.run_summary(run))
        return [{"dataset": k, "runs": sorted(v, key=lambda r: r["t0"] or 0)} for k, v in sorted(groups.items())]

    def dataset(self, name):
        with self.lock:
            runs = [r for r in self.runs.values() if name is None or r.bundle.dataset == name]
        runs = [r for r in runs if self.visible(r)]
        out = []
        keys = ("t", "c2m_rmse_m", "within_50mm", "m2c_rmse_m", "components", "status")
        for run in sorted(runs, key=lambda r: r.bundle.journal[0].get("time") if r.bundle.journal else 0):
            tl = self.timeline(run.bundle.run_id)
            # a resumed run is shown as one curve: later parts are appended on the time axis (offset = runtime so far)
            parts = [self.timeline(p) for p in (tl["run"].get("parts") or [run.bundle.run_id]) if p in self.runs]
            checkpoints, components, points, events = [], [], [], []
            offset, base = 0.0, {}
            tok_available = False
            for part in parts:
                checkpoints += [{**{k: c.get(k) for k in keys}, "t": (c.get("t") or 0) + offset} for c in part["checkpoints"]]
                components += [{**c, "t": c["t"] + offset} for c in part["components"]]
                events += part["events"]
                tk = part["tokens"]
                tok_available = tok_available or tk.get("available")
                for pt in tk.get("points") or []:
                    points.append({**pt, "t": pt["t"] + offset, **{k: (pt.get(k) or 0) + base.get(k, 0)
                                                                    for k in ("input", "cached", "output", "total") if k in pt}})
                if points:
                    base = {k: points[-1].get(k, 0) for k in ("input", "cached", "output", "total")}
                offset += part.get("t_end") or 0     # the part's own length (its summary may already hold merged totals)
            ok = [e for e in events if e["lane"] in ("tool_execution", "tool_development")]
            tokens = {**tl["tokens"], "available": tok_available, "points": points}
            out.append({"run": tl["run"], "checkpoints": checkpoints, "components": components, "tokens": tokens,
                        "tool_runs": len(ok), "tool_failures": sum(1 for e in ok if e["status"] != "ok"), "events": len(events)})
        return {"dataset": name or "All bridges", "runs": out}

    # ---------------------------------------------------------------- evaluation queue
    def next_job(self):
        """While a run is live only its latest revision is evaluated (the experiment gets the machine); the backlog
        (coarse curve per run, then all remaining revisions) follows once no run is live, one scan cloud after another."""
        with self.lock:
            runs = list(self.runs.values())
        live_runs = {id(r) for r in runs if self.run_status(r)[1]}
        loaded = {key[0] for key in self.evaluators}
        pending_total, best = 0, None
        for run in runs:
            revs = sorted(run.revisions)
            if not revs:
                continue
            live = id(run) in live_runs
            missing = [r for r in revs if not self._cached(run.bundle.scene_id, r)]
            pending_total += len(missing)
            if not missing:
                continue
            step = max(1, len(revs) // COARSE)
            coarse = set(revs[::step]) | {revs[-1]}
            if live and revs[-1] in missing:
                prio, rev = 0, revs[-1]
            elif coarse & set(missing):
                prio, rev = 1, max(coarse & set(missing))
            else:
                prio, rev = 2, missing[-1]
            if live_runs and prio > 0:
                continue                                   # deferred until the experiment is over
            cloud = run.bundle.state.get("source_hash") or run.bundle.scene_id
            key = (prio, cloud not in loaded, -(run.bundle.journal[-1].get("time") or 0))
            if best is None or key < best[0]:
                best = (key, run, rev)
        self.queue_info["pending"] = pending_total
        return None if best is None else (best[1], best[2])

    def evaluate_job(self, run, rev):
        b = run.bundle
        _, state = run.revisions[rev]
        path = self._path(b.scene_id, rev)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.queue_info["current"] = f"{b.dataset} · {b.run_id[:12]} · r{rev}"
        try:
            cloud = (b.state.get("source_hash") or b.scene_id, b.dataset)
            ev = self.evaluators.get(cloud)
            if ev is None:
                while len(self.evaluators) >= EVALUATOR_CACHE:
                    self.evaluators.popitem(last=False)  # free the least recently used scan cloud
                    gc.collect()
                ev = self.evaluators[cloud] = SceneEvaluator(b.scene_folder)
            self.evaluators.move_to_end(cloud)
            result = ev.evaluate(state)
        except Exception as error:
            result = {"evaluator": EVALUATOR, "error": f"{type(error).__name__}: {error}", "components": len(state["elements"])}
            self.queue_info["errors"] += 1
        result.update(revision=rev, scene_id=b.scene_id, evaluated_at=time.time())
        path.write_text(json.dumps(result, default=float), encoding="utf-8")
        self.queue_info["done"] += 1
        self.queue_info["current"] = None
        self.version += 1

    # ---------------------------------------------------------------- results tree (data/results)
    def export_results(self, wait=False):
        """Bring data/results up to date in a background thread: final IFC + CloudCompare mesh + pairs of every
        finished run (results_export), then the ifc_cloud_compare table for new pairs if icc_cli is installed."""
        if self._export_thread and self._export_thread.is_alive():
            return

        def work():
            from ..evaluation import icc
            from ..evaluation.results_export import export
            self.export_info.update(running=True, error=None)
            results = self.data / "results"
            stamp = lambda: sorted((str(p), p.stat().st_mtime) for p in results.glob("**/*.csv"))  # noqa: E731
            before = stamp() if results.is_dir() else []
            try:
                export(self.data, self.data.parent / "datasets_incoming", log=lambda *a: None)
                exe = icc.default_icc()
                self.export_info["icc"] = str(exe) if exe else None
                if exe:
                    for folder in sorted(p.parent for p in (self.data / "results").glob("*/c2m/pairs.csv")):
                        icc.main([str(folder), "--icc", str(exe)])
            except Exception as error:  # noqa: BLE001 - shown in the queue line, the monitor keeps running
                self.export_info["error"] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
            self.export_info.update(running=False, last=time.time())
            if stamp() != before:
                self.version += 1        # new results -> views refresh (unchanged results do not re-trigger the export)

        self._export_thread = threading.Thread(target=work, daemon=True)
        self._export_thread.start()
        if wait:
            self._export_thread.join()

    def loop(self, interval=2.0):
        """Discovery + evaluation loop (run in a background thread)."""
        last_scan, knowledge_written = 0, None
        while not self.stop.is_set():
            if time.time() - last_scan > interval:
                try:
                    self.scan()
                except Exception:
                    traceback.print_exc()
                last_scan = time.time()
            job = self.next_job()
            if job is None:
                if self.version != knowledge_written:
                    try:
                        self.write_knowledge()
                    except Exception:
                        traceback.print_exc()
                    knowledge_written = self.version
                    if not any(self.run_status(r)[1] for r in list(self.runs.values())):
                        self.export_results()        # new finished runs -> data/results (no live run in progress)
                self.stop.wait(interval)
                continue
            self.evaluate_job(*job)

    def view_file(self, run_id, name):
        run = self.runs.get(run_id)
        if run is None or Path(name).name != name or not name.startswith(("view-", "stack-")) or not name.endswith(".png"):
            return None
        path = run.bundle.scene_folder / name
        return path if path.is_file() else None


def read_llm(folder):
    return read_jsonl(Path(folder) / "llm_requests.jsonl")


__all__ = ["Monitor", "taxonomy"]
