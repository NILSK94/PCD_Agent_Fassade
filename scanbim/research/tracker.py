"""Run tracker: research event log, LLM usage, component history, snapshots, termination.

Every agent run (internal loop, Pi harness, DeepSeek Harness) gets one RunTracker.
It is fed from the existing journal (``Scene.event``), from LLM usage reports and
from run start/end hooks. It writes only below ``<data>/research/runs/<run_id>``,
outside every location the agent's tools can read.
"""
from __future__ import annotations

import copy
import datetime as _dt
import gzip
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import context, taxonomy
from .config import normalize_config
from .repository import copy_repository, prepare_repository, repository_snapshot, repository_root

SCHEMA = "scanbim-research-event/1"
_trackers = {}
_lock = threading.RLock()
_BLOB_LIMIT = 4000


def research_root(scene):
    custom = os.getenv("SCANBIM_RESEARCH_DIR")
    return Path(custom) if custom else scene.folder.parent / "research"


def tracker_for(scene):
    state = getattr(scene, "state", None)
    if not isinstance(state, dict) or "id" not in state:
        return None
    with _lock:
        tracker = _trackers.get(state["id"])
    return tracker if tracker and tracker.active else None


def active_tracker(scene_id):
    with _lock:
        tracker = _trackers.get(scene_id)
    return tracker if tracker and tracker.active else None


# ---------------------------------------------------------------- arming

def _armed_path(scene):
    return research_root(scene) / "armed" / f"{scene.state['id']}.json"


def arm(scene, config):
    """Attach an experiment configuration to the next run started on this scene."""
    config = normalize_config(config)
    path = _armed_path(scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def armed_config(scene):
    path = _armed_path(scene)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def disarm(scene):
    _armed_path(scene).unlink(missing_ok=True)


# ---------------------------------------------------------------- helpers

def _iso(epoch):
    return _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc).isoformat()


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def element_signature(element):
    return hashlib.sha256(json.dumps(_jsonable(element), sort_keys=True).encode()).hexdigest()


class RunTracker:
    def __init__(self, scene, config, *, run_id, harness, max_steps, provider=None, model=None,
                 model_parameters=None, instructions=None):
        self.scene_id = scene.state["id"]
        self.config = config
        self.run_id = run_id
        self.harness = harness
        self.provider, self.model = provider, model
        self.folder = research_root(scene) / "runs" / run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "snapshots").mkdir(exist_ok=True)
        (self.folder / "blobs").mkdir(exist_ok=True)
        self.active = True
        self.lock = threading.RLock()
        self.started = time.time()
        self.started_mono = time.monotonic()
        self.cpu_start = time.process_time()
        self.seq = 0
        self.last_model_revision = scene.state.get("model_revision", 0)
        self.signatures = {e["id"]: element_signature(e) for e in scene.state.get("elements", [])}
        self.revisions = {}
        self.transactions = 0
        self.snapshot_count = 0
        self.consecutive_errors = 0
        self.last_llm_request_id = None
        self.totals = {"llm_requests": 0, "llm_requests_failed": 0, "input_tokens": 0, "cached_input_tokens": 0,
                       "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "cost": 0.0,
                       "llm_latency_ms": 0.0, "tool_time_ms": 0.0, "sandbox_time_ms": 0.0,
                       "tracking_overhead_ms": 0.0}
        self.availability = {"input_tokens": False, "cached_input_tokens": False, "cache_write_tokens": False,
                             "output_tokens": False, "reasoning_tokens": False, "cost": False, "llm_latency_ms": False}
        self.cost_complete = True
        self.termination = None
        self.pending_annotation = None
        self.harness_attempts = {}
        # tool repository
        repo = config["tool_repository"]
        shared_root = scene.folder.parent
        if repo["mode"] == "isolated":
            root = prepare_repository(self.folder / "tool-repository", repo.get("seed"), shared_root)
        elif repo["mode"] == "sequential":
            key = repo.get("memory_key") or config["configuration"]
            root = prepare_repository(research_root(scene) / "repositories" / f"{config['experiment_id']}--{key}",
                                      repo.get("seed"), shared_root)
        else:
            root = None
        scene.tool_repository = root
        self.repository_root = repository_root(scene)
        self.initial_repository = repository_snapshot(self.repository_root)
        (self.folder / "tool-repository-initial.json").write_text(
            json.dumps(self.initial_repository, ensure_ascii=False, indent=1), encoding="utf-8")
        from .manifest import build_manifest
        self.manifest = build_manifest(scene, config, run_id=run_id, harness=harness, provider=provider, model=model,
                                       model_parameters=model_parameters, instructions=instructions,
                                       max_steps=max_steps,
                                       repository={"mode": repo["mode"], "seed": repo.get("seed"),
                                                   "root": str(self.repository_root),
                                                   "content_sha256": self.initial_repository["content_sha256"],
                                                   "plugin_versions": self.initial_repository["plugin_version_count"],
                                                   "tool_memory_entries": self.initial_repository["tool_memory_count"]})
        self.manifest["started_at"] = _iso(self.started)
        if instructions is not None:
            (self.folder / "system_prompt.txt").write_text(instructions, encoding="utf-8")
        self._write_json("manifest.json", self.manifest)
        self._write_status("running")
        self.record("run_start", {"harness": harness, "max_steps": max_steps},
                    {"configuration": config["configuration"]}, actor="system")

    # ------------------------------------------------------------ files
    def _write_json(self, name, data):
        tmp = self.folder / (name + ".tmp")
        tmp.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.folder / name)

    def _append(self, name, row):
        with (self.folder / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")

    def _write_status(self, status):
        self._write_json("run.json", {"run_id": self.run_id, "status": status, "scene_id": self.scene_id,
                                      "experiment_id": self.config["experiment_id"],
                                      "configuration": self.config["configuration"],
                                      "configuration_id": self.config["configuration_id"],
                                      "repetition": self.config.get("repetition"),
                                      "scenario": self.config.get("scenario"),
                                      "started_at": _iso(self.started), "termination": self.termination,
                                      "totals": self.totals_public(), "harness_attempts": list(self.harness_attempts.values())})

    def report_harness_attempt(self, report):
        """Keep CLI aggregates separate from the attributed LLM records."""
        with self.lock:
            attempt = report.get("attempt")
            if isinstance(attempt, int) and attempt > 0:
                self.harness_attempts[attempt] = report
                self._write_status("running")

    def _compact(self, value, depth=0):
        """Lossless-by-reference: long strings and big arrays go to content-addressed blobs."""
        if isinstance(value, str) and len(value) > _BLOB_LIMIT:
            digest = hashlib.sha256(value.encode()).hexdigest()
            path = self.folder / "blobs" / (digest + ".txt")
            if not path.exists():
                path.write_text(value, encoding="utf-8")
            return {"$blob": digest, "chars": len(value)}
        if isinstance(value, list) and len(value) > 64:
            encoded = json.dumps(_jsonable(value))
            digest = hashlib.sha256(encoded.encode()).hexdigest()
            path = self.folder / "blobs" / (digest + ".json.gz")
            if not path.exists():
                path.write_bytes(gzip.compress(encoded.encode()))
            return {"$blob": digest, "items": len(value), "format": "json.gz"}
        if isinstance(value, dict) and depth < 12:
            return {k: self._compact(v, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [self._compact(v, depth + 1) for v in value]
        return value

    def totals_public(self):
        out = {}
        for key, value in self.totals.items():
            known = self.availability.get(key, True)
            out[key] = (round(value, 6) if isinstance(value, float) else value) if known else None
        if out.get("cost") is not None and not self.cost_complete:
            out["cost_note"] = "Lower bound: some requests lacked a price entry or token counts."
        out["runtime_s"] = round(time.monotonic() - self.started_mono, 3)
        out["host_cpu_s"] = round(time.process_time() - self.cpu_start, 3)
        out["availability"] = dict(self.availability)
        return out

    # ------------------------------------------------------------ events
    def record(self, tool, inputs, outputs, *, actor="system", status="ok", duration_ms=None, scene_seq=None,
               extra=None, frame=None, model_revision=None):
        with self.lock:
            self.seq += 1
            now = time.time()
            parent = context.current()
            if frame is not None:
                event_id, parent_id = frame.event_id, frame.parent_event_id
                llm_id = frame.llm_request_id
            else:
                event_id = uuid.uuid4().hex
                parent_id = parent.event_id if parent else None
                llm_id = parent.llm_request_id if parent else None
            row = {"schema": SCHEMA, "run_id": self.run_id, "event_id": event_id, "parent_event_id": parent_id,
                   "seq": self.seq, "scene_seq": scene_seq, "timestamp": _iso(now), "time": now,
                   "elapsed_s": round(time.monotonic() - self.started_mono, 4),
                   "experiment_id": self.config["experiment_id"], "configuration_id": self.config["configuration_id"],
                   "scene_id": self.scene_id, "phase": taxonomy.phase(tool), "actor": actor, "tool": tool,
                   "action_type": None, "inputs": self._compact(inputs), "outputs": self._compact(outputs),
                   "duration_ms": duration_ms, "status": status, "llm_request_id": llm_id or self.last_llm_request_id,
                   "llm_link": "causal" if llm_id else ("temporal" if self.last_llm_request_id else None),
                   "model_revision": model_revision}
            row.update(extra or {})
            if row["action_type"] is None:
                row["action_type"] = taxonomy.action_type(tool, actor, status, bool(row.get("component_changes")),
                                                          bool((row.get("component_changes") or {}).get("modified")))
            self._append("events.jsonl", row)
            return row

    def on_scene_event(self, scene, event):
        """Called by Scene.event under the scene lock."""
        if not self.active:
            return
        t0 = time.perf_counter()
        tool = event["tool"]
        if tool == "model_usage":
            return  # LLM usage arrives through llm_request with richer fields
        frame = context.current()
        own = frame if frame is not None and not frame.emitted and frame.tool == tool else None
        if own is not None:
            own.emitted = True
        changes = None
        revision = scene.state.get("model_revision", 0)
        if revision != self.last_model_revision:
            changes = self._diff(scene)
            self.last_model_revision = revision
            for f in context._stack.get():
                f.geometry_changed = True
        args = event.get("args") or {}
        result = event.get("result")
        status = event.get("status", "ok")
        if tool == "agent_action":
            status = "ok"
        if event.get("actor") == "agent" and tool not in ("agent_action",):
            failed = status == "error" or (isinstance(result, dict) and result.get("ok") is False)
            top = own is not None and (own.depth == 0 or (frame and frame.depth == 1))
            if top:
                self.consecutive_errors = self.consecutive_errors + 1 if failed else 0
        component_ids = sorted(set(self._component_ids(args, result)) | set(
            (changes or {}).get("added", []) + (changes or {}).get("modified", []) + (changes or {}).get("deleted", [])))
        extra = {"component_ids": component_ids,
                 "global_ids": [self._global_id(scene, cid) for cid in component_ids],
                 "component_changes": changes, "step": scene.state.get("agent", {}).get("step"),
                 "nesting_depth": own.depth if own else None}
        if status == "error" or (isinstance(result, dict) and result.get("ok") is False):
            extra["error"] = (result or {}).get("error") if isinstance(result, dict) else str(result)
        extra.update(self._decision_fields(tool, args, result))
        if tool == "agent_action" and self.pending_annotation:
            extra["harness_correlation"] = self.pending_annotation
            self.pending_annotation = None
        if tool == "agent_action":
            extra["operation"] = args.get("tool")
            extra["rationale"] = args.get("rationale")
        if tool in taxonomy.TOOL_EXECUTION and isinstance(result, dict):
            extra["sandbox"] = {"experiment_id": result.get("id"), "ok": result.get("ok"),
                                "container_wall_s": result.get("duration_s"), "plugin": result.get("plugin"),
                                "tool_memory": result.get("tool_memory")}
            if isinstance(result.get("duration_s"), (int, float)):
                self.totals["sandbox_time_ms"] += result["duration_s"] * 1000
        if tool not in ("agent_action",) and own is not None and own.depth <= 1 and event.get("duration_ms"):
            self.totals["tool_time_ms"] += event["duration_ms"]
        self.record(tool, args, result, actor=event.get("actor", "human"), status=status,
                    duration_ms=event.get("duration_ms"), scene_seq=event.get("seq"), extra=extra, frame=own,
                    model_revision=revision)
        if changes and self.config["snapshot_policy"]["mode"] == "every_change":
            self.snapshot(scene, reason=f"change:{tool}")
        self.totals["tracking_overhead_ms"] += (time.perf_counter() - t0) * 1000

    def end_transaction(self, scene, frame):
        """End of a top-level action: transaction-level snapshots and component revisions."""
        if not self.active or not frame.geometry_changed:
            return
        t0 = time.perf_counter()
        with self.lock:
            self.transactions += 1
            policy = self.config["snapshot_policy"]
            if policy["mode"] == "transaction" or (policy["mode"] == "every_n" and self.transactions % policy["n"] == 0):
                self.snapshot(scene, reason=f"transaction:{frame.tool}", event_id=frame.event_id)
        self.totals["tracking_overhead_ms"] += (time.perf_counter() - t0) * 1000

    @staticmethod
    def _component_ids(args, result):
        ids = []
        for source in (args, result if isinstance(result, dict) else {}):
            for key in ("element_id", "target_id", "anchor_id"):
                if isinstance(source.get(key), str):
                    ids.append(source[key])
            for key in ("element_ids", "replaced_ids", "replaces"):
                if isinstance(source.get(key), list):
                    ids.extend(v for v in source[key] if isinstance(v, str))
        return ids

    @staticmethod
    def _global_id(scene, component_id):
        from ..ifc_export import global_id
        return global_id(scene.state, "element:" + component_id)

    @staticmethod
    def _decision_fields(tool, args, result):
        if tool == "record_decision":
            return {"decision": {"kind": "decision", "statement": args.get("decision"), "reason": args.get("reason"),
                                 "evidence": args.get("evidence"), "confidence": args.get("confidence"),
                                 "supersedes": args.get("supersedes"),
                                 "decision_id": (result or {}).get("id") if isinstance(result, dict) else None}}
        if tool == "update_reconstruction_plan":
            return {"decision": {"kind": "plan", "overview": args.get("overview"),
                                 "hypotheses": [{k: item.get(k) for k in ("id", "label", "status", "method", "evidence",
                                                                          "element_ids", "uncertainty", "next_action")}
                                                for item in args.get("items", []) if isinstance(item, dict)]}}
        if tool == "remember":
            return {"decision": {"kind": "observation", "observation": args.get("observation"),
                                 "question": args.get("question"), "uncertainty": args.get("uncertainty")}}
        if tool == "review_model":
            return {"decision": {"kind": "self_assessment", "assessment": args.get("assessment"),
                                 "unresolved": args.get("unresolved"), "max_rms_m": args.get("max_rms_m"),
                                 "min_coverage": args.get("min_coverage"),
                                 "accepted": (result or {}).get("accepted") if isinstance(result, dict) else None}}
        if tool == "finish":
            return {"decision": {"kind": "completion_claim", "status": args.get("status"), "summary": args.get("summary")}}
        return {}

    def _diff(self, scene):
        current = {e["id"]: element_signature(e) for e in scene.state.get("elements", [])}
        added = [k for k in current if k not in self.signatures]
        deleted = [k for k in self.signatures if k not in current]
        modified = [k for k in current if k in self.signatures and current[k] != self.signatures[k]]
        for k in modified:
            self.revisions[k] = self.revisions.get(k, 0) + 1
        self.signatures = current
        return {"added": added, "modified": modified, "deleted": deleted}

    # ------------------------------------------------------------ snapshots
    def snapshot(self, scene, reason, event_id=None, final=False):
        from .snapshots import write_snapshot
        policy = self.config["snapshot_policy"]
        with self.lock:
            self.snapshot_count += 1
            row = write_snapshot(scene, self.folder / "snapshots", self.snapshot_count, reason=reason,
                                 write_ifc=policy["write_ifc"] or final, write_state=policy["write_state"] or final,
                                 revisions=self.revisions)
            row.update(run_id=self.run_id, event_id=event_id, research_seq=self.seq, final=final,
                       elapsed_s=round(time.monotonic() - self.started_mono, 4), time=time.time(),
                       cumulative=self.totals_public())
            self._append("snapshots.jsonl", row)
            return row

    # ------------------------------------------------------------ LLM usage
    def llm_request(self, record):
        """record: normalized usage dict (see usage.normalize_*)."""
        from .usage import price
        with self.lock:
            record = dict(record)
            record.setdefault("request_id", uuid.uuid4().hex)
            record.update(run_id=self.run_id, time=record.get("time") or time.time())
            record["timestamp"] = _iso(record["time"])
            cost, complete = price(self.config.get("pricing", {}), record)
            record["cost"] = cost
            record["cost_available"] = cost is not None
            self.totals["llm_requests"] += 1
            if record.get("status") not in (None, "ok"):
                self.totals["llm_requests_failed"] += 1
            for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens"):
                if isinstance(record.get(key), (int, float)):
                    self.totals[key] += record[key]
                    self.availability[key] = True
            if isinstance(record.get("latency_ms"), (int, float)):
                self.totals["llm_latency_ms"] += record["latency_ms"]
                self.availability["llm_latency_ms"] = True
            if cost is not None:
                self.totals["cost"] += cost
                self.availability["cost"] = True
            if not complete:
                self.cost_complete = False
            record["cumulative_tokens"] = (self.totals["input_tokens"] + self.totals["cached_input_tokens"]
                                           + self.totals["cache_write_tokens"] + self.totals["output_tokens"])
            record["cumulative_cost"] = self.totals["cost"] if self.availability["cost"] else None
            self._append("llm_requests.jsonl", record)
            self.last_llm_request_id = record["request_id"]
            self.record("llm_request", {k: record.get(k) for k in ("provider", "model", "turn", "step", "session_id")},
                        {k: record.get(k) for k in ("input_tokens", "cached_input_tokens", "cache_write_tokens",
                                                    "output_tokens", "reasoning_tokens", "latency_ms", "cost")},
                        actor="agent", status=record.get("status") or "ok", duration_ms=record.get("latency_ms"),
                        extra={"llm_request_id": record["request_id"], "llm_link": "self"})
            return record

    # ------------------------------------------------------------ budget
    def budget_exhausted(self, scene):
        budget = self.config["budget"]
        if budget.get("max_runtime_s") and time.monotonic() - self.started_mono >= budget["max_runtime_s"]:
            return "runtime_limit"
        tokens = (self.totals["input_tokens"] + self.totals["cached_input_tokens"]
                  + self.totals["cache_write_tokens"] + self.totals["output_tokens"])
        if budget.get("max_llm_tokens") and tokens >= budget["max_llm_tokens"]:
            return "token_budget"
        if budget.get("max_cost") and self.availability["cost"] and self.totals["cost"] >= budget["max_cost"]:
            return "cost_budget"
        if budget.get("max_consecutive_tool_errors") and self.consecutive_errors >= budget["max_consecutive_tool_errors"]:
            return "tool_failures"
        return None

    # ------------------------------------------------------------ end
    def end(self, scene, *, agent_status, reason=None, summary=None):
        if not self.active:
            return self.termination
        from .provenance import tool_provenance
        with self.lock:
            completion = scene.state.get("completion") or {}
            reason = reason or infer_reason(agent_status, completion, summary)
            review = scene.state.get("review") or {}
            quality = scene.state.get("quality") or {}
            self.termination = {
                "reason": reason, "agent_status": agent_status, "summary": summary,
                "completion_claim": completion.get("status"),
                "self_assessment": {"review_accepted": review.get("accepted"),
                                    "review_criteria": review.get("criteria"),
                                    "review_unresolved": review.get("unresolved"),
                                    "review_issues": review.get("issues"),
                                    "agent_validation": {k: quality.get(k) for k in ("rms_m", "p95_m", "within_tolerance",
                                                                                     "tolerance_m")} if quality else None},
                "plan_open_items": [i.get("id") for i in (scene.state.get("reconstruction_plan") or {}).get("items", [])
                                    if i.get("status") not in ("done",)],
                "steps": scene.state.get("agent", {}).get("step"),
                "ended_at": _iso(time.time())}
            self.snapshot(scene, reason="final", final=True)
            final_repo = repository_snapshot(self.repository_root)
            (self.folder / "tool-repository-final.json").write_text(
                json.dumps(final_repo, ensure_ascii=False, indent=1), encoding="utf-8")
            if self.config["tool_repository"]["mode"] != "shared":
                copy_repository(self.repository_root, self.folder / "tool-repository-final")
            tools = tool_provenance(self, final_repo)
            for row in tools:
                self._append("tools.jsonl", row)
            self.record("run_end", {"reason": reason}, {"agent_status": agent_status, "summary": summary},
                        actor="system")
            self.active = False
            self._write_status("ended")
            scene.tool_repository = None
            with _lock:
                if _trackers.get(self.scene_id) is self:
                    _trackers.pop(self.scene_id)
            return self.termination


def infer_reason(agent_status, completion, summary):
    text = (summary or "").lower()
    if completion.get("status") == "complete":
        return "completed"
    if "schrittbudget" in text or "step budget" in text:
        return "step_budget"
    if "fehler" in text and ("fünf" in text or "fuenf" in text or "drei ungueltigen" in text):
        return "tool_failures"
    if agent_status == "stopped":
        return "human_stop"
    if agent_status == "error":
        return "error"
    if "unloaded" in text:
        return "harness_unloaded"
    if "disconnect" in text or "getrennt" in text:
        return "disconnected"
    if completion.get("status") == "partial":
        return "agent_partial"
    return "incomplete"


def start_run(scene, *, run_id=None, harness, max_steps, provider=None, model=None, model_parameters=None,
              instructions=None, config=None):
    """Begin tracking; consumes an armed configuration (or the default 'full')."""
    with _lock:
        previous = _trackers.get(scene.state["id"])
        if previous and previous.active:
            previous.end(scene, agent_status="superseded", reason="superseded")
        if config is None:
            config = armed_config(scene)
        disarm(scene)
        config = normalize_config(config)
        tracker = RunTracker(scene, config, run_id=run_id or uuid.uuid4().hex, harness=harness, max_steps=max_steps,
                             provider=provider, model=model, model_parameters=model_parameters,
                             instructions=instructions)
        _trackers[scene.state["id"]] = tracker
        scene.state.setdefault("agent", {})["research_run_id"] = tracker.run_id
        return tracker


def effective_config(scene):
    """Configuration that will apply to the next run (armed or default)."""
    return normalize_config(armed_config(scene))
