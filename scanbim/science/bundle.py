"""Run bundles: one reconstruction run assembled from the scene journal and research capture.

Historical runs (before tracking existed) are segmented from the scene journal at
``agent_start`` events. Tracked runs additionally carry the research capture
(manifest, causal event IDs, LLM usage, IFC snapshots, visual inputs, tool archive).
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import RECONSTRUCTED, RECORDED, UNAVAILABLE


def read_jsonl(path):
    rows = []
    path = Path(path)
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    rows.append({"_unparseable": line[:200]})
    return rows


SHARED_SNAPSHOT_KEYS = ("elements", "overlays")


def read_journal(path):
    """Scene journal (events.jsonl). Every event carries a full snapshot of the model; consecutive events mostly repeat
    the same elements/overlays (hundreds of MB per run, tens of GB for a study once parsed). Equal values share one
    object with the previous event: the content is unchanged for every reader, the memory is not multiplied."""
    rows, prev = [], {}
    path = Path(path)
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:              # line by line: the duplicates are dropped as soon as they are parsed
        lines = (line.strip() for line in f)
        for line in lines:
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                rows.append({"_unparseable": line[:200]})
                continue
            _share_snapshot(row, prev)
            rows.append(row)
    return rows


def _share_snapshot(row, prev):
    if isinstance(row, dict):
        snap = row.get("snapshot")
        if isinstance(snap, dict):
            for key in SHARED_SNAPSHOT_KEYS:
                value = snap.get(key)
                if value is None:
                    continue
                if key in prev and value == prev[key]:
                    snap[key] = prev[key]
                else:
                    prev[key] = value


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except ValueError:
        return default


@dataclass
class RunBundle:
    run_id: str
    scene_id: str
    scene_folder: Path
    data_root: Path
    journal: list                       # raw scene events of this run (original objects)
    state: dict                         # scene state.json (current; may postdate the run)
    research_folder: Path | None = None
    manifest: dict | None = None
    run_info: dict | None = None
    research_events: list = field(default_factory=list)
    llm_requests: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)
    visual_inputs: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    historical: bool = False
    segment: dict = field(default_factory=dict)

    @property
    def tracked(self):
        return self.research_folder is not None

    @property
    def dataset(self):
        config = (self.manifest or {}).get("config") or {}
        return config.get("dataset_id") or _dataset_name(self.state.get("name") or self.scene_id)

    @property
    def configuration(self):
        return (self.manifest or {}).get("configuration") or ("historical" if self.historical else "A0_full_agent")

    @property
    def experiment_id(self):
        return (self.manifest or {}).get("experiment_id") or ("historical" if self.historical else "adhoc")

    @property
    def harness(self):
        if self.manifest:
            return self.manifest.get("harness")
        start = self.journal[0] if self.journal else {}
        return (start.get("args") or {}).get("harness") or ((start.get("snapshot") or {}).get("agent") or {}).get("harness")

    def availability(self):
        """Which data categories exist for this run, and how they were obtained."""
        a = {
            "tool_events": RECORDED if self.journal else UNAVAILABLE,
            "event_parent_links": RECORDED if self.tracked else RECONSTRUCTED,
            "manifest": RECORDED if self.manifest else UNAVAILABLE,
            "git_commit": RECORDED if (self.manifest or {}).get("git", {}).get("commit") else UNAVAILABLE,
            "system_prompt": RECORDED if self.research_folder and (self.research_folder / "system_prompt.txt").is_file() else UNAVAILABLE,
            "model_identity": RECORDED if any(r.get("model") for r in self.llm_requests) or (self.manifest or {}).get("model", {}).get("model") else UNAVAILABLE,
            "llm_token_usage": RECORDED if any(r.get("input_tokens") is not None for r in self.llm_requests) else (
                RECORDED if any(e["tool"] == "model_usage" for e in self.journal) else UNAVAILABLE),
            "llm_latency": RECORDED if any(r.get("latency_ms") is not None for r in self.llm_requests) else UNAVAILABLE,
            "api_cost": RECORDED if any(r.get("cost") is not None for r in self.llm_requests) else UNAVAILABLE,
            "ifc_snapshots": RECORDED if any(s.get("ifc_file") for s in self.snapshots) else (
                RECONSTRUCTED if any((e.get("snapshot") or {}).get("elements") for e in self.journal) else UNAVAILABLE),
            "visual_inputs_submitted": RECORDED if self.visual_inputs else UNAVAILABLE,
            "visualisations_generated": RECORDED if any(e["tool"] == "request_view" for e in self.journal) else UNAVAILABLE,
            "tool_source_code": RECORDED if self.tools else (RECONSTRUCTED if (self.data_root / ".scanbim-plugins").is_dir() else UNAVAILABLE),
            "decisions": RECORDED if any(e["tool"] == "record_decision" for e in self.journal) else UNAVAILABLE,
            "plan_hypotheses": RECORDED if any(e["tool"] == "update_reconstruction_plan" for e in self.journal) else UNAVAILABLE,
            "termination_reason": RECORDED if (self.run_info or {}).get("termination") else RECONSTRUCTED,
            "human_interventions": RECORDED,
            "timelapse": RECORDED if any(self.scene_folder.glob("timelapse-*")) else UNAVAILABLE,
        }
        return a


def _dataset_name(name):
    stem = Path(str(name)).name.split(" [")[0]
    for suffix in (" - Cloud.pcd", ".pcd", ".ply", ".xyz", ".txt", ".las", ".laz"):
        stem = stem.replace(suffix, "")
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem.strip()) or "dataset"


def segment_runs(journal):
    """Split a scene journal into agent runs: [agent_start, next agent_start/end-of-journal)."""
    starts = [i for i, e in enumerate(journal) if e.get("tool") == "agent_start"]
    segments = []
    for k, i in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(journal)
        stop = next((j for j in range(i, end) if journal[j].get("tool") == "agent_end"), None)
        last = stop + 1 if stop is not None else end
        # human events after agent_end belong to the scene, not the run
        segments.append({"start_index": i, "end_index": last, "start_seq": journal[i].get("seq"),
                         "end_seq": journal[last - 1].get("seq"), "closed": stop is not None})
    return segments


def _research_run_id(event):
    args = event.get("args") or {}
    snap_agent = (event.get("snapshot") or {}).get("agent") or {}
    return args.get("research_run_id") or snap_agent.get("research_run_id") or snap_agent.get("external_run_id")


def load_scene_runs(scene_folder, research_root=None):
    scene_folder = Path(scene_folder)
    data_root = scene_folder.parent
    research_root = Path(research_root) if research_root else data_root / "research"
    journal = read_journal(scene_folder / "events.jsonl")
    state = read_json(scene_folder / "state.json", {})
    bundles = []
    for segment in segment_runs(journal):
        events = journal[segment["start_index"]:segment["end_index"]]
        rid = _research_run_id(events[0])
        folder = research_root / "runs" / rid if rid else None
        tracked = bool(folder and (folder / "manifest.json").is_file())
        run_id = rid if tracked else f"hist-{scene_folder.name}-{segment['start_seq']}"
        bundle = RunBundle(run_id=run_id, scene_id=scene_folder.name, scene_folder=scene_folder, data_root=data_root,
                           journal=events, state=state, historical=not tracked, segment=segment)
        if tracked:
            bundle.research_folder = folder
            bundle.manifest = read_json(folder / "manifest.json")
            bundle.run_info = read_json(folder / "run.json")
            bundle.research_events = read_jsonl(folder / "events.jsonl")
            bundle.llm_requests = read_jsonl(folder / "llm_requests.jsonl")
            bundle.snapshots = read_jsonl(folder / "snapshots.jsonl")
            bundle.visual_inputs = read_jsonl(folder / "visual_inputs.jsonl")
            bundle.tools = read_jsonl(folder / "tools.jsonl")
        bundles.append(bundle)
    return bundles


def discover(data_root, research_root=None):
    data_root = Path(data_root)
    bundles = []
    for state in sorted(data_root.glob("*/state.json")):
        bundles.extend(load_scene_runs(state.parent, research_root))
    return bundles


def load_state_file(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))
