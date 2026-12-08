"""Run curation for the evaluation monitor: which recorded runs form a study, which are fragments of one.

Nothing is deleted or hidden. Every run keeps its own view; curation only assigns a role that the study
view and the run list use:

* ``study``        - the primary run of a prepared batch scene (one per bridge x harness x configuration x repetition);
* ``continuation`` - a later run on the same batch scene (resumed after a provider quota, a reconnect or a
                     supervision timeout). It is merged into its primary run for study statistics;
* ``superseded``   - a run on a scene the batch archived and replaced by a fresh scene (``archived_runs``);
* ``standalone``   - a batch run outside a multi-agent study (single dataset, single harness);
* ``exploratory``  - interactive/legacy runs that no batch prepared.

Roles come from the batch state files (``datasets_incoming/**/batch_state.json``) and the research run
records only. Manual notes can be added in ``<monitor cache>/curation.json`` as
``{"runs": {"<run_id>": {"note": "...", "role": "..."}}}``; they override the derived role.
"""
from __future__ import annotations

import json
from pathlib import Path

ROLE_LABEL = {"study": "study run", "continuation": "continuation", "superseded": "superseded attempt",
              "standalone": "standalone", "exploratory": "exploratory"}


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def batch_index(project_root):
    """scene_id -> what the batch prepared it for (current or archived)."""
    out = {}
    for f in sorted(Path(project_root, "datasets_incoming").glob("**/batch_state.json")):
        if "_archive" in f.parts:
            continue
        state = _read(f) or {}
        folder = f.parent
        harnesses = set()
        for bridge, e in (state.get("bridges") or {}).items():
            for p in e.get("prepared") or []:
                harnesses.add(p.get("harness"))
        for bridge, e in (state.get("bridges") or {}).items():
            base = {"bridge": bridge, "batch_folder": str(folder), "points": e.get("points"),
                    "multi_agent": len(harnesses) > 1}
            for p in e.get("prepared") or []:
                out[p["scene_id"]] = {**base, "current": True, "experiment_id": p.get("experiment_id"),
                                      "harness": p.get("harness"), "configuration": p.get("configuration"),
                                      "repetition": p.get("repetition"), "result": p.get("result"),
                                      "attempts": p.get("attempts") or []}
            for a in e.get("archived_runs") or []:
                for p in a.get("prepared") or []:
                    out.setdefault(p["scene_id"], {**base, "current": False, "experiment_id": p.get("experiment_id"),
                                                   "harness": p.get("harness"), "configuration": p.get("configuration"),
                                                   "repetition": p.get("repetition"), "result": p.get("result"),
                                                   "attempts": p.get("attempts") or [], "archive_reason": a.get("reason"),
                                                   "archive": a.get("archive")})
    return out


def repository_of(bundle):
    """Root of the tool repository the run started with (sequential study repository or the shared one)."""
    folder = bundle.research_folder
    if not folder:
        return None
    ini = _read(Path(folder) / "tool-repository-initial.json") or {}
    return ini.get("root")


def classify(runs, index, overrides=None):
    """runs: list of dicts with run_id, scene_id, t0, status, harness, experiment_id, repository.

    Returns run_id -> curation record."""
    overrides = (overrides or {}).get("runs") or {}
    by_scene = {}
    for r in runs:
        by_scene.setdefault(r["scene_id"], []).append(r)
    out = {}
    for scene, rs in by_scene.items():
        rs = sorted(rs, key=lambda r: r.get("t0") or 0)
        b = index.get(scene)
        for i, r in enumerate(rs):
            rec = {"role": "exploratory", "include": False, "primary": r["run_id"], "parts": [r["run_id"]], "flags": [],
                   "reason": "No batch prepared this scene (interactive or legacy run).", "bridge": r.get("dataset"),
                   "experiment_id": r.get("experiment_id"), "harness": r.get("harness"), "batch": None}
            if b:
                rec.update(bridge=b["bridge"], experiment_id=b["experiment_id"], harness=b["harness"] or r.get("harness"),
                           batch={"completion": (b.get("result") or {}).get("completion"),
                                  "status": (b.get("result") or {}).get("status"),
                                  "attempts": len(b.get("attempts") or []),
                                  "cost_usd_equivalent": (b.get("result") or {}).get("cost_usd_equivalent"),
                                  "turns": (b.get("result") or {}).get("turns")})
                if not b["current"]:
                    rec.update(role="superseded", reason="Scene archived by the batch and replaced by a fresh scene: "
                               + (b.get("archive_reason") or "no reason recorded"), archive=b.get("archive"))
                elif i == 0:
                    rec.update(role="study" if b["multi_agent"] else "standalone", include=b["multi_agent"],
                               parts=[x["run_id"] for x in rs],
                               reason="Primary run of the batch scene." + (f" Continued in {len(rs) - 1} later run(s) on the same scene."
                                                                          if len(rs) > 1 else ""))
                    if len(rs) > 1:
                        rec["flags"].append({"interrupted by provider quota": "quota_interrupted",
                                             "waiting for provider quota": "quota_interrupted",
                                             "not closed": "interrupted"}.get(r.get("status"), "interrupted"))
                else:
                    rec.update(role="continuation", primary=rs[0]["run_id"], parts=[x["run_id"] for x in rs],
                               reason=f"Resumed on the same batch scene as run {rs[0]['run_id'][:10]}; merged into it for the study.")
                repo = r.get("repository") or ""
                # per part, not inherited by the primary: which tool repository this part actually worked with
                rec["repository_kind"] = None if not repo else ("sequential" if "repositories" in Path(repo).parts else "shared")
                if rec["repository_kind"] == "shared":
                    rec["flags"].append("shared_repository")
                    rec["reason"] += (" Protocol deviation: this part started with the shared interactive tool repository"
                                      " instead of the agent's sequential study repository.")
            ov = overrides.get(r["run_id"]) or {}
            if ov.get("role") in ROLE_LABEL:
                rec["role"] = ov["role"]
                rec["include"] = ov["role"] == "study"
            if ov.get("note"):
                rec["note"] = ov["note"]
            rec["label"] = ROLE_LABEL[rec["role"]]
            out[r["run_id"]] = rec
    # a primary run inherits the flags of its continuations (the logical run is affected)
    for rid, rec in out.items():
        if rec["role"] == "continuation" and rec["primary"] in out:
            p = out[rec["primary"]]
            for f in rec["flags"]:
                if f not in p["flags"]:
                    p["flags"].append(f)
    return out
