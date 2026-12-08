"""Isolated run scenes: identical input data, fresh reconstruction state."""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid

import numpy as np

SOURCE_FILES = ("points.npy", "colors.npy", "preview.npz", "cloud.json", "source.npz")


def _link_or_copy(source, target):
    try:
        os.link(source, target)  # read-only data: hard links avoid duplicating large clouds
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def clone_scene(store, source, name=None, labels=None):
    """New scene with the same source point data and an empty reconstruction state."""
    from ..model import Scene
    sid = uuid.uuid4().hex[:12]
    folder = store.root / sid
    folder.mkdir()
    methods = {}
    for filename in SOURCE_FILES:
        path = source.folder / filename
        if path.is_file():
            methods[filename] = _link_or_copy(path, folder / filename)
    if (folder / "points.npy").is_file():
        points = np.load(folder / "points.npy", mmap_mode="r", allow_pickle=False)
        colors = np.load(folder / "colors.npy", mmap_mode="r", allow_pickle=False)
    else:
        with np.load(folder / "source.npz", allow_pickle=False) as data:
            points, colors = data["points"], data["colors"]
    scene = Scene(folder, points, colors)
    scene.state.update(name=name or source.state["name"], source_hash=source.state["source_hash"], unit="m",
                       input_unit=source.state.get("input_unit", "m"), source_bytes=source.state.get("source_bytes"),
                       import_method="research-clone")
    store.scenes[sid] = scene
    scene.event("import", {"name": scene.state["name"], "clone_of": source.state["id"], "labels": labels or {}},
                {"points": int(len(points)), "source_hash": scene.state["source_hash"], "files": methods},
                actor="system")
    return scene


def prepare_runs(store, source, configs):
    """configs: list of normalized configurations; arms one fresh scene per entry."""
    from .tracker import arm
    prepared = []
    for config in configs:
        label = f"{config['experiment_id']} {config['configuration']} r{config.get('repetition') or 1}"
        scene = clone_scene(store, source, name=f"{source.state['name']} [{label}]",
                            labels={k: config.get(k) for k in ("experiment_id", "configuration", "repetition", "dataset_id")})
        arm(scene, config)
        prepared.append({"scene_id": scene.state["id"], "experiment_id": config["experiment_id"],
                         "configuration": config["configuration"], "configuration_id": config["configuration_id"],
                         "repetition": config.get("repetition"), "prepared_at": time.time()})
    return prepared


def prompt_for(scene_id, max_steps=None):
    """The task text to paste into Codex (identical across configurations)."""
    return (f"Connect with scanbim_connect(scene_id=\"{scene_id}\""
            + (f", max_steps={max_steps}" if max_steps else "") + ") and reconstruct the structure as IFC.")


def write_matrix(path, prepared):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prepared, indent=1), encoding="utf-8")
