"""Fast, incremental per-checkpoint evaluation for the live monitor.

Separate from the agent: it only reads model states from the scene journal and the point cloud.
Distances near the model are exact (point-to-triangle); far scan points (unmodelled context)
use the distance to dense model surface samples, which only affects the far tail.
Per-component work is cached by geometry hash, so a checkpoint only pays for changed parts.

Both directions use point sets that are fixed per scan cloud, never per model state: cloud-to-model
uses one seeded sample of the whole cloud, model-to-cloud one seeded reference subset of the whole
cloud. Checkpoints of a run (and runs of different agents on the same cloud) are therefore measured
against the identical points; only the model changes.
"""
from __future__ import annotations

import copy
import hashlib
import threading
import time

import numpy as np
from scipy.spatial import cKDTree

from ..evaluation import metrics as m

SCAN_SAMPLE = 60_000
REFERENCE_LIMIT = 4_000_000   # fixed model-to-cloud reference subset per cloud (seeded, model independent)
REFERENCE_SEED = 1
MARGIN = 1.0           # model-to-cloud: crop of the fixed reference; samples farther than this use the full reference
SPACING = 0.03
NEAR = 0.25            # exact distances below this approximate distance
SUPPORT = 0.05         # model surface counts as scan-supported within this distance
EVALUATOR = "live-1.2"  # 1.1: optional per-point label evaluation; 1.2: fixed model-to-cloud reference per cloud


def _sha(vertices, faces):
    return hashlib.sha256(np.round(np.asarray(vertices, float), 5).tobytes() + np.asarray(faces, np.int64).tobytes()).hexdigest()[:16]


class SceneEvaluator:
    def __init__(self, scene_folder):
        from ..evaluation.io import load_points
        self.folder = scene_folder
        self.points, _, _, self.total = load_points(scene_folder, SCAN_SAMPLE, seed=0)
        self.full = None
        self.reference = None   # fixed model-to-cloud reference (float32), identical for every checkpoint
        self.reference_tree = None
        self.components = {}   # sha -> {"samples", "near": {index: exact distance}}
        self.lock = threading.Lock()

    def _full(self):
        if self.full is None:
            if (self.folder / "points.npy").is_file():
                self.full = np.load(self.folder / "points.npy", mmap_mode="r", allow_pickle=False)
            else:
                self.full = self.points
        return self.full

    def _reference(self):
        """Seeded subset of the WHOLE cloud, drawn once; does not depend on the model being evaluated."""
        if self.reference is None:
            full = self._full()
            total = len(full)
            if total > REFERENCE_LIMIT:
                index = np.sort(np.random.default_rng(REFERENCE_SEED).choice(total, REFERENCE_LIMIT, replace=False))
                parts = [np.asarray(full[index[k:k + 500_000]], np.float32) for k in range(0, len(index), 500_000)]
                self.reference = np.vstack(parts)
            else:
                self.reference = np.asarray(full, np.float32)
        return self.reference

    def _model_to_cloud(self, samples):
        """Exact nearest-reference distances. A crop of the fixed reference only speeds this up: every distance
        <= MARGIN is exact; the (rare) larger ones are re-queried against the whole reference."""
        ref = self._reference()
        low, high = samples.min(axis=0) - MARGIN, samples.max(axis=0) + MARGIN
        crop = ref[np.all((ref >= low) & (ref <= high), axis=1)]
        d = cKDTree(crop).query(samples, workers=-1)[0] if len(crop) else np.full(len(samples), np.inf)
        far = d > MARGIN
        if far.any():
            if self.reference_tree is None:
                self.reference_tree = cKDTree(ref)
            d[far] = self.reference_tree.query(samples[far], workers=-1)[0]
        return d

    def _component(self, vertices, faces):
        sha = _sha(vertices, faces)
        item = self.components.get(sha)
        if item is None:
            samples, _, area = m.sample_surface(vertices, faces, spacing=SPACING, max_samples=60_000, min_samples=32,
                                                seed=int(sha[:8], 16))
            item = {"sha": sha, "samples": samples, "area": area, "vertices": np.asarray(vertices, float),
                    "faces": np.asarray(faces, int), "near": None}
            self.components[sha] = item
        return item

    def evaluate(self, state):
        """Metrics of one model state (dict with elements/ifc). Thread-safe, cached per component."""
        from ..ifc_export import inspect_ifc
        started = time.time()
        with self.lock:
            _, report = inspect_ifc(copy.deepcopy(state), meshes=True)
            shapes = report.get("elements", {})
            comps = []
            for element in state.get("elements", []):
                shape = shapes.get(element["id"])
                if not shape or not shape.get("faces"):
                    continue
                item = self._component(shape["vertices"], shape["faces"])
                comps.append((element, shape, item))
            out = {"evaluator": EVALUATOR, "components": len(state.get("elements", [])), "evaluated_components": len(comps),
                   "classes": {}, "per_component": [], "scan_points_total": int(self.total), "scan_sample": int(len(self.points))}
            for _, shape, _ in comps:
                out["classes"][shape.get("class")] = out["classes"].get(shape.get("class"), 0) + 1
            if not comps:
                out["elapsed_s"] = round(time.time() - started, 2)
                return out
            samples = np.vstack([c[2]["samples"] for c in comps])
            owner = np.concatenate([np.full(len(c[2]["samples"]), k) for k, c in enumerate(comps)])
            d, _ = cKDTree(samples).query(self.points, workers=-1)   # approximate (surface samples)
            exact_min = np.full(len(self.points), np.inf)
            for element, shape, item in comps:
                if item["near"] is None:  # exact distances of scan points around this component, cached by geometry
                    lo, hi = item["vertices"].min(axis=0) - NEAR, item["vertices"].max(axis=0) + NEAR
                    idx = np.flatnonzero(np.all((self.points >= lo) & (self.points <= hi), axis=1))
                    item["near"] = (idx, m.point_to_mesh(self.points[idx], item["vertices"], item["faces"]) if len(idx) else np.empty(0))
                idx, exact = item["near"]
                if len(idx):
                    exact_min[idx] = np.minimum(exact_min[idx], exact)
            d = np.where(np.isfinite(exact_min), np.minimum(exact_min, d), d)
            st = m.stats(d)
            cov = m.coverage(d, (0.02, 0.05, 0.1))
            filt = m.filtered(d, (0.1,))
            out.update(c2m_rmse_m=st["rmse_m"], c2m_median_m=st["median_m"], c2m_p95_m=st["p95_m"],
                       within_20mm=cov["within_20mm"], within_50mm=cov["within_50mm"], within_100mm=cov["within_100mm"],
                       filtered_rmse_100mm_m=filt["filtered_rmse_100mm_m"], retained_100mm_pct=filt["retained_100mm_pct"])
            if len(self._reference()):
                m2c = self._model_to_cloud(samples)
                out["m2c_reference_points"] = int(len(self.reference))
                out.update(m2c_rmse_m=float(np.sqrt(np.mean(m2c ** 2))), m2c_p95_m=float(np.percentile(m2c, 95)),
                           supported_share=float(np.mean(m2c <= SUPPORT)))
                for k, (element, shape, item) in enumerate(comps):
                    own = m2c[owner == k]
                    out["per_component"].append({"id": element["id"], "name": element.get("name"), "class": shape.get("class"),
                                                 "m2c_rmse_m": float(np.sqrt(np.mean(own ** 2))) if len(own) else None,
                                                 "supported_share": float(np.mean(own <= SUPPORT)) if len(own) else None,
                                                 "geometry_sha": item["sha"], "area_m2": item["area"]})
            out["elapsed_s"] = round(time.time() - started, 2)
            return out
