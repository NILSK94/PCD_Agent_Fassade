"""Reproducibility manifest: code, environment, model, prompts, input data, hardware."""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("numpy", "scipy", "ifcopenshell", "shapely", "fastapi", "Pillow", "httpx", "matplotlib")


def sha256_text(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


import functools


@functools.lru_cache(maxsize=1)
def _cached(name):
    return {"git": git_state, "software": software_versions, "hardware": hardware, "sandbox": sandbox_state}[name]()


def git_state():
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD")
    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None,
            "changed_files": status.splitlines() if status else [],
            "diff_sha256": sha256_text(diff) if diff is not None else None,
            "available": status is not None}


def software_versions():
    versions = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    from ..runtime_version import VERSION, PROTOCOL_REVISION, LOADED_SOURCE_HASH
    versions.update(scanbim_workflow=VERSION, protocol_revision=PROTOCOL_REVISION,
                    scanbim_source_sha256=LOADED_SOURCE_HASH)
    adapter = ROOT / "scanbim" / "mcp_server.py"   # Codex adapter (MCP server)
    versions["mcp_adapter_sha256"] = hashlib.sha256(adapter.read_bytes()).hexdigest() if adapter.is_file() else None
    return versions


def _memory_bytes():
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.ullTotalPhys)
        except (OSError, AttributeError):
            return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def hardware():
    gpu = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        gpu = out.stdout.strip().splitlines() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        gpu = None
    return {"os": platform.platform(), "machine": platform.machine(), "processor": platform.processor() or None,
            "cpu_count": os.cpu_count(), "memory_bytes": _memory_bytes(), "gpu": gpu,
            "note": "The LLM runs at the provider; local hardware affects tool and sandbox time only."}


def sandbox_state():
    from ..experiments import docker_status, IMAGE
    status = docker_status()
    return {"image": IMAGE, "image_id": status.get("image_id"), "available": status.get("available"),
            "limits": {"memory_mb": 512, "cpus": 1, "network": False}}


def build_manifest(scene, config, *, run_id, harness, provider=None, model=None, model_parameters=None,
                   instructions=None, max_steps=None, repository=None):
    from ..engineering_guidance import ENGINEERING_GUIDANCE
    from ..tools import CATALOG
    import json
    catalog_text = json.dumps(CATALOG, sort_keys=True, ensure_ascii=False)
    meta = scene.cloud_metadata or {}
    return {
        "schema": "scanbim-research-manifest/1",
        "run_id": run_id,
        "experiment_id": config["experiment_id"],
        "configuration": config["configuration"],
        "configuration_id": config["configuration_id"],
        "repetition": config.get("repetition"),
        "scenario": config.get("scenario"),
        "scene_id": scene.state["id"],
        "scene_name": scene.state.get("name"),
        "harness": harness,
        "model": {"provider": provider, "model": model, "parameters": model_parameters or {},
                  "note": "For external harnesses the provider/model are also recorded per LLM request when reported."},
        "prompts": {
            "system_prompt_sha256": sha256_text(instructions) if instructions is not None else None,
            "system_prompt_chars": len(instructions) if instructions is not None else None,
            "engineering_guidance_sha256": sha256_text(ENGINEERING_GUIDANCE),
            "engineering_guidance_included": bool(instructions and ENGINEERING_GUIDANCE.strip() in instructions)
            if instructions is not None else None,
            "tool_catalog_sha256": sha256_text(catalog_text),
            "tool_count": len(CATALOG),
        },
        "input": {"source_hash": scene.state.get("source_hash"), "point_count": int(len(scene.points)),
                  "bounds": scene.bounds, "unit": scene.state.get("unit"), "input_unit": scene.state.get("input_unit"),
                  "color_source": meta.get("color_source", scene.state.get("color_source")),
                  "source_bytes": scene.state.get("source_bytes"),
                  "initial_elements": len(scene.state.get("elements", [])),
                  "initial_model_revision": scene.state.get("model_revision")},
        "budget": {**config["budget"], "max_steps_effective": max_steps},
        "seeds": {**config.get("seeds", {}), "point_sampling_seed": 17,
                  "note": "LLM sampling seeds are provider-controlled and usually unavailable (null)."},
        "git": git_state(),
        "software": _cached("software"),
        "hardware": _cached("hardware"),
        "sandbox": _cached("sandbox"),
        "tool_repository": repository,
        "config": config,
    }
