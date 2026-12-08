"""Prepare tracked experiments by hand (Batch.bat does this automatically for datasets_incoming).

    python scripts/experiment.py arm     --scene <scene_id> --config config.yaml
    python scripts/experiment.py prepare --source-scene <scene_id> --config config.yaml [--configurations A0,A1] [--repetitions 3]
    python scripts/experiment.py matrix  --matrix matrix.yaml

``arm`` attaches a configuration to the next run on a scene (no server needed); ``prepare`` / ``matrix`` clone
scenes into isolated run scenes per configuration x repetition (the Studio must run). The prepared list is
written to ``data/research/experiments/<experiment>/experiment_matrix.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIO = "http://127.0.0.1:8766"


def _yaml(path):
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def _post(path, body, server=STUDIO):
    import httpx
    r = httpx.post(server + path, json=body, headers={"X-ScanBIM-Client": "studio"}, timeout=600)
    if r.status_code >= 400:
        raise SystemExit(f"Studio {r.status_code}: {r.text[:500]}")
    return r.json()


def main(argv=None):
    p = argparse.ArgumentParser(prog="experiment", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data"), help="ScanBIM data directory (scenes)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("arm", help="attach a configuration to the next run on a scene")
    a.add_argument("--scene", required=True)
    a.add_argument("--config", required=True)
    a = sub.add_parser("prepare", help="clone a scene into isolated run scenes per configuration x repetition")
    a.add_argument("--source-scene", required=True)
    a.add_argument("--config", required=True)
    a.add_argument("--configurations", default=None, help="comma list overriding the config's configuration")
    a.add_argument("--repetitions", type=int, default=1)
    a.add_argument("--server", default=STUDIO)
    a = sub.add_parser("matrix", help="prepare an experiment matrix (scenes x configurations x repetitions) from YAML")
    a.add_argument("--matrix", required=True)
    a.add_argument("--server", default=STUDIO)
    args = p.parse_args(argv)
    data = Path(args.data)

    if args.cmd == "arm":
        from .tracker import arm

        class _Scene:  # minimal scene handle for the armed-config path
            state = {"id": args.scene}
            folder = data / args.scene
        print(json.dumps(arm(_Scene, _yaml(args.config))["configuration_id"]))
        return 0

    from .config import normalize_config
    jobs = []
    if args.cmd == "prepare":
        base = _yaml(args.config)
        names = args.configurations.split(",") if args.configurations else [base.get("configuration", "A0_full_agent")]
        jobs.append((args.source_scene, [normalize_config({**base, "configuration": n, "repetition": r + 1})
                                         for n in names for r in range(args.repetitions)]))
    else:
        m = _yaml(args.matrix)
        for scene in m["scenes"]:
            configs = [normalize_config({**m.get("base", {}), **({"configuration": c} if isinstance(c, str) else c),
                                         "dataset_id": scene.get("dataset"), "scenario": scene.get("scenario"),
                                         "repetition": r + 1})
                       for c in m["configurations"] for r in range(m.get("repetitions", 1))]
            jobs.append((scene["scene_id"], configs))
    prepared = []
    for scene_id, configs in jobs:
        prepared += _post("/api/research/prepare", {"source_scene": scene_id, "configs": configs}, args.server)["prepared"]
    exp = configs[0]["experiment_id"]
    target = data / "research" / "experiments" / exp / "experiment_matrix.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in prepared for k in r)))
        w.writeheader()
        w.writerows(prepared)
    print(f"{len(prepared)} isolated run scenes prepared -> {target}")
    for item in prepared:
        print(f"  {item['configuration']:<40} r{item['repetition']}  {item['prompt']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
