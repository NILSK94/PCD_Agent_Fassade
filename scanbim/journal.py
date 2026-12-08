"""Reading the scene journal (events.jsonl)."""
from __future__ import annotations

import json
from pathlib import Path

# Snapshot keys that usually repeat between consecutive events; equal values share one object in memory.
SHARED_SNAPSHOT_KEYS = ("elements", "overlays", "planes", "experiments", "custom_tools", "reconstruction_plan")


def read_journal(path):
    """All events of a scene journal. Every event carries a snapshot of the model; equal consecutive snapshot values
    share one object, so memory is not multiplied. Unparseable lines are kept as {"_unparseable": ...}."""
    rows, prev = [], {}
    path = Path(path)
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in (line.strip() for line in f):
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                rows.append({"_unparseable": line[:200]})
                continue
            snap = row.get("snapshot") if isinstance(row, dict) else None
            if isinstance(snap, dict):
                for key in SHARED_SNAPSHOT_KEYS:
                    value = snap.get(key)
                    if value is None:
                        continue
                    if key in prev and value == prev[key]:
                        snap[key] = prev[key]
                    else:
                        prev[key] = value
            rows.append(row)
    return rows
