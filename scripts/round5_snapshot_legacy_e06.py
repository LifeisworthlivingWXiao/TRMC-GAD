"""Snapshot the pre-audit Reddit E06 numbers (node-id-indexed attributes) as evidence.

The audit showed ``features.npy`` is event-aligned while the first E06 wiring indexed it
by node id; those numbers stay on record as F5-08 evidence before the causal rerun
overwrites the per-seed metrics files.
"""
from __future__ import annotations

import json
from pathlib import Path

BRANCH = Path(__file__).resolve().parents[1]
OUT = BRANCH / "outputs/mvp_v2.2/round5"
TARGET = OUT / "e06_reddit_legacy_node_indexed.json"


def collect() -> dict:
    records = {}
    for variant in ("e06_reddit_weighted", "e06_reddit_equal"):
        for folder in sorted((OUT / variant).glob("seed*")):
            path = folder / "e06_metrics.json"
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            records.setdefault(variant, {})[folder.name] = {
                "auroc": data["metrics"]["auroc"], "ap": data["metrics"]["ap"],
                "seconds": data.get("seconds"),
            }
    return records


if __name__ == "__main__":
    payload = {"note": "node-id-indexed attributes (illegal: features.npy is event-aligned); "
                       "superseded by causal streaming attributes",
               "records": collect()}
    TARGET.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
