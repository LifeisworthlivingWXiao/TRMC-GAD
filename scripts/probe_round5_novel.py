"""Diagnostic probe: how many UCI training positives are genuinely novel (C_uv == 0)?"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BRANCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BRANCH))
from src.data.base_temporal import pre_event_block_ranges  # noqa: E402
from src.models.dual_view import PairPrefix, activity, novel_matched_alternatives  # noqa: E402
from scripts.phase2a_source import load_json  # noqa: E402

STAGE = BRANCH / "outputs/mvp_v2.2/round5/e00_control/seed42/input"


def main() -> None:
    events = pd.read_parquet(STAGE / "events.parquet")
    train = load_json(STAGE / "job.json")["train_count"]
    u, v, t = (events[k].to_numpy() for k in ("user_id", "item_id", "timestamp"))
    split = np.where(np.arange(len(t)) < train, "train", "val")
    blocks = list(pre_event_block_ranges(t, split, 256))
    prefix = PairPrefix(int(max(u.max(), v.max())) + 1)
    rng = np.random.default_rng(42)
    total = novel = drawable = 0
    per_block = []
    for a, b in blocks:
        if a >= train:
            break
        i, j = u[a:b], v[a:b]
        for x, y in zip(i, j):
            total += 1
            if y not in prefix.shared[x]:
                novel += 1
        rows, _ = novel_matched_alternatives(prefix, i, j, float(t[a]), rng, 1)
        drawable += len(rows)
        per_block.append((a, b, len(i), novel, len(rows)))
        prefix.commit(i, j, float(t[b - 1]), np.empty((len(i), 0), np.float32))
    print(f"train rows={total} novel positives={novel} ({novel/total:.3%})")
    print(f"novel negatives drawable={drawable}")
    print("first blocks (a,b,rows,cum_novel,drawable):", per_block[:5])


if __name__ == "__main__":
    main()
