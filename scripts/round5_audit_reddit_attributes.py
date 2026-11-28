"""Audit the locked Reddit Train/Val row mapping, without loading labels."""
from pathlib import Path
from hashlib import file_digest
import json

import numpy as np
import pandas as pd

from src.data.base_temporal import pre_event_block_ranges

BRANCH = Path(__file__).resolve().parents[1]
OUT = BRANCH / "outputs/mvp_v2.2/round5"
R4 = OUT.parent / "residual_rounds/round4/causal_validation/source_inputs/reddit_state_change"
FIELDS = {"event_id", "user_id", "item_id", "timestamp"}
BASELINES = ("ARES", "GeneralDyG", "SLADE", "RustGraph-Causal", "causal-CLDG", "TADDY")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    locked = json.loads((R4 / "receipt.json").read_text(encoding="utf-8"))
    for filename in ("events.parquet", "features.npy"):
        if digest(R4 / filename) != locked["inputs"][filename]:
            raise ValueError(f"Reddit source has changed: {filename}")
    events = pd.read_parquet(R4 / "events.parquet")
    if set(events) != FIELDS or not events.event_id.is_unique:
        raise ValueError("Expected unique label-free Reddit event keys")
    feats = np.load(R4 / "features.npy", mmap_mode="r", allow_pickle=False)
    if len(feats) != len(events) or len(events) != locked["train_count"] + locked["val_count"]:
        raise ValueError("Expected event-aligned Train/Val attributes")
    t, u, v = (events[name].to_numpy() for name in ("timestamp", "user_id", "item_id"))
    if not events.timestamp.is_monotonic_increasing or not events.event_id.is_monotonic_increasing:
        raise ValueError("Reddit streams are out of staged event order")
    split = np.where(np.arange(len(t)) < locked["train_count"], "train", "val")
    # Reproduce only the legacy index selection on timestamps. No invalid scores are evaluated.
    cutoffs = np.empty_like(t)
    for a, b in pre_event_block_ranges(t, split, 256):
        cutoffs[a:b] = t[a]
    unsafe = (t[u] >= cutoffs) | (t[v] >= cutoffs)
    replay_jobs = []
    replay_root = R4.parents[2] / "memory_gate/reddit_state_change"
    for baseline in BASELINES:
        for seed in (42, 43, 44):
            folder = replay_root / f"seed{seed}" / baseline
            job = json.loads((folder / "input/job.json").read_text(encoding="utf-8"))
            receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
            if (job["seed"] != seed or job["models"] != [baseline] or job["scoring_mode"] != "source_node"
                    or not job["attributes"] or job["inputs"] != receipt["input_hashes"]
                    or receipt["isolation"] != {"raw_reddit": "access_denied"}
                    or any(job["inputs"][key] != expected for key, expected in locked["inputs"].items())):
                raise ValueError(f"Reddit Round 4 baseline provenance mismatch: {folder}")
            score = baseline + ".parquet"
            sha = digest(folder / score)
            if sha != receipt["files"][score]:
                raise ValueError(f"Reddit Round 4 baseline score changed: {folder}")
            replay_jobs.append({"model": baseline, "seed": seed, "job": str((folder/"input/job.json").relative_to(BRANCH)),
                                "score_sha256": sha})
    report = {
        "validation_only": True,
        "test_access": False,
        "feature_sha256": locked["inputs"]["features.npy"],
        "event_sha256": locked["inputs"]["events.parquet"],
        "shape": list(feats.shape), "dtype": str(feats.dtype),
        "event_key_unique": bool(events.event_id.is_unique),
        "round4_replay_jobs": replay_jobs,
        "train_rows": locked["train_count"], "val_rows": locked["val_count"],
        "source_dest_namespace_overlap_raw_ids": int(len(np.intersect1d(u, v))),
        "legacy_target_id_index_uses_current_or_future_row_lower_bound": {
            key: int(unsafe[split == key].sum()) for key in ("train", "val")
        },
        "interpretation": "Counts only the two scored endpoints; legacy neighbor lookups are excluded.",
    }
    out = OUT / "checkpoint_b/reddit_locked_alignment.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

