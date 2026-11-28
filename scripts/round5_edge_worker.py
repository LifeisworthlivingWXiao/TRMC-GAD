"""Round 5 E06 worker: M4 edge-pair scoring with and without Q75 reliability weighting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_source import load_json
from scripts.windows_appcontainer import worker_appcontainer_sid
from src.utils.atomic_state import write_json


def worker(stage: Path) -> None:
    job = load_json(stage / "job.json")
    denied = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denied.values()) != {"access_denied"}:
        raise PermissionError(f"Raw dataset access was not blocked: {denied}")
    for name, digest in job["inputs"].items():
        if sha256(stage / name) != digest:
            raise ValueError(f"Staged input fingerprint mismatch: {name}")
    write_json(Path("isolation.json"), denied)
    torch.set_num_threads(2)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")
    torch.cuda.reset_peak_memory_stats()
    events = pd.read_parquet(stage / "events.parquet")[
        ["event_id", "user_id", "item_id", "timestamp"]]
    queries = pd.read_parquet(stage / "queries.parquet")[
        ["event_id", "user_id", "item_id", "timestamp", "score_time"]]
    from src.models.edge_smoke import run_edge_smoke
    attributes = np.load(stage / "features.npy", mmap_mode="r", allow_pickle=False) if job["attributes"] else None
    if job["bipartite"]:
        from src.baselines.phase2_replay import encode_identities
        u, v, _, _, _ = encode_identities(events, queries, bipartite=True)
        events = events.assign(user_id=u, item_id=v)
    timing = {}
    data = run_edge_smoke(events, queries, job["train_count"], torch.device("cuda"), mode="M4",
                          seed=job["seed"], epochs=job["epochs"], reliability_q75=True,
                          reliability_weights=job["reliability_weights"], attributes=attributes, timing=timing)
    frame = data[["event_id", "final_score"]].copy()
    frame.to_parquet("edge.parquet", index=False)
    write_json(Path("worker_receipt.json"), {
        "reliability_weights": job["reliability_weights"],
        "reliability_q75": True,
        "scoring_mode": "edge_pair",
        "bipartite": job["bipartite"],
        "attribute_protocol": "source_last_committed_event" if attributes is not None else "none",
        "input_sha256": job["inputs"],
        "timing": timing,
        "rows": int(len(frame)),
        "mean_final_score": float(np.mean(frame.final_score)),
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "files_sha256": {"edge.parquet": sha256(Path("edge.parquet"))},
    })
