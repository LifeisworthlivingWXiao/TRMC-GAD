"""Run or resume the UCI M0-M4 validation matrix with both frozen query tables."""
from __future__ import annotations

import argparse
import gc
import shutil
import time
from pathlib import Path

import pandas as pd

from scripts.cp02_worker import check_file_boundary
from scripts.phase2a_source import MODES, PROJECT, ROOT, launch, load_json, stage_entry
from scripts.phase2a_uci import MATCHED, UNIFORM, load_queries, uci_inputs
from scripts.evaluate_cp02 import sha256
from scripts.windows_appcontainer import appcontainer_identity, worker_appcontainer_sid
from src.utils.atomic_state import write_json


def worker(stage):
    import torch

    from scripts.run_mvp import run_edge_validation

    job = load_json(stage / "job.json")
    denial = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denial.values()) != {"access_denied"}:
        raise PermissionError(f"Raw-file isolation check failed: {denial}")
    write_json(Path("isolation.json"), denial)
    if any(mode != "M0" for mode in job["modes"]) and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")

    events = pd.read_parquet(stage / "events.parquet")
    queries = pd.read_parquet(stage / "queries.parquet")
    protocol = job.get("protocol", {})
    if not job.get("validation_only", True):
        import numpy as np
        rows = np.arange(len(events))
        protocol = {**protocol, "split_tags": np.where(rows < job["train_count"], "train",
                          np.where(rows < job["test_start"], "val", "test"))}
    for mode in job["modes"]:
        run = Path("runs") / mode
        run.mkdir(parents=True, exist_ok=True)
        completion = run / "completion.json"
        if completion.is_file():
            if sha256(run / "scores.parquet") != load_json(completion)["scores_sha256"]:
                raise ValueError(f"Stored scores changed for {mode}")
            continue
        clock = time.perf_counter()
        device = torch.device("cpu" if mode == "M0" else "cuda")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(f"Start UCI {mode} seed={job['seed']}", flush=True)
        timing = {}
        scores = run_edge_validation(events, queries, job["train_count"], device,
                                     mode=mode, seed=job["seed"], epochs=job["epochs"],
                                     checkpoint=run / "last.pt", timing=timing, **protocol)
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        if peak >= 6.3:
            raise RuntimeError(f"{mode} exceeded GPU budget {peak}")
        scores.to_parquet(run / "scores.part", index=False)
        (run / "scores.part").replace(run / "scores.parquet")
        write_json(completion, {
            "scores_sha256": sha256(run / "scores.parquet"),
            "files_sha256": {p.name: sha256(p) for p in run.glob("*.pt")},
            "mode": mode, "seed": job["seed"], "seconds": time.perf_counter() - clock,
            "peak_vram_allocated_gib": peak,
            "peak_vram_reserved_gib": torch.cuda.max_memory_reserved()/2**30 if device.type=="cuda" else 0.0,
            **timing,
        })
        del scores
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        print(f"Complete UCI {mode}", flush=True)


def run_uci(modes=MODES, *, on_tick=None, target_override=None):
    target = target_override or ROOT / "uci_message_injected" / "seed42"
    stage = target / "input"
    stage.mkdir(parents=True, exist_ok=True)
    folder = PROJECT / "data/uci_message"
    manifest = load_json(folder / "dataset_manifest.json")
    events, splits = uci_inputs()
    n = splits["train_count"]
    events.iloc[:n + splits["val_count"]].to_parquet(stage / "events.parquet", index=False)
    queries = pd.concat([load_queries(path).drop(columns=["anchor_event_id"], errors="ignore").assign(variant=variant)
                         for variant, path in [("uniform", UNIFORM), ("source_matched", MATCHED)]], ignore_index=True)
    queries.to_parquet(stage / "queries.parquet", index=False)
    write_json(stage / "job.json", {"seed": 42, "epochs": 1, "modes": list(modes), "sid": appcontainer_identity(),
                                    "train_count": n, "protected": {"raw": str(folder / manifest["file"])}})
    stage_entry(stage, "scripts.phase2a_edge", "worker")
    result, work = launch(stage, target, timeout_ms=900_000, on_tick=on_tick)
    for mode in modes:
        src = work / "runs" / mode
        if load_json(src / "completion.json")["scores_sha256"] != sha256(src / "scores.parquet"):
            raise ValueError(f"Invalid score receipt for {mode}")
        dest = target / mode
        if not dest.exists():
            tmp = dest.with_name(f".{mode}.staging")
            shutil.copytree(src, tmp, dirs_exist_ok=True)
            tmp.rename(dest)
    write_json(target / "launch.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    run_uci(parser.parse_args().modes)
