"""Score the new Dual-Matched cohort with the six original frozen adapters."""
from __future__ import annotations

import gc
from pathlib import Path
import shutil

import pandas as pd

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES
from scripts.phase2a_source import V1_BASE, V1_PROJECT, V2_ROOT, launch, load_json, stage_entry
from scripts.run_v2_validation import UCI, publish, uci_val_inputs
from scripts.windows_appcontainer import appcontainer_identity, worker_appcontainer_sid
from src.utils.atomic_state import replace_atomic, write_json


def worker(stage):
    import torch
    from src.baselines.phase2_replay import replay_baseline

    job = load_json(stage / "job.json")
    denied = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denied.values()) != {"access_denied"}:
        raise PermissionError(f"Raw stream access boundary failed: {denied}")
    write_json(Path("isolation.json"), denied)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required")
    events = pd.read_parquet(stage / "events.parquet")
    dual = pd.read_parquet(stage / "queries.parquet")
    for model, digest in job["checkpoints"].items():
        root = Path("runs") / model
        root.mkdir(parents=True, exist_ok=True)
        score_file = root / "scores.parquet"
        completion = root / "completion.json"
        if completion.is_file():
            if sha256(score_file) != load_json(completion)["scores_sha256"]:
                raise ValueError(f"Prior Dual-Matched scores edited for {model}")
            continue
        path = stage / "checkpoints" / (model + ".pt")
        if sha256(path) != digest:
            raise ValueError(f"Frozen checkpoint bytes changed for {model}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["epochs_done"] != 1:
            raise ValueError("This validation adapter is restricted to completed v1.3 checkpoints")
        torch.cuda.reset_peak_memory_stats()
        timing = {}
        scores = replay_baseline(model, events, dual, job["train_count"], "cuda",
                                 seed=42, epochs=1, scoring_mode="edge_pair", checkpoint=path, timing=timing)
        peak = torch.cuda.max_memory_allocated() / 2**30
        if peak >= 6.3:
            raise RuntimeError(f"{model} exceeded GPU allocated budget")
        temp = score_file.with_suffix(".part")
        scores.to_parquet(temp, index=False)
        replace_atomic(temp, score_file)
        write_json(completion, {
            "scores_sha256": sha256(score_file), "source_checkpoint_sha256": digest,
            "peak_vram_allocated_gib": peak, "peak_vram_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
            **timing,
        })
        print(f"Published frozen {model} validation replay, peak allocated {peak:.3f} GiB", flush=True)
        del scores, checkpoint
        gc.collect()
        torch.cuda.empty_cache()


def run():
    folder = V2_ROOT / "baseline_dual_replay"
    stage = folder / "input"
    ports = folder / "scores"
    stage.joinpath("checkpoints").mkdir(parents=True, exist_ok=True)
    if all((ports / model / "completion.json").exists() for model in BASELINES):
        for model in BASELINES:
            directory = ports / model
            publish(directory, directory, load_json(directory / "completion.json"))
        return
    prefix, n, queries = uci_val_inputs()
    prefix.to_parquet(stage / "events.parquet", index=False)
    queries["dual_matched"][["event_id","user_id","item_id","timestamp","score_time"]].to_parquet(
        stage / "queries.parquet", index=False
    )
    checkpoint_hashes = {}
    for model in BASELINES:
        archived = V1_BASE / "phase2_val_ablation" / UCI / "seed42" / model / "run"
        snapshot = load_json(archived / "completion.json")
        digest = snapshot["files_sha256"]["last.pt"]
        original = archived / "last.pt"
        if sha256(original) != digest or sha256(archived / "scores.parquet") != snapshot["scores_sha256"]:
            raise ValueError(f"Prior checkpoint or scores changed: {model}")
        stored = stage / "checkpoints" / (model + ".pt")
        if not stored.exists():
            shutil.copy2(original, stored)
        checkpoint_hashes[model] = digest
    write_json(stage / "job.json", {"sid": appcontainer_identity(), "train_count": n, "checkpoints": checkpoint_hashes,
                                   "protected": {"raw_uci": str(V1_PROJECT / "data/uci_message/CollegeMsg.txt.gz")}})
    stage_entry(stage, "scripts.v2_dual_baselines", "worker")
    receipt, work = launch(stage, folder, timeout_ms=900_000)
    ports.mkdir(exist_ok=True)
    for model in BASELINES:
        source = work / "runs" / model
        publish(source, ports / model, load_json(source / "completion.json"))
    write_json(folder / "launch.json", receipt)


if __name__ == "__main__":
    run()
