"""Publish sealed Phase-2A inputs and run individual baseline workers."""
from __future__ import annotations

import gc
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_source import PROJECT, ROOT, SMOKE, SOURCE_TASKS, load_json, stage_entry, launch
from scripts.phase2a_uci import MATCHED, UNIFORM, load_queries, uci_inputs
from scripts.windows_appcontainer import appcontainer_identity, worker_appcontainer_sid
from src.utils.atomic_state import replace_atomic, write_json

TRACKS = (*SOURCE_TASKS, "uci_message_injected")
BASELINES = ("ARES", "GeneralDyG", "SLADE", "RustGraph-Causal", "causal-CLDG", "TADDY")


def prepare_inputs(task):
    """Create label-free derivatives from the previously locked local slices."""
    target = ROOT / "baseline_inputs" / task
    target.mkdir(parents=True, exist_ok=True)
    name = SOURCE_TASKS.get(task, "uci_message")
    metadata = load_json(PROJECT / "data" / name / "dataset_manifest.json")
    split = metadata["split_metadata"]
    raw = PROJECT / "data" / name / metadata["file"]
    ready = target / "input_receipt.json"
    if ready.is_file():
        report = load_json(ready)
        for filename, digest in report["files_sha256"].items():
            if sha256(target / filename) != digest:
                raise ValueError(f"Baseline input changed: {filename}")
        return target

    fields = ["event_id", "user_id", "item_id", "timestamp"]
    if task in SOURCE_TASKS:
        previous = SMOKE / task / "input"
        events = pd.read_parquet(previous / "keys.parquet")[fields]
        queries = pd.DataFrame(columns=[*fields, "score_time", "variant"]).astype(
            {"event_id": "int64", "user_id": "int64", "item_id": "int64", "timestamp": "float64", "score_time": "float64"}
        )
        attrs = previous / "features.npy" if name == "reddit" else None
    else:
        stream, _ = uci_inputs()
        events = stream.iloc[:split["train_count"] + split["val_count"]][fields]
        queries = pd.concat([load_queries(path)[[*fields, "score_time"]].assign(variant=variant)
                             for variant, path in (("uniform", UNIFORM), ("source_matched", MATCHED))], ignore_index=True)
        attrs = None
    if (len(events) != split["train_count"] + split["val_count"]
            or events.timestamp.iloc[-1] != split["val_ts_range"][1]
            or events.timestamp.iloc[split["train_count"]] != split["val_ts_range"][0]):
        raise ValueError("Staged baseline stream differs from fixed split")
    filenames = ["events.parquet", "queries.parquet"]
    events.to_parquet(target / filenames[0], index=False)
    queries.to_parquet(target / filenames[1], index=False)
    write_json(ready, {"train_count": split["train_count"], "validation_only": True,
                       "raw": str(raw), "attributes": str(attrs) if attrs else None,
                       "attributes_sha256": sha256(attrs) if attrs else None,
                       "files_sha256": {key: sha256(target / key) for key in filenames}})
    return target


def baseline_worker(stage):
    import torch
    from src.baselines.phase2_replay import ResourcePause, replay_baseline

    job = load_json(stage / "job.json")
    if worker_appcontainer_sid() != job["sid"]:
        raise PermissionError("Incorrect isolated-worker token")
    denial = check_file_boundary(job["protected"])
    if set(denial.values()) != {"access_denied"}:
        raise PermissionError(f"Worker can access original data: {denial}")
    write_json(Path("isolation.json"), denial)
    for file, digest in job["staged_hashes"].items():
        if sha256(stage / file) != digest:
            raise ValueError(f"Input bytes changed: {file}")
    events = pd.read_parquet(stage / "events.parquet")
    queries = pd.read_parquet(stage / "queries.parquet")
    attributes = np.load(job["attributes"], allow_pickle=False, mmap_mode="r") if job["attributes"] else None
    if attributes is not None and sha256(Path(job["attributes"])) != job["attributes_sha256"]:
        raise ValueError("Historical numeric input hash mismatch")
    if not job.get("validation_only"):
        tags = np.where(np.arange(len(events)) < job["train_count"], "train",
                        np.where(np.arange(len(events)) < job["test_start"], "val", "test"))
    else:
        tags = None
    work = Path("run")
    work.mkdir(exist_ok=True)
    identified = work / "input_identity.json"
    payload = {"fingerprint": sha256(stage / "job.json")}
    if identified.exists() and load_json(identified) != payload:
        raise ValueError("Baseline scratch contains an incompatible run")
    write_json(identified, payload)

    def progress(phase, block):
        print(f"{job['task']} {job['model']} seed={job['seed']} {phase} block={block}", flush=True)

    started = time.perf_counter()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")
    torch.cuda.reset_peak_memory_stats()
    timing = {}
    try:
        scores = replay_baseline(job["model"], events, queries, job["train_count"], "cuda",
                                 seed=job["seed"], epochs=job["epochs"], edge_attributes=attributes,
                                 scoring_mode=job["scoring_mode"], bipartite=job["bipartite"],
                                 checkpoint=work / "last.pt", split_tags=tags, progress=progress,
                                 pause=Path("pause_requested").exists, timing=timing)
        peak = torch.cuda.max_memory_allocated() / 2**30
        if peak >= 6.3:
            raise RuntimeError(f"GPU allocated budget exceeded: {peak:.3f} GiB")
        write_json(work / "resource.json", {"seconds": time.perf_counter() - started,
                                             "peak_vram_allocated_gib": peak,
                                             "peak_vram_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
                                             **timing})
        scores.to_parquet(work / "scores.part", index=False)
        replace_atomic(work / "scores.part", work / "scores.parquet")
        write_json(work / "completion.json", {
            "scores_sha256": sha256(work / "scores.parquet"),
            "files_sha256": {"last.pt": sha256(work / "last.pt")},
            "job_sha256": payload["fingerprint"],
        })
        del scores
    except ResourcePause as error:
        print(str(error), flush=True)
        raise SystemExit(75) from None
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def run_baseline(task, model, *, on_tick=None, seed=42, timeout_ms=2_700_000, target_override=None):
    root = target_override or ROOT / task / f"seed{seed}" / model
    run = root / "run"
    if (run / "completion.json").is_file():
        stamp = load_json(run / "completion.json")
        if sha256(run / "scores.parquet") != stamp["scores_sha256"]:
            raise ValueError("Published baseline score fingerprint mismatch")
        return root
    source = prepare_inputs(task)
    inp = load_json(source / "input_receipt.json")
    stage = root / "input"
    stage.mkdir(exist_ok=True, parents=True)
    for name in inp["files_sha256"]:
        if not (stage / name).is_file():
            shutil.copy2(source / name, stage / name)
    job = {"sid": appcontainer_identity(), "task": task, "model": model, "seed": seed, "epochs": 1,
           "staged_hashes": inp["files_sha256"], "protected": {"raw_source": inp["raw"]},
           "scoring_mode": "source_node" if task in SOURCE_TASKS else "edge_pair",
           "bipartite": task in SOURCE_TASKS, "train_count": inp["train_count"], "validation_only": True,
           "attributes": inp["attributes"], "attributes_sha256": inp["attributes_sha256"]}
    write_json(stage / "job.json", job)
    stage_entry(stage, "scripts.phase2a_baselines", "baseline_worker")
    result, work = launch(stage, root, timeout_ms=timeout_ms, on_tick=on_tick)
    completed = work / "run"
    receipt = load_json(completed / "completion.json")
    if receipt["scores_sha256"] != sha256(completed / "scores.parquet"):
        raise ValueError("Invalid worker-frozen baseline scores")
    publish = root / ".publishing"
    shutil.copytree(completed, publish, dirs_exist_ok=True)
    publish.rename(run)
    write_json(root / "launch.json", result)
    return root
