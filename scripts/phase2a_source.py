"""Isolated source-node train/validation ablations on locked Reddit and Bitcoin inputs."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.windows_appcontainer import appcontainer_identity, launch_worker, worker_appcontainer_sid
from src.utils.atomic_state import write_json

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "outputs/mvp_v1.3"
ROOT = BASE / "phase2_val_ablation"
SMOKE = BASE / "phase2_smoke"
V2_ROOT = PROJECT / "outputs/mvp_v2.2"
V1_PROJECT = PROJECT.parents[1] if (PROJECT / "V1_3_READONLY.json").is_file() else PROJECT
V1_BASE = V1_PROJECT / "outputs/mvp_v1.3"
SOURCE_TASKS = {"reddit_state_change": "reddit", "bitcoin_otc_real": "bitcoin_otc"}
MODES = ("M0", "M1", "M2", "M3", "M4")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def worker(stage):
    import torch

    from scripts.run_mvp import run_single_experiment
    from src.data.base_temporal import assign_atomic_temporal_splits
    from src.data.wikipedia import build_pre_event_bundle

    job = load_json(stage / "job.json")
    denial = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denial.values()) != {"access_denied"}:
        raise PermissionError(f"Raw-file isolation check failed: {denial}")
    write_json(Path("isolation.json"), denial)
    cfg = yaml.safe_load((stage / "config.yaml").read_text(encoding="utf-8-sig"))
    keys = pd.read_parquet(stage / "keys.parquet")
    if set(keys.columns) != {"event_id", "user_id", "item_id", "timestamp"}:
        raise ValueError("Unexpected source-node input columns")
    attrs = np.load(stage / "features.npy", mmap_mode="r", allow_pickle=False)
    if len(attrs) != len(keys) or not keys.event_id.is_unique:
        raise ValueError("Source-node features do not match the event table")
    name = cfg["data"]["datasets"][0]
    validation_only = cfg["validation_only"]
    if not validation_only:
        _, bounds = assign_atomic_temporal_splits(keys.timestamp.to_numpy(), tuple(cfg["data"]["split_ratio"]))
        if bounds != job["split"]:
            raise ValueError("Formal event keys do not reproduce the locked boundaries")
    bundle, _, _ = build_pre_event_bundle(
        keys.user_id.to_numpy(), keys.item_id.to_numpy(), keys.timestamp.to_numpy(),
        keys.event_id.to_numpy(), attrs, None, Path("metadata"), name,
        tuple(cfg["data"]["split_ratio"]), True, stage / "features.npy",
        "Frozen Phase-2 preparation", "independent event outcomes", cfg["data"]["causal_block_rows"],
        validation_prefix=job["split"] if validation_only else None,
    )
    del keys, attrs
    gc.collect()
    for mode in job["modes"]:
        run = Path("runs") / mode
        status_path = run / "status.json"
        receipt_path = run / "completion.json"
        if receipt_path.is_file():
            receipt = load_json(receipt_path)
            if sha256(run / "scores.parquet") != receipt["scores_sha256"]:
                raise ValueError(f"Stored scores changed for {mode}")
            continue
        source_checkpoint = job.get("resume_from")
        if source_checkpoint and not (run / "last.pt").is_file():
            run.mkdir(parents=True, exist_ok=True)
            for checkpoint_file in ("last.pt", "best.pt"):
                shutil.copy2(Path(source_checkpoint) / checkpoint_file, run / checkpoint_file)
        start = time.perf_counter()
        peak = (psutil.virtual_memory().total - psutil.virtual_memory().available) / 2**30

        def track(_):
            nonlocal peak
            memory = psutil.virtual_memory()
            peak = max(peak, (memory.total - memory.available) / 2**30)

        print(f"Start {name} {mode} seed={cfg['seed']}", flush=True)
        run_single_experiment(bundle, mode, cfg, run, progress_hook=track)
        if load_json(status_path)["state"] != "COMPLETED":
            raise RuntimeError(f"Incomplete scores for {mode}")
        resources = load_json(run / "resource.json")
        track(None)
        if resources["peak_vram_allocated_gib"] >= 6.3 or peak >= 24:
            raise RuntimeError(f"Resource limit for {mode}: RAM={peak}, GPU={resources['peak_vram_allocated_gib']}")
        write_json(receipt_path, {
            "scores_sha256": sha256(run / "scores.parquet"),
            "files_sha256": {path.name: sha256(path) for path in run.glob("*.pt")},
            "mode": mode, "seed": cfg["seed"],
            "peak_sampled_system_ram_gib": peak, "seconds": time.perf_counter() - start,
        })
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        print(f"Complete {name} {mode} RAM={peak:.2f} GiB", flush=True)


def stage_entry(stage, module, function):
    entry = stage / "entry.py"
    entry.write_text(
        f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(PROJECT)!r})\n"
        f"from {module} import {function}\n{function}(Path({str(stage)!r}))\n",
        encoding="utf-8",
    )
    return entry


def launch(stage, target, *, timeout_ms=None, on_tick=None):
    key = hashlib.sha256(str(target.resolve()).encode()).hexdigest()[:24]

    requested = [False]

    def mirror(work, logs, pid, peak):
        if not requested[0]:
            (work / "pause_requested").unlink(missing_ok=True)
            requested[0] = True
        write_json(target / "live.json", {
            "pid": pid, "stdout": str(logs / "worker_stdout.log"),
            "stderr": str(logs / "worker_stderr.log"), "ram_gib": peak,
        }, advisory=True)
        if on_tick is not None:
            on_tick(work, logs, pid, peak)

    for attempt in range(1, 4):
        requested[0] = False
        result = launch_worker(PROJECT, stage, stage / "entry.py", timeout_ms=timeout_ms,
                               work_key=f"phase2_{key}", on_tick=mirror)
        logs = Path(result["logs_dir"])
        archive = target / logs.name
        archive.mkdir(exist_ok=True)
        for name in ("worker_stdout.log", "worker_stderr.log", "system_ram.csv"):
            if (logs / name).is_file():
                shutil.copy2(logs / name, archive / name)
        write_json(archive / "launch.json", result)
        work = Path(result["work_dir"])
        if (work / "isolation.json").is_file():
            shutil.copy2(work / "isolation.json", target / "isolation.json")
        if not result["stop_reason"] and result["exit_code"] == 0:
            return result, work
        if result["stop_reason"] != "system_ram_over_24_gib" and result["exit_code"] != 75:
            error = (logs / "worker_stderr.log").read_text(encoding="utf8", errors="replace")
            raise RuntimeError(f"{target.name}: {result}\n{error[-3500:]}")
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            memory = psutil.virtual_memory()
            if (memory.total - memory.available) / 2**30 < 22:
                break
            time.sleep(5)
        else:
            break
    raise RuntimeError(f"{target.name}: RAM guard stopped worker; scratch checkpoints retained at {work}")


def run_source(task, modes, *, on_tick=None, target_override=None, resume_from=None, calibration=False):
    name = SOURCE_TASKS[task]
    old = V1_BASE / "phase2_smoke" / task / "input"
    target = target_override or ROOT / task / "seed42"
    stage = target / "input"
    stage.mkdir(parents=True, exist_ok=True)
    manifest = load_json(PROJECT / "data" / name / "dataset_manifest.json")
    raw = PROJECT / "data" / name / manifest["file"]
    for filename in ("keys.parquet", "features.npy", "config.yaml"):
        if not (stage / filename).is_file():
            temp = stage / (filename + ".part")
            shutil.copy2(old / filename, temp)
            temp.replace(stage / filename)
    if calibration:
        config_path = stage / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
        config["phase"] = "phase2_v2_validation"
        config["model"]["reliability_q75"] = True
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    job = {"modes": list(modes), "sid": appcontainer_identity(), "split": manifest["split_metadata"],
           "protected": {"raw_source": str(raw)},
           "resume_from": str(resume_from) if resume_from else None}
    if resume_from:
        # Stage the immutable checkpoints under the only ACL-granted input.
        initial = stage / "resume"
        initial.mkdir(exist_ok=True)
        for name in ("last.pt","best.pt"):
            if not (initial / name).exists():
                shutil.copy2(resume_from / name, initial / name)
        job["resume_from"] = str(initial)
    write_json(stage / "job.json", job)
    stage_entry(stage, __name__ if __name__ != "__main__" else "scripts.phase2a_source", "worker")
    result, work = launch(stage, target, on_tick=on_tick)
    for mode in modes:
        source = work / "runs" / mode
        stamp = load_json(source / "completion.json")
        if stamp["scores_sha256"] != sha256(source / "scores.parquet"):
            raise ValueError(f"Invalid score receipt for {mode}")
        dest = target / mode
        if not dest.exists():
            temp = dest.with_name(f".{mode}.staging")
            shutil.copytree(source, temp, dirs_exist_ok=True)
            temp.rename(dest)
    write_json(target / "launch.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SOURCE_TASKS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES[:-1])
    args = parser.parse_args()
    run_source(args.task, args.modes)
