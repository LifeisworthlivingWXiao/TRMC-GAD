"""Develop and measure all seven Phase 4 models without entering the confirmation window."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import argparse
import math
import os
import subprocess
import sys
import time
import zlib

import numpy as np
import pandas as pd
import psutil

from scripts.causal_val_memory_gate import MemoryWatch, sha
from src.data.phase4_mathoverflow_matcher import (
    CUTOFF, EVENTS, apply_self_loop_policy, diagnostics, query_tables,
)
from src.utils.atomic_state import read_json, write_json
from src.utils.metrics import compute_average_precision, compute_auroc

ROOT = Path(__file__).resolve().parents[1]
R5 = ROOT / "outputs/mvp_v2.2/round5"
PLAN = R5 / "checkpoint_b_review/phase4_draft_pins_v2.json"
OUT = R5 / "phase4_preapproval"
INPUT = OUT / "development_input"
MODELS = {
    "e00": ("mixed", 0.0),
    "R1": ("mixed", 8.0),
    "Uniform-Only": ("uniform", 0.0),
    "Matched-Only": ("matched", 0.0),
    "Pair-History-Only": None,
    "SimpleCount": None,
    "TADDY": None,
}
CPU = ("Pair-History-Only", "SimpleCount")
QUERY_FIELDS = [*EVENTS, "score_time", "variant"]
SEED = 42
CUDA_LIMIT = 3.5


def check_locked():
    plan = read_json(PLAN)
    if (not plan.get("proposed_only") or plan.get("approval") is not None
            or plan["phase4_test_released"] or plan["stream"] != "MathOverflow"):
        raise PermissionError("This entry point permits only sealed, single-stream development")
    for name, expected in plan["preapproval_code_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Preapproval code lock mismatch: {name}")
    return plan


def read_records(stream, records):
    """Cap decompression output so it cannot pass the last permitted newline."""
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    remaining = records
    output = bytearray()
    while remaining:
        block = decoder.unconsumed_tail or stream.read(8192)
        if not block:
            raise ValueError("Source ended before the development-prefix boundary")
        decoded = decoder.decompress(block, max_length=remaining)
        output.extend(decoded)
        remaining -= decoded.count(b"\n")
        if decoder.eof and remaining:
            raise ValueError("Gzip member ended before the development-prefix boundary")
    return bytes(output)


def prepare(plan):
    INPUT.mkdir(parents=True, exist_ok=True)
    safe = plan["dry_run_development_input"]
    with urlopen(safe["source"], timeout=60) as stream:
        payload = read_records(stream, safe["physical_records"])
    if sha256(payload).hexdigest() != safe["prefix_sha256"]:
        raise ValueError("Bounded official prefix differs from its prior receipt")
    data = np.loadtxt(BytesIO(payload), dtype=np.int64, ndmin=2)
    if data.shape != (safe["physical_records"], 3) or data[:, 2].max() >= CUTOFF:
        raise PermissionError("Input must be the audited development-only prefix")
    frame = pd.DataFrame(dict(event_id=np.arange(len(data)), user_id=data[:, 0],
                              item_id=data[:, 1], timestamp=data[:, 2]))
    events = apply_self_loop_policy(frame)
    train = int(events.timestamp.searchsorted(events.timestamp.iloc[len(events) * 4 // 5], side="left"))
    begin = time.perf_counter()
    tables, anchors = query_tables(events, train)
    duration = time.perf_counter() - begin
    detail = diagnostics(tables, anchors)
    detail["gates"] = {
        "coverage": detail["coverage"] >= .50,
        "strict_dual_novel_pairs": detail["strict_dual_novel"]["n"] >= 200,
        "median_gap_ratio": .8 <= detail["strict_dual_novel"]["matched_to_real_smoothed_median_ratio"] <= 1.25,
    }
    detail["matcher_wall_seconds"] = duration
    detail["development_only"] = True
    inventory = pd.concat(list(tables.values()), ignore_index=True)
    events.to_parquet(INPUT / "events.parquet", index=False)
    inventory[QUERY_FIELDS].to_parquet(INPUT / "queries.parquet", index=False)
    inventory[["event_id", "anchor_event_id", "variant", "strict_dual_novel"]].to_parquet(
        OUT / "development_evaluation_keys.parquet", index=False
    )
    write_json(INPUT / "job.json", {
        "input_sha256": {name: sha(INPUT / name) for name in ("events.parquet", "queries.parquet")},
        "development_only": True,
        "physical_record_count": len(frame), "loop_rows_excluded": len(frame) - len(events),
        "source_prefix_sha256": safe["prefix_sha256"],
        "max_timestamp": int(events.timestamp.max()), "confirmation_cutoff": CUTOFF,
        "train_count": train, "val_count": len(events) - train, "seed": SEED,
        "matcher_sha256": plan["final_generator_implementation_sha256"],
        "evaluator_keys_sha256": sha(OUT / "development_evaluation_keys.parquet"),
        "minimum_actual_timestamp": int(events.timestamp.min()),
    })
    write_json(OUT / "matcher_diagnostics.json", detail)
    print(detail, flush=True)


def load_inputs(plan):
    job = read_json(INPUT / "job.json")
    if (not job["development_only"] or job["source_prefix_sha256"] != plan["dry_run_development_input"]["prefix_sha256"]
            or job["matcher_sha256"] != plan["final_generator_implementation_sha256"]
            or job["confirmation_cutoff"] != CUTOFF or job["seed"] != SEED):
        raise PermissionError("Development input not bound to the locked prefix and matcher")
    for name, expected in job["input_sha256"].items():
        if sha(INPUT / name) != expected:
            raise ValueError(f"Staged input changed: {name}")
    events, queries = (pd.read_parquet(INPUT / name) for name in ("events.parquet", "queries.parquet"))
    if (list(events.columns) != EVENTS or list(queries.columns) != QUERY_FIELDS
            or len(events) != job["train_count"] + job["val_count"]
            or job["max_timestamp"] != events.timestamp.max()
            or events.timestamp.max() >= CUTOFF or queries.timestamp.max() >= CUTOFF
            or queries.score_time.max() >= CUTOFF or (events.user_id == events.item_id).any()):
        raise PermissionError("Invalid label-free development input")
    return job, events, queries


def simple_count(events, queries, train):
    from scripts.phase2_formal_evaluation import frequency
    from scripts.phase2a_evaluation import lock_keys

    keys = lock_keys(events.assign(event_id=np.arange(len(events))), train)
    scores = frequency(keys, queries, train)
    mapping = events.event_id.to_numpy()
    replace = scores.event_id.to_numpy() < len(events)
    scores.loc[replace, "event_id"] = mapping[scores.event_id.to_numpy()[replace]]
    return scores


def pair_history(folder):
    from scripts.round5_pair_stats import fuse, replay_task

    args = {"events": INPUT / "events.parquet", "queries": INPUT / "queries.parquet",
            "meta": INPUT / "job.json", "meta_key": "train_count", "graph": "pair-only"}
    frame, fit = replay_task("mathoverflow-development", args)
    return (fuse(frame, fit, False)[["event_id", "E01_pair_history"]]
            .rename(columns={"E01_pair_history": "final_score"}))


def worker(model, folder, plan):
    started = time.perf_counter()
    job, events, queries = load_inputs(plan)
    train = job["train_count"]
    data_loaded = time.perf_counter()
    allocated = reserved = 0.0
    if model == "Pair-History-Only":
        scores = pair_history(folder)
    elif model == "SimpleCount":
        scores = simple_count(events, queries, train)
    else:
        import torch

        torch.set_num_threads(2)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The frozen CUDA/BF16 path is unavailable")
        torch.cuda.set_per_process_memory_fraction(CUDA_LIMIT * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        if model == "TADDY":
            from src.baselines.phase2_replay import replay_baseline

            details = {}
            scores = replay_baseline("TADDY", events, queries, train, "cuda",
                                     seed=SEED, epochs=1, scoring_mode="edge_pair", timing=details)
        else:
            from src.models.dual_view import replay

            pool, beta = MODELS[model]
            full, details = replay(events, queries, train, edge_query=True, bipartite=False,
                                   device="cuda", seed=SEED, negatives=2, include_shift=False,
                                   pair_encoder="mixed_pair_history", negative_pool=pool, novel_beta=beta)
            scores = (full.loc[~full.event_id.isin(events.event_id.iloc[:train]), ["event_id", "pair"]]
                      .rename(columns={"pair": "final_score"}))
        torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        if max(allocated, reserved) > CUDA_LIMIT:
            raise RuntimeError("CUDA peak exceeded 3.5 GiB")
    if (not scores.event_id.is_unique or not np.isfinite(scores.final_score).all()
            or set(scores.event_id) != set(events.event_id.iloc[train:]) | set(queries.event_id)):
        raise ValueError("Scores do not match the frozen development evaluation inventory")
    scores.to_parquet(folder / "scores.parquet", index=False)
    write_json(folder / "worker.json", {
        "model": model, "seed": SEED, "development_only": True, "device": "cpu" if model in CPU else "cuda_bf16",
        "score_rows": len(scores), "input_sha256": job["input_sha256"],
        "scores_sha256": sha(folder / "scores.parquet"), "allocation_peak_gib": allocated,
        "reserved_peak_gib": reserved, "input_seconds": data_loaded - started,
        "worker_seconds": time.perf_counter() - started,
    })


def grade(folder, job):
    t = OUT / "development_evaluation_keys.parquet"
    if sha(t) != job["evaluator_keys_sha256"]:
        raise ValueError("Independent evaluator keys changed")
    keys = pd.read_parquet(t)
    worker_record = read_json(folder / "worker.json")
    if sha(folder / "scores.parquet") != worker_record["scores_sha256"]:
        raise ValueError("Independent evaluator received different score bytes")
    scores = pd.read_parquet(folder / "scores.parquet").set_index("event_id", verify_integrity=True).final_score
    strict = keys.loc[(keys.variant == "dual_matched") & keys.strict_dual_novel].assign(variant="strict_dual_novel")
    results = {}
    for name, part in pd.concat([keys, strict]).groupby("variant", sort=False):
        values = np.r_[scores.loc[part.anchor_event_id], scores.loc[part.event_id]]
        target = np.r_[np.zeros(len(part)), np.ones(len(part))]
        results[name] = {"pairs": len(part), "ap": compute_average_precision(target, values),
                         "auroc": compute_auroc(target, values)}
    write_json(folder / "development_metrics.json", results)


def supervise(models):
    job = read_json(INPUT / "job.json")
    for model in models:
        folder = OUT / model
        folder.mkdir(exist_ok=True)
        if (folder / "development_metrics.json").is_file():
            print(f"{model}: already complete", flush=True)
            continue
        started = time.perf_counter()
        watch = MemoryWatch()
        reason = None
        status = 75
        if watch.min_available >= 2.5:
            cmd = [sys.executable, "-u", "-m", "scripts.phase4_mathoverflow_dry_run", "--worker", model]
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            with (folder / "worker.log").open("w", encoding="utf-8") as log, subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            ) as child:
                while child.poll() is None:
                    reason = watch.observe(child.pid, psutil.virtual_memory())
                    if reason:
                        for member in reversed(psutil.Process(child.pid).children(recursive=True)):
                            try:
                                member.terminate()
                            except psutil.NoSuchProcess:
                                pass
                        child.terminate()
                        child.wait()
                        break
                    time.sleep(.12)
                status = child.returncode
        else:
            reason = "initial_available_ram_below_2.5_gib"
        meta = {"model": model, "worker_exit": status, "stop_reason": reason, "memory": watch.report()}
        if status == 0 and not reason:
            grade(folder, job)
        meta["profile_wall_seconds"] = time.perf_counter() - started
        write_json(folder / "profile.json", meta)
        print(meta, flush=True)
        if status != 0 or reason:
            raise RuntimeError(f"{model} failed; inspect its isolated profile and worker log")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--worker", choices=MODELS)
    modes.add_argument("--models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    plan = check_locked()
    if args.prepare:
        if (INPUT / "job.json").exists():
            raise FileExistsError("Development prefix already staged")
        prepare(plan)
    elif args.worker:
        worker(args.worker, OUT / args.worker, plan)
    else:
        supervise(args.models)


if __name__ == "__main__":
    main()

