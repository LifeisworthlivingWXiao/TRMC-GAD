"""Revalidate Round 4 after removing full-stream filtering of UCI queries."""
from __future__ import annotations

from collections import defaultdict
import gc
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES
from scripts.phase2a_source import PROJECT, V1_PROJECT, V2_ROOT, load_json, stage_entry
from scripts.windows_appcontainer import appcontainer_identity, launch_worker, worker_appcontainer_sid
from src.data.base_temporal import pre_event_block_ranges
from src.utils.atomic_state import write_json

UCI = "uci_message_injected"
R4 = V2_ROOT / "residual_rounds/round4"
OUT = R4 / "causal_validation"
V21 = V1_PROJECT / "branches/v2.1/outputs/mvp_v2.1"
FIELDS = ["event_id", "user_id", "item_id", "timestamp", "score_time", "anchor_event_id"]
FAMILIES = "uniform", "source_matched", "dual_matched"


def causal_queries(events, train, anchor_ids, seed=2026):
    """Commit only earlier real blocks. The current anchor defines its replacement."""
    from scripts.phase2a_dual_matched import COUNT_BINS, GAP_BINS

    ids, source, dest, times = (events[k].to_numpy() for k in ("event_id", "user_id", "item_id", "timestamp"))
    n = int(max(source.max(), dest.max())) + 1
    count, last = np.zeros(n, dtype=int), np.zeros(n)
    outgoing = defaultdict(set)
    tables = {k: [] for k in FAMILIES}
    rng = {k: np.random.default_rng(s) for k, s in zip(FAMILIES, np.random.SeedSequence(seed).spawn(3), strict=True)}
    chosen = set(anchor_ids)
    splits = np.where(np.arange(len(times)) < train, "train", "val")
    for a, b in pre_event_block_ranges(times, splits, 256):
        cutoff = times[a]
        present = np.flatnonzero(count)
        if len(present) and not np.all(last[present] < cutoff):
            raise ValueError("A published event is outside the strict prefix")
        for i in range(a, b):
            if ids[i] not in chosen:
                continue
            if i < train:
                raise ValueError("Expected validation anchors")
            u, v = int(source[i]), int(dest[i])
            legal = np.asarray([j for j in present if j not in outgoing[u] and j not in (u, v)], dtype=int)
            if not len(legal):
                raise ValueError("Source-Matched anchor lacks a legal destination")
            other = int(rng["source_matched"].choice(legal))
            candidates = {"source_matched": (u, other)}
            for _ in range(10000):
                x, y = map(int, rng["uniform"].choice(present, 2, replace=False))
                if y not in outgoing[x] and (x, y) != (u, v):
                    candidates["uniform"] = x, y
                    break
            if "uniform" not in candidates:
                raise ValueError("Uniform anchor lacks a legal pair")
            if count[v] > 0:
                same = (np.searchsorted(COUNT_BINS, count[legal], side="right")
                        == np.searchsorted(COUNT_BINS, count[v], side="right"))
                same &= (np.searchsorted(GAP_BINS, cutoff - last[legal], side="right")
                         == np.searchsorted(GAP_BINS, cutoff - last[v], side="right"))
                if same.any():
                    candidates["dual_matched"] = u, int(rng["dual_matched"].choice(legal[same]))
            for j, name in enumerate(FAMILIES, 1):
                if name in candidates:
                    x, y = candidates[name]
                    tables[name].append((j * 1_000_000 + int(ids[i]), x, y, times[i], cutoff, int(ids[i])))
        for x, y in zip(source[a:b], dest[a:b], strict=True):
            outgoing[int(x)].add(int(y))
        touch = np.r_[source[a:b], dest[a:b]]
        np.add.at(count, touch, 1)
        last[touch] = times[b - 1]
    return {key: pd.DataFrame(rows, columns=FIELDS) for key, rows in tables.items()}


def worker(stage):
    import psutil

    job = load_json(stage / "job.json")
    compact = job.get("memory_equivalent_replay", False)
    profile_rows = []

    def profile(phase):
        process = psutil.Process().memory_info()
        system = psutil.virtual_memory()
        profile_rows.append({"phase": phase, "rss_bytes": process.rss,
                             "private_bytes": getattr(process, "private", None),
                             "system_used_bytes": system.total - system.available})
        write_json(Path("phases.json"), profile_rows)

    denied = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denied.values()) != {"access_denied"}:
        raise PermissionError("Raw stream must be isolated")
    if any(sha256(stage / name) != h for name, h in job["inputs"].items()):
        raise ValueError("Repaired validation inputs changed")
    profile("before_torch_import")
    import torch

    profile("after_torch_import")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required")
    torch.set_num_threads(2)
    profile("before_data_load")
    p, q = (pd.read_parquet(stage / k) for k in ("events.parquet", "queries.parquet"))
    fields = ["event_id", "user_id", "item_id", "timestamp"]
    if set(p.columns) != set(fields):
        raise ValueError("Val staging must contain only the four unlabeled event fields")
    if list(p.columns) != fields:
        p = p.loc[:, fields]
    attrs = np.load(stage / "features.npy", allow_pickle=False, mmap_mode="r") if job.get("attributes") else None
    scoring_mode = job.get("scoring_mode", "edge_pair")
    profile("after_data_load")
    train, seed = job["train_count"], job["seed"]
    files = {}
    for name in job["models"]:
        profile(f"before_{name}")
        if name in ("round3", "round4"):
            from src.models.dual_view import replay
            encoder = "endpoint_messages" if name == "round3" else "mixed_pair_history"
            table, _ = replay(p, q.drop(columns="variant"), train, edge_query=True, bipartite=False,
                              device="cuda", seed=seed, negatives=2, include_shift=False, pair_encoder=encoder)
            columns = ["event_id", "pair", "a_pair"]
        elif name == "M4":
            from src.models.edge_smoke import run_edge_smoke
            checkpoint = stage / "M4.pt"
            if not compact:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if (saved["completed_epochs"], saved["seed"]) != (1, seed):
                    raise ValueError("Expected frozen M4 checkpoint and seed")
                del saved
            table = run_edge_smoke(p, q, train, torch.device("cuda"), seed=seed, checkpoint=checkpoint,
                                   reliability_q75=True, decoupled_inference=True, frozen_replay=compact,
                                   profile=profile if compact else None)
            columns = ["event_id", "final_score"]
        else:
            from src.baselines.phase2_replay import replay_baseline
            checkpoint = stage / f"{name}.pt"
            if not compact:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if saved["epochs_done"] != 1:
                    raise ValueError("Expected a completed frozen baseline checkpoint")
                del saved
            table = replay_baseline(name, p, q, train, "cuda", seed=seed, scoring_mode=scoring_mode,
                                    bipartite=scoring_mode == "source_node", edge_attributes=attrs,
                                    checkpoint=checkpoint, frozen_replay=compact)
            columns = ["event_id", "final_score"]
        path = Path(name + ".parquet")
        table[columns].to_parquet(path, index=False)
        files[path.name] = sha256(path)
        profile(f"after_{name}_scores")
        del table
        gc.collect()
        torch.cuda.empty_cache()
    allocated = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    if max(allocated, reserved) >= 6.3:
        raise RuntimeError("Repaired validation exceeded CUDA budget")
    del p, q, attrs
    gc.collect()
    profile("before_exit")
    write_json(Path("receipt.json"), {"files": files, "isolation": denied, "reserved_gib": reserved,
                                      "allocated_gib": allocated})


def replay_group(seed, root, events_file, queries_file, job, config, models):
    from scripts.run_residual_rounds import ram_gib

    ready = root / "receipt.json"
    if ready.is_file():
        receipt = load_json(ready)
        if any(sha256(root / k) != v for k, v in receipt["files"].items()):
            raise ValueError("Frozen repaired scores changed")
        return root, receipt
    stage = root / "input"
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(events_file, stage / "events.parquet")
    shutil.copyfile(queries_file, stage / "queries.parquet")
    inputs = {f: sha256(stage / f) for f in ("events.parquet", "queries.parquet")}
    for name in (name for name in models if name not in ("round3", "round4")):
        archive = V21 / "phase2_formal" / "runs" / UCI / f"seed{seed}" / name
        digest = load_json(archive / "freeze.json")["files_sha256"]["last.pt"]
        file = name + ".pt"
        shutil.copyfile(archive / "last.pt", stage / file)
        if sha256(stage / file) != digest:
            raise ValueError(f"Checkpoint hash mismatch {name}/{seed}")
        inputs[file] = digest
    write_json(stage / "job.json", {"seed": seed, "sid": appcontainer_identity(), "inputs": inputs, "models": models,
                                    "protected": job["protected"], "train_count": job["train_count"]})
    stage_entry(stage, "scripts.repair_round4_validation", "worker")
    deadline = time.monotonic() + 180
    while (config.get("max_system_ram_gib", 20.0) - ram_gib()) < float(
            config.get("available_ram_gib_floor", 2.5)):
        if time.monotonic() >= deadline:
            raise RuntimeError("Insufficient available RAM to start the next UCI replay")
        time.sleep(2)
    launch = launch_worker(PROJECT, stage, stage / "entry.py", timeout_ms=300_000,
                           ram_limit_gib=float(config.get("max_system_ram_gib", 20.0)))
    write_json(root / "launch.json", launch)
    if launch["exit_code"] or launch["stop_reason"]:
        log = Path(launch["logs_dir"]) / "worker_stderr.log"
        raise RuntimeError(f"Repaired worker failed: {launch['stop_reason']} {log.read_text(errors='replace')[-3500:]}")
    work = Path(launch["work_dir"])
    receipt = load_json(work / "receipt.json")
    for file, digest in receipt["files"].items():
        if sha256(work / file) != digest:
            raise ValueError("Repaired score transport failed")
        shutil.copyfile(work / file, root / file)
    receipt["peak_ram_gib"] = launch["peak_sampled_system_ram_gib"]
    write_json(ready, receipt)
    return root, receipt


def replay_seed(seed, events_file, queries_file, job, config):
    root = OUT / f"seed{seed}"
    groups = (("pair", ("round3", "round4")), ("anchor", ("M4",)), ("baselines", BASELINES))
    receipts = {}
    for tag, models in groups:
        path, item = replay_group(seed, root / tag, events_file, queries_file, job, config, models)
        for name, digest in item["files"].items():
            dest = root / name
            if not dest.exists():
                shutil.copyfile(path / name, dest)
            if sha256(dest) != digest:
                raise ValueError(f"Repaired replay artifact mismatch: {name}")
        receipts[tag] = item
    return root, {"by_group": receipts, "peak_ram_gib": max(r["peak_ram_gib"] for r in receipts.values())}


def run():
    from scripts.run_residual_rounds import CONFIG, combine, memory_guard

    OUT.mkdir(exist_ok=True)
    if (OUT / "metrics.json").exists():
        raise FileExistsError("Repaired validation is frozen")
    config = load_json(CONFIG)
    # Round 5: the absolute 19.8 GiB stop line is retired; the triad gate decides headroom.
    config.setdefault("max_system_ram_gib", 20.0)
    config.setdefault("available_ram_gib_floor", 2.5)
    original = load_json(R4 / "result.json")
    lookup = {s["seed"]: s for s in original["full_gate"]["seeds"]}
    stage = R4 / "seed42/input"
    job = load_json(stage / "job.json")
    events_file = stage / "events.parquet"
    if sha256(events_file) != job["inputs"]["events.parquet"]:
        raise ValueError("Unexpected train/validation prefix")
    results = []
    with memory_guard(config) as ram:
        events = pd.read_parquet(events_file)
        n = job["train_count"]
        ids = np.random.default_rng(2026).choice(np.arange(n, len(events)), round(.05 * (len(events) - n)),
                                                 replace=False)
        tables = causal_queries(events, n, ids)
        sealed = pd.concat([q.assign(variant=k) for k, q in tables.items()], ignore_index=True)
        qfile = OUT / "queries_worker.parquet"
        sealed.drop(columns="anchor_event_id").to_parquet(qfile, index=False)
        sealed.to_parquet(OUT / "queries.parquet", index=False)
        replays = {}
        for seed in sorted(lookup):
            print(f"Repaired UCI replay seed {seed}", flush=True)
            replays[seed] = replay_seed(seed, events_file, qfile, job, config)
        # Keep model/evaluator imports out of the coordinator while a GPU worker is alive.
        from scripts.phase2_formal_evaluation import frequency
        from scripts.phase2a_evaluation import lock_keys
        from scripts.run_residual_full_gate import REFERENCE
        from scripts.run_residual_round3 import MODEL as ROUND3, ranks
        from scripts.run_residual_round4 import MODEL, PROTOCOL, R3, calibrate, cohort_coordinates, grade
        protocol = load_json(PROTOCOL)
        keys = lock_keys(events, n)
        coords = cohort_coordinates(SimpleNamespace(train=n, keys=keys, queries=tables, dual=tables["dual_matched"]))
        times = pd.concat([keys, sealed]).set_index("event_id", verify_integrity=True).score_time
        freq = frequency(keys, sealed, n).set_index("event_id").final_score
        for seed, (root, worker_receipt) in replays.items():
            read = lambda name: pd.read_parquet(root / f"{name}.parquet").set_index("event_id", verify_integrity=True)
            base = read("M4").final_score
            a, b = (read(k).loc[base.index] for k in ("round3", "round4"))
            prior, _ = combine(base.index.to_numpy(), base.to_numpy(), a.pair.to_numpy(), a.a_pair.to_numpy(),
                               n, config["weight"])
            prior = pd.Series(prior, index=base.index)
            fused, detail = calibrate(base, b.pair.to_numpy(), b.a_pair.to_numpy(bool), n, times, coords, prior, protocol)
            archived = pd.read_parquet(R4 / f"seed{seed}" / "pair.parquet").set_index("event_id")
            real = events.event_id
            if not np.array_equal(b.loc[real, "pair"], archived.loc[real, "pair"]):
                raise ValueError("Changing only the queries changed real pair scores")
            score_table = pd.DataFrame({MODEL: fused, "Round 4 pure_pair": b.pair, ROUND3: prior, REFERENCE: base})
            for name in BASELINES:
                score_table[name] = read(name).final_score
            score_table["Causal frequency"] = freq
            score_table.loc[score_table.index >= n].to_parquet(root / "scores.parquet")
            frozen = pd.read_parquet(root / "scores.parquet")
            scores = {k: {name: grade(frozen[name], subset) for name in frozen}
                      for k, subset in coords.items()}
            late = {k: grade(frozen[MODEL], subset[subset.score_time >= detail["first_late_score_time"]])
                    for k, subset in coords.items()}
            sources = lookup[seed]["source_passthrough"]
            if any(sha256(Path(v["path"])) != v["sha256"] for v in sources.values()):
                raise ValueError("Source score bytes changed")
            results.append({"seed": seed, "scores": scores, "late_round4": late, "calibration": detail,
                            "worker": worker_receipt, "source_hashes": sources,
                            "scores_sha256": sha256(root / "scores.parquet")})
            gc.collect()
    peak = max(ram["sampled_peak_ram_gib"], *(r["worker"]["peak_ram_gib"] for r in results))
    if peak >= config["max_system_ram_gib"]:
        raise RuntimeError(f"Repaired validation exceeded RAM cap: {peak:.3f}")
    old_table = pd.read_csv(R4 / "standings.csv")
    rows = old_table[old_table.task != UCI].to_dict("records")
    for cohort, stats in results[0]["scores"].items():
        for name in stats:
            rows.append({"model": name, "task": UCI, "cohort": cohort,
                         **{f"{m}_{tag}": float(fn([r["scores"][cohort][name][m] for r in results]))
                            for m in ("auroc", "ap") for tag, fn in (("mean", np.mean), ("sd", lambda x: np.std(x, ddof=1)))}})
    table = pd.DataFrame(rows)
    eligible = table[~table.model.isin(("Round 4 pure_pair", ROUND3))]
    rank = ranks(eligible, MODEL)
    macro = eligible.groupby("model").filter(lambda part: len(part) == 5).groupby("model")[["auroc_mean", "ap_mean"]].mean()
    ours = table[(table.model == MODEL) & (table.task == UCI)].set_index("cohort")
    thresholds = {k: bool(ours.loc[k, "auroc_mean"] >= limit) for k, limit in protocol["auroc_floors"].items()}
    table.to_csv(OUT / "standings.csv", index=False)
    write_json(OUT / "metrics.json", {"seeds": results, "queries_sha256": sha256(OUT / "queries.parquet"),
                                      "query_counts": {k: len(q) for k, q in tables.items()}, "source_control_sha256": sha256(R3 / "result.json"),
                                      "peak_ram_gib": peak, "rank": rank, "macro": macro.to_dict("index"),
                                      "thresholds": thresholds, "formal_evaluation_released": False})
    print("Repaired validation", thresholds, "peak RAM", peak, flush=True)


if __name__ == "__main__":
    run()
