"""Seed-42 Val-only causal residuals. Each worker receives a sealed label-free prefix."""
from __future__ import annotations

from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import psutil
import yaml

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import evaluate, validation_context
from scripts.phase2a_source import PROJECT, V1_BASE, V1_PROJECT, V2_ROOT, SOURCE_TASKS, launch, load_json, stage_entry
from scripts.report_v2_validation import LockedValidation, locked_scores
from scripts.windows_appcontainer import appcontainer_identity, worker_appcontainer_sid
from src.models.dual_view import fuse, replay
from src.models.reliability import fuse_scores_availability
from src.utils.atomic_state import write_json

V21 = V1_PROJECT / "branches/v2.1/outputs/mvp_v2.1"
CONFIG = PROJECT / "configs/dual_view_validation.json"
TASKS = (*SOURCE_TASKS, "uci_message_injected")


def worker(stage):
    import torch
    job = load_json(stage / "job.json")
    denial = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denial.values()) != {"access_denied"}:
        raise PermissionError(f"Label boundary failed: {denial}")
    for file, digest in job["input_sha256"].items():
        if sha256(stage / file) != digest:
            raise ValueError("Staged prefixes changed")
    write_json(Path("isolation.json"), denial)
    torch.set_num_threads(2)
    events = pd.read_parquet(stage / "events.parquet")
    queries = pd.read_parquet(stage / "queries.parquet")
    options = load_json(stage / "protocol.json")
    edges = job["scoring_mode"] == "edge_pair"
    start = time.perf_counter()
    data, timing = replay(events, queries, job["train_count"], edge_query=edges, bipartite=job["bipartite"],
                          device="cuda" if edges else "cpu", seed=options["seed"],
                          negatives=options["negative_candidates"])
    score = Path("residuals.parquet")
    data.to_parquet(score, index=False)
    write_json(Path("completion.json"), {**timing, "seconds":time.perf_counter()-start,
                                         "scores_sha256":sha256(score)})
    print(f"{job['task']} scored {len(data)} rows, stats {timing}", flush=True)


def anchors(task, edges):
    old_valid = load_json(V21 / "v21_validation.json")
    record, = [r for r in old_valid["records"] if r["task"] == task and r["model"]=="M4"
               and r.get("reliability") == "q75" and r["epochs"] == 1]
    scores = locked_scores(V1_PROJECT / record["scores"], record["scores_sha256"])
    score, _ = fuse_scores_availability(*(scores[k].to_numpy() for k in ("qS","qA","qT","aS","aA","aT","r_it")),
                                        use_reliability=False)
    yield "M4-Decoupled", scores.assign(final_score=score), record["scores_sha256"]
    if not edges:
        val = V1_BASE / "phase2_val_ablation" / task / "seed42/M1/metrics.json"
        record = load_json(val)
        yield "M1", locked_scores(V1_PROJECT / record["scores"],record["scores_sha256"]),record["scores_sha256"]


def wait_for_gpu():
    lock = V21 / "supervisor_reports/ledger.json"
    deadline = time.monotonic() + 1800
    while lock.is_file():
        state = load_json(lock)
        using_worker = state.get("stage", "").startswith(("Stage 1", "Stage 2", "Stage 3"))
        if not using_worker or state.get("supervisor_status") != "ALIVE" or not psutil.pid_exists(state["pid"]):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("The previous branch still has a GPU worker")
        time.sleep(12)


def score_track(task, context, options):
    cfg = yaml.safe_load((PROJECT/"configs/phase2_datasets.yaml").read_text(encoding="utf8"))
    mode = cfg["datasets"][task]["scoring_mode"]
    edges = mode == "edge_pair"
    if edges:
        keys, train = context.keys, context.train
        queries = pd.concat(list(context.queries.values()),ignore_index=True)
        queries = queries[["event_id","user_id","item_id","timestamp","score_time"]]
    else:
        keys,train,*_ = validation_context(task, outcomes=False)
        queries = keys[["event_id","user_id","item_id","timestamp","score_time"]].iloc[:0]
    name = cfg["datasets"][task]["source_dataset"]
    folder = PROJECT / "data" / name
    raw = folder/load_json(folder/"dataset_manifest.json")["file"]
    target = V2_ROOT/"validation"/task
    stage = target/"input"
    output = target/"residuals.parquet"
    complete = target/"completion.json"
    target.mkdir(parents=True, exist_ok=True)
    if not complete.exists():
        if edges:
            wait_for_gpu()
        stage.mkdir(exist_ok=True)
        keys[["event_id","user_id","item_id","timestamp"]].to_parquet(stage/"events.parquet",index=False)
        queries.to_parquet(stage/"queries.parquet",index=False)
        shutil.copyfile(CONFIG,stage/"protocol.json")
        files = {k:sha256(stage/k) for k in ("events.parquet","queries.parquet","protocol.json")}
        write_json(stage/"job.json",{"task":task,"sid":appcontainer_identity(),"train_count":train,"scoring_mode":mode,
                    "bipartite":not edges,"protected":{"raw_source":str(raw)},"input_sha256":files})
        stage_entry(stage,"scripts.run_v22_validation","worker")
        print(f"Starting isolated Val-only residuals: {task}",flush=True)
        result, work = launch(stage,target,timeout_ms=900_000)
        receipt = load_json(work/"completion.json")
        if sha256(work/"residuals.parquet") != receipt["scores_sha256"]:
            raise ValueError("Residual output hash mismatch")
        if result["peak_sampled_system_ram_gib"] >= 24 or max(receipt["peak_vram_allocated_gib"],receipt["peak_vram_reserved_gib"]) >= 6.3:
            raise RuntimeError("Residual benchmark exceeded the hardware cap")
        shutil.copyfile(work/"residuals.parquet",output)
        write_json(complete,{**receipt,"peak_ram_gib":result["peak_sampled_system_ram_gib"],
                            "protocol_sha256":files["protocol.json"]})
    receipt = load_json(complete)
    if sha256(output) != receipt["scores_sha256"] or sha256(CONFIG) != receipt["protocol_sha256"]:
        raise ValueError("Residual completion receipt mismatch")
    residual = pd.read_parquet(output)
    if not edges and residual.a_pair.any():
        raise ValueError("Source-only task received pair evidence")
    measurements = {}
    for title,base,digest in anchors(task,edges):
        fusions, calibration = fuse(base,residual,keys.event_id.iloc[:train],pair_weight=options["lambda_pair"],
                                    shift_weight=options["lambda_shift"])
        records = []
        for variant, values in fusions.items():
            columns = [k for k in ("event_id","node_id","timestamp","aT") if k in base]
            frame = base[columns].assign(final_score=values)
            if not edges and variant == "pair_only" and not np.array_equal(base.final_score,frame.final_score):
                raise ValueError("Source-only anchor changed without an available pair")
            path = target/(title+"_"+variant+".parquet")
            if not path.exists():
                frame[["event_id","final_score"]].to_parquet(path,index=False)
            else:
                existing = pd.read_parquet(path)
                if not np.array_equal(existing.final_score,frame.final_score) or not np.array_equal(existing.event_id,frame.event_id):
                    raise ValueError("Would change a frozen validation score")
            records.append((variant,frame,path,sha256(path)))
        # The evaluator is the only process that joins the validation outcomes.
        measurements[title] = {
            "anchor_sha256":digest,"calibration":calibration,
            "results":{variant:{"scores_sha256":stamp,"metrics":context.edge(frame) if edges else evaluate(
                frame,context.source_tasks(task))} for variant,frame,path,stamp in records},
        }
    row = {"task":task,"receipt":receipt,"measurements":measurements,
           "val_only":True,"pair_available":edges}
    write_json(target/"metrics.json",row)
    print(f"Published measured validation results for {task}",flush=True)
    return row


def run():
    options = load_json(CONFIG)
    if options["seed"] != 42 or options["epochs"] != 1 or options["block_rows"] != 256:
        raise ValueError("This pass uses the locked one-seed, one-epoch budget")
    context = LockedValidation()
    rows = [score_track(task, context, options) for task in TASKS]
    write_json(V2_ROOT/"validation_results.json",{"protocol_sha256":sha256(CONFIG),"tracks":rows})
    print(V2_ROOT/"validation_results.json",flush=True)


if __name__ == "__main__":
    run()
