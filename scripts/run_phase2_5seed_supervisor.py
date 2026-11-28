"""Plan or resume the formally gated five-seed comparison and ablation matrix."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES, TRACKS
from scripts.phase2a_source import MODES, PROJECT, ROOT, SMOKE, SOURCE_TASKS, V2_ROOT, V1_BASE, launch, load_json, stage_entry
from scripts.phase2a_uci import UNIFORM, MATCHED, load_queries, source_matched_queries, uci_inputs
from scripts.windows_appcontainer import appcontainer_identity
from src.data.base_temporal import compute_split_hash
from src.data.phase2_protocol import topology_events
from src.utils.atomic_state import write_json

FORMAL = V2_ROOT / "phase2_formal"
RELEASE = V2_ROOT / "supervisor_reports/phase2_release.json"
CONFIG = PROJECT / "configs/phase2_datasets.yaml"


@dataclass(frozen=True)
class Job:
    task: str
    model: str
    seed: int

    @property
    def stage(self):
        return 1 if self.model == "M4" or self.model in BASELINES else 2

    @property
    def target(self):
        return FORMAL / "runs" / self.task / f"seed{self.seed}" / self.model

    @property
    def receipt(self):
        return self.target / "freeze.json"


def matrix():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    seeds = cfg["global_protocol"]["model_seeds"]
    if tuple(cfg["primary_tracks"]) != TRACKS or seeds != [42, 43, 44, 45, 46]:
        raise ValueError("The formal configuration must match the three-track, five-seed protocol")
    tasks = [Job(track, model, seed) for track, seed, model in product(TRACKS, seeds, (*MODES, *BASELINES))]
    return sorted(tasks, key=lambda j: (j.stage, TRACKS.index(j.task), j.seed, j.model))


def dry_run():
    tasks = matrix()
    estimates = {}
    missing = []
    for task, model in product(TRACKS, (*MODES, *BASELINES)):
        file = V1_BASE / "phase2_val_ablation" / task / "seed42" / model / "metrics.json"
        result = load_json(file) if file.is_file() else {}
        if result.get("seconds") is not None:
            estimates[task, model] = result["seconds"]
        else:
            missing.append(f"{task}/{model}")
    plan = {
        "task_count": len(tasks), "stage_1_tasks": sum(t.stage == 1 for t in tasks),
        "stage_2_tasks": sum(t.stage == 2 for t in tasks),
        "deterministic_frequency_jobs": 3,
        "observed_one_epoch_projection_hours": 5 * sum(estimates.values()) / 3600,
        "timing_scope": "Seed42 validation timings extrapolated to five seeds; Test replay and future epoch budget excluded.",
        "missing_timing": missing, "jobs": [
            {**asdict(t), "stage": t.stage, "output": t.target.relative_to(PROJECT).as_posix(),
             "observed_val_seconds": estimates.get((t.task,t.model))} for t in tasks
        ],
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "formal_dry_run.json", plan)
    for item in plan["jobs"]:
        timing = item["observed_val_seconds"]
        print(f"Stage {item['stage']} {item['output']}  {timing if timing is not None else 'pending'} seconds")
    print(json.dumps({k:v for k,v in plan.items() if k not in ("jobs","missing_timing")}, indent=2))
    return plan


def verify_score(job):
    stamp = load_json(job.receipt)
    if stamp["job"] != asdict(job):
        raise ValueError(f"Wrong frozen job receipt: {job.target}")
    for file, digest in stamp["files_sha256"].items():
        if sha256(job.target / file) != digest:
            raise ValueError(f"Formal frozen artifact changed: {job.target / file}")
    return stamp


def raw_topology(task):
    name = SOURCE_TASKS.get(task, "uci_message")
    folder = PROJECT / "data" / name
    m = load_json(folder / "dataset_manifest.json")
    raw = folder / m["file"]
    if sha256(raw) != m["source_sha256"]:
        raise ValueError(f"Original {name} source SHA-256 changed")
    return name, raw, m["split_metadata"], m["split_hash_sha256"]


def prepare_track(task):
    """The authorized formal worker receives one label-free staged stream per track."""
    stage = FORMAL / "input" / task
    stage.mkdir(parents=True, exist_ok=True)
    ready = stage / "receipt.json"
    if ready.exists():
        record = load_json(ready)
        for file, digest in record["hashes"].items():
            if sha256(stage / file) != digest:
                raise ValueError(f"Formal shared input changed: {file}")
        return stage
    name, path, split, expected = raw_topology(task)
    n_train = split["train_count"]
    test_start = n_train + split["val_count"]
    attrs = None
    if name == "reddit":
        # Project out state_label by column index. Read attrs in bounded chunks.
        width = 176
        features = stage / "features.npy"
        mmap = np.lib.format.open_memmap(features, mode="w+", dtype=np.float32,
                                        shape=(split["num_records"], width - 4))
        fields = [0, 1, 2, *range(4, width)]
        keys = []
        count = 0
        for part in pd.read_csv(path, names=range(width), header=None, skiprows=1, usecols=fields, chunksize=4096):
            mmap[count:count + len(part)] = part.iloc[:, 3:].to_numpy(dtype=np.float32)
            keys.append(part.iloc[:, :3])
            count += len(part)
        del mmap
        events = pd.concat(keys, ignore_index=True)
        events.columns = ["user_id", "item_id", "timestamp"]
        events["event_id"] = events.index
        attrs = features.name
        if not events.timestamp.is_monotonic_increasing:
            raise ValueError("Official Reddit row order no longer matches stored attributes")
    else:
        events = topology_events(name, path, float("inf")).reset_index(drop=True)
        events["event_id"] = events.index
        if task in SOURCE_TASKS:
            attrs = "features.npy"
            np.save(stage / attrs, np.empty((len(events), 0), dtype=np.float32))
    events = events[["event_id","user_id","item_id","timestamp"]]
    ids = events.event_id.to_numpy()
    if (len(events) != split["num_records"] or events.timestamp.iloc[test_start] != split["test_ts_range"][0]
            or events.timestamp.iloc[n_train] != split["val_ts_range"][0]
            or compute_split_hash(ids[:n_train], ids[n_train:test_start], ids[test_start:]) != expected):
        raise ValueError(f"Formal split fingerprint mismatch: {task}")
    queries = pd.DataFrame(columns=["event_id","user_id","item_id","timestamp","score_time","variant"]).astype(
        {"event_id":"int64","user_id":"int64","item_id":"int64","timestamp":"float64","score_time":"float64"})
    if name == "uci_message":
        test_topology = load_queries(ROOT / "uci_message_test_0.05.csv")
        matched_test = source_matched_queries(events, split, split_name="test")
        from scripts.phase2a_dual_matched import CSV as dual_val, match_destinations
        prefix = events.assign(split=np.where(ids < n_train, "train", np.where(ids < test_start, "val", "test")))
        dual_test, _ = match_destinations(events, prefix, matched_test, id_base=6*len(events))
        if dual_test.empty:
            raise ValueError("Dual-Matched Test has no valid pairs")
        dual_test[["event_id","anchor_event_id"]].to_parquet(stage / "dual_pairs.parquet", index=False)
        parts = (("val_uniform",load_queries(UNIFORM)),("val_source_matched",load_queries(MATCHED)),
                 ("test_uniform",test_topology),("test_source_matched",matched_test),
                 ("val_dual_matched",load_queries(dual_val)),("test_dual_matched",dual_test))
        queries = pd.concat([tab.drop(columns=["anchor_event_id","destination_count_bin","destination_gap_bin"],errors="ignore").assign(variant=key)
                             for key, tab in parts], ignore_index=True)
    if not queries.event_id.is_unique or set(queries.event_id).intersection(ids):
        raise ValueError(f"Query ID collision: {task}")
    events.to_parquet(stage / "keys.parquet", index=False)
    queries.to_parquet(stage / "queries.parquet", index=False)
    hashes = {file:sha256(stage / file) for file in ("keys.parquet","queries.parquet",attrs,"dual_pairs.parquet" if name=="uci_message" else None) if file}
    write_json(ready, {"name":name,"raw":str(path),"split":split,"split_hash":expected,
                       "hashes":hashes,"attributes":attrs})
    return stage


def formal_worker(stage):
    job = load_json(stage / "job.json")
    if job["validation_only"] or not job["released"]:
        raise PermissionError("Formal worker requires the released plan")
    if job["model"] in BASELINES:
        from scripts.phase2a_baselines import baseline_worker
        baseline_worker(stage)
    elif job["task"] in SOURCE_TASKS:
        from scripts.phase2a_source import worker
        worker(stage)
    else:
        from scripts.phase2a_edge import worker
        worker(stage)


def execute_job(job, stage, plan_sha, on_tick=None):
    if job.receipt.is_file():
        if verify_score(job)["plan_sha256"] != plan_sha:
            raise ValueError("Frozen score belongs to another formal plan")
        return
    info = load_json(stage / "receipt.json")
    m = info["split"]
    n_train = m["train_count"]
    job.target.mkdir(exist_ok=True, parents=True)
    if not (stage / "events.parquet").is_file():
        # One label-free parquet byteset used by both runner interfaces.
        import os
        os.link(stage / "keys.parquet", stage / "events.parquet")
    params = {"sid":appcontainer_identity(),"task":job.task,"model":job.model,"modes":[job.model],
              "seed":job.seed,"epochs":1,"train_count":n_train,"test_start":n_train+m["val_count"],
              "protected":{"raw":info["raw"]},"split":m,"released":True,"validation_only":False,
              "scoring_mode":"source_node" if job.task in SOURCE_TASKS else "edge_pair",
              "bipartite":job.task in SOURCE_TASKS,
              "attributes":str(stage / info["attributes"]) if info["attributes"] else None,
              "attributes_sha256":info["hashes"].get(info["attributes"]),
              "staged_hashes":{"events.parquet":info["hashes"]["keys.parquet"],"queries.parquet":info["hashes"]["queries.parquet"]}}
    cfg = yaml.safe_load((PROJECT / "configs/mvp_4060_v1.3.yaml").read_text(encoding="utf-8-sig"))
    cfg.update(seed=job.seed, phase="phase2_formal", validation_only=False)
    cfg["data"]["datasets"] = [info["name"]]
    cfg["train"]["max_epochs"] = 1
    if job.model == "M4":
        cfg["model"].update(reliability_q75=True, decoupled_inference=True)
        params["protocol"] = {"neighbors":8, "reliability_q75":True, "decoupled_inference":True, "structural":False}
    (stage / "config.yaml").write_text(yaml.safe_dump(cfg),encoding="utf8")
    write_json(stage / "job.json",params)
    stage_entry(stage,"scripts.run_phase2_5seed_supervisor","formal_worker")
    started = time.perf_counter()
    from scripts.phase2_resource_measurement import GpuSamples
    sampler = GpuSamples()

    def sample(work, logs, pid, peak):
        sampler.tick(work, logs, pid, peak)
        if on_tick:
            on_tick(work, logs, pid, peak)

    result, scratch = launch(stage,job.target,timeout_ms=2_700_000,on_tick=sample)
    produced = scratch / "run" if job.model in BASELINES else scratch / "runs" / job.model
    completed = load_json(produced / "completion.json")
    resource_file = produced / "resource.json"
    resources = load_json(resource_file) if resource_file.is_file() else completed
    if (result["peak_sampled_system_ram_gib"] >= 24
            or resources["peak_vram_allocated_gib"] >= 6.3
            or resources.get("peak_vram_reserved_gib", 0) >= 6.3):
        raise RuntimeError(f"Hardware budget exceeded: {resources}")
    if set(load_json(scratch / "isolation.json").values()) != {"access_denied"}:
        raise PermissionError("Formal worker isolation receipt is invalid")
    if sha256(produced / "scores.parquet") != completed["scores_sha256"]:
        raise ValueError("Formal worker score fingerprint mismatch")
    artifacts = {}
    for p in produced.iterdir():
        if p.is_file():
            dest = job.target / p.name
            shutil.copy2(p,dest)
            artifacts[p.name] = sha256(dest)
    write_json(job.receipt, {"job":asdict(job),"plan_sha256":plan_sha,"files_sha256":artifacts,
                             "peak_ram_gib":result["peak_sampled_system_ram_gib"],"seconds":time.perf_counter()-started,
                             "nvidia_smi_process_vram_gib":max(sampler.values) if sampler.values else None,
                             "nvidia_smi_status":sampler.status()})
    verify_score(job)


def execute_authorized(supervisor):
    gate = load_json(RELEASE)
    from scripts.phase2_verify_release import snapshot
    receipt_path = V2_ROOT / "pytest_receipt.json"
    receipt = load_json(receipt_path)
    if (not gate.get("passed") or gate["pytest_receipt_sha256"] != sha256(receipt_path)
            or receipt["source_files_sha256"] != snapshot()
            or receipt["log_sha256"] != sha256(PROJECT / receipt["log"])
            or receipt["exit_code"] or receipt["failed"] or receipt["skips"] or receipt["passed"] < 71):
        raise PermissionError("The current formal code needs a verified release receipt")
    FORMAL.mkdir(exist_ok=True,parents=True)
    if (FORMAL / "test_evaluation_started.json").exists():
        if not (FORMAL / "test_metrics.json").is_file():
            raise RuntimeError("A prior one-time evaluation started without a complete metrics file")
        return True
    jobs = matrix()
    stages = {}
    for track in TRACKS:
        supervisor.state["active_key"] = f"prepare/{track}"
        supervisor.save()
        stages[track] = prepare_track(track)
    plan = FORMAL / "plan.json"
    contents = {"jobs":[asdict(j) for j in jobs],"epochs":1,"config_sha256":sha256(CONFIG),
                "release_sha256":sha256(RELEASE),"locked_variant":"M4-Decoupled","edge_neighbors":8,"negative_fifo":1024,"inputs":{k:sha256(v / "receipt.json") for k,v in stages.items()}}
    if plan.exists():
        if contents != load_json(plan):
            raise ValueError("Would change a previously frozen formal plan")
    else:
        write_json(plan,contents)
    digest = sha256(plan)
    failures = {}
    for phase in (1,2):
        supervisor.state.update(stage=f"Stage {phase} formal",supervisor_status="ALIVE")
        for job in (job for job in jobs if job.stage == phase):
            supervisor.state["active_key"] = f"{job.task}/{job.model}/{job.seed}"
            supervisor.state["worker"] = None
            supervisor.save()
            print(f"Stage {phase} {supervisor.state['active_key']}", flush=True)
            for attempt in range(1, 4):
                try:
                    execute_job(job,stages[job.task],digest,supervisor.tick)
                    failures.pop(supervisor.state["active_key"], None)
                    break
                except Exception as error:
                    key = supervisor.state["active_key"]
                    failures[key] = f"attempt {attempt}: {error}"
                    write_json(FORMAL / "failed_jobs.json",failures)
                    if attempt < 3:
                        time.sleep(5)
            supervisor.tick()
        completed = sum(job.receipt.is_file() for job in jobs if job.stage == phase)
        expected = sum(job.stage == phase for job in jobs)
        supervisor.state[f"stage_{phase}_frozen"] = completed
        supervisor.emit(f"Stage {phase} 已冻结 {completed}/{expected} 组。")
        if failures or completed != expected:
            raise RuntimeError("Formal jobs blocked. See failed_jobs.json and resume the frozen plan.")
    write_json(FORMAL / "failed_jobs.json", {})
    for job in jobs:
        verify_score(job)
    subprocess.run([sys.executable,"-m","scripts.phase2_formal_evaluation"],cwd=PROJECT,check=True)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    options=parser.parse_args()
    if not options.dry_run:
        parser.error("Formal execution is released by master_supervisor, not the dry-run process")
    dry_run()


if __name__=="__main__":
    main()
