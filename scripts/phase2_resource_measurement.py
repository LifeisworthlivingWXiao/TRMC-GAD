"""Complete missing Stage-1 resource fields without changing the original score files."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import psutil

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES, TRACKS, run_baseline
from scripts.phase2a_edge import run_uci
from scripts.phase2a_report import model_paths
from scripts.phase2a_source import PROJECT, ROOT, run_source, load_json
from scripts.master_supervisor import REPORTS, exclusive
from src.utils.atomic_state import write_json, read_json

PROFILE = ROOT / "resources"
METRICS = ("peak_vram_allocated_gib","peak_vram_reserved_gib",
           "epoch_seconds","inference_events_per_second")


def command(*args):
    return subprocess.run(["nvidia-smi",*args],capture_output=True,text=True,check=True,timeout=5,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).stdout.strip()


class GpuSamples:
    def __init__(self):
        self.driver = command("--query-gpu=driver_model.current","--format=csv,noheader").splitlines()[0]
        self.values = []
        self.last = 0.0
        self.observed = 0

    def tick(self, work, logs, pid, peak):
        if time.monotonic() - self.last < 15:
            return
        self.last = time.monotonic()
        try:
            current = psutil.Process(pid)
            accepted = {pid,*[x.pid for x in current.children(recursive=True)]}
            rows = command("--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits").splitlines()
            for row in rows:
                bits = row.split(",",1)
                if len(bits)==2 and bits[0].strip().isdigit() and int(bits[0]) in accepted:
                    self.observed += 1
                    value = bits[1].strip()
                    if value.isdigit(): self.values.append(int(value)/1024)
        except (subprocess.SubprocessError,psutil.Error,OSError):
            pass

    def status(self):
        if self.values:
            return "measured"
        if self.driver=="WDDM":
            return "unavailable_wddm"
        return "no_compute_process_sample"


def benchmark_one(task,model):
    old, old_launch, old_receipt = model_paths(task,model)
    original=old/"scores.parquet"
    report_path=ROOT/task/"seed42"/model/"metrics.json"
    info=load_json(report_path)
    if sha256(original)!=info["scores_sha256"]:
        raise ValueError(f"Historical validation scores changed: {task}/{model}")
    target=PROFILE/task/model
    result_file=target/"measurement.json"
    if result_file.is_file():
        return load_json(result_file)
    target.mkdir(parents=True,exist_ok=True)
    gpu=GpuSamples()
    initial_resource=load_json(old/"resource.json") if (old/"resource.json").exists() else load_json(old_receipt)
    if model in BASELINES:
        run=target/"run"
        run_baseline(task,model,target_override=target,on_tick=gpu.tick)
        resources=load_json(run/"resource.json")
        replayed="one_epoch_plus_replay"
    elif task==TRACKS[2]:
        run=target/"M4"
        run_uci(["M4"],target_override=target,on_tick=gpu.tick)
        resources=load_json(run/"completion.json")
        replayed="one_epoch_plus_replay"
    else:
        run=target/"M4"
        run_source(task,["M4"],target_override=target,on_tick=gpu.tick,resume_from=old)
        resources=load_json(run/"resource.json")
        # Original CUDA peaks are end-to-end; the extra pass only timed frozen inference.
        for k in METRICS[:2]:
            resources[k]=initial_resource[k]
        replayed="frozen_checkpoint_inference; original CUDA/epoch telemetry retained"
    replay=pd.read_parquet(run/"scores.parquet",columns=["event_id","final_score"]).set_index("event_id",verify_integrity=True)
    previous=pd.read_parquet(original,columns=["event_id","final_score"]).set_index("event_id",verify_integrity=True)
    if set(previous.index)!=set(replay.index):
        raise ValueError(f"Profiling changed score identities: {task}/{model}")
    delta=float(np.max(np.abs(previous.final_score-replay.loc[previous.index,"final_score"])))
    if delta > 1e-6 and not (model=="M4" and task!=TRACKS[2]):
        raise ValueError(f"Profiling replay score discrepancy {task}/{model}: {delta}")
    if delta > 1e-6:
        replayed += "; timing only, score replay differs; evaluation uses original frozen scores"
    app=load_json(target/"launch.json")
    result={"task":task,"model":model,"original_sha256":info["scores_sha256"],"profile_sha256":sha256(run/"scores.parquet"),
            "replay_max_abs_diff":delta, "score_use":"original_frozen",
            **{k:resources.get(k) for k in METRICS},
            "peak_ram_gib":max(info["peak_ram_gib"],app["peak_sampled_system_ram_gib"]),
            "nvidia_smi_process_vram_gib":max(gpu.values) if gpu.values else None,
            "nvidia_smi_status":gpu.status(),"measurement_scope":replayed}
    write_json(result_file,result)
    print(result,flush=True)
    return result


def run():
    from scripts.phase2a_dual_matched import run as dual
    while True:
        path=REPORTS/"ledger.json"
        if path.is_file():
            state=read_json(path)
            if state["supervisor_status"]=="DONE" or not psutil.pid_exists(state["pid"]):
                break
        time.sleep(5)
    PROFILE.mkdir(parents=True,exist_ok=True)
    with exclusive():
        dual()
        results=[];errors={}
        for task in (TRACKS[1],TRACKS[2],TRACKS[0]):
            for model in (*BASELINES,"M4"):
                try:
                    results.append(benchmark_one(task,model))
                except Exception as exc:
                    errors[f"{task}/{model}"]=str(exc)
                    print(f"{task}/{model}: {exc}",flush=True)
        payload={"rows":results,"errors":errors,"complete":len(results)==21 and not errors}
        write_json(PROFILE/"telemetry.json",payload)
        if payload["complete"]:
            write_json(ROOT/"resource_measurement_receipt.json",payload)


if __name__=="__main__":
    run()
