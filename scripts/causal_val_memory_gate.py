"""One supervised Windows AppContainer per Round 4 validation model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from scripts.windows_appcontainer import appcontainer_identity, launch_worker
from src.utils.atomic_state import write_json

PROJECT = Path(__file__).resolve().parents[1]
R4 = PROJECT / "outputs/mvp_v2.2/residual_rounds/round4"
REFERENCE = R4 / "causal_validation"
ROOT = R4 / "memory_gate"
V21 = PROJECT.parents[1] / "branches/v2.1/outputs/mvp_v2.1"
GIB = 2**30
RSS_LIMIT = 4.5
DELTA_LIMIT = 4.0
AVAILABLE_MIN = 2.5
JOBS = ((42, "M4"), (42, "round3"), (42, "round4"), (43, "M4"))
BASELINES = ("ARES", "GeneralDyG", "SLADE", "RustGraph-Causal", "causal-CLDG", "TADDY")
UCI = "uci_message_injected"
SOURCES = ("reddit_state_change", "bitcoin_otc_real")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def system_gib():
    m = psutil.virtual_memory()
    return (m.total - m.available) / GIB


class MemoryWatch:
    def __init__(self):
        memory = psutil.virtual_memory()
        self.start_used = (memory.total - memory.available) / GIB
        self.min_available = memory.available / GIB
        self.delta = self.rss = self.tree_rss = self.private = 0.0
        self.start = time.monotonic()

    def observe(self, pid, memory):
        self.min_available = min(self.min_available, memory.available / GIB)
        self.delta = max(self.delta, (memory.total - memory.available) / GIB - self.start_used)
        counters = []
        try:
            proc = psutil.Process(pid)
            for p in (proc, *proc.children(recursive=True)):
                try:
                    counters.append(p.memory_info())
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        self.rss = max(self.rss, max((m.rss / GIB for m in counters), default=0))
        self.tree_rss = max(self.tree_rss, sum(m.rss / GIB for m in counters))
        self.private = max(self.private, sum(getattr(m, "private", 0) / GIB for m in counters))
        if self.min_available < AVAILABLE_MIN:
            return "available_ram_below_2.5_gib"
        if self.delta > DELTA_LIMIT:
            return "delta_ram_over_4_gib"
        if self.rss > RSS_LIMIT:
            return "process_rss_over_4.5_gib"
        return None

    def report(self):
        return {"system_start_used_gib": self.start_used, "system_peak_ram_gib": self.start_used + self.delta,
                "delta_ram_gib": self.delta, "minimum_available_ram_gib": self.min_available,
                "process_peak_rss_gib": self.rss, "tree_peak_rss_gib": self.tree_rss,
                "tree_peak_private_gib": self.private}


def model_folder(task, seed, model):
    return (ROOT if task == UCI else ROOT / task) / f"seed{seed}" / model


def stage_model(task, seed, model, folder):
    stage = folder / "input"
    stage.mkdir(parents=True, exist_ok=True)
    inputs = {}
    if task == UCI:
        old = R4 / "seed42/input"
        saved = load(old / "job.json")
        frozen = REFERENCE / "queries" / "worker.parquet"
        fixed_queries = frozen if frozen.is_file() else REFERENCE / "queries_worker.parquet"
        pinned = load(REFERENCE / "seed42/pair/input/job.json")["inputs"]["queries.parquet"]
        assets = (("events.parquet", old / "events.parquet", saved["inputs"]["events.parquet"]),
                  ("queries.parquet", fixed_queries, pinned))
    else:
        old = REFERENCE / "source_inputs" / task
        saved = load(old / "receipt.json")
        assets = tuple((name, old / name, digest) for name, digest in saved["inputs"].items())
    for name, path, expected in assets:
        if sha(path) != expected:
            raise ValueError("Validation-only input changed")
        dest = stage / name
        if name == "features.npy":
            if not dest.exists():
                os.link(path, dest)
            if sha(dest) != expected:
                raise ValueError("Linked attributes changed")
        else:
            shutil.copyfile(path, dest)
        inputs[name] = expected
    if model not in ("round3", "round4"):
        archive = V21 / "phase2_formal/runs" / task / f"seed{seed}" / model
        key = model + ".pt"
        expected = load(archive / "freeze.json")["files_sha256"]["last.pt"]
        shutil.copyfile(archive / "last.pt", stage / key)
        inputs[key] = sha(stage / key)
        if inputs[key] != expected:
            raise ValueError(f"Frozen checkpoint changed for {seed}/{model}")
    job = {"seed": seed, "models": [model], "train_count": saved["train_count"], "protected": saved["protected"],
           "sid": appcontainer_identity(), "inputs": inputs, "memory_equivalent_replay": model != "M4",
           "scoring_mode": "edge_pair" if task == UCI else "source_node", "attributes": "features.npy" in inputs}
    write_json(stage / "job.json", job)
    entry = stage / "entry.py"
    entry.write_text(
        f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(PROJECT)!r})\n"
        f"from scripts.repair_round4_validation import worker\nworker(Path({str(stage)!r}))\n",
        encoding="utf-8")
    return stage, entry


def launch_one(seed, model, task=UCI):
    folder = model_folder(task, seed, model)
    ready = folder / "receipt.json"
    if ready.is_file():
        name = model + ".parquet"
        if sha(folder / name) != load(ready)["files"][name]:
            raise ValueError("A frozen memory gate score changed")
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    if psutil.virtual_memory().available / GIB < AVAILABLE_MIN:
        write_json(folder / "preflight.json", {"status": "insufficient_available_ram", "minimum_gib": AVAILABLE_MIN})
        return 75
    stage, entry = stage_model(task, seed, model, folder)
    watch = MemoryWatch()
    with (folder / "rss_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        samples = csv.writer(stream)
        samples.writerow(("seconds", *watch.report()))

        def probe(pid, memory):
            reason = watch.observe(pid, memory)
            samples.writerow((round(time.monotonic() - watch.start, 4), *watch.report().values()))
            stream.flush()
            return reason

        launch = launch_worker(PROJECT, stage, entry, timeout_ms=900_000, ram_limit_gib=float("inf"),
                               resource_guard=probe)
    work = Path(launch["work_dir"])
    phases = work / "phases.json"
    launch.update(memory=watch.report(), phases=load(phases) if phases.is_file() else [])
    write_json(folder / "launch.json", launch)
    if launch["exit_code"] or launch["stop_reason"]:
        stderr = Path(launch["logs_dir"]) / "worker_stderr.log"
        print(json.dumps({"seed": seed, "model": model, "stop_reason": launch["stop_reason"],
                          "error": stderr.read_text(encoding="utf-8", errors="replace")[-1600:]}), flush=True)
        return 75 if launch["stop_reason"] else 1
    receipt = load(work / "receipt.json")
    if set(receipt["isolation"].values()) != {"access_denied"}:
        raise RuntimeError("Replayed score failed memory or file isolation gate")
    source = work / (model + ".parquet")
    if sha(source) != receipt["files"][source.name]:
        raise ValueError("Worker score transfer mismatch")
    shutil.copyfile(source, folder / source.name)
    receipt.update(memory=watch.report(), input_hashes=load(stage / "job.json")["inputs"])
    write_json(ready, receipt)
    return 0


def verify_sources():
    result = {}
    for row in load(R4 / "result.json")["full_gate"]["seeds"]:
        for task, item in row["source_passthrough"].items():
            if sha(Path(item["path"])) != item["sha256"]:
                raise ValueError("Frozen source score changed")
            result[f"{task}:{row['seed']}"] = item["sha256"]
    if len(result) != 6:
        raise ValueError("Missing frozen source score receipts")
    return result


def compare_seed42():
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd
    from scripts.phase2a_evaluation import lock_keys
    from scripts.run_residual_round4 import calibrate, cohort_coordinates, grade, PROTOCOL
    from scripts.run_residual_rounds import CONFIG, combine

    historical = load(REFERENCE / "causal_fast_gate.json")
    src = R4 / "seed42/input"
    if sha(src / "events.parquet") != load(src / "job.json")["inputs"]["events.parquet"]:
        raise ValueError("Event prefix changed")
    events = pd.read_parquet(src / "events.parquet")
    n = load(src / "job.json")["train_count"]
    queries_path = REFERENCE / "queries.parquet"
    if sha(queries_path) != historical["queries_sha256"]:
        raise ValueError("Original repaired query set changed")
    queries = pd.read_parquet(queries_path)
    q = dict(iter(queries.groupby("variant")))
    keys = lock_keys(events, n)
    coords = cohort_coordinates(SimpleNamespace(train=n, keys=keys, queries=q, dual=q["dual_matched"]))
    times = pd.concat([keys, queries]).set_index("event_id", verify_integrity=True).score_time
    reads, score_max = {}, {}
    for name in ("M4", "round3", "round4"):
        path = ROOT / "seed42" / name / (name + ".parquet")
        saved = load(path.parent / "receipt.json")
        if sha(path) != saved["files"][path.name]:
            raise ValueError("Optimized score changed")
        reads[name] = pd.read_parquet(path).set_index("event_id", verify_integrity=True)
        old = REFERENCE / "seed42" / path.name
        group = "anchor" if name == "M4" else "pair"
        if sha(old) != historical["worker"][group]["files"][path.name]:
            raise ValueError("Historical score provenance mismatch")
        previous = pd.read_parquet(old).set_index("event_id", verify_integrity=True)
        if not previous.index.equals(reads[name].index):
            raise ValueError("Optimized replay changed event inventory")
        fields = ("final_score",) if name == "M4" else ("pair", "a_pair")
        score_max[name] = max(float(np.abs(previous[k].astype(float) - reads[name][k].astype(float)).max())
                              for k in fields)
    base = reads["M4"].final_score
    a, b = (reads[k].loc[base.index] for k in ("round3", "round4"))
    prior, _ = combine(base.index.to_numpy(), base.to_numpy(), a.pair.to_numpy(), a.a_pair.to_numpy(),
                       n, load(CONFIG)["weight"])
    fused, selected = calibrate(base, b.pair.to_numpy(), b.a_pair.to_numpy(bool), n, times, coords,
                                pd.Series(prior, index=base.index), load(PROTOCOL))
    metrics = {k: grade(fused, subset) for k, subset in coords.items()}
    differences = [abs(metrics[k][m] - historical["metrics"][k]["round4_fusion"][m])
                   for k in coords for m in ("auroc", "ap")]
    reported = REFERENCE / "seed42/causal_fast_scores.parquet"
    if sha(reported) != historical["scores_sha256"]:
        raise ValueError("Frozen fused score history changed")
    expected_frame = pd.read_parquet(reported)
    if (not expected_frame.index.is_unique
            or not expected_frame.index.sort_values().equals(base.index[base.index >= n].sort_values())):
        raise ValueError("Frozen fused score event inventory differs")
    expected = expected_frame.round4_fusion
    fused_delta = float(np.abs(expected - fused.loc[expected.index]).max())
    result = {"score_max_abs_error": score_max, "metric_max_abs_error": max(differences), "metrics": metrics,
              "fused_validation_score_max_abs_error": fused_delta,
              "same_selected_weight": selected["late_pair_weight"] == historical["calibration"]["late_pair_weight"],
              "source_files": verify_sources()}
    write_json(ROOT / "seed42_comparison.json", result)
    if max(score_max["round3"], score_max["round4"], *differences) >= 1e-7 or not result["same_selected_weight"]:
        raise ValueError("Optimized replay exceeded numeric equivalence tolerance")


def supervise_command(command, receipt):
    watch = MemoryWatch()
    status = 75
    reason = None
    if watch.min_available >= AVAILABLE_MIN:
        with subprocess.Popen(command, cwd=PROJECT) as child:
            while child.poll() is None:
                reason = watch.observe(child.pid, psutil.virtual_memory())
                if reason:
                    try:
                        for p in reversed(psutil.Process(child.pid).children(recursive=True)):
                            try:
                                p.terminate()
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                pass
                    except psutil.NoSuchProcess:
                        pass
                    child.terminate()
                    child.wait()
                    break
                time.sleep(.15)
            status = child.returncode if not reason else 75
    write_json(receipt, {"exit_code": status, "memory": watch.report(), "stop_reason": reason})
    return status


def run(wait_seconds):
    ROOT.mkdir(exist_ok=True)
    write_json(ROOT / "source_hashes.json", verify_sources())
    samples = []
    deadline = time.monotonic() + wait_seconds
    while True:
        memory = psutil.virtual_memory()
        samples.append({"system_used_gib": (memory.total - memory.available) / GIB,
                        "available_gib": memory.available / GIB})
        if memory.available / GIB >= AVAILABLE_MIN or time.monotonic() >= deadline:
            break
        time.sleep(2)
    write_json(ROOT / "host_preflight.json", {"samples": samples, "limits": {"process_peak_rss_gib": RSS_LIMIT,
               "delta_ram_gib": DELTA_LIMIT, "available_gib_min": AVAILABLE_MIN}})
    base = [sys.executable, "-m", "scripts.causal_val_memory_gate"]
    for seed, model in JOBS:
        print(f"Memory gate {seed}/{model}", flush=True)
        status = subprocess.run([*base, "--launch", str(seed), model], cwd=PROJECT).returncode
        if status:
            result = {"passed": False, "phase2_started": False, "blocked_job": [seed, model], "exit_code": status}
            write_json(ROOT / "status.json", result)
            print(result, flush=True)
            return status
    status = supervise_command([*base, "--compare"], ROOT / "comparison_launch.json")
    peaks = {f"{seed}/{model}": load(ROOT / f"seed{seed}" / model / "receipt.json")["memory"] for seed, model in JOBS}
    result = {"passed": status == 0, "phase2_started": False, "memory": peaks}
    write_json(ROOT / "status.json", result)
    print(result, flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", nargs=2)
    parser.add_argument("--task", choices=(UCI, *SOURCES), default=UCI)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--poll-host-seconds", type=int, default=45)
    args = parser.parse_args()
    if args.launch:
        seed, model = args.launch
        if int(seed) not in (42, 43, 44) or model not in ("M4", "round3", "round4", *BASELINES):
            raise ValueError("Job must belong to the Val-only comparison matrix")
        if args.task in SOURCES and model not in BASELINES:
            raise ValueError("Source-node model scores are frozen or recomputed by the evaluator")
        return launch_one(int(seed), model, args.task)
    if args.compare:
        compare_seed42()
        return 0
    return run(args.poll_host_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
