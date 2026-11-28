"""Run the approved CP-02 matrix without test labels, then evaluate its frozen outputs once."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

from scripts.cp02_worker import DATASETS, MODES, check_file_boundary
from scripts.evaluate_cp02 import freeze_run, sha256, verify_frozen_run
from src.utils.atomic_state import read_json, write_json
from scripts.windows_appcontainer import appcontainer_identity, launch_worker, worker_appcontainer_sid


PROJECT = Path(__file__).resolve().parents[1]
VERSION = PROJECT / "outputs" / "mvp_v1.3"
GATE_A = VERSION / "gate_a"
GATE_B = VERSION / "gate_b"
STAGE = GATE_B / "worker_input"
INPUT = GATE_A / "real" / "worker_input"
APPROVAL = "批准 v1.3 因果块 256 行上限、冻结后一次性真实评价、Gate B 达标后 Phase-2"


def atomic_json(path: Path, payload):
    return write_json(path, payload)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_fingerprint():
    files = sorted(file for name in ("src", "scripts") for file in (PROJECT / name).rglob("*.py"))
    hashes = {file.relative_to(PROJECT).as_posix(): sha256(file) for file in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def pairs(seed):
    for dataset in DATASETS:
        for mode in MODES:
            yield dataset, mode, f"{dataset}_{mode}_seed{seed}"


def prepare_plan():
    GATE_B.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(exist_ok=True)
    path = GATE_B / "approved_plan.json"
    gate = read_json(GATE_A / "gate_a_status.json")
    if not gate["engineering_checks_passed"] or not gate["pytests_passed"]:
        raise RuntimeError("Gate A engineering evidence is incomplete")
    if gate["synthetic_runs"] != 10 or gate["skipped"] != 0:
        raise RuntimeError("Gate A matrix or pytest evidence is incomplete")

    manifest = read_json(GATE_A / "dataset_manifest.json")["datasets"]
    config_file = GATE_A / "effective_config.yaml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if (tuple(config["data"]["datasets"]) != DATASETS or config["seed"] != 42
            or tuple(config["model"]["history_windows"]) != (2, 8)
            or config["data"].get("causal_block_rows") != 256 or config["data"]["batch_size"] != 256
            or config["train"]["allow_test_gradient_update"]
            or config["model"]["phase2_drift"] or config["model"]["phase2_structure_refine"]):
        raise ValueError("The effective configuration does not match the approved matrix")
    if sha256(config_file) != gate["effective_config_sha256"]:
        raise ValueError("The effective configuration changed after Gate A")
    expected = {
        "approval": APPROVAL,
        "config_sha256": sha256(config_file),
        "contract_sha256": sha256(PROJECT / "research_contract_mvp_v1.3.md"),
        "source_sha256": source_fingerprint(),
        "prepared_sha256": {dataset: sha256(INPUT / f"{dataset}.npz") for dataset in DATASETS},
        "label_sources_sha256": {dataset: manifest[dataset]["source_sha256"] for dataset in DATASETS},
        "seed": config["seed"],
        "matrix": [run for _, _, run in pairs(config["seed"])],
        "deterministic_cuda": True,
        "causal_block_rows": 256,
        "evaluation_policy": "single evaluator after all scores are frozen; real class gate before metrics",
    }
    if expected["contract_sha256"] != gate["v13_contract_sha256"]:
        raise ValueError("The v1.3 contract changed after Gate A")
    for dataset, prepared_hash in expected["prepared_sha256"].items():
        if prepared_hash != manifest[dataset]["prepared_artifact"]["sha256"]:
            raise ValueError(f"Gate A prepared artifact changed: {dataset}")
    if path.is_file():
        plan = read_json(path)
        if {k: plan[k] for k in expected} != expected:
            raise ValueError("The previously approved data, config, or source no longer matches")
    else:
        plan = {**expected, "recorded_utc": timestamp()}
        atomic_json(path, plan)
    if not (STAGE / "config.yaml").exists():
        shutil.copyfile(config_file, STAGE / "config.yaml")
    if sha256(STAGE / "config.yaml") != plan["config_sha256"]:
        raise ValueError("Worker configuration does not match the approved bytes")
    return plan


@contextmanager
def exclusive_run():
    import msvcrt

    GATE_B.mkdir(parents=True, exist_ok=True)
    with (GATE_B / "workflow.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _set_status(**payload):
    write_json(GATE_B / "workflow_status.json", {"updated_utc": timestamp(), **payload}, advisory=True)


def run_worker(stage: Path):
    control = read_json(stage / "job.json")
    sid = worker_appcontainer_sid()
    if not sid or sid != control["expected_sid"]:
        raise PermissionError("The real worker must use the project AppContainer")
    denial = check_file_boundary(control["protected"])
    evidence = {"sid": sid, "denial": denial, "input_sha256": control["input_sha256"]}
    atomic_json(Path("isolation.json"), evidence)
    if not denial or set(denial.values()) != {"access_denied"}:
        raise PermissionError("Protected-file challenge failed")
    if sha256(stage / "config.yaml") != control["config_sha256"]:
        raise ValueError("Worker configuration hash mismatch")

    import torch

    from scripts.run_mvp import run_single_experiment
    from src.data.prepared_events import read_prepared_bundle
    from src.utils.env_probe import probe_environment

    cfg = yaml.safe_load((stage / "config.yaml").read_text(encoding="utf-8"))
    env = probe_environment(check_path=str(stage),
                            vram_target_gib=cfg["hardware"]["vram_target_gib"],
                            ram_target_gib=cfg["hardware"]["ram_target_gib"])
    atomic_json(Path("env_probe.json"), env)
    if not env["gate_a_env_ready"]:
        raise RuntimeError(f"Resource or BF16 gate failed: {env['blockers']}")
    torch.use_deterministic_algorithms(True)

    completed = []
    for dataset in DATASETS:
        source = Path(control["input"]) / f"{dataset}.npz"
        if sha256(source) != control["input_sha256"][dataset]:
            raise ValueError(f"Prepared input fingerprint changed: {dataset}")
        bundle = read_prepared_bundle(source, synthetic=False)
        if bundle.dataset_name != dataset or bundle.labels_path is not None:
            raise ValueError("Unexpected real input identity")
        for split in ("train", "val", "test"):
            blocks = bundle.iter_blocks(split)
            if any(b.event_timestamps is None or not 1 <= len(b.event_ids) <= 256 for b in blocks):
                raise ValueError(f"Unapproved block layout for {dataset}/{split}")
        for mode in MODES:
            name = f"{dataset}_{mode}_seed{cfg['seed']}"
            run = Path("runs") / name
            receipt = run / "frozen_run.json"
            if receipt.is_file():
                verify_frozen_run(run, mode, read_json(receipt))
                completed.append(name)
                continue

            started = time.perf_counter()
            def progress(values):
                write_json(Path("progress.json"), {
                    "state": "running", "dataset": dataset, "mode": mode, "run_id": name,
                    "completed_runs": completed, "current_run_seconds": time.perf_counter() - started,
                    **values,
                }, advisory=True)

            progress({"part": "initializing"})
            print(f"Starting {name}", flush=True)
            completion = run_single_experiment(bundle, mode, cfg, run, progress_hook=progress)
            resource = read_json(run / "resource.json")
            if resource["peak_vram_allocated_gib"] > cfg["hardware"]["vram_target_gib"]:
                raise RuntimeError(f"Allocated VRAM gate failed for {name}")
            if resource["process_tree_rss_gib"] > cfg["hardware"]["ram_target_gib"]:
                raise RuntimeError(f"Process RAM gate failed for {name}")
            atomic_json(receipt, freeze_run(run, mode, completion))
            completed.append(name)
            progress({"part": "run_frozen"})
            print(f"Frozen {name}", flush=True)
        del bundle
    write_json(Path("progress.json"), {"state": "complete", "completed_runs": completed}, advisory=True)


def _move_results_to_project(work: Path, plan):
    target = GATE_B / "isolated_runs"
    if not target.is_dir():
        pending = Path(tempfile.mkdtemp(prefix="results_", dir=GATE_B)) / "isolated_runs"
        shutil.copytree(work / "runs", pending)
        pending.rename(target)
        pending.parent.rmdir()
    matrix = {}
    for dataset, mode, name in pairs(plan["seed"]):
        run = target / name
        receipt = read_json(run / "frozen_run.json")
        verify_frozen_run(run, mode, receipt)
        matrix[name] = receipt
    atomic_json(GATE_B / "score_freeze.json", {
        "kind": "real_gate_b", "plan_sha256": sha256(GATE_B / "approved_plan.json"),
        "frozen_utc": timestamp(), "runs": matrix,
    })



@contextmanager
def _gpu_telemetry():
    """Record driver-level temperature and memory alongside the worker's allocator stats."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        print("nvidia-smi unavailable; worker allocator metrics remain active.", flush=True)
        yield
        return

    destination = GATE_B / f"gpu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with destination.open("wb") as stream:
        process = subprocess.Popen([
            smi, "--query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.free",
            "--format=csv", "-l", "2",
        ], stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()

def supervise():
    with exclusive_run():
        plan = prepare_plan()
        if (GATE_B / "gate_b_result.json").is_file():
            print("Gate B already evaluated once. See gate_b_result.json.")
            return
        freeze_path = GATE_B / "score_freeze.json"
        _set_status(state="starting", supervisor_pid=os.getpid(), labels_opened=False)
        try:
            if not freeze_path.is_file():
                # These existing paths are challenged by the actual worker before computation.
                protected = {
                    "wikipedia_raw": PROJECT / "data/wikipedia/wikipedia.csv",
                    "mooc_raw_archive": PROJECT / "data/mooc_candidate/act-mooc.tar.gz",
                    "previous_wikipedia_labels": PROJECT / "outputs/mvp_v1/gate_a_preflight/wikipedia/wikipedia_labels.parquet",
                    "synthetic_label_canary": GATE_A / "synthetic_label_access_control.txt",
                }
                if not all(path.is_file() for path in protected.values()):
                    raise FileNotFoundError("A required isolation witness is missing")
                control = {
                    "expected_sid": appcontainer_identity(), "protected": {key: str(path) for key, path in protected.items()},
                    "config_sha256": plan["config_sha256"], "input_sha256": plan["prepared_sha256"],
                    "input": str(INPUT),
                }
                atomic_json(STAGE / "job.json", control)
                entry = STAGE / "entry.py"
                entry.write_text(
                    f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(PROJECT)!r})\n"
                    "from scripts.cp02_gate_b import run_worker\nrun_worker(Path(sys.argv[1]))\n",
                    encoding="utf-8",
                )

                def on_tick(work, logs, pid, peak_ram):
                    progress_path = work / "progress.json"
                    try:
                        progress = read_json(progress_path) if progress_path.is_file() else {}
                    except (OSError, json.JSONDecodeError):
                        return
                    _set_status(state="training", supervisor_pid=os.getpid(), worker_pid=pid,
                                labels_opened=False, sampled_ram_peak_gib=peak_ram, progress=progress,
                                worker_stdout=str(logs / "worker_stdout.log"), checkpoint_root=str(work / "runs"))

                key = "gate_b_" + sha256(GATE_B / "approved_plan.json")[:24]
                with _gpu_telemetry():
                    launch = launch_worker(PROJECT, STAGE, entry, [STAGE], timeout_ms=None, work_key=key, on_tick=on_tick)
                work, log_dir = Path(launch["work_dir"]), Path(launch["logs_dir"])
                archive = GATE_B / "attempts" / log_dir.name
                archive.mkdir(parents=True)
                for name in ("worker_stdout.log", "worker_stderr.log", "system_ram.csv"):
                    if (log_dir / name).is_file():
                        shutil.copy2(log_dir / name, archive / name)
                for name in ("isolation.json", "env_probe.json", "progress.json"):
                    if (work / name).is_file():
                        shutil.copy2(work / name, archive / name)
                atomic_json(archive / "launch.json", launch)
                if launch["exit_code"] or launch["stop_reason"]:
                    raise RuntimeError(f"Worker stopped at resource or execution gate: {launch}. See {archive}.")
                _move_results_to_project(work, plan)

            _set_status(state="frozen_waiting_for_independent_evaluation", supervisor_pid=os.getpid(), labels_opened=False)
            command = [sys.executable, "-m", "scripts.evaluate_cp02_real"]
            with (GATE_B / "evaluation.log").open("ab") as log:
                subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
            report = read_json(GATE_B / "gate_b_result.json")
            _set_status(state="evaluated", gate_b_pass=report["gate_b_pass"],
                        labels_opened=True, phase2_authorized_if_passed=report["gate_b_pass"])
        except Exception as error:
            opened = (GATE_B / "evaluation_started.json").exists()
            _set_status(state="stopped", labels_opened=opened, reason=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    options = parser.parse_args()
    if options.action == "prepare":
        prepare_plan()
    else:
        supervise()


if __name__ == "__main__":
    main()
