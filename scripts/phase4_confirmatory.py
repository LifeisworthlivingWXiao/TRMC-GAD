"""One-time, approval-bound MathOverflow confirmation. No legacy Test inputs."""
from datetime import datetime, timezone
from gzip import decompress
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from urllib.request import urlopen
import argparse
import ctypes
import json
import platform
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from scripts.causal_val_memory_gate import MemoryWatch
from scripts.cp02_worker import check_file_boundary
from scripts.phase4_mathoverflow_dry_run import simple_count
from scripts.windows_appcontainer import appcontainer_identity, launch_worker, worker_appcontainer_sid
from scripts.phase4_confirmatory_metrics import (
    CPU_MODELS, MODELS, SEEDS, assert_sha, run_key, run_specs, sha,
)
from src.data.phase4_mathoverflow_matcher import CUTOFF, EVENTS, apply_self_loop_policy, diagnostics, query_tables
from src.utils.atomic_state import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
R5 = ROOT / "outputs/mvp_v2.2/round5"
PLAN = R5 / "checkpoint_b_review/phase4_draft_pins_v2.json"
PRE = R5 / "phase4_preapproval"
PREVIEW = R5 / "phase4_confirmatory_development_check"
OUT = R5 / "phase4_confirmatory"
LEDGER = "phase4_independent_confirmatory_ledger.json"
ZIP = "TRMC-GAD_Phase4_Confirmatory_Evidence.zip"
PLAN_HASH = "74fb8efba629168d82d7e41541ed0c363818aeacf298163f095eb8da64fa113b"
MATCHER = "src/data/phase4_mathoverflow_matcher.py"
MATCHER_HASH = "4e531847357ca3bb9eb3b1d6df23299447e3151eae3e73de30aaab8342843783"
QUERY_FIELDS = [*EVENTS, "score_time", "variant"]
GIB = 2**30
POOLS = {"e00": ("mixed", 0), "R1": ("mixed", 8),
         "Uniform-Only": ("uniform", 0), "Matched-Only": ("matched", 0)}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_approval():
    assert_sha(PLAN, PLAN_HASH)
    assert_sha(ROOT / MATCHER, MATCHER_HASH)
    plan = read_json(PLAN)
    pre = read_json(PRE / "preapproval_receipt.json")
    assert_sha(PRE / "PHASE4_FINAL_RELEASE_SIGNOFF.md", pre["signoff_card_sha256"])
    if (pre["plan_sha256"] != PLAN_HASH or pre["matcher_sha256"] != MATCHER_HASH
            or plan["final_generator_implementation_sha256"] != MATCHER_HASH
            or plan["stream"] != "MathOverflow" or not plan["proposed_only"]
            or plan["approval"] is not None or plan["phase4_test_released"]
            or set(plan["models"]) != set(MODELS) or tuple(plan["seeds"]) != SEEDS
            or plan["bootstrap"]["base_blocks_per_cluster"] != [8, 16, 32]
            or plan["bootstrap"]["replicates"] != 1000 or plan["bootstrap"]["seed"] != 2026
            or plan["bootstrap"]["primary_blocks_per_cluster"] != 16 or plan["block_max_rows"] != 256
            or plan["epochs"] != 1 or plan["negative_candidates"] != 2 or plan["dropout"] != 0
            or plan["relation_learning_rate"] != .001
            or any(plan["models"][m]["novel_beta"] != beta
                   or plan["models"][m].get("negative_pool", "mixed") != pool
                   for m, (pool, beta) in POOLS.items())
            or not all(read_json(PRE / "matcher_diagnostics.json")["gates"].values())
            or len(pre["models"]) != 7 or pre["tests_passed"] != 96):
        raise PermissionError("The one-time approval does not match the preapproval receipts")
    for rel, digest in plan["source_hashes"].items():
        assert_sha(ROOT / rel, digest)
    return plan, pre


def acquire(plan):
    topo = plan["topology_audit"]
    with urlopen(topo["source"], timeout=90) as result:
        compressed = result.read()
    if sha256(compressed).hexdigest() != topo["source_compressed_sha256"]:
        raise ValueError("Unexpected MathOverflow snapshot bytes")
    raw = decompress(compressed)
    data = np.loadtxt(BytesIO(raw), dtype=np.int64, ndmin=2)
    if data.shape != (506550, 3):
        raise ValueError("Expected exactly the approved three-column unlabeled topology")
    events = apply_self_loop_policy(pd.DataFrame(
        dict(event_id=np.arange(len(data)), user_id=data[:, 0], item_id=data[:, 1], timestamp=data[:, 2])
    ))
    train = int(np.searchsorted(events.timestamp, CUTOFF, side="left"))
    if not 0 < train < len(events) or len(events) - train != topo["eligible_nonself_event_inventory_before_anchor_filters"]:
        raise ValueError("Approved timestamp cutoff or non-self-loop inventory disagrees")
    return events, train, {"source_sha256": sha256(compressed).hexdigest(),
                           "uncompressed_sha256": sha256(raw).hexdigest(), "physical_rows": len(data)}


def code_manifest():
    return {p.relative_to(ROOT).as_posix(): sha(p) for directory in ("scripts", "src")
            for p in sorted((ROOT / directory).rglob("*.py"))}


def verify_code(hashes):
    for name, digest in hashes.items():
        assert_sha(ROOT / name, digest)


def stage(folder, events, train, provenance, scope, hashes):
    staged = folder / "staged"
    private = folder / "evaluator_private"
    staged.mkdir()
    private.mkdir()
    tables, anchors = query_tables(events, train)
    detail = diagnostics(tables, anchors)
    full = pd.concat(tables.values(), ignore_index=True)
    for filename, frame in (("staged/events.parquet", events), ("staged/queries.parquet", full[QUERY_FIELDS]),
                            ("evaluator_private/query_keys.parquet", full),
                            ("evaluator_private/sampled_anchors.parquet", pd.DataFrame({"event_id": anchors}))):
        frame.to_parquet(folder / filename, index=False)
    write_json(private / "matcher_receipt.json", detail)
    manifest = {
        **provenance, "scope": scope, "train_events": train, "evaluation_events": len(events) - train,
        "confirmation_cutoff": CUTOFF, "block_rows": 256, "matcher_sha256": MATCHER_HASH, "plan_sha256": PLAN_HASH,
        "event_identity": "official source digest and zero-based physical row ordinal",
        "files_sha256": {p.relative_to(folder).as_posix(): sha(p)
                         for path in (staged, private) for p in sorted(path.iterdir())},
    }
    write_json(folder / "input_manifest.json", manifest)
    write_json(staged / "job.json", {
        "scope": scope, "train_count": train, "evaluation_events": len(events) - train,
        "input_sha256": {name: manifest["files_sha256"][f"staged/{name}"] for name in ("events.parquet", "queries.parquet")},
        "plan_sha256": PLAN_HASH, "code_sha256": {name: hashes[name] for name in (
            MATCHER, "scripts/phase4_confirmatory.py", "scripts/phase4_confirmatory_metrics.py",
            "src/models/dual_view.py", "src/baselines/phase2_replay.py")},
        "protected": {"evaluation_inventory": str(private / "query_keys.parquet")},
        "expected_sid": appcontainer_identity(),
    })
    (staged / "entry.py").write_text(
        f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(ROOT)!r})\n"
        f"from scripts.phase4_confirmatory import worker\nworker(Path({str(staged)!r}), sys.argv[1], sys.argv[2])\n",
        encoding="utf-8",
    )
    return manifest


def checked_worker_inputs(stage):
    job = read_json(stage / "job.json")
    if worker_appcontainer_sid() != job["expected_sid"] or job["plan_sha256"] != PLAN_HASH:
        raise PermissionError("Wrong AppContainer token or plan binding")
    denied = check_file_boundary(job["protected"])
    if denied != {"evaluation_inventory": "access_denied"}:
        raise PermissionError(f"Worker does not have label isolation: {denied}")
    verify_code(job["code_sha256"])
    for path, digest in job["input_sha256"].items():
        assert_sha(stage / path, digest)
    events, queries = (pd.read_parquet(stage / fname) for fname in ("events.parquet", "queries.parquet"))
    train = job["train_count"]
    if (list(events.columns) != EVENTS or list(queries.columns) != QUERY_FIELDS
            or (events.user_id == events.item_id).any() or len(events) - train != job["evaluation_events"]
            or not 0 < train < len(events) or events.timestamp.iloc[train - 1] >= CUTOFF
            or queries.score_time.min() < events.timestamp.iloc[train]
            or (job["scope"] == "development" and events.timestamp.max() >= CUTOFF)
            or (job["scope"] == "confirmatory" and events.timestamp.iloc[train] < CUTOFF)
            or job["scope"] not in ("development", "confirmatory")):
        raise PermissionError("Worker timeline or label-free schema is out of scope")
    return job, events, queries, denied


def worker(stage, model, seed_str):
    started = time.perf_counter()
    seed = None if seed_str == "deterministic" else int(seed_str)
    if (model, seed) not in run_specs():
        raise ValueError("Unknown frozen model/seed combination")
    job, events, queries, denied = checked_worker_inputs(stage)
    train = job["train_count"]
    cuda_allocated = cuda_reserved = 0.0
    sync = {}
    details = {}
    input_seconds = time.perf_counter() - started
    score_start = time.perf_counter()
    if model == "SimpleCount":
        scores = simple_count(events, queries, train)
    elif model == "Pair-History-Only":
        from scripts.round5_pair_stats import fuse, replay_task

        args = {"events": stage / "events.parquet", "queries": stage / "queries.parquet",
                "meta": stage / "job.json", "meta_key": "train_count", "graph": "pair-only"}
        frame, fit = replay_task("mathoverflow-one-time", args)
        scores = fuse(frame, fit, False)[["event_id", "E01_pair_history"]].rename(
            columns={"E01_pair_history": "final_score"})
    else:
        import torch

        torch.set_num_threads(2)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The frozen CUDA/BF16 path is unavailable")
        torch.cuda.set_per_process_memory_fraction(3.5 * GIB / torch.cuda.get_device_properties(0).total_memory)
        sync_start = time.perf_counter()
        torch.cuda.synchronize()
        sync["before_model"] = time.perf_counter() - sync_start
        torch.cuda.reset_peak_memory_stats()
        if model == "TADDY":
            from src.baselines.phase2_replay import replay_baseline

            scores = replay_baseline("TADDY", events, queries, train, "cuda", seed=seed, epochs=1,
                                     scoring_mode="edge_pair", timing=details)
        else:
            from src.models.dual_view import replay

            pool, beta = POOLS[model]
            full, details = replay(events, queries, train, edge_query=True, bipartite=False,
                                   device="cuda", seed=seed, negatives=2, include_shift=False,
                                   pair_encoder="mixed_pair_history", negative_pool=pool, novel_beta=beta)
            scores = (full.loc[~full.event_id.isin(events.event_id.iloc[:train]), ["event_id", "pair"]]
                      .rename(columns={"pair": "final_score"}))
        sync_start = time.perf_counter()
        torch.cuda.synchronize()
        sync["after_model"] = time.perf_counter() - sync_start
        cuda_allocated = torch.cuda.max_memory_allocated() / GIB
        cuda_reserved = torch.cuda.max_memory_reserved() / GIB
        if max(cuda_allocated, cuda_reserved) > 3.5:
            raise RuntimeError("CUDA footprint exceeded the frozen 3.5 GiB cap")
    score_seconds = time.perf_counter() - score_start
    if (not scores.event_id.is_unique or not np.isfinite(scores.final_score).all()
            or set(scores.event_id) != set(events.event_id.iloc[train:]) | set(queries.event_id)):
        raise ValueError("The prediction inventory disagrees with the fixed evaluation chronology")
    path = Path("scores.parquet")
    scores.to_parquet(path, index=False)
    write_json(Path("worker.json"), {
        "model": model, "seed": seed, "scope": job["scope"], "score_rows": len(scores),
        "scores_sha256": sha(path), "input_sha256": job["input_sha256"], "worker_appcontainer_sid": job["expected_sid"],
        "physical_label_access": denied, "device": "cpu" if model in CPU_MODELS else "cuda_bf16",
        "input_seconds": input_seconds, "model_scoring_seconds": score_seconds,
        "worker_seconds": time.perf_counter() - started, "cuda_synchronize_wall_seconds": sync,
        "cuda_allocated_peak_gib": cuda_allocated, "cuda_reserved_peak_gib": cuda_reserved, "details": details,
    })


def launch_case(folder, model, seed):
    key = run_key(model, seed)
    target = folder / "runs" / key
    target.mkdir(parents=True, exist_ok=False)
    write_json(target / "started.json", {"model": model, "seed": seed, "started_at_utc": now(), "retry": False})
    stage_dir = folder / "staged"
    elapsed_start = time.perf_counter()
    watch = MemoryWatch()
    launch = launch_worker(
        ROOT, stage_dir, stage_dir / "entry.py", (model, "deterministic" if seed is None else str(seed)),
        timeout_ms=1800_000, ram_limit_gib=float("inf"), resource_guard=watch.observe,
    )
    launch.update(memory=watch.report(), case_wall_seconds=time.perf_counter() - elapsed_start)
    write_json(target / "profile.json", launch)
    for name in ("worker_stdout.log", "worker_stderr.log", "system_ram.csv"):
        copyfile(Path(launch["logs_dir"]) / name, target / name)
    if launch["stop_reason"] or launch["exit_code"]:
        tail = (target / "worker_stderr.log").read_text(encoding="utf-8", errors="replace")[-1800:]
        raise RuntimeError(f"{key} failed in its only authorized attempt: {launch['stop_reason'] or launch['exit_code']} {tail}")
    work = Path(launch["work_dir"])
    record = read_json(work / "worker.json")
    if record["model"] != model or record["seed"] != seed:
        raise ValueError("Return artifact does not bind to this started case")
    assert_sha(work / "scores.parquet", record["scores_sha256"])
    for name in ("worker.json", "scores.parquet"):
        copyfile(work / name, target / name)
        (target / name).chmod(0o444)


def run_evaluation(folder, *, preview=False):
    for mode in ("main", "check"):
        cmd = [sys.executable, "-m", "scripts.phase4_confirmatory_metrics", str(folder), mode]
        if preview:
            cmd.append("--preview")
        started = time.perf_counter()
        watch = MemoryWatch()
        log = folder / f"{mode}_evaluation.log"
        with log.open("x", encoding="utf-8") as handle, subprocess.Popen(
            cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
        ) as proc:
            reason = None
            while proc.poll() is None:
                import psutil

                reason = watch.observe(proc.pid, psutil.virtual_memory())
                if reason:
                    proc.terminate()
                    proc.wait()
                    break
                time.sleep(.15)
        write_json(folder / f"{mode}_evaluation_profile.json", {
            "elapsed_wall_seconds": time.perf_counter() - started, "memory": watch.report(),
            "returncode": proc.returncode, "resource_stop_reason": reason})
        if proc.returncode or reason:
            raise RuntimeError(log.read_text(encoding="utf-8", errors="replace"))


def preview():
    _, pre = check_approval()
    if OUT.exists():
        raise PermissionError("Development-only launcher must precede official data contact")
    PREVIEW.mkdir()
    base = PRE / "development_input"
    job = read_json(base / "job.json")
    assert_sha(base / "job.json", pre["development_job_sha256"])
    for name, digest in job["input_sha256"].items():
        assert_sha(base / name, digest)
    events = pd.read_parquet(base / "events.parquet")
    if events.timestamp.max() >= CUTOFF:
        raise PermissionError("Only certified pre-cutoff development records can reach preview")
    stage(PREVIEW, events, job["train_count"], {}, "development", code_manifest())
    # Exercise both formal device paths and the independent evaluator on development.
    direct = ("SimpleCount", "e00", "TADDY")
    for model in direct:
        seed = None if model in CPU_MODELS else 42
        launch_case(PREVIEW, model, seed)
    formal = read_json(PREVIEW / "runs/SimpleCount__deterministic/worker.json")
    old = read_json(PRE / "SimpleCount/worker.json")
    if formal["scores_sha256"] != old["scores_sha256"] or formal["input_sha256"] != old["input_sha256"]:
        raise ValueError("Formal deterministic worker disagrees with the previous dry run")
    for model in MODELS:
        if model in direct:
            continue
        seed = None if model in CPU_MODELS else 42
        src = PRE / model
        record = read_json(src / "worker.json")
        if record["input_sha256"] != formal["input_sha256"]:
            raise ValueError("Preview score artifacts disagree with staged development inputs")
        assert_sha(src / "scores.parquet", record["scores_sha256"])
        folder = PREVIEW / "runs" / run_key(model, seed)
        folder.mkdir()
        copyfile(src / "scores.parquet", folder / "scores.parquet")
        write_json(folder / "worker.json", dict(record, model=model, seed=seed))
    run_evaluation(PREVIEW, preview=True)
    write_json(PREVIEW / "receipt.json", {"development_only": True, "verification": read_json(
        PREVIEW / "independent_recomputation.json"), "code_sha256": code_manifest()})
    print("Approved-code development preview completed", flush=True)


def bind(pre, hashes):
    receipt = read_json(PREVIEW / "receipt.json")
    if (not receipt["development_only"] or receipt["verification"]["max_abs_error"] != 0.0
            or receipt["code_sha256"] != hashes):
        raise PermissionError("An exact development preview of the final code is required")
    OUT.mkdir(exist_ok=False)
    binding = {"approved_at_utc": now(), "approval_text": "批准 Phase 4 放行", "stream": "MathOverflow",
               "matcher_sha256": MATCHER_HASH, "configuration_sha256": PLAN_HASH,
               "signoff_card_sha256": pre["signoff_card_sha256"], "prediction_training_retries_allowed": False,
               "phase4_test_released": True, "legacy_test_scope_excluded": ["UCI", "Reddit", "Bitcoin-OTC"],
               "code_sha256_before_contact": hashes, "input_contact_authorized_once": True}
    write_json(OUT / "approval_binding.json", binding)
    copyfile(PLAN, OUT / "approved_phase4_config.json")
    copyfile(PRE / "PHASE4_FINAL_RELEASE_SIGNOFF.md", OUT / "approved_signoff.md")
    copyfile(PREVIEW / "receipt.json", OUT / "development_preview_receipt.json")
    for path in (OUT / "approval_binding.json", OUT / "approved_phase4_config.json", OUT / "approved_signoff.md"):
        path.chmod(0o444)
    state_file = REPO / "research/automation/STATE.json"
    state = read_json(state_file)
    if state["phase4_test_released"]:
        raise PermissionError("State already has a Phase 4 release")
    state["phase4_test_released"] = True
    state["phase4_confirmatory"] = {"status": "one_time_run_bound", "binding_sha256": sha(OUT / "approval_binding.json")}
    write_json(state_file, state)
    return binding


def desktop():
    class FolderID(ctypes.Structure):
        _fields_ = [("data1", ctypes.c_ulong), ("data2", ctypes.c_ushort),
                    ("data3", ctypes.c_ushort), ("data4", ctypes.c_ubyte * 8)]

    guid = FolderID(0xB4BFCC3A, 0xDB2C, 0x424C, (ctypes.c_ubyte * 8)(0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41))
    result = ctypes.c_wchar_p()
    if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(result)):
        raise RuntimeError("Windows Desktop folder lookup failed")
    try:
        return Path(result.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(result)


def export(binding, manifest, began, output_zip):
    verify_code(binding["code_sha256_before_contact"])
    stats = read_json(OUT / "independent_recomputation.json")
    if stats["max_abs_error"] != 0 or stats["scope"] != "confirmatory":
        raise ValueError("Cannot freeze an unverified official result")
    resources = []
    for model, seed in run_specs():
        folder = OUT / "runs" / run_key(model, seed)
        case, profile = (read_json(folder / name) for name in ("worker.json", "profile.json"))
        if profile["stop_reason"] or profile["exit_code"] != 0:
            raise ValueError("A failed case cannot become a complete formal result")
        mem = profile["memory"]
        resources.append({
            "model": model, "seed": seed, "device": case["device"],
            "peak_process_rss_gib": mem["process_peak_rss_gib"], "peak_delta_ram_gib": mem["delta_ram_gib"],
            "minimum_available_ram_gib": mem["minimum_available_ram_gib"],
            "cuda_allocated_peak_gib": case["cuda_allocated_peak_gib"], "cuda_reserved_peak_gib": case["cuda_reserved_peak_gib"],
            "end_to_end_case_seconds": profile["case_wall_seconds"],
            "cuda_synchronize_before_seconds": case["cuda_synchronize_wall_seconds"].get("before_model"),
            "cuda_synchronize_after_seconds": case["cuda_synchronize_wall_seconds"].get("after_model"),
        })
    pd.DataFrame(resources).to_csv(OUT / "model_resource_peaks.csv", index=False)
    (OUT / "README.md").write_text(
        "# MathOverflow Phase 4 private evidence\n\n"
        "One approval and one scoring run per frozen model/seed. No historical Test segment is present. "
        "This archive contains local research evidence, including the de-looped MathOverflow topology and derived "
        "queries. For public reproduction, use the source URL and approved source hashes, without redistributing the edge tables.\n\n"
        "Paper-ready results are in paper_summary.md and paper_summary.csv. Optimization controls and bounds are in approved_phase4_config.json. "
        "event_covariates.parquet preserves the actual strictly pre-block covariates. Each score table is the original single execution.\n\n"
        "Validate against the ledger and use python -m scripts.phase4_confirmatory_metrics <extracted-evidence-folder> check "
        "from the extracted directory (with project dependencies). This re-audits the frozen predictions without retraining.\n",
        encoding="utf-8",
    )
    used = {p.relative_to(OUT).as_posix(): sha(p) for p in OUT.rglob("*") if p.is_file()}
    hashes = binding["code_sha256_before_contact"]
    ledger = {
        "status": "completed_frozen_confirmatory_evaluation", "finished_at_utc": now(), "stream": "MathOverflow",
        "confirmation_cutoff_utc": "2015-07-15T00:00:00Z", "legacy_test_access": False,
        "matcher_sha256": MATCHER_HASH, "configuration_sha256": PLAN_HASH,
        "approval_binding_sha256": used["approval_binding.json"], "source_data": manifest,
        "models_completed": len(resources), "stochastic_runs": 25, "deterministic_runs": 2,
        "elapsed_through_independent_evaluation_seconds": time.perf_counter() - began,
        "runtime": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "recompute": stats, "matching": read_json(OUT / "official_matching.json"),
        "preregistered_estimates": read_json(OUT / "bootstrap_estimates.json"),
        "code_sha256": hashes, "artifact_sha256": used, "no_post_contact_model_changes_or_retries": True,
    }
    path = OUT / LEDGER
    write_json(path, ledger)
    path.chmod(0o444)
    candidate = output_zip.with_suffix(".zip.partial")
    members = {"evidence/" + name: (OUT / name, digest) for name, digest in used.items()}
    members["evidence/" + LEDGER] = (path, sha(path))
    members.update({key: (ROOT / key, digest) for key, digest in hashes.items()})
    requirements = ROOT / "requirements.txt"
    if requirements.is_file():
        members["requirements.txt"] = requirements, sha(requirements)
    with zipfile.ZipFile(candidate, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for name, (source, digest) in sorted(members.items()):
            assert_sha(source, digest)
            archive.write(source, arcname=name)
        archive.writestr("SHA256SUMS.json", json.dumps({n: item[1] for n, item in members.items()}, indent=2))
    from hashlib import file_digest

    with zipfile.ZipFile(candidate) as archive:
        if set(archive.namelist()) != set(members) | {"SHA256SUMS.json"}:
            raise ValueError("Evidence ZIP inventory mismatched")
        for name, (_, digest) in members.items():
            with archive.open(name) as member:
                if file_digest(member, "sha256").hexdigest() != digest:
                    raise ValueError(f"Evidence ZIP member mismatch: {name}")
    candidate.rename(output_zip)
    output_zip.chmod(0o444)
    if output_zip.stat().st_mode & 0o222:
        raise PermissionError("Evidence package could not be marked read-only")
    result = {"path": str(output_zip), "sha256": sha(output_zip), "bytes": output_zip.stat().st_size,
              "members": len(members) + 1, "ledger_sha256": sha(path),
              "member_hashes_verified": True, "windows_readonly": not (output_zip.stat().st_mode & 0o222)}
    write_json(OUT / "archive_receipt.json", result)
    return result


def official():
    plan, pre = check_approval()
    path = desktop() / ZIP
    if OUT.exists() or path.exists() or path.with_suffix(".zip.partial").exists():
        raise FileExistsError("A formal start or export already exists; the experiment cannot be repeated")
    hashes = code_manifest()
    began = time.perf_counter()
    binding = bind(pre, hashes)
    print("HOLDOUT LATCH CREATED. Reading only the approved MathOverflow source.", flush=True)
    events, train, provenance = acquire(plan)
    manifest = stage(OUT, events, train, provenance, "confirmatory", hashes)
    del events
    print(json.dumps({"train": train, "evaluation": manifest["evaluation_events"]}), flush=True)
    errors = {}
    specs = run_specs()
    for completed, (model, seed) in enumerate(specs, 1):
        verify_code(hashes)
        key = run_key(model, seed)
        print(f"[{completed}/{len(specs)}] {key}", flush=True)
        try:
            launch_case(OUT, model, seed)
        except (RuntimeError, ValueError, PermissionError, OSError) as error:
            errors[key] = str(error)
            write_json(OUT / "terminal_run_failures.json", errors)
            print(f"FAILED (no retry): {key}: {error}", flush=True)
    if errors:
        raise RuntimeError("One or more authorized attempts failed. Results retained without a repeat.")
    print("All 27 score tables frozen. Running official and independent evaluators.", flush=True)
    run_evaluation(OUT)
    result = export(binding, manifest, began, path)
    state = REPO / "research/automation/STATE.json"
    status = read_json(state)
    status["phase4_confirmatory"].update({"status": "completed_frozen", "ledger_sha256": result["ledger_sha256"],
                                          "archive_sha256": result["sha256"]})
    write_json(state, status)
    print(json.dumps(result, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("preview", "official"))
    args = cli.parse_args()
    (preview if args.mode == "preview" else official)()


if __name__ == "__main__":
    main()

