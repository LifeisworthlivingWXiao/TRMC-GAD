"""Round 5 · E02-E05: single-switch ablations of the frozen v2.2 pair model.

Protocol identity with the frozen Round 4 pure-pair run:
  * the staged events and query artefacts are copied verbatim from
    round4/causal_validation/seed42/input (no regeneration, so the cohort is
    bit-identical to the frozen one),
  * the same isolation launcher, the same training budget and the same
    validation blocks are used,
  * only the named mechanism is switched off.

Validation-only. Test data is never read.

E02 negative_pool=uniform        (drop the activity-matched pool)
E03 negative_pool=matched        (drop the uniform pool)
E04 use_direct_prefix=False      (remove the direct prefix-statistics residual)
E05 conditioned_attention=False  (replace endpoint-conditioned pooling by a mean)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_cp02 import sha256  # noqa: E402
from scripts.phase2a_source import PROJECT, load_json, stage_entry  # noqa: E402
from scripts.run_residual_rounds import memory_guard  # noqa: E402
from scripts.round5_gate import run_isolated, verify_pin  # noqa: E402
from scripts.windows_appcontainer import appcontainer_identity, launch_worker  # noqa: E402
from src.utils.atomic_state import write_json  # noqa: E402

BRANCH = Path(__file__).resolve().parents[1]
REF = BRANCH / "outputs/mvp_v2.2/residual_rounds/round4/causal_validation"
SEED_INPUT = REF / "seed42/input"
OUT = BRANCH / "outputs/mvp_v2.2/round5"

COHORTS = {
    "uniform": "uci_message_injected_uniform_labels.parquet",
    "source_matched": "uci_message_injected_source_matched_labels.parquet",
    "dual_matched": "uci_message_injected_dual_matched_paired_labels.parquet",
    "dual_matched_novel": "uci_message_injected_dual_matched_novel_paired_labels.parquet",
}

VARIANTS = {
    "e00_control": {},
    "e02_uniform_only": {"negative_pool": "uniform"},
    "e03_matched_only": {"negative_pool": "matched"},
    "e04_no_direct_prefix": {"use_direct_prefix": False},
    "e04b_no_all_explicit": {"use_direct_prefix": False, "mask_explicit_history": True},
    "e05_no_conditioned_attention": {"conditioned_attention": False},
    "r1_novel_stratified": {"novel_beta": 8.0},
    "r1b_novel_stratified_beta3": {"novel_beta": 3.0},
    "r2_familiarity_dropout": {"novel_beta": 8.0, "familiarity_dropout": 0.25},
    "r2_only_dropout": {"familiarity_dropout": 0.5},
    "r2_no_conditioned_eval": {"novel_beta": 1.0, "familiarity_dropout": 0.5,
                               "score_conditioned": False},
}

RETIRED = frozenset({"r2_familiarity_dropout", "r2_only_dropout", "r2_no_conditioned_eval"})

DEFAULTS = {"pair_encoder": "mixed_pair_history", "negative_pool": "mixed",
            "use_direct_prefix": True, "conditioned_attention": True,
            "mask_explicit_history": False, "novel_beta": 0.0,
            "familiarity_dropout": 0.0, "score_conditioned": None}


def stage(folder: Path) -> dict:
    """Copy the frozen Round 4 staged inputs and write the ablation job."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "input"
    target.mkdir(exist_ok=True)
    frozen_job = load_json(SEED_INPUT / "job.json")
    for name in ("events.parquet", "queries.parquet"):
        source = SEED_INPUT / name
        digest = frozen_job["inputs"][name]
        if sha256(source) != digest:
            raise ValueError(f"Frozen staged input changed: {name}")
        destination = target / name
        if not destination.is_file() or sha256(destination) != digest:
            shutil.copyfile(source, destination)
    return {"round": 5, "seed": 42, "negatives": load_json(BRANCH / "configs/residual_rounds.json")["negative_candidates"],
            "train_count": frozen_job["train_count"], "sid": appcontainer_identity(),
            "protected": frozen_job["protected"],
            "inputs": {name: sha256(target / name) for name in ("events.parquet", "queries.parquet")}}


def run(name: str, config: dict, seed: int, folder: Path) -> dict:
    if name in RETIRED:
        raise ValueError("F5-07 familiarity dropout is retired; use archived evidence")
    if folder.exists():
        raise FileExistsError(f"Preserve existing Round 5 evidence: {folder}")
    job = stage(folder)
    job["seed"] = seed
    job.update(DEFAULTS)
    job.update(VARIANTS[name])
    write_json(folder / "input/job.json", job)
    stage_entry(folder / "input", "scripts.run_residual_rounds", "worker")
    for name in ("events.parquet", "queries.parquet"):
        verify_pin(folder / "input" / name,
                   "outputs/mvp_v2.2/residual_rounds/round4/causal_validation/seed42/input/" + name)
    started = time.time()
    result = run_isolated(folder / "input", folder / "input/entry.py", timeout_ms=300_000)
    work = result["work"]
    launch = result["launch"]
    receipt = result["receipt"]
    for path, digest in receipt["files_sha256"].items():
        if sha256(work / path) != digest:
            raise ValueError(f"Transport fingerprint mismatch: {path}")
        shutil.copyfile(work / path, folder / path)
    shutil.copyfile(work / "isolation.json", folder / "isolation.json")
    if load_json(folder / "isolation.json") != {"raw_uci": "access_denied"}:
        raise ValueError("Expected an isolated UCI worker")
    receipt["peak_ram_gib"] = launch["peak_sampled_system_ram_gib"]
    receipt["memory"] = launch["memory"]
    write_json(folder / "worker_receipt.json", receipt)
    return {"receipt": receipt, "seconds": round(time.time() - started, 1)}


def grade(labels: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Frozen Round 4 pure-pair protocol: every cohort row keeps its raw pair score."""
    joined = labels.merge(scores[["event_id", "pair", "a_pair"]], on="event_id",
                          validate="one_to_one", how="left")
    if joined["pair"].isna().any():
        raise ValueError("Missing pair score for cohort rows")
    y = joined.target.to_numpy(dtype=int)
    value = joined["pair"].to_numpy(dtype=float)
    return {"auroc": float(roc_auc_score(y, value)), "ap": float(average_precision_score(y, value)),
            "rows": int(len(y)), "positives": int(y.sum()), "coverage": float(joined.a_pair.mean())}


def evaluate_variant(name: str, seed: int, folder: Path) -> dict:
    job = load_json(folder / "input/job.json")
    receipt = load_json(folder / "worker_receipt.json")
    scores = pd.read_parquet(folder / "pair.parquet")
    if len(scores) != 52190:
        raise ValueError(f"Unexpected score row count: {len(scores)}")
    metrics = {cohort: grade(pd.read_parquet(REF / "aligned" / label), scores)
               for cohort, label in COHORTS.items()}
    record = {"variant": name, "seed": seed,
              "switches": {k: job[k] for k in DEFAULTS},
              "metrics": metrics,
              "pair_train_loss": receipt.get("pair_train_loss"),
              "pair_active_train_rows": receipt.get("pair_active_train_rows"),
              "pair_negative_counts": receipt.get("pair_negative_counts"),
              "peak_vram_allocated_gib": receipt.get("allocated_gib"),
              "peak_vram_reserved_gib": receipt.get("reserved_gib"),
              "peak_ram_gib": receipt.get("peak_ram_gib"),
              "staged_queries_sha256": job["inputs"]["queries.parquet"],
              "validation_only": True, "test_access": False}
    write_json(folder / f"{name}_metrics.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", default=[name for name in VARIANTS if name not in RETIRED])
    parser.add_argument("--seeds", nargs="*", type=int, default=[42])
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only and set(args.variants) & RETIRED:
        parser.error("F5-07 familiarity dropout is retired; use the archived evidence")
    config = load_json(BRANCH / "configs/residual_rounds.json")
    rows = []
    for name in args.variants:
        for seed in args.seeds:
            folder = OUT / name / f"seed{seed}"
            tag = f"{name}/seed{seed}"
            print(f"[round5] {tag}", flush=True)
            if not args.score_only and folder.exists():
                raise FileExistsError(f"Preserve existing Round 5 evidence: {folder}")
            try:
                if not args.score_only:
                    info = run(name, config, seed, folder)
                    print(f"[round5] {tag} worker finished in {info['seconds']}s", flush=True)
                record = evaluate_variant(name, seed, folder)
            except Exception:
                traceback.print_exc()
                write_json(folder / "failure.json", {"variant": name, "seed": seed,
                                                     "error": traceback.format_exc()[-3000:]})
                continue
            for cohort, value in record["metrics"].items():
                rows.append({"variant": name, "seed": seed, "cohort": cohort, **value,
                             "loss": record["pair_train_loss"], "ram": record["peak_ram_gib"]})
            print("[round5] " + tag + ": "
                  + ", ".join(f"{k}={v['auroc']:.4f}" for k, v in record["metrics"].items()), flush=True)
    if rows:
        table = pd.DataFrame(rows)
        path = OUT / "ablations_val.csv"
        previous = pd.read_csv(path) if path.is_file() else table.iloc[:0]
        keys = ["variant", "seed", "cohort"]
        if len(previous):
            if not set(keys) <= set(previous.columns):
                previous = previous.iloc[:0]
            else:
                previous = previous[~previous.set_index(keys).index.isin(table.set_index(keys).index)]
        merged = pd.concat([previous, table], ignore_index=True)
        merged.to_csv(path, index=False)
        auroc = merged.pivot_table(index=["variant", "cohort"], columns="seed", values="auroc").round(4)
        print(auroc.to_string())


if __name__ == "__main__":
    main()
