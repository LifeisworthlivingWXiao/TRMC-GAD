"""Round 5 E06: Q75 vs. equal weights under paired-edge scoring.

Runs M4 on the frozen source-task validation windows twice per task — with the
frozen Q75 reliability weighting and with uniform weights over valid history —
and grades both on the same val labels. Validation-only, Test untouched.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_cp02 import sha256  # noqa: E402
from scripts.phase2a_source import load_json, stage_entry  # noqa: E402
from scripts.round5_gate import run_isolated, verify_pin  # noqa: E402
from scripts.windows_appcontainer import appcontainer_identity  # noqa: E402
from src.utils.atomic_state import write_json  # noqa: E402

BRANCH = Path(__file__).resolve().parents[1]
REF = BRANCH / "outputs/mvp_v2.2/residual_rounds/round4/causal_validation"
OUT = BRANCH / "outputs/mvp_v2.2/round5"
STREAMED = OUT / "e06_streamed"

TASKS = {
    "reddit_state_change": {"labels": "reddit_state_change_val_labels.parquet",
                            "epochs": 1, "timeout": 1_800_000},
    "bitcoin_otc_real": {"labels": "bitcoin_otc_real_val_labels.parquet",
                         "epochs": 1, "timeout": 900_000},
}
VARIANTS = {"e06_weighted": True, "e06_equal_weight": False}
SUFFIX = {"e06_weighted": "weighted", "e06_equal_weight": "equal"}


def PINS_KEYS() -> set[str]:
    """Repository-relative keys actually recorded in the Round 4 freeze pin map."""
    from scripts.round5_gate import PINS
    return {Path(key).as_posix() for key in load_json(PINS)["inputs"]}


def stage_inputs(task: str, folder: Path, seed: int) -> dict:
    source = REF / "source_inputs" / task
    receipt = load_json(source / "receipt.json")
    stage = folder / "input"
    stage.mkdir(parents=True, exist_ok=True)
    names = ["events.parquet", "queries.parquet"]
    attrs = (source / "features.npy").is_file()
    if attrs:
        names.append("features.npy")
    for name in names:
        digest = receipt["inputs"].get(name) if name == "features.npy" else receipt["inputs"][name]
        if digest is None:
            raise ValueError(f"Frozen attribute fingerprint missing: {task}/{name}")
        if sha256(source / name) != digest:
            raise ValueError(f"Frozen source input changed: {task}/{name}")
        if Path(f"outputs/mvp_v2.2/residual_rounds/round4/causal_validation/source_inputs/{task}/{name}").as_posix() in PINS_KEYS():
            verify_pin(source / name, f"outputs/mvp_v2.2/residual_rounds/round4/causal_validation/source_inputs/{task}/{name}")
        destination = stage / name
        if not destination.is_file() or sha256(destination) != digest:
            shutil.copyfile(source / name, destination)
    protected = dict(receipt["protected"])
    return {"seed": seed, "epochs": TASKS[task]["epochs"], "train_count": receipt["train_count"],
            "sid": appcontainer_identity(), "protected": protected, "attributes": attrs,
            "bipartite": task == "reddit_state_change",
            "inputs": {name: sha256(stage / name) for name in names}}


def run(task: str, variant: str, weights: bool, seed: int) -> dict:
    folder = STREAMED / task / SUFFIX[variant] / f"seed{seed}"
    published = folder / "worker_receipt.json"
    if published.is_file():
        receipt = load_json(published)
        for name, digest in receipt["files_sha256"].items():
            if sha256(folder / name) != digest:
                raise ValueError(f"Published fingerprint mismatch: {name}")
        return {"folder": folder, "receipt": receipt}
    if (folder / "input/launch.json").is_file():
        archive = folder.with_name(f"{folder.name}_attempt_{time.time_ns()}")
        folder.rename(archive)
    job = stage_inputs(task, folder, seed)
    job["reliability_weights"] = weights
    write_json(folder / "input/job.json", job)
    stage_entry(folder / "input", "scripts.round5_edge_worker", "worker")
    started = time.time()
    result = run_isolated(folder / "input", folder / "input/entry.py",
                          timeout_ms=TASKS[task]["timeout"], cuda_budget_gib=3.5)
    work, launch, receipt = result["work"], result["launch"], result["receipt"]
    for name, digest in receipt["files_sha256"].items():
        if sha256(work / name) != digest:
            raise ValueError(f"Transport fingerprint mismatch: {name}")
        shutil.copyfile(work / name, folder / name)
    shutil.copyfile(work / "isolation.json", folder / "isolation.json")
    receipt.update(memory=launch["memory"], seconds=round(time.time() - started, 1),
                   peak_ram_gib=launch["peak_sampled_system_ram_gib"])
    write_json(folder / "worker_receipt.json", receipt)
    return {"folder": folder, "receipt": receipt}


def grade(task: str, folder: Path) -> dict:
    labels = pd.read_parquet(REF / "aligned" / TASKS[task]["labels"])
    scores = pd.read_parquet(folder / "edge.parquet")
    joined = labels.merge(scores, on="event_id", validate="one_to_one", how="left")
    if joined.final_score.isna().any():
        raise ValueError("Missing edge score for validation rows")
    y, value = joined.target.to_numpy(dtype=int), joined.final_score.to_numpy(dtype=float)
    return {"auroc": float(roc_auc_score(y, value)), "ap": float(average_precision_score(y, value)),
            "rows": int(len(y)), "positives": int(y.sum())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=[42])
    args = parser.parse_args()
    rows = []
    for task in args.tasks:
        for variant in args.variants:
            for seed in args.seeds:
                weights = VARIANTS[variant]
                print(f"[e06] {task} {variant} seed{seed}", flush=True)
                try:
                    info = run(task, variant, weights, seed)
                    metrics = grade(task, info["folder"])
                except Exception:
                    traceback.print_exc()
                    print(f"[e06] {task} {variant} seed{seed} FAILED", flush=True)
                    raise
                record = {"task": task, "variant": variant, "reliability_weights": weights,
                          "scoring_mode": info["receipt"]["scoring_mode"],
                          "attribute_protocol": info["receipt"]["attribute_protocol"],
                          "seed": seed, "metrics": metrics, "seconds": info["receipt"]["seconds"],
                          "memory": info["receipt"]["memory"], "validation_only": True,
                          "test_access": False}
                write_json(info["folder"] / "e06_metrics.json", record)
                rows.append({"task": task, "variant": variant, "seed": seed, **metrics,
                             "seconds": record["seconds"]})
                print(f"[e06] {task} {variant} seed{seed}: AUROC={metrics['auroc']:.4f} "
                      f"AP={metrics['ap']:.4f} ({record['seconds']}s)", flush=True)
    if rows:
        path = STREAMED / "e06_val.csv"
        frame = pd.DataFrame(rows)
        previous = pd.read_csv(path) if path.is_file() else frame.iloc[:0]
        keys = ["task", "variant", "seed"]
        if len(previous):
            if not set(keys) <= set(previous.columns):
                previous = previous.iloc[:0]
            else:
                previous = previous[~previous.set_index(keys).index.isin(frame.set_index(keys).index)]
        pd.concat([previous, frame], ignore_index=True).to_csv(path, index=False)


if __name__ == "__main__":
    main()
