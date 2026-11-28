"""Run the isolated v2.0 train/validation matrix only."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import pandas as pd

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_source import (
    PROJECT, SOURCE_TASKS, V1_BASE, V1_PROJECT, V2_ROOT, launch, load_json, run_source, stage_entry,
)
from scripts.phase2a_uci import MATCHED, UNIFORM, load_queries, uci_inputs
from scripts.phase2a_dual_matched import CSV as DUAL
from scripts.windows_appcontainer import appcontainer_identity
from src.utils.atomic_state import write_json

UCI = "uci_message_injected"
SEED = 42
INTERVENTIONS = (("M3", False, "M3"), ("M4", False, "M4_unscaled"), ("M4", True, "M4_q75"))
INPUT_FILES = {"uniform": UNIFORM, "source_matched": MATCHED, "dual_matched": DUAL}


def uci_val_inputs():
    events, split = uci_inputs()
    n = split["train_count"]
    prefix = events.iloc[:n + split["val_count"]].copy()
    if prefix.timestamp.iloc[-1] != split["val_ts_range"][1]:
        raise ValueError("Prefix diverges from frozen validation bounds")
    tables = {name: load_queries(path) for name, path in INPUT_FILES.items()}
    for name, table in tables.items():
        if (table.timestamp.min() < split["val_ts_range"][0]
                or table.timestamp.max() > split["val_ts_range"][1]):
            raise ValueError(f"Unexpected non-validation timestamp in {name}")
    return prefix, n, tables


def publish(source, dest, receipt):
    if sha256(source / "scores.parquet") != receipt["scores_sha256"]:
        raise ValueError("Isolated score fingerprint mismatch")
    for name, digest in receipt.get("files_sha256", {}).items():
        if sha256(source / name) != digest:
            raise ValueError(f"Isolated checkpoint digest mismatch: {name}")
    if not dest.exists():
        temp = dest.with_name("." + dest.name + ".publishing")
        shutil.copytree(source, temp, dirs_exist_ok=True)
        temp.rename(dest)
    elif sha256(dest / "scores.parquet") != receipt["scores_sha256"]:
        raise ValueError("Previously published score changed")


def run_edge(name, mode, scaled, epochs, data, *, structural=False):
    prefix, n, queries = data
    target = V2_ROOT / "runs" / UCI / f"{name}_e{epochs}"
    dest = target / "run"
    if (dest / "completion.json").exists() and (target / "launch.json").exists():
        publish(dest, dest, load_json(dest / "completion.json"))
        return
    stage = target / "input"
    stage.mkdir(exist_ok=True, parents=True)
    prefix.to_parquet(stage / "events.parquet", index=False)
    table = pd.concat([q.drop(columns=["anchor_event_id","destination_count_bin","destination_gap_bin"],
                             errors="ignore").assign(variant=label) for label,q in queries.items()], ignore_index=True)
    if not table.event_id.is_unique:
        raise ValueError("Validation query IDs collide across cohorts")
    table.to_parquet(stage / "queries.parquet", index=False)
    job = {
        "validation_only": True, "seed": SEED, "epochs": epochs, "modes": [mode],
        "sid": appcontainer_identity(), "train_count": n,
        "protected": {"raw_uci": str(V1_PROJECT / "data/uci_message/CollegeMsg.txt.gz")},
        "protocol": {"neighbors": 8, "reliability_q75": scaled, "structural": structural},
    }
    write_json(stage / "job.json", job)
    stage_entry(stage, "scripts.phase2a_edge", "worker")
    print(f"Starting {UCI} {name} epochs={epochs}", flush=True)
    result, work = launch(stage, target, timeout_ms=900_000)
    receipt = load_json(work / "runs" / mode / "completion.json")
    publish(work / "runs" / mode, dest, receipt)
    write_json(target / "launch.json", result)
    print(f"Finished {name}_e{epochs}: {receipt['epoch_diagnostics']}", flush=True)


def run_source_tasks():
    for task in ("reddit_state_change", "bitcoin_otc_real"):
        target = V2_ROOT / "runs" / task / "M4_q75_e1"
        if (target / "M4" / "completion.json").exists() and (target / "launch.json").exists():
            publish(target / "M4", target / "M4", load_json(target / "M4/completion.json"))
            continue
        print(f"Starting {task} M4 Q75 epochs=1", flush=True)
        run_source(task, ["M4"], target_override=target, calibration=True)
        found = load_json(target / "M4/reliability_stats.json")
        print(f"Finished {task} r_ref={found['r_ref']:.6f}, train valid={found['reference_observations']}", flush=True)


def run_edges():
    data = uci_val_inputs()
    for epochs in (1, 3):
        run_edge("Structural_Q75", "M4", True, epochs, data, structural=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("uci","sources","all"),default="all",nargs="?")
    task = parser.parse_args().section
    if task in ("all","uci"):
        run_edges()
    if task in ("all","sources"):
        run_source_tasks()


if __name__ == "__main__":
    main()
