"""Freeze synthetic scores, then independently recompute them in a separate invocation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.cp02_worker import DATASETS, MODES

SCORE_FILES = ("scores.parquet", "norm_stats.json", "config_sha256.txt")
CHECKPOINTS = ("best.pt", "last.pt")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _frozen_files(path: Path, mode: str) -> dict:
    names = SCORE_FILES if mode == "M0" else SCORE_FILES + CHECKPOINTS
    return {name: sha256(path / name) for name in names}


def freeze_run(path: Path, mode: str, completion: dict | None = None) -> dict:
    status = completion if completion is not None else json.loads((path / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED":
        raise ValueError(f"Cannot freeze incomplete run {path.name}")
    return _frozen_files(path, mode)


def verify_frozen_run(path: Path, mode: str, frozen: dict) -> None:
    if _frozen_files(path, mode) != frozen:
        raise ValueError(f"Frozen scores, configuration, or checkpoint changed for {path.name}")


def _runs(phase: Path):
    import yaml
    config = yaml.safe_load((phase / "worker_input/config.yaml").read_text(encoding="utf-8"))
    seed = int(config["seed"])
    for dataset in DATASETS:
        for mode in MODES:
            yield dataset, mode, phase / "isolated_runs" / f"{dataset}_{mode}_seed{seed}"


def freeze_matrix(phase: Path) -> None:
    launch = json.loads((phase / "launch.json").read_text(encoding="utf-8"))
    isolation = json.loads((phase / "isolation.json").read_text(encoding="utf-8"))
    denied = isolation["protected_file_open"]
    if (
        launch["exit_code"] or launch["stop_reason"]
        or launch["expected_appcontainer_sid"] != isolation["worker_token_sid"]
        or not denied or set(denied.values()) != {"access_denied"}
        or isolation["prepared_inputs_read"] != list(DATASETS)
    ):
        raise ValueError("Cannot freeze outputs without a successful isolated worker")
    files = {run.name: freeze_run(run, mode) for _, mode, run in _runs(phase)}
    payload = {"kind": "synthetic_gate_a", "runs": files}
    with (phase / "score_freeze.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def evaluate_matrix(phase: Path) -> None:
    frozen = json.loads((phase / "score_freeze.json").read_text(encoding="utf-8"))
    if frozen["kind"] != "synthetic_gate_a":
        raise PermissionError("Real label evaluation is outside this authorization")
    runs = list(_runs(phase))
    if set(frozen["runs"]) != {run.name for _, _, run in runs}:
        raise ValueError("Frozen matrix does not match the synthetic matrix")
    for _, mode, run in runs:
        verify_frozen_run(run, mode, frozen["runs"][run.name])

    import yaml
    from scripts.audit_mvp import audit_single_run
    config = yaml.safe_load((phase / "worker_input/config.yaml").read_text(encoding="utf-8"))
    block_col = "score_time" if config["data"].get("causal_block_rows") else "timestamp"
    summary = {}
    for dataset, mode, run in runs:
        labels = phase / "preparation" / f"{dataset}_synth_labels.parquet"
        audit = audit_single_run(run, labels, mode, recompute_atol=1e-6, block_col=block_col)["audit"]
        summary[run.name] = audit
        print(f"{run.name}: passed={audit['passed']}, final score error={audit['max_final_score_recompute_abs_diff']}")
    (phase / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not all(audit["passed"] for audit in summary.values()):
        raise ValueError("One or more independent synthetic score audits failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    args = parser.parse_args()
    phase = args.out / "synthetic"
    (freeze_matrix if args.phase == "freeze" else evaluate_matrix)(phase)


if __name__ == "__main__":
    main()
