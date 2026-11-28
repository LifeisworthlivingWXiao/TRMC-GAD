"""Gate A worker. Only consumes published label-free events inside AppContainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from scripts.windows_appcontainer import worker_appcontainer_sid
from src.data.prepared_events import SPLITS, read_prepared_bundle

MODES = ("M0", "M1", "M2", "M3", "M4")
DATASETS = ("wikipedia", "mooc")


def check_file_boundary(files):
    """Try opening protected files by absolute path. Never read any bytes."""
    result = {}
    for name, path in files.items():
        try:
            with Path(path).open("rb"):
                result[name] = "unexpected_read_handle"
        except PermissionError:
            result[name] = "access_denied"
        except OSError as error:
            result[name] = f"{type(error).__name__}: {error.errno}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    stage = args.stage
    control = json.loads((stage / "job.json").read_text(encoding="utf-8"))
    sid = worker_appcontainer_sid()
    if not sid or sid != control["expected_sid"]:
        raise PermissionError("CP-02 worker requires the registered AppContainer token")
    denial = check_file_boundary(control["protected_paths"])
    evidence = {"worker_token_sid": sid, "protected_file_open": denial, "prepared_inputs_read": []}
    evidence_path = Path("isolation.json")
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    if not denial or any(v != "access_denied" for v in denial.values()):
        raise PermissionError("Protected file-open challenge did not pass")

    config = yaml.safe_load((stage / "config.yaml").read_text(encoding="utf-8"))
    if tuple(config["data"]["datasets"]) != DATASETS:
        raise ValueError("Unexpected working datasets")
    synthetic = control["task"] == "synthetic_smoke"
    if control["task"] not in ("synthetic_smoke", "real_preflight"):
        raise ValueError("Only Gate A jobs are permitted")

    from src.utils.env_probe import probe_environment
    env = probe_environment(check_path=str(stage),
                            vram_target_gib=config["hardware"]["vram_target_gib"],
                            ram_target_gib=config["hardware"]["ram_target_gib"])
    Path("env_probe.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    if not env["gate_a_env_ready"]:
        raise RuntimeError(f"CUDA or resource gate blocked: {env['blockers']}")
    if synthetic:
        from scripts.run_mvp import run_single_experiment
        config["train"]["max_epochs"] = min(2, int(config["train"]["max_epochs"]))
        config["train"]["val_score_repeats"] = 2
        config["train"]["test_score_repeats"] = 2
    else:
        from scripts.preflight_real_data import run_vram_batch_sweep
        manifests = json.loads((stage / "datasets.json").read_text(encoding="utf-8"))
        results = {}

    for dataset in DATASETS:
        bundle = read_prepared_bundle(stage / f"{dataset}.npz", synthetic=synthetic)
        evidence["prepared_inputs_read"].append(dataset)
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(f"Isolated {control['task']}: {dataset}", flush=True)
        if synthetic:
            for mode in MODES:
                run_dir = Path("runs") / f"{dataset}_{mode}_seed{config['seed']}"
                print(f"Running {run_dir.name}", flush=True)
                run_single_experiment(bundle, mode, config, run_dir)
        else:
            coverage = {}
            for split in SPLITS:
                blocks = bundle.iter_blocks(split)
                hits = sum(int(block.valid_history_mask.sum()) for block in blocks)
                total = sum(len(block.event_ids) for block in blocks)
                coverage[split] = {"eligible_history_rows": hits, "rows": total, "rate": hits / total}
                if abs(coverage[split]["rate"] - manifests[dataset]["valid_history_n_ge_2_coverage"][split]) > 5.1e-7:
                    raise ValueError("Prepared history mask does not reproduce the manifest")
            results[dataset] = {
                "status": "CHECKED",
                "manifest": manifests[dataset],
                "history_coverage": coverage,
                "label_evaluability": {"status": "SEALED_NO_REAL_LABEL_ACCESS"},
                "vram_sweep": run_vram_batch_sweep(bundle, config),
            }
        del bundle

    if not synthetic:
        payload = {"env_probe": env, "datasets": results, "worker_token_sid": sid}
        Path("preflight_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
