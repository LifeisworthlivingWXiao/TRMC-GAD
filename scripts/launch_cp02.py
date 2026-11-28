"""Start the verified AppContainer worker for one CP-02 Gate A phase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from scripts.windows_appcontainer import appcontainer_identity, launch_worker


def run(root: Path, *, synthetic: bool):
    project = Path.cwd().resolve()
    root = root.resolve()
    phase = root / ("synthetic" if synthetic else "real")
    stage = phase / "worker_input"
    control = root / "synthetic_label_access_control.txt"
    if not control.is_file():
        control.write_text("protected synthetic label canary\n", encoding="utf-8")
    old_labels = project / "outputs/mvp_v1/gate_a_preflight/wikipedia/wikipedia_labels.parquet"
    protected = {
        "known_label_canary": control,
        "real_wikipedia_raw": project / "data/wikipedia/wikipedia.csv",
        "real_mooc_archive": project / "data/mooc_candidate/act-mooc.tar.gz",
    }
    if old_labels.is_file():
        protected["existing_real_wikipedia_labels"] = old_labels
    if synthetic:
        for name in ("wikipedia", "mooc"):
            protected[name + "_synthetic_labels"] = phase / "preparation" / f"{name}_synth_labels.parquet"
    if synthetic and (phase / "isolated_runs").exists():
        raise FileExistsError("Existing isolated runs must be audited or archived before rerunning")
    if not all(path.is_file() for path in protected.values()):
        raise FileNotFoundError("A protected-file probe target is missing")

    job = {
        "task": "synthetic_smoke" if synthetic else "real_preflight",
        "expected_sid": appcontainer_identity(),
        "protected_paths": {name: str(path) for name, path in protected.items()},
    }
    stage.joinpath("job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    entry = stage / "entry.py"
    entry.write_text(f"import sys\nsys.path.insert(0, {str(project)!r})\nfrom scripts.cp02_worker import main\nmain()\n",
                     encoding="utf-8")
    launch = launch_worker(project, stage, entry, ["--stage", stage], timeout_ms=480_000)
    scratch = Path(launch["work_dir"])
    for name in ("worker_stdout.log", "worker_stderr.log", "system_ram.csv", "isolation.json", "env_probe.json", "preflight_summary.json"):
        if (scratch / name).is_file():
            shutil.copy2(scratch / name, phase / name)
    (phase / "launch.json").write_text(json.dumps(launch, indent=2), encoding="utf-8")
    if launch["exit_code"] or launch["stop_reason"]:
        raise RuntimeError(f"Isolated worker failed with exit code {launch['exit_code']}. See logs in {phase}.")
    if synthetic:
        temporary = phase / "isolated_runs.copying"
        shutil.copytree(scratch / "runs", temporary)
        temporary.rename(phase / "isolated_runs")
    print(f"Finished {job['task']} under AppContainer. Evidence in {phase}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    run(args.out, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
