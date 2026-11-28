"""Export and verify the val-only Round 5B code/evidence archive."""
from hashlib import file_digest, sha256
from pathlib import Path
import argparse
import json
import re
import zipfile

BRANCH = Path(__file__).resolve().parents[1]
PROJECT = BRANCH.parents[1]
ROUND = BRANCH / "outputs/mvp_v2.2/round5"
R4 = ROUND.parent / "residual_rounds/round4/causal_validation"
REPORT = ROUND / "checkpoint_b"
RESEARCH = PROJECT / "research"
CODE_DIRECTORIES = ("src", "scripts", "configs", "tests", "docs", "fixtures")
CODE_EXTENSIONS = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".ini",
                   ".ps1", ".sh", ".csv", ".tsv", ".sha256"}
JOB_FILES = {"pair.parquet", "edge.parquet", "job.json", "worker_receipt.json",
             "isolation.json", "launch.json", "failure.json", "e06_metrics.json"}
TEXT_EXTENSIONS = {".md", ".txt", ".log", ".py", ".json", ".yaml", ".yml", ".csv", ".tsv",
                   ".ps1", ".sh", ".toml", ".ini"}
SECURITY = re.compile(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
                      rb"\bgh[pousr]_[A-Za-z0-9]{34,255}\b|"
                      rb"\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{35}\b|"
                      rb"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")
ALIGNED = R4 / "aligned"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def gather():
    paths = {}

    def add(path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a local regular file: {path}")
        key = path.relative_to(PROJECT).as_posix()
        path.resolve().relative_to(PROJECT)
        if set(Path(key).parts) & {".git", ".env", "__pycache__", ".venv_trmc"}:
            raise ValueError(f"Unexpected restricted member: {key}")
        if re.search(r"(?:creden[t]ials|secrets|\.env|tokens?|test_labels|test_evaluation_started)", path.stem, re.I):
            raise ValueError(f"Unexpected restricted filename: {key}")
        paths[key] = path

    for directory in CODE_DIRECTORIES:
        for path in sorted((BRANCH / directory).rglob("*")):
            if path.is_file() and path.suffix.lower() in CODE_EXTENSIONS:
                add(path)
    # The separate v2.1 training paths are part of the Round 4 provenance audit.
    archived_training = PROJECT / "branches/v2.1"
    for path in ("scripts/run_phase2_5seed_supervisor.py", "scripts/phase2a_source.py",
                 "scripts/phase2a_baselines.py", "scripts/run_mvp.py", "src/data/wikipedia.py",
                 "src/data/causal_features.py", "src/baselines/phase2_replay.py"):
        add(archived_training / path)
    for root in (BRANCH, PROJECT):
        for path in sorted(root.glob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".toml", ".txt", ".sha256"}:
                if not path.name.startswith(("probe_err", "probe_out")):
                    add(path)
    for path in sorted(RESEARCH.rglob("*")):
        if path.is_file() and (path.suffix.lower() in {".md", ".json", ".csv", ".sha256"} or
                               path.name == "ROUND4_PHASE3_ACCEPTED.zip"):
            add(path)

    for path in sorted(ROUND.glob("*")):
        if path.suffix.lower() in {".csv", ".json", ".md", ".log"} and path.is_file():
            if path.name not in {"e06_val.csv", "round5_master_comparison.md", "round5_master_comparison.csv",
                                 "round5_master_per_seed.csv"}:
                add(path)
    for path in sorted(REPORT.glob("*")):
        if path.is_file() and path.name not in ("archive_receipt.json",):
            add(path)
    for path in sorted((ROUND / "e01").glob("*")):
        if path.is_file() and path.suffix.lower() in {".json", ".parquet"}:
            add(path)
    for directory in sorted(ROUND.glob("*")):
        if not directory.is_dir() or directory.name in {"e01", "checkpoint_b"}:
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file() and (path.name in JOB_FILES or path.name.endswith("_metrics.json")):
                add(path)

    for path in sorted(ALIGNED.glob("*")):
        if path.is_file() and (path.name.endswith(("_val_labels.parquet", "_paired_labels.parquet",
                                                    "_uniform_labels.parquet", "_source_matched_labels.parquet",
                                                    "_scores.parquet", "_val_metrics.json"))
                               or path.name in {"completion.json", "independent_audit.json", "pytest_cpu.log",
                                                "pytest_gpu.log", "pytest_receipt.json"}):
            add(path)
    for name in ("manifest.json", "uniform.parquet", "source_matched.parquet", "dual_matched.parquet",
                 "queries.parquet", "worker.parquet"):
        add(R4 / "queries" / name)
    add(R4 / "seed42/input/job.json")
    replay_paths = R4.parent / "memory_gate/reddit_state_change"
    for provenance in (REPORT / "reddit_locked_alignment.json",):
        for job in json.loads(provenance.read_text(encoding="utf-8"))["round4_replay_jobs"]:
            folder = replay_paths / f"seed{job['seed']}" / job["model"]
            for filename in ("input/job.json", "receipt.json", "launch.json", f"{job['model']}.parquet"):
                add(folder / filename)
    add(R4 / "standings_causal_val.csv")
    for task in ("reddit_state_change", "bitcoin_otc_real"):
        add(R4 / "source_inputs" / task / "receipt.json")
    for path in paths.values():
        if path.suffix.lower() in TEXT_EXTENSIONS and SECURITY.search(path.read_bytes()):
            raise ValueError(f"Credential signature detected: {path.name}")
    return paths


def make_readme():
    return """# TRMC-GAD Round 5B evidence

This archive contains the current v2.2 source and Train/Validation evidence.
Phase 4 remains sealed. No official Test labels, input data archives, or credentials are included.
Old E06 directories and legacy logs are forensics only. Read F5-08, the Reddit provenance audit,
and the current Round 5B checkpoint before using any score. Frozen Round 4 outputs and the
original manifest are included separately from the active source snapshot.

With the project's Python requirements installed, from the extracted branches/v2.2 folder:
    python -m scripts.round5b_recompute --packaged

That verifies every included UCI and corrected Reddit evidence row against its original prediction
digest, rereads the included Validation label cohorts, then recomputes the exported metrics.
The --packaged audit checks staged training inputs by receipts. Raw training data and models
were excluded from this transport. The SHA256SUMS.json member binds all other members.
"""


def export(destination):
    if destination.exists():
        raise FileExistsError(f"Preserve existing archive: {destination}")
    if not destination.parent.is_dir():
        raise ValueError("Requested Desktop path is unavailable")
    paths = gather()
    temporary = destination.with_suffix(".zip.partial")
    if temporary.exists():
        raise FileExistsError(f"Preserve existing partial archive: {temporary}")
    manifest = {key: digest(value) for key, value in paths.items()}
    readme = make_readme().encode()
    manifest["README_EVIDENCE.md"] = sha256(readme).hexdigest()
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for key, path in paths.items():
            archive.write(path, arcname=key)
        archive.writestr("README_EVIDENCE.md", readme)
        archive.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(manifest) + 1:
            raise ValueError("Archive CRC or inventory failed")
        for key, expected in manifest.items():
            with archive.open(key) as f:
                if file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Member verification failed: {key}")
    zipped_sha = digest(temporary)
    temporary.rename(destination)
    destination.chmod(0o444)
    result = {"path": destination.as_posix(), "bytes": destination.stat().st_size,
              "files": len(manifest) + 1, "sha256": zipped_sha,
              "every_member_sha256_verified": True, "validation_only": True,
              "test_labels_included": False, "credential_signatures_detected": False,
              "windows_readonly": not bool(destination.stat().st_mode & 0o222)}
    if not result["windows_readonly"]:
        raise PermissionError("Failed to mark delivered archive read-only")
    (REPORT / "archive_receipt.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.destination.resolve())


if __name__ == "__main__":
    main()

