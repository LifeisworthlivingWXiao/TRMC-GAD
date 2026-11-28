"""Verify original Round 4 receipts and pin the separate Round 5 config."""
from pathlib import Path
from hashlib import file_digest
import json
import zipfile

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
FREEZE = REPO / "research/round4_freeze"
OUT = BRANCH / "outputs/mvp_v2.2/round5/checkpoint_b"
CONFIG = "configs/residual_rounds.json"
RESEARCH = REPO / "research/automation"


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    manifest = FREEZE / "MANIFEST.sha256"
    pins = FREEZE / "PINS.json"
    accepted = FREEZE / "phase3_accepted"
    original = load(accepted / "ARCHIVE_RECEIPT.json")
    archive = accepted / original["archive"]
    archive_sha = sha(archive)
    if archive_sha != original["sha256"]:
        raise ValueError("Phase 3 accepted archive changed")
    manifest_sha = sha(manifest)
    original_manifest_ok = manifest_sha == load(pins)["manifest_sha256"]
    with zipfile.ZipFile(archive) as files:
        if files.read("original_freeze/MANIFEST.sha256") != manifest.read_bytes():
            raise ValueError("Round 4 manifest differs from sealed copy")
    entries = {}
    artifact_drifts, code_drifts, missing = [], [], []
    artifact_ok = code_ok = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        want, key = line.split("  ", 1)
        rel = Path(key).as_posix()
        if rel in entries:
            if entries[rel] != want:
                raise ValueError(f"Conflicting frozen checksums: {rel}")
            continue
        entries[rel] = want
        path = BRANCH / rel
        if not path.is_file():
            missing.append(rel)
            continue
        actual = sha(path)
        is_artifact = rel.startswith("outputs/")
        if want != actual:
            (artifact_drifts if is_artifact else code_drifts).append(
                {"path": rel, "frozen_sha256": want, "working_sha256": actual})
        elif is_artifact:
            artifact_ok += 1
        else:
            code_ok += 1
    input_pins = load(pins)["inputs"]
    pinned = {Path(p).as_posix(): sha(BRANCH / p) == d for p, d in input_pins.items()}
    config = BRANCH / CONFIG
    config_data = config.read_bytes()
    jobs = BRANCH / "outputs/mvp_v2.2/round5"
    negative_candidates = json.loads(config_data)["negative_candidates"]
    observed = {str(p.relative_to(BRANCH)): load(p)["negatives"]
                for name in ("e00_control", "r1_novel_stratified", "r2_familiarity_dropout",
                             "e02_uniform_only", "e03_matched_only")
                for p in (jobs / name).glob("seed*/input/job.json")}
    if len(observed) != 15 or set(observed.values()) != {negative_candidates}:
        raise ValueError("Round 5 config and frozen experiment budgets disagree")
    result = {
        "archive_sha256": archive_sha, "archive_unchanged": True,
        "original_manifest_sha256": manifest_sha, "original_manifest_unchanged": original_manifest_ok,
        "manifest_lines": len(manifest.read_text(encoding="utf-8").splitlines()),
        "unique_paths": len(entries),
        "matching_output_artifacts": artifact_ok,
        "matching_source_or_config_files": code_ok,
        "changed_output_artifacts": artifact_drifts, "changed_working_source_files": code_drifts,
        "missing_paths": missing, "input_pins_checked": len(pinned), "input_pins_all_match": all(pinned.values()),
        "config_disposition": {
            "round5_working_path": CONFIG, "in_original_round4_freeze_manifest": CONFIG in entries,
            "working_sha256": sha(config), "readonly_round5_snapshot": "residual_rounds.round5b.snapshot.json",
            "round4_actual_pinned_config": "configs/residual_round4.json",
            "round4_actual_config_sha256": entries["configs/residual_round4.json"],
            "round5_negative_candidates": negative_candidates,
            "verified_round5_jobs": observed,
            "original_manifest_rewritten": False,
        }
    }
    OUT.mkdir(exist_ok=True)
    snapshot = OUT / "residual_rounds.round5b.snapshot.json"
    if snapshot.is_file() and snapshot.read_bytes() != config_data:
        raise ValueError("Round 5 config snapshot already exists and differs")
    if not snapshot.exists():
        snapshot.write_bytes(config_data)
        snapshot.chmod(0o444)
    (OUT / "freeze_safety_receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k,v in result.items() if k != "config_disposition"}, indent=2))


if __name__ == "__main__":
    main()

