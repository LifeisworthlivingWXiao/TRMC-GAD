"""Round 5 hardening: extend the Round 4 freeze manifest and pin the query cohort.

Adds to MANIFEST.sha256:
  * every Round 4 checkpoint weight (.pt/.pth),
  * aligned causal-validation score matrices,
  * the frozen query cohorts (the hash every Round 5 experiment must reproduce),
  * the model code touched by Round 5 switches (defaults proven identical by the
    E00 control replay, which reproduces the frozen Round 4 pair scores bit for bit).

Writes research/round4_freeze/PINS.json, the machine-readable set of hashes that
scripts/round5_gate.py verifies before any Round 5 launch.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
RESEARCH = REPO / "research"
FREEZE = RESEARCH / "round4_freeze"
R4 = BRANCH / "outputs/mvp_v2.2/residual_rounds/round4"
REF = R4 / "causal_validation"

CODE_FILES = (
    "src/models/dual_view.py",
    "src/models/edge_smoke.py",
    "src/models/trmc_gad.py",
    "src/models/losses.py",
    "src/models/reliability.py",
    "src/baselines/phase2_models.py",
    "src/baselines/phase2_replay.py",
    "scripts/run_residual_rounds.py",
)

PRIOR = (
    "outputs/mvp_v2.2/residual_rounds/round4/**/*.json",
    "outputs/mvp_v2.2/residual_rounds/round4/**/*.csv",
    "outputs/mvp_v2.2/residual_rounds/round4/**/*.md",
    "outputs/mvp_v2.2/residual_rounds/round4/**/*.parquet",
    "scripts/run_residual_round4.py",
    "scripts/causal_val_alignment.py",
    "scripts/causal_val_memory_gate.py",
    "configs/residual_round4.json",
)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    FREEZE.mkdir(parents=True, exist_ok=True)
    targets: list[tuple[str, str, str]] = []
    for pattern in PRIOR:
        for path in sorted(BRANCH.glob(pattern)):
            if path.is_file():
                targets.append((str(path.relative_to(BRANCH)), sha(path), "round4 artifact"))
    for path in sorted(R4.rglob("*.pt")) + sorted(R4.rglob("*.pth")):
        targets.append((str(path.relative_to(BRANCH)), sha(path), "checkpoint"))
    for path in sorted((R4 / "memory_gate").rglob("*.parquet")):
        targets.append((str(path.relative_to(BRANCH)), sha(path), "causal-val scores"))
    for name in CODE_FILES:
        path = BRANCH / name
        if path.is_file():
            targets.append((name, sha(path), "code (defaults等价R4，由E00控制重放验证)"))
    targets = list(dict.fromkeys(targets))
    lines = [f"{digest}  {rel}" for rel, digest, _ in targets]
    (FREEZE / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    queries = {}
    for path in sorted((REF / "queries").glob("*.parquet")):
        queries[str(path.relative_to(BRANCH))] = sha(path)
    for task in ("reddit_state_change", "bitcoin_otc_real"):
        for name in ("events.parquet", "queries.parquet"):
            path = REF / "source_inputs" / task / name
            if path.is_file():
                queries[str(path.relative_to(BRANCH))] = sha(path)
    for name in ("events.parquet", "queries.parquet"):
        path = REF / "seed42/input" / name
        queries[str(path.relative_to(BRANCH))] = sha(path)

    payload = {
        "extended_at": datetime.now(timezone.utc).isoformat(),
        "files": len(targets),
        "by_kind": {kind: sum(1 for _, _, k in targets if k == kind)
                    for kind in ("round4 artifact", "checkpoint", "causal-val scores",
                                 "code (defaults等价R4，由E00控制重放验证)")},
        "manifest_sha256": sha(FREEZE / "MANIFEST.sha256"),
    }
    (FREEZE / "FREEZE_EXTENDED.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (FREEZE / "PINS.json").write_text(json.dumps({"inputs": queries, "manifest_sha256": payload["manifest_sha256"]},
                                                 indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("pinned inputs:", len(queries))


if __name__ == "__main__":
    main()
