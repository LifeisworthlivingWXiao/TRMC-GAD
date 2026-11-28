"""Round 5 ledger bootstrap: freeze Round 4 artifacts and open the Round 5 research book."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
R4 = BRANCH / "outputs/mvp_v2.2/residual_rounds/round4"
RESEARCH = REPO / "research"
FREEZE = RESEARCH / "round4_freeze"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze() -> dict:
    FREEZE.mkdir(parents=True, exist_ok=True)
    targets = []
    for pattern, label in (
        ("outputs/mvp_v2.2/residual_rounds/round4/**/*.json", "round4 json"),
        ("outputs/mvp_v2.2/residual_rounds/round4/**/*.csv", "round4 csv"),
        ("outputs/mvp_v2.2/residual_rounds/round4/**/*.md", "round4 md"),
        ("scripts/run_residual_round4.py", "code"),
        ("scripts/causal_val_alignment.py", "code"),
        ("scripts/causal_val_memory_gate.py", "code"),
        ("configs/residual_round4.json", "config"),
        ("src/models/trmc_gad.py", "code"),
        ("src/models/reliability.py", "code"),
    ):
        base = BRANCH
        for path in sorted(base.glob(pattern)) if "**" in pattern else [base / pattern]:
            if path.is_file():
                targets.append((str(path.relative_to(BRANCH)), sha(path), label))
    lines = [f"{digest}  {rel}" for rel, digest, _ in targets]
    (FREEZE / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "round": "round4",
        "files": len(targets),
        "by_kind": {k: sum(1 for _, _, kind in targets if kind == k) for k in ("round4 json", "round4 csv",
                                                                              "round4 md", "code", "config")},
        "manifest_sha256": sha(FREEZE / "MANIFEST.sha256"),
        "policy": {"reuse": "no rerun of protocol-identical jobs", "memory_gate": "unchanged",
                   "test_access": "not permitted, Phase 4 stays closed"},
    }
    (FREEZE / "FREEZE.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def bootstrap(frozen: dict) -> None:
    RESEARCH.mkdir(parents=True, exist_ok=True)
    (RESEARCH / "automation").mkdir(exist_ok=True)
    state = {
        "round": "round5",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "phase4_test_released": False,
        "phase4_application": "pending",
        "engine": "single supervisor, serial isolated workers",
        "budget": {"innovation_rounds_max": 15, "innovation_rounds_used": 0},
        "tasks": {},
        "round4_freeze": frozen,
    }
    (RESEARCH / "automation/STATE.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    diary = (
        "# Round 5 实验日记\n\n"
        f"## {datetime.now().strftime('%Y-%m-%d %H:%M')} · Round 5 启动\n\n"
        f"- Round 4 冻结完成：{frozen['files']} 个文件写入 `research/round4_freeze/MANIFEST.sha256`，"
        f"清单哈希 `{frozen['manifest_sha256'][:16]}…`\n"
        "- 复用原则：Round 4 的 63 个模型—种子隔离任务、baseline 复算、三种子对齐结果全部保留，不重跑协议一致的任务。\n"
        "- Phase 4 Test 保持封存，本轮任何产物只读 Val。\n"
    )
    (RESEARCH / "experiment_diary.md").write_text(diary, encoding="utf-8")
    (RESEARCH / "innovation_registry.json").write_text(
        json.dumps({"round": "round5", "mechanisms": [], "accepted": [], "rejected": []}, indent=2),
        encoding="utf-8")
    (RESEARCH / "failed_experiments.md").write_text(
        "# 失败实验台账（Round 5）\n\n| 编号 | 假设 | 失败方式 | 诊断 | 处置 |\n|---|---|---|---|---|\n",
        encoding="utf-8")
    (RESEARCH / "sota_leaderboard.csv").write_text(
        "task,cohort,model,auroc,ap,source,note\n", encoding="utf-8")
    (RESEARCH / "numbers_registry.json").write_text(
        json.dumps({"round": "round5", "validation_only": True, "rows": []}, indent=2), encoding="utf-8")
    (RESEARCH / "automation/LATEST_REPORT.md").write_text(
        "# Round 5 最新报告\n\n- 状态：启动中\n- 进程：无\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    bootstrap(freeze())
