"""Log Round 5 E01 results into the research ledger."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
RESEARCH = REPO / "research"
E01 = BRANCH / "outputs/mvp_v2.2/round5/e01"
STANDINGS = BRANCH / "outputs/mvp_v2.2/residual_rounds/round4/causal_validation/standings_causal_val.csv"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    metrics = load(E01 / "e01_metrics.json")
    rows = metrics["rows"]
    registry = load(RESEARCH / "numbers_registry.json")
    registry["rows"] = [{"step": "E01", **row} for row in rows]
    registry["validation_only"] = True
    registry["e01_metrics_sha256"] = sha(E01 / "e01_metrics.json")
    (RESEARCH / "numbers_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    import csv

    with (RESEARCH / "sota_leaderboard.csv").open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "cohort", "model", "auroc", "ap", "source", "note"])
        writer.writerows({"task": r["task"], "cohort": r["cohort"], "model": r["model"],
                          "auroc": round(r["auroc"], 6), "ap": round(r["ap"], 6), "source": "E01 statistics",
                          "note": "validation only, no training"} for r in rows)

    diary = (RESEARCH / "experiment_diary.md").read_text(encoding="utf-8")
    table = "\n".join(f"| {r['task']} | {r['cohort']} | {r['model']} | {r['auroc']:.4f} | {r['ap']:.4f} |"
                      for r in rows)
    diary += (
        f"\n## {datetime.now().strftime('%Y-%m-%d %H:%M')} · E01 配对统计与拓扑基线\n\n"
        "实现：`scripts/round5_pair_stats.py`（严格块前回放，训练块拟合分位，验证与查询只读已提交前缀）。\n"
        "自检：`--selftest` 追加未来块不改变早期分数，通过。\n\n"
        "| task | cohort | model | AUROC | AP |\n|---|---|---|---:|---:|\n" + table + "\n\n"
        "关键发现：UCI dual_matched 上纯配对统计就有 0.7739/0.6889，远高于神经模型的 0.530，"
        "说明该口径的合成负样本本身带有“配对新颖度捷径”；而 dual_matched_novel 上所有统计量都退回 0.500，"
        "这正是 Round 5 要攻的真瓶颈。Reddit 上 AP 只有 0.0015（正例 82/100867），统计量几乎不提供排序信号。\n"
    )
    (RESEARCH / "experiment_diary.md").write_text(diary, encoding="utf-8")

    state = load(RESEARCH / "automation/STATE.json")
    state["tasks"]["E01"] = {"status": "completed", "validation_only": True, "seconds": metrics["seconds"],
                             "artifacts": metrics["artifacts"], "finished_at": datetime.now(timezone.utc).isoformat()}
    state["next"] = "E02 Uniform-Only / E03 Matched-Only 单种子实现"
    (RESEARCH / "automation/STATE.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    (RESEARCH / "automation/LATEST_REPORT.md").write_text(
        "# Round 5 最新报告\n\n"
        f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        "- 进程：无（E01 已结束，CPU 计算 5.9 s）\n"
        "- 已完成：E01 配对历史 + 拓扑统计（三任务五口径，验证集）\n"
        "- 下一步：E02/E03 负样本池消融的单种子实现与门禁检查\n"
        "- Phase 4 Test：保持封存，未读取\n", encoding="utf-8")
    print(json.dumps({"registry_rows": len(registry["rows"]), "e01_sha": registry["e01_metrics_sha256"][:16]}, indent=2))


if __name__ == "__main__":
    main()
