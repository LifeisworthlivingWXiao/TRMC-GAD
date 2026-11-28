"""Log Round 5 E02-E05 (and the E00 control) into the research ledger."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
RESEARCH = REPO / "research"
OUT = BRANCH / "outputs/mvp_v2.2/round5"

VARIANTS = ("e00_control", "e02_uniform_only", "e03_matched_only",
            "e04_no_direct_prefix", "e05_no_conditioned_attention")

NOTES = {
    "e00_control": "冻结协议重放，逐位复现 R4 规范口径",
    "e02_uniform_only": "删除 Activity-Matched 负样本池",
    "e03_matched_only": "删除 Uniform 负样本池",
    "e04_no_direct_prefix": "移除直接历史统计残差路径",
    "e05_no_conditioned_attention": "非条件化池化替换端点条件化注意力",
}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    records = {name: load(OUT / name / f"{name}_metrics.json") for name in VARIANTS}
    rows = [{"step": "E00" if name == "e00_control" else name.split("_")[0].upper(),
             "task": "uci_message_injected", "cohort": cohort, "model": "v2.2 pair (round5 replay)",
             "variant": name, **{k: value[k] for k in ("auroc", "ap", "rows", "positives", "coverage")}}
            for name, record in records.items() for cohort, value in record["metrics"].items()]

    registry = load(RESEARCH / "numbers_registry.json")
    existing = [r for r in registry["rows"] if r.get("variant") not in VARIANTS]
    registry["rows"] = existing + rows
    registry["ablation_metrics_sha256"] = {name: sha(OUT / name / f"{name}_metrics.json") for name in VARIANTS}
    registry["validation_only"] = True
    (RESEARCH / "numbers_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    path = RESEARCH / "sota_leaderboard.csv"
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "cohort", "model", "auroc", "ap", "source", "note"])
        writer.writerows({"task": r["task"], "cohort": r["cohort"], "model": r["variant"],
                          "auroc": round(r["auroc"], 6), "ap": round(r["ap"], 6),
                          "source": "Round 5 ablation (seed 42)", "note": NOTES[r["variant"]]}
                         for r in rows)

    reference = {c: records["e00_control"]["metrics"][c]["auroc"]
                 for c in records["e00_control"]["metrics"]}
    table = "\n".join(
        f"| {name} | " + " | ".join(
            f"{records[name]['metrics'][c]['auroc']:.4f} ({records[name]['metrics'][c]['auroc'] - reference[c]:+.4f})"
            for c in ("uniform", "source_matched", "dual_matched", "dual_matched_novel")) + " |"
        for name in VARIANTS)
    diary = (RESEARCH / "experiment_diary.md").read_text(encoding="utf-8")
    diary += (
        f"\n## {datetime.now().strftime('%Y-%m-%d %H:%M')} · E00 控制与 E02–E05 核心消融（单种子 42）\n\n"
        "协议：冻结 `round4/causal_validation/seed42/input` 的 events 与 queries 原样入隔离 worker，"
        "同一 41,884 训练预算与同一验证分块，仅切换一个机制开关。\n"
        "控制 `e00_control` 逐位复现 R4 规范口径（0.8968 / 0.8962 / 0.7477 / 0.5314），"
        "与 `round4/memory_gate/seed42/round4/round4.parquet` 用同一 grader 打分完全一致，说明测试框架与口径无漂移。\n\n"
        "| 变体 | uniform | source_matched | dual_matched | dual_matched_novel |\n|---|---:|---:|---:|---:|\n"
        + table + "\n\n"
        "结论：\n"
        "1. E02 Uniform-Only 丢掉匹配池后 dual_matched 降到 0.7075（-0.0402），uniform 反而 +0.0012："
        "匹配负样本是成对区分的主要来源。\n"
        "2. E03 Matched-Only 把 dual_matched 推到 0.8288（+0.0811），但 uniform/source 骤降 0.156/0.150，"
        "novel +0.0289。这是清楚的“负样本池—口径”权衡：只留匹配池会牺牲“新颖度”通道。\n"
        "3. E04 去掉直接前缀统计残差后 dual_matched 掉 0.0853、uniform 掉 0.0154：该残差不是冗余路径，"
        "而是成对判别的主要供能通道之一。\n"
        "4. E05 把条件化注意力换成均值池化：dual 0.7476 对 0.7477、uniform 0.8967 对 0.8968，"
        "在本预算下无可测贡献，属真实“无效机制”，不得在论文里写成贡献。\n"
        "5. 由此得到的下一步唯一关键改动：混合池内部加权（匹配:均匀）与成对/新颖双通道解耦，"
        "目标是保住 E03 的 dual 增益同时收回 uniform/source 的损失。\n"
    )
    (RESEARCH / "experiment_diary.md").write_text(diary, encoding="utf-8")

    state = load(RESEARCH / "automation/STATE.json")
    for name in VARIANTS:
        key = "E00" if name == "e00_control" else name.split("_")[0].upper()
        state["tasks"][key] = {"status": "completed", "seeds": [42], "validation_only": True,
                               "switches": records[name]["switches"],
                               "auroc": {c: round(v["auroc"], 4) for c, v in records[name]["metrics"].items()},
                               "finished_at": datetime.now(timezone.utc).isoformat()}
    state["next"] = "E06 Equal-Weight Training；随后负样本池加权创新（innovation #1）"
    (RESEARCH / "automation/STATE.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    (RESEARCH / "automation/LATEST_REPORT.md").write_text(
        "# Round 5 最新报告\n\n"
        f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        "- 进程：无（E00/E02–E05 已串行结束，每个 worker 11–13 s，峰值系统 RAM 约 18.6 GiB）\n"
        "- 已完成：E01 统计基线；E00 控制（逐位复现 R4）；E02/E03/E04/E05 单种子消融\n"
        "- 关键数值：control 0.8968/0.8962/0.7477/0.5314；E02 0.8980/0.8881/0.7075/0.5201；"
        "E03 0.7405/0.7457/0.8288/0.5608；E04 0.8814/0.8738/0.6624/0.5292；"
        "E05 0.8967/0.8963/0.7476/0.5318\n"
        "- 下一步：E06（去 Q75 可靠性加权），然后做负样本池比例/权重创新并三种子验证\n"
        "- Phase 4 Test：保持封存，未读取\n", encoding="utf-8")
    print(json.dumps({"logged": list(VARIANTS), "rows": len(rows)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
