"""One-time independent evaluation of the completed and frozen real Gate B matrix."""

from __future__ import annotations

from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from scripts.audit_mvp import MERGE_KEYS, audit_single_run, evaluate_gate_b_criteria
from scripts.cp02_gate_b import (
    APPROVAL, DATASETS, GATE_B, PROJECT, atomic_json, pairs, read_json, timestamp,
)
from scripts.evaluate_cp02 import sha256, verify_frozen_run


RUNS = GATE_B / "isolated_runs"
SOURCES = {
    "wikipedia": PROJECT / "data/wikipedia/wikipedia.csv",
    "mooc": PROJECT / "data/mooc_candidate/act-mooc.tar.gz",
}


def _raw_wikipedia_labels(source):
    with source.open("rb") as stream:
        stream.readline()
        width = stream.readline().count(b",") + 1
    frame = pd.read_csv(source, skiprows=1, header=None, names=list(range(width)), usecols=[0, 2, 3])
    if list(frame.columns) != [0, 2, 3]:
        raise ValueError("Unexpected Wikipedia label projection")
    event = pd.DataFrame({
        "event_id": np.arange(len(frame), dtype=np.int64),
        "node_id": "u_" + frame[0].astype(str),
        "timestamp": frame[2].astype(float),
        "y_true": frame[3],
    })
    return event


def _raw_mooc_labels(source):
    with tarfile.open(source) as archive:
        with archive.extractfile("act-mooc/mooc_action_labels.tsv") as stream:
            event = pd.read_csv(stream, sep="\t").rename(columns={"ACTIONID": "event_id", "LABEL": "y_true"})
    if list(event.columns) != ["event_id", "y_true"]:
        raise ValueError("Unexpected MOOC label table")
    return event


def _labels_for(dataset, source, reference_scores):
    keys = pd.read_parquet(reference_scores, columns=MERGE_KEYS)
    if set(keys["dataset"]) != {dataset} or keys["event_id"].duplicated().any():
        raise ValueError(f"Invalid evaluation keys for {dataset}")
    label_records = _raw_wikipedia_labels(source) if dataset == "wikipedia" else _raw_mooc_labels(source)
    return _join_labels(dataset, keys, label_records)


def _join_labels(dataset, keys, label_records):
    """Validate identity and binary labels without logging individual records."""
    join = ["event_id", "node_id", "timestamp"] if dataset == "wikipedia" else ["event_id"]
    ids = label_records["event_id"]
    labels = label_records["y_true"]
    problems = {
        "missing_event_id_rows": int(ids.isna().sum()),
        "duplicate_event_id_rows": int(ids[ids.notna()].duplicated(keep=False).sum()),
        "missing_label_rows": int(labels.isna().sum()),
        "non_binary_label_rows": int((labels.notna() & ~labels.isin([0, 1])).sum()),
        "missing_frozen_ids": int((~keys["event_id"].isin(ids)).sum()),
        "unexpected_source_ids": int(ids[ids.notna() & ~ids.isin(keys["event_id"])].nunique()),
    }
    failures = [f"{name}={count}" for name, count in problems.items() if count]
    if failures:
        raise ValueError(f"Label integrity failure in {dataset}: " + ", ".join(failures))
    keys = keys.merge(label_records, on=join, validate="one_to_one", how="left")
    mismatches = int(keys["y_true"].isna().sum())
    if mismatches:
        raise ValueError(f"Label identity mismatch in {dataset}: unmatched_rows={mismatches}")
    keys["eval_mask"] = True
    keys["y_true"] = keys["y_true"].astype(np.int64)
    return keys


def _reports(outcome, rows):
    lines = [
        "# TRMC-GAD v1.3 Gate B 一次性评价", "",
        f"门禁判定为 {'通过' if outcome['gate_b_pass'] else '未通过'}。",
        "测试标签关联前已冻结全部评分、配置和检查点。", "",
        "| 数据集 | 模型 | AP | AUROC | Recall@5% | FPR@TPR90 | 峰值 allocated（GiB） | 耗时（秒） |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        m = item["test"]
        fmt = lambda x: "-" if x is None else f"{x:.6f}"
        lines.append(
            f"| {item['dataset']} | {item['mode']} | {fmt(m['pooled_ap'])} | "
            f"{fmt(m['auroc'])} | {fmt(m['block_metrics'].get('macro_recall_at_5pct'))} | {fmt(m['fpr_at_tpr90'])} | "
            f"{item['resource']['peak_vram_allocated_gib']:.4f} | {item['resource']['elapsed_sec']:.3f} |"
        )
    lines += ["", "## 独立增益（百分点）", ""]
    for pair, values in outcome.get("deltas_pp", {}).items():
        lines.append(f"- {pair} 为 " + "、".join(f"{d} {value:+.3f}" for d, value in values.items()))
    lines += ["", "该评价属于单种子 MVP。SOTA 需在独立的 Phase-2 对照中判定。", ""]
    (GATE_B / "gate_b_report.md").write_text("\n".join(lines), encoding="utf-8")
    if not outcome["gate_b_pass"]:
        more = [
            "", "## 失败诊断", "",
            f"- 时间独立增益门槛通过为 {outcome.get('temporal_gain_ok', False)}。",
            f"- 可靠性独立增益门槛通过为 {outcome.get('reliability_gain_ok', False)}。",
            f"- 最终 MVP 门槛通过为 {outcome.get('final_mvp_ok', False)}。",
            "- 每通道可用率、AP、可靠性分位数和峰值资源见 gate_b_result.json。",
            "- 保留所有负结果。任何方法调整须基于无标签诊断，正式复验使用独立时间段或新数据。", "",
        ]
        (GATE_B / "mvp_diagnostic_report.md").write_text("\n".join(lines + more), encoding="utf-8")


def main():
    plan_path = GATE_B / "approved_plan.json"
    plan = read_json(plan_path)
    freeze = read_json(GATE_B / "score_freeze.json")
    expected = {name for _, _, name in pairs(plan["seed"])}
    if (plan["approval"] != APPROVAL or freeze["kind"] != "real_gate_b"
            or freeze["plan_sha256"] != sha256(plan_path) or set(freeze["runs"]) != expected):
        raise PermissionError("Evaluation requires the explicitly approved and frozen real matrix")
    for _, mode, name in pairs(plan["seed"]):
        verify_frozen_run(RUNS / name, mode, freeze["runs"][name])

    # The ledger is created exclusively before touching a label source. A
    # failure past this point never retries against the same test labels.
    with (GATE_B / "evaluation_started.json").open("x", encoding="utf-8") as ledger:
        import json
        json.dump({"opened_utc": timestamp(), "plan_sha256": freeze["plan_sha256"]}, ledger)
    label_map = {}
    counts = {}
    for dataset in DATASETS:
        source = SOURCES[dataset]
        if sha256(source) != plan["label_sources_sha256"][dataset]:
            raise ValueError(f"Raw label source does not match the frozen fingerprint: {dataset}")
        scores = RUNS / f"{dataset}_M0_seed{plan['seed']}" / "scores.parquet"
        labels = _labels_for(dataset, source, scores)
        label_map[dataset] = labels
        counts[dataset] = {
            split: {str(int(label)): int(count) for label, count in subset["y_true"].value_counts().items()}
            for split, subset in labels.groupby("split")
        }
    all_splits_evaluable = all(set(counts[dataset].get(split, {})) == {"0", "1"}
                               for dataset in DATASETS for split in ("train", "val", "test"))
    if not all_splits_evaluable:
        outcome = {"gate_b_pass": False, "reason": "A real split lacks positive or negative examples"}
        atomic_json(GATE_B / "gate_b_result.json", {**outcome, "label_evaluability": counts, "runs": []})
        return

    rows = []
    aps = {dataset: {} for dataset in DATASETS}
    for dataset, mode, name in pairs(plan["seed"]):
        run = RUNS / name
        record = audit_single_run(run, label_map[dataset], mode, recompute_atol=1e-10, block_col="score_time")
        if not record["audit"]["passed"]:
            raise ValueError(f"Independent scores do not reproduce the frozen artifact: {name}")
        test = record["metrics"]["test"]
        aps[dataset][mode] = test["pooled_ap"]
        rows.append({
            "dataset": dataset, "mode": mode, "test": test, "audit": record["audit"],
            "branches": test["channels"],
            "resource": read_json(run / "resource.json"),
        })
        print(f"Audited {name}, pooled test AP={test['pooled_ap']}", flush=True)
    outcome = evaluate_gate_b_criteria(aps)
    _reports(outcome, rows)
    atomic_json(GATE_B / "gate_b_result.json", {
        **outcome, "label_evaluability": counts, "runs": rows,
        "completed_utc": timestamp(), "test_set_consumed": True, "phase2_started": False,
    })


if __name__ == "__main__":
    main()
