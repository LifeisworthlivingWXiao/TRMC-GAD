"""Publish tables from the independent Phase-2A validation evaluator."""
from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES, TRACKS
from scripts.phase2a_evaluation import evaluate, validation_context
from scripts.phase2a_source import MODES, PROJECT, ROOT, SMOKE, load_json
from src.utils.atomic_state import write_json

VARIANTS = ("val", "uniform", "source_matched", "source_matched_paired")


def model_paths(task, model):
    destination = ROOT / task / "seed42" / model
    if model in BASELINES:
        return destination / "run", destination / "launch.json", destination / "run/completion.json"
    if model == "M4" and task != "uci_message_injected":
        directory = SMOKE / task
        return directory / "run", directory / "launch.json", directory / "score_freeze.json"
    return destination, destination.parent / "launch.json", destination / "completion.json"


def inspect_result(task, model, context=None):
    path, launch, receipt_path = model_paths(task, model)
    if not receipt_path.is_file():
        return None
    score_file = path / "scores.parquet"
    context = context if context is not None else validation_context(task)
    receipt = load_json(receipt_path)
    expected = receipt.get("scores_sha256", receipt.get("sha256"))
    if sha256(score_file) != expected:
        raise ValueError(f"Model scores fingerprint differs: {score_file}")
    writer = ROOT / task / "seed42" / model
    writer.mkdir(exist_ok=True, parents=True)
    scores = pd.read_parquet(score_file)
    rows = evaluate(scores, context)
    result = {
        "task": task, "model": model, "seed": 42, "split": "validation",
        "scores_sha256": expected, "scores": score_file.relative_to(PROJECT).as_posix(),
        "metrics": rows,
    }
    info = load_json(path / "resource.json") if (path / "resource.json").is_file() else {}
    boot = load_json(launch) if launch.is_file() else {}
    result["seconds"] = receipt.get("seconds", info.get("elapsed_sec", info.get("seconds")))
    if result["seconds"] is None and task == "uci_message_injected":
        sampled = launch.with_name("system_ram.csv")
        if sampled.is_file():
            result["seconds"] = float(pd.read_csv(sampled).elapsed_sec.max())
    result["peak_vram_allocated_gib"] = receipt.get("peak_vram_allocated_gib", info.get("peak_vram_allocated_gib"))
    result["peak_ram_gib"] = receipt.get("peak_sampled_system_ram_gib", boot.get("peak_sampled_system_ram_gib"))
    isolation = launch.with_name("isolation.json")
    result["isolation"] = (isolation.is_file() and bool(load_json(isolation))
                           and set(load_json(isolation).values()) == {"access_denied"})
    result["train_temporal_mad"] = None
    if "aT" in scores and "split" in scores:
        values = scores.loc[(scores.split == "train") & (scores.aT > 0), "raw_sT"].to_numpy()
        if len(values):
            result["train_temporal_mad"] = float(np.median(np.abs(values - np.median(values))))
    write_json(writer / "metrics.json", result)
    if model in BASELINES or model == "M4":
        keys, train, sets, _, _ = context
        vals = keys.iloc[train:]
        lookup = scores.set_index("event_id").final_score
        curve_rows = {}
        for variant, query in (sets or {"val": None}).items():
            if query is None:
                y = vals.y_true.to_numpy(dtype=int)
                data = lookup.loc[vals.event_id].to_numpy()
            else:
                y = np.r_[np.zeros(len(vals), dtype=int), np.ones(len(query), dtype=int)]
                data = lookup.loc[np.r_[vals.event_id, query.event_id]].to_numpy()
            fpr, tpr, _ = roc_curve(y, data)
            precision, recall, _ = precision_recall_curve(y, data)
            # Preserve full-resolution data in a compact, reproducible form.
            curve_rows[variant + "_fpr"], curve_rows[variant + "_tpr"] = fpr, tpr
            curve_rows[variant + "_recall"], curve_rows[variant + "_precision"] = recall, precision
        np.savez_compressed(writer / "curves.npz", **curve_rows)
    return result


def frequency_records():
    receipts = [ROOT / task / "seed42/causal_frequency/metrics.json" for task in TRACKS]
    if all(p.is_file() for p in receipts):
        return [load_json(p) for p in receipts]
    path = ROOT / "causal_frequency_recency.json"
    scores = ROOT / "uci_frequency_scores.parquet"
    if not path.exists() or not scores.exists():
        return []
    stored = load_json(path)
    uci = evaluate(pd.read_parquet(scores), validation_context("uci_message_injected"))
    return [
        {"task":task, "model":"因果频次", "split":"validation", "metrics":metrics,
         "seed":None, "peak_vram_allocated_gib":0.0}
        for task,metrics in [
            ("reddit_state_change", {"val":dict(zip(("auroc", "ap"),stored["reddit"]))}),
            ("bitcoin_otc_real", {"val":dict(zip(("auroc", "ap"),stored["bitcoin_otc"]))}),
            ("uci_message_injected", uci),
        ]
    ]


def write_tables():
    records = frequency_records()
    for task in TRACKS:
        for model in (*MODES, *BASELINES):
            path = ROOT / task / "seed42" / model / "metrics.json"
            if path.is_file():
                records.append(load_json(path))
    write_json(ROOT / "val_results_registry.json", records)
    csv_path = ROOT / "val_ablation.csv"
    wanted = ("auroc", "ap", "warm_auroc", "cold_auroc", "temporal_coverage", "recall_at_5pct", "fpr_at_tpr90")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "variant", "model", "seed", *wanted, "peak_ram_gib", "peak_vram_allocated_gib", "seconds"))
        for result in records:
            for variant, metrics in result["metrics"].items():
                writer.writerow((result["task"],variant,result["model"],result["seed"],*(metrics.get(key) for key in wanted),
                                 *(result.get(key) for key in ("peak_ram_gib", "peak_vram_allocated_gib", "seconds"))))
    index = {(r["task"],r["model"]):r for r in records}

    def cell(task, model, variant, fields):
        item = index.get((task,model),{})
        metrics = item.get("metrics",{}).get(variant,{})
        return " / ".join(f"{(v if (v:=metrics.get(key)) is not None else item[key]):.6f}"
                          if metrics.get(key) is not None or item.get(key) is not None
                          else "【待补】" for key in fields)

    headings = ("Reddit", "Bitcoin-OTC 负评", "UCI Uniform", "UCI Source-Matched 全窗", "UCI Source-Matched 配对")
    positions = [(TRACKS[0],"val"),(TRACKS[1],"val"),*((TRACKS[2],k) for k in VARIANTS[1:])]
    lines = ["# Phase-2A seed 42 验证对比", "",
             "UCI 两个全窗评测使用全部真实验证边和 449 条注入查询。配对评测仅使用匹配锚点和对应查询，阳性基率为 0.5。"]
    for title, models, cols in (
        ("表 A 机制消融（AUROC / Warm AUROC / AP）", MODES, ("auroc", "warm_auroc", "ap")),
        ("表 B 同协议对比（AUROC / AP / VRAM GiB / 系统 RAM GiB）", ("因果频次", *BASELINES, "M4"),
         ("auroc", "ap", "peak_vram_allocated_gib", "peak_ram_gib")),
    ):
        lines.extend(["", f"## {title}", "", "| 模型 | " + " | ".join(headings) + " |",
                      "|---|" + "---:|" * len(headings)])
        for model in models:
            lines.append("| "+model+" | "+" | ".join(cell(task,model,variant,cols) for task,variant in positions)+" |")
    lines.extend(["", "六个外部模型采用本地论文机制因果适配。源节点轨在评分时隐藏候选宿端，边级模型使用源端最后一个已提交目标作为只依赖历史的代理。候选注入查询只读评分。CPU/GPU 采样及零证据项以逐任务回执为准。", ""])
    (ROOT / "baseline_comparison.md").write_text("\n".join(lines), encoding="utf8")
    return records
