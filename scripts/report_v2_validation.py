"""Independently join and report the v2.0 validation scores and frozen comparators."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES
from scripts.phase2a_evaluation import evaluate, lock_keys, validation_context
from scripts.phase2a_source import V1_BASE, V1_PROJECT, V2_ROOT, load_json
from scripts.run_v2_validation import INPUT_FILES, INTERVENTIONS, SEED, UCI, publish, uci_val_inputs
from src.models.trmc_gad import TRMCGADModel
from src.utils.atomic_state import write_json


V1_RESULTS = V1_BASE / "phase2_val_ablation"
REGISTRY = V2_ROOT / "metrics_registry.json"
TRACKS = (
    ("reddit_state_change", "val", "Reddit"),
    ("bitcoin_otc_real", "val", "Bitcoin-OTC"),
    (UCI, "uniform", "UCI Uniform-Seen"),
    (UCI, "source_matched", "UCI Source-Matched"),
    (UCI, "dual_matched_paired", "UCI Dual-Matched (433 pairs)"),
)
FREQUENCY = "Causal frequency"
LABELS = {"reddit_state_change": "Reddit", "bitcoin_otc_real": "Bitcoin-OTC", UCI: "UCI 真实验证边"}
DUAL = "dual_matched_paired"


class LockedValidation:
    def __init__(self):
        events, self.train, self.queries = uci_val_inputs()
        self.keys = lock_keys(events, self.train)
        self.counts = pd.concat([self.keys.user_id.iloc[:self.train], self.keys.item_id.iloc[:self.train]]).value_counts()
        self.dual = self.queries["dual_matched"]
        if len(self.dual) != 433 or not self.dual.anchor_event_id.is_unique:
            raise ValueError("Dual-Matched anchors differ from the approved cohort")
        self.source = {}

    def edge(self, scores, *, primary=True, dual=True):
        metrics = {}
        if primary:
            names = ("uniform", "source_matched")
            queries = {name: self.queries[name] for name in names}
            subset = scores[~scores.event_id.isin(self.dual.event_id)]
            metrics.update(evaluate(subset, (self.keys, self.train, queries, self.counts, self.counts)))
        if dual:
            expected = pd.concat([self.keys.event_id, self.dual.event_id])
            subset = scores[scores.event_id.isin(expected)] if primary else scores
            dual_only = evaluate(subset, (self.keys, self.train, {"source_matched": self.dual}, self.counts, self.counts))
            metrics["dual_matched"] = dual_only["source_matched"]
            metrics[DUAL] = dual_only["source_matched_paired"]
        return metrics

    def source_tasks(self, task):
        if task not in self.source:
            self.source[task] = validation_context(task)
        return self.source[task]


def locked_scores(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Frozen scores changed: {path}")
    scores = pd.read_parquet(path)
    if not scores.event_id.is_unique or not np.isfinite(scores.final_score).all() or "y_true" in scores:
        raise ValueError(f"Unexpected stored score schema: {path}")
    return scores


def verify_isolation(path):
    outcomes = load_json(path)
    if not outcomes or set(outcomes.values()) != {"access_denied"}:
        raise ValueError(f"Raw data boundary failed: {path}")


def existing():
    rows = load_json(V1_RESULTS / "val_results_registry.json")
    comparators = (FREQUENCY, *BASELINES, "M3", "M4")
    for row in rows:
        name = FREQUENCY if row["model"] == "因果频次" else row["model"]
        if name in comparators:
            path = V1_PROJECT / row["scores"]
            if sha256(path) != row["scores_sha256"]:
                raise ValueError(f"Prior validation scores changed: {path}")
            verify = "v1.3" if name in ("M3", "M4") else "reference"
            yield {**row, "model": name, "version": verify, "epochs": None if name == FREQUENCY else 1}


def add_dual(rows, context):
    original_path = V1_RESULTS / "uci_dual_matched/metrics.json"
    original = load_json(original_path)
    if sha256(INPUT_FILES["dual_matched"]) != original["queries_sha256"]:
        raise ValueError("Reference Dual-Matched score cohort fingerprint mismatch")
    scores = locked_scores(original_path.with_name("scores.parquet"), original["scores_sha256"])
    metrics = context.edge(scores, primary=False)
    old = next(row for row in rows if row["task"] == UCI and row["model"] == "M4")
    if metrics[DUAL] != original["metrics"]["source_matched_paired"]:
        raise ValueError("Frozen reference M4 Dual-Matched metrics did not reproduce")
    old["metrics"].update(metrics)
    old["dual_scores"] = (original_path.with_name("scores.parquet").relative_to(V1_PROJECT).as_posix())
    old["dual_scores_sha256"] = original["scores_sha256"]
    replay = V2_ROOT / "baseline_dual_replay"
    verify_isolation(replay / "isolation.json")
    for row in rows:
        if row["task"] != UCI or row["model"] not in BASELINES:
            continue
        location = replay / "scores" / row["model"]
        receipt = load_json(location / "completion.json")
        path = location / "scores.parquet"
        dual_scores = locked_scores(path, receipt["scores_sha256"])
        metric = context.edge(dual_scores, primary=False)
        row["metrics"].update(metric)
        row["dual_scores"] = path.relative_to(V1_PROJECT).as_posix()
        row["dual_scores_sha256"] = receipt["scores_sha256"]
        row["dual_source_checkpoint_sha256"] = receipt["source_checkpoint_sha256"]
        original_scores = locked_scores(V1_PROJECT / row["scores"], row["scores_sha256"]).set_index("event_id")
        real_ids = context.keys.event_id.iloc[context.train:]
        replay_scores = dual_scores.set_index("event_id").loc[real_ids, "final_score"]
        drift = abs(original_scores.loc[real_ids, "final_score"] - replay_scores)
        row["dual_replay_max_abs_drift_real_scores"] = float(drift.max())
        if row["dual_replay_max_abs_drift_real_scores"] > 1e-6:
            raise ValueError(f"Frozen {row['model']} failed the unchanged real-score replay")
    frequency = next(row for row in rows if row["task"] == UCI and row["model"] == FREQUENCY)
    old_freq = locked_scores(V1_PROJECT / frequency["scores"], frequency["scores_sha256"]).set_index("event_id")
    dual_scores = pd.DataFrame({"event_id": context.dual.event_id, "final_score": old_freq.loc[
        context.dual.anchor_event_id, "final_score"].to_numpy()})
    val = old_freq.loc[context.keys.event_id.iloc[context.train:]].reset_index()[["event_id", "final_score"]]
    # A source-only statistic returns exactly the anchor's score at the same cutoff.
    if not np.array_equal(context.keys.set_index("event_id").loc[context.dual.anchor_event_id,
                               ["user_id", "timestamp", "score_time"]], context.dual[["user_id","timestamp","score_time"]]):
        raise ValueError("Dual-Matched frequency proof requires the same source and cutoff")
    frequency["metrics"].update(context.edge(pd.concat([val, dual_scores], ignore_index=True), primary=False))
    return scores


def resources(job, receipt):
    peak = load_json(job / "launch.json")["peak_sampled_system_ram_gib"]
    if peak >= 24 or receipt["peak_vram_allocated_gib"] >= 6.3:
        raise ValueError(f"Validation exceeded the configured hardware budget: {job}")
    return {key: receipt[key] for key in ("seconds", "peak_vram_allocated_gib", "peak_vram_reserved_gib",
                                         "epoch_seconds", "inference_events_per_second") if key in receipt} | {
        "peak_sampled_system_ram_gib": peak,
    }


def warm_summary(scores, context, task):
    keys, n, source, dest = (
        (context.keys, context.train, context.counts, context.counts) if task == UCI else
        (context.source[task][0], context.source[task][1], *context.source[task][-2:])
    )
    v = keys.iloc[n:]
    warm = (v.user_id.map(source).fillna(0) >= 2) & (v.item_id.map(dest).fillna(0) >= 2)
    data = scores.set_index("event_id").loc[v.loc[warm, "event_id"]]
    subset = data.loc[(data[["aS", "aA", "aT"]] > 0).all(axis=1), "r_it"].to_numpy(dtype=float)
    if not len(subset):
        raise ValueError("No warm, three-channel observations")
    return {
        "observations": len(subset),
        "median_reliability": float(np.median(subset)),
        "temporal_weight_median": float(np.median(subset / (2 + subset))),
        "at_full_reliability_fraction": float(np.mean(subset == 1.0)),
    }


def gru_weight_delta(path, mode):
    # Rebuild the identical CPU initialization without changing report RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        initial = TRMCGADModel(in_dim=3, mode=mode).state_dict()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)["model"]
    return max(float((weights - initial[name]).abs().max())
               for name, weights in checkpoint.items() if name.startswith("temporal_gru."))


def new_records(context):
    for epochs in (1, 3):
        for mode, scaled, name in INTERVENTIONS:
            job = V2_ROOT / "runs" / UCI / f"{name}_e{epochs}"
            run = job / "run"
            verify_isolation(job / "isolation.json")
            receipt = load_json(run / "completion.json")
            publish(run, run, receipt)
            path = run / "scores.parquet"
            scores = locked_scores(path, receipt["scores_sha256"])
            yield {
                "task": UCI, "model": mode, "version": "v2.0", "reliability": "q75" if scaled else "unscaled",
                "epochs": epochs, "seed": SEED, "metrics": context.edge(scores),
                "scores": path.relative_to(V1_PROJECT).as_posix(), "scores_sha256": receipt["scores_sha256"],
                "checkpoint_sha256": receipt["files_sha256"]["last.pt"],
                "max_abs_gru_weight_delta_from_init": gru_weight_delta(run / "last.pt", mode),
                "training_reference": receipt["reliability"], "epoch_diagnostics": receipt["epoch_diagnostics"],
                "warm_weight": warm_summary(scores, context, UCI) if mode == "M4" else None,
                **resources(job, receipt),
            }
    for task in ("reddit_state_change", "bitcoin_otc_real"):
        job = V2_ROOT / "runs" / task / "M4_q75_e1"
        run = job / "M4"
        verify_isolation(job / "isolation.json")
        receipt = load_json(run / "completion.json")
        publish(run, run, receipt)
        path = run / "scores.parquet"
        scores = locked_scores(path, receipt["scores_sha256"])
        metrics = evaluate(scores, context.source_tasks(task))
        yield {
            "task": task, "model": "M4", "version": "v2.0", "reliability": "q75",
            "epochs": 1, "seed": SEED, "metrics": metrics,
            "scores": path.relative_to(V1_PROJECT).as_posix(), "scores_sha256": receipt["scores_sha256"],
            "checkpoint_sha256": receipt["files_sha256"]["last.pt"],
            "training_reference": load_json(run / "reliability_stats.json"),
            "warm_weight": warm_summary(scores, context, task),
            **resources(job, {**receipt, **load_json(run / "resource.json")}),
        }


def row_label(row):
    if row["version"] == "reference":
        return row["model"]
    label = f"{row['model']} {row['version']}"
    if row["version"] == "v2.0":
        if row["model"] == "M4":
            label += f" {row['reliability']}"
        label += f" ({row['epochs']} ep)"
    return label


def comparison(records):
    for task, variant, track_label in TRACKS:
        rows = [row for row in records if row["task"] == task and variant in row["metrics"]]
        by_auc = sorted(rows, key=lambda r: (-r["metrics"][variant]["auroc"], row_label(r)))
        by_ap = sorted(rows, key=lambda r: (-r["metrics"][variant]["ap"], row_label(r)))
        aucs = sorted({r["metrics"][variant]["auroc"] for r in by_auc}, reverse=True)
        aps = sorted({r["metrics"][variant]["ap"] for r in by_ap}, reverse=True)
        for row in by_auc:
            metrics = row["metrics"][variant]
            yield {"track": track_label, "task": task, "cohort": variant, "method": row_label(row),
                   "auroc_rank": aucs.index(metrics["auroc"]) + 1, "ap_rank": aps.index(metrics["ap"]) + 1, **metrics}


def paired_delta(context, reference, variant, *, repeats=1000):
    cohort = context.dual
    lookup = (reference.set_index("event_id"), variant.set_index("event_id"))
    ids = pd.concat([cohort.anchor_event_id, cohort.event_id])
    scores = [r.loc[ids, "final_score"].to_numpy().reshape(2, -1) for r in lookup]
    groups = [np.asarray(pos) for pos in cohort.groupby("score_time").indices.values()]
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(repeats):
        pos = np.concatenate([groups[idx] for idx in rng.integers(0, len(groups), size=len(groups))])
        outcomes = np.r_[np.zeros(len(pos)), np.ones(len(pos))]
        old, new = [matrix[:, pos].ravel() for matrix in scores]
        draws.append([roc_auc_score(outcomes, new) - roc_auc_score(outcomes, old),
                      average_precision_score(outcomes, new) - average_precision_score(outcomes, old)])
    lo, hi = np.quantile(draws, (.025, .975), axis=0)
    return {"blocks": len(groups), "repeats": repeats, "auroc_interval": [lo[0], hi[0]], "ap_interval": [lo[1], hi[1]]}


def run():
    context = LockedValidation()
    records = list(existing())
    original_dual = add_dual(records, context)
    records.extend(new_records(context))
    source_orig = [row for row in records if row["version"] == "v1.3" and row["model"] == "M4"]
    for row in source_orig:
        data = locked_scores(V1_PROJECT / row["scores"], row["scores_sha256"])
        row["warm_weight"] = warm_summary(data, context, row["task"])
    deltas = {}
    for row in (r for r in records if r["task"] == UCI and r["version"] == "v2.0" and r["model"] == "M4"):
        new = locked_scores(V1_PROJECT / row["scores"], row["scores_sha256"])
        deltas[row_label(row)] = paired_delta(context, original_dual, new)
    table = list(comparison(records))
    payload = {
        "split": "validation", "seed": SEED, "matches": len(context.dual),
        "queries_sha256": {k: sha256(p) for k, p in INPUT_FILES.items()},
        "v1_validation_registry_sha256": sha256(V1_RESULTS / "val_results_registry.json"),
        "dual_m4_delta_block_bootstrap_95pct": deltas,
        "records": records,
        "standings": table,
    }
    write_json(REGISTRY, payload)
    with (V2_ROOT / "validation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in table for key in row)))
        writer.writeheader()
        writer.writerows(table)
    render_report(payload)
    print(f"Published {len(table)} validation leaderboard rows at {REGISTRY}", flush=True)


def render_report(payload):
    lines = [
        "# TRMC-GAD v2.0 单种子验证结果", "",
        "seed=42。Uniform-Seen 与 Source-Matched 使用各自的完整验证窗口。Dual-Matched 使用同一批 433 个锚点及其查询，阳性基率为 0.5。",
        "六种外部方法为 v1.3 冻结权重下的同协议本地因果适配。Dual-Matched 由这些权重只读复放得到。",
        "UCI 的 v2.0 运行均使用 8 个历史邻居和因果负队列。unscaled 保留原可靠性公式，q75 使用训练期有效样本分位数。3 epoch 仅作收敛对照。",
        "M3 v1.3 的原始冻结评分未包含 Dual-Matched 查询。Dual-Matched 组的 M3 对照使用 v2.0。", "",
        "## Val AUROC / AP 排行榜", "",
    ]
    for _, _, track in TRACKS:
        lines.extend([f"### {track}", "",
                      "| AUROC 排名 | AP 排名 | 方法 | AUROC | AP | Warm AUROC | Cold AUROC | 覆盖率 |",
                      "|---:|---:|---|---:|---:|---:|---:|---:|"])
        for row in (r for r in payload["standings"] if r["track"] == track):
            vals = ["—" if row.get(key) is None else f"{row[key]:.6f}" for key in (
                "auroc", "ap", "warm_auroc", "cold_auroc", "temporal_coverage")]
            lines.append(f"| {row['auroc_rank']} | {row['ap_rank']} | {row['method']} | " + " | ".join(vals) + " |")
        lines.append("")
    lines.extend(["## Dual-Matched 上 M4 相对 v1.3 的配对分块重采样", "",
                  "95% 区间按因果块重采样，同一锚点的真实边与注入边同时入样。区间仅描述当前种子与验证窗口。两端匹配控制活动度分桶，桶内仍允许差异。", "",
                  "| 方法 | ΔAUROC 区间 | ΔAP 区间 |", "|---|---:|---:|"])
    for label, row in payload["dual_m4_delta_block_bootstrap_95pct"].items():
        auc, ap = (f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in (row["auroc_interval"], row["ap_interval"]))
        lines.append(f"| {label} | {auc} | {ap} |")
    lines.extend(["", "## 可靠性权重", "",
                  "时序权重为三通道均可用的 warm 真实验证事件上 r/(2+r) 的中位数。计数沿用既有分层标准。", "",
                  "| 数据轨 | 方法 | 训练 r_ref | 拟合样本 | 验证 r 中位数 | 时序权重中位数 |",
                  "|---|---|---:|---:|---:|---:|"])
    for row in (r for r in payload["records"] if r.get("warm_weight")):
        ref = row.get("training_reference", {})
        weight = row["warm_weight"]
        r_ref = f"{ref['r_ref']:.6f}" if ref.get("r_ref") is not None else "—"
        lines.append(f"| {LABELS[row['task']]} | {row_label(row)} | {r_ref} | {ref.get('reference_observations') or '—'} | "
                     f"{weight['median_reliability']:.3%} | {weight['temporal_weight_median']:.3%} |")
    lines.extend(["", "## UCI 每轮对比损失与梯度", "",
                  "| 方法 | Epoch | 活跃边 | 队列峰值 | 平均 loss_T | GRU 梯度最大绝对值 | GRU 最终权重最大变化 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in payload["records"]:
        for epoch in row.get("epoch_diagnostics", ()):
            lines.append(f"| {row_label(row)} | {epoch['epoch']} | {epoch['active_temporal_rows']} | "
                         f"{epoch['queue_peak']} | {epoch['mean_loss_T']:.6f} | {epoch['max_temporal_grad']:.6f} | "
                         f"{row['max_abs_gru_weight_delta_from_init']:.6f} |")
    lines.append("")
    (V2_ROOT / "validation_comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
