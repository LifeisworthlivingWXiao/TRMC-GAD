"""Independently recompute Round 5B from hash-bound Train/Validation evidence."""
from pathlib import Path
from statistics import fmean, stdev
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_source import load_json
from scripts.round5_ablation_pair import COHORTS, OUT, REF
from src.utils.atomic_state import write_json
from src.utils.metrics import compute_auroc, compute_average_precision

SEEDS = (42, 43, 44)
PAIRS = {
    "e00 / TRMC-Rel": "e00_control",
    "R1 (beta=8)": "r1_novel_stratified",
    "R2 / F5-07 retired": "r2_familiarity_dropout",
    "Matched-Only": "e03_matched_only",
    "Uniform-Only": "e02_uniform_only",
    "e00 w/o direct prefix": "e04_no_direct_prefix",
    "e00 w/o all explicit pair history": "e04b_no_all_explicit",
    "e00 w/o conditioned aggregation": "e05_no_conditioned_attention",
}
TADDY_CONTEXT = "uci_message_injected"
ALIGNED = REF / "aligned"
REPORT = OUT / "checkpoint_b"


def require_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Raw evidence hash mismatch: {path}")


def join_scores(labels, scores, column):
    joined = labels[["event_id", "target"]].merge(
        scores[["event_id", column]], on="event_id", how="left", validate="one_to_one"
    )
    if joined[column].isna().any() or not np.isfinite(joined[column]).all():
        raise ValueError("Val labels lack finite one-to-one raw prediction matches")
    return joined.target.to_numpy(), joined[column].to_numpy(dtype=float)


def recompute(labels, scores, column, reference):
    y, s = join_scores(labels, scores, column)
    outcome = {"auroc": float(compute_auroc(y, s)),
               "ap": float(compute_average_precision(y, s)),
               "rows": len(y), "positives": int(y.sum())}
    for name in ("rows", "positives"):
        if outcome[name] != reference[name]:
            raise ValueError(f"Published evaluation inventory drift: {name}")
    outcome["max_abs_error"] = max(abs(outcome[k] - reference[k]) for k in ("auroc", "ap"))
    if outcome["max_abs_error"] > 1e-12:
        raise ValueError(f"Independent metric error: {outcome}")
    return outcome


def pair_rows():
    labels = {cohort: pd.read_parquet(ALIGNED / file) for cohort, file in COHORTS.items()}
    expected = load_json(REF / "seed42/input/job.json")["inputs"]["queries.parquet"]
    aligned = [load_json(ALIGNED / f"seed{s}_val_metrics.json") for s in SEEDS]
    for record in aligned:
        for item in record["labels"]:
            if item["task"] == TADDY_CONTEXT:
                require_hash(ALIGNED / Path(item["path"]).name, item["sha256"])
    rows = []
    for model, key in PAIRS.items():
        for seed in SEEDS:
            folder = OUT / key / f"seed{seed}"
            path = folder / "pair.parquet"
            record = load_json(folder / f"{key}_metrics.json")
            if record["staged_queries_sha256"] != expected or not record["validation_only"] or record["test_access"]:
                raise ValueError(f"Wrong evaluation protocol: {folder}")
            digest = load_json(folder / "worker_receipt.json")["files_sha256"][path.name]
            require_hash(path, digest)
            scores = pd.read_parquet(path)
            for cohort, frame in labels.items():
                rows.append({"model": model, "seed": seed, "cohort": cohort, "statistic": "3-seed",
                             "scores_sha256": digest,
                             **recompute(frame, scores, "pair", record["metrics"][cohort])})

    for seed, record in zip(SEEDS, aligned, strict=True):
        art = next(item for item in record["scores"] if item["task"] == TADDY_CONTEXT)
        path = ALIGNED / art["path"]
        require_hash(path, art["sha256"])
        scores = pd.read_parquet(path)
        references = {r["cohort"]: r for r in record["rows"]
                      if r["task"] == TADDY_CONTEXT and r["model"] == "TADDY"}
        for cohort, frame in labels.items():
            taddy_cohort = cohort + "_paired" if cohort.startswith("dual_matched") else cohort
            rows.append({"model": "TADDY (local causal adaptation)", "seed": seed, "cohort": cohort,
                         "statistic": "3-seed", "scores_sha256": art["sha256"],
                         **recompute(frame, scores, "TADDY", references[taddy_cohort])})

    e01 = OUT / "e01"
    receipt = load_json(e01 / "receipt.json")
    art = next(a for a in receipt["artifacts"] if a["task"] == TADDY_CONTEXT)
    path = e01 / art["path"]
    require_hash(path, art["sha256"])
    require_hash(e01 / "e01_metrics.json", receipt["metrics_sha256"])
    scores = pd.read_parquet(path)
    metric_rows = load_json(e01 / "e01_metrics.json")["rows"]
    for model, column in (
        ("Pair-History-Only", "E01_pair_history"),
        ("Topology-Only", "E01_topology"),
        ("History+Topology", "E01_pair_plus_topology"),
    ):
        references = {r["cohort"]: r for r in metric_rows
                      if r["task"] == TADDY_CONTEXT and r["model"] == column}
        for cohort, frame in labels.items():
            rows.append({"model": model, "seed": 42, "cohort": cohort,
                         "statistic": "deterministic, one reference", "scores_sha256": art["sha256"],
                         **recompute(frame, scores, column, references[cohort])})
    return pd.DataFrame(rows)


def describe(table, group):
    output = []
    for key, rows in table.groupby(group, sort=False):
        item = dict(zip(group, key if isinstance(key, tuple) else (key,), strict=True))
        item["n"] = len(rows)
        for field in ("auroc", "ap"):
            item[field + "_mean"] = fmean(rows[field])
            item[field + "_sd"] = stdev(rows[field]) if len(rows) > 1 else None
        output.append(item)
    return pd.DataFrame(output)


def table_markdown(summary, model_column, headings, groups):
    text = ["| " + " | ".join(headings) + " |",
            "|" + "|".join("---" for _ in headings) + "|"]
    for model, grouped in summary.groupby(model_column, sort=False):
        row = [model, str(grouped.n.iloc[0])]
        for field, value in groups:
            point = grouped.loc[grouped[field] == value].iloc[0]
            def fmt(metric):
                mean, sd = point[f"{metric}_mean"], point[f"{metric}_sd"]
                return f"{mean:.6f}" if pd.isna(sd) else f"{mean:.6f} ± {sd:.6f}"
            row.append(f"{fmt('auroc')} / {fmt('ap')}")
        text.append("| " + " | ".join(row) + " |")
    return "\n".join(text)


def conditioned_check():
    folders = [OUT / key / "seed42" for key in ("r1_novel_stratified", "r1_no_conditioned")]
    runs = []
    for folder, expected_flag in zip(folders, (True, False), strict=True):
        job = load_json(folder / "input/job.json")
        if job["conditioned_attention"] is not expected_flag or job["novel_beta"] != 8 or job["familiarity_dropout"]:
            raise ValueError("R1 conditioned control is not a single intervention")
        digest = load_json(folder / "worker_receipt.json")["files_sha256"]["pair.parquet"]
        require_hash(folder / "pair.parquet", digest)
        runs.append((job, pd.read_parquet(folder / "pair.parquet"), digest,
                     load_json(folder / f"{folder.parent.name}_metrics.json")))
    config_0, config_1 = (dict(run[0]) for run in runs)
    config_0.pop("conditioned_attention")
    config_1.pop("conditioned_attention")
    if config_0 != config_1:
        raise ValueError("Conditioned R1 controls disagree on another job setting")
    full = runs[0][1].set_index("event_id", verify_integrity=True).sort_index()
    simple = runs[1][1].set_index("event_id", verify_integrity=True).sort_index()
    if not full.index.equals(simple.index):
        raise ValueError("R1 intervention score inventories differ")
    differences = (full.pair.astype(float) - simple.pair.astype(float)).abs()
    detail = {}
    for cohort, fname in COHORTS.items():
        labels = pd.read_parquet(ALIGNED / fname)
        detail[cohort] = {
            "on": recompute(labels, runs[0][1], "pair", runs[0][3]["metrics"][cohort]),
            "off": recompute(labels, runs[1][1], "pair", runs[1][3]["metrics"][cohort]),
            "max_abs_score_delta": float(differences.loc[labels.event_id].max()),
        }
    return {
        "seed": 42,
        "control": "same-seed single-switch retraining, not fixed-weight inference",
        "score_count": len(differences),
        "max_abs_score_delta": float(differences.max()),
        "exact_score_match": bool((differences == 0).all()),
        "on_sha256": runs[0][2], "off_sha256": runs[1][2],
        "cohorts": detail,
    }


def source_and_bitcoin_check():
    rows = []
    for task in ("reddit_state_change", "bitcoin_otc_real"):
        path = ALIGNED / f"{task}_val_labels.parquet"
        labels = pd.read_parquet(path)
        for seed in SEEDS:
            record = load_json(ALIGNED / f"seed{seed}_val_metrics.json")
            label = next(x for x in record["labels"] if x["task"] == task and x["cohort"] == "val")
            art = next(x for x in record["scores"] if x["task"] == task)
            require_hash(path, label["sha256"])
            score_path = ALIGNED / art["path"]
            require_hash(score_path, art["sha256"])
            column = "v2.2 Round 4 pure pair"
            metrics = next(x for x in record["rows"] if x["task"] == task and x["model"] == column)
            rows.append({"task": task, "model": "TRMC-Node", "seed": seed,
                         "scoring_mode": "source_node", "score_sha256": art["sha256"],
                         **recompute(labels, pd.read_parquet(score_path), column, metrics)})
        if task == "bitcoin_otc_real":
            for kind in ("weighted", "equal"):
                for seed in SEEDS:
                    folder = OUT / f"e06_bitcoin_{kind}" / f"seed{seed}"
                    score_path = folder / "edge.parquet"
                    receipt = load_json(folder / "worker_receipt.json")
                    metrics = load_json(folder / "e06_metrics.json")["metrics"]
                    digest = receipt["files_sha256"][score_path.name]
                    require_hash(score_path, digest)
                    rows.append({"task": task, "model": "E06 " + kind, "seed": seed,
                                 "scoring_mode": "edge_pair", "score_sha256": digest,
                                 **recompute(labels, pd.read_parquet(score_path), "final_score", metrics)})
    return pd.DataFrame(rows)


def e06_rows(packaged=False):
    rows = []
    task = "reddit_state_change"
    labels = pd.read_parquet(ALIGNED / f"{task}_val_labels.parquet")
    for variant in ("weighted", "equal"):
        for seed in SEEDS:
            folder = OUT / "e06_streamed" / task / variant / f"seed{seed}"
            path = folder / "edge.parquet"
            worker = load_json(folder / "worker_receipt.json")
            pub = load_json(folder / "e06_metrics.json")
            isolation = load_json(folder / "isolation.json")
            if (pub["scoring_mode"] != "edge_pair" or pub["attribute_protocol"] != "source_last_committed_event"
                or not worker["bipartite"] or pub["test_access"] or not pub["validation_only"]
                or not isolation or set(isolation.values()) != {"access_denied"}):
                raise ValueError(f"Unsafe E06 worker configuration: {folder}")
            digest = worker["files_sha256"]["edge.parquet"]
            require_hash(path, digest)
            job = load_json(folder / "input/job.json")
            frozen = load_json(REF / "source_inputs" / task / "receipt.json")
            if worker["input_sha256"] != job["inputs"] or job["inputs"] != frozen["inputs"]:
                raise ValueError("E06 input provenance drift")
            if not packaged:
                for name, expected in job["inputs"].items():
                    require_hash(folder / "input" / name, expected)
            memory = worker["memory"]
            if (memory["process_peak_rss_gib"] > 4.5 or memory["delta_ram_gib"] > 4
                or memory["minimum_available_ram_gib"] < 2.5 or max(worker["allocated_gib"], worker["reserved_gib"]) >= 3.5):
                raise ValueError("E06 resource gate exceeded")
            rows.append({"variant": variant, "seed": seed, "scores_sha256": digest,
                         **recompute(labels, pd.read_parquet(path), "final_score", pub["metrics"]),
                         **memory, "allocated_gib": worker["allocated_gib"], "reserved_gib": worker["reserved_gib"],
                         "seconds": worker["seconds"]})
    return pd.DataFrame(rows)


def main():
    # Previous Checkpoint B tables remain the historical receipt.
    report = REPORT.with_name("checkpoint_b_review")
    report.mkdir(exist_ok=True)
    neural = pair_rows()
    summary = describe(neural, ["model", "cohort", "statistic"])
    neural.to_csv(report / "uci_per_seed_recomputed.csv", index=False)
    summary.to_csv(report / "uci_comparison.csv", index=False)
    names = ("Uniform", "Source-Matched", "Dual-Matched", "Novel anchor (193 pairs)")
    md = table_markdown(summary, "model", ("Model", "Runs", *names),
                        [("cohort", cohort) for cohort in COHORTS])
    (report / "uci_comparison.md").write_text(
        "# Relative anomaly diagnosis on the frozen UCI validation cohorts\n\n" + md
        + "\n\nEach cell shows AUROC / AP. SD is sample SD across seeds 42–44. "
        "All three E01 rows are deterministic single references. Novel refers to the real anchor pair."
        " Neither seed spread nor rankings establish significance.\n", encoding="utf-8"
    )
    write_json(report / "r1_conditioned_comparison.json", conditioned_check())
    source = source_and_bitcoin_check()
    source.to_csv(report / "source_and_bitcoin_e06_per_seed.csv", index=False)
    describe(source, ["task", "scoring_mode", "model"]).to_csv(
        report / "source_and_bitcoin_e06_summary.csv", index=False
    )
    if "--uci-only" in sys.argv:
        return
    e06 = e06_rows(packaged="--packaged" in sys.argv)
    e06.to_csv(report / "reddit_e06_per_seed_recomputed.csv", index=False)
    weights, equal = (e06[e06.variant == v].set_index("seed")[["auroc", "ap"]] for v in ("weighted", "equal"))
    delta = (weights - equal).assign(variant="Q75 minus equal").reset_index()
    e06["variant"] = e06["variant"].map({"weighted": "Q75", "equal": "Equal"})
    delta.to_csv(report / "reddit_e06_paired_deltas.csv", index=False)
    summary = describe(pd.concat([e06, delta], ignore_index=True), ["variant"])
    summary.to_csv(report / "reddit_e06_summary.csv", index=False)
    write_json(report / "independent_recompute.json", {
        "UCI_cohort_model_seed_rows": len(neural),
        "Reddit_E06_runs": len(e06),
        "source_and_bitcoin_comparison_runs": len(source),
        "maximum_abs_error": float(max(neural.max_abs_error.max(), e06.max_abs_error.max(),
                                       source.max_abs_error.max())),
        "split": "validation",
        "test_access": False,
    })


if __name__ == "__main__":
    main()

