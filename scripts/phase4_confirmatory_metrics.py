"""One-time MathOverflow Phase 4 evaluation. Can re-audit frozen scores without training."""
from pathlib import Path
from statistics import fmean, stdev
import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.base_temporal import pre_event_block_ranges
from src.data.phase4_mathoverflow_matcher import (
    BLOCK_ROWS, COUNT, CUTOFF, GAP, diagnostics, query_tables,
)
from src.utils.atomic_state import read_json, write_json
from src.utils.confirmatory_bootstrap import SCALES, SEED, REPLICATES, paired_intervals
from src.utils.metrics import compute_average_precision, compute_auroc

CORE_COHORTS = ("uniform", "source_matched", "dual_matched")
CPU_MODELS = ("Pair-History-Only", "SimpleCount")
MODELS = ("e00", "R1", "Uniform-Only", "Matched-Only", *CPU_MODELS, "TADDY")
SEEDS = (42, 43, 44, 45, 46)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_specs():
    return [(model, seed) for model in MODELS
            for seed in ((None,) if model in CPU_MODELS else SEEDS)]


def run_key(model, seed):
    return f"{model}__{'deterministic' if seed is None else seed}"


def assert_sha(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen artifact hash mismatch: {path}")


def load_frozen(folder, *, preview=False):
    half = "development" if preview else "confirmatory"
    staged = folder / "staged"
    manifest = read_json(folder / "input_manifest.json")
    if manifest["scope"] != half:
        raise PermissionError("Evaluator stage has the wrong release scope")
    for file, digest in manifest["files_sha256"].items():
        assert_sha(folder / file, digest)
    events = pd.read_parquet(staged / "events.parquet")
    queries = pd.read_parquet(folder / "evaluator_private/query_keys.parquet")
    anchors = pd.read_parquet(folder / "evaluator_private/sampled_anchors.parquet").event_id.to_numpy()
    train = manifest["train_events"]
    times = events.timestamp.to_numpy()
    if preview and times.max() >= CUTOFF:
        raise PermissionError("Development verification attempted to access the confirmation window")
    if not preview and (times[train - 1] >= CUTOFF or times[train] < CUTOFF):
        raise ValueError("Timeline disagrees with the approved fixed UTC cutoff")
    return events, queries, anchors, train


def replay_covariates(events, queries, anchors, train):
    """Independent history replay. Query rows join to pre-commit state and never update it."""
    index = events.set_index("event_id", verify_integrity=True)
    seen = {}
    last = {}
    pairs = set()
    chosen = set(anchors.tolist())
    selected = {t: list(g.itertuples(index=False)) for t, g in queries.groupby("score_time")}
    t = events.timestamp.to_numpy()
    splits = np.where(np.arange(len(t)) < train, "train", "val")
    counts = 0
    eval_blocks = 0
    records = []

    def pair(u, v):
        return int(min(u, v)), int(max(u, v))

    def snapshot(u, v, cutoff):
        if u not in seen or v not in seen:
            raise ValueError("Unseen endpoint in frozen candidate")
        return seen[u], seen[v], int(cutoff) - last[u], int(cutoff) - last[v]

    for a, b in pre_event_block_ranges(t, splits, BLOCK_ROWS):
        block = events.iloc[a:b]
        if a >= train:
            cutoff = int(t[a])
            for row in block.itertuples(index=False):
                if row.event_id in chosen and row.user_id in seen and row.item_id in seen:
                    counts += 1
            for candidate in selected.pop(cutoff, ()):
                real = index.loc[candidate.anchor_event_id]
                u, v = int(real.user_id), int(real.item_id)
                x, y = int(candidate.user_id), int(candidate.item_id)
                if candidate.anchor_event_id not in chosen or candidate.anchor_event_id not in set(block.event_id):
                    raise ValueError("An evaluation anchor escaped the block or sample")
                if int(real.timestamp) != candidate.timestamp or x == y or pair(x, y) in pairs:
                    raise ValueError("Invalid replacement event")
                if candidate.variant != "uniform" and u != x:
                    raise ValueError("A source-fixed candidate changed source")
                a0, a1, a2, a3 = snapshot(u, v, cutoff)
                b0, b1, b2, b3 = snapshot(x, y, cutoff)
                if min(a2, a3, b2, b3) <= 0 or a3 != candidate.anchor_gap_seconds or b3 != candidate.candidate_gap_seconds:
                    raise ValueError("Published history and recorded pair covariates differ")
                novel = pair(u, v) not in pairs
                if bool(candidate.strict_dual_novel) != novel:
                    raise ValueError("Recorded strict dual novelty differs")
                if candidate.variant in ("dual_matched", "legacy_bins"):
                    if not 0 <= candidate.relaxation <= 2:
                        raise ValueError("Invalid frozen count-bin relaxation")
                    if candidate.variant == "dual_matched" and np.diff(np.searchsorted(GAP, [a3, b3], side="right"))[0]:
                        raise ValueError("Extended dormancy bin changed")
                    if abs(int(np.diff(np.searchsorted(COUNT, [a1, b1], side="right"))[0])) > candidate.relaxation:
                        raise ValueError("Frozen count-bin distance exceeded")
                    if max(a3 + 60, b3 + 60) / min(a3 + 60, b3 + 60) > 2 + 1e-12:
                        raise ValueError("Frozen gap-ratio cap exceeded")
                k = ("source_count", "destination_count", "source_gap_seconds", "destination_gap_seconds")
                records.append({"anchor_event_id": candidate.anchor_event_id, "event_id": candidate.event_id,
                                "variant": candidate.variant, "atomic_block": eval_blocks,
                                "strict_dual_novel": novel,
                                **dict(zip(("real_" + name for name in k), (a0, a1, a2, a3), strict=True)),
                                **dict(zip(("candidate_" + name for name in k), (b0, b1, b2, b3), strict=True))})
            eval_blocks += 1
        for row in block.itertuples(index=False):
            x, y, timestamp = int(row.user_id), int(row.item_id), int(row.timestamp)
            seen[x] = seen.get(x, 0) + 1
            seen[y] = seen.get(y, 0) + 1
            last[x] = last[y] = timestamp
            pairs.add(pair(x, y))
    if selected or len(records) != len(queries):
        raise ValueError("Independent replay missed candidate keys")
    cols = ["anchor_event_id", "event_id", "variant", "atomic_block", "strict_dual_novel"]
    return pd.DataFrame(records, columns=(list(records[0]) if records else cols)), counts, eval_blocks


def strata(covariates):
    tables = {name: part.sort_values("anchor_event_id", kind="stable").reset_index(drop=True)
              for name, part in covariates.groupby("variant")}
    dual = tables["dual_matched"]
    tables["strict_dual_novel"] = dual[dual.strict_dual_novel]
    legacy = tables["legacy_bins"]
    tables["legacy_strict_dual_novel"] = legacy[legacy.strict_dual_novel]
    common_ids = set.intersection(*(set(tables[k].anchor_event_id) for k in CORE_COHORTS))
    for name in CORE_COHORTS:
        source = tables[name]
        tables["common_" + name] = source[source.anchor_event_id.isin(common_ids)]
    return tables


def summarize_matching(cov, queries, anchors, n1):
    by = {name: q for name, q in queries.groupby("variant")}
    dual = by.get("dual_matched", queries.iloc[:0])
    n0, n2, n3 = len(anchors), len(dual), int(dual.strict_dual_novel.sum())
    cat = {str(j): int((dual.relaxation == j).sum()) for j in range(3)}
    uniform = cov[cov.variant == "uniform"].set_index("anchor_event_id", verify_integrity=True)
    recency = {}
    balances = []
    for key, table in strata(cov).items():
        if table.empty:
            continue
        for field in ("source_count", "destination_count", "source_gap_seconds", "destination_gap_seconds"):
            x0 = table["real_" + field].to_numpy(dtype=float)
            y0 = table["candidate_" + field].to_numpy(dtype=float)
            x, y = np.log1p(x0), np.log1p(y0)
            pooled_sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2) if len(x) > 1 else 0
            diff = y.mean() - x.mean()
            balances.append({"cohort": key, "feature": field, "pairs": len(table),
                             "real_median": float(np.median(x0)), "candidate_median": float(np.median(y0)),
                             "real_log1p_mean": float(x.mean()), "candidate_log1p_mean": float(y.mean()),
                             "log1p_smd_candidate_minus_real": float(diff / pooled_sd) if pooled_sd else
                             (0.0 if not diff else None)})
        if key in ("dual_matched", "strict_dual_novel"):
            matched = table.candidate_destination_gap_seconds.to_numpy()
            real = table.real_destination_gap_seconds.to_numpy()
            control = uniform.loc[table.anchor_event_id].candidate_destination_gap_seconds.to_numpy()
            recency[key] = {"pairs": len(table), "real_days": float(np.median(real) / 86400),
                            "uniform_days": float(np.median(control) / 86400),
                            "matched_days": float(np.median(matched) / 86400),
                            "matched_real_median_ratio_60s_smoothing": float(
                                (np.median(matched) + 60) / (np.median(real) + 60)),
                            "p90_absolute_paired_log_ratio": float(
                                np.quantile(np.abs(np.log((matched + 60) / (real + 60))), .9))}
    return {"n0_sampled_nonself_anchors": n0, "n1_both_endpoints_seen": n1,
            "n2_extended_matches": n2, "n3_strict_dual_novel": n3,
            "coverage": n2 / n0, "coverage_vs_seen": n2 / n1 if n1 else None,
            "cohort_counts": {k: len(v) for k, v in by.items()},
            "matching_relaxation": dict(cat, unmatched=n0 - n2),
            "primary_eligibility": bool(n2 / n0 >= .50 and n3 >= 200),
            "destination_gap_on_same_anchors": recency, "covariate_balance": balances}


def paired_keys(table):
    if not table.anchor_event_id.is_unique or not table.event_id.is_unique:
        raise ValueError("Nonunique paired cohort keys")
    rows = len(table)
    ids = np.r_[table.anchor_event_id.to_numpy(), table.event_id.to_numpy()]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Anchor and query identities overlap")
    labels = np.r_[np.zeros(rows, dtype=np.int8), np.ones(rows, dtype=np.int8)]
    blocks = np.tile(table.atomic_block.to_numpy(dtype=np.int64), 2)
    return ids, labels, blocks


def metrics_primary(ids, target, scores):
    values = scores.set_index("event_id", verify_integrity=True).loc[ids, "final_score"].to_numpy(dtype=float)
    return {"auroc": compute_auroc(target, values), "ap": compute_average_precision(target, values),
            "positive_rate": float(target.mean())}


def metrics_independent(ids, target, scores):
    keys = pd.DataFrame({"event_id": ids, "target": target})
    joined = keys.merge(scores, on="event_id", how="left", sort=False, validate="one_to_one")
    if not np.array_equal(joined.event_id.to_numpy(), ids) or joined.final_score.isna().any():
        raise ValueError("Independent join is incomplete or reordered")
    y, s = joined.target.to_numpy(), joined.final_score.to_numpy(dtype=float)
    roc, ap = float(roc_auc_score(y, s)), float(average_precision_score(y, s))

    n = int(y.sum())
    roc_rank = (rankdata(s)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    order = np.argsort(-s, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(y) - 1]
    tp = np.cumsum(y[order])[ends]
    ap_rank = float(np.sum(np.diff(np.r_[0, tp]) / n * (tp / (ends + 1))))
    return {"auroc": roc, "ap": ap, "positive_rate": n / len(y)}, max(abs(roc - roc_rank), abs(ap - ap_rank))


def cases_for(folder, preview):
    specs = [(m, None if m in CPU_MODELS else 42) for m in MODELS] if preview else run_specs()
    for model, seed in specs:
        d = folder / "runs" / run_key(model, seed)
        receipt = read_json(d / "worker.json")
        if receipt["model"] != model or receipt["seed"] != seed:
            raise ValueError("Wrong worker receipt for archived run")
        path = d / "scores.parquet"
        assert_sha(path, receipt["scores_sha256"])
        scores = pd.read_parquet(path)
        if not scores.event_id.is_unique or not np.isfinite(scores.final_score).all():
            raise ValueError("Invalid archived score inventory")
        yield model, seed, scores


def compare_matching(frozen, independent, generated):
    """Exact matching diagnostics cross-check between the locked matcher and independent topology replay."""
    if frozen != independent:
        raise ValueError("Independent coverage or balance differs from released values")
    for key, values in independent["destination_gap_on_same_anchors"].items():
        matcher_key = "all_matched" if key == "dual_matched" else key
        canonical = generated[matcher_key]["median_destination_gap_days"]
        for kind in ("real", "uniform", "matched"):
            if canonical[kind] != values[kind + "_days"]:
                raise ValueError("Independent matched median differs")


def interaction(tables, scores, seed_values, total_blocks, *, scale):
    """Shared draws on common anchors; (matched-trained minus uniform-trained) Dual minus Uniform."""
    inputs = []
    for name in ("common_uniform", "common_dual_matched"):
        ids, targets, blocks = paired_keys(tables[name])
        old, new = matrices(scores, seed_values, ids, "Uniform-Only", "Matched-Only")
        inputs.append((targets, blocks, old, new))
    if not np.array_equal(inputs[0][1], inputs[1][1]):
        raise ValueError("Common-anchor interaction requires identical temporal block IDs")
    y, blocks = inputs[0][:2]
    count = (total_blocks + scale - 1) // scale
    if count < 2:
        raise ValueError("Insufficient temporal clusters")
    groups = [np.flatnonzero(blocks // scale == j) for j in range(count)]

    def measure(draw):
        values = []
        for metric in (compute_average_precision, compute_auroc):
            deltas = []
            for _, _, before, after in inputs:
                deltas.append(fmean(metric(y[draw], b[draw]) - metric(y[draw], a[draw])
                                    for a, b in zip(before, after, strict=True)))
            values.append(deltas[1] - deltas[0])
        return values

    point = measure(np.arange(len(y)))
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(REPLICATES):
        keep = np.concatenate([groups[i] for i in rng.integers(count, size=count)])
        if len(keep) and y[keep].min() != y[keep].max():
            values.append(measure(keep))
    if len(values) < .95 * REPLICATES:
        raise ValueError("Too few two-class bootstrap replicates for the interaction")
    intervals = np.quantile(values, (.025, .975), axis=0).T
    return {"clusters": count, "valid_replicates": len(values),
            "metrics": {key: {"delta_seed_mean": value, "ci95": ci.tolist()}
                        for key, value, ci in zip(("ap", "auroc"), point, intervals, strict=True)}}


def matrices(scores, seeds, ids, a, b):
    return tuple(np.stack([scores[(model, seed)].loc[ids].to_numpy() for seed in seeds])
                 for model in (a, b))


def safe_interval(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as error:
        if "clusters" not in str(error) and "bootstrap" not in str(error):
            raise
        return {"status": "not_estimable", "reason": str(error)}


def model_summary(rows):
    output = []
    for (cohort, model), data in rows.groupby(["cohort", "model"], sort=False):
        result = {"cohort": cohort, "model": model, "runs": len(data), "pairs": int(data.pairs.iloc[0]),
                  "positive_rate": float(data.positive_rate.iloc[0])}
        for key in ("auroc", "ap"):
            result[f"{key}_mean"] = fmean(data[key])
            result[f"{key}_sd"] = stdev(data[key]) if len(data) > 1 else None
        output.append(result)
    return pd.DataFrame(output)


def contrast_rows(estimates):
    sets = [(cohort, "R1 minus e00", values)
            for cohort, values in estimates["r1_minus_e00"].items()]
    sets.append(("common anchors: Dual minus Uniform", "Matched-Only minus Uniform-Only",
                 estimates["negative_pool_interaction"]))
    rows = []
    for cohort, contrast, scales in sets:
        for scale, values in scales.items():
            for metric, point in values.get("metrics", {}).items():
                lo, hi = point["ci95"]
                rows.append({"cohort": cohort, "contrast": contrast, "scale": int(scale), "metric": metric,
                             "delta": point["delta_seed_mean"], "ci95_low": lo, "ci95_high": hi,
                             "clusters": values["clusters"], "valid_replicates": values["valid_replicates"]})
    return rows


def paper_tables(folder, summary, estimates, matching):
    def fmt(value, spread):
        return f"{value:.6f}" if pd.isna(spread) else f"{value:.6f} ± {spread:.6f}"

    path = folder / "paper_summary.md"
    parts = ["# MathOverflow independent confirmatory results",
             "", "Status reflects the prespecified eligibility gates. Scores rank generated candidates "
             "against observed edges on the same anchor set within each cohort.",
             "", "## Primary endpoint", ""]
    if not matching["primary_eligibility"]:
        parts.append("Strict Dual-Novel ΔAP is not confirmatory-estimable under the locked size/coverage gate.")
    else:
        main = estimates["r1_minus_e00"]["strict_dual_novel"]["16"]
        stat = main.get("metrics", {}).get("ap")
        if stat:
            lo, hi = stat["ci95"]
            parts.append(f"R1 − e00, paired ΔAP {stat['delta_seed_mean']:+.6f} "
                         f"(95% CI [{lo:+.6f}, {hi:+.6f}]) on {matching['n3_strict_dual_novel']} pairs.")
        else:
            parts.append("The locked bootstrap yielded no estimable primary confidence interval.")
    for cohort, frame in summary.groupby("cohort", sort=False):
        parts += ["", f"## {cohort}", "", "| Model | Runs | Pairs | AUROC | AP |",
                  "|---|---:|---:|---:|---:|"]
        parts.extend(f"| {r.model} | {r.runs} | {r.pairs} | {fmt(r.auroc_mean,r.auroc_sd)} | "
                     f"{fmt(r.ap_mean,r.ap_sd)} |" for r in frame.itertuples())
    parts += ["", "± denotes sample SD across five training seeds. The two deterministic references have one run.",
              "All paired cohorts have one observed and one generated event per anchor.",
              "The Uniform-Only vs Matched-Only interaction is (Matched − Uniform) under Dual minus "
              "(Matched − Uniform) under Uniform, on shared anchors and cluster draws."]
    parts += ["", "## Paired chronology bootstrap (16-block main scale)",
              "", "| Cohort | Contrast | Metric | Difference | 95% CI |",
              "|---|---|---|---:|---:|"]
    for r in contrast_rows(estimates):
        if r["scale"] == 16:
            parts.append(f"| {r['cohort']} | {r['contrast']} | {r['metric']} | {r['delta']:+.6f} | "
                         f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] |")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def evaluate(folder, mode, *, preview=False):
    events, queries, anchors, train = load_frozen(folder, preview=preview)
    cov, n1, total = replay_covariates(events, queries, anchors, train)
    cohorts = strata(cov)
    generated_match = read_json(folder / "evaluator_private/matcher_receipt.json")
    match = summarize_matching(cov, queries, anchors, n1)
    if match["coverage"] != generated_match["coverage"] or match["n2_extended_matches"] != generated_match["matched_anchors"]:
        raise ValueError("Independent matching coverage disagrees")

    rows, cross_error, scores_cache = [], 0.0, {}
    for model, seed, scores in cases_for(folder, preview):
        scores_cache[model, seed] = scores.set_index("event_id", verify_integrity=True).final_score
        for cohort, table in cohorts.items():
            if table.empty:
                continue
            ids, y, _ = paired_keys(table)
            if mode == "main":
                values = metrics_primary(ids, y, scores)
            else:
                values, probe = metrics_independent(ids, y, scores)
                cross_error = max(cross_error, probe)
            rows.append({"cohort": cohort, "model": model, "seed": seed, "pairs": len(table), **values})
    if mode == "main":
        write_json(folder / "official_metric_rows.json", rows)
        write_json(folder / "official_matching.json", match)
        cov.to_parquet(folder / "event_covariates.parquet", index=False)
        return
    reference = read_json(folder / "official_metric_rows.json")
    compare_matching(read_json(folder / "official_matching.json"), match, generated_match)
    if len(reference) != len(rows) or any(
        any(r[k] != s[k] for k in ("cohort", "model", "seed", "pairs"))
        for r, s in zip(rows, reference, strict=True)
    ):
        raise ValueError("Independent metric rows differ in scope or identity")
    error = max(abs(r[k] - s[k]) for r, s in zip(rows, reference, strict=True)
                for k in ("ap", "auroc", "positive_rate"))
    if error != 0.0 or cross_error > 1e-12:
        raise ValueError(f"Independent metrics disagree: canonical={error}, rank={cross_error}")
    if not preview:
        regenerated, chosen = query_tables(events, train)
        pd.testing.assert_frame_equal(pd.concat(list(regenerated.values()), ignore_index=True), queries)
        np.testing.assert_array_equal(anchors, chosen)
    frame = pd.DataFrame(rows)
    summary = model_summary(frame)
    frame.to_csv(folder / "per_seed_metrics.csv", index=False)
    summary.to_csv(folder / "paper_summary.csv", index=False)
    pd.DataFrame(match["covariate_balance"]).to_csv(folder / "covariate_balance.csv", index=False)
    seed_values = (42,) if preview else SEEDS
    estimates = {"r1_minus_e00": {}, "negative_pool_interaction": {}}
    for cohort, table in cohorts.items():
        if table.empty or (preview and cohort != "strict_dual_novel"):
            continue
        if cohort == "strict_dual_novel" and not match["primary_eligibility"]:
            continue
        ids, target, blocks = paired_keys(table)
        before, after = matrices(scores_cache, seed_values, ids, "e00", "R1")
        estimates["r1_minus_e00"][cohort] = {
            str(scale): safe_interval(paired_intervals, target, blocks, total, before, after, scale=scale)
            for scale in ((16,) if preview else (16, 8, 32))
        }
    if all(len(cohorts[name]) for name in ("common_uniform", "common_dual_matched")):
        estimates["negative_pool_interaction"] = {
            str(scale): safe_interval(interaction, cohorts, scores_cache, seed_values, total, scale=scale)
            for scale in ((16,) if preview else (16, 8, 32))
        }
    write_json(folder / "bootstrap_estimates.json", estimates)
    pd.DataFrame(contrast_rows(estimates)).to_csv(folder / "bootstrap_contrasts.csv", index=False)
    paper_tables(folder, summary, estimates, match)
    write_json(folder / "independent_recomputation.json",
               {"rows": len(rows), "max_abs_error": error, "independent_rank_formula_float_roundoff": cross_error,
                "covariates_and_coverage_exact": True, "query_inventory_reverified": not preview,
                "positive_rate_reverified": True, "scope": "development" if preview else "confirmatory",
                "atomic_blocks_in_evaluation_window": total})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("main", "check"))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    evaluate(args.folder, args.mode, preview=args.preview)


if __name__ == "__main__":
    main()

