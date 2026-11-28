"""Compare one new pair encoder against Round 2 on locked validation windows."""
from __future__ import annotations

import gc
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import evaluate
from scripts.phase2a_source import PROJECT, SOURCE_TASKS, V2_ROOT, load_json
from scripts.report_v2_validation import DUAL, LockedValidation, locked_scores
from scripts.run_residual_full_gate import CANDIDATE, REFERENCE, SEEDS, val_scores
from scripts.run_residual_rounds import (
    CONFIG, UCI, align, combine, memory_guard, read_arrays, replay_uci, resample_dual,
)
from src.utils.atomic_state import write_json

PARENT = V2_ROOT / "residual_rounds"
R2 = PARENT / "round2"
R3 = PARENT / "round3"
PROTOCOL = PROJECT / "configs/residual_round3.json"
TARGETS = ("uniform", "source_matched")
METRICS = ("auroc", "ap")
MODEL = "M4+Pair (endpoint messages)"
REDDIT = "reddit_state_change"


def r2_seed_scores(task, seed, records):
    row = records[task, seed, CANDIDATE]
    path = R2 / "full_val" / f"{task}_seed{seed}.parquet"
    return locked_scores(path, row["scores_sha256"])


def round2_diagnostic(context):
    path = R2 / UCI
    hashes = load_json(path / "score_freeze.json")["sha256"]
    anchor = locked_scores(path / "anchor.parquet", hashes["anchor"])
    fused = locked_scores(path / "candidate.parquet", hashes["candidate"])
    raw_path = path / "pair.parquet"
    if sha256(raw_path) != load_json(path / "worker_receipt.json")["files_sha256"]["pair.parquet"]:
        raise ValueError("Round 2 raw pair digest mismatch")
    raw = read_arrays(raw_path, ("event_id", "pair"))
    return {name: {k: rows[k] for k in (*TARGETS, DUAL)}
            for name, frame in (("m4", anchor), ("pair_only", anchor.assign(
                final_score=align(anchor.event_id.to_numpy(), raw, "pair"))), ("round2", fused))
            for rows in (context.edge(frame),)}


def bootstrap_primary(coords, old, new, config):
    """Keep a whole validation block of original and query rows in each draw."""
    ids = coords.event_id
    previous, current = (frame.set_index("event_id").loc[ids, "final_score"].to_numpy()
                         for frame in (old, new))
    outcomes = coords.target.to_numpy()
    blocks = list(coords.groupby("score_time").indices.values())
    rng = np.random.default_rng(config["bootstrap_seed"])
    deltas = []
    for _ in range(config["bootstrap_repeats"]):
        indices = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
        y, a, b = outcomes[indices], previous[indices], current[indices]
        if y.min() == y.max():
            continue
        deltas.append((roc_auc_score(y, b) - roc_auc_score(y, a),
                       average_precision_score(y, b) - average_precision_score(y, a)))
    if len(deltas) < .95 * config["bootstrap_repeats"]:
        raise ValueError("Too few two-class validation bootstrap samples")
    intervals = np.quantile(deltas, (.025, .975), axis=0).T
    return {**dict(zip(METRICS, intervals.tolist())), "blocks": len(blocks), "draws": len(deltas)}


def run_seed(seed, protocol, records, *, fast):
    folder = R3 / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    config = dict(load_json(CONFIG), seed=seed, pair_encoder=protocol["pair_encoder"])
    with memory_guard(config) as ram:
        receipt = replay_uci(folder, 3, config)
        context = LockedValidation()
        old = r2_seed_scores(UCI, seed, records)
        query_ids = pd.concat([q.event_id for q in context.queries.values()]).tolist()
        base, _ = val_scores(UCI, seed, "M4", len(context.keys), query_ids)
        ids = base.event_id.to_numpy()
        residual = read_arrays(folder / "pair.parquet", ("event_id", "pair", "a_pair"))
        score, calibration = combine(ids, base.final_score.to_numpy(), align(ids, residual, "pair"),
                                     align(ids, residual, "a_pair"), context.train, config["weight"])
        new = base.assign(final_score=score)
        path = folder / "scores.parquet"
        if path.is_file():
            pd.testing.assert_frame_equal(pd.read_parquet(path), new, check_exact=True)
        else:
            new.to_parquet(path, index=False)
        digest = sha256(path)
        new = locked_scores(path, digest)
        now = {k: v for k, v in context.edge(new).items() if k in (*TARGETS, DUAL)}
        before = records[UCI, seed, CANDIDATE]["metrics"]
        deltas = {}
        if fast:
            known = context.edge(old)
            for cohort in now:
                for metric in METRICS:
                    if known[cohort][metric] != before[cohort][metric]:
                        raise ValueError("Round 2 validation control no longer reproduces")
            for cohort in TARGETS:
                coords = pd.concat([context.keys.iloc[context.train:].assign(target=0),
                                    context.queries[cohort].assign(target=1)], ignore_index=True)
                deltas[cohort] = bootstrap_primary(coords, old, new, config)
            deltas[DUAL] = resample_dual(context.dual, old, new, config)
        before = {k: before[k] for k in now}
        source_identity = {}
        for task in SOURCE_TASKS:
            path = R2 / "full_val" / f"{task}_seed{seed}.parquet"
            source_ref = records[task, seed, CANDIDATE]
            if sha256(path) != source_ref["scores_sha256"]:
                raise ValueError("Source-node passthrough digest mismatch")
            source_identity[task] = {"path": str(path), "sha256": source_ref["scores_sha256"]}
            now[task] = before[task] = source_ref["metrics"]["val"]
        gc.collect()
    ram["sampled_peak_ram_gib"] = max(ram["sampled_peak_ram_gib"], receipt["peak_ram_gib"])
    ram_ok = ram["sampled_peak_ram_gib"] < config["max_system_ram_gib"]
    if not ram_ok:
        raise RuntimeError(f"Validation RAM cap exceeded: {ram}")
    return {"seed": seed, "round2": before, "round3": now, "delta_ci": deltas, "ram": ram,
            "source_passthrough": source_identity, "worker": receipt, "calibration": calibration,
            "scores_sha256": digest}


def ranks(frame, model):
    contenders = frame[~frame.model.isin((REFERENCE, CANDIDATE))]
    checked = contenders if model != CANDIDATE else pd.concat(
        [contenders, frame[frame.model == CANDIDATE]])
    return {f"{task}/{cohort}": {m: 1 + int((rows[f"{m}_mean"] > own.iloc[0][f"{m}_mean"]).sum())
                                 for m in METRICS}
            for (task, cohort), rows in checked.groupby(["task", "cohort"])
            if not (own := rows[rows.model == model]).empty}


def full_gate(first, protocol, records, old_standings):
    seeds = [first] + [run_seed(seed, protocol, records, fast=False) for seed in SEEDS[1:]]
    tracks = old_standings[old_standings.model == CANDIDATE][["task", "cohort"]].itertuples(index=False)
    rows = []
    for task, cohort in tracks:
        key = task if task in SOURCE_TASKS else cohort
        values = [s["round3"][key] for s in seeds]
        rows.append({"model": MODEL, "task": task, "cohort": cohort,
                     **{f"{m}_{suffix}": float(fn([r[m] for r in values]))
                        for m in METRICS for suffix, fn in (("mean", np.mean), ("sd", lambda x: np.std(x, ddof=1)))}})
    table = pd.concat([old_standings, pd.DataFrame(rows)], ignore_index=True)
    table.to_csv(R3 / "standings.csv", index=False)
    rank = ranks(table, MODEL)
    macro = table.groupby("model")[["auroc_mean", "ap_mean"]].mean().to_dict("index")
    duo = rank[f"{UCI}/{DUAL}"]
    ours = table[table.model == MODEL].set_index("cohort")
    prior = table[table.model == CANDIDATE].set_index("cohort")
    passed = (all(duo[m] == 1 for m in METRICS)
              and ours.loc[DUAL, "auroc_mean"] >= protocol["dual_auroc_floor"]
              and all(ours.loc[k, "auroc_mean"] > prior.loc[k, "auroc_mean"] for k in TARGETS))
    return {"seeds": seeds, "rank": rank, "macro": macro, "passed": bool(passed)}


def reddit_diagnosis(standings, records):
    table = standings[(standings.task == REDDIT) & (standings.model != REFERENCE)]
    base = table[table.model == CANDIDATE].iloc[0]
    leaders = {}
    for metric in METRICS:
        column = f"{metric}_mean"
        leaders[metric] = [{"model": row.model, "mean": row[column], "gap": row[column] - base[column]}
                           for _, row in table.nlargest(3, column).iterrows()]
    context = LockedValidation().source_tasks(REDDIT)
    scores = r2_seed_scores(REDDIT, 42, records)
    m = evaluate(scores, context)["val"]
    if any(m[k] != records[REDDIT, 42, CANDIDATE]["metrics"]["val"][k] for k in METRICS):
        raise ValueError("Reddit validation score no longer reproduces")
    keys, n = context[:2]
    vals = keys.iloc[n:].copy()
    ids = vals.event_id
    seed42 = {}
    methods = dict.fromkeys([CANDIDATE] + [r["model"] for rows in leaders.values() for r in rows])
    for name in methods:
        data = scores if name == CANDIDATE else val_scores(REDDIT, 42, name, len(keys), [])[0]
        joined = data.set_index("event_id").loc[ids, "final_score"].to_numpy()
        y = vals.y_true.to_numpy(dtype=int)
        top = joined >= np.quantile(joined, .99)
        seed42[name] = {"auroc": float(roc_auc_score(y, joined)),
                        "ap": float(average_precision_score(y, joined)),
                        "top_1_percent_threshold_positives": int(y[top].sum()),
                        "top_1_percent_threshold_rows_with_ties": int(top.sum())}
    return {"leaders": leaders, "validation_rows": m["rows"], "positives": m["positives"],
            "seed42": seed42,
            "round4_hypothesis": "Use only the source's last observed outgoing neighbor as a "
            "strictly pre-block counterpart to add a bounded historical-role surprisal residual. "
            "Keep the current destination out of this feature and fit/scale on training only."}


def run():
    R3.mkdir(exist_ok=True)
    if (R3 / "result.json").exists():
        raise FileExistsError("Round 3 is already frozen")
    protocol = load_json(PROTOCOL)
    frozen = load_json(R2 / "full_val/metrics.json")
    standings = pd.read_csv(R2 / "full_val/standings.csv")
    records = {(r["task"], r["seed"], r["model"]): r for r in frozen["rows"]}
    if load_json(PARENT / "active_candidate.json")["active_round"] != 2:
        raise ValueError("Expected Round 2 as the active candidate")
    config = load_json(CONFIG)
    with memory_guard(config) as diagnostic_ram:
        diagnostic = round2_diagnostic(LockedValidation())
    write_json(R3 / "round2_diagnostic.json", diagnostic)
    first = run_seed(SEEDS[0], protocol, records, fast=True)
    checks = {name: first["delta_ci"][name]["auroc"][0] > 0 for name in TARGETS}
    checks["dual_floor"] = first["round3"][DUAL]["auroc"] >= protocol["dual_auroc_floor"]
    checks["source_zero_drift"] = all(first["round3"][k] == first["round2"][k] for k in SOURCE_TASKS)
    print("Fast Gate", checks, flush=True)
    first["checks"] = checks
    write_json(R3 / "fast_gate.json", first)
    full = full_gate(first, protocol, records, standings) if all(checks.values()) else None
    passed = full is not None and full["passed"]
    peak = max(s["ram"]["sampled_peak_ram_gib"] for s in (full["seeds"] if full else [first]))
    if not passed:
        with memory_guard(config) as fallback_ram:
            diagnosis = reddit_diagnosis(standings, records)
        peak = max(peak, fallback_ram["sampled_peak_ram_gib"])
        write_json(R3 / "reddit_round4_diagnosis.json", diagnosis)
        # Preserve the released Round 2 as the active candidate. Publish its leaderboard for handoff.
        if full is None:
            shutil.copyfile(R2 / "full_val/standings.csv", R3 / "standings.csv")
    peak = max(peak, diagnostic_ram["sampled_peak_ram_gib"])
    if peak >= config["max_system_ram_gib"]:
        raise RuntimeError(f"Round 3 sampled system RAM {peak:.3f} GiB exceeds the budget")
    gate = "PASS" if passed else "ROLLBACK"
    write_json(R3 / "result.json", {"gate": gate, "split": "validation", "fast_gate": first, "full_gate": full,
                                   "peak_system_ram_gib": peak, "protocol_sha256": sha256(PROTOCOL),
                                   "round2_standings_sha256": sha256(R2 / "full_val/standings.csv"),
                                   "standings_scope": "three_seed_round3" if full else "active_round2"})
    selection = load_json(PARENT / "active_candidate.json")
    selection.update(active_round=3 if passed else 2, round3_gate=gate, formal_evaluation_released=False)
    write_json(PARENT / "active_candidate.json", selection)
    detail = ("已完成三种子验证。" if full else
              "未晋级三种子验证，Round 2 保持有效。Reddit 差距和 Round 4 单假设已另行记录。")
    lines = [f"\n## Round 3 — {gate}\n\n",
             "- 唯一改动为端点条件化历史邻居消息，保持 Round 2 采样、训练和融合参数。\n",
             f"- 系统 RAM 峰值 {peak:.3f} GiB。{detail}\n",
             "- [评分入口](scripts/run_residual_round3.py) · [配置](configs/residual_round3.json) · "
             "[冻结回执](outputs/mvp_v2.2/residual_rounds/round3/result.json)\n\n",
             "| Val 口径 | Round 2 AUROC / AP | Round 3 AUROC / AP |\n|---|---:|---:|\n"]
    for name in first["round3"]:
        a, b = (first[version][name] for version in ("round2", "round3"))
        lines.append(f"| {name} | {a['auroc']:.6f} / {a['ap']:.8f} | {b['auroc']:.6f} / {b['ap']:.8f} |\n")
    with (PROJECT / "experiment_log.md").open("a", encoding="utf-8") as stream:
        stream.writelines(lines)
    with (PROJECT / "AGENT_STATE.md").open("a", encoding="utf-8") as stream:
        stream.write(f"\n## v2.2 Round 3（Val-only）\n\n- {gate}，系统 RAM 峰值 {peak:.3f} GiB。{detail}\n"
                     "- 对比指标、资源和产物路径见 [实验日志](experiment_log.md)。\n")
    print(f"Round 3 {gate}. Peak system RAM {peak:.3f} GiB", flush=True)


if __name__ == "__main__":
    run()
