"""Test mixed causal edge corruptions with chronological validation calibration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_source import PROJECT, SOURCE_TASKS, load_json
from scripts.report_v2_validation import DUAL, LockedValidation, locked_scores
from scripts.run_residual_full_gate import SEEDS, val_scores
from scripts.run_residual_round3 import METRICS, MODEL as ROUND3, PARENT, R3, TARGETS, ranks
from scripts.run_residual_rounds import CONFIG, UCI, align, memory_guard, read_arrays, replay_uci
from src.utils.atomic_state import write_json

R4 = PARENT / "round4"
PROTOCOL = PROJECT / "configs/residual_round4.json"
MODEL = "M4+Pair (mixed history)"
COHORTS = (*TARGETS, DUAL)


def train_percentile(values, reference):
    ordered = np.sort(reference)
    if not len(ordered) or not np.isfinite(ordered).all() or not np.isfinite(values).all():
        raise ValueError("Invalid training calibration reference")
    return (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / (
        2 * len(ordered))


def cohort_coordinates(context):
    real = context.keys.iloc[context.train:].assign(target=0)
    negative = {key: real for key in TARGETS}
    negative[DUAL] = real.set_index("event_id", drop=False).loc[context.dual.anchor_event_id]
    return {key: pd.concat([negative[key], query.assign(target=1)], ignore_index=True)[
                ["event_id", "score_time", "target"]]
            for key, query in {**{k: context.queries[k] for k in TARGETS}, DUAL: context.dual}.items()}


def grade(score, coords):
    y = coords.target.to_numpy()
    values = score.loc[coords.event_id].to_numpy()
    return {"auroc": float(roc_auc_score(y, values)),
            "ap": float(average_precision_score(y, values)), "rows": len(y), "positives": int(y.sum())}


def calibrate(base, raw_pair, available, train, times, coords, prior, protocol):
    """Select a shared late-window weight using only earlier validation blocks."""
    ids = base.index.to_numpy()
    training = (ids >= 0) & (ids < train)
    base_rank = train_percentile(base.to_numpy(), base.to_numpy()[training])
    pair_rank = train_percentile(raw_pair, raw_pair[training & available])
    transfer = np.where(available, pair_rank - base_rank, 0.)
    blocks = np.unique(coords["uniform"].score_time)
    count = int(len(blocks) * protocol["calibration_fraction"])
    if not 0 < count < len(blocks):
        raise ValueError("Calibration requires both early and late validation blocks")
    boundary = blocks[count]
    early = {key: frame[frame.score_time < boundary] for key, frame in coords.items()}
    floor = min(protocol["auroc_floors"][DUAL], grade(prior, early[DUAL])["auroc"])
    grid = []
    for weight in protocol["candidate_pair_weights"]:
        values = pd.Series(base_rank + weight * transfer, index=ids)
        metrics = {key: grade(values, frame) for key, frame in early.items()}
        grid.append({"weight": weight, "metrics": metrics,
                     "target_auroc": float(np.mean([metrics[k]["auroc"] for k in TARGETS])),
                     "dual_ok": metrics[DUAL]["auroc"] >= floor})
    feasible = [row for row in grid if row["dual_ok"]]
    if feasible:
        chosen = max(feasible, key=lambda row: (row["target_auroc"], -row["weight"]))
    else:
        chosen = max(grid, key=lambda row: (row["metrics"][DUAL]["auroc"], row["target_auroc"], -row["weight"]))
    weight = np.where(times.loc[ids].to_numpy() >= boundary, chosen["weight"], protocol["initial_pair_weight"])
    return pd.Series(base_rank + weight * transfer, index=ids), {
        "early_blocks": count, "late_blocks": len(blocks) - count, "first_late_score_time": float(boundary),
        "initial_pair_weight": protocol["initial_pair_weight"], "late_pair_weight": chosen["weight"],
        "calibration_dual_floor": floor, "candidate_weights": grid,
    }


def run_seed(seed, protocol, round3):
    folder = R4 / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    config = dict(load_json(CONFIG), seed=seed, pair_encoder=protocol["pair_encoder"])
    with memory_guard(config) as ram:
        receipt = replay_uci(folder, 4, config)
        if load_json(folder / "isolation.json") != {"raw_uci": "access_denied"}:
            raise ValueError("Expected an isolated UCI worker")
        context = LockedValidation()
        previous = locked_scores(R3 / f"seed{seed}/scores.parquet", round3["scores_sha256"])
        prior = previous.set_index("event_id").final_score
        query_ids = pd.concat([q.event_id for q in context.queries.values()]).tolist()
        frame, base_hash = val_scores(UCI, seed, "M4", len(context.keys), query_ids)
        base = frame.set_index("event_id").final_score
        ids = base.index.to_numpy()
        data = read_arrays(folder / "pair.parquet", ("event_id", "pair", "a_pair"))
        raw, available = (align(ids, data, key) for key in ("pair", "a_pair"))
        coords = cohort_coordinates(context)
        times = pd.concat([context.keys, *context.queries.values()]).set_index("event_id", verify_integrity=True).score_time
        fusion, calibration = calibrate(base, raw, available.astype(bool), context.train, times, coords, prior, protocol)
        path = folder / "scores.parquet"
        frozen = frame.assign(final_score=fusion.loc[ids].to_numpy(), pure_pair_score=raw,
                              pair_available=available.astype(bool))
        if path.is_file():
            pd.testing.assert_frame_equal(pd.read_parquet(path), frozen, check_exact=True)
        else:
            frozen.to_parquet(path, index=False)
        digest = sha256(path)
        evaluated = locked_scores(path, digest).set_index("event_id")
        sources = round3["source_passthrough"]
        if set(sources) != set(SOURCE_TASKS) or any(sha256(Path(v["path"])) != v["sha256"] for v in sources.values()):
            raise ValueError("Round 3 source score hash mismatch")
        metrics = {}
        late = {}
        for key, events in coords.items():
            late_events = events[events.score_time >= calibration["first_late_score_time"]]
            columns = {"round3": prior, "pure_pair": evaluated.pure_pair_score, "fusion": evaluated.final_score}
            metrics[key] = {name: grade(scores, events) for name, scores in columns.items()}
            late[key] = {name: grade(scores, late_events) for name, scores in columns.items()}
            for m in METRICS:
                if metrics[key]["round3"][m] != round3["round3"][key][m]:
                    raise ValueError("Round 3 control did not reproduce")
    ram["sampled_peak_ram_gib"] = max(ram["sampled_peak_ram_gib"], receipt["peak_ram_gib"])
    if ram["sampled_peak_ram_gib"] >= config["max_system_ram_gib"]:
        raise RuntimeError(f"Round 4 exceeded the RAM cap: {ram}")
    result = {"seed": seed, "scores_sha256": digest, "base_scores_sha256": base_hash, "calibration": calibration,
              "metrics": metrics, "late_metrics": late, "worker": receipt, "ram": ram,
              "source_passthrough": sources, "source_metrics": {k: round3["round3"][k] for k in sources}}
    write_json(folder / "metrics.json", result)
    return result


def full_gate(first, protocol, round3):
    seeds = [first, *(run_seed(seed, protocol, round3[seed]) for seed in SEEDS[1:])]
    old = pd.read_csv(R3 / "standings.csv")
    rows = []
    pure = {}
    for task, cohort in old[old.model == ROUND3][["task", "cohort"]].itertuples(index=False):
        if task == UCI:
            batch = [r["metrics"][cohort] for r in seeds]
            values = [r["fusion"] for r in batch]
            pure[cohort] = {m: float(np.mean([r["pure_pair"][m] for r in batch])) for m in METRICS}
        else:
            values = [r["source_metrics"][task] for r in seeds]
        rows.append({"model": MODEL, "task": task, "cohort": cohort,
                     **{f"{m}_{key}": float(stat([a[m] for a in values]))
                        for m in METRICS for key, stat in (("mean", np.mean), ("sd", lambda x: np.std(x, ddof=1)))}})
    table = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    table.to_csv(R4 / "standings.csv", index=False)
    rank = ranks(table[table.model != ROUND3], MODEL)
    ours = table[table.model == MODEL].set_index("cohort")
    floors = {key: bool(ours.loc[key, "auroc_mean"] >= limit) for key, limit in protocol["auroc_floors"].items()}
    keep_dual = all(value == 1 for value in rank[f"{UCI}/{DUAL}"].values())
    macro = table.groupby("model")[["auroc_mean", "ap_mean"]].mean().to_dict("index")
    return {"seeds": seeds, "standings": rows, "pure_pair_mean": pure, "rank": rank, "macro": macro,
            "auroc_floors": floors, "dual_double_first": keep_dual, "passed": all(floors.values()) and keep_dual}


def run():
    R4.mkdir(exist_ok=True)
    if (R4 / "result.json").exists():
        raise FileExistsError("Round 4 is already frozen")
    selection = load_json(PARENT / "active_candidate.json")
    if selection["active_round"] != 3:
        raise ValueError("Expected Round 3 as the active baseline")
    report = load_json(R3 / "result.json")
    round3 = {r["seed"]: r for r in report["full_gate"]["seeds"]}
    protocol = load_json(PROTOCOL)
    first = run_seed(SEEDS[0], protocol, round3[SEEDS[0]])
    checks = {k: first["metrics"][k]["fusion"]["auroc"] >= floor for k, floor in protocol["auroc_floors"].items()}
    write_json(R4 / "fast_gate.json", {**first, "checks": checks, "passed": all(checks.values())})
    print("Fast Gate", checks, flush=True)
    full = full_gate(first, protocol, round3) if all(checks.values()) else None
    passed = full is not None and full["passed"]
    peak = max(r["ram"]["sampled_peak_ram_gib"] for r in (full["seeds"] if full else [first]))
    result = {"gate": "PASS" if passed else "ROLLBACK", "split": "validation", "fast_gate": first,
              "full_gate": full, "peak_system_ram_gib": peak, "protocol_sha256": sha256(PROTOCOL),
              "round3_result_sha256": sha256(R3 / "result.json")}
    write_json(R4 / "result.json", result)
    selection.update(active_round=4 if passed else 3, round4_gate=result["gate"], formal_evaluation_released=False)
    write_json(PARENT / "active_candidate.json", selection)
    lines = [f"\n### Round 4 — {result['gate']}\n\n",
             f"- Seed 42 Fast Gate {checks}，系统 RAM 峰值 {peak:.3f} GiB。"
             f"后段融合边对权重 {first['calibration']['late_pair_weight']:.2f}。\n\n",
             "| 验证口径 | Round 3 AUROC / AP | Round 4 纯边对 AUROC / AP | Round 4 融合 AUROC / AP |\n",
             "|---|---:|---:|---:|\n"]
    for key in COHORTS:
        cells = [f"{r['auroc']:.6f} / {r['ap']:.8f}" for r in first["metrics"][key].values()]
        lines.append(f"| {key} | " + " | ".join(cells) + " |\n")
    text = "".join(lines) + "\n[Round 4 回执](outputs/mvp_v2.2/residual_rounds/round4/result.json)\n"
    with (PROJECT / "experiment_log.md").open("a", encoding="utf8") as handle:
        handle.write(text)
    with (PROJECT / "AGENT_STATE.md").open("a", encoding="utf8") as handle:
        handle.write(f"\n## v2.2 Round 4（Val-only）\n\n- {result['gate']}。"
                     f"活跃候选为 Round {selection['active_round']}，三种子已运行 {full is not None}。"
                     "见 [实验日志](experiment_log.md)。\n")
    print(f"Round 4 {result['gate']}, peak system RAM {peak:.3f} GiB", flush=True)


if __name__ == "__main__":
    run()
