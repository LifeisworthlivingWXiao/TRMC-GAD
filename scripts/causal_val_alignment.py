"""Phase 2 validation-only comparison, using only sealed Train/Val inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.causal_val_memory_gate import (
    BASELINES, PROJECT, R4, REFERENCE, ROOT, SOURCES, UCI, V21,
    load, model_folder, sha, supervise_command, verify_sources,
)
from src.utils.atomic_state import write_json

SEEDS = (42, 43, 44)
FUSED = "v2.2 Round 4 fused"
PURE = "v2.2 Round 4 pure pair"
M4 = "v2.1 M4-Decoupled"
FREQUENCY = "Causal frequency"
DUAL = "dual_matched_paired"
NOVEL = "dual_matched_novel_paired"
OUT = REFERENCE / "aligned"
MODELS = (FUSED, PURE, M4, FREQUENCY, *BASELINES)


def freeze_copy(source, destination, expected):
    if sha(source) != expected:
        raise ValueError(f"Source fingerprint differs: {source}")
    if not destination.exists():
        shutil.copyfile(source, destination)
    if sha(destination) != expected:
        raise ValueError(f"Frozen copy fingerprint differs: {destination}")
    return expected


def prepare():
    import pandas as pd

    frozen = REFERENCE / "queries"
    frozen.mkdir(exist_ok=True)
    first = load(REFERENCE / "causal_fast_gate.json")
    projected = load(REFERENCE / "seed42/pair/input/job.json")["inputs"]["queries.parquet"]
    hashes = {
        "queries.parquet": freeze_copy(REFERENCE / "queries.parquet", frozen / "queries.parquet",
                                       first["queries_sha256"]),
        "worker.parquet": freeze_copy(REFERENCE / "queries_worker.parquet", frozen / "worker.parquet", projected),
    }
    q = pd.read_parquet(frozen / "queries.parquet")
    pd.testing.assert_frame_equal(q.drop(columns="anchor_event_id"), pd.read_parquet(frozen / "worker.parquet"))
    for family, part in q.groupby("variant", sort=False):
        path = frozen / f"{family}.parquet"
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(path), part.reset_index(drop=True))
        else:
            part.to_parquet(path, index=False)
        hashes[path.name] = sha(path)
    write_json(frozen / "manifest.json", {"split": "validation", "files_sha256": hashes,
               "queries_by_cohort": q.groupby("variant").size().to_dict(), "block_max_rows": 256})
    for task in SOURCES:
        old = PROJECT.parents[1] / "outputs/mvp_v1.3/phase2_smoke" / task / "input"
        folder = REFERENCE / "source_inputs" / task
        folder.mkdir(parents=True, exist_ok=True)
        job = load(old / "job.json")
        train = job["split"]["train_count"]
        val = job["split"]["val_count"]
        events = pd.read_parquet(old / "keys.parquet")
        fields = ["event_id", "user_id", "item_id", "timestamp"]
        if len(events) != train + val or events.timestamp.iloc[-1] != job["split"]["val_ts_range"][1]:
            raise ValueError("Expected staged Train/Validation only")
        inputs = {"events.parquet": freeze_copy(old / "keys.parquet", folder / "events.parquet", sha(old / "keys.parquet"))}
        queries = folder / "queries.parquet"
        if not queries.exists():
            events[fields].iloc[:0].assign(score_time=pd.Series(dtype="float64"),
                                         variant=pd.Series(dtype="str")).to_parquet(queries, index=False)
        inputs[queries.name] = sha(queries)
        if task == SOURCES[0]:
            features = old / "features.npy"
            inputs[features.name] = freeze_copy(features, folder / features.name, sha(features))
        write_json(folder / "receipt.json", {"inputs": inputs, "protected": job["protected"],
                   "train_count": train, "val_count": val})
    print("Frozen causal Val inputs prepared", flush=True)


def source_outcomes(task, events, receipt):
    """Consume only the requested logical rows, then verify identity against staged keys."""
    import gzip
    from collections import deque
    from io import BytesIO
    from itertools import islice
    import numpy as np
    import pandas as pd

    raw, = (Path(v) for v in receipt["protected"].values())
    train, count = receipt["train_count"], receipt["val_count"]
    if task == SOURCES[0]:
        with raw.open("rb") as stream:
            deque(islice(stream, train + 1), maxlen=0)
            bounded = b"".join(b",".join(row.split(b",", 4)[:4]) + b"\n" for row in islice(stream, count))
        frame = pd.read_csv(BytesIO(bounded), header=None, names=["user_id", "item_id", "timestamp", "target"])
    else:
        # Bitcoin-OTC is stored in chronological order for the locked prefix.
        # Any mismatch aborts before attempting to read additional rows.
        with gzip.open(raw, "rb") as stream:
            bounded = b"".join(islice(stream, train + count))
        timeline = pd.read_csv(BytesIO(bounded), header=None, names=["user_id", "item_id", "rating", "timestamp"])
        timeline = timeline.sort_values("timestamp", kind="stable")
        fields = ["user_id", "item_id", "timestamp"]
        if not np.array_equal(events[fields], timeline[fields]):
            raise ValueError("Bitcoin locked prefix identity mismatch")
        frame = timeline.iloc[train:][fields].assign(target=timeline.rating.iloc[train:] < 0).reset_index(drop=True)
    if not np.array_equal(frame.iloc[:, :3], events.iloc[train:][["user_id", "item_id", "timestamp"]]):
        raise ValueError(f"Validation outcome identity mismatch: {task}")
    if set(frame.target) != {0, 1}:
        raise ValueError("Expected both validation outcome classes")
    return pd.DataFrame({"event_id": events.event_id.iloc[train:].to_numpy(), "target": frame.target.astype("int8")})


def novel_coordinates(keys, dual, paired):
    import pandas as pd

    history = set()
    novel = set()
    groups = dict(list(dual.groupby("score_time")))
    identity = keys.set_index("event_id", verify_integrity=True)
    for cutoff, block in keys.groupby("score_time", sort=False):
        table = groups.get(cutoff)
        if table is not None:
            for q in table.itertuples(index=False):
                anchor = identity.loc[q.anchor_event_id]
                edge = tuple(sorted((int(anchor.user_id), int(anchor.item_id))))
                if edge not in history:
                    novel.update((q.anchor_event_id, q.event_id))
        history.update(tuple(sorted((u, v))) for u, v in zip(block.user_id, block.item_id, strict=True))
    return pd.DataFrame(paired[paired.event_id.isin(novel)])


def read_scores(task, seed, model, query_hash=None):
    import pandas as pd

    folder = model_folder(task, seed, model)
    name = model + ".parquet"
    receipt = load(folder / "receipt.json")
    stage = load(folder / "input/job.json")
    if query_hash is not None and stage["inputs"]["queries.parquet"] != query_hash:
        raise ValueError("Replay did not use the frozen cohort")
    if sha(folder / name) != receipt["files"][name]:
        raise ValueError("Model score receipt mismatch")
    return pd.read_parquet(folder / name).set_index("event_id", verify_integrity=True)


def write_locked_frame(frame, target):
    import pandas as pd

    if target.exists():
        pd.testing.assert_frame_equal(frame, pd.read_parquet(target), check_exact=True)
    else:
        frame.to_parquet(target, index=False)
    return sha(target)


def score_seed(seed):
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    from scripts.phase2_formal_evaluation import frequency
    from scripts.phase2a_evaluation import lock_keys
    from scripts.run_residual_round4 import PROTOCOL, calibrate, cohort_coordinates, grade
    from scripts.run_residual_rounds import CONFIG, combine

    OUT.mkdir(exist_ok=True)
    verify_sources()
    query_dir = REFERENCE / "queries"
    query_manifest = load(query_dir / "manifest.json")["files_sha256"]
    for file, digest in query_manifest.items():
        if sha(query_dir / file) != digest:
            raise ValueError("Frozen query artifact changed")
    queries = pd.read_parquet(query_dir / "queries.parquet")
    tables = dict(iter(queries.groupby("variant")))
    uci_path = R4 / "seed42/input/events.parquet"
    stage = load(uci_path.parent / "job.json")
    if sha(uci_path) != stage["inputs"][uci_path.name]:
        raise ValueError("Wrong frozen UCI prefix")
    n = stage["train_count"]
    keys = lock_keys(pd.read_parquet(uci_path), n)
    coords = cohort_coordinates(SimpleNamespace(keys=keys, train=n, queries=tables, dual=tables["dual_matched"]))
    coords[NOVEL] = novel_coordinates(keys, tables["dual_matched"], coords[DUAL])
    times = pd.concat([keys, queries]).set_index("event_id", verify_integrity=True).score_time
    contexts = {UCI: coords}
    frequencies = {UCI: frequency(keys, queries, n).set_index("event_id").final_score}
    for task in SOURCES:
        path = REFERENCE / "source_inputs" / task
        receipt = load(path / "receipt.json")
        if sha(path / "events.parquet") != receipt["inputs"]["events.parquet"]:
            raise ValueError("Wrong source validation prefix")
        stream = pd.read_parquet(path / "events.parquet")
        ns = receipt["train_count"]
        outcomes = source_outcomes(task, stream, receipt)
        contexts[task] = {"val": outcomes}
        frequencies[task] = frequency(lock_keys(stream, ns), queries.iloc[:0], ns).set_index("event_id").final_score
    labels = {}
    for task, mapping in contexts.items():
        for cohort, frame in mapping.items():
            file = OUT / f"{task}_{cohort}_labels.parquet"
            labels[task, cohort] = {"path": file.name,
                "sha256": write_locked_frame(frame[["event_id", "target"]].reset_index(drop=True), file)}

    protocol = load(PROTOCOL)
    weight = load(CONFIG)["weight"]
    original = {x["seed"]: x for x in load(R4 / "result.json")["full_gate"]["seeds"]}
    rows, archives, calibrations = [], [], []
    qhash = query_manifest["worker.parquet"]
    base = read_scores(UCI, seed, "M4", qhash).final_score
    r3, r4 = (read_scores(UCI, seed, k, qhash).loc[base.index] for k in ("round3", "round4"))
    prior, _ = combine(base.index.to_numpy(), base.to_numpy(), r3.pair.to_numpy(),
                        r3.a_pair.to_numpy(), n, weight)
    fused, calibration = calibrate(base, r4.pair.to_numpy(), r4.a_pair.to_numpy(bool), n, times,
                                   {k: v for k, v in coords.items() if k != NOVEL},
                                   pd.Series(prior, index=base.index), protocol)
    calibrations.append({"seed": seed, **calibration})
    for task in (UCI, *SOURCES):
        if task == UCI:
            data = pd.DataFrame({FUSED: fused, PURE: r4.pair, M4: base})
            data = data.loc[data.index >= n]
        else:
            ref = original[seed]["source_passthrough"][task]
            path = Path(ref["path"])
            if sha(path) != ref["sha256"]:
                raise ValueError("Frozen source score drift")
            source = pd.read_parquet(path).set_index("event_id", verify_integrity=True).final_score
            source = source.loc[contexts[task]["val"].event_id]
            data = pd.DataFrame({FUSED: source, PURE: source, M4: source})
        data[FREQUENCY] = frequencies[task].loc[data.index]
        for model in BASELINES:
            data[model] = read_scores(task, seed, model, qhash if task == UCI else None).final_score.loc[data.index]
        file = OUT / f"{task}_seed{seed}_scores.parquet"
        digest = write_locked_frame(data.rename_axis("event_id").reset_index(), file)
        archives.append({"task": task, "seed": seed, "path": file.name, "sha256": digest})
        for cohort, subset in contexts[task].items():
            for model in MODELS:
                rows.append({"task": task, "cohort": cohort, "seed": seed, "model": model,
                             **grade(data[model], subset)})
    print(f"Frozen aligned metrics seed {seed}; UCI late pair weight {calibration['late_pair_weight']}", flush=True)
    metrics = {"rows": rows, "scores": archives, "calibrations": calibrations,
               "labels": [{"task": t, "cohort": c, **r} for (t, c), r in labels.items()]}
    write_json(OUT / f"seed{seed}_val_metrics.json", metrics)


def score():
    base = [sys.executable, "-m", "scripts.causal_val_alignment"]
    metrics = None
    for seed in SEEDS:
        receipt = OUT / f"seed{seed}_score_launch.json"
        if supervise_command([*base, "--seed", str(seed)], receipt):
            raise RuntimeError(f"Independent scoring process failed for seed {seed}")
        shard = load(OUT / f"seed{seed}_val_metrics.json")
        if metrics is None:
            metrics = shard
        else:
            if metrics["labels"] != shard["labels"]:
                raise ValueError("Seeds used different validation outcome inventories")
            for name in ("rows", "scores", "calibrations"):
                metrics[name].extend(shard[name])
    write_json(OUT / "val_metrics.json", metrics)


def audit():
    import pandas as pd
    from src.utils.metrics import compute_auroc, compute_average_precision

    data = load(OUT / "val_metrics.json")
    registered = {(r["task"], r["cohort"], r["seed"], r["model"]): r for r in data["rows"]}
    diffs, count = [], 0
    labels = {}
    for item in data["labels"]:
        path = OUT / item["path"]
        if sha(path) != item["sha256"]:
            raise ValueError("Validation outcome hash drift")
        labels.setdefault(item["task"], {})[item["cohort"]] = pd.read_parquet(path)
    for item in data["scores"]:
        path = OUT / item["path"]
        if sha(path) != item["sha256"]:
            raise ValueError("Validation score hash drift")
        task, seed = item["task"], item["seed"]
        frame = pd.read_parquet(path)
        for cohort, y in labels[task].items():
            joined = y.merge(frame, on="event_id", validate="one_to_one", how="left", sort=False)
            for model in MODELS:
                v = registered[task, cohort, seed, model]
                y_true, y_score = joined.target.to_numpy(), joined[model].to_numpy()
                diffs.extend((abs(compute_auroc(y_true, y_score) - v["auroc"]),
                              abs(compute_average_precision(y_true, y_score) - v["ap"])))
                count += 1
    if count != len(registered) or max(diffs) != 0:
        raise ValueError("Independent validation recomputation failed")
    write_json(OUT / "independent_audit.json", {"pairs_checked": count, "maximum_abs_error": max(diffs),
               "metric_registry_sha256": sha(OUT / "val_metrics.json"), "merge_key": "event_id"})


def publish():
    import pandas as pd

    OUT.mkdir(exist_ok=True)
    run = load(OUT / "val_metrics.json")
    proof = load(OUT / "independent_audit.json")
    if proof["metric_registry_sha256"] != sha(OUT / "val_metrics.json") or proof["maximum_abs_error"] != 0:
        raise ValueError("Publication requires an exact independently audited matrix")
    summary = (pd.DataFrame(run["rows"]).groupby(["task", "cohort", "model"])[["auroc", "ap"]]
               .agg(["mean", "std", "count"]))
    summary.columns = ["_".join(name) for name in summary.columns]
    summary = summary.reset_index()
    if len(summary) != 60 or not summary.auroc_count.eq(3).all() or not summary.ap_count.eq(3).all():
        raise ValueError("Incomplete 3-seed validation matrix")
    macro = summary[summary.cohort != NOVEL].groupby("model")[["auroc_mean", "ap_mean"]].mean().reset_index()
    macro = macro.assign(task="all", cohort="macro")
    table = pd.concat([summary, macro], ignore_index=True)
    for metric in ("auroc", "ap"):
        table[f"{metric}_rank"] = table.groupby(["task", "cohort"])[f"{metric}_mean"].rank(
            ascending=False, method="min").astype(int)
    table = table[["task", "cohort", "model", "auroc_mean", "auroc_std", "auroc_rank", "ap_mean", "ap_std",
                   "ap_rank", "auroc_count", "ap_count"]]
    target = REFERENCE / "standings_causal_val.csv"
    table.to_csv(target, index=False)
    resources = {}
    for seed in SEEDS:
        items = [load(model_folder(t, seed, name) / "receipt.json")["memory"]
                 for t, models in ((UCI, (*BASELINES, "M4", "round3", "round4")), *((s, BASELINES) for s in SOURCES))
                 for name in models]
        resources[str(seed)] = {"jobs": len(items),
            **{k: max(v[k] for v in items) for k in ("process_peak_rss_gib", "delta_ram_gib", "system_peak_ram_gib")},
            "minimum_available_ram_gib": min(v["minimum_available_ram_gib"] for v in items)}
    write_json(OUT / "completion.json", {"phase": 3, "split": "validation", "status": "awaiting_phase4",
               "phase2_passed": True, "formal_evaluation_released": False, "memory_by_seed": resources,
               "standings_sha256": sha(target), "independent_recompute": proof})
    print(table.loc[table.cohort == "macro"].to_string(index=False), flush=True)


def run():
    if not load(ROOT / "status.json")["passed"]:
        raise RuntimeError("Phase 1 equivalent replay must pass first")
    OUT.mkdir(exist_ok=True)
    base = [sys.executable, "-m", "scripts.causal_val_alignment"]
    if supervise_command([*base, "--step", "prepare"], OUT / "prepare_launch.json"):
        raise RuntimeError("Could not freeze validation inputs")
    launcher = [sys.executable, "-m", "scripts.causal_val_memory_gate"]
    for task in (UCI, SOURCES[1], SOURCES[0]):
        for seed in SEEDS:
            models = ("round3", "round4", "M4", *BASELINES) if task == UCI else BASELINES
            for name in models:
                print(f"Val replay {task}/{seed}/{name}", flush=True)
                subprocess.run([*launcher, "--task", task, "--launch", str(seed), name], cwd=PROJECT, check=True)
    for step in ("score", "audit", "publish"):
        if supervise_command([*base, "--step", step], OUT / (step + "_launch.json")):
            raise RuntimeError(f"Validation {step} did not finish")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("prepare", "score", "audit", "publish"))
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    if args.seed is not None:
        score_seed(args.seed)
    elif args.step:
        {"prepare": prepare, "score": score, "audit": audit, "publish": publish}[args.step]()
    else:
        run()


if __name__ == "__main__":
    main()
