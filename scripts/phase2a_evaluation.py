"""Independent evaluation of Phase-2A scores on the locked validation slices."""
from __future__ import annotations

import gzip
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.phase2a_source import PROJECT, V1_BASE, SOURCE_TASKS, load_json
from scripts.phase2a_uci import MATCHED, UNIFORM, load_queries, uci_inputs
from src.data.base_temporal import pre_event_block_ranges
from src.data.phase2_protocol import topology_events
from src.utils.metrics import compute_block_recall_precision_at_frac, compute_fpr_at_tpr


def lock_keys(table, train, *, block_rows=256):
    keys = table.copy()
    times = keys.timestamp.to_numpy()
    cutoff = times.copy()
    splits = np.where(np.arange(len(times)) < train, "train", "val")
    for a, b in pre_event_block_ranges(times, splits, block_rows):
        cutoff[a:b] = times[a]
    return keys.assign(score_time=cutoff, split=splits)


def validation_context(task, *, outcomes=True):
    """Model input never receives this joined view or the synthetic query targets."""
    if task == "uci_message_injected":
        all_events, split = uci_inputs()
        n = split["train_count"]
        keys = lock_keys(all_events.iloc[:n + split["val_count"]], n)
        uniform = load_queries(UNIFORM)
        matched = load_queries(MATCHED)
        vals = {"uniform": uniform, "source_matched": matched}
        counts = pd.concat([keys.user_id[:n], keys.item_id[:n]]).value_counts()
        return keys, n, vals, counts, counts

    name = SOURCE_TASKS[task]
    folder = PROJECT / "data" / name
    manifest = load_json(folder / "dataset_manifest.json")
    raw = folder / manifest["file"]
    meta = manifest["split_metadata"]
    keys = pd.read_parquet(V1_BASE / "phase2_smoke" / task / "input" / "keys.parquet")
    n, length = meta["train_count"], meta["val_count"]
    if len(keys) != n + length or not np.array_equal(keys.event_id, np.arange(n + length)):
        raise ValueError("Invalid sealed validation input")
    keys = lock_keys(keys, n)
    if name == "reddit":
        if outcomes:
            rows = pd.read_csv(raw, names=range(176), header=None, skiprows=n + 1,
                               nrows=length, usecols=[0, 1, 2, 3])
            if not np.array_equal(rows.to_numpy()[:, :3], keys.iloc[n:][["user_id", "item_id", "timestamp"]]):
                raise ValueError("Reddit validation identity mismatch")
            keys.loc[keys.split == "val", "y_true"] = rows[3].to_numpy()
        source_counts = keys.user_id[:n].value_counts()
        dest_counts = keys.item_id[:n].value_counts()
    else:
        if outcomes:
            topology = topology_events(name, raw, meta["val_ts_range"][1])
            if not np.array_equal(topology[["user_id", "item_id", "timestamp"]], keys[["user_id", "item_id", "timestamp"]]):
                raise ValueError("Bitcoin validation identity mismatch")
            indices = topology.event_id.iloc[n:].to_numpy()
            wanted = set(indices)
            with gzip.open(raw, "rb") as stream:
                ratings = {i: int(row.split(b",")[2]) for i, row in enumerate(islice(stream, max(wanted) + 1)) if i in wanted}
            keys.loc[keys.split == "val", "y_true"] = [int(ratings[i] < 0) for i in indices]
        source_counts = dest_counts = pd.concat([keys.user_id[:n], keys.item_id[:n]]).value_counts()
    return keys, n, {}, source_counts, dest_counts


def summarize(y, predictions, coords, source_counts, destination_counts):
    score = predictions.final_score.to_numpy()
    if len(score) != len(y) or not np.isfinite(score).all() or set(y) != {0, 1}:
        raise ValueError("Non-finite scores, shape mismatch, or missing class")
    warm = ((coords.user_id.map(source_counts).fillna(0).to_numpy() >= 2) &
            (coords.item_id.map(destination_counts).fillna(0).to_numpy() >= 2))

    def auc(mask):
        return float(roc_auc_score(y[mask], score[mask])) if len(np.unique(y[mask])) == 2 else None

    metrics_frame = coords[["event_id", "score_time"]].assign(
        node_id="u_" + coords.user_id.astype(str), y_true=y, final_score=score,
    )
    block = compute_block_recall_precision_at_frac(metrics_frame, block_col="score_time")
    return {
        "auroc": float(roc_auc_score(y, score)), "ap": float(average_precision_score(y, score)),
        "warm_auroc": auc(warm), "cold_auroc": auc(~warm),
        "recall_at_5pct": block["macro_recall_at_5pct"],
        "fpr_at_tpr90": compute_fpr_at_tpr(y, score, target_tpr=0.90),
        "temporal_coverage": float(predictions.aT.mean()) if "aT" in predictions else None,
        "rows": len(y), "positives": int(y.sum()),
        "warm_positives": int(y[warm].sum()),
    }


def evaluate(scores, context):
    keys, train, queries, source_counts, dest_counts = context
    if "y_true" in scores:
        raise ValueError("Scores are not label-free")
    lookup = scores.set_index("event_id", verify_integrity=True)
    vals = keys.iloc[train:]
    target = "val"
    if not queries:
        ids = set(lookup.index)
        expected = set(vals.event_id)
        if ids != expected and ids != set(keys.event_id):
            raise ValueError("Source score IDs differ from sealed input")
        joined = lookup.loc[vals.event_id]
        if "node_id" in joined and not np.array_equal(joined.node_id, "u_" + vals.user_id.astype(str)):
            raise ValueError("Score source key mismatch")
        if "timestamp" in joined and not np.array_equal(joined.timestamp, vals.timestamp):
            raise ValueError("Score time mismatch")
        return {target: summarize(vals.y_true.to_numpy(dtype=int), joined, vals, source_counts, dest_counts)}
    expected = set(vals.event_id)
    for table in queries.values():
        expected.update(table.event_id)
    if set(lookup.index) not in (expected, expected | set(keys.event_id.iloc[:train])):
        raise ValueError("Edge score IDs differ from real/Uniform/Source-Matched sealed matrix")
    metrics = {}
    for kind, q in queries.items():
        mixed = pd.concat([vals, q], ignore_index=True)
        y = np.r_[np.zeros(len(vals), dtype=int), np.ones(len(q), dtype=int)]
        metrics[kind] = summarize(y, lookup.loc[mixed.event_id], mixed, source_counts, dest_counts)
    matched = queries["source_matched"]
    paired = pd.concat([vals.set_index("event_id", drop=False).loc[matched.anchor_event_id], matched], ignore_index=True)
    y = np.r_[np.zeros(len(matched), dtype=int), np.ones(len(matched), dtype=int)]
    metrics["source_matched_paired"] = summarize(y, lookup.loc[paired.event_id], paired, source_counts, dest_counts)
    a, b = (lookup.loc[ids, "final_score"].to_numpy() for ids in (matched.anchor_event_id, matched.event_id))
    metrics["source_matched_paired"]["pair_rank_accuracy"] = float(np.mean((b > a) + 0.5 * (b == a)))
    metrics["source_matched_paired"]["tie_rate"] = float(np.mean(b == a))
    return metrics
