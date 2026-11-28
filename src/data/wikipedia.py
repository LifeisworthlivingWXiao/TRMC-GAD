"""Strictly causal loader for JODIE Wikipedia (and compatible JODIE CSV streams).

Verified schema (PyG JODIEDataset / SNAP JODIE, accessed 2026-11-25):
- URL: http://snap.stanford.edu/jodie/wikipedia.csv
- Header: 1 line, comma-separated
- Col 0: user_id (0-indexed int)
- Col 1: item_id (0-indexed int, disjoint namespace; offset by max(user_id)+1 in bipartite graph)
- Col 2: timestamp (seconds elapsed from dataset start)
- Col 3: state_label (0 or 1; 1 = user banned AFTER this edit)
- Col 4..175: 172-dim LIWC edit-text feature vector

Causality contract (research_contract_mvp.md v1.1 Section 1.1 & 2):
- Pre-event user risk ranking: at (u, t), X_{u,t} and neighborhood strictly use t' < t.
- Current edit vector x_e, target item_id, state_label, and future events NEVER enter features.
- Labels are written to a separate `labels.parquet` and NEVER loaded into `CausalDatasetBundle`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.base_temporal import (
    CausalDatasetBundle,
    TimeBlock,
    assign_atomic_temporal_splits,
    compute_split_hash,
    pre_event_block_ranges,
    save_dataset_manifest,
    save_isolated_labels,
)
from src.data.causal_features import (
    TrainOnlyFeatureScaler,
    build_causal_pre_event_user_features,
)

WIKIPEDIA_OFFICIAL_URL = "http://snap.stanford.edu/jodie/wikipedia.csv"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jodie_wikipedia_causal(
    csv_path: Path,
    output_dir: Path,
    dataset_name: str = "wikipedia",
    split_ratio: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    include_variance: bool = True,
    export_labels: bool = True,
    causal_block_rows: Optional[int] = None,
) -> Tuple[CausalDatasetBundle, Dict[str, Any], TrainOnlyFeatureScaler]:
    """Load a JODIE-format CSV into a strictly label-free CausalDatasetBundle.

    Writes isolated `labels.parquet` and `dataset_manifest.json` into `output_dir`.
    """
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # JODIE's header can name the vector as a single field. The numeric data
    # row supplies the real width. Explicit names preserve original positions
    # when pandas projects out state_label.
    with csv_path.open("rb") as source:
        source.readline()
        width = source.readline().count(b",") + 1
    if width < 4:
        raise ValueError(f"Expected at least four columns in JODIE CSV, got {width}")
    columns = list(range(width))
    selected = columns if export_labels else [col for col in columns if col != 3]
    df = pd.read_csv(csv_path, skiprows=1, header=None, names=columns, usecols=selected)
    if list(df.columns) != selected:
        raise ValueError("JODIE column projection did not preserve original positions")

    raw_users = df[0].to_numpy(dtype=np.int64)
    raw_items = df[1].to_numpy(dtype=np.int64)
    timestamps = df[2].to_numpy(dtype=np.float64)
    edge_feats = (
        df.loc[:, df.columns >= 4].to_numpy(dtype=np.float32)
        if any(df.columns >= 4)
        else np.zeros((len(df), 0), dtype=np.float32)
    )
    event_ids = np.arange(len(df), dtype=np.int64)

    state_labels = df[3].to_numpy(dtype=np.int64) if export_labels else None
    return build_pre_event_bundle(
        raw_users, raw_items, timestamps, event_ids, edge_feats, state_labels, output_dir,
        dataset_name, split_ratio, include_variance, csv_path, WIKIPEDIA_OFFICIAL_URL,
        "post-edit user state change", causal_block_rows,
    )


def build_pre_event_bundle(
    raw_users, raw_items, timestamps, event_ids, edge_feats, state_labels, output_dir,
    dataset_name, split_ratio, include_variance, source_path, source_url, label_granularity,
    causal_block_rows=None, *, validation_prefix=None,
):
    """Build shared pre-event blocks from validated, dataset-specific source arrays."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not len(event_ids) or len(np.unique(event_ids)) != len(event_ids):
        raise ValueError("Event IDs must be present and unique")
    if not np.isfinite(timestamps).all() or not np.isfinite(edge_feats).all():
        raise ValueError("Non-finite time or event attributes")

    if state_labels is not None and not np.isin(state_labels, (0, 1)).all():
        raise ValueError("User state labels must be binary")
    order = np.lexsort((event_ids, timestamps))
    raw_users, raw_items, timestamps, event_ids, edge_feats = (
        value[order] for value in (raw_users, raw_items, timestamps, event_ids, edge_feats)
    )
    if state_labels is not None:
        state_labels = state_labels[order]

    # Disjoint bipartite node index: users [0..U-1], items [U..U+I-1]
    uniq_users = np.unique(raw_users)
    uniq_items = np.unique(raw_items)
    user_map = {int(u): idx for idx, u in enumerate(uniq_users.tolist())}
    n_users = len(uniq_users)
    item_map = {int(it): n_users + idx for idx, it in enumerate(uniq_items.tolist())}
    num_nodes = n_users + len(uniq_items)

    u_idx = np.array([user_map[int(u)] for u in raw_users], dtype=np.int64)
    i_idx = np.array([item_map[int(it)] for it in raw_items], dtype=np.int64)
    stable_ids = [f"u_{int(u)}" for u in raw_users]
    id_to_idx = {f"u_{int(u)}": idx for u, idx in user_map.items()}
    idx_to_id = [f"u_{int(u)}" for u in uniq_users.tolist()] + [
        f"i_{int(it)}" for it in uniq_items.tolist()
    ]

    # 1. Atomic temporal split (never splits same timestamp)
    if validation_prefix is None:
        splits, split_meta = assign_atomic_temporal_splits(timestamps, split_ratio=split_ratio)
    else:
        split_meta = dict(validation_prefix)
        n_train = split_meta["train_count"]
        if (len(timestamps) != n_train + split_meta["val_count"]
                or timestamps[n_train - 1] >= timestamps[n_train]
                or [timestamps[0], timestamps[n_train - 1]] != split_meta["train_ts_range"]
                or [timestamps[n_train], timestamps[-1]] != split_meta["val_ts_range"]):
            raise ValueError("Prefix disagrees with frozen train/validation boundaries")
        splits = np.where(np.arange(len(timestamps)) < n_train, "train", "val")

    # Freeze every target feature at the block cutoff before publishing any event attributes.
    ranges = list(pre_event_block_ranges(timestamps, splits, causal_block_rows))
    score_times = timestamps.copy()
    for start, stop in ranges:
        score_times[start:stop] = timestamps[start]
    raw_feat, feat_mask, has_valid = build_causal_pre_event_user_features(
        user_indices=u_idx,
        timestamps=score_times,
        edge_features=edge_feats,
        num_users=n_users,
        include_variance=include_variance,
        observed_event_times=timestamps,
    )

    # 3. Train-only feature scaling (hard assertion on train split)
    scaler = TrainOnlyFeatureScaler().fit(raw_feat, feat_mask, splits)
    scaled_feat = scaler.transform(raw_feat, feat_mask)

    # 4. Write isolated labels.parquet (NEVER attached to TimeBlock or training loop)
    labels_path = None
    if state_labels is not None:
        df_labels = pd.DataFrame(
            {
                "dataset": dataset_name,
                "split": splits,
                "node_id": stable_ids,
                "timestamp": timestamps,
                "event_id": event_ids,
                "y_true": state_labels,
                "eval_mask": np.ones(len(event_ids), dtype=bool),
            }
        )
        labels_path = save_isolated_labels(df_labels, output_dir / f"{dataset_name}_labels.parquet")

    # 5. Group into chronological atomic TimeBlocks per split
    blocks_by_split: Dict[str, List[TimeBlock]] = {"train": [], "val": [], "test": []}
    seen = np.zeros(n_users, dtype=np.int64)
    n_ge_2_by_split = {name: [0, 0] for name in blocks_by_split}
    n_events = len(event_ids)
    for i, j in ranges:
        t_cur = timestamps[i]
        b_idx = slice(i, j)
        sp = str(splits[i])
        assert np.all(splits[b_idx] == sp), "Same timestamp crossed split boundary!"
        users = u_idx[b_idx]
        valid_history = seen[users] >= 2
        tb = TimeBlock(
            timestamp=float(t_cur),
            event_ids=event_ids[b_idx],
            node_ids=u_idx[b_idx],
            stable_ids=stable_ids[b_idx],
            features=scaled_feat[b_idx],
            feature_valid_mask=feat_mask[b_idx],
            has_valid_features=has_valid[b_idx],
            split=sp,
            edge_src=u_idx[b_idx],
            edge_dst=i_idx[b_idx],
            edge_attr=None,
            valid_history_mask=valid_history,
            event_timestamps=timestamps[b_idx] if causal_block_rows is not None else None,
        )
        blocks_by_split[sp].append(tb)
        n_ge_2_by_split[sp][0] += int(valid_history.sum())
        n_ge_2_by_split[sp][1] += len(users)
        seen[np.unique(users)] += 1

    split_hash = compute_split_hash(
        event_ids[splits == "train"], event_ids[splits == "val"], event_ids[splits == "test"]
    )
    manifest: Dict[str, Any] = {
        "dataset": dataset_name,
        "protocol": "pre_event",
        "node_types": {"u_": "user", "i_": "activity"},
        "history_mask": "at least two distinct blocks committed before the scoring cutoff",
        "causal_block_max_rows": causal_block_rows,
        "blocks_per_split": {sp: len(blocks) for sp, blocks in blocks_by_split.items()},
        "max_rows_per_split": {sp: max((len(blk.event_ids) for blk in blocks), default=0)
                               for sp, blocks in blocks_by_split.items()},
        "source_url": source_url,
        "license": "No formal license specified on SNAP; academic citation required (Kumar et al., KDD 2019).",
        "source_file": str(Path(source_path).resolve()),
        "source_sha256": _file_sha256(source_path),
        "num_users": int(n_users),
        "num_items": int(len(uniq_items)),
        "num_nodes_total": int(num_nodes),
        "num_events": int(n_events),
        "raw_edge_feature_dim": int(edge_feats.shape[1]),
        "causal_feature_dim": int(scaled_feat.shape[1]),
        "feature_causality": "STRICT_PRE_EVENT (prior-block running mean/var of past edge vectors, log1p count, log1p recency, has_history)",
        "label_granularity": label_granularity,
        "split_metadata": split_meta,
        "split_hash_sha256": split_hash,
        "valid_history_n_ge_2_coverage": {
            sp: round(v[0] / max(1, v[1]), 6) for sp, v in n_ge_2_by_split.items()
        },
        "labels_parquet": str(labels_path.resolve()) if labels_path else None,
    }
    save_dataset_manifest(manifest, output_dir / f"{dataset_name}_manifest.json")

    bundle = CausalDatasetBundle(
        dataset_name=dataset_name,
        protocol="pre_event",
        num_nodes=num_nodes,
        feature_dim=int(scaled_feat.shape[1]),
        id_to_idx=id_to_idx,
        idx_to_id=idx_to_id,
        train_blocks=blocks_by_split["train"],
        val_blocks=blocks_by_split["val"],
        test_blocks=blocks_by_split["test"],
        split_metadata=split_meta,
        labels_path=labels_path,
    )
    return bundle, manifest, scaler
