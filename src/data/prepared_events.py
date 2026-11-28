"""Label-free pre-event artifact shared by the preparation and worker processes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.base_temporal import CausalDatasetBundle, TimeBlock

SPLITS = ("train", "val", "test")
SCHEMA = frozenset({
    "metadata", "offsets", "timestamps", "event_ids", "user_nodes", "activity_nodes",
    "features", "feature_mask", "has_features", "valid_history",
})


def write_prepared_bundle(bundle: CausalDatasetBundle, path: Path, *, synthetic: bool) -> None:
    """Publish a non-pickle NPZ containing only pre-event inputs and post-score topology."""
    if bundle.protocol != "pre_event":
        raise ValueError("Prepared CP-02 inputs must use the pre-event protocol")
    partition = [bundle.iter_blocks(split) for split in SPLITS]
    blocks = [block for part in partition for block in part]
    packed = any(block.event_timestamps is not None for block in blocks)
    if packed and not all(block.event_timestamps is not None for block in blocks):
        raise ValueError("Mixed legacy and packed blocks")
    event_times = {"event_timestamps": np.concatenate([b.event_timestamps for b in blocks])} if packed else {}
    metadata = {
        "schema_version": 2 if packed else 1,
        "synthetic": synthetic,
        "dataset": bundle.dataset_name,
        "split_metadata": bundle.split_metadata,
        "blocks_per_split": [len(part) for part in partition],
        "stable_nodes": bundle.idx_to_id,
        "node_type_prefix": {"u_": "user", "i_": "activity"},
    }
    if not blocks or any(b.valid_history_mask is None for b in blocks):
        raise ValueError("Prepared events require a history availability mask")
    temp = path.with_suffix(".npz.part")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            metadata=np.array(json.dumps(metadata)),
            offsets=np.r_[0, np.cumsum([len(b.event_ids) for b in blocks], dtype=np.int64)],
            timestamps=np.array([b.timestamp for b in blocks], dtype=np.float64),
            event_ids=np.concatenate([b.event_ids for b in blocks]),
            user_nodes=np.concatenate([b.node_ids for b in blocks]),
            activity_nodes=np.concatenate([b.edge_dst for b in blocks]),
            features=np.concatenate([b.features for b in blocks]),
            feature_mask=np.concatenate([b.feature_valid_mask for b in blocks]).astype(np.bool_),
            has_features=np.concatenate([b.has_valid_features for b in blocks]),
            valid_history=np.concatenate([b.valid_history_mask for b in blocks]),
            **event_times,
        )
    temp.replace(path)


def read_prepared_bundle(path: Path, *, synthetic: bool) -> CausalDatasetBundle:
    with np.load(path, allow_pickle=False) as packed:
        meta = json.loads(packed["metadata"].item())
        version = meta["schema_version"]
        fields = SCHEMA | ({"event_timestamps"} if version == 2 else set())
        if set(packed.files) != fields:
            raise ValueError("Unexpected fields in the label-free artifact")
        if version not in (1, 2) or meta["synthetic"] is not synthetic:
            raise ValueError("Input class does not match the authorized worker task")
        arrays = {name: packed[name] for name in fields - {"metadata"}}

    nodes = meta["stable_nodes"]
    is_user = np.array([key.startswith("u_") for key in nodes], dtype=bool)
    if len(set(nodes)) != len(nodes) or not all(key.startswith(("u_", "i_")) for key in nodes):
        raise ValueError("Invalid typed node identity table")
    users, items = arrays["user_nodes"], arrays["activity_nodes"]
    if (users < 0).any() or (items < 0).any() or (users >= len(nodes)).any() or (items >= len(nodes)).any():
        raise ValueError("Node indices outside the published identity table")
    if not is_user[users].all() or is_user[items].any():
        raise ValueError("Event endpoint has the wrong node type")

    times, offsets = arrays["timestamps"], arrays["offsets"]
    counts = meta["blocks_per_split"]
    if (len(counts) != len(SPLITS) or any(x < 1 for x in counts)
            or sum(counts) != len(times) or len(offsets) != len(times) + 1
            or offsets[0] != 0 or offsets[-1] != len(users)
            or not np.all(np.diff(offsets) > 0) or not np.all(np.diff(times) > 0)):
        raise ValueError("Invalid timestamp partition")
    features = arrays["features"]
    if features.ndim != 2 or features.shape != arrays["feature_mask"].shape:
        raise ValueError("Feature and availability shapes differ")
    if any(len(arrays[k]) != len(users) for k in fields - {"metadata", "offsets", "timestamps"}):
        raise ValueError("Misaligned event arrays")

    event_times = arrays.get("event_timestamps")
    if event_times is not None:
        starts, ends = offsets[:-1], offsets[1:] - 1
        if (not np.isfinite(event_times).all() or not np.all(np.diff(event_times) >= 0)
                or not np.array_equal(event_times[starts], times)
                or not np.all(event_times[ends[:-1]] < times[1:])):
            raise ValueError("Packed blocks broke original timestamp identity or chronology")

    blocks = {split: [] for split in SPLITS}
    block_id = 0
    for split, count in zip(SPLITS, counts):
        for _ in range(count):
            rows = slice(offsets[block_id], offsets[block_id + 1])
            target_users = users[rows]
            blocks[split].append(TimeBlock(
                timestamp=float(times[block_id]),
                event_ids=arrays["event_ids"][rows],
                node_ids=target_users,
                stable_ids=[nodes[node] for node in target_users],
                features=features[rows],
                feature_valid_mask=arrays["feature_mask"][rows].astype(np.float32),
                has_valid_features=arrays["has_features"][rows],
                split=split,
                edge_src=target_users,
                edge_dst=items[rows],
                valid_history_mask=arrays["valid_history"][rows],
                event_timestamps=event_times[rows] if event_times is not None else None,
            ))
            block_id += 1

    return CausalDatasetBundle(
        dataset_name=meta["dataset"], protocol="pre_event", num_nodes=len(nodes),
        feature_dim=features.shape[1],
        id_to_idx={key: i for i, key in enumerate(nodes) if is_user[i]}, idx_to_id=nodes,
        train_blocks=blocks["train"], val_blocks=blocks["val"], test_blocks=blocks["test"],
        split_metadata=meta["split_metadata"],
    )
