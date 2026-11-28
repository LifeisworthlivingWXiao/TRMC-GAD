"""Lock the matched UCI validation queries and compare activity distributions."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from scripts.phase2a_source import PROJECT, ROOT, SMOKE, load_json
from src.data.base_temporal import pre_event_block_ranges
from src.data.phase2_protocol import topology_events
from src.utils.atomic_state import write_json

UNIFORM = SMOKE / "uci_message_val_0.05.csv"
MATCHED = ROOT / "uci_message_val_source_matched_0.05.csv"


def load_queries(path):
    verified = hashlib.sha256(path.read_bytes()).hexdigest()
    if verified != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Query SHA-256 mismatch: {path}")
    return pd.read_csv(path, float_precision="round_trip")


def source_matched_queries(events, split, ratio=0.05, seed=2026, *, split_name="val", block_rows=256):
    """Use the same anchor draw as Uniform-Seen and keep its source/time exactly."""
    train = split["train_count"]
    val_end = train + split["val_count"]
    if split_name not in ("val", "test"):
        raise ValueError(split_name)
    first = train if split_name == "val" else val_end
    stop = val_end if split_name == "val" else val_end + split["test_count"]
    prefix = events.iloc[:stop]
    times = prefix.timestamp.to_numpy()
    rng = np.random.default_rng(seed)
    anchors = set(rng.choice(np.arange(first, stop), round(ratio * (stop - first)), replace=False))
    excluded = events.groupby("user_id").item_id.agg(set).to_dict()
    seen = set()
    rows = []
    tags = np.where(np.arange(stop) < train, "train", np.where(np.arange(stop) < val_end, "val", "test"))
    blocks = pre_event_block_ranges(times, tags, block_rows)
    start_id = (3 if split_name == "val" else 4) * len(events)
    for a, b in blocks:
        block = prefix.iloc[a:b]
        for i in sorted(anchors.intersection(range(a, b))):
            anchor = prefix.iloc[i]
            source = int(anchor.user_id)
            legal = sorted(seen.difference(excluded.get(source, set()), {source}))
            if not legal:
                raise ValueError(f"No legal replacement for anchor {int(anchor.event_id)}")
            destination = int(rng.choice(legal))
            rows.append((start_id + len(rows), source, destination, times[i], times[a], int(anchor.event_id)))
        seen.update(block.user_id)
        seen.update(block.item_id)
    return pd.DataFrame(rows, columns=["event_id", "user_id", "item_id", "timestamp", "score_time", "anchor_event_id"])


def uci_inputs():
    folder = PROJECT / "data/uci_message"
    manifest = load_json(folder / "dataset_manifest.json")
    events = topology_events("uci_message", folder / manifest["file"], float("inf")).reset_index(drop=True)
    events.event_id = events.index
    return events, manifest["split_metadata"]


def activity_snapshot(events, cutoff, outgoing, incident, last_source, last_incident, kind):
    source = events.user_id.to_numpy()
    destination = events.item_id.to_numpy()
    source_count = outgoing[source]
    source_gap = cutoff - last_source[source]
    return pd.DataFrame({
        "event_id": events.event_id.to_numpy(), "score_time": cutoff, "kind": kind,
        "source_prior_events": incident[source], "destination_prior_events": incident[destination],
        "source_gap_seconds": cutoff - last_incident[source],
        "destination_gap_seconds": cutoff - last_incident[destination],
        "source_outgoing_prior_events": source_count, "source_outgoing_gap_seconds": source_gap,
        "final_score": np.where(source_count > 0, np.log1p(np.nan_to_num(source_gap, nan=0)) - np.log1p(source_count), 0.0),
    })


def build_diagnosis(prefix, uniform, matched, train):
    timestamps = prefix.timestamp.to_numpy()
    node_count = int(max(prefix.user_id.max(), prefix.item_id.max())) + 1
    outgoing = np.zeros(node_count, dtype=np.int64)
    incident = outgoing.copy()
    last_source = np.full(node_count, np.nan)
    last_incident = last_source.copy()
    sets = {kind: dict(iter(table.groupby("score_time"))) for kind, table in
            (("uniform", uniform), ("source_matched", matched))}
    rows = []
    for a, b in pre_event_block_ranges(timestamps, np.where(np.arange(len(prefix)) < train, "train", "val"), 256):
        block = prefix.iloc[a:b]
        cutoff = timestamps[a]
        if a >= train:
            rows.append(activity_snapshot(block, cutoff, outgoing, incident, last_source, last_incident, "real"))
            for kind, groups in sets.items():
                if cutoff in groups:
                    rows.append(activity_snapshot(groups[cutoff], cutoff, outgoing, incident, last_source, last_incident, kind))
        source = block.user_id.to_numpy()
        dest = block.item_id.to_numpy()
        both = np.r_[source, dest]
        np.add.at(outgoing, source, 1)
        np.add.at(incident, both, 1)
        last_source[source] = timestamps[b - 1]
        last_incident[both] = timestamps[b - 1]
    return pd.concat(rows, ignore_index=True)


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    events, split = uci_inputs()
    uniform = load_queries(UNIFORM)
    matched = source_matched_queries(events, split)
    if not np.array_equal(uniform[["timestamp", "score_time"]], matched[["timestamp", "score_time"]]):
        raise ValueError("Matched control did not inherit Uniform-Seen anchor draw")
    data = matched.to_csv(index=False).encode("utf8")
    digest = hashlib.sha256(data).hexdigest()
    if MATCHED.is_file():
        if data != MATCHED.read_bytes():
            raise ValueError("Existing matched queries differ from deterministic draw")
    else:
        with MATCHED.open("xb") as stream:
            stream.write(data)
    MATCHED.with_suffix(".sha256").write_text(digest + "\n", encoding="ascii")
    stop = split["train_count"] + split["val_count"]
    diagnostics = build_diagnosis(events.iloc[:stop], uniform, matched, split["train_count"])
    by_id = diagnostics.set_index("event_id", verify_integrity=True)
    assert np.array_equal(by_id.loc[matched.anchor_event_id, "final_score"], by_id.loc[matched.event_id, "final_score"])
    groups = dict(iter(diagnostics.groupby("kind")))
    groups["anchor_real"] = by_id.loc[matched.anchor_event_id]
    columns = [col for col in diagnostics if col.endswith(("_seconds", "_events"))]
    report = {
        "protocol": "Counts and elapsed seconds from real committed blocks at cutoff; gap medians conditional on prior interaction.",
        "groups": {
            kind: {"rows": len(df), "medians": {col: float(df[col].median()) for col in columns},
                   "missing_gap_rates": {col: float(df[col].isna().mean()) for col in columns if col.endswith("_seconds")}}
            for kind, df in groups.items()
        },
        "source_matched_sha256": digest, "same_source_score_for_all_pairs": True,
    }
    write_json(ROOT / "uci_shortcut_diagnosis.json", report)
    diagnostics[["event_id", "score_time", "final_score"]].to_parquet(ROOT / "uci_frequency_scores.parquet", index=False)
    print(json.dumps(report, indent=2))
    return matched


if __name__ == "__main__":
    prepare()
