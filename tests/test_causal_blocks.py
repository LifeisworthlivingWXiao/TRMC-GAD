"""Validate packed, cutoff-based causal batches and nonfatal Windows heartbeats."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts.audit_mvp import audit_single_run
from scripts.run_mvp import _run_neural_epoch, run_single_experiment
from src.data.base_temporal import pre_event_block_ranges, SparseTemporalGraphIndex
from src.data.prepared_events import read_prepared_bundle, write_prepared_bundle
from src.data.synthetic_factory import generate_synthetic_jodie_csv
from src.data.wikipedia import load_jodie_wikipedia_causal
from src.models.reliability import HistoryRingBuffer, ReliabilityScaleStats
from src.models.trmc_gad import TRMCGADModel
from src.utils import atomic_state


def test_packing_keeps_split_boundaries_and_whole_original_timestamps():
    times = np.r_[[1] * 255, [2] * 2, [3], [4] * 3, [5]]
    splits = np.repeat(["train", "val", "test"], [258, 3, 1])
    assert list(pre_event_block_ranges(times, splits, 256)) == [
        (0, 255), (255, 258), (258, 261), (261, 262),
    ]
    with pytest.raises(ValueError, match="above cap"):
        list(pre_event_block_ranges(np.ones(257), np.repeat("train", 257), 256))


def test_cutoff_features_hide_all_current_block_events_and_keep_join_keys(tmp_path):
    path = generate_synthetic_jodie_csv(tmp_path / "events.csv", num_events=180)
    ordinary, original, _ = load_jodie_wikipedia_causal(path, tmp_path / "original", export_labels=False)
    packed, manifest, _ = load_jodie_wikipedia_causal(path, tmp_path / "packed", causal_block_rows=16, export_labels=False)
    assert manifest["split_hash_sha256"] == original["split_hash_sha256"]
    assert ordinary.split_metadata == packed.split_metadata

    scores_block = packed.test_blocks[0]
    assert scores_block.commit_time > scores_block.timestamp
    raw = pd.read_csv(path)
    changed = tmp_path / "changed.csv"
    raw.loc[scores_block.event_ids, "f0"] += 3000
    raw.to_csv(changed, index=False)
    other, _, _ = load_jodie_wikipedia_causal(changed, tmp_path / "mutated", causal_block_rows=16, export_labels=False)
    for a, b in zip(packed.train_blocks + packed.val_blocks + packed.test_blocks[:1],
                    other.train_blocks + other.val_blocks + other.test_blocks[:1]):
        np.testing.assert_array_equal(a.event_timestamps, b.event_timestamps)
        np.testing.assert_array_equal(a.features, b.features)
        np.testing.assert_array_equal(a.valid_history_mask, b.valid_history_mask)
    assert any(not np.array_equal(a.features, b.features)
               for a, b in zip(packed.test_blocks[1:], other.test_blocks[1:]))

    path = tmp_path / "bundle.npz"
    write_prepared_bundle(packed, path, synthetic=True)
    reopened = read_prepared_bundle(path, synthetic=True)
    for a, b in zip(packed.test_blocks, reopened.test_blocks):
        assert a.timestamp == b.timestamp and a.commit_time == b.commit_time
        np.testing.assert_array_equal(a.event_timestamps, b.event_timestamps)
        np.testing.assert_array_equal(a.event_ids, b.event_ids)


def test_one_packed_forward_step_and_commit_in_order(tmp_path, monkeypatch):
    path = generate_synthetic_jodie_csv(tmp_path / "events.csv", num_events=90)
    bundle, _, _ = load_jodie_wikipedia_causal(path, tmp_path / "bundled", causal_block_rows=12, export_labels=False)
    pair = bundle.train_blocks[:2]
    assert all(block.commit_time > block.timestamp for block in pair)
    bundle = replace(bundle, train_blocks=pair)
    cfg = yaml.safe_load(Path("configs/mvp_4060_v1.3.yaml").read_text(encoding="utf-8"))
    graph = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)
    history = HistoryRingBuffer(bundle.num_nodes, 64, 8)
    model = TRMCGADModel(in_dim=bundle.feature_dim, mode="M4")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trace = []
    base_forward, base_step, base_graph, base_history = model.forward_microbatch, optimizer.step, graph.add_edges, history.commit_atomic_block

    def forward(**kwargs):
        trace.append(("forward", len(kwargs["target_node_ids"])))
        if len(trace) == 1:
            assert kwargs["edge_index"].numel() == 0
            assert not kwargs["hist_lengths"].any()
        return base_forward(**kwargs)

    def step(*args, **kwargs):
        trace.append(("step", None))
        return base_step(*args, **kwargs)

    def commit_graph(src, dst, timestamp):
        trace.append(("graph", timestamp))
        return base_graph(src, dst, timestamp)

    def commit_history(*args, **kwargs):
        trace.append(("history", kwargs["timestamp"]))
        return base_history(*args, **kwargs)

    monkeypatch.setattr(model, "forward_microbatch", forward)
    monkeypatch.setattr(optimizer, "step", step)
    monkeypatch.setattr(graph, "add_edges", commit_graph)
    monkeypatch.setattr(history, "commit_atomic_block", commit_history)
    _, scores, updates = _run_neural_epoch(
        model, bundle, "train", ReliabilityScaleStats(k0=4., tau_d=2., d0=3.),
        cfg, torch.device("cpu"), optimizer, 42, 0, 0, history_buf=history,
        graph_idx=graph, collect_raw_scores=True,
    )
    assert updates == 2
    expected = [item for block in pair for item in (
        ("forward", len(block.event_ids)), ("step", None),
        ("graph", block.commit_time), ("history", block.commit_time),
    )]
    assert trace == expected
    np.testing.assert_array_equal(scores["timestamp"], np.concatenate([b.event_timestamps for b in pair]))
    np.testing.assert_array_equal(scores["score_time"], np.repeat([b.timestamp for b in pair], [len(b.event_ids) for b in pair]))


def test_packed_m0_scores_recompute_with_independent_labels(tmp_path):
    path = generate_synthetic_jodie_csv(tmp_path / "events.csv", num_events=100)
    bundle, _, _ = load_jodie_wikipedia_causal(path, tmp_path / "prep", causal_block_rows=9, export_labels=True)
    config = yaml.safe_load(Path("configs/mvp_4060_v1.3.yaml").read_text(encoding="utf-8"))
    run = tmp_path / "run"
    run_single_experiment(bundle, "M0", config, run, force_cpu=True)
    report = audit_single_run(run, bundle.labels_path, "M0", recompute_atol=1e-10, block_col="score_time")
    assert report["audit"]["passed"]
    scores = pd.read_parquet(run / "scores.parquet")
    assert (scores["score_time"] < scores["timestamp"]).any()


def test_status_failure_is_only_advisory_after_ten_retries(tmp_path, monkeypatch, caplog):
    attempts = []
    waits = []

    def error(*args):
        attempts.append(True)
        raise PermissionError("sharing conflict")

    monkeypatch.setattr(atomic_state.os, "replace", error)
    monkeypatch.setattr(atomic_state.time, "sleep", waits.append)
    assert atomic_state.write_json(tmp_path / "workflow_status.json", {"ready": True}, advisory=True) is False
    assert len(attempts) == 11 and len(waits) == 10 and waits[0] < waits[-1]
    assert "Status update deferred" in caplog.text
    with pytest.raises(PermissionError):
        atomic_state.write_json(tmp_path / "score_freeze.json", {}, advisory=False)
