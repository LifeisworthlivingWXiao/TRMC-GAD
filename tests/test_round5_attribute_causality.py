"""Causality guard for the streaming attribute channel added in Round 5B."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.baselines.phase2_models import BASELINES
from src.models.edge_smoke import EdgeState


def make_state(events: int = 4, nodes: int = 6) -> tuple[EdgeState, np.ndarray]:
    attributes = np.arange(events * 2, dtype=np.float32).reshape(events, 2)
    return EdgeState(nodes, neighbors=2, attributes=attributes), attributes


def test_attribute_state_is_empty_before_commit():
    state, _ = make_state()
    assert not state.node_attr.any()
    torch_ids = np.array([0, 2])
    inputs = state.inputs(torch_ids, 1.0, torch.device("cpu"))
    assert inputs["x"].shape[1] == 5, "three base channels plus two attribute channels"
    tail = inputs["x"][:, -2:].numpy()
    assert np.allclose(tail, 0.0), "attribute channels must stay silent before the event is observed"


def test_commit_writes_only_observed_rows_and_keeps_causality():
    state, attributes = make_state()
    out = {"z_det": torch.zeros(2, 64), "dst_z_det": torch.zeros(2, 64),
           "aT": torch.zeros(2), "z_hat_det": torch.zeros(2, 64)}
    state.commit(np.array([1, 3]), np.array([0, 2]), 5.0, out, attribute_rows=(0, 2))
    assert np.allclose(state.node_attr[1], attributes[0])
    assert np.allclose(state.node_attr[3], attributes[1])
    assert not state.node_attr[0].any() and not state.node_attr[2].any(), "destinations stay unaffected"
    untouched = np.array([4])
    probe = state.inputs(untouched, 6.0, torch.device("cpu"))["x"][:, -2:].numpy()
    assert np.allclose(probe, 0.0), "no attribute may leak to unobserved nodes"


def test_second_commit_overwrites_with_latest_state_only():
    state, attributes = make_state()
    out = {"z_det": torch.zeros(1, 64), "dst_z_det": torch.zeros(1, 64),
           "aT": torch.zeros(1), "z_hat_det": torch.zeros(1, 64)}
    state.commit(np.array([1]), np.array([0]), 5.0, out, attribute_rows=(0, 1))
    state.commit(np.array([1]), np.array([2]), 9.0, out, attribute_rows=(2, 3))
    assert np.allclose(state.node_attr[1], attributes[2]), "only the most recent state survives"
    assert not state.node_attr[0].any() or np.allclose(state.node_attr[0], 0.0)


def test_source_worker_pre_event_attribute_rows_have_correct_keys(tmp_path):
    from src.data.wikipedia import build_pre_event_bundle

    u = np.array([80, 81, 80, 80, 80, 81, 80, 81])
    v = np.array([80, 81, 81, 80, 80, 81, 81, 80])
    t = np.arange(len(u), dtype=float)
    ids = np.arange(500, 500 + len(u))
    attrs = np.arange(len(u), dtype=np.float32)[:, None]
    args = (None, tmp_path, "reddit_fixture", (0.5, 0.5, 0.0), True,
            Path(__file__), "local", "user", 2)
    bounds = {"train_count": 4, "val_count": 4, "train_ts_range": [0., 3.],
              "val_ts_range": [4., 7.]}
    first, _, _ = build_pre_event_bundle(u, v, t, ids, attrs, *args, validation_prefix=bounds)
    revised = attrs.copy()
    revised[4] += 1000
    revised[5] -= 1000
    second, _, _ = build_pre_event_bundle(u, v, t, ids, revised, *args, validation_prefix=bounds)
    np.testing.assert_array_equal(first.val_blocks[0].event_ids, ids[4:6])
    np.testing.assert_array_equal(first.val_blocks[0].features, second.val_blocks[0].features)
    assert not np.array_equal(first.val_blocks[1].features, second.val_blocks[1].features)


@pytest.mark.parametrize("method", BASELINES)
def test_round4_baseline_reads_committed_event_attributes_only(method):
    import pandas as pd
    from src.baselines.phase2_replay import replay_baseline

    n = 1024
    events = pd.DataFrame({"event_id": np.arange(1000, 1000+n),
                           "user_id": np.resize(np.array([20, 21, 22, 23]), n),
                           "item_id": np.resize(np.array([21, 22, 23, 20]), n),
                           "timestamp": np.arange(n, dtype=float)})
    q = events.iloc[:0].assign(score_time=pd.Series(dtype=float))
    attrs = np.zeros((n, 1), dtype=np.float32)
    attrs[252:256] = .25
    attrs[508:512] = .5
    altered = attrs.copy()
    altered[512:768] = 1
    before, after = [], []
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    base = replay_baseline(method, events, q, 512, "cpu",
                           edge_attributes=attrs, bipartite=True, trace=before)
    change = replay_baseline(method, events, q, 512, "cpu",
                             edge_attributes=altered, bipartite=True, trace=after)
    np.testing.assert_array_equal(before[0][0][:, -1], np.tanh(attrs[508, 0]))
    np.testing.assert_array_equal(before[0][0], after[0][0])
    np.testing.assert_array_equal(base.final_score.iloc[:256], change.final_score.iloc[:256])
    assert not np.array_equal(before[1][0], after[1][0])


def test_edge_attributes_cannot_be_node_indexed_or_read_from_current_block():
    import pandas as pd
    from src.models.edge_smoke import run_edge_smoke

    n = 24
    events = pd.DataFrame({"event_id": np.arange(n), "user_id": np.arange(n) % 4,
                           "item_id": 4 + np.arange(n) % 4,
                           "timestamp": np.arange(n, dtype=float)})
    queries = pd.DataFrame({"event_id": [99], "user_id": [1], "item_id": [7],
                            "timestamp": [13.], "score_time": [12.]})
    attrs = np.arange(n, dtype=np.float32)[:, None] / n
    altered = attrs.copy()
    altered[12:16] += 100
    before, after, no_queries = [], [], []
    def replay(values, q, trace):
        return run_edge_smoke(events, q, 12, torch.device("cpu"), "M4",
                              block_rows=4, attributes=values, trace=trace)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    first = replay(attrs, queries, before)
    second = replay(altered, queries, after)
    without = replay(attrs, queries.iloc[:0], no_queries)
    pd.testing.assert_frame_equal(first[first.event_id < 99].reset_index(drop=True), without)
    np.testing.assert_array_equal(before[3]["x"], after[3]["x"])
    assert not np.array_equal(before[4]["x"], after[4]["x"])
    raw = ["raw_sS", "raw_sA", "raw_sT"]
    np.testing.assert_array_equal(first.set_index("event_id").loc[[12, 13, 14, 15, 99], raw],
                                  second.set_index("event_id").loc[[12, 13, 14, 15, 99], raw])
    for expected, actual in zip(no_queries, before, strict=True):
        for field in expected:
            np.testing.assert_array_equal(expected[field], actual[field])
    with pytest.raises(ValueError, match="one float32 attribute row per real event"):
        replay(attrs[:8], queries, [])
