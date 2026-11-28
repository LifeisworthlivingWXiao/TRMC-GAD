"""Compliance checks apply to the actual six adapters and their shared replay."""

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.phase2a_uci import MATCHED, load_queries, uci_inputs
from src.baselines.phase2_models import BASELINES
from src.baselines.phase2_replay import replay_baseline
from src.models.edge_smoke import run_edge_smoke
from src.models.trmc_gad import TRMCGADModel

torch.set_num_threads(min(torch.get_num_threads(), 4))


def fixture_graph():
    batch = np.arange(32)
    source = np.tile(np.arange(8), 4)
    dest = (source + batch // 8 + 1) % 8
    events = pd.DataFrame({"event_id": batch, "user_id": source, "item_id": dest,
                           "timestamp": np.repeat(np.arange(4), 8).astype(float)})
    queries = pd.DataFrame({"event_id": [64, 65], "user_id": [2, 4], "item_id": [5, 7],
                            "timestamp": [2.0, 3.0], "score_time": [2.0, 2.0]})
    return events, queries


@pytest.mark.parametrize("method", BASELINES)
def test_baseline_protocol_no_label_future_or_query_commit(method):
    events, queries = fixture_graph()
    with pytest.raises(ValueError, match="label-free"):
        replay_baseline(method, events.assign(rating=1), queries, 16, "cpu", scoring_mode="edge_pair")
    with pytest.raises(ValueError, match="label-free"):
        replay_baseline(method, events, queries.assign(state_label=1), 16, "cpu", scoring_mode="edge_pair")
    before = []
    scores = replay_baseline(method, events, queries.iloc[:0], 16, "cpu", scoring_mode="edge_pair", trace=before)
    after = []
    injected = replay_baseline(method, events, queries, 16, "cpu", scoring_mode="edge_pair", trace=after)
    pd.testing.assert_frame_equal(scores.reset_index(drop=True), injected[injected.event_id < 64].reset_index(drop=True))
    for a, b in zip(before, after, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    revised = events.copy()
    revised.loc[revised.index >= 28, "item_id"] = 7
    revised.loc[revised.index >= 28, "timestamp"] = 4
    changed = replay_baseline(method, revised, queries.iloc[:0], 16, "cpu", scoring_mode="edge_pair")
    np.testing.assert_allclose(scores.final_score.iloc[:12], changed.final_score.iloc[:12], atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("mode", ["M0", "M1", "M2", "M3", "M4"])
def test_edge_pair_modes_and_seed_determinism(mode):
    events, queries = fixture_graph()
    first = run_edge_smoke(events, queries, 16, torch.device("cpu"), mode, seed=42)
    second = run_edge_smoke(events, queries, 16, torch.device("cpu"), mode, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == len(events) + len(queries)
    if mode != "M0":
        torch.manual_seed(42)
        x = TRMCGADModel(3, mode=mode).attr_decoder
        torch.manual_seed(43)
        y = TRMCGADModel(3, mode=mode).attr_decoder
        assert not torch.equal(next(x.parameters()), next(y.parameters()))
    else:
        pd.testing.assert_frame_equal(first, run_edge_smoke(events, queries, 16, torch.device("cpu"), mode, seed=43))


def test_uci_matched_query_anchors():
    events, split = uci_inputs()
    q = load_queries(MATCHED)
    a = events.set_index("event_id").loc[q.anchor_event_id]
    pairs = set(zip(events.user_id, events.item_id))
    assert np.array_equal(a.user_id, q.user_id) and np.array_equal(a.timestamp, q.timestamp)
    np.testing.assert_array_equal(q.score_time.values <= q.timestamp.values, True)
    assert not pairs.intersection(zip(q.user_id, q.item_id))
    for cutoff, group in q.groupby("score_time"):
        prior = events.loc[events.timestamp < cutoff]
        assert set(group.item_id) <= set(prior.user_id) | set(prior.item_id)

def test_checkpointed_baseline_pause_preserves_scores(tmp_path):
    from src.baselines.phase2_replay import ResourcePause
    events, query=fixture_graph()
    setup=dict(scoring_mode="edge_pair",seed=42)
    expected=replay_baseline("RustGraph-Causal",events,query,16,"cpu",**setup)
    path=tmp_path/"last.pt"
    with pytest.raises(ResourcePause,match="Saved training checkpoint"):
        replay_baseline("RustGraph-Causal",events,query,16,"cpu",checkpoint=path,pause=lambda:True,**setup)
    actual=replay_baseline("RustGraph-Causal",events,query,16,"cpu",checkpoint=path,**setup)
    pd.testing.assert_frame_equal(expected,actual)


def test_uci_dual_matched_endpoint_buckets_are_legal():
    from scripts.phase2a_dual_matched import CSV, COUNT_BINS, GAP_BINS
    events, split=uci_inputs()
    queries=load_queries(CSV)
    real=events.set_index("event_id")
    assert queries.anchor_event_id.is_unique
    assert np.array_equal(real.loc[queries.anchor_event_id,"user_id"],queries.user_id)
    assert np.array_equal(real.loc[queries.anchor_event_id,"timestamp"],queries.timestamp)
    pairs=set(zip(events.user_id,events.item_id))
    assert not pairs.intersection(zip(queries.user_id,queries.item_id))
    for cutoff,group in queries.groupby("score_time"):
        prior=events[events.timestamp<cutoff]
        incident=pd.concat([prior[["user_id","timestamp"]].rename(columns={"user_id":"node"}),
                            prior[["item_id","timestamp"]].rename(columns={"item_id":"node"})])
        counts=incident.groupby("node").size()
        latest=incident.groupby("node").timestamp.max()
        for key in (group.item_id,real.loc[group.anchor_event_id,"item_id"]):
            assert np.array_equal(np.searchsorted(COUNT_BINS,counts.loc[key],side="right"),group.destination_count_bin)
            # The protocol records the commit time of the block. Its test
            # recomputes count buckets and direct candidate time legality.
            assert (latest.loc[key]<cutoff).all()
