import numpy as np
import pandas as pd
import torch

from src.models.edge_smoke import run_edge_smoke
from src.models.losses import temporal_contrastive_loss_and_score
from src.models.reliability import (
    ReliabilityScaleStats, compute_reliability_numpy, compute_reliability_torch,
    fit_train_reliability_reference,
)
from src.models.trmc_gad import TRMCGADModel
from src.utils.seed import set_global_seed


def test_edge_pair_temporal_loss_active_and_grad_nonzero(tmp_path):
    sources = np.tile(np.arange(8), 7)
    events = pd.DataFrame({
        "event_id": np.arange(len(sources)), "user_id": sources,
        "item_id": (sources + np.repeat(np.arange(1, 8), 8)) % 8,
        "timestamp": np.repeat(np.arange(7), 8).astype(float),
    })
    query = pd.DataFrame({"event_id": [60], "user_id": [1], "item_id": [4],
                          "timestamp": [5.0], "score_time": [5.0]})
    trace_with, trace_without = [], []
    checkpoint = tmp_path / "trained.pt"
    stats = {}
    injected = run_edge_smoke(events, query, 40, torch.device("cpu"), "M4", trace_with,
                              checkpoint=checkpoint, timing=stats, reliability_q75=True, block_rows=8)
    unmodified = run_edge_smoke(events, query.iloc[:0], 40, torch.device("cpu"), "M4", trace_without,
                                 reliability_q75=True, block_rows=8)
    outcome = stats["epoch_diagnostics"][0]
    assert outcome["mean_loss_T"] > 0 and outcome["max_temporal_grad"] > 0
    assert 0 < outcome["queue_peak"] <= 1024
    set_global_seed(42)
    initial = TRMCGADModel(in_dim=3, mode="M4").state_dict()
    trained = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    # AdamW's small decay alone cannot explain this change.
    assert max((trained[k] - initial[k]).abs().max().item()
               for k in trained if k.startswith("temporal_gru.")) > 1e-5
    pd.testing.assert_frame_equal(injected[injected.split != "query"].reset_index(drop=True), unmodified)
    assert len(trace_with) == len(trace_without) == 7
    for a, b in zip(trace_with, trace_without, strict=True):
        for field in a:
            np.testing.assert_array_equal(a[field], b[field])
    assert trace_with[-1]["queue_node_ids"].size > 0
    assert (trace_with[-1]["queue_timestamps"] < 6).all()
    frozen_trace = []
    frozen = run_edge_smoke(events, query, 40, torch.device("cpu"), "M4", frozen_trace,
                            checkpoint=checkpoint, reliability_q75=True, block_rows=8, frozen_replay=True)
    pd.testing.assert_frame_equal(injected, frozen, check_exact=True)
    for old, new in zip(trace_with, frozen_trace, strict=True):
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])


def test_edge_negative_loss_discards_both_endpoints():
    def run(pool):
        z = torch.tensor([[1., 0.]])
        pred = torch.tensor([[0.1, 0.5]], requires_grad=True)
        loss, _, details = temporal_contrastive_loss_and_score(
            z, pred, torch.ones(1), torch.ones(1), torch.tensor([4]), pool,
            torch.tensor([3, 4, 5]), exclude_node_ids=torch.tensor([3]),
        )
        loss.backward()
        assert details["valid_temporal"] == 1
        return loss.detach(), pred.grad
    a = run(torch.tensor([[1., 0.], [1., 0.], [0., 1.]]))
    b = run(torch.tensor([[0., 1.], [0., 1.], [0., 1.]]))
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_q75_reference_matches_active_training_quantile_and_keeps_cold_mask():
    hist = np.array([0, 1, 2, 4, 8, 8])
    recency = np.array([np.nan, 1, 8, 5, 1, 0.5])
    degree = np.array([0, 1, 1, 3, 7, 14])
    baseline = ReliabilityScaleStats(k0=3.0, tau_d=2.0, d0=4.0)
    mask, raw, _ = compute_reliability_numpy(hist, recency, degree, baseline)
    calibrated = fit_train_reliability_reference(baseline, hist, recency, degree)
    assert calibrated.r_ref == np.quantile(raw[mask > 0], .75)
    assert calibrated.reference_observations == 4
    cold, reliability, train = compute_reliability_numpy(hist, recency, degree, calibrated)
    np.testing.assert_allclose(reliability, np.minimum(1, raw/calibrated.r_ref))
    np.testing.assert_array_equal(cold, mask)
    assert reliability[:2].tolist() == train[:2].tolist() == [0, 0]
    tensors = [torch.as_tensor(x) for x in (hist, recency, degree)]
    for a, b in zip((cold, reliability, train), compute_reliability_torch(*tensors, calibrated), strict=True):
        np.testing.assert_allclose(a, b.numpy(), rtol=1e-6, atol=1e-7)



def test_structural_edge_future_and_query_isolation(tmp_path):
    sources = np.tile(np.arange(8), 7)
    events = pd.DataFrame({
        "event_id": np.arange(len(sources)), "user_id": sources,
        "item_id": (sources + np.repeat(np.arange(1, 8), 8)) % 8,
        "timestamp": np.repeat(np.arange(7), 8).astype(float),
    })
    query = pd.DataFrame({"event_id": [60], "user_id": [1], "item_id": [4],
                          "timestamp": [5.0], "score_time": [5.0]})
    trace_with, trace_without = [], []
    checkpoint = tmp_path / "trained.pt"
    stats = {}
    injected = run_edge_smoke(events, query, 40, torch.device("cpu"), "M4", trace_with,
                              checkpoint=checkpoint, timing=stats, reliability_q75=True, block_rows=8, structural=True)
    unmodified = run_edge_smoke(events, query.iloc[:0], 40, torch.device("cpu"), "M4", trace_without,
                                 reliability_q75=True, block_rows=8, structural=True)
    outcome = stats["epoch_diagnostics"][0]
    assert outcome["mean_loss_T"] > 0 and outcome["max_temporal_grad"] > 0
    assert 0 < outcome["queue_peak"] <= 1024
    set_global_seed(42)
    initial = TRMCGADModel(in_dim=19, mode="M4").state_dict()
    trained = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    # AdamW's small decay alone cannot explain this change.
    assert max((trained[k] - initial[k]).abs().max().item()
               for k in trained if k.startswith("temporal_gru.")) > 1e-5
    pd.testing.assert_frame_equal(injected[injected.split != "query"].reset_index(drop=True), unmodified)
    assert len(trace_with) == len(trace_without) == 7
    for a, b in zip(trace_with, trace_without, strict=True):
        for field in a:
            np.testing.assert_array_equal(a[field], b[field])
    assert trace_with[-1]["queue_node_ids"].size > 0
    assert (trace_with[-1]["queue_timestamps"] < 6).all()


    future = events.copy()
    future.loc[future.timestamp == 6, "item_id"] = 0
    changed = run_edge_smoke(future, query, 40, torch.device("cpu"), "M4",
                             block_rows=8, structural=True, reliability_q75=True)
    earlier = injected.event_id.lt(48) | injected.event_id.eq(60)
    pd.testing.assert_frame_equal(injected[earlier].reset_index(drop=True),
                                  changed[changed.event_id.isin(injected.loc[earlier,"event_id"])].reset_index(drop=True))

