"""Synthetic checks for eligibility inventory and paired time clusters."""
import numpy as np
import pytest

from scripts.audit_phase4_mathoverflow_topology import inventory
from src.utils.confirmatory_bootstrap import paired_intervals


def test_topology_inventory_measures_unsorted_window_and_filters_loops():
    table = np.array([[1, 2, 1], [2, 3, 3], [4, 5, 5], [3, 3, 7], [1, 2, 6], [1, 2, 1]])
    audit = inventory(table, prefix_rows=2, cutoff=5)
    assert audit["physical_adjacent_inversions"] == 2
    assert audit["candidate_raw_rows"] == 3
    assert audit["candidate_nonself_rows"] == 2
    assert audit["candidate_rows_from_screened_physical_prefix"] == 0
    assert audit["candidate_history_visible_both_endpoints_at_window_start"] == 1
    assert audit["repeated_triples_beyond_first"] == 1


def test_shared_resamples_give_exactly_zero_delta_for_identical_models():
    target = np.tile([0, 1], 12)
    block = np.repeat(np.arange(12) * 16, 2)
    scores = np.vstack([target, target[::-1]])
    receipt = paired_intervals(target, block, 192, scores, scores, scale=16)
    assert receipt["valid_replicates"] == 1000
    for result in receipt["metrics"].values():
        assert result == {"delta_seed_mean": 0.0, "ci95": [0.0, 0.0]}


def test_clusters_retain_original_empty_block_positions_and_seed_pairing():
    target = np.tile([0, 1], 3)
    block = np.repeat([0, 32, 48], 2)
    old = np.zeros((1, len(target)))
    receipt = paired_intervals(target, block, 64, old, target[None, :], scale=16)
    assert receipt["clusters"] == 4
    assert receipt["metrics"]["ap"] == {"delta_seed_mean": 0.5, "ci95": [0.5, 0.5]}
    assert receipt["metrics"]["auroc"] == {"delta_seed_mean": 0.5, "ci95": [0.5, 0.5]}
    with pytest.raises(ValueError, match="paired finite"):
        paired_intervals(target, block, 64, old, np.ones((2, len(target))), scale=16)

