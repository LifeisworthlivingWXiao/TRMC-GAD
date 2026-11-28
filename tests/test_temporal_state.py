"""Temporal state, same-timestamp atomicity, cold-start, zero-MAD, repeat-scoring, and resume tests.

Compatible with both `pytest` and `python3 -m unittest`.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.base_temporal import SparseTemporalGraphIndex
from src.models.reliability import (
    CausalNegativeQueue,
    HistoryRingBuffer,
    apply_robust_softplus,
    compute_reliability_numpy,
    fit_reliability_scales,
    fit_robust_channel_norm,
    fuse_scores_availability,
)

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


class TestTemporalState(unittest.TestCase):
    def test_cold_start_zero_degree_and_zero_median_fallbacks(self) -> None:
        """Reliability r_it must be 0 when n_hist < 2, finite on zero-degree & zero-median."""
        n_tr = np.array([0, 1, 2, 2, 3])
        dt_tr = np.array([np.nan, 5.0, 0.0, 0.0, 0.0])  # all zero positive dt -> fallback!
        deg_tr = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # all zero deg -> fallback!
        stats = fit_reliability_scales(n_tr, dt_tr, deg_tr, min_obs=2, eta=0.7, min_time_resolution=0.5)
        self.assertGreater(stats.k0, 0.0)
        self.assertEqual(stats.tau_d, 0.5)
        self.assertEqual(stats.d0, 1.0)
        self.assertIn("tau_d", stats.fallbacks)
        self.assertIn("d0", stats.fallbacks)

        n_q = np.array([0, 1, 2, 5, 8])
        dt_q = np.array([np.nan, np.nan, 1.0, 2.0, 0.5])
        deg_q = np.array([0.0, 3.0, 0.0, 4.0, 6.0])  # index 2 has valid n=2 but zero degree
        m_it, r_it, w_tr = compute_reliability_numpy(n_q, dt_q, deg_q, stats)

        self.assertTrue(np.all(np.isfinite(r_it)))
        self.assertTrue(np.all(np.isfinite(w_tr)))
        # Cold-start hard mask (n < 2)
        self.assertEqual(m_it[0], 0.0)
        self.assertEqual(m_it[1], 0.0)
        self.assertEqual(r_it[0], 0.0)
        self.assertEqual(r_it[1], 0.0)
        self.assertEqual(w_tr[0], 0.0)
        # Zero-degree history -> r_it = 0 (pre-registered hypothesis) but w_train = 0.3 floor
        self.assertEqual(m_it[2], 1.0)
        self.assertEqual(r_it[2], 0.0)
        self.assertAlmostEqual(float(w_tr[2]), 0.3, places=6)
        # Active positive-degree nodes have r in (0, 1] and w_train in [0.3, 1.0]
        self.assertGreater(float(r_it[3]), 0.0)
        self.assertLessEqual(float(r_it[4]), 1.0)

    def test_zero_mad_fallback_chain_and_unscorable_fusion(self) -> None:
        """Test MAD=0 -> IQR -> std -> epsilon floor chain and unscorable mask."""
        # Constant channel -> epsilon floor
        const_scores = np.array([5.0, 5.0, 5.0, 5.0])
        st_const = fit_robust_channel_norm(const_scores, np.ones(4, dtype=bool), "A")
        self.assertTrue(st_const.is_constant_train_channel)
        self.assertEqual(st_const.fallback_used, "epsilon_floor_constant_channel")
        self.assertGreater(st_const.sigma, 0.0)
        q_c = apply_robust_softplus(const_scores, np.ones(4, dtype=bool), st_const)
        self.assertTrue(np.all(np.isfinite(q_c)))

        # MAD=0, IQR=0, std>0 -> train_std fallback
        sparse_outlier = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0])
        st_std = fit_robust_channel_norm(sparse_outlier, np.ones(8, dtype=bool), "S")
        self.assertEqual(st_std.fallback_used, "train_std")
        self.assertGreater(st_std.sigma, 0.0)

        # Unscorable row when all availability masks are 0
        final, scorable = fuse_scores_availability(
            qS=np.array([1.0, 2.0]),
            qA=np.array([1.5, 0.0]),
            qT=np.array([0.5, 3.0]),
            aS=np.array([1.0, 0.0]),
            aA=np.array([1.0, 0.0]),
            aT=np.array([1.0, 0.0]),
            r_it=np.array([0.5, 0.0]),
            use_reliability=True,
        )
        self.assertTrue(bool(scorable[0]))
        self.assertFalse(bool(scorable[1]))
        self.assertEqual(float(final[1]), 0.0)

    def test_same_timestamp_permutation_invariance_ring_buffer_and_queue(self) -> None:
        """Shuffling rows in a timestamp block (including duplicate node_ids) produces identical state."""
        nodes = np.array([3, 1, 3, 2, 1], dtype=np.int64)
        embs = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], dtype=np.float32
        )
        degs = np.array([2.0, 1.0, 4.0, 3.0, 5.0], dtype=np.float32)

        buf1 = HistoryRingBuffer(num_nodes=5, embed_dim=2, max_len=8)
        buf2 = HistoryRingBuffer(num_nodes=5, embed_dim=2, max_len=8)
        q1 = CausalNegativeQueue(max_size=16, embed_dim=2)
        q2 = CausalNegativeQueue(max_size=16, embed_dim=2)

        perm = np.array([4, 2, 0, 3, 1], dtype=np.int64)
        buf1.commit_atomic_block(nodes, embs, degs, timestamp=10.0, param_version=1)
        buf2.commit_atomic_block(nodes[perm], embs[perm], degs[perm], timestamp=10.0, param_version=1)

        q1.enqueue_atomic_block(nodes, embs, timestamp=10.0)
        q2.enqueue_atomic_block(nodes[perm], embs[perm], timestamp=10.0)

        np.testing.assert_allclose(buf1.embeddings, buf2.embeddings, atol=1e-7)
        np.testing.assert_allclose(buf1.degrees, buf2.degrees, atol=1e-7)
        np.testing.assert_array_equal(buf1.counts, buf2.counts)
        np.testing.assert_allclose(q1.embeddings, q2.embeddings, atol=1e-7)
        np.testing.assert_array_equal(q1.node_ids, q2.node_ids)

    def test_repeated_read_has_no_side_effect_and_blocks_future_read(self) -> None:
        """Reading history multiple times (as in score_repeats) must never mutate ring buffer."""
        buf = HistoryRingBuffer(num_nodes=4, embed_dim=2, max_len=8)
        buf.commit_atomic_block(
            np.array([0, 1]), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.array([2.0, 3.0], dtype=np.float32), timestamp=5.0
        )
        r1 = buf.read_batch(np.array([0, 1]), current_timestamp=6.0)
        r2 = buf.read_batch(np.array([0, 1]), current_timestamp=6.0)
        np.testing.assert_allclose(r1["seq_emb"], r2["seq_emb"], atol=0.0)
        np.testing.assert_array_equal(buf.counts, np.array([1, 1, 0, 0]))

        # Attempting to read at timestamp <= committed timestamp must raise AssertionError
        with self.assertRaises(AssertionError):
            buf.read_batch(np.array([0]), current_timestamp=5.0)

    def test_sparse_graph_index_strict_cutoff_and_state_restore(self) -> None:
        g = SparseTemporalGraphIndex(num_nodes=6, undirected=True)
        g.add_edges(np.array([0, 0]), np.array([1, 2]), timestamp=1.0)
        g.add_edges(np.array([0]), np.array([3]), timestamp=2.0)

        self.assertEqual(set(g.get_legal_neighbors(0, cutoff_time=2.0, strict=True).tolist()), {1, 2})
        self.assertEqual(set(g.get_legal_neighbors(0, cutoff_time=2.0, strict=False).tolist()), {1, 2, 3})

        sd = g.state_dict()
        g2 = SparseTemporalGraphIndex(num_nodes=6, undirected=True)
        g2.load_state_dict(sd)
        self.assertEqual(set(g2.get_legal_neighbors(0, cutoff_time=2.0, strict=True).tolist()), {1, 2})

    @unittest.skipIf(torch is None, "PyTorch not installed in sandbox VM")
    def test_phase2_flags_explicitly_disabled(self) -> None:
        from src.models.trmc_gad import TRMCGADModel

        with self.assertRaises(NotImplementedError):
            TRMCGADModel(in_dim=8, mode="M4", phase2_drift=True)
        with self.assertRaises(NotImplementedError):
            TRMCGADModel(in_dim=8, mode="M4", phase2_structure_refine=True)


if __name__ == "__main__":
    unittest.main()
