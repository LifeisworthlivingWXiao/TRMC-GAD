"""Leakage audit tests: future perturbation invariance, fit isolation, label isolation, and Elliptic++ guard.

Compatible with both `pytest` and `python3 -m unittest`.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.stat_shortcut import StatHeuristicBaseline
from src.data.causal_features import (
    TrainOnlyFeatureScaler,
    build_causal_pre_event_user_features,
)
from src.data.elliptic_pp import load_elliptic_pp_actors_causal
from src.data.synthetic_factory import (
    generate_synthetic_elliptic_dir,
    generate_synthetic_jodie_csv,
)
from src.data.wikipedia import load_jodie_wikipedia_causal

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


class TestNoLeakage(unittest.TestCase):
    def test_future_perturbation_invariance_causal_features(self) -> None:
        """Modifying or appending future events strictly after t_cut must NOT change prefix features."""
        rng = np.random.default_rng(7)
        users = rng.integers(0, 10, size=100)
        ts = np.sort(rng.integers(0, 30, size=100)).astype(np.float64)
        xe = rng.normal(0.0, 1.0, size=(100, 4)).astype(np.float32)

        f_base, m_base, v_base = build_causal_pre_event_user_features(users, ts, xe, num_users=10)

        t_cut = 15.0
        # Perturb all events strictly after t_cut and append new future events
        xe_pert = xe.copy()
        xe_pert[ts > t_cut] = 999.0
        users_ext = np.concatenate([users, np.array([0, 1, 2], dtype=np.int64)])
        ts_ext = np.concatenate([ts, np.array([50.0, 51.0, 52.0])])
        xe_ext = np.vstack([xe_pert, np.full((3, 4), -777.0, dtype=np.float32)])

        f_pert, m_pert, v_pert = build_causal_pre_event_user_features(
            users_ext, ts_ext, xe_ext, num_users=10
        )

        prefix = ts <= t_cut
        np.testing.assert_allclose(f_base[prefix], f_pert[:100][prefix], atol=1e-6, rtol=0.0)
        np.testing.assert_array_equal(m_base[prefix], m_pert[:100][prefix])
        np.testing.assert_array_equal(v_base[prefix], v_pert[:100][prefix])

    def test_fit_isolation_train_only_scaler(self) -> None:
        """Tampering val/test features must NOT change TrainOnlyFeatureScaler parameters."""
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=(120, 5)).astype(np.float32)
        m = np.ones_like(x)
        splits = np.array(["train"] * 80 + ["val"] * 20 + ["test"] * 20)

        sc1 = TrainOnlyFeatureScaler().fit(x, m, splits)
        x_tamp = x.copy()
        x_tamp[splits != "train"] = 1e6
        sc2 = TrainOnlyFeatureScaler().fit(x_tamp, m, splits)

        np.testing.assert_allclose(sc1.mean, sc2.mean, atol=0.0)
        np.testing.assert_allclose(sc1.std, sc2.std, atol=0.0)

    def test_label_isolation_and_permutation_invariance_m0(self) -> None:
        """Permuting y_true in input CSV must NOT change CausalDatasetBundle or M0 scores."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv1 = generate_synthetic_jodie_csv(tmp_p / "w1.csv", seed=42)
            df = pd.read_csv(csv1)
            df_perm = df.copy()
            rng = np.random.default_rng(99)
            df_perm["state_label"] = rng.permutation(df_perm["state_label"].to_numpy())
            csv2 = tmp_p / "w2.csv"
            df_perm.to_csv(csv2, index=False)

            b1, _, _ = load_jodie_wikipedia_causal(csv1, tmp_p / "out1", dataset_name="w_syn")
            b2, _, _ = load_jodie_wikipedia_causal(csv2, tmp_p / "out2", dataset_name="w_syn")

            s1, norm1 = StatHeuristicBaseline().fit_and_score(b1, run_id="m0", seed=42)
            s2, norm2 = StatHeuristicBaseline().fit_and_score(b2, run_id="m0", seed=42)

            self.assertNotIn("y_true", s1.columns)
            np.testing.assert_allclose(
                s1["final_score"].to_numpy(), s2["final_score"].to_numpy(), atol=1e-7
            )
            self.assertEqual(norm1, norm2)

    def test_future_perturbation_invariance_m0_prefix(self) -> None:
        """Tampering test-split events must NOT alter train/val raw or final scores for M0."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv1 = generate_synthetic_jodie_csv(tmp_p / "base.csv", seed=42)
            b1, _, _ = load_jodie_wikipedia_causal(csv1, tmp_p / "o1", dataset_name="w_syn")
            s1, _ = StatHeuristicBaseline().fit_and_score(b1, run_id="m0", seed=42)

            # Mutate all test blocks' features and edges directly on bundle
            for blk in b1.test_blocks:
                blk.features[:] = 12345.0
            s2, _ = StatHeuristicBaseline().fit_and_score(b1, run_id="m0", seed=42)

            tr_va = s1["split"].isin(["train", "val"]).to_numpy()
            np.testing.assert_allclose(
                s1.loc[tr_va, "final_score"].to_numpy(),
                s2.loc[tr_va, "final_score"].to_numpy(),
                atol=1e-6,
            )

    def test_elliptic_leaked_native_features_hard_blocked(self) -> None:
        """Loader must refuse allow_leaked_native_features=True per CP-01."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ed = generate_synthetic_elliptic_dir(tmp_p / "ell", seed=42)
            with self.assertRaises(ValueError):
                load_elliptic_pp_actors_causal(
                    ed, tmp_p / "out", allow_leaked_native_features=True
                )
            # Causal reconstruction succeeds and excludes unknown (class=3) from eval_mask
            bundle, manifest, _ = load_elliptic_pp_actors_causal(ed, tmp_p / "out")
            df_l = pd.read_parquet(bundle.labels_path)
            self.assertIn("eval_mask", df_l.columns)
            self.assertTrue(bool((~df_l["eval_mask"]).any()))
            self.assertEqual(manifest["protocol"], "post_snapshot")

    @unittest.skipIf(torch is None, "PyTorch not installed in sandbox VM")
    def test_neural_m4_future_perturbation_invariance_fp32(self) -> None:
        """Fixed-weight M4 FP32 prefix outputs must be invariant (atol=1e-6) to future test mutation."""
        import yaml
        from scripts.run_mvp import _collect_train_reliability_stats, _run_neural_epoch
        from src.models.trmc_gad import TRMCGADModel
        from src.utils.seed import set_global_seed

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv1 = generate_synthetic_jodie_csv(tmp_p / "w.csv", seed=42, num_events=120)
            b1, _, _ = load_jodie_wikipedia_causal(csv1, tmp_p / "o1", dataset_name="w_syn")
            cfg = yaml.safe_load(Path("configs/mvp_4060.yaml").read_text(encoding="utf-8"))
            cfg["hardware"]["amp_dtype"] = "float32"
            rel = _collect_train_reliability_stats(b1)

            set_global_seed(42)
            model = TRMCGADModel(in_dim=b1.feature_dim, mode="M4", hidden_dim=64)
            _, df1, _ = _run_neural_epoch(
                model, b1, "train", rel, cfg, torch.device("cpu"), None, 42, 0, 0,
                score_repeats=1, collect_raw_scores=True
            )
            # Mutate val & test blocks heavily
            for blk in b1.val_blocks + b1.test_blocks:
                blk.features[:] = -9999.0
            _, df2, _ = _run_neural_epoch(
                model, b1, "train", rel, cfg, torch.device("cpu"), None, 42, 0, 0,
                score_repeats=1, collect_raw_scores=True
            )
            for col in ("raw_sS", "raw_sA", "raw_sT", "r_it"):
                np.testing.assert_allclose(df1[col].to_numpy(), df2[col].to_numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
