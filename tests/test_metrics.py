"""Exact metric recomputation, tie-breaking, NA handling, and audit_mvp.py tests.

Compatible with both `pytest` and `python3 -m unittest`.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_mvp import audit_single_run, evaluate_gate_b_criteria
from scripts.run_mvp import run_single_experiment
from src.data.synthetic_factory import generate_synthetic_jodie_csv
from src.data.wikipedia import load_jodie_wikipedia_causal
from src.utils.metrics import (
    compute_auroc,
    compute_average_precision,
    compute_block_recall_precision_at_frac,
    compute_fpr_at_tpr,
    deterministic_topk_indices,
)


class TestMetricsAndAudit(unittest.TestCase):
    def test_exact_ap_auroc_and_fpr90_known_values(self) -> None:
        y = np.array([1, 0, 1, 0, 0], dtype=np.int64)
        s = np.array([0.9, 0.8, 0.7, 0.2, 0.1], dtype=np.float64)
        # Ranks descending: (1, 0.9)->P=1/1, (0, 0.8)->P=1/2, (1, 0.7)->P=2/3 => AP = 0.5*(1 + 2/3) = 5/6
        ap = compute_average_precision(y, s)
        self.assertIsNotNone(ap)
        self.assertAlmostEqual(ap, 5.0 / 6.0, places=12)

        # Pairwise concordant pairs: (0.9>0.8,0.2,0.1)=3, (0.7>0.2,0.1)=2 => 5 / (2*3) = 5/6
        auc = compute_auroc(y, s)
        self.assertIsNotNone(auc)
        self.assertAlmostEqual(auc, 5.0 / 6.0, places=12)

        # Half-tie check: all equal scores -> AUROC == 0.5
        auc_tie = compute_auroc(y, np.ones_like(s))
        self.assertAlmostEqual(auc_tie, 0.5, places=12)

        # FPR@TPR90: need both positives (TPR=1.0>=0.9) at threshold 0.7 -> 1 FP out of 3 neg -> 1/3
        fpr90 = compute_fpr_at_tpr(y, s, target_tpr=0.90)
        self.assertAlmostEqual(fpr90, 1.0 / 3.0, places=12)

    def test_single_class_returns_none_never_fabricates(self) -> None:
        y_all_zero = np.zeros(10, dtype=np.int64)
        s = np.linspace(0, 1, 10)
        self.assertIsNone(compute_average_precision(y_all_zero, s))
        self.assertIsNone(compute_auroc(y_all_zero, s))
        self.assertIsNone(compute_fpr_at_tpr(y_all_zero, s))

    def test_deterministic_tie_break_and_block_recall_at_5pct(self) -> None:
        # Tied scores broken by stable_id asc, then event_id asc
        scores = np.array([1.0, 1.0, 1.0, 0.5])
        stable_ids = ["u_02", "u_01", "u_01", "u_00"]
        event_ids = [10, 20, 5, 1]
        top2 = deterministic_topk_indices(scores, stable_ids, event_ids, k=2)
        # Expected order: ("u_01", 5) -> idx 2, then ("u_01", 20) -> idx 1
        np.testing.assert_array_equal(top2, np.array([2, 1]))

        # Block recall@5% with one zero-anomaly block (excluded from valid_recall_blocks)
        df = pd.DataFrame(
            {
                "timestamp": [1.0] * 20 + [2.0] * 20,
                "node_id": [f"u_{i:02d}" for i in range(20)] * 2,
                "event_id": list(range(40)),
                "final_score": list(np.linspace(10, 1, 20)) + list(np.linspace(1, 10, 20)),
                "y_true": [1] + [0] * 19 + [0] * 20,  # block 1 has 1 pos at rank 1; block 2 has 0 pos
            }
        )
        bm = compute_block_recall_precision_at_frac(df, frac=0.05)
        self.assertEqual(bm["total_blocks"], 2)
        self.assertEqual(bm["valid_recall_blocks"], 1)
        self.assertAlmostEqual(bm["macro_recall_at_5pct"], 1.0, places=12)

    def test_end_to_end_m0_run_and_independent_audit_recomputation(self) -> None:
        """Run M0 on synthetic fixture, export scores.parquet, and verify audit_mvp.py recomputation."""
        import yaml

        cfg = yaml.safe_load(Path("configs/mvp_4060.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv_p = generate_synthetic_jodie_csv(tmp_p / "wiki.csv", seed=42)
            bundle, _, _ = load_jodie_wikipedia_causal(csv_p, tmp_p / "ds", dataset_name="wiki_syn")
            run_dir = tmp_p / "run_m0"
            st = run_single_experiment(bundle, "M0", cfg, run_dir, force_cpu=True)
            self.assertEqual(st["state"], "COMPLETED")

            res = audit_single_run(run_dir, bundle.labels_path, mode="M0", recompute_atol=1e-6)
            self.assertTrue(res["audit"]["passed"])
            self.assertLessEqual(res["audit"]["max_final_score_recompute_abs_diff"], 1e-6)

            # Second call with same hash & passed audit must hit skip-done
            st2 = run_single_experiment(bundle, "M0", cfg, run_dir, force_cpu=True)
            self.assertEqual(st2["state"], "COMPLETED")

    def test_gate_b_criteria_evaluator(self) -> None:
        passing = {
            "wikipedia": {"M0": 0.40, "M1": 0.35, "M2": 0.41, "M3": 0.42, "M4": 0.43},
            "elliptic_pp_actors": {"M0": 0.50, "M1": 0.45, "M2": 0.50, "M3": 0.495, "M4": 0.495},
        }
        r_pass = evaluate_gate_b_criteria(passing)
        self.assertTrue(r_pass["gate_b_pass"])

        failing = {
            "wikipedia": {"M0": 0.40, "M1": 0.35, "M2": 0.41, "M3": 0.41, "M4": 0.41},
            "elliptic_pp_actors": {"M0": 0.50, "M1": 0.45, "M2": 0.50, "M3": 0.50, "M4": 0.50},
        }
        r_fail = evaluate_gate_b_criteria(failing)
        self.assertFalse(r_fail["gate_b_pass"])


if __name__ == "__main__":
    unittest.main()
