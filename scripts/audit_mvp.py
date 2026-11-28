"""Independent post-freeze label unsealing, score recomputation, and Gate B auditor.

Implements Sections 5, 7, and 8 of research_contract_mvp.md v1.1:
- Runs as an independent process AFTER scores.parquet is frozen.
- Merges `scores.parquet` 1-to-1 with isolated `labels.parquet` on
  `(dataset, split, node_id, timestamp, event_id)`.
- Verifies key uniqueness, zero missing keys, finite scores, valid label encoding.
- Independently recomputes `qS, qA, qT` and `final_score` from raw branch scores +
  saved `norm_stats.json`, asserting max absolute discrepancy <= tolerance.
- Recomputes AP, AUROC, Recall@5%, Precision@5%, FPR@TPR90, channel APs, and subgroups.
- Evaluates Gate B quantitative pass/fail rules across M0-M4 without tuning or altering scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.reliability import (
    ChannelNormStats,
    apply_robust_softplus,
    fuse_scores_availability,
)
from src.utils.metrics import evaluate_predictions

MERGE_KEYS = ["dataset", "split", "node_id", "timestamp", "event_id"]


def audit_single_run(
    run_dir: Path,
    labels_parquet: Path | pd.DataFrame,
    mode: str,
    beta: float = 1.0,
    gamma: float = 1.0,
    recompute_atol: float = 1e-5,
    block_col: str = "timestamp",
) -> Dict[str, Any]:
    """Audit one completed run directory against isolated labels.parquet."""
    run_dir = Path(run_dir)
    scores_path = run_dir / "scores.parquet"
    norm_path = run_dir / "norm_stats.json"
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing scores.parquet in {run_dir}")
    if not norm_path.exists():
        raise FileNotFoundError(f"Missing norm_stats.json in {run_dir}")

    df_s = pd.read_parquet(scores_path)
    df_l = labels_parquet if isinstance(labels_parquet, pd.DataFrame) else pd.read_parquet(labels_parquet)
    norm_raw = json.loads(norm_path.read_text(encoding="utf-8"))

    # 1. Verify label isolation: scores.parquet must NEVER contain y_true
    if "y_true" in df_s.columns:
        raise AssertionError("Label leakage: scores.parquet contains y_true column!")

    # 2. Verify key uniqueness on both tables
    s_dups = int(df_s.duplicated(subset=MERGE_KEYS).sum())
    l_dups = int(df_l.duplicated(subset=MERGE_KEYS).sum())
    if s_dups > 0 or l_dups > 0:
        raise AssertionError(f"Duplicate merge keys detected: scores={s_dups}, labels={l_dups}")

    # 3. 1-to-1 inner merge & exact row-count equality
    merged = pd.merge(
        df_s.drop(columns=["eval_mask"], errors="ignore"),
        df_l[MERGE_KEYS + ["y_true", "eval_mask"]],
        on=MERGE_KEYS,
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(df_s) or len(merged) != len(df_l):
        raise AssertionError(
            f"1-to-1 merge mismatch: scores={len(df_s)}, labels={len(df_l)}, merged={len(merged)}"
        )

    # 4. Verify label encoding and finite numbers
    uniq_y = set(merged.loc[merged["eval_mask"].astype(bool), "y_true"].unique().tolist())
    if not uniq_y.issubset({0, 1}):
        raise AssertionError(f"Invalid y_true values in eval_mask rows: {uniq_y}")
    for col in ["raw_sS", "raw_sA", "raw_sT", "qS", "qA", "qT", "aS", "aA", "aT", "r_it", "final_score"]:
        if not np.all(np.isfinite(merged[col].to_numpy(dtype=np.float64))):
            raise AssertionError(f"Non-finite values detected in column {col}")

    # 5. Independent formula recomputation from raw scores + saved norm_stats.json
    recomp_q: Dict[str, np.ndarray] = {}
    max_q_diff = 0.0
    for ch in ("S", "A", "T"):
        st = ChannelNormStats.from_dict(norm_raw[ch])
        q_re = apply_robust_softplus(
            merged[f"raw_s{ch}"].to_numpy(),
            merged[f"a{ch}"].to_numpy() > 0.5,
            st,
        )
        recomp_q[ch] = q_re
        diff = float(np.max(np.abs(q_re - merged[f"q{ch}"].to_numpy(dtype=np.float32))))
        max_q_diff = max(max_q_diff, diff)

    use_rel = mode == "M4"
    final_re, scorable_re = fuse_scores_availability(
        qS=recomp_q["S"],
        qA=recomp_q["A"],
        qT=recomp_q["T"],
        aS=merged["aS"].to_numpy(),
        aA=merged["aA"].to_numpy(),
        aT=merged["aT"].to_numpy(),
        r_it=merged["r_it"].to_numpy(),
        beta=1.0 if mode == "M0" else beta,
        gamma=1.0 if mode == "M0" else gamma,
        use_reliability=use_rel,
    )
    max_final_diff = float(np.max(np.abs(final_re - merged["final_score"].to_numpy(dtype=np.float32))))
    scorable_match = bool(np.array_equal(scorable_re, merged["scorable"].to_numpy(dtype=bool)))

    recompute_ok = (max_q_diff <= recompute_atol) and (max_final_diff <= recompute_atol) and scorable_match

    # 6. Compute per-split metrics (train, val, test)
    metrics_by_split: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sub = merged[merged["split"] == sp]
        metrics_by_split[sp] = evaluate_predictions(sub, score_col="final_score", label_col="y_true", block_col=block_col)
        if mode == "M4" and "diag_no_rel_score" in sub.columns:
            metrics_by_split[f"{sp}_diag_no_rel"] = evaluate_predictions(
                sub, score_col="diag_no_rel_score", label_col="y_true", block_col=block_col
            )

    # Reliability distribution summary on test split
    te = merged[merged["split"] == "test"]
    r_vals = te["r_it"].to_numpy(dtype=np.float64)
    r_valid = r_vals[te["n_hist"].to_numpy(dtype=np.int64) >= 2]
    rel_summary = {
        "test_valid_history_rate": float(np.mean(te["n_hist"].to_numpy() >= 2)) if len(te) else 0.0,
        "r_min": float(np.min(r_valid)) if r_valid.size else None,
        "r_median": float(np.median(r_valid)) if r_valid.size else None,
        "r_p95": float(np.percentile(r_valid, 95)) if r_valid.size else None,
        "r_max": float(np.max(r_valid)) if r_valid.size else None,
    }

    audit = {
        "passed": bool(recompute_ok),
        "n_rows": int(len(merged)),
        "key_uniqueness_ok": True,
        "label_isolation_ok": True,
        "all_finite_ok": True,
        "max_q_recompute_abs_diff": max_q_diff,
        "max_final_score_recompute_abs_diff": max_final_diff,
        "scorable_exact_match": scorable_match,
        "recompute_atol": recompute_atol,
        "reliability_test_summary": rel_summary,
    }
    (run_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_by_split, indent=2) + "\n", encoding="utf-8"
    )
    return {"audit": audit, "metrics": metrics_by_split}


def evaluate_gate_b_criteria(
    test_aps: Dict[str, Dict[str, Optional[float]]]
) -> Dict[str, Any]:
    """Evaluate Section 8 Gate B quantitative AP thresholds across 2 datasets x M0..M4.

    `test_aps`: {dataset_name: {"M0": ap, "M1": ap, "M2": ap, "M3": ap, "M4": ap}}
    Thresholds (in AP absolute percentage points = 0.01):
      - Temporal gain: M3 - M2 >= +0.5pp on >=1 dataset and >= -1.0pp on other;
        M3 - M0 >= -1.0pp on both datasets.
      - Reliability gain: M4 - M3 >= +0.5pp on >=1 dataset and >= -1.0pp on other.
      - Final MVP: M4 > M2 and M4 > M0 on >=1 dataset, and M4 - M2 >= -1.0pp & M4 - M0 >= -1.0pp on other.
    """
    ds_names = sorted(test_aps.keys())
    if len(ds_names) != 2:
        return {"gate_b_pass": False, "reason": f"Expected 2 datasets, got {ds_names}"}

    def _diff(d: str, a: str, b: str) -> Optional[float]:
        va, vb = test_aps[d].get(a), test_aps[d].get(b)
        if va is None or vb is None:
            return None
        return (va - vb) * 100.0  # in percentage points (pp)

    d_m3_m2 = [_diff(d, "M3", "M2") for d in ds_names]
    d_m3_m0 = [_diff(d, "M3", "M0") for d in ds_names]
    d_m4_m3 = [_diff(d, "M4", "M3") for d in ds_names]
    d_m4_m2 = [_diff(d, "M4", "M2") for d in ds_names]
    d_m4_m0 = [_diff(d, "M4", "M0") for d in ds_names]

    if any(x is None for x in d_m3_m2 + d_m3_m0 + d_m4_m3 + d_m4_m2 + d_m4_m0):
        return {"gate_b_pass": False, "reason": "Missing/NA AP in one or more runs."}

    temporal_ok = (
        max(d_m3_m2) >= 0.5  # type: ignore[type-var]
        and min(d_m3_m2) >= -1.0  # type: ignore[type-var]
        and min(d_m3_m0) >= -1.0  # type: ignore[type-var]
    )
    reliability_ok = max(d_m4_m3) >= 0.5 and min(d_m4_m3) >= -1.0  # type: ignore[type-var]
    both_strict = any((d_m4_m2[i] > 0.0 and d_m4_m0[i] > 0.0) for i in range(2))  # type: ignore[operator]
    final_ok = both_strict and min(d_m4_m2) >= -1.0 and min(d_m4_m0) >= -1.0  # type: ignore[type-var]

    return {
        "gate_b_pass": bool(temporal_ok and reliability_ok and final_ok),
        "temporal_gain_ok": bool(temporal_ok),
        "reliability_gain_ok": bool(reliability_ok),
        "final_mvp_ok": bool(final_ok),
        "deltas_pp": {
            "M3_minus_M2": dict(zip(ds_names, d_m3_m2)),
            "M3_minus_M0": dict(zip(ds_names, d_m3_m0)),
            "M4_minus_M3": dict(zip(ds_names, d_m4_m3)),
            "M4_minus_M2": dict(zip(ds_names, d_m4_m2)),
            "M4_minus_M0": dict(zip(ds_names, d_m4_m0)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TRMC-GAD independent score & metric auditor")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--mode", choices=["M0", "M1", "M2", "M3", "M4"], required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()

    res = audit_single_run(
        run_dir=Path(args.run_dir),
        labels_parquet=Path(args.labels),
        mode=args.mode,
        recompute_atol=args.atol,
    )
    print(json.dumps({"audit": res["audit"], "test_pooled_ap": res["metrics"]["test"]["pooled_ap"]}, indent=2))
    return 0 if res["audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
