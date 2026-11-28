"""Independent, exact anomaly detection metrics and deterministic tie-breaking.

Implements Section 7 of research_contract_mvp.md v1.1:
- Primary AP (exact match to sklearn.metrics.average_precision_score)
- AUROC (exact half-tie handling matching sklearn.metrics.roc_auc_score)
- Recall@5% and Precision@5% per valid time block with K = ceil(0.05 * N_eval)
  and deterministic tie-break (score desc, stable_id asc, event_id asc)
- Pooled Micro-AP and valid-window Macro-AP
- Diagnostic FPR@TPR90 (minimum FPR achieving TPR >= 0.90)
- Subgroup diagnostics (cold-start vs active, history length buckets, degree buckets)
- Strict NA handling when positive or negative class is absent (never fabricates AP)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import average_precision_score as _sk_ap
    from sklearn.metrics import roc_auc_score as _sk_auroc
except ImportError:  # pragma: no cover - fallback when sklearn is not installed
    _sk_ap = None
    _sk_auroc = None


def _has_both_classes(y_true: np.ndarray) -> bool:
    if y_true.size == 0:
        return False
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    return pos > 0 and neg > 0


def compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Compute exact Average Precision matching sklearn.metrics.average_precision_score.

    Returns None (NA) if positive or negative class is missing.
    Raises ValueError on non-finite scores.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("Non-finite values found in y_score")
    if not _has_both_classes(y_true):
        return None
    if _sk_ap is not None:
        return float(_sk_ap(y_true, y_score))

    # Exact step-wise precision-recall integration matching scikit-learn's precision_recall_curve
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Indices where score value changes (unique threshold endpoints)
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs).astype(np.float64) - tps
    total_pos = tps[-1]

    precision = tps / (tps + fps)
    recall = tps / total_pos

    # Prepend recall=0
    recall_prev = np.r_[0.0, recall[:-1]]
    ap = float(np.sum((recall - recall_prev) * precision))
    return ap


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Compute exact AUROC with half-credit for ties (Mann-Whitney U / Wilcoxon rank-sum)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("Non-finite values found in y_score")
    if not _has_both_classes(y_true):
        return None
    if _sk_auroc is not None:
        return float(_sk_auroc(y_true, y_score))

    # Exact mid-rank calculation for ties
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    n = s_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-indexed average rank
        ranks[i : j + 1] = avg_rank
        i = j + 1

    n_pos = float(np.sum(y_sorted == 1))
    n_neg = float(np.sum(y_sorted == 0))
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_fpr_at_tpr(
    y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.90
) -> Optional[float]:
    """Diagnostic ROC metric: minimum FPR at which TPR >= target_tpr.

    Uses test labels purely as a diagnostic ROC curve readout, NOT a deployment threshold.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if not np.all(np.isfinite(y_score)):
        raise ValueError("Non-finite values found in y_score")
    if not _has_both_classes(y_true):
        return None

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs).astype(np.float64) - tps
    total_pos = tps[-1]
    total_neg = fps[-1]

    tpr = tps / total_pos
    fpr = fps / total_neg
    valid = tpr >= target_tpr - 1e-12
    if not np.any(valid):
        return 1.0
    return float(np.min(fpr[valid]))


def deterministic_topk_indices(
    scores: np.ndarray,
    stable_ids: Sequence[Any],
    event_ids: Sequence[Any],
    k: int,
) -> np.ndarray:
    """Return top-k indices sorted by (score desc, stable_id asc, event_id asc)."""
    n = len(scores)
    if k <= 0 or n == 0:
        return np.array([], dtype=np.int64)
    k = min(k, n)
    keys = [(-float(scores[i]), str(stable_ids[i]), int(event_ids[i]), i) for i in range(n)]
    keys.sort()
    return np.array([item[3] for item in keys[:k]], dtype=np.int64)


def compute_block_recall_precision_at_frac(
    df: pd.DataFrame,
    score_col: str = "final_score",
    label_col: str = "y_true",
    block_col: str = "timestamp",
    frac: float = 0.05,
) -> Dict[str, Any]:
    """Compute per-time-block Recall@5% and Precision@5% with stable tie-breaking.

    Blocks with zero anomalies have Recall=NA and are excluded from mean Recall@5%
    (number of valid blocks is explicitly reported).
    """
    recalls: List[float] = []
    precisions: List[float] = []
    aps: List[float] = []
    total_blocks = 0
    valid_recall_blocks = 0
    valid_ap_blocks = 0

    for _, grp in df.groupby(block_col, sort=True):
        total_blocks += 1
        n_eval = len(grp)
        if n_eval == 0:
            continue
        k = max(1, int(math.ceil(frac * n_eval)))
        y = grp[label_col].to_numpy(dtype=np.int64)
        s = grp[score_col].to_numpy(dtype=np.float64)
        top_idx = deterministic_topk_indices(
            s, grp["node_id"].tolist(), grp["event_id"].tolist(), k
        )
        hits = int(np.sum(y[top_idx] == 1))
        precisions.append(hits / float(k))

        n_pos = int(np.sum(y == 1))
        if n_pos > 0:
            valid_recall_blocks += 1
            recalls.append(hits / float(n_pos))
        ap_b = compute_average_precision(y, s)
        if ap_b is not None:
            valid_ap_blocks += 1
            aps.append(ap_b)

    return {
        "macro_recall_at_5pct": float(np.mean(recalls)) if recalls else None,
        "macro_precision_at_5pct": float(np.mean(precisions)) if precisions else None,
        "valid_window_macro_ap": float(np.mean(aps)) if aps else None,
        "total_blocks": total_blocks,
        "valid_recall_blocks": valid_recall_blocks,
        "valid_ap_blocks": valid_ap_blocks,
    }


def apply_unscorable_fallback(
    df: pd.DataFrame, score_col: str = "final_score"
) -> Tuple[np.ndarray, float]:
    """Return finite evaluation score array with worst-rank fallback for unscorable rows.

    Per Section 1.6 & 7: never drop unscorable records to hide difficulty; assign
    strictly lower finite fallback score (min_scorable - 1.0, or 0.0 if none scorable)
    so unscorable records sit at the worst rank with deterministic tie-break.
    """
    scorable = df["scorable"].to_numpy(dtype=bool)
    raw = df[score_col].to_numpy(dtype=np.float64).copy()
    coverage = float(np.mean(scorable)) if len(scorable) > 0 else 0.0
    if np.any(scorable):
        finite_scorable = raw[scorable]
        if not np.all(np.isfinite(finite_scorable)):
            raise ValueError(f"Non-finite value in scorable rows of {score_col}")
        fallback_val = float(np.min(finite_scorable)) - 1.0
    else:
        fallback_val = 0.0
    raw[~scorable] = fallback_val
    return raw, coverage


def compute_subgroup_metrics(
    df: pd.DataFrame, score_vec: np.ndarray, label_col: str = "y_true"
) -> Dict[str, Any]:
    """Compute subgroup AP/AUROC for cold-start vs active, history length, and degree buckets."""
    y = df[label_col].to_numpy(dtype=np.int64)
    n_hist = df["n_hist"].to_numpy(dtype=np.int64)
    deg = df["hist_degree"].to_numpy(dtype=np.float64)

    groups = {
        "cold_start_n_lt_2": n_hist < 2,
        "active_n_ge_2": n_hist >= 2,
        "hist_len_0_1": n_hist <= 1,
        "hist_len_2_4": (n_hist >= 2) & (n_hist <= 4),
        "hist_len_5_8": n_hist >= 5,
        "degree_zero": deg <= 0.0,
        "degree_low_0_to_5": (deg > 0.0) & (deg <= 5.0),
        "degree_high_gt_5": deg > 5.0,
    }
    out: Dict[str, Any] = {}
    for name, mask in groups.items():
        cnt = int(np.sum(mask))
        pos = int(np.sum(y[mask] == 1)) if cnt > 0 else 0
        out[name] = {
            "count": cnt,
            "positives": pos,
            "anomaly_rate": float(pos / cnt) if cnt > 0 else None,
            "ap": compute_average_precision(y[mask], score_vec[mask]) if cnt > 0 else None,
            "auroc": compute_auroc(y[mask], score_vec[mask]) if cnt > 0 else None,
        }
    return out


def evaluate_predictions(
    df_merged: pd.DataFrame,
    score_col: str = "final_score",
    label_col: str = "y_true",
    block_col: str = "timestamp",
) -> Dict[str, Any]:
    """Full contract-compliant evaluation suite on merged scores + labels DataFrame."""
    eval_df = df_merged[df_merged["eval_mask"].astype(bool)].copy()
    n_total = len(df_merged)
    n_eval = len(eval_df)
    if n_eval == 0:
        return {
            "n_total": n_total,
            "n_eval": 0,
            "n_positives": 0,
            "anomaly_rate": None,
            "scorable_coverage": 0.0,
            "pooled_ap": None,
            "auroc": None,
            "fpr_at_tpr90": None,
            "block_metrics": {},
            "subgroups": {},
        }

    score_vec, coverage = apply_unscorable_fallback(eval_df, score_col=score_col)
    eval_df["_eval_score"] = score_vec
    y = eval_df[label_col].to_numpy(dtype=np.int64)
    n_pos = int(np.sum(y == 1))

    # Channel-level independent AP on each channel's valid subset and shared full set
    channel_metrics: Dict[str, Any] = {}
    for ch, avail_col, q_col in [("S", "aS", "qS"), ("A", "aA", "qA"), ("T", "aT", "qT")]:
        if avail_col in eval_df.columns and q_col in eval_df.columns:
            avail = eval_df[avail_col].to_numpy(dtype=np.float64) > 0.5
            q_vals = eval_df[q_col].to_numpy(dtype=np.float64)
            valid_ap = (
                compute_average_precision(y[avail], q_vals[avail]) if np.any(avail) else None
            )
            full_q = q_vals.copy()
            fb = float(np.min(q_vals[avail])) - 1.0 if np.any(avail) else 0.0
            full_q[~avail] = fb
            full_ap = compute_average_precision(y, full_q)
            channel_metrics[f"q{ch}"] = {
                "valid_coverage": float(np.mean(avail)),
                "valid_subset_ap": valid_ap,
                "shared_full_fallback_ap": full_ap,
            }

    return {
        "n_total": n_total,
        "n_eval": n_eval,
        "n_positives": n_pos,
        "anomaly_rate": float(n_pos / n_eval),
        "scorable_coverage": coverage,
        "pooled_ap": compute_average_precision(y, score_vec),
        "auroc": compute_auroc(y, score_vec),
        "fpr_at_tpr90": compute_fpr_at_tpr(y, score_vec, target_tpr=0.90),
        "block_metrics": compute_block_recall_precision_at_frac(
            eval_df, score_col="_eval_score", label_col=label_col, block_col=block_col
        ),
        "channels": channel_metrics,
        "subgroups": compute_subgroup_metrics(eval_df, score_vec, label_col=label_col),
    }
