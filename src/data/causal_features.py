"""Strictly causal pre-event feature builder and train-only robust feature scaler.

Implements Section 1.1, 2, and 2.1 of research_contract_mvp.md v1.1:
- For JODIE continuous interaction streams (Wikipedia, MOOC, Reddit):
  Constructs pre-event user state features strictly from events with t' < t:
  running mean and variance of past edge vectors, log1p(past_event_count),
  log1p(time_since_last_event), and an explicit `has_history` missingness indicator.
  NEVER reads the current event's edge vector, target item ID, outcome label, or future events.
  Same-timestamp events all read the exact same strictly-earlier state before committing updates.
- TrainOnlyFeatureScaler: fits median/IQR (or mean/std) strictly on training-split valid entries,
  asserting all fitted indices belong to `split == 'train'`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TrainOnlyFeatureScaler:
    """Fits location/scale strictly on training indices; asserts zero val/test contamination."""

    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None
    fitted: bool = False
    n_train_fitted: int = 0

    def fit(
        self,
        features: np.ndarray,
        valid_mask: np.ndarray,
        splits: np.ndarray,
    ) -> "TrainOnlyFeatureScaler":
        splits_arr = np.asarray(splits)
        train_idx = np.where(splits_arr == "train")[0]
        if train_idx.size == 0:
            raise ValueError("TrainOnlyFeatureScaler.fit called with zero training rows")
        # Hard guard: verify every selected row is strictly in train split
        assert np.all(splits_arr[train_idx] == "train"), "Non-train index detected during scaler fit!"

        d = features.shape[1]
        mean = np.zeros(d, dtype=np.float64)
        std = np.ones(d, dtype=np.float64)

        for j in range(d):
            column = np.asarray(features[train_idx, j], dtype=np.float64)
            col_valid = (valid_mask[train_idx, j] > 0.5) & np.isfinite(column)
            if np.any(col_valid):
                vals = column[col_valid]
                mean[j] = float(np.mean(vals))
                s = float(np.std(vals))
                std[j] = s if s > 1e-6 else 1.0
            else:
                mean[j] = 0.0
                std[j] = 1.0

        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.fitted = True
        self.n_train_fitted = int(train_idx.size)
        return self

    def transform(self, features: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        if not self.fitted or self.mean is None or self.std is None:
            raise RuntimeError("TrainOnlyFeatureScaler must be fitted before transform")
        x = np.asarray(features, dtype=np.float32).copy()
        m = np.asarray(valid_mask, dtype=np.float32)
        x = np.where(m > 0.5, (x - self.mean) / self.std, 0.0)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return x

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fitted": self.fitted,
            "n_train_fitted": self.n_train_fitted,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "std": self.std.tolist() if self.std is not None else None,
        }


def build_causal_pre_event_user_features(
    user_indices: np.ndarray,
    timestamps: np.ndarray,
    edge_features: np.ndarray,
    num_users: int,
    include_variance: bool = True,
    observed_event_times: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal (t' < t) pre-event user state features for an interaction stream.

    For each event e = (u, t, x_e), outputs a feature vector built EXCLUSIVELY from
    past events of user u with timestamp t' < t:
      - mean of past edge_features (dim D_e)
      - variance of past edge_features (dim D_e, if include_variance=True)
      - log1p(past_event_count) (1 dim)
      - log1p(max(0, t - last_event_time)) (1 dim; 0 when no history)
      - has_history indicator (1 dim: 1.0 if past_count > 0 else 0.0)

    Same-timestamp atomicity: all events sharing the same timestamp t read the state
    strictly before t, and only AFTER all events at timestamp t are processed are their
    edge_features committed into the running Welford statistics.

    Returns:
        out_features: float32 [N_events, D_out]
        out_valid_mask: float32 [N_events, D_out] (1 for valid observed entries, 0 for missing)
        has_valid_features: bool [N_events] (True iff user has >=1 strictly earlier event)
    """
    u_arr = np.asarray(user_indices, dtype=np.int64)
    t_arr = np.asarray(timestamps, dtype=np.float64)
    observed = t_arr if observed_event_times is None else np.asarray(observed_event_times, dtype=np.float64)
    x_e = np.asarray(edge_features, dtype=np.float64)
    n_events = u_arr.size
    d_e = x_e.shape[1] if x_e.ndim == 2 else 0

    d_out = d_e * (2 if include_variance else 1) + 3
    out_feat = np.zeros((n_events, d_out), dtype=np.float32)
    out_mask = np.zeros((n_events, d_out), dtype=np.float32)
    has_valid = np.zeros(n_events, dtype=bool)

    # Welford running stats per user (strictly t' < t)
    counts = np.zeros(num_users, dtype=np.int64)
    means = np.zeros((num_users, d_e), dtype=np.float64)
    m2 = np.zeros((num_users, d_e), dtype=np.float64)
    last_ts = np.full(num_users, np.nan, dtype=np.float64)

    # Process in strictly non-decreasing timestamp order, grouping ties atomically
    order = np.argsort(t_arr, kind="mergesort")
    i = 0
    while i < n_events:
        t_cur = t_arr[order[i]]
        j = i + 1
        while j < n_events and t_arr[order[j]] == t_cur:
            j += 1
        block_indices = order[i:j]
        # For packed blocks, scoring uses the cutoff and publication uses the end.
        published_at = float(np.max(observed[block_indices]))
        if j < n_events and published_at >= t_arr[order[j]]:
            raise ValueError("A block publication overlaps the next scoring cutoff")

        # Pass 1: READ strictly-earlier state (t' < t_cur) for ALL events in this timestamp block
        for idx in block_indices.tolist():
            u = int(u_arr[idx])
            c = int(counts[u])
            if c > 0:
                has_valid[idx] = True
                pos = 0
                if d_e > 0:
                    out_feat[idx, pos : pos + d_e] = means[u].astype(np.float32)
                    out_mask[idx, pos : pos + d_e] = 1.0
                    pos += d_e
                    if include_variance:
                        var = m2[u] / float(c)
                        out_feat[idx, pos : pos + d_e] = var.astype(np.float32)
                        out_mask[idx, pos : pos + d_e] = 1.0
                        pos += d_e
                dt = max(0.0, float(t_cur - last_ts[u]))
                out_feat[idx, pos] = float(np.log1p(c))
                out_feat[idx, pos + 1] = float(np.log1p(dt))
                out_feat[idx, pos + 2] = 1.0
                out_mask[idx, pos : pos + 3] = 1.0
            else:
                # Cold-start: explicit missingness indicator = 0, feature mask = 0 (unmasked/invalid)
                has_valid[idx] = False
                out_feat[idx, -1] = 0.0
                out_mask[idx, :] = 0.0

        # Pass 2: COMMIT all events in this timestamp block atomically (order-invariant Welford merge)
        # Group by user inside the timestamp block so same-timestamp multi-events are order-invariant
        by_user: Dict[int, List[int]] = {}
        for idx in block_indices.tolist():
            by_user.setdefault(int(u_arr[idx]), []).append(idx)

        for u, ev_list in by_user.items():
            k_new = len(ev_list)
            if d_e > 0:
                block_x = x_e[ev_list]  # [k_new, d_e]
                c_old = counts[u]
                c_tot = c_old + k_new
                mean_new = np.mean(block_x, axis=0)
                m2_new = np.sum((block_x - mean_new) ** 2, axis=0)
                if c_old == 0:
                    means[u] = mean_new
                    m2[u] = m2_new
                else:
                    delta = mean_new - means[u]
                    means[u] = means[u] + delta * (k_new / float(c_tot))
                    m2[u] = m2[u] + m2_new + (delta ** 2) * (c_old * k_new / float(c_tot))
                counts[u] = c_tot
            else:
                counts[u] += k_new
            last_ts[u] = published_at

        i = j

    return out_feat, out_mask, has_valid
