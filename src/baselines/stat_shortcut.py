"""M0 Stat-Heuristic baseline (strong, label-free, strictly causal statistical detector).

Implements Section 6 of research_contract_mvp.md v1.1:
- Uses the exact same causal information set as neural models (legal historical degree,
  activity frequency, recency, feature shift vs per-node EMA, and global feature norm).
- Fits robust median/MAD + softplus normalization strictly on training-split replay.
- Pre-registered equal-weight fusion over available statistical channels.
- Never uses labels, never weakens the baseline, and never accesses future timestamps.
- Pure NumPy/Pandas implementation so it can be audited both in CPU-only and GPU environments.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.base_temporal import CausalDatasetBundle, SparseTemporalGraphIndex, TimeBlock
from src.models.reliability import (
    ChannelNormStats,
    apply_robust_softplus,
    fit_robust_channel_norm,
)


class StatHeuristicBaseline:
    """Strictly causal statistical anomaly detector (M0) with train-only robust normalization."""

    def __init__(self, ema_alpha: float = 0.3) -> None:
        self.ema_alpha = float(ema_alpha)
        self.norm_stats: Dict[str, ChannelNormStats] = {}
        self.train_feat_median: Optional[np.ndarray] = None
        self.train_feat_scale: Optional[np.ndarray] = None

    def _replay_raw_channels(
        self,
        bundle: CausalDatasetBundle,
        splits: Tuple[str, ...] = ("train", "val", "test"),
    ) -> pd.DataFrame:
        """Sequentially replay splits in strict chronological order without future leakage."""
        strict_nbr = bundle.protocol == "pre_event"
        graph_idx = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)

        # Per-node causal running state (strictly < t)
        obs_count = np.zeros(bundle.num_nodes, dtype=np.int64)
        last_ts = np.full(bundle.num_nodes, np.nan, dtype=np.float64)
        ema_feat = np.zeros((bundle.num_nodes, bundle.feature_dim), dtype=np.float64)
        has_ema = np.zeros(bundle.num_nodes, dtype=bool)
        deg_sum = np.zeros(bundle.num_nodes, dtype=np.float64)

        rows: List[Dict[str, Any]] = []

        for split_name in splits:
            for block in bundle.iter_blocks(split_name):
                # For post_snapshot (Elliptic++), snapshot edges at t are legal for current snapshot
                if not strict_nbr and block.edge_src.size > 0:
                    graph_idx.add_edges(block.edge_src, block.edge_dst, block.timestamp)

                m = block.node_ids.size
                t_cur = float(block.timestamp)

                # Pass 1: Score ALL records in this atomic timestamp block using strictly legal state
                block_degs = np.zeros(m, dtype=np.float64)
                for i in range(m):
                    u = int(block.node_ids[i])
                    deg_u = float(graph_idx.degree(u, t_cur, strict=strict_nbr))
                    block_degs[i] = deg_u
                    n_h = int(obs_count[u])
                    rec = float(max(0.0, t_cur - last_ts[u])) if n_h > 0 else np.nan
                    mean_hist_deg = float(deg_sum[u] / n_h) if n_h > 0 else 0.0

                    # Channel S (structural/activity burst): |deg - mean_hist_deg| / (1 + mean_hist_deg)
                    aS = 1.0 if (deg_u > 0.0 or n_h > 0) else 0.0
                    raw_sS = abs(deg_u - mean_hist_deg) / (1.0 + mean_hist_deg) if aS > 0.5 else 0.0

                    # Channel A (feature extremity vs train median/scale)
                    aA = 1.0 if bool(block.has_valid_features[i]) else 0.0
                    if aA > 0.5 and self.train_feat_median is not None and self.train_feat_scale is not None:
                        vm = block.feature_valid_mask[i] > 0.5
                        if np.any(vm):
                            z_feat = (block.features[i, vm] - self.train_feat_median[vm]) / self.train_feat_scale[vm]
                            raw_sA = float(np.sqrt(np.mean(z_feat ** 2)))
                        else:
                            aA = 0.0
                            raw_sA = 0.0
                    else:
                        raw_sA = 0.0

                    # Channel T (causal temporal EMA residual + recency burst)
                    aT = 1.0 if (n_h >= 2 and has_ema[u] and bool(block.has_valid_features[i])) else 0.0
                    if aT > 0.5:
                        diff = block.features[i].astype(np.float64) - ema_feat[u]
                        ema_res = float(np.linalg.norm(diff))
                        rec_term = float(np.log1p(max(0.0, rec)))
                        raw_sT = ema_res + 0.1 * rec_term
                    else:
                        raw_sT = 0.0

                    rows.append(
                        {
                            "dataset": bundle.dataset_name,
                            "split": split_name,
                            "node_id": block.stable_ids[i],
                            "timestamp": block.event_time(i),
                            "event_id": int(block.event_ids[i]),
                            "score_time": t_cur,
                            "raw_sS": float(raw_sS),
                            "raw_sA": float(raw_sA),
                            "raw_sT": float(raw_sT),
                            "aS": float(aS),
                            "aA": float(aA),
                            "aT": float(aT),
                            "r_it": 1.0 if n_h >= 2 else 0.0,
                            "n_hist": n_h,
                            "recency": float(rec) if np.isfinite(rec) else np.nan,
                            "hist_degree": mean_hist_deg,
                        }
                    )

                # Pass 2: Atomic state commit after entire timestamp block is scored
                if strict_nbr and block.edge_src.size > 0:
                    graph_idx.add_edges(block.edge_src, block.edge_dst, block.commit_time)

                by_node: Dict[int, List[int]] = {}
                for i in range(m):
                    by_node.setdefault(int(block.node_ids[i]), []).append(i)

                for u in sorted(by_node.keys()):
                    idxs = by_node[u]
                    obs_count[u] += 1
                    last_ts[u] = block.commit_time
                    deg_sum[u] += float(np.mean(block_degs[idxs]))
                    valid_rows = [k for k in idxs if bool(block.has_valid_features[k])]
                    if valid_rows:
                        feat_mean = np.mean(block.features[valid_rows].astype(np.float64), axis=0)
                        if not has_ema[u]:
                            ema_feat[u] = feat_mean
                            has_ema[u] = True
                        else:
                            ema_feat[u] = (1.0 - self.ema_alpha) * ema_feat[u] + self.ema_alpha * feat_mean

        return pd.DataFrame(rows)

    def fit_and_score(
        self,
        bundle: CausalDatasetBundle,
        run_id: str = "M0_stat_heuristic",
        seed: int = 42,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Fit train-only feature & score normalization statistics, then score train/val/test."""
        # Fit train-only robust feature center/scale
        blocks = [block for block in bundle.train_blocks if block.features.size]
        med = np.zeros(bundle.feature_dim, dtype=np.float64)
        scl = np.ones(bundle.feature_dim, dtype=np.float64)
        if blocks:
            for j in range(bundle.feature_dim):
                # Fit one column at a time, avoiding two full float64 copies of Reddit.
                values = np.concatenate([
                    block.features[:, j][block.feature_valid_mask[:, j] > 0.5]
                    for block in blocks
                ]).astype(np.float64)
                values = values[np.isfinite(values)]
                if values.size:
                    med[j] = float(np.median(values))
                    mad = float(np.median(np.abs(values - med[j]))) * 1.4826
                    if mad > 1e-6:
                        scl[j] = mad
                    else:
                        sd = float(np.std(values))
                        scl[j] = sd if sd > 1e-6 else 1.0
        self.train_feat_median = med
        self.train_feat_scale = scl

        df = self._replay_raw_channels(bundle, splits=("train", "val", "test"))
        tr_mask = (df["split"] == "train").to_numpy()

        # Fit robust channel norm strictly on training split
        for ch in ("S", "A", "T"):
            raw_col = f"raw_s{ch}"
            avail_col = f"a{ch}"
            stats = fit_robust_channel_norm(
                df.loc[tr_mask, raw_col].to_numpy(),
                df.loc[tr_mask, avail_col].to_numpy() > 0.5,
                channel=ch,
            )
            self.norm_stats[ch] = stats
            df[f"q{ch}"] = apply_robust_softplus(
                df[raw_col].to_numpy(),
                df[avail_col].to_numpy() > 0.5,
                stats,
            )

        # Pre-registered equal-weight availability fusion
        aS = df["aS"].to_numpy(dtype=np.float32)
        aA = df["aA"].to_numpy(dtype=np.float32)
        aT = df["aT"].to_numpy(dtype=np.float32)
        denom = aS + aA + aT
        scorable = denom > 0.0
        num = (
            aS * df["qS"].to_numpy(dtype=np.float32)
            + aA * df["qA"].to_numpy(dtype=np.float32)
            + aT * df["qT"].to_numpy(dtype=np.float32)
        )
        final_score = np.where(scorable, num / (denom + 1e-8), 0.0).astype(np.float32)

        df["run_id"] = run_id
        df["seed"] = int(seed)
        df["final_score"] = final_score
        df["scorable"] = scorable
        df["score_repeats"] = 1
        df["eval_mask"] = True  # Placeholder; actual evaluation merges official eval_mask from labels.parquet

        ordered_cols = [
            "dataset",
            "split",
            "run_id",
            "seed",
            "node_id",
            "timestamp",
            "event_id",
            "score_time",
            "raw_sS",
            "raw_sA",
            "raw_sT",
            "qS",
            "qA",
            "qT",
            "aS",
            "aA",
            "aT",
            "r_it",
            "n_hist",
            "recency",
            "hist_degree",
            "final_score",
            "scorable",
            "score_repeats",
            "eval_mask",
        ]
        norm_dict = {k: v.to_dict() for k, v in self.norm_stats.items()}
        return df[ordered_cols], norm_dict
