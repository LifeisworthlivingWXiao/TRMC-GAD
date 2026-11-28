"""Two-endpoint adaptation of the M0 statistical channels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.reliability import apply_robust_softplus, fit_robust_channel_norm


def score_stat_edges(events, groups, blocks, train_count, *, split_tags=None):
    """Fit normalization on real training edges; queries only read the committed state."""
    u, v, times = (events[k].to_numpy() for k in ("user_id", "item_id", "timestamp"))
    n = max(u.max(), v.max()) + 1
    outgoing = np.zeros(n, dtype=np.int64)
    incoming = np.zeros(n, dtype=np.int64)
    obs = np.zeros(n, dtype=np.int64)
    last = np.zeros(n)
    degree_sum = np.zeros(n)
    ema = np.zeros((n, 3))
    has_ema = np.zeros(n, dtype=bool)
    records = []
    fit_features = []

    def features(ids, cutoff):
        return np.column_stack((
            np.log1p(outgoing[ids]), np.log1p(incoming[ids]),
            np.log1p(np.where(obs[ids] > 0, cutoff - last[ids], 0)),
        ))

    def record(ids, source, dest, cutoff, split):
        endpoints = np.stack([source, dest], axis=1)
        x = features(endpoints.ravel(), cutoff).reshape(-1, 2, 3)
        seen = obs[endpoints] > 0
        valid = seen.all(axis=1)
        degree = outgoing[endpoints] + incoming[endpoints]
        mean = degree_sum[endpoints] / np.maximum(1, obs[endpoints])
        spatial = (np.abs(degree - mean) / (1 + mean)).mean(axis=1)
        temporal_ok = ((obs[endpoints] >= 2) & has_ema[endpoints]).all(axis=1)
        temporal = (np.linalg.norm(x - ema[endpoints], axis=2) + 0.1 * x[..., 2]).mean(axis=1)
        if split == "train":
            fit_features.append(x[seen])
        records.append((ids, split, spatial, temporal, valid, temporal_ok, x))

    for a, b in blocks:
        source, dest = u[a:b], v[a:b]
        cutoff = times[a]
        split = str(split_tags[a]) if split_tags is not None else ("train" if a < train_count else "val")
        record(events.event_id.iloc[a:b].to_numpy(), source, dest, cutoff, split)
        if cutoff in groups:
            queries = groups[cutoff]
            record(queries.event_id.to_numpy(), queries.user_id.to_numpy(),
                   queries.item_id.to_numpy(), cutoff, "query")

        touched = np.unique(np.r_[source, dest])
        prior = obs[touched] > 0
        observed = touched[prior]
        current = features(observed, cutoff)
        ema[observed] = np.where(
            has_ema[observed, None], 0.7 * ema[observed] + 0.3 * current, current
        )
        has_ema[observed] = True
        degree_sum[touched] += outgoing[touched] + incoming[touched]
        obs[touched] += 1
        last[touched] = times[b - 1]
        np.add.at(outgoing, source, 1)
        np.add.at(incoming, dest, 1)

    fit = np.concatenate(fit_features)
    if len(fit):
        median = np.median(fit, axis=0)
        mad = np.median(np.abs(fit - median), axis=0) * 1.4826
        std = np.std(fit, axis=0)
        scale = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1))
    else:
        median, scale = np.zeros(3), np.ones(3)
    frames = []
    for ids, split, spatial, temporal, valid, temporal_ok, x in records:
        attr = np.sqrt(np.mean(((x - median) / scale) ** 2, axis=2)).mean(axis=1)
        frames.append(pd.DataFrame({
            "event_id": ids, "split": split, "raw_sS": np.where(valid, spatial, 0),
            "raw_sA": np.where(valid, attr, 0), "raw_sT": np.where(temporal_ok, temporal, 0),
            "aS": valid, "aA": valid, "aT": temporal_ok, "r_it": temporal_ok.astype(float),
        }))
    scores = pd.concat(frames, ignore_index=True)
    train = scores.split == "train"
    for channel in "SAT":
        stat = fit_robust_channel_norm(scores.loc[train, "raw_s" + channel], scores.loc[train, "a" + channel], channel)
        scores["q" + channel] = apply_robust_softplus(scores["raw_s" + channel], scores["a" + channel], stat)
    total = scores[["aS", "aA", "aT"]].to_numpy(dtype=np.float32).sum(axis=1)
    mass = (scores[["qS", "qA", "qT"]].to_numpy(dtype=np.float32) *
            scores[["aS", "aA", "aT"]].to_numpy(dtype=np.float32)).sum(axis=1)
    scores["final_score"] = np.divide(mass, np.maximum(1, total))
    return scores
