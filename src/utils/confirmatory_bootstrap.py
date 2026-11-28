"""Paired chronological cluster bootstrap for the proposed Phase 4 endpoint."""
import numpy as np

from src.utils.metrics import compute_average_precision, compute_auroc

SCALES = (8, 16, 32)
REPLICATES = 1000
SEED = 2026


def paired_intervals(target, atomic_block, total_blocks, e00, r1, *, scale):
    """Inputs have identical event ordering. Score matrices are seed by event."""
    target = np.asarray(target)
    block = np.asarray(atomic_block)
    e00, r1 = np.asarray(e00), np.asarray(r1)
    if (target.ndim != 1 or block.shape != target.shape or block.dtype.kind not in "iu"
            or not (target == 0).any() or not (target == 1).any()
            or not np.isin(target, (0, 1)).all()
            or scale not in SCALES or block.min() < 0 or block.max() >= total_blocks):
        raise ValueError("Expected two-class outcomes and valid full-window atomic block ordinals")
    if (e00.ndim != 2 or not e00.shape[0] or e00.shape[1] != len(target)
            or e00.shape != r1.shape or not np.isfinite(e00).all() or not np.isfinite(r1).all()):
        raise ValueError("Expected paired finite scores for every seed and event")

    cluster_count = (total_blocks + scale - 1) // scale
    if cluster_count < 2:
        raise ValueError("At least two time clusters are required")
    cluster = block // scale
    order = np.argsort(cluster, kind="stable")
    groups = np.split(order, np.searchsorted(cluster[order], np.arange(1, cluster_count)))
    metrics = {"ap": compute_average_precision, "auroc": compute_auroc}

    def measure(indices):
        y = target[indices]
        return [np.mean([metric(y, new[indices]) - metric(y, old[indices])
                         for old, new in zip(e00, r1, strict=True)])
                for metric in metrics.values()]

    point = measure(np.arange(len(target)))
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(REPLICATES):
        selected = rng.integers(cluster_count, size=cluster_count)
        indices = np.concatenate([groups[j] for j in selected])
        if not len(indices) or target[indices].min() == target[indices].max():
            continue
        deltas.append(measure(indices))
    if len(deltas) < REPLICATES * .95:
        raise ValueError("Insufficient two-class bootstrap draws for this endpoint")
    intervals = np.quantile(deltas, (.025, .975), axis=0).T
    return {"clusters": cluster_count, "valid_replicates": len(deltas),
            "metrics": {key: {"delta_seed_mean": float(value), "ci95": ci.tolist()}
                        for key, value, ci in zip(metrics, point, intervals, strict=True)}}

