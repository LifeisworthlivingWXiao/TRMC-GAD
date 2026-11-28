"""History reliability, tail-preserving robust softplus normalization, availability fusion,
and ring-buffer / negative-queue state containers.

Implements Sections 1.3, 1.4 (cache/queue), and 1.6 of research_contract_mvp.md v1.1.
All critical numerical operations (reliability, normalization, softplus, fusion) run in FP32
with deterministic edge-case fallbacks and full audit logging.
Works both in pure NumPy (for independent CPU verification/audit) and PyTorch (for training).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

EPS = 1e-8


# ---------------------------------------------------------------------------
# Section 1.3: Training-Median Driven Anti-Collapse History Reliability
# ---------------------------------------------------------------------------


@dataclass
class ReliabilityScaleStats:
    """Training-fitted median scale constants (k0, tau_d, d0) with fallback audit."""

    k0: float
    tau_d: float
    d0: float
    min_obs: int = 2
    eta: float = 0.7
    fallbacks: Dict[str, str] = None  # type: ignore[assignment]

    r_ref: Optional[float] = None
    reference_observations: int = 0

    def __post_init__(self) -> None:
        if self.r_ref is not None and (not np.isfinite(self.r_ref) or not 0 < self.r_ref <= 1):
            raise ValueError("Reliability reference must be finite and in (0, 1]")
        if self.fallbacks is None:
            self.fallbacks = {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k0": float(self.k0),
            "tau_d": float(self.tau_d),
            "d0": float(self.d0),
            "min_obs": int(self.min_obs),
            "eta": float(self.eta),
            "fallbacks": dict(self.fallbacks),
            **({"r_ref": self.r_ref, "reference_observations": self.reference_observations,
                "reference_quantile": 0.75, "reference_split": "train"} if self.r_ref is not None else {}),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReliabilityScaleStats":
        return cls(
            k0=float(d["k0"]),
            tau_d=float(d["tau_d"]),
            d0=float(d["d0"]),
            min_obs=int(d.get("min_obs", 2)),
            eta=float(d.get("eta", 0.7)),
            fallbacks=dict(d.get("fallbacks", {})),
            r_ref=float(d["r_ref"]) if d.get("r_ref") is not None else None,
            reference_observations=int(d.get("reference_observations", 0)),
        )


def _fit_positive_median(
    values: np.ndarray,
    fallback_val: float,
    name: str,
    fallbacks: Dict[str, str],
) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        fallbacks[name] = f"empty_valid_set_fallback_{fallback_val}"
        return float(fallback_val)
    med = float(np.median(arr))
    if med > 0.0:
        return med
    pos = arr[arr > 0.0]
    if pos.size > 0:
        med_pos = float(np.median(pos))
        fallbacks[name] = f"zero_median_used_positive_median_{med_pos}"
        return med_pos
    fallbacks[name] = f"no_positive_values_fallback_{fallback_val}"
    return float(fallback_val)


def fit_reliability_scales(
    n_hist: np.ndarray,
    recency_dt: np.ndarray,
    hist_degree: np.ndarray,
    min_obs: int = 2,
    eta: float = 0.7,
    min_time_resolution: float = 1.0,
) -> ReliabilityScaleStats:
    """Fit (k0, tau_d, d0) strictly on training-split valid history records (n_hist >= min_obs)."""
    n_arr = np.asarray(n_hist, dtype=np.float64)
    dt_arr = np.asarray(recency_dt, dtype=np.float64)
    deg_arr = np.asarray(hist_degree, dtype=np.float64)
    valid = n_arr >= min_obs

    fallbacks: Dict[str, str] = {}
    k0 = _fit_positive_median(n_arr[valid], fallback_val=1.0, name="k0", fallbacks=fallbacks)
    # Positive time intervals only for tau_d
    dt_valid = dt_arr[valid]
    dt_pos = dt_valid[np.isfinite(dt_valid) & (dt_valid > 0.0)]
    tau_d = _fit_positive_median(
        dt_pos, fallback_val=float(min_time_resolution), name="tau_d", fallbacks=fallbacks
    )
    d0 = _fit_positive_median(deg_arr[valid], fallback_val=1.0, name="d0", fallbacks=fallbacks)
    return ReliabilityScaleStats(
        k0=k0, tau_d=tau_d, d0=d0, min_obs=min_obs, eta=eta, fallbacks=fallbacks
    )


def fit_train_reliability_reference(
    stats: ReliabilityScaleStats,
    n_hist: np.ndarray,
    recency: np.ndarray,
    degree: np.ndarray,
) -> ReliabilityScaleStats:
    """Fit Q75 on unscaled reliability from valid real TRAIN observations."""
    raw_stats = replace(stats, r_ref=None, reference_observations=0)
    mask, raw, _ = compute_reliability_numpy(n_hist, recency, degree, raw_stats)
    valid = raw[(mask > 0) & np.isfinite(raw)]
    if not valid.size:
        raise ValueError("Cannot calibrate reliability without valid training observations")
    reference = float(np.quantile(valid, 0.75))
    if reference <= 0:
        raise ValueError("Training reliability Q75 is zero")
    return replace(raw_stats, r_ref=reference, reference_observations=int(valid.size))


def compute_reliability_numpy(
    n_hist: np.ndarray,
    recency_dt: np.ndarray,
    hist_degree: np.ndarray,
    stats: ReliabilityScaleStats,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (m_it, r_it, w_train) in FP32 strictly per Section 1.3.

    r_it = m_it * [ (a_n/(1+a_n)) * (1/(1+a_dt)) * (a_d/(1+a_d)) ]^(1/3)
    w_train = m_it * [(1 - eta) + eta * r_it]
    Hard mask m_it = I(n_hist >= min_obs): when m_it == 0, r_it = 0 without touching undefined dt.
    """
    n_arr = np.asarray(n_hist, dtype=np.float32)
    dt_arr = np.asarray(recency_dt, dtype=np.float32)
    deg_arr = np.asarray(hist_degree, dtype=np.float32)

    m_it = (n_arr >= float(stats.min_obs)).astype(np.float32)
    # Safe non-negative sanitization only for valid entries; invalid entries stay 0
    safe_n = np.where(m_it > 0.5, np.maximum(n_arr, 0.0), 0.0)
    safe_dt = np.where(m_it > 0.5, np.maximum(np.nan_to_num(dt_arr, nan=0.0), 0.0), 0.0)
    safe_d = np.where(m_it > 0.5, np.maximum(np.nan_to_num(deg_arr, nan=0.0), 0.0), 0.0)

    a_n = np.log1p(safe_n / np.float32(stats.k0))
    a_dt = np.log1p(safe_dt / np.float32(stats.tau_d))
    a_d = np.log1p(safe_d / np.float32(stats.d0))

    term_n = a_n / (np.float32(1.0) + a_n)
    term_dt = np.float32(1.0) / (np.float32(1.0) + a_dt)
    term_d = a_d / (np.float32(1.0) + a_d)

    prod = np.maximum(term_n * term_dt * term_d, np.float32(0.0))
    r_it = m_it * np.cbrt(prod).astype(np.float32)
    r_it = np.clip(r_it, np.float32(0.0), np.float32(1.0))

    if stats.r_ref is not None:
        r_it = m_it * np.minimum(np.float32(1.0), r_it / np.float32(stats.r_ref))
    eta = np.float32(stats.eta)
    w_train = m_it * ((np.float32(1.0) - eta) + eta * r_it)
    return m_it, r_it, w_train


def compute_reliability_torch(
    n_hist: Any,
    recency_dt: Any,
    hist_degree: Any,
    stats: ReliabilityScaleStats,
) -> Tuple[Any, Any, Any]:
    """PyTorch FP32 equivalent of compute_reliability_numpy."""
    assert torch is not None, "PyTorch is required for compute_reliability_torch"
    n_t = n_hist.to(dtype=torch.float32)
    dt_t = recency_dt.to(dtype=torch.float32)
    deg_t = hist_degree.to(dtype=torch.float32)

    m_it = (n_t >= float(stats.min_obs)).to(dtype=torch.float32)
    safe_n = torch.where(m_it > 0.5, torch.clamp(n_t, min=0.0), torch.zeros_like(n_t))
    safe_dt = torch.where(
        m_it > 0.5, torch.clamp(torch.nan_to_num(dt_t, nan=0.0), min=0.0), torch.zeros_like(dt_t)
    )
    safe_d = torch.where(
        m_it > 0.5, torch.clamp(torch.nan_to_num(deg_t, nan=0.0), min=0.0), torch.zeros_like(deg_t)
    )

    a_n = torch.log1p(safe_n / float(stats.k0))
    a_dt = torch.log1p(safe_dt / float(stats.tau_d))
    a_d = torch.log1p(safe_d / float(stats.d0))

    prod = torch.clamp((a_n / (1.0 + a_n)) * (1.0 / (1.0 + a_dt)) * (a_d / (1.0 + a_d)), min=0.0)
    r_it = torch.clamp(m_it * torch.pow(prod, 1.0 / 3.0), min=0.0, max=1.0)
    if stats.r_ref is not None:
        r_it = m_it * torch.clamp(r_it / stats.r_ref, max=1.0)
    w_train = m_it * ((1.0 - float(stats.eta)) + float(stats.eta) * r_it)
    return m_it, r_it, w_train


# ---------------------------------------------------------------------------
# Section 1.6: Tail-Preserving Causal Normalization & Availability Fusion
# ---------------------------------------------------------------------------


@dataclass
class ChannelNormStats:
    channel: str
    mu: float
    sigma: float
    mad: float
    n_valid: int
    fallback_used: Optional[str] = None
    is_constant_train_channel: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "mu": float(self.mu),
            "sigma": float(self.sigma),
            "mad": float(self.mad),
            "n_valid": int(self.n_valid),
            "fallback_used": self.fallback_used,
            "is_constant_train_channel": bool(self.is_constant_train_channel),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ChannelNormStats":
        return cls(
            channel=str(d["channel"]),
            mu=float(d["mu"]),
            sigma=float(d["sigma"]),
            mad=float(d["mad"]),
            n_valid=int(d["n_valid"]),
            fallback_used=d.get("fallback_used"),
            is_constant_train_channel=bool(d.get("is_constant_train_channel", False)),
        )


def fit_robust_channel_norm(
    raw_scores: np.ndarray, valid_mask: np.ndarray, channel: str
) -> ChannelNormStats:
    """Fit median & MAD scale on training valid raw scores with pre-registered fallback chain.

    Fallback order when 1.4826 * MAD == 0:
      1) IQR / 1.349
      2) training std
      3) max(1e-6, 1e-6 * max(1, |mu|))
    """
    s = np.asarray(raw_scores, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=bool)
    vals = s[m & np.isfinite(s)]
    n_valid = int(vals.size)
    if n_valid == 0:
        return ChannelNormStats(
            channel=channel,
            mu=0.0,
            sigma=1.0,
            mad=0.0,
            n_valid=0,
            fallback_used="empty_valid_channel_default_0_1",
            is_constant_train_channel=True,
        )

    mu = float(np.median(vals))
    mad = float(np.median(np.abs(vals - mu)))
    sigma = 1.4826 * mad
    fallback_used: Optional[str] = None
    is_const = False

    if sigma <= 0.0:
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        iqr_scale = float((q75 - q25) / 1.349)
        if iqr_scale > 0.0:
            sigma = iqr_scale
            fallback_used = "iqr_div_1.349"
        else:
            std_scale = float(np.std(vals))
            if std_scale > 0.0:
                sigma = std_scale
                fallback_used = "train_std"
            else:
                sigma = max(1e-6, 1e-6 * max(1.0, abs(mu)))
                fallback_used = "epsilon_floor_constant_channel"
                is_const = True

    return ChannelNormStats(
        channel=channel,
        mu=mu,
        sigma=sigma,
        mad=mad,
        n_valid=n_valid,
        fallback_used=fallback_used,
        is_constant_train_channel=is_const,
    )


def stable_softplus_fp32(x: np.ndarray) -> np.ndarray:
    """Numerically stable FP32 softplus matching torch.nn.functional.softplus(x, beta=1, threshold=20)."""
    xf = np.asarray(x, dtype=np.float32)
    return np.where(
        xf > np.float32(20.0),
        xf,
        np.log1p(np.exp(np.clip(xf, np.float32(-80.0), np.float32(20.0)))),
    ).astype(np.float32)


def apply_robust_softplus(
    raw_scores: np.ndarray, valid_mask: np.ndarray, stats: ChannelNormStats
) -> np.ndarray:
    """Compute q_u = softplus((s_u - mu_u) / sigma_u) in FP32; invalid positions set to 0.0."""
    s = np.asarray(raw_scores, dtype=np.float32)
    m = np.asarray(valid_mask, dtype=bool)
    z = np.where(m, (s - np.float32(stats.mu)) / np.float32(stats.sigma), np.float32(0.0))
    q = np.where(m, stable_softplus_fp32(z), np.float32(0.0))
    return q.astype(np.float32)


def fuse_scores_availability(
    qS: np.ndarray,
    qA: np.ndarray,
    qT: np.ndarray,
    aS: np.ndarray,
    aA: np.ndarray,
    aT: np.ndarray,
    r_it: np.ndarray,
    beta: float = 1.0,
    gamma: float = 1.0,
    use_reliability: bool = True,
    eps: float = EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse normalized branch scores per Section 1.6 in FP32.

    s_{i,t} = (a_S q_S + beta a_A q_A + gamma a_T w_T q_T) / (a_S + beta a_A + gamma a_T w_T + eps)
    where w_T = r_it when use_reliability=True else 1.0.
    If raw denominator (without eps) == 0, marks scorable = False and sets final_score = 0.0
    (evaluation applies worst-rank fallback without dropping records).
    """
    qS_f = np.asarray(qS, dtype=np.float32)
    qA_f = np.asarray(qA, dtype=np.float32)
    qT_f = np.asarray(qT, dtype=np.float32)
    aS_f = np.asarray(aS, dtype=np.float32)
    aA_f = np.asarray(aA, dtype=np.float32)
    aT_f = np.asarray(aT, dtype=np.float32)
    wT_f = np.asarray(r_it, dtype=np.float32) if use_reliability else np.ones_like(aT_f)

    b = np.float32(beta)
    g = np.float32(gamma)
    num = aS_f * qS_f + b * aA_f * qA_f + g * aT_f * wT_f * qT_f
    denom_raw = aS_f + b * aA_f + g * aT_f * wT_f
    scorable = denom_raw > np.float32(0.0)
    final_score = np.where(scorable, num / (denom_raw + np.float32(eps)), np.float32(0.0))
    return final_score.astype(np.float32), scorable


# ---------------------------------------------------------------------------
# Section 1.4: Ring Buffer History State & Causal Negative Queue (CPU/GPU)
# ---------------------------------------------------------------------------


class HistoryRingBuffer:
    """Fixed-capacity (max_len=8) per-node detached history ring buffer.

    Stores `(timestamp, embedding, degree, valid, param_version)` strictly detached.
    Supports exact chronological reading, atomic batch commits (order-invariant for
    same-timestamp multi-events via deterministic mean aggregation), and full
    state_dict/load_state_dict for checkpoint resume.
    """

    def __init__(
        self,
        num_nodes: int,
        embed_dim: int,
        max_len: int = 8,
        storage_device: str = "cpu",
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.embed_dim = int(embed_dim)
        self.max_len = int(max_len)
        self.storage_device = storage_device
        self.param_version: int = 0
        self.reset()

    def reset(self) -> None:
        """Clear all history (mandatory at every epoch start and before eval replay)."""
        self.embeddings = np.zeros((self.num_nodes, self.max_len, self.embed_dim), dtype=np.float32)
        self.timestamps = np.full((self.num_nodes, self.max_len), np.nan, dtype=np.float64)
        self.degrees = np.zeros((self.num_nodes, self.max_len), dtype=np.float32)
        self.versions = np.zeros((self.num_nodes, self.max_len), dtype=np.int64)
        self.counts = np.zeros(self.num_nodes, dtype=np.int64)  # total valid stored (0..max_len)
        self.write_ptr = np.zeros(self.num_nodes, dtype=np.int64)

    def read_batch(
        self, node_ids: np.ndarray, current_timestamp: float
    ) -> Dict[str, np.ndarray]:
        """Read strictly-earlier history sequences in chronological order for a batch of nodes.

        Does NOT mutate state (safe for repeated inference scoring).
        """
        ids = np.asarray(node_ids, dtype=np.int64)
        bsz = ids.size
        seq_emb = np.zeros((bsz, self.max_len, self.embed_dim), dtype=np.float32)
        seq_dt = np.zeros((bsz, self.max_len), dtype=np.float32)
        lengths = np.zeros(bsz, dtype=np.int64)
        recency = np.full(bsz, np.nan, dtype=np.float32)
        mean_deg = np.zeros(bsz, dtype=np.float32)
        mean_staleness = np.zeros(bsz, dtype=np.float32)

        t_cur = float(current_timestamp)
        for i, u in enumerate(ids.tolist()):
            c = int(self.counts[u])
            if c == 0:
                continue
            # Reconstruct chronological order from circular buffer
            if c < self.max_len:
                idxs = list(range(c))
            else:
                p = int(self.write_ptr[u])
                idxs = list(range(p, self.max_len)) + list(range(0, p))

            ts_seq = self.timestamps[u, idxs]
            # Strict causality assertion: every stored timestamp must be strictly < t_cur
            if np.any(ts_seq >= t_cur):
                raise AssertionError(
                    f"Causality violation in HistoryRingBuffer for node {u}: "
                    f"stored max ts {float(np.max(ts_seq))} >= current ts {t_cur}"
                )
            lengths[i] = c
            seq_emb[i, :c, :] = self.embeddings[u, idxs, :]
            # Step-wise delta t: dt[0] = 0, dt[k] = ts[k] - ts[k-1]
            dts = np.zeros(c, dtype=np.float32)
            if c > 1:
                dts[1:] = np.maximum(ts_seq[1:] - ts_seq[:-1], 0.0).astype(np.float32)
            seq_dt[i, :c] = dts
            recency[i] = np.float32(max(0.0, t_cur - float(ts_seq[-1])))
            mean_deg[i] = np.float32(np.mean(self.degrees[u, idxs]))
            mean_staleness[i] = np.float32(np.mean(self.param_version - self.versions[u, idxs]))

        return {
            "seq_emb": seq_emb,
            "seq_dt": seq_dt,
            "lengths": lengths,
            "recency": recency,
            "mean_degree": mean_deg,
            "mean_staleness": mean_staleness,
        }

    def commit_atomic_block(
        self,
        node_ids: np.ndarray,
        embeddings: np.ndarray,
        degrees: np.ndarray,
        timestamp: float,
        param_version: Optional[int] = None,
    ) -> None:
        """Atomically commit detached observations for a completed timestamp block.

        Same-timestamp multi-events for the same node are aggregated deterministically
        by arithmetic mean of embeddings and degrees so the committed state is 100%
        invariant to row permutation and micro-batch splitting.
        """
        if param_version is not None:
            self.param_version = int(param_version)
        ids = np.asarray(node_ids, dtype=np.int64)
        embs = np.asarray(embeddings, dtype=np.float32)
        degs = np.asarray(degrees, dtype=np.float32)
        t_val = float(timestamp)

        by_node: Dict[int, List[int]] = {}
        for idx, u in enumerate(ids.tolist()):
            by_node.setdefault(u, []).append(idx)

        for u in sorted(by_node.keys()):
            rows = by_node[u]
            agg_emb = np.mean(embs[rows], axis=0).astype(np.float32)
            agg_deg = float(np.mean(degs[rows]))
            ptr = int(self.write_ptr[u])
            self.embeddings[u, ptr, :] = agg_emb
            self.timestamps[u, ptr] = t_val
            self.degrees[u, ptr] = agg_deg
            self.versions[u, ptr] = self.param_version
            self.write_ptr[u] = (ptr + 1) % self.max_len
            if self.counts[u] < self.max_len:
                self.counts[u] += 1

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_nodes": self.num_nodes,
            "embed_dim": self.embed_dim,
            "max_len": self.max_len,
            "param_version": self.param_version,
            "embeddings": self.embeddings.copy(),
            "timestamps": self.timestamps.copy(),
            "degrees": self.degrees.copy(),
            "versions": self.versions.copy(),
            "counts": self.counts.copy(),
            "write_ptr": self.write_ptr.copy(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.param_version = int(state["param_version"])
        self.embeddings = np.array(state["embeddings"], dtype=np.float32, copy=True)
        self.timestamps = np.array(state["timestamps"], dtype=np.float64, copy=True)
        self.degrees = np.array(state["degrees"], dtype=np.float32, copy=True)
        self.versions = np.array(state["versions"], dtype=np.int64, copy=True)
        self.counts = np.array(state["counts"], dtype=np.int64, copy=True)
        self.write_ptr = np.array(state["write_ptr"], dtype=np.int64, copy=True)


class CausalNegativeQueue:
    """FIFO detached negative sample queue (max_size=1024) strictly from earlier timestamps.

    Stores (embedding, node_id, timestamp). Excludes same-identity negatives at query time.
    Committed strictly after a timestamp block finishes, sorted deterministically by node_id
    so queue contents are invariant to same-timestamp row permutation and micro-batching.
    """

    def __init__(self, max_size: int = 1024, embed_dim: int = 64) -> None:
        self.max_size = int(max_size)
        self.embed_dim = int(embed_dim)
        self.reset()

    def reset(self) -> None:
        self.embeddings = np.zeros((0, self.embed_dim), dtype=np.float32)
        self.node_ids = np.zeros(0, dtype=np.int64)
        self.timestamps = np.zeros(0, dtype=np.float64)

    def __len__(self) -> int:
        return int(self.node_ids.size)

    def get_negatives(self, current_timestamp: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return all queued embeddings and node_ids strictly earlier than current_timestamp."""
        if self.node_ids.size == 0:
            return np.zeros((0, self.embed_dim), dtype=np.float32), np.zeros(0, dtype=np.int64)
        mask = self.timestamps < float(current_timestamp)
        return self.embeddings[mask], self.node_ids[mask]

    def enqueue_atomic_block(
        self, node_ids: np.ndarray, embeddings: np.ndarray, timestamp: float
    ) -> None:
        """Deterministically enqueue mean-aggregated per-node predictions after block completion."""
        ids = np.asarray(node_ids, dtype=np.int64)
        embs = np.asarray(embeddings, dtype=np.float32)
        if ids.size == 0:
            return
        by_node: Dict[int, List[int]] = {}
        for idx, u in enumerate(ids.tolist()):
            by_node.setdefault(u, []).append(idx)
        uniq_nodes = sorted(by_node.keys())
        agg_embs = np.stack([np.mean(embs[by_node[u]], axis=0) for u in uniq_nodes], axis=0).astype(
            np.float32
        )
        new_ids = np.asarray(uniq_nodes, dtype=np.int64)
        new_ts = np.full(len(uniq_nodes), float(timestamp), dtype=np.float64)

        self.embeddings = np.concatenate([self.embeddings, agg_embs], axis=0)
        self.node_ids = np.concatenate([self.node_ids, new_ids], axis=0)
        self.timestamps = np.concatenate([self.timestamps, new_ts], axis=0)

        if self.node_ids.size > self.max_size:
            excess = self.node_ids.size - self.max_size
            self.embeddings = self.embeddings[excess:]
            self.node_ids = self.node_ids[excess:]
            self.timestamps = self.timestamps[excess:]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_size": self.max_size,
            "embed_dim": self.embed_dim,
            "embeddings": self.embeddings.copy(),
            "node_ids": self.node_ids.copy(),
            "timestamps": self.timestamps.copy(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.embeddings = np.array(state["embeddings"], dtype=np.float32, copy=True)
        self.node_ids = np.array(state["node_ids"], dtype=np.int64, copy=True)
        self.timestamps = np.array(state["timestamps"], dtype=np.float64, copy=True)
