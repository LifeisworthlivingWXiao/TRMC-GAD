"""Core causal temporal data structures, atomic time-block splitting, and sparse temporal index.

Enforces Section 1.1 & 2.1 of research_contract_mvp.md v1.1:
- Strict label isolation: training loaders NEVER hold y_true columns; labels live in a
  separate labels.parquet file keyed by (dataset, split, node_id, timestamp, event_id).
- Atomic same-timestamp grouping: all records sharing a timestamp are assigned to the same
  split and scored before any state update for that timestamp is committed.
- Sparse temporal neighbor sampling [15, 10] strictly respecting legal time bounds
  (< t for pre-event JODIE streams; <= t for post-snapshot Elliptic++ Actors).
- Zero dense N x N matrices anywhere.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ProtocolType = Literal["pre_event", "post_snapshot"]

REQUIRED_LABEL_COLS = [
    "dataset",
    "split",
    "node_id",
    "timestamp",
    "event_id",
    "y_true",
    "eval_mask",
]


@dataclass(frozen=True)
class TimeBlock:
    """An atomic timestamp group of observations."""

    timestamp: float
    event_ids: np.ndarray  # int64, shape [M]
    node_ids: np.ndarray  # int64 mapped dense internal IDs [0..N-1], shape [M]
    stable_ids: List[str]  # original stable external IDs, length M
    features: np.ndarray  # float32, shape [M, D]
    feature_valid_mask: np.ndarray  # float32 (0 or 1), shape [M, D]
    has_valid_features: np.ndarray  # bool, shape [M]
    split: str  # "train" | "val" | "test"
    # Edges observed at this timestamp (for post-snapshot or post-event commit)
    edge_src: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    edge_dst: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    edge_attr: Optional[np.ndarray] = None  # float32 [E_t, D_e] or None
    valid_history_mask: Optional[np.ndarray] = None  # >=2 strictly earlier observation times
    event_timestamps: Optional[np.ndarray] = None  # original event identities inside a packed block

    @property
    def commit_time(self) -> float:
        """The entire block becomes visible after its last observed timestamp."""
        if self.event_timestamps is None:
            return self.timestamp
        return float(self.event_timestamps[-1])

    def event_time(self, row: int) -> float:
        """Original event timestamp for output and label joins."""
        return self.timestamp if self.event_timestamps is None else float(self.event_timestamps[row])



@dataclass
class CausalDatasetBundle:
    """Strictly label-free temporal dataset bundle for training and inference."""

    dataset_name: str
    protocol: ProtocolType
    num_nodes: int
    feature_dim: int
    id_to_idx: Dict[str, int]
    idx_to_id: List[str]
    train_blocks: List[TimeBlock]
    val_blocks: List[TimeBlock]
    test_blocks: List[TimeBlock]
    split_metadata: Dict[str, Any]
    labels_path: Optional[Path] = None  # Separate file; NEVER loaded during training

    def iter_blocks(self, split: str) -> List[TimeBlock]:
        if split == "train":
            return self.train_blocks
        if split == "val":
            return self.val_blocks
        if split == "test":
            return self.test_blocks
        raise ValueError(f"Unknown split: {split}")



def pre_event_block_ranges(timestamps: np.ndarray, splits: np.ndarray, max_rows: Optional[int]):
    """Greedily pack consecutive whole timestamp groups within one split."""
    if len(timestamps) != len(splits) or not len(timestamps) or not np.all(np.diff(timestamps) >= 0):
        raise ValueError("Pre-event block input must be aligned and chronologically sorted")
    if max_rows is not None and (type(max_rows) is not int or max_rows < 1):
        raise ValueError("The maximum causal block size must be a positive integer")
    cuts = np.r_[0, np.flatnonzero(timestamps[1:] != timestamps[:-1]) + 1, len(timestamps)]
    start = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        if not np.all(splits[a:b] == splits[a]):
            raise ValueError("A raw timestamp crossed split boundaries")
        if max_rows is not None and b - a > max_rows:
            raise ValueError(f"Raw timestamp {timestamps[a]} has {b - a} rows, above cap {max_rows}")
        if max_rows is None:
            yield int(a), int(b)
        elif a > start and (splits[a] != splits[start] or b - start > max_rows):
            yield int(start), int(a)
            start = a
    if max_rows is not None:
        yield int(start), len(timestamps)

def compute_split_hash(
    train_event_ids: Sequence[int],
    val_event_ids: Sequence[int],
    test_event_ids: Sequence[int],
) -> str:
    """Deterministic SHA-256 over the exact event ID partition."""
    h = hashlib.sha256()
    for name, ids in [("train", train_event_ids), ("val", val_event_ids), ("test", test_event_ids)]:
        arr = np.asarray(ids, dtype=np.int64)
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def assign_atomic_temporal_splits(
    timestamps: np.ndarray,
    split_ratio: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    explicit_step_counts: Optional[Tuple[int, int, int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Assign each record to 'train', 'val', or 'test' without ever splitting a timestamp.

    - For continuous streams (JODIE): computes cumulative event counts over sorted unique
      timestamps and places each entire timestamp atomically into train / val / test.
    - For discrete snapshots (Elliptic++ 49 steps): uses explicit_step_counts=(34, 7, 8)
      over sorted unique timesteps.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    n = ts.size
    if n == 0:
        raise ValueError("Cannot split empty timestamp array")

    uniq_ts, inverse, counts = np.unique(ts, return_inverse=True, return_counts=True)
    num_unique = uniq_ts.size

    if explicit_step_counts is not None:
        n_tr, n_va, n_te = explicit_step_counts
        if n_tr + n_va + n_te != num_unique:
            # Fallback proportionally only if synthetic fixture has fewer steps
            total_cfg = n_tr + n_va + n_te
            n_tr = max(1, int(round(num_unique * n_tr / total_cfg)))
            n_va = max(1, int(round(num_unique * n_va / total_cfg)))
            n_te = max(1, num_unique - n_tr - n_va)
            if n_tr + n_va + n_te > num_unique:
                n_tr = max(1, num_unique - n_va - n_te)
        ts_split = np.empty(num_unique, dtype=object)
        ts_split[:n_tr] = "train"
        ts_split[n_tr : n_tr + n_va] = "val"
        ts_split[n_tr + n_va :] = "test"
    else:
        r_tr, r_va, r_te = split_ratio
        if not np.isclose(r_tr + r_va + r_te, 1.0, atol=1e-6):
            raise ValueError(f"split_ratio must sum to 1.0, got {split_ratio}")
        cum_frac = np.cumsum(counts) / float(n)
        ts_split = np.empty(num_unique, dtype=object)
        for i in range(num_unique):
            if cum_frac[i] <= r_tr or i == 0:
                ts_split[i] = "train"
            elif cum_frac[i] <= r_tr + r_va:
                ts_split[i] = "val"
            else:
                ts_split[i] = "test"
        # Ensure non-empty val/test if >= 3 unique timestamps exist
        if num_unique >= 3:
            if not np.any(ts_split == "test"):
                ts_split[-1] = "test"
            if not np.any(ts_split == "val"):
                ts_split[-2] = "val"

    splits = ts_split[inverse]
    tr_mask = splits == "train"
    va_mask = splits == "val"
    te_mask = splits == "test"

    # Assert strict chronological ordering and zero timestamp overlap
    tr_ts = set(ts[tr_mask].tolist())
    va_ts = set(ts[va_mask].tolist())
    te_ts = set(ts[te_mask].tolist())
    assert tr_ts.isdisjoint(va_ts) and tr_ts.isdisjoint(te_ts) and va_ts.isdisjoint(te_ts), (
        "Timestamp leaked across splits!"
    )
    if tr_ts and va_ts:
        assert max(tr_ts) < min(va_ts), "Non-monotonic train->val split"
    if va_ts and te_ts:
        assert max(va_ts) < min(te_ts), "Non-monotonic val->test split"

    meta = {
        "num_records": int(n),
        "num_unique_timestamps": int(num_unique),
        "train_count": int(np.sum(tr_mask)),
        "val_count": int(np.sum(va_mask)),
        "test_count": int(np.sum(te_mask)),
        "actual_ratios": [
            round(float(np.sum(tr_mask)) / n, 6),
            round(float(np.sum(va_mask)) / n, 6),
            round(float(np.sum(te_mask)) / n, 6),
        ],
        "train_ts_range": [float(min(tr_ts)), float(max(tr_ts))] if tr_ts else None,
        "val_ts_range": [float(min(va_ts)), float(max(va_ts))] if va_ts else None,
        "test_ts_range": [float(min(te_ts)), float(max(te_ts))] if te_ts else None,
    }
    return splits, meta


class SparseTemporalGraphIndex:
    """CPU sparse adjacency list with strict causal timestamp filtering and bounded sampling.

    Stores undirected/directed neighbor lists sorted chronologically by insertion time.
    Never allocates an N x N matrix. Supports O(deg) or O(log deg) causal neighbor lookup
    and deterministic [k1, k2] two-hop GraphSAGE sampling.
    """

    def __init__(self, num_nodes: int, undirected: bool = True) -> None:
        self.num_nodes = int(num_nodes)
        self.undirected = bool(undirected)
        self._nbrs: List[List[int]] = [[] for _ in range(self.num_nodes)]
        self._times: List[List[float]] = [[] for _ in range(self.num_nodes)]
        self._edge_count: int = 0

    def reset(self) -> None:
        self._nbrs = [[] for _ in range(self.num_nodes)]
        self._times = [[] for _ in range(self.num_nodes)]
        self._edge_count = 0

    def add_edges(
        self, src: np.ndarray, dst: np.ndarray, timestamp: float
    ) -> None:
        """Append edges observed at `timestamp` (must be non-decreasing)."""
        ts_val = float(timestamp)
        src_arr = np.asarray(src, dtype=np.int64)
        dst_arr = np.asarray(dst, dtype=np.int64)
        for u, v in zip(src_arr.tolist(), dst_arr.tolist()):
            if u < 0 or v < 0 or u >= self.num_nodes or v >= self.num_nodes:
                continue
            self._nbrs[u].append(v)
            self._times[u].append(ts_val)
            self._edge_count += 1
            if self.undirected and u != v:
                self._nbrs[v].append(u)
                self._times[v].append(ts_val)

    def get_legal_neighbors(
        self, node_idx: int, cutoff_time: float, strict: bool = True
    ) -> np.ndarray:
        """Return unique legal neighbors with timestamp < cutoff_time (if strict) or <= cutoff_time."""
        times = self._times[node_idx]
        if not times:
            return np.empty(0, dtype=np.int64)
        # Binary search because times are appended in non-decreasing order
        lo, hi = 0, len(times)
        if strict:
            while lo < hi:
                mid = (lo + hi) // 2
                if times[mid] < cutoff_time:
                    lo = mid + 1
                else:
                    hi = mid
        else:
            while lo < hi:
                mid = (lo + hi) // 2
                if times[mid] <= cutoff_time:
                    lo = mid + 1
                else:
                    hi = mid
        if lo == 0:
            return np.empty(0, dtype=np.int64)
        return np.asarray(self._nbrs[node_idx][:lo], dtype=np.int64)

    def degree(self, node_idx: int, cutoff_time: float, strict: bool = True) -> int:
        return int(self.get_legal_neighbors(node_idx, cutoff_time, strict=strict).size)

    def sample_two_hop_subgraph(
        self,
        seed_nodes: np.ndarray,
        cutoff_time: float,
        num_neighbors: Sequence[int] = (15, 10),
        strict: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deterministically sample a 2-hop sparse ego-subgraph around seed_nodes.

        Returns:
            subset_nodes: int64 [K], unique global node IDs (seed_nodes come first in order)
            edge_index: int64 [2, E_sub], local indices into subset_nodes (dst -> src message flow)
            has_neighbors: bool [len(seed_nodes)], True iff seed has >=1 legal 1-hop neighbor
        """
        if rng is None:
            rng = np.random.default_rng(42)

        seeds = np.asarray(seed_nodes, dtype=np.int64)
        # Preserve seed ordering for first len(seeds) entries (deduplicated mapping)
        global_to_local: Dict[int, int] = {}
        subset_list: List[int] = []
        for s in seeds.tolist():
            if s not in global_to_local:
                global_to_local[s] = len(subset_list)
                subset_list.append(s)

        has_neighbors = np.zeros(len(seeds), dtype=bool)
        edge_src_local: List[int] = []
        edge_dst_local: List[int] = []

        k1 = int(num_neighbors[0]) if len(num_neighbors) >= 1 else 15
        k2 = int(num_neighbors[1]) if len(num_neighbors) >= 2 else 10

        # Deterministic per-node sampling (order-invariant across batch permutations!)
        hop1_frontier: List[int] = []
        seen_hop1 = set(global_to_local.keys())

        for idx_in_batch, u in enumerate(seeds.tolist()):
            nbrs = self.get_legal_neighbors(u, cutoff_time, strict=strict)
            if nbrs.size == 0:
                continue
            has_neighbors[idx_in_batch] = True
            # Deduplicate while keeping sorted order for batch-permutation determinism
            uniq_nbrs = np.unique(nbrs)
            if uniq_nbrs.size > k1:
                node_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)) ^ (u * 2654435761 & 0xFFFFFFFF))
                chosen = node_rng.choice(uniq_nbrs, size=k1, replace=False)
            else:
                chosen = uniq_nbrs
            u_loc = global_to_local[u]
            for v in chosen.tolist():
                if v not in global_to_local:
                    global_to_local[v] = len(subset_list)
                    subset_list.append(v)
                v_loc = global_to_local[v]
                edge_src_local.append(v_loc)
                edge_dst_local.append(u_loc)
                if v not in seen_hop1:
                    seen_hop1.add(v)
                    hop1_frontier.append(v)

        # Hop 2
        if k2 > 0 and hop1_frontier:
            hop1_frontier.sort()
            for v in hop1_frontier:
                nbrs2 = self.get_legal_neighbors(v, cutoff_time, strict=strict)
                if nbrs2.size == 0:
                    continue
                uniq_nbrs2 = np.unique(nbrs2)
                if uniq_nbrs2.size > k2:
                    node_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)) ^ (v * 2654435761 & 0xFFFFFFFF))
                    chosen2 = node_rng.choice(uniq_nbrs2, size=k2, replace=False)
                else:
                    chosen2 = uniq_nbrs2
                v_loc = global_to_local[v]
                for w in chosen2.tolist():
                    if w not in global_to_local:
                        global_to_local[w] = len(subset_list)
                        subset_list.append(w)
                    w_loc = global_to_local[w]
                    edge_src_local.append(w_loc)
                    edge_dst_local.append(v_loc)

        subset_nodes = np.asarray(subset_list, dtype=np.int64)
        if edge_src_local:
            edge_index = np.vstack(
                [np.asarray(edge_src_local, dtype=np.int64), np.asarray(edge_dst_local, dtype=np.int64)]
            )
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
        return subset_nodes, edge_index, has_neighbors

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_nodes": self.num_nodes,
            "undirected": self.undirected,
            "nbrs": [list(x) for x in self._nbrs],
            "times": [list(x) for x in self._times],
            "edge_count": self._edge_count,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.num_nodes = int(state["num_nodes"])
        self.undirected = bool(state["undirected"])
        self._nbrs = [list(x) for x in state["nbrs"]]
        self._times = [list(x) for x in state["times"]]
        self._edge_count = int(state["edge_count"])


def save_isolated_labels(
    df_labels: pd.DataFrame, out_path: Path
) -> Path:
    """Validate and save isolated labels.parquet (strictly separate from training features)."""
    missing = [c for c in REQUIRED_LABEL_COLS if c not in df_labels.columns]
    if missing:
        raise ValueError(f"labels DataFrame missing required columns: {missing}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_labels[REQUIRED_LABEL_COLS].to_parquet(out_path, index=False)
    return out_path


def save_dataset_manifest(manifest: Dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path
