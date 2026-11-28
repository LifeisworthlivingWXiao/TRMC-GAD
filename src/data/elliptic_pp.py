"""Strictly causal loader for Elliptic++ Actors Dataset (post-snapshot wallet risk ranking).

CRITICAL CAUSALITY AUDIT FINDING (verified 2026-11-25, see docs/literature_audit.md & CP-01):
- 54 of the 55 predictive features in native `wallets_features.csv` (lifetime_in_blocks, total_txs,
  last_block_appeared_in, num_timesteps_appeared_in, btc_*, fees_*, etc.) are WHOLE-LIFETIME
  aggregates computed globally across all 49 timesteps (constant fraction = 1.000 across
  multi-timestep wallet appearances) -> SEVERE FUTURE LEAKAGE if used at timestep t < 49!
- Native `AddrAddr_edgelist.csv` carries NO timestamps and leaks future edges across the t=34 split.
- Therefore, by default (`causal_reconstruct_from_tx=True`), this loader:
  1. HARD-BLOCKS the 54 leaked native columns of `wallets_features.csv`.
  2. Reconstructs strictly causal snapshot-end (<= t) wallet features from `txs_features.csv`,
     `AddrTx_edgelist.csv`, and `TxAddr_edgelist.csv` (using ONLY transactions at timestep <= t).
  3. Reconstructs timestamped wallet-wallet edges via `Addr -> Tx(t) -> Addr` strictly at step t.
  4. Uses fixed 34 / 7 / 8 timestep split (steps 1..34 train, 35..41 val, 42..49 test).
  5. Isolates labels (`1=illicit -> y=1`, `2=licit -> y=0`, `3=unknown -> eval_mask=False`)
     into `labels.parquet` (unknown wallets participate in unlabeled training/message passing
     but are excluded from evaluation).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.base_temporal import (
    CausalDatasetBundle,
    TimeBlock,
    assign_atomic_temporal_splits,
    compute_split_hash,
    save_dataset_manifest,
    save_isolated_labels,
)
from src.data.causal_features import TrainOnlyFeatureScaler

ELLIPTIC_PP_REPO_URL = "https://github.com/git-disl/EllipticPlusPlus"
ELLIPTIC_PP_GDRIVE_URL = (
    "https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l?usp=sharing"
)

# Columns verified as whole-lifetime future-leaking aggregates in native wallets_features.csv
KNOWN_LEAKED_NATIVE_COLS = frozenset(
    {
        "lifetime_in_blocks",
        "total_txs",
        "last_block_appeared_in",
        "num_timesteps_appeared_in",
        "num_txs_as_sender",
        "num_txs_as_receiver",
        "first_sent_block",
        "first_received_block",
        "num_addr_transacted_multiple",
    }
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_elliptic_pp_actors_causal(
    data_dir: Path,
    output_dir: Path,
    dataset_name: str = "elliptic_pp_actors",
    split_steps: Tuple[int, int, int] = (34, 7, 8),
    allow_leaked_native_features: bool = False,
    max_edges_per_tx_clique: int = 16,
) -> Tuple[CausalDatasetBundle, Dict[str, Any], TrainOnlyFeatureScaler]:
    """Load Elliptic++ Actors with strict snapshot-end causality.

    Expected files inside `data_dir`:
      - `wallets_classes.csv` (columns: `address`, `class` where 1=illicit, 2=licit, 3=unknown)
      - `txs_features.csv` (columns: `txId`, `Time step`, plus numeric transaction features)
      - `AddrTx_edgelist.csv` (columns: `input_address`, `txId`)
      - `TxAddr_edgelist.csv` (columns: `txId`, `output_address`)
    """
    if allow_leaked_native_features:
        raise ValueError(
            "allow_leaked_native_features=True is blocked by research_contract_mvp.md v1.1 "
            "Section 1.1 & CP-01 (54/55 native wallets_features.csv columns leak future timesteps). "
            "Obtain explicit researcher approval before overriding."
        )

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    classes_path = data_dir / "wallets_classes.csv"
    tx_feat_path = data_dir / "txs_features.csv"
    addr_tx_path = data_dir / "AddrTx_edgelist.csv"
    tx_addr_path = data_dir / "TxAddr_edgelist.csv"

    for p in (classes_path, tx_feat_path, addr_tx_path, tx_addr_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required causal Elliptic++ file missing: {p}. "
                f"See {ELLIPTIC_PP_REPO_URL} / {ELLIPTIC_PP_GDRIVE_URL} and scripts/download_data.py."
            )

    df_cls = pd.read_csv(classes_path)
    df_tx = pd.read_csv(tx_feat_path)
    df_at = pd.read_csv(addr_tx_path)
    df_ta = pd.read_csv(tx_addr_path)

    # Normalize column names safely
    tx_id_col = df_tx.columns[0]
    tx_step_col = "Time step" if "Time step" in df_tx.columns else df_tx.columns[1]
    tx_num_cols = [c for c in df_tx.columns if c not in (tx_id_col, tx_step_col)]
    # Use first up-to-32 local tx numeric features (avoiding unverified global aggregates)
    tx_feat_cols = tx_num_cols[: min(32, len(tx_num_cols))]

    tx_step_map = dict(zip(df_tx[tx_id_col].tolist(), df_tx[tx_step_col].astype(int).tolist()))
    tx_feat_mat = df_tx[tx_feat_cols].fillna(0.0).to_numpy(dtype=np.float32)
    tx_idx_map = {tid: idx for idx, tid in enumerate(df_tx[tx_id_col].tolist())}

    at_addr_col, at_tx_col = df_at.columns[0], df_at.columns[1]
    ta_tx_col, ta_addr_col = df_ta.columns[0], df_ta.columns[1]

    # Collect per-(address, step) transactions strictly by tx timestamp
    # Also build timestamped sender -> receiver edges per step
    step_tx_senders: Dict[int, Dict[Any, List[str]]] = {}
    step_tx_receivers: Dict[int, Dict[Any, List[str]]] = {}
    addr_step_sent: Dict[Tuple[str, int], List[int]] = {}
    addr_step_recv: Dict[Tuple[str, int], List[int]] = {}

    for addr, tid in zip(df_at[at_addr_col].astype(str).tolist(), df_at[at_tx_col].tolist()):
        if tid not in tx_step_map:
            continue
        st = tx_step_map[tid]
        step_tx_senders.setdefault(st, {}).setdefault(tid, []).append(addr)
        addr_step_sent.setdefault((addr, st), []).append(tx_idx_map[tid])

    for tid, addr in zip(df_ta[ta_tx_col].tolist(), df_ta[ta_addr_col].astype(str).tolist()):
        if tid not in tx_step_map:
            continue
        st = tx_step_map[tid]
        step_tx_receivers.setdefault(st, {}).setdefault(tid, []).append(addr)
        addr_step_recv.setdefault((addr, st), []).append(tx_idx_map[tid])

    all_pairs = sorted(set(addr_step_sent.keys()) | set(addr_step_recv.keys()), key=lambda x: (x[1], x[0]))
    if not all_pairs:
        raise ValueError("No valid (address, timestep) records reconstructed from Elliptic++ tx tables.")

    uniq_addrs = sorted({a for a, _ in all_pairs})
    id_to_idx = {a: idx for idx, a in enumerate(uniq_addrs)}
    num_nodes = len(uniq_addrs)

    # Map static wallet class (1=illicit, 2=licit, 3=unknown) for isolated labels.parquet ONLY
    cls_addr_col = df_cls.columns[0]
    cls_val_col = "class" if "class" in df_cls.columns else df_cls.columns[1]
    wallet_class_map = dict(
        zip(df_cls[cls_addr_col].astype(str).tolist(), df_cls[cls_val_col].astype(int).tolist())
    )

    # Reconstruct strictly causal per-snapshot features (only from transactions at step <= t)
    d_tx = len(tx_feat_cols)
    # Features per (addr, t): [sent_count, recv_count, cum_sent_count, cum_recv_count,
    #                          cum_steps_seen, steps_since_first, mean_tx_feat_at_t (d_tx)]
    d_feat = 6 + d_tx
    n_rec = len(all_pairs)
    rec_node_ids = np.zeros(n_rec, dtype=np.int64)
    rec_steps = np.zeros(n_rec, dtype=np.float64)
    rec_event_ids = np.arange(n_rec, dtype=np.int64)
    rec_stable_ids: List[str] = []
    rec_feats = np.zeros((n_rec, d_feat), dtype=np.float32)
    rec_mask = np.ones((n_rec, d_feat), dtype=np.float32)
    rec_has_valid = np.ones(n_rec, dtype=bool)
    rec_y = np.zeros(n_rec, dtype=np.int64)
    rec_eval_mask = np.zeros(n_rec, dtype=bool)

    cum_sent = np.zeros(num_nodes, dtype=np.int64)
    cum_recv = np.zeros(num_nodes, dtype=np.int64)
    cum_steps = np.zeros(num_nodes, dtype=np.int64)
    first_step = np.full(num_nodes, -1, dtype=np.int64)

    for idx, (addr, st) in enumerate(all_pairs):
        u = id_to_idx[addr]
        sent_list = addr_step_sent.get((addr, st), [])
        recv_list = addr_step_recv.get((addr, st), [])
        n_s = len(sent_list)
        n_r = len(recv_list)

        cum_sent[u] += n_s
        cum_recv[u] += n_r
        cum_steps[u] += 1
        if first_step[u] < 0:
            first_step[u] = st

        rec_node_ids[idx] = u
        rec_steps[idx] = float(st)
        rec_stable_ids.append(addr)

        rec_feats[idx, 0] = float(np.log1p(n_s))
        rec_feats[idx, 1] = float(np.log1p(n_r))
        rec_feats[idx, 2] = float(np.log1p(cum_sent[u]))
        rec_feats[idx, 3] = float(np.log1p(cum_recv[u]))
        rec_feats[idx, 4] = float(np.log1p(cum_steps[u]))
        rec_feats[idx, 5] = float(st - first_step[u])
        tx_all = sent_list + recv_list
        if tx_all and d_tx > 0:
            rec_feats[idx, 6:] = np.mean(tx_feat_mat[tx_all], axis=0)

        raw_cls = wallet_class_map.get(addr, 3)
        if raw_cls == 1:
            rec_y[idx] = 1
            rec_eval_mask[idx] = True
        elif raw_cls == 2:
            rec_y[idx] = 0
            rec_eval_mask[idx] = True
        else:
            rec_y[idx] = 0
            rec_eval_mask[idx] = False

    # Fixed 34 / 7 / 8 timestep split
    splits, split_meta = assign_atomic_temporal_splits(
        rec_steps, explicit_step_counts=split_steps
    )
    scaler = TrainOnlyFeatureScaler().fit(rec_feats, rec_mask, splits)
    scaled_feats = scaler.transform(rec_feats, rec_mask)

    # Save isolated labels.parquet
    df_labels = pd.DataFrame(
        {
            "dataset": dataset_name,
            "split": splits,
            "node_id": rec_stable_ids,
            "timestamp": rec_steps,
            "event_id": rec_event_ids,
            "y_true": rec_y,
            "eval_mask": rec_eval_mask,
        }
    )
    labels_path = save_isolated_labels(df_labels, output_dir / f"{dataset_name}_labels.parquet")

    # Build atomic TimeBlocks per snapshot step with causal Addr -> Tx(t) -> Addr edges
    blocks_by_split: Dict[str, List[TimeBlock]] = {"train": [], "val": [], "test": []}
    uniq_steps = np.unique(rec_steps)
    for st_f in uniq_steps.tolist():
        st = int(st_f)
        b_idx = np.where(rec_steps == st_f)[0]
        sp = str(splits[b_idx[0]])

        e_src: List[int] = []
        e_dst: List[int] = []
        txs_in_step = set(step_tx_senders.get(st, {}).keys()) & set(
            step_tx_receivers.get(st, {}).keys()
        )
        for tid in sorted(txs_in_step):
            senders = step_tx_senders[st][tid][:max_edges_per_tx_clique]
            receivers = step_tx_receivers[st][tid][:max_edges_per_tx_clique]
            for s_a in senders:
                if s_a not in id_to_idx:
                    continue
                su = id_to_idx[s_a]
                for r_a in receivers:
                    if r_a not in id_to_idx:
                        continue
                    rv = id_to_idx[r_a]
                    if su != rv:
                        e_src.append(su)
                        e_dst.append(rv)

        tb = TimeBlock(
            timestamp=st_f,
            event_ids=rec_event_ids[b_idx],
            node_ids=rec_node_ids[b_idx],
            stable_ids=[rec_stable_ids[k] for k in b_idx.tolist()],
            features=scaled_feats[b_idx],
            feature_valid_mask=rec_mask[b_idx],
            has_valid_features=rec_has_valid[b_idx],
            split=sp,
            edge_src=np.asarray(e_src, dtype=np.int64),
            edge_dst=np.asarray(e_dst, dtype=np.int64),
            edge_attr=None,
        )
        blocks_by_split[sp].append(tb)

    # Audit valid history (n_hist >= 2) coverage per split without reading labels
    obs_seen = np.zeros(num_nodes, dtype=np.int64)
    n_ge_2_by_split = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}
    for sp in ("train", "val", "test"):
        for blk in blocks_by_split[sp]:
            for u in blk.node_ids.tolist():
                n_ge_2_by_split[sp][1] += 1
                if obs_seen[u] >= 2:
                    n_ge_2_by_split[sp][0] += 1
            for u in set(blk.node_ids.tolist()):
                obs_seen[u] += 1

    split_hash = compute_split_hash(
        rec_event_ids[splits == "train"],
        rec_event_ids[splits == "val"],
        rec_event_ids[splits == "test"],
    )
    manifest: Dict[str, Any] = {
        "dataset": dataset_name,
        "protocol": "post_snapshot",
        "source_url": ELLIPTIC_PP_REPO_URL,
        "download_url": ELLIPTIC_PP_GDRIVE_URL,
        "license": "No LICENSE file in git-disl/EllipticPlusPlus; academic citation required (Elmougy & Liu, KDD 2023).",
        "source_files_sha256": {
            "wallets_classes.csv": _file_sha256(classes_path),
            "txs_features.csv": _file_sha256(tx_feat_path),
            "AddrTx_edgelist.csv": _file_sha256(addr_tx_path),
            "TxAddr_edgelist.csv": _file_sha256(tx_addr_path),
        },
        "num_wallets": int(num_nodes),
        "num_address_time_records": int(n_rec),
        "num_timesteps": int(uniq_steps.size),
        "causal_feature_dim": int(d_feat),
        "feature_causality": (
            "CAUSALLY_RECONSTRUCTED_FROM_TX (<= t): blocked 54 leaked whole-lifetime columns "
            "in native wallets_features.csv and untimestamped AddrAddr_edgelist.csv per CP-01."
        ),
        "label_granularity": "wallet_static_class_repeated_across_timesteps (1=illicit, 2=licit, 3=unknown excluded from eval_mask)",
        "split_metadata": split_meta,
        "split_hash_sha256": split_hash,
        "valid_history_n_ge_2_coverage": {
            sp: round(v[0] / max(1, v[1]), 6) for sp, v in n_ge_2_by_split.items()
        },
        "gate_a_min_history_coverage_threshold": 0.20,
        "labels_parquet": str(labels_path.resolve()),
    }
    save_dataset_manifest(manifest, output_dir / f"{dataset_name}_manifest.json")

    bundle = CausalDatasetBundle(
        dataset_name=dataset_name,
        protocol="post_snapshot",
        num_nodes=num_nodes,
        feature_dim=int(d_feat),
        id_to_idx=id_to_idx,
        idx_to_id=uniq_addrs,
        train_blocks=blocks_by_split["train"],
        val_blocks=blocks_by_split["val"],
        test_blocks=blocks_by_split["test"],
        split_metadata=split_meta,
        labels_path=labels_path,
    )
    return bundle, manifest, scaler
