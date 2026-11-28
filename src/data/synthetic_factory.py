"""Synthetic dynamic graph data factory for unit tests and L1/L2 smoke verification.

Generates controlled fixtures covering all contract edge cases:
- Duplicate timestamps (multiple events & same-user multi-events at identical timestamp)
- Cold-start nodes (n_hist = 0 or 1)
- Zero-degree / isolated nodes
- Zero-anomaly and single-class evaluation blocks
- Unknown labels (eval_mask = False) for Elliptic++-style snapshot fixtures
- Future perturbation copies (modifying/adding future events/features after a cutoff)

NEVER substitutes for real-data validation or SOTA claims.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def generate_synthetic_jodie_csv(
    out_csv: Path,
    seed: int = 42,
    num_users: int = 40,
    num_items: int = 12,
    num_events: int = 320,
    edge_feat_dim: int = 6,
    duplicate_ts_prob: float = 0.25,
    future_perturb_after_ts: float | None = None,
) -> Path:
    """Create a small synthetic JODIE-schema CSV with realistic edge cases."""
    rng = np.random.default_rng(seed)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Reserve 5 cold-start users who appear only once late in the stream
    active_users = np.arange(0, num_users - 5)
    cold_users = np.arange(num_users - 5, num_users)

    users = []
    items = []
    timestamps = []
    labels = []
    feats = []

    t = 0.0
    # Designate 4 anomalous users whose late events have elevated feature shift + state_label=1
    anom_users = set(active_users[:4].tolist())

    for e in range(num_events):
        if e > 0 and rng.random() >= duplicate_ts_prob:
            t += float(rng.integers(1, 5))

        if e >= num_events - len(cold_users):
            u = int(cold_users[e - (num_events - len(cold_users))])
        else:
            u = int(rng.choice(active_users))
        it = int(rng.integers(0, num_items))

        vec = rng.normal(0.0, 1.0, size=edge_feat_dim).astype(np.float32)
        lbl = 0
        if u in anom_users and e > int(0.65 * num_events) and rng.random() < 0.25:
            vec = vec + 3.5
            lbl = 1

        if future_perturb_after_ts is not None and t > future_perturb_after_ts:
            vec = vec * -5.0 + 42.0
            it = (it + 3) % num_items

        users.append(u)
        items.append(it)
        timestamps.append(t)
        labels.append(lbl)
        feats.append(vec)

    if future_perturb_after_ts is not None:
        # Also append brand new future events strictly after cutoff
        for k in range(15):
            users.append(int(active_users[k % len(active_users)]))
            items.append(int(k % num_items))
            timestamps.append(t + 10.0 + k)
            labels.append(0)
            feats.append(np.full(edge_feat_dim, 99.0, dtype=np.float32))

    feat_mat = np.vstack(feats)
    cols = {
        "user_id": users,
        "item_id": items,
        "timestamp": timestamps,
        "state_label": labels,
    }
    for j in range(edge_feat_dim):
        cols[f"f{j}"] = feat_mat[:, j]
    pd.DataFrame(cols).to_csv(out_csv, index=False)
    return out_csv


def generate_synthetic_elliptic_dir(
    out_dir: Path,
    seed: int = 42,
    num_wallets: int = 60,
    num_steps: int = 12,
    tx_feat_dim: int = 6,
    future_perturb_after_step: int | None = None,
) -> Path:
    """Create a small synthetic Elliptic++ Actors directory (wallets_classes, txs_features, AddrTx, TxAddr)."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wallets = [f"w_{i:04d}" for i in range(num_wallets)]
    # 1=illicit (~15%), 2=licit (~55%), 3=unknown (~30%)
    classes = []
    for i in range(num_wallets):
        if i < max(4, int(0.15 * num_wallets)):
            classes.append(1)
        elif i < int(0.70 * num_wallets):
            classes.append(2)
        else:
            classes.append(3)
    pd.DataFrame({"address": wallets, "class": classes}).to_csv(
        out_dir / "wallets_classes.csv", index=False
    )

    tx_rows = []
    at_rows = []
    ta_rows = []
    tx_id = 1000
    for st in range(1, num_steps + 1):
        n_tx = 20
        for _ in range(n_tx):
            tx_id += 1
            s_idx = int(rng.integers(0, num_wallets))
            r_idx = int(rng.integers(0, num_wallets))
            if r_idx == s_idx:
                r_idx = (s_idx + 1) % num_wallets
            vec = rng.normal(0.0, 1.0, size=tx_feat_dim)
            if classes[s_idx] == 1:
                vec = vec + 2.5
            if future_perturb_after_step is not None and st > future_perturb_after_step:
                vec = vec * -4.0 + 30.0
            row = {"txId": tx_id, "Time step": st}
            for j in range(tx_feat_dim):
                row[f"tx_f{j}"] = float(vec[j])
            tx_rows.append(row)
            at_rows.append({"input_address": wallets[s_idx], "txId": tx_id})
            ta_rows.append({"txId": tx_id, "output_address": wallets[r_idx]})

    pd.DataFrame(tx_rows).to_csv(out_dir / "txs_features.csv", index=False)
    pd.DataFrame(at_rows).to_csv(out_dir / "AddrTx_edgelist.csv", index=False)
    pd.DataFrame(ta_rows).to_csv(out_dir / "TxAddr_edgelist.csv", index=False)
    return out_dir
