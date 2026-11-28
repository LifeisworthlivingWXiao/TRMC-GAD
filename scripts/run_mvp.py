"""TRMC-GAD Phase-1 MVP serial runner (10-run matrix: 2 datasets x 5 configs M0-M4).

Implements Sections 3, 6, 7, 8, and 9 of research_contract_mvp.md v1.1:
- Strictly serial single-GPU execution; never launches concurrent CUDA training processes.
- Default mode does NOT launch Gate B training. Gate B requires explicit CLI authorization
  (`--gate gate_b_approved --confirm-researcher-approval`).
- Exact same-timestamp atomic updates: all micro-batches within a timestamp block share
  frozen parameters and strictly-earlier history state, accumulate normalized gradients,
  perform a single optimizer.step(), and then atomically commit detached states & queue.
- Full resume / skip-done: only skips a run if `status.json` == COMPLETED, `audit.json`
  passed, and `config_sha256.txt` matches the current frozen config hash.
- Checkpoints (`best.pt`, `last.pt`) persist model, optimizer, RNG, history buffer,
  negative queue, graph index, epoch, and param_version for exact resume.
- NEVER loads or writes `y_true` labels during training or inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.baselines.stat_shortcut import StatHeuristicBaseline
from src.data.base_temporal import CausalDatasetBundle, SparseTemporalGraphIndex, TimeBlock
from src.models.reliability import (
    CausalNegativeQueue,
    ChannelNormStats,
    HistoryRingBuffer,
    ReliabilityScaleStats,
    apply_robust_softplus,
    compute_reliability_numpy,
    fit_reliability_scales,
    fit_train_reliability_reference,
    fit_robust_channel_norm,
    fuse_scores_availability,
)
from src.utils.atomic_state import replace_atomic, write_json
from src.utils.env_probe import get_process_tree_rss_bytes, probe_environment
from src.utils.seed import derive_seed, get_rng_state, set_global_seed, set_rng_state

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

GIB = 1024 ** 3
ALL_MODES = ("M0", "M1", "M2", "M3", "M4")


def canonical_config_sha256(cfg: Dict[str, Any]) -> str:
    payload = yaml.safe_dump(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_commit_or_none() -> Optional[str]:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
            .strip()
        )
    except Exception:
        return None


def _build_microbatch_inputs(
    block: TimeBlock,
    row_slice: np.ndarray,
    graph_idx: SparseTemporalGraphIndex,
    node_latest_feat: np.ndarray,
    strict_nbr: bool,
    num_neighbors: Tuple[int, int],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sparse 2-hop ego-subgraph feature tensor for a micro-batch of target rows."""
    target_nodes = block.node_ids[row_slice]
    subset_nodes, edge_index, has_nbrs = graph_idx.sample_two_hop_subgraph(
        seed_nodes=target_nodes,
        cutoff_time=block.timestamp,
        num_neighbors=num_neighbors,
        strict=strict_nbr,
        rng=rng,
    )
    # Assemble features for subset_nodes: targets use current block features,
    # context neighbors use their latest strictly-causal features
    sub_x = node_latest_feat[subset_nodes].copy()
    global_to_local = {int(g): idx for idx, g in enumerate(subset_nodes.tolist())}
    # Target rows placed in [0..len(row_slice)-1] via explicit target-row expansion
    # Handle duplicate node_ids inside the same timestamp micro-batch cleanly:
    # We map each target row to its own slot [0..B-1] and attach edges pointing to it.
    bsz = len(row_slice)
    extra_nodes = [g for g in subset_nodes.tolist()]
    # Build aligned node feature table: first bsz rows = target rows, followed by subset_nodes
    offset = bsz
    full_x = np.vstack([block.features[row_slice], sub_x]).astype(np.float32)
    if edge_index.shape[1] > 0:
        # Remap subgraph edges into [offset .. offset + len(subset_nodes) - 1]
        shifted_src = edge_index[0] + offset
        shifted_dst = edge_index[1] + offset
        # Also duplicate incoming 1-hop edges to each target row slot [0..bsz-1]
        extra_src: List[int] = []
        extra_dst: List[int] = []
        for r_i, g_u in enumerate(target_nodes.tolist()):
            loc_u = global_to_local[int(g_u)]
            in_mask = edge_index[1] == loc_u
            if np.any(in_mask):
                for s_loc in edge_index[0, in_mask].tolist():
                    extra_src.append(s_loc + offset)
                    extra_dst.append(r_i)
        if extra_src:
            all_src = np.concatenate([shifted_src, np.asarray(extra_src, dtype=np.int64)])
            all_dst = np.concatenate([shifted_dst, np.asarray(extra_dst, dtype=np.int64)])
            full_edge_index = np.vstack([all_src, all_dst])
        else:
            full_edge_index = np.vstack([shifted_src, shifted_dst])
    else:
        full_edge_index = np.zeros((2, 0), dtype=np.int64)
    return full_x, full_edge_index, has_nbrs, target_nodes


def _collect_train_reliability_stats(
    bundle: CausalDatasetBundle,
    min_obs: int = 2,
    eta: float = 0.7,
    *,
    calibrate: bool = False,
    history_window: int = 8,
) -> ReliabilityScaleStats:
    """Fit (k0, tau_d, d0) strictly on training split chronological replay (no labels, no val/test)."""
    strict_nbr = bundle.protocol == "pre_event"
    graph_idx = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)
    obs_count = np.zeros(bundle.num_nodes, dtype=np.int64)
    last_ts = np.full(bundle.num_nodes, np.nan, dtype=np.float64)
    deg_sum = np.zeros(bundle.num_nodes, dtype=np.float64)

    n_list: List[int] = []
    dt_list: List[float] = []
    deg_list: List[float] = []
    pos_diffs: List[float] = []
    prev_t: Optional[float] = None
    calibration = HistoryRingBuffer(bundle.num_nodes, 1, max_len=history_window) if calibrate else None
    observations = []

    for blk in bundle.train_blocks:
        t_cur = float(blk.timestamp)
        if prev_t is not None and t_cur > prev_t:
            pos_diffs.append(t_cur - prev_t)
        prev_t = t_cur

        if not strict_nbr and blk.edge_src.size > 0:
            graph_idx.add_edges(blk.edge_src, blk.edge_dst, t_cur)

        blk_degs = np.zeros(blk.node_ids.size, dtype=np.float64)
        for i, u in enumerate(blk.node_ids.tolist()):
            blk_degs[i] = float(graph_idx.degree(u, t_cur, strict=strict_nbr))
            c = int(obs_count[u])
            n_list.append(c)
            dt_list.append(float(max(0.0, t_cur - last_ts[u])) if c > 0 else np.nan)
            deg_list.append(float(deg_sum[u] / c) if c > 0 else 0.0)

        if calibration is not None:
            snapshot = calibration.read_batch(blk.node_ids, t_cur)
            observations.append(np.stack([snapshot[k] for k in ("lengths", "recency", "mean_degree")]))
            calibration.commit_atomic_block(blk.node_ids, np.zeros((len(blk.node_ids), 1), np.float32),
                                            blk_degs, blk.commit_time)

        if strict_nbr and blk.edge_src.size > 0:
            graph_idx.add_edges(blk.edge_src, blk.edge_dst, blk.commit_time)

        by_node: Dict[int, List[int]] = {}
        for i, u in enumerate(blk.node_ids.tolist()):
            by_node.setdefault(u, []).append(i)
        for u, idxs in by_node.items():
            obs_count[u] = min(8, obs_count[u] + 1)
            last_ts[u] = blk.commit_time
            deg_sum[u] += float(np.mean(blk_degs[idxs]))

    min_res = float(min(pos_diffs)) if pos_diffs else 1.0
    stats = fit_reliability_scales(
        np.asarray(n_list),
        np.asarray(dt_list),
        np.asarray(deg_list),
        min_obs=min_obs,
        eta=eta,
        min_time_resolution=min_res,
    )

    if calibration is not None:
        stats = fit_train_reliability_reference(stats, *np.concatenate(observations, axis=1))
    return stats


def _run_neural_epoch(
    model: Any,
    bundle: CausalDatasetBundle,
    split: str,
    rel_stats: ReliabilityScaleStats,
    cfg: Dict[str, Any],
    device: Any,
    optimizer: Optional[Any],
    seed: int,
    epoch_idx: int,
    param_version: int,
    history_buf: Optional[HistoryRingBuffer] = None,
    neg_queue: Optional[CausalNegativeQueue] = None,
    graph_idx: Optional[SparseTemporalGraphIndex] = None,
    node_latest_feat: Optional[np.ndarray] = None,
    score_repeats: int = 1,
    collect_raw_scores: bool = False,
    progress_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, float], Optional[pd.DataFrame], int]:
    """Run one chronological pass over `split` with strict same-timestamp atomic updates.

    During evaluation (`optimizer is None`), `score_repeats > 1` averages raw branch scores
    across independent deterministic sampling seeds while reading the EXACT same legal
    history state and committing state strictly ONCE per timestamp block.
    """
    assert torch is not None
    is_train = optimizer is not None
    model.train(is_train)

    bsz = int(cfg["data"]["batch_size"])
    num_nbrs = tuple(int(x) for x in cfg["data"]["num_neighbors"])
    use_bf16 = str(cfg["hardware"]["amp_dtype"]).lower() == "bfloat16" and device.type == "cuda"
    strict_nbr = bundle.protocol == "pre_event"
    hidden_dim = int(cfg["model"]["hidden_dim"])
    max_hist = int(cfg["model"]["history_windows"][-1])
    q_size = int(cfg["model"]["negative_queue_size"])

    if history_buf is None:
        history_buf = HistoryRingBuffer(bundle.num_nodes, hidden_dim, max_len=max_hist)
    if neg_queue is None:
        neg_queue = CausalNegativeQueue(max_size=q_size, embed_dim=hidden_dim)
    if graph_idx is None:
        graph_idx = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)
    if node_latest_feat is None:
        node_latest_feat = np.zeros((bundle.num_nodes, bundle.feature_dim), dtype=np.float32)

    if is_train:
        # Mandatory per Section 1.4: reset history & queue at every training epoch start
        history_buf.reset()
        neg_queue.reset()
        graph_idx.reset()
        node_latest_feat.fill(0.0)

    loss_sum = 0.0
    loss_s_sum = 0.0
    loss_a_sum = 0.0
    loss_t_sum = 0.0
    n_blocks = 0
    rows_out: List[Dict[str, Any]] = []

    blocks = bundle.iter_blocks(split)
    phase_started = time.perf_counter()
    for b_idx, block in enumerate(blocks):
        t_cur = float(block.timestamp)
        if not strict_nbr and block.edge_src.size > 0:
            graph_idx.add_edges(block.edge_src, block.edge_dst, t_cur)

        m = block.node_ids.size
        if m == 0:
            continue
        if block.event_timestamps is not None and m > bsz:
            raise ValueError("Packed block would require more than one GPU forward")


        # Read strictly-earlier history & negative queue ONCE for the entire atomic timestamp block
        hist_batch = history_buf.read_batch(block.node_ids, current_timestamp=t_cur)
        q_embs_np, q_ids_np = neg_queue.get_negatives(current_timestamp=t_cur)
        q_embs_t = (
            torch.from_numpy(q_embs_np).to(device=device, dtype=torch.float32)
            if q_embs_np.size > 0
            else None
        )
        q_ids_t = (
            torch.from_numpy(q_ids_np).to(device=device, dtype=torch.long)
            if q_ids_np.size > 0
            else None
        )

        # Deterministic micro-batch slices across the atomic timestamp block
        slices = [np.arange(start, min(start + bsz, m), dtype=np.int64) for start in range(0, m, bsz)]
        n_repeats = 1 if is_train else max(1, int(score_repeats))

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        block_z_sum = np.zeros((m, hidden_dim), dtype=np.float32)
        block_zhat_sum = np.zeros((m, hidden_dim), dtype=np.float32)
        block_sS_sum = np.zeros(m, dtype=np.float64)
        block_sA_sum = np.zeros(m, dtype=np.float64)
        block_sT_sum = np.zeros(m, dtype=np.float64)
        block_aS = np.zeros(m, dtype=np.float32)
        block_aA = np.zeros(m, dtype=np.float32)
        block_aT = np.zeros(m, dtype=np.float32)
        block_r = np.zeros(m, dtype=np.float32)
        block_degs = np.array(
            [float(graph_idx.degree(int(u), t_cur, strict=strict_nbr)) for u in block.node_ids.tolist()],
            dtype=np.float32,
        )

        block_loss_val = 0.0
        block_ls_val = 0.0
        block_la_val = 0.0
        block_lt_val = 0.0

        for rep in range(n_repeats):
            for s_i, row_slice in enumerate(slices):
                # Seed derived from (seed, split, epoch, timestamp, repeat) -> permutation/micro-batch invariant
                rng_seed = derive_seed(seed, split, epoch_idx, f"{t_cur:.6f}", rep)
                np_rng = np.random.default_rng(rng_seed)
                t_gen = torch.Generator(device="cpu").manual_seed(int(rng_seed))

                if getattr(model, "use_graph", True):
                    sub_x_np, edge_idx_np, _, tgt_nodes_np = _build_microbatch_inputs(
                        block=block,
                        row_slice=row_slice,
                        graph_idx=graph_idx,
                        node_latest_feat=node_latest_feat,
                        strict_nbr=strict_nbr,
                        num_neighbors=(num_nbrs[0], num_nbrs[1]),
                        rng=np_rng,
                    )

                else:
                    sub_x_np = block.features[row_slice]
                    edge_idx_np = np.empty((2, 0), dtype=np.int64)
                    tgt_nodes_np = block.node_ids[row_slice]

                sub_x = torch.from_numpy(sub_x_np).to(device=device, dtype=torch.float32)
                edge_index = torch.from_numpy(edge_idx_np).to(device=device, dtype=torch.long)
                tgt_mask = torch.from_numpy(block.feature_valid_mask[row_slice]).to(device=device)
                tgt_has_feat = torch.from_numpy(block.has_valid_features[row_slice]).to(device=device)
                tgt_ids = torch.from_numpy(tgt_nodes_np).to(device=device, dtype=torch.long)

                h_seq_emb = torch.from_numpy(hist_batch["seq_emb"][row_slice]).to(device=device)
                h_seq_dt = torch.from_numpy(hist_batch["seq_dt"][row_slice]).to(device=device)
                h_lens = torch.from_numpy(hist_batch["lengths"][row_slice]).to(device=device)
                h_rec = torch.from_numpy(hist_batch["recency"][row_slice]).to(device=device)
                h_deg = torch.from_numpy(hist_batch["mean_degree"][row_slice]).to(device=device)

                with torch.set_grad_enabled(is_train):
                    out = model.forward_microbatch(
                        sub_x=sub_x,
                        edge_index=edge_index,
                        target_valid_mask=tgt_mask,
                        target_has_valid_feat=tgt_has_feat,
                        target_node_ids=tgt_ids,
                        hist_seq_emb=h_seq_emb,
                        hist_seq_dt=h_seq_dt,
                        hist_lengths=h_lens,
                        hist_recency=h_rec,
                        hist_degree=h_deg,
                        rel_stats=rel_stats,
                        neg_queue_zhat=q_embs_t,
                        neg_queue_ids=q_ids_t,
                        mask_generator=t_gen,
                        use_amp_bf16=use_bf16,
                    )
                    weight_frac = float(len(row_slice)) / float(m)
                    if is_train:
                        scaled_loss = out["loss"] * weight_frac
                        if scaled_loss.requires_grad:
                            scaled_loss.backward()

                block_loss_val += float(out["loss"].detach().item()) * weight_frac / n_repeats
                block_ls_val += float(out["loss_S"].item()) * weight_frac / n_repeats
                block_la_val += float(out["loss_A"].item()) * weight_frac / n_repeats
                block_lt_val += float(out["loss_T"].item()) * weight_frac / n_repeats

                block_z_sum[row_slice] += out["z_det"].cpu().numpy() / n_repeats
                block_zhat_sum[row_slice] += out["z_hat_det"].cpu().numpy() / n_repeats
                block_sS_sum[row_slice] += out["raw_sS"].cpu().numpy() / n_repeats
                block_sA_sum[row_slice] += out["raw_sA"].cpu().numpy() / n_repeats
                block_sT_sum[row_slice] += out["raw_sT"].cpu().numpy() / n_repeats
                if rep == 0:
                    block_aS[row_slice] = out["aS"].cpu().numpy()
                    block_aA[row_slice] = out["aA"].cpu().numpy()
                    block_aT[row_slice] = out["aT"].cpu().numpy()
                    block_r[row_slice] = out["r_it"].cpu().numpy()

        if not np.isfinite(block_loss_val):
            raise RuntimeError(f"Non-finite block loss in {split} at {t_cur}")
        if progress_hook is not None and (b_idx == 0 or (b_idx + 1) % 256 == 0 or b_idx + 1 == len(blocks)):
            peak = torch.cuda.max_memory_allocated(device) / GIB if device.type == "cuda" else 0.0
            if peak > float(cfg["hardware"]["vram_target_gib"]):
                raise RuntimeError(f"Peak allocated VRAM exceeded budget in {split}: {peak:.4f} GiB")
            progress_hook({
                "part": "training" if is_train else "frozen_scores" if collect_raw_scores else "validation_replay",
                "split": split, "epoch": epoch_idx if not collect_raw_scores else None,
                "blocks_done": b_idx + 1, "blocks_total": len(blocks), "score_repeats": n_repeats,
                "part_seconds": time.perf_counter() - phase_started, "peak_allocated_gib": peak,
            })

        # Single atomic optimizer step after ALL micro-batches in this timestamp block finish
        if is_train:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            param_version += 1

        # Record raw scores BEFORE committing atomic state
        if collect_raw_scores:
            for i in range(m):
                rows_out.append(
                    {
                        "dataset": bundle.dataset_name,
                        "split": split,
                        "node_id": block.stable_ids[i],
                        "timestamp": block.event_time(i),
                        "event_id": int(block.event_ids[i]),
                        "score_time": t_cur,
                        "raw_sS": float(block_sS_sum[i]),
                        "raw_sA": float(block_sA_sum[i]),
                        "raw_sT": float(block_sT_sum[i]),
                        "aS": float(block_aS[i]),
                        "aA": float(block_aA[i]),
                        "aT": float(block_aT[i]),
                        "r_it": float(block_r[i]),
                        "n_hist": int(hist_batch["lengths"][i]),
                        "recency": float(hist_batch["recency"][i])
                        if np.isfinite(hist_batch["recency"][i])
                        else np.nan,
                        "hist_degree": float(hist_batch["mean_degree"][i]),
                    }
                )

        # Pass 2: Atomic state commit ONCE per timestamp block (never repeated across score_repeats)
        if strict_nbr and block.edge_src.size > 0:
            graph_idx.add_edges(block.edge_src, block.edge_dst, block.commit_time)
        # Update node_latest_feat deterministically by mean per node
        by_node: Dict[int, List[int]] = {}
        for i, u in enumerate(block.node_ids.tolist()):
            by_node.setdefault(u, []).append(i)
        for u, idxs in by_node.items():
            valid_r = [k for k in idxs if bool(block.has_valid_features[k])]
            if valid_r:
                node_latest_feat[u] = np.mean(block.features[valid_r], axis=0)

        history_buf.commit_atomic_block(
            node_ids=block.node_ids,
            embeddings=block_z_sum,
            degrees=block_degs,
            timestamp=block.commit_time,
            param_version=param_version,
        )
        valid_t_mask = block_aT > 0.5
        if np.any(valid_t_mask):
            neg_queue.enqueue_atomic_block(
                node_ids=block.node_ids[valid_t_mask],
                embeddings=block_zhat_sum[valid_t_mask],
                timestamp=block.commit_time,
            )

        loss_sum += block_loss_val
        loss_s_sum += block_ls_val
        loss_a_sum += block_la_val
        loss_t_sum += block_lt_val
        n_blocks += 1

    denom = max(1, n_blocks)
    summary = {
        "loss": loss_sum / denom,
        "loss_S": loss_s_sum / denom,
        "loss_A": loss_a_sum / denom,
        "loss_T": loss_t_sum / denom,
    }
    df_raw = pd.DataFrame(rows_out) if collect_raw_scores else None
    return summary, df_raw, param_version


def _save_checkpoint(payload, path: Path) -> None:
    """Publish a complete checkpoint before replacing the previous one."""
    temp = path.with_suffix(".pt.part")
    torch.save(payload, temp)
    replace_atomic(temp, path)


def run_single_experiment(
    bundle: CausalDatasetBundle,
    mode: str,
    cfg: Dict[str, Any],
    run_dir: Path,
    force_cpu: bool = False,
    progress_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute one run (M0..M4) on one dataset with full resume/skip-done and artifact export."""
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    set_global_seed(seed)

    cfg_sha = canonical_config_sha256(cfg)
    status_path = run_dir / "status.json"
    audit_path = run_dir / "audit.json"
    sha_path = run_dir / "config_sha256.txt"

    # Skip-done rule (Section 7): only skip if completed, audit passed, and exact config hash matches
    if status_path.exists() and audit_path.exists() and sha_path.exists():
        prev_sha = sha_path.read_text(encoding="utf-8").strip()
        prev_status = json.loads(status_path.read_text(encoding="utf-8"))
        prev_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if (
            prev_sha == cfg_sha
            and prev_status.get("state") == "COMPLETED"
            and prev_audit.get("passed") is True
        ):
            print(f"[skip-done] {run_dir.name} already COMPLETED & audited with matching hash.")
            return prev_status

    (run_dir / "effective_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    sha_path.write_text(cfg_sha + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    run_id = f"{bundle.dataset_name}_{mode}_seed{seed}"

    # ------------------------------------------------------------------
    # M0: Stat-Heuristic (pure NumPy, no PyTorch checkpoint)
    # ------------------------------------------------------------------
    if mode == "M0":
        baseline = StatHeuristicBaseline(ema_alpha=0.3)
        df_scores, norm_dict = baseline.fit_and_score(bundle, run_id=run_id, seed=seed)
        df_scores.to_parquet(run_dir / "scores.parquet", index=False)
        (run_dir / "norm_stats.json").write_text(
            json.dumps(norm_dict, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / "reliability_stats.json").write_text(
            json.dumps({"note": "NA for M0 Stat-Heuristic"}, indent=2) + "\n", encoding="utf-8"
        )
        elapsed = time.perf_counter() - t0
        rss_gib = (get_process_tree_rss_bytes() or 0) / GIB
        resource = {
            "device": "cpu",
            "peak_vram_allocated_gib": 0.0,
            "peak_vram_reserved_gib": 0.0,
            "process_tree_rss_gib": round(rss_gib, 4),
            "elapsed_sec": round(elapsed, 3),
        }
        (run_dir / "resource.json").write_text(json.dumps(resource, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "run_id": run_id,
            "dataset": bundle.dataset_name,
            "mode": mode,
            "seed": seed,
            "config_sha256": cfg_sha,
            "git_commit": _git_commit_or_none(),
            "checkpoint": "NA (non-trainable baseline)",
            "elapsed_sec": round(elapsed, 3),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        status = {"state": "COMPLETED", "run_id": run_id, "mode": mode, "elapsed_sec": round(elapsed, 3)}
        write_json(status_path, status, advisory=True)
        return status

    # ------------------------------------------------------------------
    # M1..M4: Neural Models (PyTorch)
    # ------------------------------------------------------------------
    if torch is None:
        status = {
            "state": "BLOCKED",
            "reason": "PyTorch is not installed in this environment.",
            "run_id": run_id,
            "mode": mode,
        }
        write_json(status_path, status, advisory=True)
        raise RuntimeError(status["reason"])

    from src.models.trmc_gad import TRMCGADModel

    req_device = "cpu" if force_cpu else str(cfg["hardware"]["device"])
    if req_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Config requests {req_device}, but CUDA is unavailable. "
            "Pass --force-cpu only for synthetic CPU smoke tests; never silently alter frozen GPU config."
        )
    device = torch.device(req_device)
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
        if str(cfg["hardware"]["amp_dtype"]).lower() == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requested by frozen config but unsupported on GPU; aborting without silent downgrade.")

    # Fit training-only reliability scale constants
    rel_stats = _collect_train_reliability_stats(
        bundle,
        min_obs=int(cfg["model"]["history_min_obs"]),
        eta=float(cfg["model"]["reliability_eta"]),
        calibrate=mode == "M4" and bool(cfg["model"].get("reliability_q75", False)),
        history_window=int(cfg["model"]["history_windows"][-1]),
    )
    (run_dir / "reliability_stats.json").write_text(
        json.dumps(rel_stats.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    mcfg = cfg["model"]
    tcfg = cfg["train"]
    model = TRMCGADModel(
        in_dim=bundle.feature_dim,
        mode=mode,
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        gru_layers=int(mcfg["gru_layers"]),
        short_window=int(mcfg["history_windows"][0]),
        med_window=int(mcfg["history_windows"][1]),
        alpha_short=float(mcfg["history_alpha_short"]),
        temperature=float(mcfg["temperature"]),
        loss_weights=tuple(float(x) for x in mcfg["loss_weights"]),
        phase2_structure_refine=bool(mcfg.get("phase2_structure_refine", False)),
        phase2_drift=bool(mcfg.get("phase2_drift", False)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )

    start_epoch = 0
    best_val_loss = float("inf")
    patience_ctr = 0
    param_version = 0
    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"
    train_log_path = run_dir / "train.jsonl"
    train_records = []

    # Resume from last.pt if present and matching config hash
    if last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if ckpt.get("config_sha256") == cfg_sha:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            set_rng_state(ckpt["rng_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_loss = float(ckpt["best_val_loss"])
            patience_ctr = int(ckpt["patience_ctr"])
            param_version = int(ckpt["param_version"])
            train_records = ckpt.get("train_records")
            if train_records is None:
                train_records = [
                    record for line in train_log_path.read_text(encoding="utf-8").splitlines()
                    if (record := json.loads(line))["epoch"] < start_epoch
                ] if train_log_path.exists() else []
            print(f"[resume] Resuming {run_id} from epoch {start_epoch} (best_val={best_val_loss:.6f})")

    max_epochs = int(tcfg["max_epochs"])
    patience = int(tcfg["early_stop_patience"])

    for epoch in range(start_epoch, max_epochs):
        if patience_ctr >= patience:
            break
        ep_t0 = time.perf_counter()
        tr_metrics, _, param_version = _run_neural_epoch(
            model=model,
            bundle=bundle,
            split="train",
            rel_stats=rel_stats,
            cfg=cfg,
            device=device,
            optimizer=optimizer,
            seed=seed,
            epoch_idx=epoch,
            param_version=param_version,
            score_repeats=1,
            collect_raw_scores=False,
            progress_hook=progress_hook,
        )
        # Unlabeled validation loss (strictly forward-only after causal train->val replay)
        eval_hist = HistoryRingBuffer(bundle.num_nodes, int(mcfg["hidden_dim"]), max_len=int(mcfg["history_windows"][-1]))
        eval_q = CausalNegativeQueue(max_size=int(mcfg["negative_queue_size"]), embed_dim=int(mcfg["hidden_dim"]))
        eval_g = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)
        eval_feat = np.zeros((bundle.num_nodes, bundle.feature_dim), dtype=np.float32)

        _run_neural_epoch(
            model=model,
            bundle=bundle,
            split="train",
            rel_stats=rel_stats,
            cfg=cfg,
            device=device,
            optimizer=None,
            seed=seed,
            epoch_idx=epoch,
            param_version=param_version,
            history_buf=eval_hist,
            neg_queue=eval_q,
            graph_idx=eval_g,
            node_latest_feat=eval_feat,
            score_repeats=1,
            collect_raw_scores=False,
            progress_hook=progress_hook,
        )
        val_metrics, _, _ = _run_neural_epoch(
            model=model,
            bundle=bundle,
            split="val",
            rel_stats=rel_stats,
            cfg=cfg,
            device=device,
            optimizer=None,
            seed=seed,
            epoch_idx=epoch,
            param_version=param_version,
            history_buf=eval_hist,
            neg_queue=eval_q,
            graph_idx=eval_g,
            node_latest_feat=eval_feat,
            score_repeats=1,
            collect_raw_scores=False,
            progress_hook=progress_hook,
        )
        val_loss = float(val_metrics["loss"])
        if not np.isfinite(val_loss) or not np.isfinite(tr_metrics["loss"]):
            raise RuntimeError(f"Non-finite loss detected at epoch {epoch}: train={tr_metrics}, val={val_metrics}")

        rec = {
            "epoch": epoch,
            "train_loss": tr_metrics["loss"],
            "train_loss_S": tr_metrics["loss_S"],
            "train_loss_A": tr_metrics["loss_A"],
            "train_loss_T": tr_metrics["loss_T"],
            "val_loss": val_loss,
            "epoch_sec": round(time.perf_counter() - ep_t0, 3),
        }
        train_records.append(rec)
        improved = val_loss < best_val_loss - 1e-8
        if improved:
            best_val_loss = val_loss
            patience_ctr = 0
        else:
            patience_ctr += 1

        ckpt_payload = {
            "config_sha256": cfg_sha,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": get_rng_state(),
            "best_val_loss": best_val_loss,
            "patience_ctr": patience_ctr,
            "param_version": param_version,
            "train_records": train_records,
        }
        if improved:
            _save_checkpoint(ckpt_payload, best_ckpt)
        _save_checkpoint(ckpt_payload, last_ckpt)
        train_log_temp = train_log_path.with_suffix(".jsonl.part")
        train_log_temp.write_text("".join(json.dumps(row) + "\n" for row in train_records), encoding="utf-8")
        replace_atomic(train_log_temp, train_log_path, advisory=True)
        print(f"{run_id}: epoch {epoch + 1}/{max_epochs}, {rec['epoch_sec']:.1f}s, unlabeled validation loss {val_loss:.6f}", flush=True)

    # Load best checkpoint and run frozen chronological replay train -> val -> test
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])
        best_pv = int(best_state["param_version"])
    else:
        best_pv = param_version

    rep_hist = HistoryRingBuffer(bundle.num_nodes, int(mcfg["hidden_dim"]), max_len=int(mcfg["history_windows"][-1]))
    rep_q = CausalNegativeQueue(max_size=int(mcfg["negative_queue_size"]), embed_dim=int(mcfg["hidden_dim"]))
    rep_g = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)
    rep_feat = np.zeros((bundle.num_nodes, bundle.feature_dim), dtype=np.float32)

    val_rep = int(tcfg["val_score_repeats"])
    test_rep = int(tcfg["test_score_repeats"])

    _, df_tr, _ = _run_neural_epoch(
        model, bundle, "train", rel_stats, cfg, device, None, seed, 999, best_pv,
        rep_hist, rep_q, rep_g, rep_feat, score_repeats=1, collect_raw_scores=True, progress_hook=progress_hook
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_start = time.perf_counter()
    _, df_va, _ = _run_neural_epoch(
        model, bundle, "val", rel_stats, cfg, device, None, seed, 999, best_pv,
        rep_hist, rep_q, rep_g, rep_feat, score_repeats=val_rep, collect_raw_scores=True, progress_hook=progress_hook
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    validation_replay_seconds = time.perf_counter() - inference_start
    assert df_tr is not None and df_va is not None
    df_tr["score_repeats"] = 1
    df_va["score_repeats"] = val_rep
    frames = [df_tr, df_va]
    if cfg.get("validation_only", False):
        if bundle.test_blocks:
            raise ValueError("Validation-only replay received test blocks")
    else:
        _, df_te, _ = _run_neural_epoch(
            model, bundle, "test", rel_stats, cfg, device, None, seed, 999, best_pv,
            rep_hist, rep_q, rep_g, rep_feat, score_repeats=test_rep, collect_raw_scores=True,
            progress_hook=progress_hook,
        )
        assert df_te is not None
        df_te["score_repeats"] = test_rep
        frames.append(df_te)
    df_all = pd.concat(frames, ignore_index=True)

    # Fit tail-preserving Robust-Z + Softplus strictly on training replay
    tr_mask = (df_all["split"] == "train").to_numpy()
    norm_stats: Dict[str, ChannelNormStats] = {}
    for ch in ("S", "A", "T"):
        st = fit_robust_channel_norm(
            df_all.loc[tr_mask, f"raw_s{ch}"].to_numpy(),
            df_all.loc[tr_mask, f"a{ch}"].to_numpy() > 0.5,
            channel=ch,
        )
        norm_stats[ch] = st
        df_all[f"q{ch}"] = apply_robust_softplus(
            df_all[f"raw_s{ch}"].to_numpy(),
            df_all[f"a{ch}"].to_numpy() > 0.5,
            st,
        )

    final_score, scorable = fuse_scores_availability(
        qS=df_all["qS"].to_numpy(),
        qA=df_all["qA"].to_numpy(),
        qT=df_all["qT"].to_numpy(),
        aS=df_all["aS"].to_numpy(),
        aA=df_all["aA"].to_numpy(),
        aT=df_all["aT"].to_numpy(),
        r_it=df_all["r_it"].to_numpy(),
        beta=float(mcfg["fusion_beta"]),
        gamma=float(mcfg["fusion_gamma"]),
        use_reliability=mode == "M4" and not mcfg.get("decoupled_inference", False),
    )
    df_all["run_id"] = run_id
    df_all["seed"] = seed
    df_all["final_score"] = final_score
    df_all["scorable"] = scorable
    df_all["eval_mask"] = True

    # M4 diagnostic: also save no-reliability fusion score from exact same checkpoint
    if mode == "M4":
        diag_score, _ = fuse_scores_availability(
            qS=df_all["qS"].to_numpy(),
            qA=df_all["qA"].to_numpy(),
            qT=df_all["qT"].to_numpy(),
            aS=df_all["aS"].to_numpy(),
            aA=df_all["aA"].to_numpy(),
            aT=df_all["aT"].to_numpy(),
            r_it=df_all["r_it"].to_numpy(),
            beta=float(mcfg["fusion_beta"]),
            gamma=float(mcfg["fusion_gamma"]),
            use_reliability=False,
        )
        df_all["diag_no_rel_score"] = diag_score

    ordered_cols = [
        "dataset", "split", "run_id", "seed", "node_id", "timestamp", "event_id", "score_time",
        "raw_sS", "raw_sA", "raw_sT", "qS", "qA", "qT", "aS", "aA", "aT", "r_it",
        "n_hist", "recency", "hist_degree", "final_score", "scorable", "score_repeats", "eval_mask",
    ]
    if "diag_no_rel_score" in df_all.columns:
        ordered_cols.append("diag_no_rel_score")
    df_all[ordered_cols].to_parquet(run_dir / "scores.parquet", index=False)
    (run_dir / "norm_stats.json").write_text(
        json.dumps({k: v.to_dict() for k, v in norm_stats.items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    peak_alloc = float(torch.cuda.max_memory_allocated(device) / GIB) if device.type == "cuda" else 0.0
    peak_res = float(torch.cuda.max_memory_reserved(device) / GIB) if device.type == "cuda" else 0.0
    rss_gib = (get_process_tree_rss_bytes() or 0) / GIB
    resource = {
        "epoch_seconds": float(np.mean([r["epoch_sec"] for r in train_records])) if train_records else None,
        "validation_replay_seconds": validation_replay_seconds,
        "inference_events_per_second": len(df_va) / validation_replay_seconds,
        "device": str(device),
        "amp_dtype": str(cfg["hardware"]["amp_dtype"]) if device.type == "cuda" else "float32_cpu",
        "peak_vram_allocated_gib": round(peak_alloc, 4),
        "peak_vram_reserved_gib": round(peak_res, 4),
        "process_tree_rss_gib": round(rss_gib, 4),
        "elapsed_sec": round(elapsed, 3),
    }
    (run_dir / "resource.json").write_text(json.dumps(resource, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "dataset": bundle.dataset_name,
        "mode": mode,
        "seed": seed,
        "config_sha256": cfg_sha,
        "git_commit": _git_commit_or_none(),
        "best_val_loss": best_val_loss,
        "elapsed_sec": round(elapsed, 3),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    status = {"state": "COMPLETED", "run_id": run_id, "mode": mode, "elapsed_sec": round(elapsed, 3)}
    write_json(status_path, status, advisory=True)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="TRMC-GAD Phase-1 MVP Serial Runner")
    parser.add_argument("--config", type=str, default="configs/mvp_4060.yaml")
    parser.add_argument(
        "--gate",
        choices=["synthetic_smoke", "gate_b_approved"],
        default="synthetic_smoke",
        help="Default is synthetic_smoke. Gate B requires explicit --confirm-researcher-approval.",
    )
    parser.add_argument(
        "--confirm-researcher-approval",
        action="store_true",
        help="Required explicit flag confirming Gate A passed and researcher approved Gate B.",
    )
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out-root", type=str, default="outputs/mvp_v1")
    parser.add_argument("--modes", nargs="+", default=list(ALL_MODES), choices=list(ALL_MODES))
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.gate == "gate_b_approved":
        print("[BLOCKED] This Gate A entrypoint does not authorize Gate B.", file=sys.stderr)
        return 2

    datasets = args.datasets or list(cfg["data"]["datasets"])

    if args.gate == "synthetic_smoke":
        from src.data.elliptic_pp import load_elliptic_pp_actors_causal
        from src.data.synthetic_factory import generate_synthetic_elliptic_dir, generate_synthetic_jodie_csv
        from src.data.wikipedia import load_jodie_wikipedia_causal
        # Lightweight smoke config on synthetic fixtures
        cfg["train"]["max_epochs"] = min(2, int(cfg["train"]["max_epochs"]))
        cfg["train"]["val_score_repeats"] = 2
        cfg["train"]["test_score_repeats"] = 2
        synth_dir = out_root / "_synthetic_data"
        bundles: Dict[str, CausalDatasetBundle] = {}
        if "wikipedia" in datasets:
            csv_p = generate_synthetic_jodie_csv(synth_dir / "wikipedia_synth.csv", seed=int(cfg["seed"]))
            b, _, _ = load_jodie_wikipedia_causal(csv_p, synth_dir / "wikipedia_out", dataset_name="wikipedia_synth")
            bundles["wikipedia"] = b
        if "mooc" in datasets:
            from src.data.mooc import load_mooc_causal, write_synthetic_mooc
            csv_p = generate_synthetic_jodie_csv(synth_dir / "mooc_events.csv", seed=int(cfg["seed"]))
            archive = write_synthetic_mooc(csv_p, synth_dir / "mooc_synth.tar.gz")
            b, _, _ = load_mooc_causal(archive, synth_dir / "mooc_out", dataset_name="mooc_synth", export_labels=True)
            bundles["mooc"] = b
        if "elliptic_pp_actors" in datasets:
            ed = generate_synthetic_elliptic_dir(synth_dir / "elliptic_synth", seed=int(cfg["seed"]))
            b, _, _ = load_elliptic_pp_actors_causal(ed, synth_dir / "elliptic_out", dataset_name="elliptic_synth")
            bundles["elliptic_pp_actors"] = b
    results = []
    for ds_name, bundle in bundles.items():
        for mode in args.modes:
            run_dir = out_root / f"{ds_name}_{mode}_seed{cfg['seed']}"
            print(f"[run_mvp] Starting {ds_name} | {mode} -> {run_dir}")
            st = run_single_experiment(bundle, mode, cfg, run_dir, force_cpu=args.force_cpu)
            results.append(st)

    print(json.dumps({"completed_runs": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

def run_edge_validation(events, queries, train_count, device, mode="M4", trace=None, *, seed=42, epochs=1, checkpoint=None, **protocol):
    """Validation-only edge entry point; source-node runs keep their original dispatcher."""
    from src.models.edge_smoke import run_edge_smoke
    return run_edge_smoke(events, queries, train_count, device, mode, trace, seed=seed, epochs=epochs, checkpoint=checkpoint, **protocol)
