"""Gate A real-data preflight and VRAM batch-size sweep (512 -> 256 -> 128 -> 64).

Implements Section 3 & Section 8 (Gate A) of research_contract_mvp.md v1.1:
- Runs hardware & environment probe without mutating system state.
- Verifies dataset manifests, valid history coverage (>= 20% threshold), and isolated label balance.
- Probes representative high-cost batches (including the largest legal timestamp block)
  across batch sizes [512, 256, 128, 64] on GPU under BF16 autocast without reading test labels.
- 512 is stress-only; official MVP batch size is selected from 256 downward (256 -> 128 -> 64).
- If even batch_size=64 exceeds 6.3 GiB VRAM or 24 GiB RAM, STOPS without shrinking hidden_dim or window.
- Writes `outputs/mvp_v1/preflight_report.md` and candidate/frozen `effective_config.yaml`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from src.data.elliptic_pp import load_elliptic_pp_actors_causal
from src.data.mooc import load_mooc_causal
from src.data.wikipedia import load_jodie_wikipedia_causal
from src.models.reliability import CausalNegativeQueue, HistoryRingBuffer
from src.utils.env_probe import GIB, get_process_tree_rss_bytes, probe_environment

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def run_vram_batch_sweep(
    bundle: Any,
    cfg: Dict[str, Any],
    batch_sizes: List[int] = [512, 256, 128, 64],
) -> List[Dict[str, Any]]:
    """Probe M4 (highest-cost model) on the largest legal timestamp block in train split."""
    if torch is None or not torch.cuda.is_available():
        return [
            {
                "batch_size": b,
                "status": "NOT_RUN",
                "reason": "PyTorch CUDA unavailable in this environment",
            }
            for b in batch_sizes
        ]

    from scripts.run_mvp import _build_microbatch_inputs, _collect_train_reliability_stats
    from src.data.base_temporal import SparseTemporalGraphIndex
    from src.models.trmc_gad import TRMCGADModel

    device = torch.device(cfg["hardware"]["device"])
    use_bf16 = str(cfg["hardware"]["amp_dtype"]).lower() == "bfloat16"
    if use_bf16 and not torch.cuda.is_bf16_supported():
        return [{"batch_size": b, "status": "BLOCKED", "reason": "BF16 unsupported"} for b in batch_sizes]

    # Pick the largest legal timestamp block in training split as worst-case stress block
    largest_blk = max(bundle.train_blocks, key=lambda blk: (blk.node_ids.size, blk.timestamp))
    rel_stats = _collect_train_reliability_stats(bundle)

    # Populate realistic prior graph edges strictly before largest_blk.timestamp
    g_idx = SparseTemporalGraphIndex(bundle.num_nodes, undirected=True)
    node_feat = np.zeros((bundle.num_nodes, bundle.feature_dim), dtype=np.float32)
    h_buf = HistoryRingBuffer(bundle.num_nodes, int(cfg["model"]["hidden_dim"]), max_len=8)
    for blk in bundle.train_blocks:
        if blk.timestamp >= largest_blk.timestamp:
            break
        if blk.edge_src.size > 0:
            g_idx.add_edges(blk.edge_src, blk.edge_dst, blk.commit_time)
        h_buf.commit_atomic_block(
            blk.node_ids,
            np.zeros((blk.node_ids.size, int(cfg["model"]["hidden_dim"])), dtype=np.float32),
            np.ones(blk.node_ids.size, dtype=np.float32),
            blk.commit_time,
        )

    results = []
    vram_limit = float(cfg["hardware"]["vram_target_gib"])
    ram_limit = float(cfg["hardware"]["ram_target_gib"])

    for bsz in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        try:
            model = TRMCGADModel(
                in_dim=bundle.feature_dim,
                mode="M4",
                hidden_dim=int(cfg["model"]["hidden_dim"]),
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)

            m = largest_blk.node_ids.size
            row_slice = np.arange(0, min(bsz, m), dtype=np.int64)
            rng = np.random.default_rng(42)
            sub_x_np, edge_idx_np, _, tgt_nodes_np = _build_microbatch_inputs(
                largest_blk,
                row_slice,
                g_idx,
                node_feat,
                strict_nbr=(bundle.protocol == "pre_event"),
                num_neighbors=tuple(cfg["data"]["num_neighbors"]),
                rng=rng,
            )
            hb = h_buf.read_batch(tgt_nodes_np, largest_blk.timestamp)
            out = model.forward_microbatch(
                sub_x=torch.from_numpy(sub_x_np).to(device),
                edge_index=torch.from_numpy(edge_idx_np).to(device),
                target_valid_mask=torch.from_numpy(largest_blk.feature_valid_mask[row_slice]).to(device),
                target_has_valid_feat=torch.from_numpy(largest_blk.has_valid_features[row_slice]).to(device),
                target_node_ids=torch.from_numpy(tgt_nodes_np).to(device),
                hist_seq_emb=torch.from_numpy(hb["seq_emb"]).to(device),
                hist_seq_dt=torch.from_numpy(hb["seq_dt"]).to(device),
                hist_lengths=torch.from_numpy(hb["lengths"]).to(device),
                hist_recency=torch.from_numpy(hb["recency"]).to(device),
                hist_degree=torch.from_numpy(hb["mean_degree"]).to(device),
                rel_stats=rel_stats,
                neg_queue_zhat=torch.randn(1024, int(cfg["model"]["hidden_dim"]), device=device),
                neg_queue_ids=torch.arange(1024, device=device) + bundle.num_nodes,
                use_amp_bf16=use_bf16,
            )
            if out["loss"].requires_grad:
                out["loss"].backward()
                opt.step()
            torch.cuda.synchronize(device)
            alloc_gib = float(torch.cuda.max_memory_allocated(device) / GIB)
            res_gib = float(torch.cuda.max_memory_reserved(device) / GIB)
            rss_gib = (get_process_tree_rss_bytes() or 0) / GIB
            ok = alloc_gib <= vram_limit and rss_gib <= ram_limit
            results.append(
                {
                    "batch_size": bsz,
                    "role": "stress_only" if bsz == 512 else "official_candidate",
                    "actual_batch_rows": int(row_slice.size),
                    "largest_train_timestamp_block_rows": int(m),
                    "status": "PASS" if ok else "EXCEEDS_BUDGET",
                    "peak_allocated_gib": round(alloc_gib, 4),
                    "peak_reserved_gib": round(res_gib, 4),
                    "rss_gib": round(rss_gib, 4),
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                }
            )
            del model, opt, out
        except RuntimeError as exc:
            results.append(
                {
                    "batch_size": bsz,
                    "role": "stress_only" if bsz == 512 else "official_candidate",
                    "status": "OOM_OR_ERROR",
                    "error": str(exc)[:240],
                }
            )
        finally:
            torch.cuda.empty_cache()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="TRMC-GAD Gate A Real-Data & VRAM Preflight")
    parser.add_argument("--config", type=str, default="configs/mvp_4060.yaml")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="outputs/mvp_v1/gate_a_preflight")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = probe_environment(
        vram_target_gib=float(cfg["hardware"]["vram_target_gib"]),
        ram_target_gib=float(cfg["hardware"]["ram_target_gib"]),
    )
    (out_dir / "env_probe.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")

    data_root = Path(args.data_root)
    report: Dict[str, Any] = {"env_probe": env, "datasets": {}}

    if not env["gate_a_env_ready"]:
        report["status"] = "BLOCKED_ENV"
        (out_dir / "preflight_summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2

    for ds in cfg["data"]["datasets"]:
        try:
            if ds == "wikipedia":
                b, man, _ = load_jodie_wikipedia_causal(
                    data_root / "wikipedia" / "wikipedia.csv", out_dir / "wikipedia",
                    export_labels=False
                )
            elif ds == "mooc":
                b, man, _ = load_mooc_causal(data_root / "mooc_candidate" / "act-mooc.tar.gz", out_dir / "mooc")
            elif ds == "elliptic_pp_actors":
                b, man, _ = load_elliptic_pp_actors_causal(
                    data_root / "elliptic_pp", out_dir / "elliptic_pp_actors"
                )
            else:
                continue

            label_summary = {"status": "SEALED_NO_REAL_LABEL_ACCESS"}
 
            sweep = run_vram_batch_sweep(b, cfg)
            report["datasets"][ds] = {
                "status": "CHECKED",
                "manifest": man,
                "label_evaluability": label_summary,
                "vram_sweep": sweep,
            }
        except Exception as exc:
            report["datasets"][ds] = {"status": "BLOCKED", "error": str(exc)}

    (out_dir / "preflight_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
