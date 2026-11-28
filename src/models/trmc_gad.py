"""TRMC-GAD unified Phase-1 MVP model (supports M1, M2, M3, M4; Phase-2 explicitly disabled).

Implements Sections 1.2, 1.3, 1.4, 1.6, and 6 of research_contract_mvp.md v1.1:
- M1 (Feature-only): Graph-free MLP encoder + MaskedAttributeDecoder (q_A only)
- M2 (Static-CL): 2-layer GraphSAGE + spatial InfoNCE + MaskedAttributeDecoder (q_S + q_A)
- M3 (Temporal-CL): M2 + SharedDualWindowGRU + temporal InfoNCE with uniform valid weights
- M4 (Temporal-CL+Reliability): M3 + training-median history reliability weights & fusion
- Phase-2 flags (`phase2_structure_refine`, `phase2_drift`) raise NotImplementedError if enabled,
  guaranteeing zero premature Phase-2 execution or fake placeholder scores.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models.encoders import (
    FeatureOnlyMLPEncoder,
    MaskedAttributeDecoder,
    SharedDualWindowGRU,
    SparseGraphSAGEEncoder,
)
from src.models.losses import (
    masked_attribute_loss_and_score,
    spatial_contrastive_loss_and_score,
    temporal_contrastive_loss_and_score,
)
from src.models.reliability import ReliabilityScaleStats, compute_reliability_torch

VALID_NEURAL_MODES = ("M1", "M2", "M3", "M4")


def make_deterministic_attribute_mask(
    feature_valid_mask: torch.Tensor,
    mask_ratio: float = 0.30,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample a binary attribute mask M over valid feature dimensions.

    Guarantees that any row with >=1 valid feature dimension has at least 1 masked bit
    so `max(1, sum M)` never silently drops valid samples, and prevents identity copying
    by zeroing masked input entries before encoding.
    """
    valid = feature_valid_mask.float() > 0.5
    bsz, dim = valid.shape
    rand = torch.rand((bsz, dim), generator=generator, device="cpu").to(device=valid.device)
    m = valid & (rand < float(mask_ratio))

    # Ensure every row with >=1 valid feature masks at least 1 valid bit
    has_any_valid = valid.any(dim=1)
    needs_one = has_any_valid & (~m.any(dim=1))
    if needs_one.any():
        # Pick the valid dimension with smallest random value deterministically
        scores = torch.where(valid, rand, torch.full_like(rand, 2.0))
        pick = scores.argmin(dim=1)
        rows = torch.nonzero(needs_one, as_tuple=False).squeeze(-1)
        m[rows, pick[rows]] = True

    return m.to(dtype=torch.float32)


class TRMCGADModel(nn.Module):
    """Unified Phase-1 MVP architecture supporting M1, M2, M3, M4."""

    def __init__(
        self,
        in_dim: int,
        mode: str = "M4",
        hidden_dim: int = 64,
        num_layers: int = 2,
        gru_layers: int = 1,
        short_window: int = 2,
        med_window: int = 8,
        alpha_short: float = 0.5,
        temperature: float = 0.2,
        loss_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        mask_ratio: float = 0.30,
        dropout: float = 0.1,
        phase2_structure_refine: bool = False,
        phase2_drift: bool = False,
        reliability_weights: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if phase2_structure_refine or phase2_drift:
            raise NotImplementedError(
                "Phase-2 modules (phase2_structure_refine, phase2_drift) are strictly forbidden "
                "in Phase-1 MVP per research_contract_mvp.md v1.1 Section 1.5."
            )
        if mode not in VALID_NEURAL_MODES:
            raise ValueError(f"mode must be one of {VALID_NEURAL_MODES}, got {mode}")

        self.in_dim = int(in_dim)
        self.mode = mode
        self.hidden_dim = int(hidden_dim)
        self.temperature = float(temperature)
        self.lambda_S, self.lambda_A, self.lambda_T = [float(w) for w in loss_weights]
        self.mask_ratio = float(mask_ratio)
        self.use_graph = mode in ("M2", "M3", "M4")
        self.use_temporal = mode in ("M3", "M4")
        self.use_reliability = (mode == "M4") if reliability_weights is None else bool(reliability_weights)

        if self.use_graph:
            self.encoder: nn.Module = SparseGraphSAGEEncoder(
                in_dim=in_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout
            )
        else:
            self.encoder = FeatureOnlyMLPEncoder(
                in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout
            )

        self.attr_decoder = MaskedAttributeDecoder(hidden_dim=hidden_dim, out_dim=in_dim)
        # Learnable mask token replacing masked feature positions on the reconstruction path
        self.mask_token = nn.Parameter(torch.zeros(in_dim))

        if self.use_temporal:
            self.temporal_gru: Optional[SharedDualWindowGRU] = SharedDualWindowGRU(
                embed_dim=hidden_dim,
                gru_layers=gru_layers,
                short_window=short_window,
                med_window=med_window,
                alpha_short=alpha_short,
                use_dt_encoding=True,
            )
        else:
            self.temporal_gru = None

    def encode_targets(
        self,
        sub_x: torch.Tensor,
        edge_index: torch.Tensor,
        num_targets: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Encode target nodes [0..num_targets-1] and (if graph mode) their 1-hop context."""
        if self.use_graph:
            h_all = self.encoder(sub_x, edge_index)
            z = h_all[:num_targets]
            ctx, has_ctx = self.encoder.compute_local_context(h_all, edge_index, num_targets)
            return z, ctx, has_ctx
        z = self.encoder(sub_x[:num_targets])
        return z, None, None

    def forward_microbatch(
        self,
        sub_x: torch.Tensor,
        edge_index: torch.Tensor,
        target_valid_mask: torch.Tensor,
        target_has_valid_feat: torch.Tensor,
        target_node_ids: torch.Tensor,
        hist_seq_emb: Optional[torch.Tensor] = None,
        hist_seq_dt: Optional[torch.Tensor] = None,
        hist_lengths: Optional[torch.Tensor] = None,
        hist_recency: Optional[torch.Tensor] = None,
        hist_degree: Optional[torch.Tensor] = None,
        rel_stats: Optional[ReliabilityScaleStats] = None,
        neg_queue_zhat: Optional[torch.Tensor] = None,
        neg_queue_ids: Optional[torch.Tensor] = None,
        mask_generator: Optional[torch.Generator] = None,
        use_amp_bf16: bool = False,
        dst_node_ids=None, dst_inputs=None,
    ) -> Dict[str, Any]:
        """Run one micro-batch forward pass (no state mutation).

        - Backbone (GraphSAGE / MLP / GRU) runs under optional BF16 autocast on CUDA.
        - All cosine similarities, InfoNCE, reliability, and MSE losses run strictly in FP32.
        """
        num_targets = target_node_ids.size(0)
        amp_enabled = bool(use_amp_bf16 and sub_x.is_cuda)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if amp_enabled
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )

        # 1. Unmasked path: spatial & temporal representation z_{i,t}
        with amp_ctx:
            z, ctx, has_ctx = self.encode_targets(sub_x, edge_index, num_targets)

        edge_mode = dst_node_ids is not None
        if edge_mode:
            if dst_inputs is None or dst_node_ids.shape != target_node_ids.shape:
                raise ValueError("Edge scoring requires aligned pre-block destination inputs")
            with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                dst_z, _, _ = self.encode_targets(dst_inputs["x"], dst_inputs["edges"], num_targets)
            ctx = dst_z
            has_ctx = target_has_valid_feat & dst_inputs["valid"]
            target_has_valid_feat = has_ctx
            pair_lengths = torch.minimum(hist_lengths, dst_inputs["lengths"])
            hist_degree = torch.minimum(hist_degree, dst_inputs["degree"])
            hist_recency = torch.maximum(hist_recency, dst_inputs["recency"])

        # 2. Masked path: target attributes strictly masked before encoding (no identity copy)
        attr_mask_bits = make_deterministic_attribute_mask(
            target_valid_mask, mask_ratio=self.mask_ratio, generator=mask_generator
        )
        if edge_mode:
            # Match attribute corruption for a source across all candidate destinations.
            width = target_valid_mask.shape[1]
            columns = (target_node_ids + mask_generator.initial_seed()) % width
            if self.mask_ratio == 0.30:
                attr_mask_bits = torch.zeros_like(target_valid_mask)
                attr_mask_bits.scatter_(1, columns[:, None], 1)
            else:
                # Evaluate repeatable source-specific masks across all candidates.
                feature_ids = torch.arange(width, device=target_node_ids.device)
                values = ((target_node_ids[:, None] * 73 + feature_ids * 199
                           + mask_generator.initial_seed() * 97) % 997) / 997.0
                attr_mask_bits = (values < self.mask_ratio).to(target_valid_mask.dtype)
                attr_mask_bits.scatter_(1, columns[:, None], 1)
            attr_mask_bits *= target_valid_mask
        sub_x_masked = sub_x.clone()
        x_tgt = sub_x[:num_targets]
        x_tgt_masked = torch.where(
            attr_mask_bits > 0.5,
            self.mask_token.unsqueeze(0).expand_as(x_tgt),
            x_tgt,
        )
        sub_x_masked[:num_targets] = x_tgt_masked

        with amp_ctx:
            z_masked, _, _ = self.encode_targets(sub_x_masked, edge_index, num_targets)
            x_hat = self.attr_decoder(z_masked)

        # 3. Attribute reconstruction loss & score (FP32)
        loss_A, raw_sA, attr_stats = masked_attribute_loss_and_score(
            x_true=x_tgt,
            x_hat=x_hat,
            eval_mask_bits=attr_mask_bits,
            has_valid_attr=target_has_valid_feat,
        )
        aA = (target_has_valid_feat.bool() & (attr_mask_bits.sum(dim=-1) > 0)).to(dtype=torch.float32)

        # 4. Spatial contrastive loss & score (FP32, M2/M3/M4 only)
        if self.use_graph and ctx is not None and has_ctx is not None:
            loss_S, raw_sS, spatial_stats = spatial_contrastive_loss_and_score(
                z=z,
                c=ctx,
                has_context=has_ctx,
                node_ids=dst_node_ids if edge_mode else target_node_ids,
                temperature=self.temperature,
            )
            aS = has_ctx.to(dtype=torch.float32)
        else:
            loss_S = z.float().sum() * 0.0
            raw_sS = torch.zeros(num_targets, device=z.device, dtype=torch.float32)
            aS = torch.zeros(num_targets, device=z.device, dtype=torch.float32)
            spatial_stats = {"valid_spatial": 0, "skipped_no_neg": 0}

        # 5. Temporal dual-window GRU + reliability + InfoNCE (M3/M4 only)
        if self.use_temporal and self.temporal_gru is not None:
            assert hist_seq_emb is not None and hist_seq_dt is not None and hist_lengths is not None
            assert hist_recency is not None and hist_degree is not None and rel_stats is not None
            m_it, r_it, w_train = compute_reliability_torch(
                pair_lengths if edge_mode else hist_lengths, hist_recency, hist_degree, rel_stats
            )
            with amp_ctx:
                z_hat, _, _ = self.temporal_gru(
                    seq_emb=hist_seq_emb.detach(),
                    seq_dt=hist_seq_dt.detach(),
                    lengths=hist_lengths,
                    tau_d=rel_stats.tau_d,
                )
            loss_T, raw_sT, temporal_stats = temporal_contrastive_loss_and_score(
                z_cur=dst_z if edge_mode else z,
                z_hat=z_hat,
                m_it=m_it,
                w_train=w_train,
                node_ids=dst_node_ids if edge_mode else target_node_ids,
                neg_queue_zhat=neg_queue_zhat,
                neg_queue_ids=neg_queue_ids,
                temperature=self.temperature,
                use_reliability_weights=self.use_reliability,
                exclude_node_ids=target_node_ids if edge_mode else None,
            )
            aT = m_it.to(dtype=torch.float32)
            z_hat_det = z_hat.float().detach()
        else:
            loss_T = z.float().sum() * 0.0
            raw_sT = torch.zeros(num_targets, device=z.device, dtype=torch.float32)
            aT = torch.zeros(num_targets, device=z.device, dtype=torch.float32)
            r_it = torch.zeros(num_targets, device=z.device, dtype=torch.float32)
            z_hat_det = torch.zeros_like(z.float().detach())
            temporal_stats = {"valid_temporal": 0, "skipped_no_neg": 0}

        total_loss = self.lambda_A * loss_A
        if self.use_graph:
            total_loss = total_loss + self.lambda_S * loss_S
        if self.use_temporal:
            total_loss = total_loss + self.lambda_T * loss_T

        return {
            "loss": total_loss,
            "loss_S": loss_S.detach(),
            "loss_A": loss_A.detach(),
            "loss_T": loss_T.detach(),
            **({"dst_z_det": dst_z.float().detach()} if edge_mode else {}),
            "z_det": z.float().detach(),
            "z_hat_det": z_hat_det,
            "raw_sS": raw_sS,
            "raw_sA": raw_sA,
            "raw_sT": raw_sT,
            "aS": aS,
            "aA": aA,
            "aT": aT,
            "r_it": r_it.detach(),
            "stats": {**spatial_stats, **attr_stats, **temporal_stats},
        }

