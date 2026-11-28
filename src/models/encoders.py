"""Neural encoders, masked attribute decoder, and shared dual-window causal GRU.

Implements Sections 1.2 & 1.4 of research_contract_mvp.md v1.1:
- FeatureOnlyMLP: pure graph-free MLP encoder for M1 Feature-only baseline
  (shares the exact same MaskedAttributeDecoder objective; never uses graph edges).
- SparseGraphSAGEEncoder: 2-layer shared GraphSAGE (hidden_dim=64) operating strictly
  on sampled sparse subgraphs [15, 10] without ever constructing an N x N matrix.
  Uses PyG SAGEConv if torch_geometric is installed, with an exact sparse scatter-mean
  PyTorch fallback so the model runs identically even in minimal PyTorch-only setups.
- MaskedAttributeDecoder: reconstructs masked target attribute dimensions from masked
  encoding without identity-copying target attributes.
- SharedDualWindowGRU: single-layer GRU g_phi shared across short (w=2) and medium (w=8)
  windows, replayed from zero initial state with strict length masking (padding never
  participates), optional log1p(dt) input projection, returning
  z_hat = alpha_s * z_hat^(2) + (1 - alpha_s) * z_hat^(8).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

@lru_cache(maxsize=1)
def pyg_sage_conv():
    try:
        from torch_geometric.nn import SAGEConv
    except ImportError:  # pragma: no cover
        return None
    return SAGEConv


class SparseMeanSAGEConv(nn.Module):
    """Exact sparse GraphSAGE mean aggregator (zero N x N matrices)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.lin_l = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Match SAGEConv's tensor COO mean reduction and operation order.
        src, dst = edge_index
        messages = x.index_select(0, src)
        degree = x.new_zeros(x.size(0)).scatter_add_(0, dst, x.new_ones(src.size(0)))
        agg = x.new_zeros(x.shape).scatter_add_(0, dst[:, None].expand_as(messages), messages)
        agg = agg / degree.clamp(min=1).unsqueeze(-1)
        return self.lin_l(agg) + self.lin_r(x)


class SparseGraphSAGEEncoder(nn.Module):
    """Two-layer shared GraphSAGE encoder (default hidden_dim=64) on sparse subgraphs."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_pyg_if_available: bool = True,
    ) -> None:
        super().__init__()
        if num_layers != 2:
            raise ValueError(f"Contract freezes num_layers=2 for Phase-1 MVP, got {num_layers}")
        conv_cls = (pyg_sage_conv() if use_pyg_if_available else None) or SparseMeanSAGEConv
        self.conv1 = conv_cls(in_dim, hidden_dim)
        self.conv2 = conv_cls(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = float(dropout)
        self.hidden_dim = int(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        return h

    def compute_local_context(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        num_targets: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute local 1-hop neighbor context c_{i,t} for target nodes [0..num_targets-1].

        Returns:
            context: [num_targets, hidden_dim]
            has_context: bool [num_targets] (False when target has zero legal neighbors)
        """
        device = h.device
        dtype = h.dtype
        ctx = torch.zeros((num_targets, h.size(-1)), device=device, dtype=dtype)
        deg = torch.zeros(num_targets, device=device, dtype=dtype)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            # Keep edges whose destination is one of the target nodes [0..num_targets-1]
            # and exclude self-loops so positive pair (z_i, c_i) never collapses to identity
            mask = (dst < num_targets) & (src != dst)
            if mask.any():
                s_sel = src[mask]
                d_sel = dst[mask]
                ctx.index_add_(0, d_sel, h[s_sel])
                deg.index_add_(0, d_sel, torch.ones(s_sel.size(0), device=device, dtype=dtype))
        has_ctx = deg > 0
        ctx = ctx / deg.clamp(min=1.0).unsqueeze(-1)
        return ctx, has_ctx


class FeatureOnlyMLPEncoder(nn.Module):
    """Graph-free 2-layer MLP encoder for M1 Feature-only baseline (never touches edges)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.hidden_dim = int(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedAttributeDecoder(nn.Module):
    """Attribute reconstruction head g_A(z^{masked}) -> x_hat."""

    def __init__(self, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z_masked: torch.Tensor) -> torch.Tensor:
        return self.net(z_masked)


class SharedDualWindowGRU(nn.Module):
    """Shared single-layer causal GRU replaying short (w=2) and medium (w=8) history windows.

    - Strictly replays from zero initial hidden state h_0 = 0.
    - Uses exact sequence length indexing (padding NEVER enters GRU steps or output).
    - Optional log1p(dt / tau_d) time-delta feature concatenated to each history embedding.
    - z_hat = alpha_short * z_hat^(2) + (1 - alpha_short) * z_hat^(8).
    """

    def __init__(
        self,
        embed_dim: int = 64,
        gru_layers: int = 1,
        short_window: int = 2,
        med_window: int = 8,
        alpha_short: float = 0.5,
        use_dt_encoding: bool = True,
    ) -> None:
        super().__init__()
        if gru_layers != 1:
            raise ValueError(f"Contract freezes gru_layers=1 for Phase-1 MVP, got {gru_layers}")
        self.embed_dim = int(embed_dim)
        self.short_window = int(short_window)
        self.med_window = int(med_window)
        self.alpha_short = float(alpha_short)
        self.use_dt_encoding = bool(use_dt_encoding)
        in_size = self.embed_dim + (1 if self.use_dt_encoding else 0)
        self.gru = nn.GRU(
            input_size=in_size,
            hidden_size=self.embed_dim,
            num_layers=1,
            batch_first=True,
        )
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def _replay_window(
        self,
        seq_emb: torch.Tensor,
        seq_dt_norm: torch.Tensor,
        lengths: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        """Replay the last `min(len_i, window)` valid steps from h_0 = 0 using pack_padded_sequence."""
        bsz, max_len, dim = seq_emb.shape
        device = seq_emb.device
        dtype = seq_emb.dtype

        valid_idx = torch.nonzero(lengths >= 1, as_tuple=False).squeeze(-1)
        out = torch.zeros((bsz, dim), device=device, dtype=dtype)
        if valid_idx.numel() == 0:
            return out

        # Gather the trailing history for all users together, avoiding a CUDA
        # synchronization per row. pack_padded_sequence ignores the padded values.
        valid_len = lengths[valid_idx]
        sub_len = valid_len.clamp(max=window)
        offsets = torch.arange(min(window, max_len), device=device)
        positions = (valid_len - sub_len)[:, None] + offsets
        positions = positions.clamp(max=max_len - 1)
        packed_in = seq_emb[valid_idx[:, None], positions]
        if self.use_dt_encoding:
            dt = seq_dt_norm[valid_idx[:, None], positions].to(dtype=dtype)
            packed_in = torch.cat((packed_in, dt.unsqueeze(-1)), dim=-1)

        packed = nn.utils.rnn.pack_padded_sequence(
            packed_in, sub_len.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)  # h_n: [1, n_valid, dim]
        out[valid_idx] = self.out_proj(h_n.squeeze(0)).to(dtype=out.dtype)
        return out

    def forward(
        self,
        seq_emb: torch.Tensor,
        seq_dt: torch.Tensor,
        lengths: torch.Tensor,
        tau_d: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_hat, z_hat_short, z_hat_med) for a batch of nodes."""
        # Scale time deltas by training-fitted tau_d using log1p in FP32
        dt_norm = torch.log1p(torch.clamp(seq_dt.float(), min=0.0) / max(float(tau_d), 1e-6))
        z_short = self._replay_window(seq_emb, dt_norm, lengths, self.short_window)
        z_med = self._replay_window(seq_emb, dt_norm, lengths, self.med_window)
        z_hat = self.alpha_short * z_short + (1.0 - self.alpha_short) * z_med
        return z_hat, z_short, z_med
