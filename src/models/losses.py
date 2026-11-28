"""FP32 contrastive, masked attribute reconstruction, and temporal losses for TRMC-GAD.

Implements Sections 1.2, 1.3, and 1.4 of research_contract_mvp.md v1.1:
- All cosine similarities, temperature scaling, InfoNCE, and MSE losses run strictly in FP32.
- Zero N x N full-graph matrices: complexity is strictly O(B * (B + Q)).
- Excludes same-identity negatives so a node never contrasts against itself.
- Empty valid sets (e.g., no neighbors, no valid attributes, no valid history, or empty
  negative set) return deterministic zero loss with zero gradient and explicit audit counts.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

EPS = 1e-8


def spatial_contrastive_loss_and_score(
    z: torch.Tensor,
    c: torch.Tensor,
    has_context: torch.Tensor,
    node_ids: torch.Tensor,
    temperature: float = 0.2,
    extra_neg_c: Optional[torch.Tensor] = None,
    extra_neg_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """FP32 spatial InfoNCE loss l_S and raw score s_S = 1 - cos(z_i, c_i).

    Negative pool consists of valid contexts from OTHER nodes in the same legal block
    (plus optional strictly-earlier detached contexts), strictly excluding same node_id.
    Nodes with no legal neighbors (`~has_context`) or zero valid negatives are skipped
    from loss (no fabricated negatives).
    """
    z_f = F.normalize(z.float(), p=2, dim=-1, eps=EPS)
    c_f = F.normalize(c.float(), p=2, dim=-1, eps=EPS)
    pos_cos = (z_f * c_f).sum(dim=-1)  # [B]
    raw_sS = torch.where(has_context, 1.0 - pos_cos, torch.zeros_like(pos_cos))

    # Build negative candidate pool from valid contexts in batch + optional past queue
    valid_ctx_mask = has_context.bool()
    pool_c_list = []
    pool_id_list = []
    if valid_ctx_mask.any():
        pool_c_list.append(c_f[valid_ctx_mask])
        pool_id_list.append(node_ids[valid_ctx_mask])
    if extra_neg_c is not None and extra_neg_c.numel() > 0 and extra_neg_ids is not None:
        pool_c_list.append(F.normalize(extra_neg_c.float().detach(), p=2, dim=-1, eps=EPS))
        pool_id_list.append(extra_neg_ids)

    if not pool_c_list or not valid_ctx_mask.any():
        zero_loss = z_f.sum() * 0.0
        return zero_loss, raw_sS.detach(), {"valid_spatial": 0, "skipped_no_neg": int(valid_ctx_mask.sum().item())}

    pool_c = torch.cat(pool_c_list, dim=0)  # [P, D]
    pool_ids = torch.cat(pool_id_list, dim=0)  # [P]

    # Pairwise cosine between B targets and P pool entries: O(B * P), never N x N
    sim_mat = torch.matmul(z_f, pool_c.t()) / float(temperature)  # [B, P]
    # Mask out same-identity pairs
    same_id = node_ids.unsqueeze(1) == pool_ids.unsqueeze(0)  # [B, P]
    neg_valid = ~same_id
    has_any_neg = neg_valid.any(dim=1)
    active = valid_ctx_mask & has_any_neg

    if not active.any():
        zero_loss = z_f.sum() * 0.0
        return zero_loss, raw_sS.detach(), {
            "valid_spatial": 0,
            "skipped_no_neg": int(valid_ctx_mask.sum().item()),
        }

    pos_logit = (pos_cos[active] / float(temperature)).unsqueeze(1)  # [B_act, 1]
    neg_logits = sim_mat[active].masked_fill(~neg_valid[active], float("-inf"))  # [B_act, P]
    all_logits = torch.cat([pos_logit, neg_logits], dim=1)  # [B_act, 1 + P]
    log_denom = torch.logsumexp(all_logits, dim=1)
    per_sample_loss = -(pos_logit.squeeze(1) - log_denom)
    loss = per_sample_loss.mean()

    stats = {
        "valid_spatial": int(active.sum().item()),
        "skipped_no_neg": int((valid_ctx_mask & ~has_any_neg).sum().item()),
    }
    return loss, raw_sS.detach(), stats


def masked_attribute_loss_and_score(
    x_true: torch.Tensor,
    x_hat: torch.Tensor,
    eval_mask_bits: torch.Tensor,
    has_valid_attr: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """FP32 masked attribute reconstruction MSE l_A = s_A = ||M * (x - x_hat)||_2^2 / max(1, sum M).

    `eval_mask_bits`: float32 [B, D] in {0, 1}, indicating valid masked dimensions.
    Rows with zero masked valid bits or `~has_valid_attr` are excluded from loss and
    marked unavailable (a_A = 0).
    """
    xf = x_true.float()
    xh = x_hat.float()
    m = eval_mask_bits.float()
    bit_sum = m.sum(dim=-1)  # [B]
    active = has_valid_attr.bool() & (bit_sum > 0.0)

    sq_err = (m * (xf - xh)).pow(2).sum(dim=-1)
    raw_sA = torch.where(active, sq_err / torch.clamp(bit_sum, min=1.0), torch.zeros_like(sq_err))

    if not active.any():
        zero_loss = xh.sum() * 0.0
        return zero_loss, raw_sA.detach(), {"valid_attr": 0}

    loss = raw_sA[active].mean()
    return loss, raw_sA.detach(), {"valid_attr": int(active.sum().item())}


def temporal_contrastive_loss_and_score(
    z_cur: torch.Tensor,
    z_hat: torch.Tensor,
    m_it: torch.Tensor,
    w_train: torch.Tensor,
    node_ids: torch.Tensor,
    neg_queue_zhat: Optional[torch.Tensor],
    neg_queue_ids: Optional[torch.Tensor],
    temperature: float = 0.2,
    use_reliability_weights: bool = True,
    exclude_node_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """FP32 temporal InfoNCE loss L_T and raw residual score s_T^MVP = ||z_{i,t} - z_hat_{i,t}||_2.

    - Positive pair: (z_{i,t}, z_hat_{i,t}) for nodes with valid history m_it == 1.
    - Negative pool: strictly earlier detached predictions from CausalNegativeQueue
      with node_id != i. If no valid negative exists for a node, that pair is skipped
      from InfoNCE (never fabricates negatives) and logged.
    - Weighted average: L_T = sum(w_i * l_T(i)) / (sum(w_i) + eps).
      When use_reliability_weights=False (M3), w_i = m_it (uniform over valid history).
    """
    z_f = z_cur.float()
    zh_f = z_hat.float()
    valid_hist = m_it.float() > 0.5

    residual = z_f - zh_f
    raw_sT = torch.where(valid_hist, torch.linalg.vector_norm(residual, ord=2, dim=-1), torch.zeros_like(m_it.float()))

    if not valid_hist.any() or neg_queue_zhat is None or neg_queue_zhat.numel() == 0 or neg_queue_ids is None:
        zero_loss = (z_f.sum() + zh_f.sum()) * 0.0
        return zero_loss, raw_sT.detach(), {
            "valid_temporal": 0,
            "skipped_no_neg": int(valid_hist.sum().item()),
        }

    z_n = F.normalize(z_f, p=2, dim=-1, eps=EPS)
    zh_n = F.normalize(zh_f, p=2, dim=-1, eps=EPS)
    q_n = F.normalize(neg_queue_zhat.float().detach(), p=2, dim=-1, eps=EPS)

    pos_cos = (z_n * zh_n).sum(dim=-1)  # [B]
    sim_q = torch.matmul(z_n, q_n.t()) / float(temperature)  # [B, Q]
    neg_valid = node_ids.unsqueeze(1) != neg_queue_ids.unsqueeze(0)  # [B, Q]
    if exclude_node_ids is not None:
        if exclude_node_ids.shape != node_ids.shape:
            raise ValueError("Additional endpoint IDs are not aligned to positive pairs")
        neg_valid &= exclude_node_ids.unsqueeze(1) != neg_queue_ids.unsqueeze(0)
    has_any_neg = neg_valid.any(dim=1)
    active = valid_hist & has_any_neg

    if not active.any():
        zero_loss = (z_f.sum() + zh_f.sum()) * 0.0
        return zero_loss, raw_sT.detach(), {
            "valid_temporal": 0,
            "skipped_no_neg": int(valid_hist.sum().item()),
        }

    pos_logit = (pos_cos[active] / float(temperature)).unsqueeze(1)  # [B_act, 1]
    neg_logits = sim_q[active].masked_fill(~neg_valid[active], float("-inf"))
    all_logits = torch.cat([pos_logit, neg_logits], dim=1)
    per_sample_loss = -(pos_logit.squeeze(1) - torch.logsumexp(all_logits, dim=1))

    weights = w_train.float()[active] if use_reliability_weights else torch.ones_like(per_sample_loss)
    loss = (weights * per_sample_loss).sum() / (weights.sum() + EPS)

    stats = {
        "valid_temporal": int(active.sum().item()),
        "skipped_no_neg": int((valid_hist & ~has_any_neg).sum().item()),
    }
    return loss, raw_sT.detach(), stats
