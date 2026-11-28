"""Label-free causal residual scores over a frozen node or edge anchor."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.baselines.phase2_replay import EVENT_FIELDS, QUERY_FIELDS, PrefixState, encode_identities
from src.data.base_temporal import pre_event_block_ranges
from src.utils.seed import set_global_seed


def activity(count):
    return np.floor(np.log2(1 + count)).astype(np.int64)


class BehaviorShift:
    """Compare recent gaps to long-run gaps and comparable recent nodes."""
    def __init__(self, num_nodes, node_type):
        self.node_type = node_type
        self.last = np.full(num_nodes, -np.inf)
        self.count = np.zeros(num_nodes, dtype=np.int64)
        self.observations = self.count.copy()
        self.fast = np.zeros(num_nodes)
        self.center = self.fast.copy()
        self.variance = self.fast.copy()
        self.last_block = np.full(num_nodes, -100)
        self.block = 0

    def read(self, nodes, cutoff):
        if np.any(self.last >= cutoff):
            raise ValueError("Behavior shift must read state before block commit")
        eligible = self.observations >= 3
        recent = eligible & (self.last_block >= self.block - 8)
        residuals = np.zeros(len(self.last))
        gaps = np.log1p(cutoff - self.last[eligible])
        residuals[eligible] = np.abs(.5 * (self.fast[eligible] + gaps) - self.center[eligible]) / np.sqrt(
            np.maximum(self.variance[eligible], .25)
        )
        buckets = 2 * activity(self.count) + self.node_type
        result = np.zeros(len(nodes))
        valid = np.zeros(len(nodes), dtype=bool)
        for bucket in np.unique(buckets[nodes[eligible[nodes]]]):
            refs = np.sort(residuals[recent & (buckets == bucket)])
            if len(refs) < 4:
                continue
            hits = np.flatnonzero(eligible[nodes] & (buckets[nodes] == bucket))
            ids = nodes[hits]
            own = np.searchsorted(refs, residuals[ids])
            size = len(refs) - recent[ids].astype(int)
            lower, upper = (size - 1) // 2, size // 2
            low = refs[lower + (recent[ids] & (own <= lower)).astype(int)]
            high = refs[upper + (recent[ids] & (own <= upper)).astype(int)]
            result[hits] = np.maximum(0, residuals[ids] - (low + high) / 2)
            valid[hits] = True
        return result, valid

    def commit(self, source, dest, timestamp):
        ids, counts = np.unique(np.r_[source, dest], return_counts=True)
        prior = ids[np.isfinite(self.last[ids])]
        gap = np.log1p(timestamp - self.last[prior])
        initial = self.observations[prior] == 0
        deviation = gap - self.center[prior]
        self.fast[prior] = np.where(initial, gap, .5 * (self.fast[prior] + gap))
        self.variance[prior] = np.where(initial, 0, .9 * self.variance[prior] + .1 * deviation**2)
        self.center[prior] = np.where(initial, gap, self.center[prior] + .1 * deviation)
        self.observations[prior] += 1
        self.count[ids] += counts
        self.last[ids] = timestamp
        self.last_block[ids] = self.block
        self.block += 1


class PairHead(nn.Module):
    """Endpoint-conditioned attention over ranked history and causal pair features."""
    def __init__(self):
        super().__init__()
        self.actor = nn.Linear(3, 16)
        self.token = nn.Linear(6, 16)
        self.roles = nn.Parameter(torch.zeros(2, 16))
        self.head = nn.Sequential(nn.Linear(52, 24), nn.GELU(), nn.Linear(24, 1))

    def history_tokens(self, ctx, root):
        return F.gelu(self.token(ctx.neighbors))

    def pool(self, ctx, root, other):
        tokens = self.history_tokens(ctx, root)
        if getattr(self, "conditioned", True):
            logits = ((tokens.float() * other.float()[:, None]).sum(-1) / 4).masked_fill(~ctx.mask, -1e4)
            attention = torch.softmax(logits, dim=1) * ctx.mask
        else:
            attention = ctx.mask.float() / ctx.mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return root + (tokens * attention[..., None]).sum(dim=1)

    def forward(self, source, dest, relation):
        if getattr(self, "mask_explicit", False):
            relation = torch.cat((torch.zeros_like(relation[:, :2]), relation[:, 2:]), dim=1)
        a = F.gelu(self.actor(source.root) + self.roles[0])
        b = F.gelu(self.actor(dest.root) + self.roles[1])
        left = self.pool(source, a, b)
        right = self.pool(dest, b, a)
        return self.head(torch.cat((left, right, left * right, relation), dim=1)).float().flatten()


class PairMessageHead(PairHead):
    """Condition ranked, time-aware history messages on the local endpoint."""
    def __init__(self):
        super().__init__()
        self.message = nn.Linear(32, 16)
        nn.init.zeros_(self.message.weight)
        nn.init.zeros_(self.message.bias)

    def history_tokens(self, ctx, root):
        tokens = super().history_tokens(ctx, root)
        local = root[:, None].expand_as(tokens)
        return tokens + F.gelu(self.message(torch.cat((tokens, local), dim=-1)))


class MixedPairHead(PairMessageHead):
    """Combine local endpoint messages with direct block-prefix pair features."""

    def __init__(self):
        super().__init__()
        self.history_head = nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.history_head[-1].weight)
        nn.init.zeros_(self.history_head[-1].bias)

    def forward(self, source, dest, relation, shared):
        if getattr(self, "mask_explicit", False):
            shared = torch.cat((torch.zeros_like(shared[:, :3]), shared[:, 3:]), dim=1)
        direct = torch.cat((source.root, dest.root, shared), dim=-1)
        base = super().forward(source, dest, relation)
        if not getattr(self, "use_direct", True):
            return base
        return base + self.history_head(direct).float().flatten()


class PairPrefix(PrefixState):
    """Undirected co-occurrence index maintained by the real-edge commit path."""

    def __init__(self, num_nodes):
        super().__init__(num_nodes, 0)
        self.shared = [{} for _ in range(num_nodes)]

    def shared_features(self, source, dest, cutoff):
        rows = []
        for u, v in zip(source, dest, strict=True):
            left, right = self.shared[u], self.shared[v]
            count, last = left.get(v, (0, cutoff))
            common = sum(k in right for k in left) if len(left) <= len(right) else sum(k in left for k in right)
            union = len(left) + len(right) - common
            rows.append((np.log1p(count) / 5, float(count > 0), np.log1p(cutoff - last) / 20,
                         np.log1p(common) / 5, common / max(union, 1),
                         np.log1p(min(len(left), len(right))) / 5))
        return rows

    def commit(self, source, dest, timestamp, edge_attributes):
        super().commit(source, dest, timestamp, edge_attributes)
        for u, v in zip(source, dest, strict=True):
            count = self.shared[u].get(v, (0, 0))[0]
            stat = (count + 1, timestamp)
            self.shared[u][v] = self.shared[v][u] = stat


def pair_inputs(state, source, dest, cutoff, device):
    relation = []
    for u, v in zip(source, dest):
        left = {peer: last for peer, last, _ in state.ego[u]}
        right = {peer: last for peer, last, _ in state.ego[v]}
        shared = left.keys() & right.keys()
        lag = np.log1p(cutoff - left[v]) / 20 if v in left else 0
        overlap_gap = np.log1p(np.mean([abs(left[k] - right[k]) for k in shared])) / 20 if shared else 0
        relation.append((lag, float(v in left), len(shared) / 8, overlap_gap))
    inputs = state.read(source, cutoff, device), state.read(dest, cutoff, device), torch.as_tensor(
        relation, dtype=torch.float32, device=device
    )
    if isinstance(state, PairPrefix):
        return (*inputs, torch.as_tensor(state.shared_features(source, dest, cutoff),
                                         dtype=torch.float32, device=device))
    return inputs


def matched_alternatives(state, source, dest, cutoff, rng, k):
    """Sample on the past-only destination role and activity/recency strata."""
    count = state.count.sum(axis=1)
    buckets = activity(count)
    candidates = np.flatnonzero(state.count[:, 1])
    recency = np.zeros(len(count), dtype=np.int64)
    recency[candidates] = activity(cutoff - state.last[candidates])
    tight, broad = defaultdict(list), defaultdict(list)
    for node in candidates:
        tight[buckets[node], recency[node]].append(node)
        broad[buckets[node]].append(node)
    block_positives = defaultdict(set)
    for a, b in zip(source, dest):
        block_positives[a].add(b)
    rows, choices = [], []
    for i, (a, b) in enumerate(zip(source, dest)):
        if state.count[a].sum() == 0 or state.count[b, 1] == 0:
            continue
        banned = state.out_neighbors[a] | block_positives[a] | {a}
        pool = [node for node in tight[buckets[b], recency[b]] if node not in banned]
        if len(pool) < k:
            pool = [node for node in broad[buckets[b]] if node not in banned]
        take = min(len(pool), k)
        if take:
            rows.extend([i] * take)
            choices.extend(rng.choice(pool, size=take, replace=False))
    return np.asarray(rows, dtype=np.int64), np.asarray(choices, dtype=np.int64)


def mixed_alternatives(state, source, dest, cutoff, rng, pool="mixed"):
    """Draw one matching and one uniform destination from the visible prefix.

    pool="mixed" keeps both negatives, "matched" drops the uniform pool and
    "uniform" drops the activity-matched pool (Round 5 E02/E03 ablations).
    """
    matched_rows, matched_nodes = matched_alternatives(state, source, dest, cutoff, rng, 1)
    if pool == "matched":
        return ((matched_rows, matched_nodes),)
    used = dict(zip(matched_rows, matched_nodes, strict=True))
    visible = np.flatnonzero(state.count.sum(axis=1))
    block_positives = defaultdict(set)
    for u, v in zip(source, dest, strict=True):
        block_positives[u].add(v)
    rows, nodes = [], []
    if len(visible):
        draws = rng.choice(visible, size=(len(source), 12))
        for index, (u, v) in enumerate(zip(source, dest, strict=True)):
            if state.count[u].sum() == 0 or state.count[v].sum() == 0:
                continue
            banned = state.out_neighbors[u] | block_positives[u] | {u, used.get(index)}
            candidate = next((v for v in draws[index] if v not in banned), None)
            if candidate is None:
                legal = [v for v in visible if v not in banned]
                if not legal:
                    continue
                candidate = rng.choice(legal)
            rows.append(index)
            nodes.append(candidate)
    uniform = (np.asarray(rows, dtype=np.int64), np.asarray(nodes, dtype=np.int64))
    if pool == "uniform":
        return (uniform,)
    return ((matched_rows, matched_nodes), uniform)


def novel_matched_alternatives(state, source, dest, cutoff, rng, k=1):
    """R1: activity-matched negatives for positives that have NO prefix co-occurrence.

    Both the endpoint-sampled negatives and the surviving positives are constrained to
    be "novel" with respect to the committed prefix (C_uv == 0 in both directions), so
    the ranking term cannot be solved by the familiarity shortcut.
    """
    count = state.count.sum(axis=1)
    buckets = activity(count)
    candidates = np.flatnonzero(state.count[:, 1] > 0)
    recency = np.zeros(len(count), dtype=np.int64)
    recency[candidates] = activity(cutoff - state.last[candidates])
    tight, broad = defaultdict(list), defaultdict(list)
    for node in candidates:
        tight[buckets[node], recency[node]].append(node)
        broad[buckets[node]].append(node)
    block_positives = defaultdict(set)
    all_block_dest = set(dest.tolist())
    for a, b in zip(source, dest, strict=True):
        block_positives[a].add(b)
    rows, choices = [], []
    for i, (a, b) in enumerate(zip(source, dest, strict=True)):
        if count[a] == 0 or state.count[b, 1] == 0:
            continue
        if b in state.shared[a]:
            continue
        banned = state.out_neighbors[a] | block_positives[a] | all_block_dest | {a}
        pool = [node for node in tight[buckets[b], recency[b]]
                if node not in banned and node not in state.shared[a]]
        if len(pool) < k:
            pool = [node for node in broad[buckets[b]]
                    if node not in banned and node not in state.shared[a]]
        if not pool:
            continue
        take = min(len(pool), k)
        rows.extend([i] * take)
        choices.extend(rng.choice(pool, size=take, replace=False))
    return np.asarray(rows, dtype=np.int64), np.asarray(choices, dtype=np.int64)


def drop_familiarity(inputs, mask):
    """Row-wise zeroing of explicit prefix-familiarity channels (R2).

    ``mask`` is a broadcastable bool tensor over the sample axis; only the selected
    rows lose the direct pair relation and the shared-Neighbour channels, so the rest
    of the block keeps its history signal and the batch stays distribution-matched.
    """
    relation = inputs[2].clone()
    relation[:, :2] = torch.where(mask.unsqueeze(1), torch.zeros_like(relation[:, :2]), relation[:, :2])
    if len(inputs) > 3:
        shared = inputs[3].clone()
        shared[:, :3] = torch.where(mask.unsqueeze(1), torch.zeros_like(shared[:, :3]), shared[:, :3])
        return (inputs[0], inputs[1], relation, shared)
    return (inputs[0], inputs[1], relation)


def replay(events, queries, train, *, edge_query, bipartite, device, seed, negatives,
           include_shift=True, pair_encoder="attention", negative_pool="mixed",
           use_direct_prefix=True, conditioned_attention=True, mask_explicit_history=False,
           novel_beta=0.0, familiarity_dropout=0.0, score_conditioned=None):
    if list(events.columns) != EVENT_FIELDS or not events.event_id.is_unique:
        raise ValueError("Expected unique label-free event keys")
    if not set(queries.columns) <= QUERY_FIELDS or not queries.event_id.is_unique:
        raise ValueError("Expected unique label-free query keys")
    if set(queries.event_id).intersection(events.event_id) or (len(queries) and not edge_query):
        raise ValueError("Queries must be distinct and allowed by the scoring interface")
    if not 0 < train < len(events):
        raise ValueError("Expected nonempty training and validation slices")
    events = events.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    u,v,qu,qv,n = encode_identities(events, queries, bipartite)
    times = events.timestamp.to_numpy()
    split = np.where(np.arange(len(times)) < train, "train", "val")
    blocks = list(pre_event_block_ranges(times, split, 256))
    groups = dict(iter(queries.groupby("score_time")))
    if not set(groups) <= {times[a] for a,_ in blocks if a >= train}:
        raise ValueError("Query cutoff is outside validation blocks")
    empty_attributes = np.empty((len(events), 0), np.float32)
    device = torch.device(device)
    model = None
    active_rows = 0
    novel_beta = float(novel_beta)
    drop_rate = float(familiarity_dropout)
    novel_rows_total = 0
    dropped_blocks = 0
    mixed = pair_encoder == "mixed_pair_history"
    pools = {"mixed": ("matched", "uniform"), "matched": ("matched",), "uniform": ("uniform",)}
    if negative_pool not in pools:
        raise ValueError(f"Unknown negative pool: {negative_pool}")
    state_type = PairPrefix if mixed else lambda n: PrefixState(n, 0)
    counts = np.zeros(len(pools[negative_pool]) if mixed else 1, dtype=np.int64)
    if edge_query:
        set_global_seed(seed)
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is required for CUDA")
        model = {"attention": PairHead, "endpoint_messages": PairMessageHead,
                 "mixed_pair_history": MixedPairHead}[pair_encoder]().to(device)
        model.conditioned = bool(conditioned_attention)
        model.use_direct = bool(use_direct_prefix)
        model.mask_explicit = bool(mask_explicit_history)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        history = state_type(n)
        rng = np.random.default_rng(seed)
        losses = []
        if novel_beta < 0 or not 0 <= drop_rate <= 1:
            raise ValueError("Invalid Round 5 training switch")
        for a,b in blocks:
            if a >= train:
                break
            i,j,cutoff = u[a:b],v[a:b],times[a]
            samples = (mixed_alternatives(history, i, j, cutoff, rng, pool=negative_pool) if mixed
                       else (matched_alternatives(history, i, j, cutoff, rng, negatives),))
            sizes = [len(rows) for rows, _ in samples]
            counts += sizes
            if any(sizes):
                positive_rows = np.unique(np.concatenate([rows for rows, _ in samples]))
                pair_positive = pair_inputs(history,i[positive_rows],j[positive_rows],cutoff,device)
                if drop_rate > 0:
                    pair_positive = drop_familiarity(pair_positive, torch.rand(len(pair_positive[2]), device=device) < drop_rate)
                    dropped_blocks += 1
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                    pos = model(*pair_positive)
                    negative_loss = []
                    for rows, bad in samples:
                        if not len(rows):
                            continue
                        pair_negative = pair_inputs(history,i[rows],bad,cutoff,device)
                        if drop_rate > 0:
                            pair_negative = drop_familiarity(
                                pair_negative, torch.rand(len(pair_negative[2]), device=device) < drop_rate)
                        negative_loss.append(F.softplus(model(*pair_negative)).mean())
                    loss = F.softplus(-pos).mean() + sum(negative_loss) / len(negative_loss)
                    if mixed and novel_beta > 0:
                        novel_rows, novel_nodes = novel_matched_alternatives(
                            history, i, j, cutoff, rng, 1)
                        novel_rows_total += len(novel_rows)
                        if len(novel_rows):
                            pair_novel_positive = pair_inputs(
                                history,i[novel_rows],j[novel_rows],cutoff,device)
                            pair_novel_negative = pair_inputs(
                                history,i[novel_rows],novel_nodes,cutoff,device)
                            if drop_rate > 0:
                                mask = torch.rand(len(novel_rows), device=device) < drop_rate
                                pair_novel_positive = drop_familiarity(pair_novel_positive, mask)
                                pair_novel_negative = drop_familiarity(pair_novel_negative, mask)
                            loss = loss + novel_beta * F.softplus(
                                model(*pair_novel_negative) - model(*pair_novel_positive)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                active_rows += len(positive_rows)
            history.commit(i,j,times[b-1],empty_attributes[a:b])
        if not losses or not np.isfinite(losses).all():
            raise RuntimeError("Causal pair training had no finite, admissible objective")
        if score_conditioned is not None:
            model.conditioned = bool(score_conditioned)
        model.eval()
    state = state_type(n) if model else None
    types = (np.arange(n) > u.max()).astype(np.int64) if bipartite else np.zeros(n,dtype=np.int64)
    shift = BehaviorShift(n, types) if include_shift else None
    scored = []
    def collect(ids,i,j,cutoff):
        nodes = np.r_[i,j] if edge_query else i
        s, valid = shift.read(nodes,cutoff) if shift else (np.zeros(len(nodes)), np.zeros(len(nodes), dtype=bool))
        if edge_query:
            k = len(i)
            both = valid[:k].astype(int) + valid[k:]
            s, valid = (s[:k] + s[k:])/np.maximum(1,both), both > 0
        p = np.zeros(len(i))
        a = np.zeros(len(i),dtype=bool)
        if model:
            a = (state.count[i].sum(1)>0) & (state.count[j].sum(1)>0)
            if a.any():
                with torch.no_grad(), torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                    p[a] = F.softplus(-model(*pair_inputs(state,i[a],j[a],cutoff,device))).cpu().numpy()
        scored.append(pd.DataFrame(dict(event_id=np.asarray(ids),pair=p,shift=s,a_pair=a,a_shift=valid)))

    for a,b in blocks:
        cutoff = times[a]
        collect(events.event_id.iloc[a:b],u[a:b],v[a:b],cutoff)
        q = groups.get(cutoff)
        if q is not None:
            collect(q.event_id,qu[q.index],qv[q.index],cutoff)
        if state:
            state.commit(u[a:b],v[a:b],times[b-1],empty_attributes[a:b])
        if shift:
            shift.commit(u[a:b],v[a:b],times[b-1])
    return pd.concat(scored,ignore_index=True), {
        "pair_active_train_rows":active_rows, "pair_train_loss":float(np.mean(losses)) if model else None,
        "pair_negative_counts": dict(zip(pools[negative_pool] if mixed else ("matched",), counts.tolist())),
        "negative_pool": negative_pool, "use_direct_prefix": bool(use_direct_prefix),
        "conditioned_attention": bool(conditioned_attention),
        "mask_explicit_history": bool(mask_explicit_history),
        "novel_beta": novel_beta, "novel_train_rows": int(novel_rows_total),
        "familiarity_dropout": drop_rate, "dropped_blocks": int(dropped_blocks),
        "score_conditioned": None if score_conditioned is None else bool(score_conditioned),
        "peak_vram_allocated_gib":torch.cuda.max_memory_allocated()/2**30 if device.type=="cuda" else 0.,
        "peak_vram_reserved_gib":torch.cuda.max_memory_reserved()/2**30 if device.type=="cuda" else 0.,
    }


def fuse(base, residual, train_ids, *, pair_weight, shift_weight):
    rows = base.merge(residual,on="event_id",how="left",validate="one_to_one")
    if rows[["a_pair","a_shift"]].isna().any().any():
        raise ValueError("Frozen scores and new views have incompatible keys")
    train = rows.event_id.isin(train_ids)
    original = rows.final_score.to_numpy(dtype=float)
    scale = max(1e-6,float(np.quantile(original[train],.75)-np.quantile(original[train],.25)))
    standardized = {}
    calibration = {}
    for channel in ("pair","shift"):
        values, active = rows[channel].to_numpy(), rows[f"a_{channel}"].to_numpy(dtype=bool)
        eligible = values[train.to_numpy() & active]
        limits = np.quantile(eligible,(.5,.9)) if len(eligible) else (0,0)
        bounded = np.clip((values-limits[0])/max(1e-6,limits[1]-limits[0]),0,1)
        standardized[channel] = np.where(active,bounded,0.)
        calibration[channel] = {"median":float(limits[0]),"p90":float(limits[1]),"observations":len(eligible)}
    a = original + scale * pair_weight * standardized["pair"]
    b = original + scale * shift_weight * standardized["shift"]
    return {"anchor":original, "pair_only":a, "shift_only":b, "both":a+(b-original)}, calibration
