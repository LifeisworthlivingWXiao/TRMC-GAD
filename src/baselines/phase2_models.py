"""Compact causal ports of six dynamic-graph anomaly scoring methods.

All model inputs are built from topology and legal historical attributes. The ports
retain the indicated core mechanisms, with fixed bounded sampling and train-only
self-supervised objectives where the original protocols require other information.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASELINES = ("ARES", "GeneralDyG", "SLADE", "RustGraph-Causal", "causal-CLDG", "TADDY")
WIDTH = 32
FANOUT = 8


@dataclass
class Context:
    root: torch.Tensor
    neighbors: torch.Tensor
    seen: torch.Tensor
    mask: torch.Tensor

    def past(self, exclude_recent):
        return Context(self.root, self.neighbors, self.seen, self.mask & (
            torch.arange(self.mask.shape[1], device=self.mask.device)[None, :] >= exclude_recent
        ))


def mean_tokens(tokens, mask):
    return (tokens * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)


def distance(a, b):
    return (1 - F.cosine_similarity(a.float(), b.float(), dim=-1)).clamp(min=0)


def reduce_valid(values, valid):
    return (values * valid).sum() / valid.sum().clamp(min=1)


def identity_contrast(a, b, ids, valid):
    a, b = (F.normalize(x.float(), dim=-1) for x in (a, b))
    logits = a @ b.T / 0.2
    allowed = (ids[:, None] != ids[None, :]) & valid[None, :]
    allowed |= torch.eye(len(ids), dtype=torch.bool, device=ids.device)
    logits = logits.masked_fill(~allowed, -1e4)
    return reduce_valid(F.cross_entropy(logits, torch.arange(len(ids), device=ids.device), reduction="none"), valid)


class SageViews(nn.Module):
    """Sparse mean GraphSAGE layers over bounded, historical ego views."""
    def __init__(self, root_dim):
        super().__init__()
        self.root = nn.Linear(root_dim, WIDTH)
        self.peer = nn.Linear(6, WIDTH)
        self.layer1 = nn.Linear(2 * WIDTH, WIDTH)
        self.layer2 = nn.Linear(2 * WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, ctx, span=FANOUT):
        sampled = ctx.neighbors[:, :span]
        mask = ctx.mask[:, :span]
        root = F.gelu(self.root(ctx.root))
        peers = F.gelu(self.peer(sampled))
        aggregate = mean_tokens(peers, mask)
        h = F.gelu(self.layer1(torch.cat((root, aggregate), dim=-1)))
        return self.norm(self.layer2(torch.cat((h, aggregate), dim=-1)))


class HalfSpaceForest:
    """Batch half-space trees with a stationary reference window and raw rarity scores."""
    def __init__(self, seed, depth=6, trees=8):
        self.seed, self.depth, self.trees = seed, depth, trees

    def fit(self, embeddings):
        rng = np.random.default_rng(self.seed)
        self.window = len(embeddings)
        self.feature = np.empty((self.trees, 2**self.depth - 1), dtype=np.int64)
        self.threshold = np.zeros(self.feature.shape, dtype=np.float32)
        lower, upper = np.quantile(embeddings, [0.01, 0.99], axis=0)
        spread = np.maximum(upper - lower, 1e-6)
        for tree in range(self.trees):
            midpoint = lower + rng.uniform(size=len(lower)) * spread
            bounds = [(midpoint - spread, midpoint + spread)]
            for node in range(self.feature.shape[1]):
                lo, hi = bounds[node]
                dim = rng.choice(np.flatnonzero(hi - lo > 0))
                cut = (lo[dim] + hi[dim]) / 2
                self.feature[tree, node], self.threshold[tree, node] = dim, cut
                left, right = hi.copy(), lo.copy()
                left[dim], right[dim] = cut, cut
                bounds.extend([(lo, left), (right, hi)])
        self.counts = np.zeros((self.trees, 2**(self.depth + 1) - 1), dtype=np.int64)
        for level, path in enumerate(self.path(embeddings)):
            for tree in range(self.trees):
                np.add.at(self.counts[tree], path[tree], 1)
        return self

    def path(self, features):
        node = np.zeros((self.trees, len(features)), dtype=np.int64)
        indices = np.arange(self.trees)[:, None]
        yield node
        for _ in range(self.depth):
            dim = self.feature[indices, node]
            node = node * 2 + 1 + (features[np.arange(len(features)), dim] >= self.threshold[indices, node])
            yield node

    def score(self, features):
        mass = np.zeros((self.trees, len(features)), dtype=np.float64)
        active = np.ones(mass.shape, dtype=bool)
        for level, node in enumerate(self.path(features)):
            count = self.counts[np.arange(self.trees)[:, None], node]
            mass += np.where(active, count * 2**level, 0)
            active &= count >= 0.1 * self.window
        return 1.0 - mass.mean(axis=0) / (self.window * (2**(self.depth + 1) - 1))


class Ares(nn.Module):
    """GraphSAGE autoencoder plus node and edge half-space forests."""
    def __init__(self, root_dim):
        super().__init__()
        self.encode = SageViews(root_dim)
        self.decoder = nn.Linear(WIDTH, root_dim)
        self.link = nn.Bilinear(WIDTH, WIDTH, 1)

    def loss(self, source, dest, negative, ids, legal_negative):
        a, b, c = (self.encode(x) for x in (source, dest, negative))
        recon = F.mse_loss(self.decoder(a).float(), source.root)
        recon += F.mse_loss(self.decoder(b).float(), dest.root)
        link = F.softplus(-self.link(a, b).float().flatten())
        corrupt = F.softplus(self.link(a, c).float().flatten())
        return recon + link.mean() + reduce_valid(corrupt, legal_negative)

    def embeddings(self, source, dest):
        a = self.encode(source).float().cpu().numpy()
        b = self.encode(dest).float().cpu().numpy()
        return a, b

    def calibrate(self, source, dest, seed):
        a, b = self.embeddings(source, dest)
        self.node_forest = HalfSpaceForest(seed).fit(np.concatenate((a, b)))
        self.edge_forest = HalfSpaceForest(seed + 1).fit((a + b) / 2)

    def score(self, source, dest):
        a = self.encode(source).float().cpu().numpy()
        score = self.node_forest.score(a)
        if dest is not None:
            b = self.encode(dest).float().cpu().numpy()
            score = (score + self.node_forest.score(b) + self.edge_forest.score((a + b) / 2)) / 3
        return torch.as_tensor(score, device=source.root.device)


class Slade(nn.Module):
    """Temporal memory contrast and masked neighbor-to-memory regeneration."""
    def __init__(self, root_dim):
        super().__init__()
        self.message = nn.Linear(6, WIDTH)
        self.memory = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.query = nn.Parameter(torch.zeros(WIDTH))
        self.generator = nn.Linear(WIDTH, WIDTH)
        self.skip = nn.Linear(root_dim, WIDTH, bias=False)

    def representations(self, ctx):
        token = F.gelu(self.message(ctx.neighbors))
        # The recent list stores newest first. Replay chronological messages and
        # ignore padding, including the older-state read before the final message.
        hidden = torch.zeros((len(token), 1, WIDTH), dtype=token.dtype, device=token.device)
        prev = hidden[:, 0]
        for i in range(FANOUT - 1, -1, -1):
            prev = hidden[:, 0]
            _, step = self.memory(token[:, i:i + 1], hidden.transpose(0, 1).contiguous())
            hidden = torch.where(ctx.mask[:, i, None, None], step.transpose(0, 1), hidden)
        current = hidden[:, 0]
        logits = (token * self.query).sum(-1).masked_fill(~ctx.mask, -1e4)
        attention = torch.softmax(logits.float(), dim=-1).to(token.dtype)
        regenerated = self.generator(((token * ctx.mask[..., None]) * attention[..., None]).sum(dim=1))
        # Include lawful numeric historical observations in the long-term state.
        return current + self.skip(ctx.root), prev, regenerated

    def node_score(self, ctx):
        current, previous, generated = self.representations(ctx)
        two = ctx.mask.sum(dim=1) >= 2
        drift = torch.where(two, distance(current, previous), 0)
        generation = torch.where(ctx.seen, distance(current, generated), 0)
        return (drift + generation) / 4

    def loss(self, source, dest, negative, ids, legal_negative):
        current, previous, generated = self.representations(source)
        enough = source.mask.sum(dim=1) >= 2
        return (identity_contrast(current, previous, ids, enough)
                + identity_contrast(current, generated, ids, source.seen)
                + reduce_valid(distance(current, generated), source.seen))

    def score(self, source, dest):
        result = self.node_score(source)
        return result if dest is None else (result + self.node_score(dest)) / 2


class Cldg(nn.Module):
    """Shared GraphSAGE encoder with identity contrast over nested historical spans."""
    def __init__(self, root_dim):
        super().__init__()
        self.encode = SageViews(root_dim)
        self.proj = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def views(self, ctx):
        # Views cover separately truncated incident histories. The root feature
        # publication time is identical and precedes the decision in both views.
        return tuple(self.proj(self.encode(ctx, width)) for width in (2, 4, 8))

    def node_score(self, ctx):
        a, b, c = self.views(ctx)
        return (distance(a, b) + distance(a, c) + distance(b, c)) / 3

    def loss(self, source, dest, negative, ids, legal_negative):
        a, b, c = self.views(source)
        return (identity_contrast(a, b, ids, source.seen) + identity_contrast(b, c, ids, source.seen)
                + identity_contrast(c, a, ids, source.seen)) / 3

    def score(self, source, dest):
        result = self.node_score(source)
        return result if dest is None else (result + self.node_score(dest)) / 2


class LinkObjective(nn.Module):
    """Binary discrimination on observed training edges and causal corruptions."""
    def loss(self, source, dest, negative, ids, legal_negative):
        positive = self.normality(source, dest)
        negative_score = self.normality(source, negative)
        return F.softplus(-positive).mean() + reduce_valid(F.softplus(negative_score), legal_negative)

    def score(self, source, dest):
        return torch.sigmoid(-self.normality(source, dest))


class RustGraph(LinkObjective):
    """Sparse adjacency reconstruction and historical GraphGRU contrast."""
    def __init__(self, root_dim):
        super().__init__()
        self.sage = SageViews(root_dim)
        self.message = nn.Linear(6, WIDTH)
        self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.link = nn.Bilinear(WIDTH, WIDTH, 1)

    def encode(self, context):
        messages = self.message(context.neighbors) * context.mask[..., None]
        _, memory = self.gru(torch.flip(messages, dims=(1,)), self.sage(context)[None])
        return memory[0]

    def normality(self, source, dest):
        return self.link(self.encode(source), self.encode(dest)).float().flatten()

    def loss(self, source, dest, negative, ids, legal_negative):
        current = self.encode(source)
        past = self.encode(source.past(1))
        return (super().loss(source, dest, negative, ids, legal_negative)
                + identity_contrast(current, past, ids, source.mask.sum(dim=1) >= 2))


def transformer():
    encoder = nn.TransformerEncoderLayer(WIDTH, nhead=4, dim_feedforward=64,
                                         dropout=0, batch_first=True, norm_first=False)
    return nn.TransformerEncoder(encoder, num_layers=1, enable_nested_tensor=False)


class GeneralDyg(LinkObjective):
    """Temporal ego-graph node/interaction message updates followed by temporal attention."""
    def __init__(self, root_dim):
        super().__init__()
        self.root = nn.Linear(root_dim, WIDTH)
        self.tokens = nn.Sequential(nn.Linear(6, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.edge_update = nn.Linear(2 * WIDTH, WIDTH)
        self.node_update = nn.Linear(2 * WIDTH, WIDTH)
        self.attention = transformer()
        self.link = nn.Bilinear(WIDTH, WIDTH, 1)

    def encode(self, ctx):
        root = self.root(ctx.root)
        token = self.tokens(ctx.neighbors)
        messages = F.gelu(self.edge_update(torch.cat((token, root[:, None].expand_as(token)), dim=-1)))
        root = self.node_update(torch.cat((root, mean_tokens(messages, ctx.mask)), dim=-1))
        valid = F.pad(ctx.mask, (1, 0), value=True)
        return self.attention(torch.cat((root[:, None], messages), dim=1),
                              src_key_padding_mask=~valid)[:, 0]

    def normality(self, source, dest):
        return self.link(self.encode(source), self.encode(dest)).float().flatten()


class Taddy(LinkObjective):
    """Joint edge-centered temporal Transformer over ranked historical neighbor tokens."""
    def __init__(self, root_dim):
        super().__init__()
        self.root = nn.Linear(root_dim, WIDTH)
        self.temporal_spatial = nn.Linear(6, WIDTH)
        self.role = nn.Embedding(2, WIDTH)
        self.rank = nn.Embedding(FANOUT + 1, WIDTH)
        self.attention = transformer()
        self.head = nn.Linear(WIDTH, 1)

    def patch(self, ctx, role):
        root = self.root(ctx.root)[:, None]
        nodes = self.temporal_spatial(ctx.neighbors)
        rank = self.rank(torch.arange(FANOUT + 1, device=root.device))
        encoded = torch.cat((root, nodes), dim=1) + rank + self.role.weight[role]
        return encoded, F.pad(ctx.mask, (1, 0), value=True)

    def normality(self, source, dest):
        a, am = self.patch(source, 0)
        b, bm = self.patch(dest, 1)
        mask = torch.cat((am, bm), dim=1)
        tokens = self.attention(torch.cat((a, b), dim=1), src_key_padding_mask=~mask)
        return self.head(mean_tokens(tokens, mask)).float().flatten()


IMPLEMENTATIONS = dict(zip(BASELINES, (Ares, GeneralDyg, Slade, RustGraph, Cldg, Taddy)))
