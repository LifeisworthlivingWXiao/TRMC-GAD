"""Strict pre-block event replay for the six clean-room baseline adapters."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.baselines.phase2_models import (
    Ares, Context, FANOUT, IMPLEMENTATIONS, LinkObjective,
)
from src.data.base_temporal import pre_event_block_ranges
from src.utils.atomic_state import replace_atomic
from src.utils.seed import get_rng_state, set_global_seed, set_rng_state

EVENT_FIELDS = ["event_id", "user_id", "item_id", "timestamp"]
QUERY_FIELDS = set(EVENT_FIELDS) | {"score_time", "variant"}


class ResourcePause(RuntimeError):
    """Worker stopped at a recoverable state boundary."""


class PrefixState:
    """One shared bounded read interface and one real-edge-only commit interface."""
    def __init__(self, num_nodes, attribute_size):
        self.count = np.zeros((num_nodes, 2), dtype=np.int64)
        self.last = np.zeros(num_nodes)
        self.attributes = np.zeros((num_nodes, attribute_size), dtype=np.float32)
        self.ego = [deque(maxlen=FANOUT) for _ in range(num_nodes)]
        self.out_neighbors = [set() for _ in range(num_nodes)]
        self.last_out = np.full(num_nodes, -1, dtype=np.int64)

    def read(self, ids, cutoff, device):
        peers = np.zeros((len(ids), FANOUT, 2), dtype=np.int64)
        times = np.zeros((len(ids), FANOUT))
        mask = np.zeros((len(ids), FANOUT), dtype=bool)
        for row, node in enumerate(ids):
            recent = self.ego[node]
            for slot, (peer, time_of_commit, incoming) in enumerate(reversed(recent)):
                peers[row, slot] = peer, incoming
                times[row, slot] = time_of_commit
                mask[row, slot] = True
        if np.any(times[mask] >= cutoff) or np.any(self.last[ids][mask.any(1)] >= cutoff):
            raise RuntimeError("A baseline read an uncommitted or future interaction")
        peer_ids, directions = peers[..., 0], peers[..., 1]
        seen = mask.any(axis=1)
        root = np.column_stack((
            np.log1p(self.count[ids]) / 10, np.log1p(np.where(seen, cutoff - self.last[ids], 0)) / 20,
            np.tanh(self.attributes[ids]),
        ))
        tokens = np.stack((
            np.log1p(self.count[peer_ids, 0]) / 10,
            np.log1p(self.count[peer_ids, 1]) / 10,
            np.log1p(np.where(mask, cutoff - times, 0)) / 20,
            directions,
            np.log1p(np.where(mask, cutoff - self.last[peer_ids], 0)) / 20,
            np.broadcast_to(np.arange(FANOUT) / FANOUT, mask.shape),
        ), axis=-1)
        tokens[~mask] = 0
        return Context(torch.as_tensor(root, device=device, dtype=torch.float32),
                       torch.as_tensor(tokens, device=device, dtype=torch.float32),
                       torch.as_tensor(seen, device=device), torch.as_tensor(mask, device=device))

    def negatives(self, source, dest, rng):
        candidates = np.flatnonzero(self.count[:, 1] > 0)
        sampled = dest.copy()
        valid = np.zeros(len(source), dtype=bool)
        if len(candidates) == 0:
            return sampled, valid
        real = set(zip(source, dest))
        draws = rng.choice(candidates, size=(len(source), 12))
        for row, node in enumerate(source):
            for candidate in draws[row]:
                if candidate != node and candidate not in self.out_neighbors[node] and (node, candidate) not in real:
                    sampled[row], valid[row] = candidate, True
                    break
        return sampled, valid

    def commit(self, source, dest, timestamp, edge_attributes):
        for i, (a, b) in enumerate(zip(source, dest)):
            self.ego[a].append((b, timestamp, 0))
            self.ego[b].append((a, timestamp, 1))
            self.out_neighbors[a].add(b)
            self.last_out[a] = b
            self.attributes[a] = self.attributes[b] = edge_attributes[i]
        np.add.at(self.count[:, 0], source, 1)
        np.add.at(self.count[:, 1], dest, 1)
        self.last[np.r_[source, dest]] = timestamp


def encode_identities(events, queries, bipartite):
    if bipartite:
        if len(queries):
            raise ValueError("Injected edge queries are only staged on the homogeneous graph")
        src, dst = np.unique(events.user_id), np.unique(events.item_id)
        return (np.searchsorted(src, events.user_id), len(src) + np.searchsorted(dst, events.item_id),
                np.empty(0, dtype=int), np.empty(0, dtype=int), len(src) + len(dst))
    universe = np.unique(np.r_[events.user_id, events.item_id])
    q_src, q_dst = (np.searchsorted(universe, queries[col]) for col in ("user_id", "item_id"))
    for encoded, col in ((q_src, "user_id"), (q_dst, "item_id")):
        if (encoded >= len(universe)).any() or not np.array_equal(universe[encoded], queries[col]):
            raise ValueError("Query endpoint unknown to the real stream")
    return (np.searchsorted(universe, events.user_id), np.searchsorted(universe, events.item_id),
            q_src, q_dst, len(universe))


def replay_baseline(
    method, events, queries, train_count, device, *, seed=42, epochs=1,
    edge_attributes=None, scoring_mode="source_node", bipartite=False,
    checkpoint=None, split_tags=None, progress=None, trace=None, pause=None, timing=None,
    frozen_replay=False,
):
    if method not in IMPLEMENTATIONS or epochs < 1:
        raise ValueError("Unknown baseline or invalid training budget")
    if list(events.columns) != EVENT_FIELDS or not events.event_id.is_unique:
        raise ValueError("Baseline model input must contain unique label-free event columns")
    if not set(queries.columns).issubset(QUERY_FIELDS) or not queries.event_id.is_unique:
        raise ValueError("Baseline query fields are not label-free or are duplicated")
    if set(queries.event_id).intersection(events.event_id):
        raise ValueError("Baseline query IDs collide with real events")
    if scoring_mode not in ("source_node", "edge_pair") or (len(queries) and scoring_mode != "edge_pair"):
        raise ValueError("Invalid scoring mode")
    if not 0 < train_count < len(events):
        raise ValueError("Baseline requires nonempty train and validation")
    if edge_attributes is None:
        edge_attributes = np.zeros((len(events), 0), dtype=np.float32)
    if len(edge_attributes) != len(events):
        raise ValueError("Historical attribute row mismatch")

    source, dest, qsrc, qdst, num_nodes = encode_identities(events, queries, bipartite)
    times = events.timestamp.to_numpy()
    if split_tags is None:
        split_tags = np.where(np.arange(len(times)) < train_count, "train", "val")
    elif not np.array_equal(np.asarray(split_tags) == "train", np.arange(len(times)) < train_count):
        raise ValueError("Training split does not match frozen bounds")
    blocks = list(pre_event_block_ranges(times, split_tags, 256))
    groups = dict(iter(queries.reset_index(drop=True).groupby("score_time")))
    query_cutoffs = {times[a] for a, _ in blocks if a >= train_count}
    if not set(groups).issubset(query_cutoffs):
        raise ValueError("Injection query has no legal validation/test block")
    set_global_seed(seed)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported")
    model = IMPLEMENTATIONS[method](3 + edge_attributes.shape[1]).to(device)
    if frozen_replay and (checkpoint is None or not checkpoint.is_file()):
        raise ValueError("Frozen replay requires a completed checkpoint")
    optimizer = None if frozen_replay else torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    first = 0
    next_block = 0
    sampler_state = None
    if checkpoint is not None and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=frozen_replay)
        if tuple(saved["identity"]) != (method, seed, epochs, train_count):
            raise ValueError("Incompatible baseline checkpoint")
        model.load_state_dict(saved["model"])
        if optimizer is not None:
            optimizer.load_state_dict(saved["optimizer"])
        set_rng_state(saved["rng"])
        first = saved["epochs_done"]
        next_block = saved.get("next_block", 0)
        sampler_state = saved.get("sampler_state")
        if frozen_replay and (first != epochs or next_block):
            raise ValueError("Frozen replay cannot train a partial checkpoint")
    # PyTorch 2.4's Transformer fused eval path bypasses BF16 autocast.
    mha = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    def tick(stage, i):
        if progress is not None and (i == 0 or (i + 1) % 128 == 0):
            progress(stage, i)

    def save(epochs_done, block=0, sampler=None):
        if checkpoint is None:
            return
        temp = Path(checkpoint).with_suffix(".part")
        sync()
        torch.save({"epoch_seconds":epoch_times,"partial_epoch_seconds": (previous_partial + time.perf_counter() - epoch_clock) if block else 0,
                    "identity": (method, seed, epochs, train_count), "epochs_done": epochs_done,
                    "next_block": block, "sampler_state": sampler,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": get_rng_state()}, temp)
        replace_atomic(temp, checkpoint)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    epoch_times = []
    if checkpoint is not None and checkpoint.is_file():
        epoch_times = list(saved.get("epoch_seconds", ()))
        previous_partial = saved.get("partial_epoch_seconds", 0)
        if frozen_replay:
            del saved
    else:
        previous_partial = 0
    epoch_clock = time.perf_counter()

    try:
        model.train()
        for epoch in range(first, epochs):
            sync()
            epoch_clock = time.perf_counter()
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
            state = PrefixState(num_nodes, edge_attributes.shape[1])
            resume_block = next_block if epoch == first else 0
            if resume_block:
                rng.bit_generator.state = sampler_state
            for i, (a, b) in enumerate(blocks):
                if a >= train_count:
                    break
                u, v, t = source[a:b], dest[a:b], times[a]
                if i < resume_block:
                    state.commit(u, v, times[b - 1], edge_attributes[a:b])
                    continue
                left = state.read(u, t, device)
                right = corrupt = left
                legal_negative = np.zeros(len(u), dtype=bool)
                if isinstance(model, (LinkObjective, Ares)):
                    sampled, legal_negative = state.negatives(u, v, rng)
                    right = state.read(v, t, device)
                    corrupt = state.read(sampled, t, device)
                with autocast():
                    loss = model.loss(left, right, corrupt, torch.as_tensor(u, device=device),
                                      torch.as_tensor(legal_negative, device=device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{method} non-finite training loss in block {i}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                state.commit(u, v, times[b - 1], edge_attributes[a:b])
                tick("train", i)
                if pause is not None and pause():
                    save(epoch, i + 1, rng.bit_generator.state)
                    raise ResourcePause(f"Saved training checkpoint at epoch={epoch}, block={i + 1}")
            sync()
            epoch_times.append(time.perf_counter()-epoch_clock + (previous_partial if epoch==first else 0))
            save(epoch + 1)

        model.eval()
        state = PrefixState(num_nodes, edge_attributes.shape[1])
        rows = []
        inference_start = None
        with torch.no_grad(), autocast():
            for i, (a, b) in enumerate(blocks):
                u, v, t = source[a:b], dest[a:b], times[a]
                if isinstance(model, Ares) and b == train_count:
                    model.calibrate(state.read(u, t, device), state.read(v, t, device), seed)
                if a >= train_count:
                    if inference_start is None:
                        sync()
                        inference_start = time.perf_counter()
                    left = state.read(u, t, device)
                    if scoring_mode == "edge_pair":
                        right = state.read(v, t, device)
                    elif isinstance(model, LinkObjective):
                        prior = state.last_out[u]
                        right = state.read(np.where(prior >= 0, prior, u), t, device)
                    else:
                        right = None
                    if trace is not None:
                        trace.append((left.root.cpu().numpy().copy(), left.neighbors.cpu().numpy().copy(),
                                      left.mask.cpu().numpy().copy()))
                    score = model.score(left, right).float().cpu().numpy()
                    rows.append(pd.DataFrame({"event_id": events.event_id.iloc[a:b], "final_score": score}))
                    if t in groups:
                        q = groups[t]
                        p, r = qsrc[q.index], qdst[q.index]
                        left_q, right_q = state.read(p, t, device), state.read(r, t, device)
                        score = model.score(left_q, right_q).float().cpu().numpy()
                        rows.append(pd.DataFrame({"event_id": q.event_id, "final_score": score}))
                state.commit(u, v, times[b - 1], edge_attributes[a:b])
                tick("replay", i)
                if pause is not None and pause():
                    raise ResourcePause("Training checkpoint already saved; validation replay may restart")
    finally:
        torch.backends.mha.set_fastpath_enabled(mha)
    sync()
    elapsed = time.perf_counter() - inference_start
    scores = pd.concat(rows, ignore_index=True)
    if timing is not None:
        timing.update(epoch_seconds=float(np.mean(epoch_times)) if epoch_times else None,
                      inference_seconds=elapsed, inference_events_per_second=len(scores)/elapsed)
    if not scores.event_id.is_unique or not np.isfinite(scores.final_score).all():
        raise ValueError(f"{method} emitted duplicate IDs or non-finite predictions")
    return scores
