from collections import deque
import gc
import time
import numpy as np
import pandas as pd
import torch
from src.data.base_temporal import pre_event_block_ranges
from src.models.reliability import (
    CausalNegativeQueue, HistoryRingBuffer, apply_robust_softplus, fit_reliability_scales,
    fit_robust_channel_norm, fit_train_reliability_reference, fuse_scores_availability,
)
from src.models.trmc_gad import TRMCGADModel

class EdgeState:
    """Homogeneous node identities; counts, last peer and embeddings from committed real blocks."""
    def __init__(self,n, *, neighbors=8, max_history=8, structural=False, compact=False, attributes=None):
        self.links = [set() for _ in range(n)] if structural else None
        # ``attributes`` is an event-aligned post-interaction state table: row k describes
        # the pair scored at event k, so it may only enter node state at commit time (never
        # before the event is observed), which keeps the channel causal.
        self.event_attributes = attributes
        self.node_attr = None if attributes is None else np.zeros((n, attributes.shape[1]), dtype=np.float32)
        if structural:
            rng = np.random.default_rng(42)
            self.identity = np.zeros((n, 16), dtype=np.float32)
            self.identity[np.arange(n), rng.integers(16, size=n)] = rng.choice([-1, 1], size=n)
        self.count=np.zeros((n,2),dtype=np.int64)
        self.peer=np.full(n,-1)
        self.last=np.zeros(n)
        self.hist = HistoryRingBuffer(n, 64, max_history)
        self.negatives = CausalNegativeQueue(max_size=1024, embed_dim=64)
        self.past_peers = None
        self.peer_slots = None
        if neighbors > 1:
            if compact:
                if n > np.iinfo(np.int32).max:
                    raise ValueError("Node identity exceeds compact peer storage")
                self.peer_slots = np.full((n, neighbors), -1, dtype=np.int32)
            else:
                self.past_peers = [deque(maxlen=neighbors) for _ in range(n)]

    def inputs(self,ids,t,device):
        peer=self.peer[ids]
        valid=peer>=0
        if self.peer_slots is not None:
            peers = self.peer_slots[ids]
            target_rows, slots = np.nonzero(peers >= 0)
            selected = peers[target_rows, slots].astype(np.int64)
        elif self.past_peers is None:
            selected, target_rows = peer[valid], np.flatnonzero(valid)
        else:
            entries = [list(self.past_peers[int(node)]) for node in ids]
            selected = np.asarray([node for group in entries for node in group], dtype=np.int64)
            target_rows = np.repeat(np.arange(len(ids)), [len(group) for group in entries])
        nodes=np.r_[ids,selected]
        x=np.column_stack([np.log1p(self.count[nodes]),np.log1p(np.where(self.peer[nodes]>=0,t-self.last[nodes],0))])
        if self.links is not None:
            x = np.column_stack([x, self.identity[nodes] * (self.peer[nodes] >= 0)[:, None]])
        if self.node_attr is not None:
            x = np.column_stack([x, self.node_attr[nodes]])
        edges=np.array([np.arange(len(ids),len(nodes)),target_rows])
        h=self.hist.read_batch(ids,current_timestamp=t)
        return dict(x=torch.as_tensor(x,dtype=torch.float32,device=device),edges=torch.as_tensor(edges,device=device),
                    valid=torch.as_tensor(valid,device=device),**{k:torch.as_tensor(v,device=device) for k,v in h.items()})

    def jaccard_distance(self, u, v):
        result = []
        for a, b in zip(u, v):
            left, right = self.links[a], self.links[b]
            shared = len(left & right)
            union = len(left) + len(right) - shared
            result.append(1 - shared / union if union else 0)
        return result

    def commit(self,u,v,t,out,attribute_rows=None):
        if self.node_attr is not None:
            if attribute_rows is None:
                raise ValueError("A real block must supply its event attribute rows")
            start, stop = attribute_rows
            if not (0 <= start < stop <= len(self.event_attributes) and stop - start == len(u)):
                raise ValueError("Event attribute rows do not match the committed block")
            for node, row in zip(u, self.event_attributes[start:stop], strict=True):
                self.node_attr[node] = row
        if self.links is not None:
            for a, b in zip(u, v):
                self.links[a].add(b)
                self.links[b].add(a)
        ids=np.r_[u,v]
        np.add.at(self.count[:,0],u,1)
        np.add.at(self.count[:,1],v,1)
        self.peer[ids]=np.r_[v,u]
        self.last[ids]=t
        if self.past_peers is not None:
            for left, right in zip(u, v):
                for node, peer in ((left, right), (right, left)):
                    choices = self.past_peers[int(node)]
                    if peer in choices:
                        choices.remove(peer)
                    choices.append(peer)
        if self.peer_slots is not None:
            for left, right in zip(u, v):
                for node, peer in ((left, right), (right, left)):
                    row = self.peer_slots[node]
                    known = row[row != peer]
                    row[:-1] = known[-(len(row) - 1):]
                    row[-1] = peer
        z=torch.cat([out["z_det"],out["dst_z_det"]]).cpu().numpy()
        self.hist.commit_atomic_block(ids,z,self.count[ids].sum(1),t)

        active = out["aT"].detach().cpu().numpy() > 0.5
        if active.any():
            self.negatives.enqueue_atomic_block(
                u[active], out["z_hat_det"].detach().cpu().numpy()[active], t
            )


def pair_history(source, dest):
    """Use the conservative history length, recency and degree of both endpoints."""
    return (np.minimum(source["lengths"], dest["lengths"]),
            np.maximum(source["recency"], dest["recency"]),
            np.minimum(source["mean_degree"], dest["mean_degree"]))


def train_edge_reference(u, v, t, num_nodes, training_blocks, max_len, stats):
    """Reproduce the edge ring's training history with no learned features or labels."""
    history = HistoryRingBuffer(num_nodes, 1, max_len)
    degree = np.zeros(num_nodes, dtype=np.int64)
    observations = []
    for start, stop in training_blocks:
        source, dest = u[start:stop], v[start:stop]
        now = t[start]
        observations.append(np.stack(pair_history(history.read_batch(source, now), history.read_batch(dest, now))))
        endpoints = np.r_[source, dest]
        np.add.at(degree, endpoints, 1)
        history.commit_atomic_block(endpoints, np.zeros((len(endpoints), 1), dtype=np.float32),
                                    degree[endpoints], t[stop - 1])
    return fit_train_reliability_reference(stats, *np.concatenate(observations, axis=1))


def forward_pair(model,state,u,v,t,scales,device,seed):
    a,b=state.inputs(u,t,device),state.inputs(v,t,device)
    queue, identities = state.negatives.get_negatives(t) if model.use_temporal else (None, None)
    neg_vectors = torch.as_tensor(queue, device=device) if queue is not None and queue.size else None
    neg_ids = torch.as_tensor(identities, device=device) if neg_vectors is not None else None
    out = model.forward_microbatch(a["x"],a["edges"],a["valid"][:,None].expand(-1,a["x"].shape[1]).float(),a["valid"],
        torch.as_tensor(u,device=device),a["seq_emb"],a["seq_dt"],a["lengths"],a["recency"],a["mean_degree"],scales,
        neg_queue_zhat=neg_vectors, neg_queue_ids=neg_ids,
        mask_generator=torch.Generator(device="cpu").manual_seed(seed),use_amp_bf16=device.type=="cuda",
        dst_node_ids=torch.as_tensor(v,device=device),dst_inputs={**b,"degree":b["mean_degree"]})
    if state.links is not None:
        distance = torch.as_tensor(state.jaccard_distance(u, v), device=device, dtype=torch.float32)
        out["raw_sS"] = (out["raw_sS"] + distance) * 0.5
    return out

def run_edge_smoke(events,queries,train_count,device,mode="M4",trace=None,*,seed=42,epochs=1,checkpoint=None,
                   split_tags=None, block_rows=256, neighbors=8, short_window=2, med_window=8,
                   alpha_short=0.5, temperature=0.2, mask_ratio=0.30, reliability_q75=False, structural=False,
                   decoupled_inference=False, timing=None, frozen_replay=False, profile=None,
                   reliability_weights=True, attributes=None):
    from src.utils.seed import set_global_seed
    set_global_seed(seed)
    if set(events.columns) != {"event_id","user_id","item_id","timestamp"} or len(events.columns) != 4:
        raise ValueError("Unexpected endpoint features")
    events = events[["event_id","user_id","item_id","timestamp"]] if list(events.columns) != ["event_id","user_id","item_id","timestamp"] else events
    u,v,t=(events[k].to_numpy() for k in ("user_id","item_id","timestamp"))
    n=int(max(max(u),max(v)))+1
    if attributes is not None:
        if attributes.ndim != 2 or len(attributes) != len(events) or attributes.dtype != np.float32:
            raise ValueError("Expected one float32 attribute row per real event")
    if split_tags is None:
        split_tags = np.where(np.arange(len(t)) < train_count, "train", "val")
    if not np.array_equal(np.asarray(split_tags) == "train", np.arange(len(t)) < train_count):
        raise ValueError("Edge training boundary differs")
    blocks=list(pre_event_block_ranges(t,split_tags,block_rows))
    groups={k:b for k,b in queries.groupby("score_time")}
    if not set(groups)<=set(t[a] for a,b in blocks if a>=train_count): raise ValueError("Unknown query cutoff")
    if mode == "M0":
        from src.baselines.phase2_edge_stat import score_stat_edges
        return score_stat_edges(events, groups, blocks, train_count, split_tags=split_tags)
    if epochs < 1:
        raise ValueError("At least one training epoch is required")
    if frozen_replay and (checkpoint is None or not checkpoint.is_file()):
        raise ValueError("Frozen replay requires a completed checkpoint")
    count=np.zeros(n);last=np.zeros(n);degree=np.zeros(n);obs=[]
    for a,b in blocks:
        if a>=train_count: break
        i,j=u[a:b],v[a:b]
        obs.append(np.array([np.minimum(count[i],count[j]),t[a]-np.minimum(last[i],last[j]),np.minimum(degree[i],degree[j])]))
        nodes=np.r_[i,j];count[np.unique(nodes)]+=1;last[nodes]=t[b-1];np.add.at(degree,nodes,1)
    scales=fit_reliability_scales(*np.concatenate(obs,axis=1))
    if mode == "M4" and reliability_q75:
        train_blocks = [(a, b) for a, b in blocks if a < train_count]
        scales = train_edge_reference(u, v, t, n, train_blocks, med_window, scales)
    if profile is not None:
        profile("after_history_reference")
    checkpoint_protocol = (mode, seed, epochs, block_rows, neighbors, short_window, med_window,
                           alpha_short, temperature, mask_ratio, reliability_q75, structural, decoupled_inference,
                           0 if attributes is None else ("committed_event_rows", attributes.shape[1]))
    node_dim = (19 if structural else 3) + (0 if attributes is None else int(attributes.shape[1]))
    model=TRMCGADModel(in_dim=node_dim,mode=mode,short_window=short_window,med_window=med_window,
                        alpha_short=alpha_short,temperature=temperature,mask_ratio=mask_ratio,
                        reliability_weights=reliability_weights).to(device)
    opt=None if frozen_replay else torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    from src.utils.seed import get_rng_state, set_rng_state
    start = 0
    epoch_diagnostics = []
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=frozen_replay)
        if state.get("protocol") != checkpoint_protocol:
            raise ValueError("Edge checkpoint is incompatible with this run")
        model.load_state_dict(state["model"])
        if opt is not None:
            opt.load_state_dict(state["optimizer"])
        set_rng_state(state["rng"])
        start = state["completed_epochs"]
        epoch_diagnostics = state["epoch_diagnostics"]
    epoch_times = [] if not start else list(state.get("epoch_seconds", ()))
    if frozen_replay:
        if start != epochs:
            raise ValueError("Frozen replay cannot train a partial checkpoint")
        del state
    rows=[]
    buffers={}
    cursor=0
    def collect(out,ids,split):
        nonlocal cursor
        values={k:out[k].detach().cpu().numpy() for k in ("raw_sS","raw_sA","raw_sT","aS","aA","aT","r_it")}
        if frozen_replay:
            values.update(event_id=np.asarray(ids), split=np.full(len(ids), split, dtype="U5"))
            for k, col in values.items():
                if k not in buffers:
                    buffers[k]=np.empty(len(events)+len(queries), dtype=col.dtype)
                buffers[k][cursor:cursor+len(ids)]=col
            cursor+=len(ids)
        else:
            f=pd.DataFrame(values)
            f["event_id"]=ids;f["split"]=split;rows.append(f)
    inference_start = None
    num_inference_rows = 0

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for epoch in range(start, epochs + 1):
        sync()
        epoch_started = time.perf_counter()
        training = epoch < epochs
        temporal_losses = []
        gradient_peaks = []
        active_temporal = 0
        queue_peak = 0
        state=EdgeState(n, neighbors=neighbors, max_history=med_window, structural=structural,
                        compact=frozen_replay, attributes=attributes);model.train(training)
        if profile is not None:
            profile("after_history_allocation")
        for a,b in blocks:
            if training and a>=train_count: break
            if not training and a >= train_count:
                if inference_start is None:
                    sync()
                    inference_start = time.perf_counter()
                    if frozen_replay:
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    if profile is not None:
                        profile("validation_start")
                num_inference_rows += b - a
            with torch.set_grad_enabled(training):
                out=forward_pair(model,state,u[a:b],v[a:b],t[a],scales,device,seed+a+(epoch * len(t) if training else 0))
                if training:
                    opt.zero_grad(set_to_none=True)
                    out["loss"].backward()
                    if model.use_temporal:
                        active_temporal += out["stats"]["valid_temporal"]
                        temporal_losses.append(float(out["loss_T"]))
                        grad = [param.grad.detach().abs().amax()
                                for param in model.temporal_gru.parameters() if param.grad is not None]
                        gradient_peaks.append(float(torch.stack(grad).max()) if grad else 0.0)
                    opt.step()
                else:
                    collect(out,events.event_id.iloc[a:b].to_numpy(),str(split_tags[a]))
                    if trace is not None:
                        snapshot = {k: x.cpu().numpy().copy() for k, x in state.inputs(u[a:b], t[a], device).items()}
                        snapshot.update({f"queue_{k}": v for k, v in state.negatives.state_dict().items()
                                         if isinstance(v, np.ndarray)})
                        trace.append(snapshot)
                    q=groups.get(t[a])
                    if q is not None:
                        groups_at_cutoff = (part for _, part in q.groupby("variant", sort=False)) if "variant" in q else (q,)
                        for part in groups_at_cutoff:
                            qo=forward_pair(model,state,part.user_id.to_numpy(),part.item_id.to_numpy(),t[a],scales,device,seed+a)
                            collect(qo,part.event_id.to_numpy(),"query")
                            del qo
                            num_inference_rows += len(part)
            state.commit(u[a:b],v[a:b],t[b-1],out,attribute_rows=(a,b))
            del out
            queue_peak = max(queue_peak, len(state.negatives))
        sync()
        if training:
            epoch_times.append(time.perf_counter() - epoch_started)
            details = {
                "epoch": epoch + 1, "active_temporal_rows": active_temporal, "queue_peak": queue_peak,
                "mean_loss_T": float(np.mean(temporal_losses)) if temporal_losses else 0.0,
                "max_temporal_grad": max(gradient_peaks, default=0.0),
            }
            epoch_diagnostics.append(details)
            if model.use_temporal and (details["mean_loss_T"] <= 0 or details["max_temporal_grad"] <= 0
                                       or not np.isfinite([details["mean_loss_T"], details["max_temporal_grad"]]).all()):
                # Very small synthetic legacy fixtures may have no admissible negatives.
                if checkpoint is not None or active_temporal:
                    raise RuntimeError(f"Inactive temporal training: {details}")
        if training and checkpoint is not None:
            from src.utils.atomic_state import replace_atomic
            temp = checkpoint.with_suffix(".part")
            torch.save({
                "mode": mode, "seed": seed, "epochs": epochs, "completed_epochs": epoch + 1,
                "epoch_seconds": epoch_times, "epoch_diagnostics": epoch_diagnostics,
                "protocol": checkpoint_protocol, "reliability": scales.to_dict(),
                "model": model.state_dict(), "optimizer": opt.state_dict(), "rng": get_rng_state(),
            }, temp)
            replace_atomic(temp, checkpoint)
    if timing is not None:
        elapsed = time.perf_counter() - inference_start
        timing.update(epoch_diagnostics=epoch_diagnostics, reliability=scales.to_dict(),
                      epoch_seconds=float(np.mean(epoch_times)) if epoch_times else None,
                      inference_seconds=elapsed,inference_events_per_second=num_inference_rows/elapsed)
    if frozen_replay:
        if cursor != len(events)+len(queries):
            raise ValueError("Incomplete frozen replay score inventory")
        del state, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if profile is not None:
            profile("after_block_replay")
        df=pd.DataFrame(buffers, copy=False)
    else:
        df=pd.concat(rows,ignore_index=True)
    tr=df[df.split=="train"]
    for c in "SAT":
        stat=fit_robust_channel_norm(tr["raw_s"+c].to_numpy(),tr["a"+c].to_numpy()>0,channel=c)
        df["q"+c]=apply_robust_softplus(df["raw_s"+c].to_numpy(),df["a"+c].to_numpy()>0,stat)
    df["final_score"],_=fuse_scores_availability(*(df[k].to_numpy() for k in ("qS","qA","qT","aS","aA","aT","r_it")),use_reliability=mode=="M4" and not decoupled_inference)
    if not np.isfinite(df.final_score).all(): raise ValueError("Nonfinite fused score")
    return df

