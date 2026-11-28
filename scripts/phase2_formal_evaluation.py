"""Exactly-once evaluation after all Phase-2 formal scores are frozen."""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import summarize
from scripts.phase2a_source import PROJECT, SOURCE_TASKS, load_json
from scripts.run_phase2_5seed_supervisor import FORMAL, RELEASE, Job, matrix, verify_score
from src.data.base_temporal import pre_event_block_ranges
from src.data.phase2_protocol import topology_events
from src.utils.atomic_state import write_json


def load_scoring_context(track):
    stage = FORMAL / "input" / track
    receipt = load_json(stage / "receipt.json")
    if any(sha256(stage / k) != v for k, v in receipt["hashes"].items()):
        raise ValueError(f"{track} shared formal input changed")
    events = pd.read_parquet(stage / "keys.parquet")
    queries = pd.read_parquet(stage / "queries.parquet")
    split = receipt["split"]
    n = split["train_count"]
    boundary = n + split["val_count"]
    times = events.timestamp.to_numpy()
    tags = np.where(np.arange(len(events)) < n, "train",
                    np.where(np.arange(len(events)) < boundary, "val", "test"))
    cutoffs = times.copy()
    for a, b in pre_event_block_ranges(times, tags, 256):
        cutoffs[a:b] = times[a]
    events["score_time"] = cutoffs
    source, dest = events.user_id.iloc[:n], events.item_id.iloc[:n]
    if track == "reddit_state_change":
        counts = source.value_counts(), dest.value_counts()
    else:
        counts = (pd.concat([source, dest]).value_counts(),) * 2
    return receipt, events, queries, counts


def read_native_outcomes(receipt, test):
    from pathlib import Path
    path = Path(receipt["raw"])
    if receipt["name"] == "reddit":
        raw = pd.read_csv(path, header=None, names=range(176), skiprows=int(test.event_id.iloc[0]) + 1,
                          nrows=len(test), usecols=[0,1,2,3])
        if not np.array_equal(raw.iloc[:,:3], test[["user_id","item_id","timestamp"]]):
            raise ValueError("Reddit Test score identity mismatch")
        y = raw[3].to_numpy()
        if not np.isin(y,[0,1]).all():
            raise ValueError("Reddit native state labels are not binary")
        return y
    topo = topology_events("bitcoin_otc", path, float("inf"))
    if not np.array_equal(topo.iloc[-len(test):][["user_id","item_id","timestamp"]], test[["user_id","item_id","timestamp"]]):
        raise ValueError("Bitcoin Test score identity mismatch")
    ids = topo.event_id.iloc[-len(test):].to_numpy()
    wanted = set(ids)
    with gzip.open(path, "rb") as stream:
        ratings = {i:int(line.split(b",")[2]) for i,line in enumerate(stream) if i in wanted}
    return np.array([ratings[i]<0 for i in ids],dtype=int)


def frequency(events, queries, boundary):
    count, last = {}, {}
    output = []
    for cutoff, rows in events.groupby("score_time", sort=False):
        def calc(source):
            if source not in count:
                return 0.0
            return np.log1p(cutoff-last[source])-np.log1p(count[source])
        if int(rows.event_id.iloc[0]) >= boundary:
            output.extend((i,calc(u)) for i,u in zip(rows.event_id,rows.user_id))
            q = queries[queries.score_time == cutoff]
            output.extend((i,calc(u)) for i,u in zip(q.event_id,q.user_id))
        publication = rows.timestamp.iloc[-1]
        for u in rows.user_id:
            count[u] = count.get(u,0)+1
            last[u] = publication
    return pd.DataFrame(output,columns=["event_id","final_score"])


def evaluate():
    gate = load_json(RELEASE)
    if not gate["passed"] or not gate.get("allow_one_time_test"):
        raise PermissionError("Formal evaluation requires passed validation release")
    plan = FORMAL / "plan.json"
    plan_sha = sha256(plan)
    jobs = matrix()
    plan_data = load_json(plan)
    if [vars(job) for job in jobs] != plan_data["jobs"] or sha256(RELEASE) != plan_data["release_sha256"]:
        raise ValueError("Formal matrix differs from frozen plan")
    snapshots = {}
    contexts = {task:load_scoring_context(task) for task in {j.task for j in jobs}}
    for job in jobs:
        frozen = verify_score(job)
        if frozen["plan_sha256"] != plan_sha:
            raise ValueError(f"{job} belongs to another plan")
        data = pd.read_parquet(job.target / "scores.parquet", columns=["event_id","final_score"])
        _, events, queries, _ = contexts[job.task]
        expected = set(events.event_id) | set(queries.event_id)
        test_begin = int(events.event_id.iloc[0]) + contexts[job.task][0]["split"]["train_count"]
        if (not data.event_id.is_unique or not np.isfinite(data.final_score).all()
                or set(data.event_id) not in (expected, {i for i in expected if i>=test_begin})):
            raise ValueError(f"{job} did not freeze every required real and query score")
        snapshots[str(job.target.relative_to(FORMAL))] = frozen["files_sha256"]["scores.parquet"]
    ledger = FORMAL / "test_evaluation_started.json"
    # Validate exact paired IDs before opening any native outcomes.
    uci = "uci_message_injected"
    _, uci_events, uci_queries, _ = contexts[uci]
    pairs = pd.read_parquet(FORMAL / "input" / uci / "dual_pairs.parquet")
    dual_queries = uci_queries.loc[uci_queries.variant == "test_dual_matched"]
    uci_split = contexts[uci][0]["split"]
    start = uci_split["train_count"] + uci_split["val_count"]
    anchors = uci_events.iloc[start:].set_index("event_id", drop=False).loc[pairs.anchor_event_id]
    if (not pairs.anchor_event_id.is_unique or not np.array_equal(pairs.event_id, dual_queries.event_id)
            or not np.array_equal(anchors[["user_id","timestamp","score_time"]],
                                  dual_queries[["user_id","timestamp","score_time"]])):
        raise ValueError("Dual-Matched Test pairs differ from their locked anchors")
    with ledger.open("x", encoding="utf8") as stream:
        import json
        json.dump({"scope":"Phase-2 comparison and ablation, one read per native Test source",
                   "plan_sha256":plan_sha,"scores":snapshots},stream)
    rows = []
    for task, (receipt, events, queries, counts) in contexts.items():
        split = receipt["split"]
        start = split["train_count"] + split["val_count"]
        test = events.iloc[start:]
        q = queries.loc[queries.variant.str.startswith("test_")]
        evaluations = {}
        if task in SOURCE_TASKS:
            evaluations["test"] = (test,read_native_outcomes(receipt,test))
        else:
            for variant, data in q.groupby("variant"):
                real = anchors if variant == "test_dual_matched" else test
                evaluations[variant] = (pd.concat([real,data],ignore_index=True),
                                        np.r_[np.zeros(len(real),dtype=int),np.ones(len(data),dtype=int)])
        model_jobs = [j for j in jobs if j.task == task]
        for job in [*model_jobs,None]:
            if job is None:
                pred = frequency(events,q,start)
                detail = {"model":"causal_frequency","seed":None,"peak_vram_allocated_gib":0.0,
                          "seconds":None,"peak_ram_gib":None}
            else:
                pred = pd.read_parquet(job.target / "scores.parquet")
                resource = job.target / "resource.json"
                stats = load_json(resource) if resource.is_file() else load_json(job.target / "completion.json")
                receipt_run = load_json(job.receipt)
                detail = {"model":job.model,"seed":job.seed,
                          "peak_vram_allocated_gib":stats.get("peak_vram_allocated_gib"),
                          "seconds":stats.get("elapsed_sec",stats.get("seconds",receipt_run["seconds"])),
                          "epoch_seconds":stats.get("epoch_seconds"),
                          "peak_vram_reserved_gib":stats.get("peak_vram_reserved_gib"),
                          "inference_events_per_second":stats.get("inference_events_per_second"),
                          "nvidia_smi_process_vram_gib":receipt_run.get("nvidia_smi_process_vram_gib"),
                          "peak_ram_gib":receipt_run["peak_ram_gib"]}
            pred = pred.set_index("event_id",verify_integrity=True)
            metrics = {variant:summarize(y,pred.loc[key.event_id],key,*counts)
                       for variant,(key,y) in evaluations.items()}
            row = {**detail,"task":task,"split":"test","metrics":metrics}
            rows.append(row)
            if job:
                write_json(job.target / "metrics.json",row)
    write_json(FORMAL / "test_metrics.json",{"rows":rows,"ledger_sha256":sha256(ledger),"plan_sha256":plan_sha})


if __name__=="__main__":
    evaluate()
