"""Measure destination activity confounding with a separately frozen paired UCI control."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import evaluate, lock_keys
from scripts.phase2a_source import PROJECT, ROOT, launch, load_json, stage_entry
from scripts.phase2a_uci import MATCHED, UNIFORM, load_queries, uci_inputs, build_diagnosis
from scripts.windows_appcontainer import appcontainer_identity
from src.data.base_temporal import pre_event_block_ranges
from src.utils.atomic_state import write_json

CSV = ROOT / "uci_message_val_dual_matched_0.05.csv"
COUNT_BINS = (1,2,4,8,16,32,64,128,256,512)
GAP_BINS = (60,300,1800,7200,86400,604800)


def match_destinations(events, prefix, anchor_choices, *, id_base):
    anchors = prefix.set_index("event_id",drop=False).loc[anchor_choices.anchor_event_id]
    anchors = anchors.assign(score_time=anchor_choices.score_time.to_numpy())
    groups = dict(iter(anchors.groupby("score_time")))
    rng = np.random.default_rng(2026)
    num_nodes = int(max(events.user_id.max(), events.item_id.max()))+1
    all_edges = events.groupby("user_id").item_id.agg(set).to_dict()
    counts = np.zeros(num_nodes,dtype=np.int64)
    previous = np.zeros(num_nodes)
    placed = []
    missing = {"unseen_original_destination":0,"no_legal_destination_in_matching_bin":0}
    groups_seen = 0
    times = prefix.timestamp.to_numpy()
    for a,b in pre_event_block_ranges(times,prefix.split.to_numpy(),256):
        cutoff = times[a]
        if cutoff in groups:
            seen = np.flatnonzero(counts)
            count_bins = np.searchsorted(COUNT_BINS,counts,side="right")
            gap_bins = np.searchsorted(GAP_BINS,cutoff-previous,side="right")
            for row in groups[cutoff].itertuples():
                groups_seen += 1
                u,v = int(row.user_id),int(row.item_id)
                if counts[v] == 0:
                    missing["unseen_original_destination"] += 1
                    continue
                in_bucket = seen[(count_bins[seen]==count_bins[v]) & (gap_bins[seen]==gap_bins[v])]
                legal = sorted(set(in_bucket).difference(all_edges.get(u,set()),{u}))
                if not legal:
                    missing["no_legal_destination_in_matching_bin"] += 1
                    continue
                dst = int(rng.choice(legal))
                placed.append((id_base+len(placed),u,dst,row.timestamp,cutoff,int(row.event_id),
                               int(count_bins[v]),int(gap_bins[v])))
        u,v = (prefix[col].iloc[a:b].to_numpy() for col in ("user_id","item_id"))
        both = np.r_[u,v]
        np.add.at(counts,both,1)
        previous[both]=times[b-1]
    if groups_seen != len(anchors):
        raise ValueError("Anchor alignment mismatch")
    fields = ["event_id","user_id","item_id","timestamp","score_time","anchor_event_id",
              "destination_count_bin","destination_gap_bin"]
    queries = pd.DataFrame(placed,columns=fields)
    return queries, missing


def diagnostics():
    events, split = uci_inputs()
    n = split["train_count"]
    prefix = events.iloc[:n+split["val_count"]]
    anchor_choices = load_queries(MATCHED)
    queries, missing = match_destinations(events, lock_keys(prefix,n), anchor_choices, id_base=5*len(events))
    frozen = queries.to_csv(index=False).encode("utf8")
    if CSV.exists():
        if CSV.read_bytes()!=frozen:
            raise ValueError("Dual-Matched queries differ from frozen table")
    else:
        with CSV.open("xb") as file:
            file.write(frozen)
        CSV.with_suffix(".sha256").write_text(hashlib.sha256(frozen).hexdigest()+"\n",encoding="ascii")
    matched = load_queries(CSV)
    assert len(matched)>0
    stats = build_diagnosis(prefix,load_queries(UNIFORM),matched,n)
    stats = stats.set_index("event_id",verify_integrity=True)
    covariates=["source_prior_events","source_gap_seconds","destination_prior_events","destination_gap_seconds"]
    real = stats.loc[matched.anchor_event_id]
    fake = stats.loc[matched.event_id]
    assert np.array_equal(real.final_score.to_numpy(),fake.final_score.to_numpy())
    record = {"requested":len(anchors),"matched":len(queries),"match_rate":len(queries)/len(anchors),
              "omissions":missing,"seed":2026,"query_table_sha256":sha256(CSV),
              "destination_count_bins":COUNT_BINS,"destination_gap_bins_seconds":GAP_BINS,
              "source_matched_exactly":True,"frequency_pair_tie_rate":1.0,
              "paired_medians":{name:{col:float(frame[col].median()) for col in covariates}
                                 for name,frame in (("real",real),("dual_matched",fake))}}
    write_json(ROOT/"uci_dual_matched_diagnosis.json",record)
    return prefix,queries,n,record


def run():
    prefix,q,n,record = diagnostics()
    target = ROOT/"uci_dual_matched"
    stage = target/"input"
    stage.mkdir(exist_ok=True,parents=True)
    if (target/"metrics.json").is_file():
        print(load_json(target/"metrics.json"))
        return
    field_q=q[["event_id","user_id","item_id","timestamp","score_time"]]
    prefix.to_parquet(stage/"events.parquet",index=False)
    field_q.to_parquet(stage/"queries.parquet",index=False)
    p=PROJECT/"data/uci_message/CollegeMsg.txt.gz"
    write_json(stage/"job.json",{"modes":["M4"],"seed":42,"epochs":1,"sid":appcontainer_identity(),"train_count":n,
                                 "protected":{"raw_source":str(p)}})
    stage_entry(stage,"scripts.phase2a_edge","worker")
    app,work = launch(stage,target,timeout_ms=900_000)
    origin=work/"runs/M4"
    if sha256(origin/"scores.parquet")!=load_json(origin/"completion.json")["scores_sha256"]:
        raise ValueError("Incomplete dual-matched scores")
    if not (target/"scores.parquet").exists():
        shutil.copy2(origin/"scores.parquet",target/"scores.parquet")
    digest=sha256(target/"scores.parquet")
    scores=pd.read_parquet(target/"scores.parquet")
    counts=pd.concat([prefix.user_id.iloc[:n],prefix.item_id.iloc[:n]]).value_counts()
    # Evaluate this independent cohort using the same exact event scorer. A
    # zero-row Uniform cohort is unnecessary, so identify it as matched here.
    measures=evaluate(scores,(lock_keys(prefix,n),n,{"source_matched":q},counts,counts))
    result={"task":"uci_message_injected","model":"M4","diagnostic":"dual_matched","seed":42,
            "scores_sha256":digest,"queries_sha256":record["query_table_sha256"],"metrics":measures,
            "peak_ram":app["peak_sampled_system_ram_gib"]}
    write_json(target/"metrics.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only",action="store_true")
    if parser.parse_args().prepare_only:
        print(diagnostics()[-1])
    else:
        run()
