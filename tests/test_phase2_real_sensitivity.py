from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import yaml
from scripts.phase2_injection import injection_queries
from scripts.run_mvp import _run_neural_epoch
from src.data.phase2_protocol import topology_events
from src.data.wikipedia import build_pre_event_bundle
from src.models.reliability import ReliabilityScaleStats
from src.models.trmc_gad import TRMCGADModel

FOLDER=Path("data/bitcoin_otc")
META=json.loads((FOLDER/"dataset_manifest.json").read_text())
def events():
    return topology_events("bitcoin_otc",FOLDER/META["file"],float("inf"))

def test_destination_node_sensitivity(tmp_path):
    split=META["split_metadata"]
    k=events().iloc[split["train_count"]-512:split["train_count"]+256]
    t=k.timestamp.to_numpy()
    meta=dict(train_count=512,val_count=256,train_ts_range=[t[0],t[511]],val_ts_range=[t[512],t[-1]])
    bundle,_,_=build_pre_event_bundle(k.user_id.to_numpy(),k.item_id.to_numpy(),t,k.event_id.to_numpy(),
        np.empty((len(k),0)),None,tmp_path,"btc",(.7,.15,.15),True,FOLDER/META["file"],"SNAP","rating",256,validation_prefix=meta)
    model=TRMCGADModel(in_dim=bundle.feature_dim,mode="M4").eval()
    cfg=yaml.safe_load(Path("configs/mvp_4060_v1.3.yaml").read_text())
    block=bundle.val_blocks[0]
    i=next(j for j,u in enumerate(block.node_ids) if u in np.concatenate([b.node_ids for b in bundle.train_blocks]))
    real=block.edge_dst[i]
    choices=[real,*[v for v in np.unique(np.concatenate([b.edge_dst for b in bundle.train_blocks])) if v!=real][:5]]
    scores=[]
    for dst in choices:
        dest=block.edge_dst.copy()
        dest[i]=dst
        blocks=[*bundle.train_blocks,replace(block,edge_dst=dest)]
        replay=replace(bundle,train_blocks=blocks)
        _,frame,_=_run_neural_epoch(model,replay,"train",ReliabilityScaleStats(k0=4.,tau_d=2.,d0=3.),cfg,
            torch.device("cpu"),None,42,0,0,score_repeats=1,collect_raw_scores=True)
        scores.append(frame.loc[frame.event_id==block.event_ids[i],["raw_sS","raw_sA","raw_sT","aS","aA","aT","r_it"]].to_numpy()[0])
    np.testing.assert_array_equal(scores,np.tile(scores[0],(6,1)))
    print("event",block.event_ids[i],"candidates",choices,"fusion inputs",scores[0])

def test_bitcoin_otc_no_rating_leakage(tmp_path):
    paths=[tmp_path/"a.csv",tmp_path/"b.csv"]
    for path,rating in zip(paths,[-10,10]): path.write_text(f"1,2,{rating},3\n")
    a,b=[topology_events("bitcoin_otc",p,4) for p in paths]
    pd.testing.assert_frame_equal(a,b)
    assert set(a)=={"event_id","user_id","item_id","timestamp"}

def test_injected_edges_do_not_pollute_history():
    e=events()
    before=e.to_numpy(copy=True)
    queries=injection_queries(e,META["split_metadata"],.05)
    assert len(queries)>0
    np.testing.assert_array_equal(e.to_numpy(),before)

def test_injection_strictly_prior_nodes_and_no_collision():
    e=events()
    q=injection_queries(e,META["split_metadata"],.05)
    pairs=set(zip(e.user_id,e.item_id))
    for cutoff,b in q.groupby("score_time"):
        prior=e[e.timestamp<cutoff]
        nodes=set(prior.user_id)|set(prior.item_id)
        assert set(b.user_id)|set(b.item_id)<=nodes
        assert not pairs.intersection(zip(b.user_id,b.item_id))
