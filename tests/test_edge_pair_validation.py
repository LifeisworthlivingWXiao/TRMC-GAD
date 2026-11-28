from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import torch
from src.data.phase2_protocol import topology_events
from scripts.run_mvp import run_edge_validation

@pytest.fixture(scope="module")
def sensitivity_runs():
    folder=Path("data/bitcoin_otc")
    m=json.loads((folder/"dataset_manifest.json").read_text())
    train=m["split_metadata"]["train_count"]
    ev=topology_events("bitcoin_otc",folder/m["file"],m["split_metadata"]["val_ts_range"][1]).iloc[train-512:train+512].reset_index(drop=True)
    window=ev.iloc[:768]
    dest=np.unique(window.item_id)
    offset=window.user_id.nunique()
    candidates=dest[np.array([398,260,261,262,264,265])-offset]
    row=ev.iloc[512]
    assert row.event_id==24914 and candidates[0]==row.item_id
    q=pd.DataFrame(dict(event_id=np.arange(90000,90006),user_id=int(row.user_id),item_id=candidates,timestamp=row.timestamp,score_time=row.timestamp))
    trace_a=[];trace_b=[]
    a=run_edge_validation(ev,q.iloc[:0],512,torch.device("cpu"),trace=trace_a)
    b=run_edge_validation(ev,q,512,torch.device("cpu"),trace=trace_b)
    return a,b,trace_a,trace_b

def test_edge_pair_destination_sensitivity(sensitivity_runs):
    _,b,_,_=sensitivity_runs
    s=b[b.split=="query"].final_score.to_numpy()
    assert np.ptp(s)>1e-4
    print("real destination and five alternatives",s)

def test_edge_pair_inference_no_history_pollution(sensitivity_runs):
    a,b,left,right=sensitivity_runs
    pd.testing.assert_frame_equal(a,b[b.split!="query"].reset_index(drop=True))
    assert len(left)==len(right)>=4
    for x,y in zip(left,right):
        for k in x: np.testing.assert_array_equal(x[k],y[k])

def test_bitcoin_otc_edge_pair_no_rating_leakage(tmp_path):
    tables=[]
    for role,rating in [("a",-10),("b",10)]:
        path=tmp_path/role
        path.write_text(f"1,2,{rating},10\n2,4,{rating},20\n")
        tables.append(topology_events("bitcoin_otc",path,30))
    pd.testing.assert_frame_equal(*tables)
    with pytest.raises(ValueError,match="endpoint features"):
        run_edge_validation(tables[0].assign(label=1),pd.DataFrame(),1,torch.device("cpu"))

def test_uci_test_injection_tables_integrity():
    import hashlib
    folder=Path("data/uci_message")
    manifest=json.loads((folder/"dataset_manifest.json").read_text())
    events=topology_events("uci_message",folder/manifest["file"],float("inf"))
    pairs=set(zip(events.user_id,events.item_id))
    start=manifest["split_metadata"]["test_ts_range"][0]
    for ratio in (.01,.05,.10):
        path=Path(f"outputs/mvp_v1.3/phase2_val_ablation/uci_message_test_{ratio:.2f}.csv")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==path.with_suffix(".sha256").read_text().strip()
        q=pd.read_csv(path)
        assert q.score_time.min()>=start and q.event_id.is_unique
        assert len(q)==round(ratio*manifest["split_metadata"]["test_count"])
        for cutoff, group in q.groupby("score_time"):
            prior=events[events.timestamp<cutoff]
            assert set(group.user_id)|set(group.item_id)<=set(prior.user_id)|set(prior.item_id)
            assert not pairs.intersection(zip(group.user_id,group.item_id))
