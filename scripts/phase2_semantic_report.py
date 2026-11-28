import gzip,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from src.data.phase2_protocol import topology_events
from scripts.evaluate_cp02 import sha256

def collect(task):
    base=Path("outputs/mvp_v1.3/phase2_smoke")/task
    assert json.loads((base/"score_freeze.json").read_text())["sha256"]==sha256(base/"run/scores.parquet")
    s=pd.read_parquet(base/"run/scores.parquet").sort_values("event_id")
    k=pd.read_parquet(base/"input/keys.parquet")
    tr=s[s.split=="train"]
    v=s[s.split=="val"]
    assert set(s.split)=={"train","val"} and np.array_equal(s.event_id,k.event_id)
    assert np.array_equal(s.timestamp,k.timestamp) and np.array_equal(s.node_id,"u_"+k.user_id.astype(str))
    b=len(tr)
    if task=="reddit_state_change":
        p=Path("data/reddit/reddit.csv")
        y=pd.read_csv(p,names=range(176),header=None,skiprows=b+1,nrows=len(v),usecols=[3])[3].to_numpy()
        source_counts=k.user_id[:b].value_counts()
        dest_counts=k.item_id[:b].value_counts()
    else:
        folder=Path("data/bitcoin_otc")
        m=json.loads((folder/"dataset_manifest.json").read_text())
        p=folder/m["file"]
        ids=topology_events("bitcoin_otc",p,k.timestamp.max()).event_id.to_numpy()[b:]
        wanted=set(ids)
        with gzip.open(p,"rb") as f:
            labels={i:int(line.split(b",")[2])<0 for i,line in enumerate(f) if i in wanted}
        y=np.array([labels[i] for i in ids])
        source_counts=dest_counts=pd.concat([k.user_id[:b],k.item_id[:b]]).value_counts()
    warm=(k.user_id[b:].map(source_counts).fillna(0).to_numpy()>=2)&(k.item_id[b:].map(dest_counts).fillna(0).to_numpy()>=2)
    rows={}
    for name,mask in [("overall",np.ones(len(v),bool)),("warm_ge2",warm),("cold_lt2",~warm)]:
        scores=v.final_score.to_numpy()[mask]
        target=y[mask]
        rows[name]=dict(n=len(target),positives=int(target.sum()),auc=roc_auc_score(target,scores) if len(set(target))==2 else None,ap=average_precision_score(target,scores) if target.any() else None)
    t=tr.loc[tr.aT>0,"raw_sT"]
    mad=float((t-t.median()).abs().median())
    a=rows["overall"]["auc"]
    cov=float(v.aT.mean())
    ram=json.loads((base/"launch.json").read_text())["peak_sampled_system_ram_gib"]
    rows.update(train_mad=mad,coverage=cov,peak_ram=ram,negative_auc=roc_auc_score(y,-v.final_score),passed=bool(a>.55 and cov>=.7 and mad>1e-8 and ram<=24))
    (base/"val_gate.json").write_text(json.dumps(rows,indent=2))
    return rows

if __name__=="__main__":
    for task in ("reddit_state_change","bitcoin_otc_real"): print(task,collect(task))
