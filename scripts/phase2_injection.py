"""Prepare immutable validation queries separately from the real history stream."""
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from src.data.base_temporal import pre_event_block_ranges
from src.data.phase2_protocol import topology_events


def injection_queries(events, split, ratio, seed=2026, *, split_name="val"):
    rng=np.random.default_rng(seed)
    pairs=set(zip(events.user_id,events.item_id))
    n=split["train_count"]
    val_end=n+split["val_count"]
    if split_name not in {"val","test"}:
        raise ValueError(split_name)
    first=n if split_name=="val" else val_end
    stop=val_end if split_name=="val" else val_end+split["test_count"]
    prefix=events.iloc[:stop]
    blocks=list(pre_event_block_ranges(prefix.timestamp.to_numpy(),np.where(np.arange(stop)<n,"train",np.where(np.arange(stop)<val_end,"val","test")),256))
    indices=rng.choice(np.arange(first,stop),size=round(ratio*(stop-first)),replace=False)
    chosen=set(indices.tolist())
    seen=set()
    rows=[]
    for a,b in blocks:
        block=prefix.iloc[a:b]
        targets=sorted(seen)
        for i in sorted(chosen.intersection(range(a,b))):
            for attempt in range(10000):
                u,v=map(int,rng.choice(targets,2,replace=False))
                if (u,v) not in pairs: break
            else: raise RuntimeError("No eligible unseen pair")
            rows.append((len(events)+(len(events) if split_name=="test" else 0)+len(rows),u,v,prefix.timestamp.iloc[i],prefix.timestamp.iloc[a]))
        seen.update(block.user_id)
        seen.update(block.item_id)
    return pd.DataFrame(rows,columns=["event_id","user_id","item_id","timestamp","score_time"])


if __name__=="__main__":
    root=Path("outputs/mvp_v1.3/phase2_smoke")
    for name in ["uci_message","bitcoin_otc"]:
        folder=Path("data")/name
        m=json.loads((folder/"dataset_manifest.json").read_text())
        events=topology_events(name,folder/m["file"],float("inf")).reset_index(drop=True)
        for rate in [.01,.05,.1]:
            table=injection_queries(events,m["split_metadata"],rate)
            p=root/f"{name}_val_{rate}.csv"
            table.to_csv(p,index=False,mode="x")
            p.with_suffix(".sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest())
