from pathlib import Path
import gzip,json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from src.data.base_temporal import pre_event_block_ranges
from src.data.phase2_protocol import topology_events
results={}
for name in ["reddit","bitcoin_otc","uci_message"]:
 folder=Path("data")/name
 m=json.loads((folder/"dataset_manifest.json").read_text());sp=m["split_metadata"];n=sp["train_count"];v=sp["val_count"]
 src=folder/m["file"];out=Path("outputs/mvp_v1.3/phase2_smoke")
 if name=="reddit":
  k=pd.read_parquet(out/"reddit_state_change/input/keys.parquet")
  y=pd.read_csv(src,names=range(176),header=None,skiprows=n+1,nrows=v,usecols=[3])[3].to_numpy()
 else:
  k=topology_events(name,src,sp["val_ts_range"][1]).reset_index(drop=True)
  if name=="bitcoin_otc":
   ids=k.event_id.iloc[n:].tolist();wanted=set(ids)
   with gzip.open(src,"rb") as f: labels={i:int(row.split(b",")[2])<0 for i,row in enumerate(f) if i in wanted}
   y=np.array([labels[i] for i in ids])
  else:
   q=pd.read_csv(out/"uci_message_val_0.05.csv",float_precision="round_trip")
   y=np.r_[np.zeros(v),np.ones(len(q))]
 u=k.user_id.to_numpy();t=k.timestamp.to_numpy()
 counts={};last={};score=[];injected={}
 for a,b in pre_event_block_ranges(t,np.where(np.arange(len(t))<n,"train","val"),256):
  def get(i): return np.log1p(max(0,t[a]-last[i]))-np.log1p(counts[i]) if i in last else 0.
  if a>=n:
   score.extend(get(i) for i in u[a:b])
   if name=="uci_message":
    for row in q[q.score_time==t[a]].itertuples(): injected[row.event_id]=get(row.user_id)
  for i in u[a:b]: counts[i]=counts.get(i,0)+1;last[i]=t[b-1]
 if name=="uci_message": score.extend(injected[i] for i in q.event_id)
 results[name]=[roc_auc_score(y,score),average_precision_score(y,score)]
p=Path("outputs/mvp_v1.3/phase2_val_ablation")
(p/"causal_frequency_recency.json").write_text(json.dumps(results,indent=2))
f=p/"baseline_comparison.md"
s=f.read_text(encoding="utf-8-sig").replace("| 因果频次与最近交互基线 | 待跑 | 待跑 | 待跑 |","| 因果频次与最近交互基线 | "+" | ".join(f"{a:.6f} / {b:.6f}" for a,b in results.values())+" |")
f.write_text(s+"\n频次基线固定使用 `log1p(距上次提交秒数) - log1p(已提交源事件数)`。无历史给 0。无需训练，参数未用验证标签拟合。\n",encoding="utf8")
print(results)
