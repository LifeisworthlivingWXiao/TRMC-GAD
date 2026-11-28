import json, gzip, shutil
from pathlib import Path
import numpy as np
import yaml,pandas as pd
from scripts.windows_appcontainer import launch_worker,appcontainer_identity
from src.data.phase2_protocol import topology_events
from scripts.evaluate_cp02 import sha256
from sklearn.metrics import roc_auc_score,average_precision_score
def main():
 root=Path.cwd()
 out=root/"outputs/mvp_v1.3/phase2_smoke/bitcoin_otc_real"
 s=out/"input"
 s.mkdir(exist_ok=True,parents=True)
 folder=root/"data/bitcoin_otc"
 manifest=json.loads((folder/"dataset_manifest.json").read_text())
 src=folder/manifest["file"]
 meta=manifest["split_metadata"]
 keys=topology_events("bitcoin_otc",src,meta["val_ts_range"][1]).reset_index(drop=True)
 rawids=keys.event_id.copy()
 keys.event_id=keys.index
 keys.to_parquet(s/"keys.parquet",index=False)
 np.save(s/"features.npy",np.empty((len(keys),0),dtype=np.float32))
 cfg=yaml.safe_load(Path("configs/mvp_4060_v1.3.yaml").read_text())
 cfg.update(validation_only=True,phase="btc_val_smoke")
 cfg["data"]["datasets"]=["bitcoin_otc"]
 cfg["train"]["max_epochs"]=1
 (s/"config.yaml").write_text(yaml.safe_dump(cfg))
 (s/"job.json").write_text(json.dumps(dict(split=meta,sid=appcontainer_identity(),protected={"rating_file":str(src)})))
 entry=s/"entry.py"
 entry.write_text(f"import sys\nsys.path.insert(0,{str(root)!r})\nfrom scripts.reddit_validation_smoke import worker\nfrom pathlib import Path\nworker(Path({str(s)!r}))")
 r=launch_worker(root,s,entry,timeout_ms=1800000)
 (out/"launch.json").write_text(json.dumps(r))
 w=Path(r["work_dir"])
 for n in ["worker_stdout.log","worker_stderr.log","system_ram.csv","isolation.json"]:
  if (w/n).exists(): shutil.copy2(w/n,out/n)
 if r["exit_code"] or r["stop_reason"]: raise RuntimeError(r)
 shutil.copytree(w/"run",out/"run")
 scores=out/"run/scores.parquet"
 (out/"score_freeze.json").write_text(json.dumps({"sha256":sha256(scores)}))
 v=pd.read_parquet(scores,filters=[("split","=","val")]).sort_values("event_id")
 idx=rawids.iloc[v.event_id].tolist()
 wanted=set(idx)
 with gzip.open(src,"rb") as f:
  ratings={i:int(line.split(b",")[2]) for i,line in enumerate(f) if i in wanted}
 y=np.array([ratings[i]<0 for i in idx])
 assert len(v)==meta["val_count"] and np.array_equal(v.timestamp,keys.timestamp.iloc[v.event_id])
 (out/"validation.json").write_text(json.dumps(dict(auroc=roc_auc_score(y,v.final_score),ap=average_precision_score(y,v.final_score),coverage=float(v.aT.mean()))))
if __name__=="__main__": main()
