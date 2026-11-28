from pathlib import Path
import gc,gzip,shutil,json
import numpy as np
import pandas as pd
import torch,yaml
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.windows_appcontainer import launch_worker,appcontainer_identity,worker_appcontainer_sid
from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from src.data.phase2_protocol import topology_events
from scripts.run_mvp import run_edge_validation

ROOT=Path("outputs/mvp_v1.3/phase2_smoke").resolve()

def worker(stage):
    job=json.loads((stage/"job.json").read_text())
    if worker_appcontainer_sid()!=job["sid"] or set(check_file_boundary(job["protected"]).values())!={"access_denied"}: raise PermissionError("Isolation")
    if not torch.cuda.is_bf16_supported(): raise RuntimeError("BF16 unavailable")
    scores=run_edge_validation(pd.read_parquet(stage/"events.parquet"),pd.read_parquet(stage/"queries.parquet"),job["train_count"],torch.device("cuda"))
    peak=torch.cuda.max_memory_allocated()/2**30
    if peak>6.3: raise RuntimeError("GPU allocated budget exceeded")
    scores.to_parquet("scores.parquet",index=False)
    Path("gpu.json").write_text(json.dumps({"peak_allocated_gib":peak}))
    del scores
    gc.collect();torch.cuda.empty_cache()

def main(name):
    cfg=yaml.safe_load(Path("configs/phase2_datasets.yaml").read_text(encoding="utf-8-sig"))
    p=Path.cwd(); folder=p/"data"/name
    meta=json.loads((folder/"dataset_manifest.json").read_text())
    src=folder/meta["file"]; split=meta["split_metadata"]
    ev=topology_events(name,src,split["val_ts_range"][1]).reset_index(drop=True)
    rawids=ev.event_id.to_numpy(copy=True)
    ev.event_id=ev.index
    count=split["train_count"]
    assert len(ev)==count+split["val_count"] and ev.timestamp[count]>ev.timestamp[count-1]
    qp=ROOT/f"{name}_val_0.05.csv"
    assert sha256(qp)==qp.with_suffix(".sha256").read_text().strip()
    q=pd.read_csv(qp,float_precision="round_trip")
    out=ROOT/(name+"_pair_v1");stage=out/"input";stage.mkdir(parents=True,exist_ok=True)
    ev.to_parquet(stage/"events.parquet",index=False);q.to_parquet(stage/"queries.parquet",index=False)
    (stage/"job.json").write_text(json.dumps(dict(sid=appcontainer_identity(),protected={"original":str(src)},train_count=count)))
    entry=stage/"entry.py"
    entry.write_text(f"import sys\nsys.path.insert(0,{str(p)!r})\nfrom scripts.phase2_pair_validation import worker,Path\nworker(Path({str(stage)!r}))")
    r=launch_worker(p,stage,entry,timeout_ms=1800000)
    (out/"launch.json").write_text(json.dumps(r,indent=2));w=Path(r["work_dir"])
    for f in ["worker_stderr.log","worker_stdout.log","system_ram.csv","scores.parquet","gpu.json"]:
        if (w/f).exists(): shutil.copy2(w/f,out/f)
    if r["exit_code"] or r["stop_reason"]: raise RuntimeError((out/"worker_stderr.log").read_text()[-2200:])
    f=out/"scores.parquet";(out/"freeze.sha256").write_text(sha256(f))
    scores=pd.read_parquet(f).set_index("event_id",verify_integrity=True)
    assert set(scores.index)==set(ev.event_id)|set(q.event_id)
    counts=pd.concat([ev.user_id[:count],ev.item_id[:count]]).value_counts()
    tr=scores.query("split=='train' and aT>0").raw_sT
    mad=float((tr-tr.median()).abs().median())
    for injected in ([True,False] if name=="bitcoin_otc" else [True]):
        task=name+("_injected" if injected else "_real")
        v=ev.iloc[count:]
        if injected:
            y=np.r_[np.zeros(len(v)),np.ones(len(q))];v=pd.concat([v,q])
        else:
            idx=rawids[count:];wanted=set(idx)
            with gzip.open(src,"rb") as stream:
                ratings={i:int(line.split(b",")[2]) for i,line in enumerate(stream) if i in wanted}
            y=np.array([ratings[i]<0 for i in idx])
        s=scores.loc[v.event_id];warm=(v.user_id.map(counts).fillna(0).to_numpy()>=2)&(v.item_id.map(counts).fillna(0).to_numpy()>=2)
        gates={**cfg["global_protocol"]["val_release_gates"],**cfg["datasets"][task].get("val_release_gates",{})}
        auc=roc_auc_score(y,s.final_score);cov=float(s.aT.mean())
        result=dict(task=task,auroc=auc,ap=average_precision_score(y,s.final_score),warm=roc_auc_score(y[warm],s.final_score[warm]),cold=roc_auc_score(y[~warm],s.final_score[~warm]),coverage=cov,train_mad=mad,ram=r["peak_sampled_system_ram_gib"],passed=bool(auc>gates["min_val_auroc"] and auc>roc_auc_score(y,-s.final_score) and cov>=gates["min_val_temporal_coverage"] and mad>gates["min_train_temporal_mad"]))
        (out/(task+".json")).write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=="__main__":
    for dataset in ("bitcoin_otc","uci_message"): main(dataset)
