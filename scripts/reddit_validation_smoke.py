"""Prepare the sealed Reddit prefix, launch native isolated M4, then evaluate validation."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
import yaml

from scripts.windows_appcontainer import appcontainer_identity, launch_worker
from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from src.data.wikipedia import build_pre_event_bundle

OUT = Path("outputs/mvp_v1.3/phase2_smoke/reddit_state_change").resolve()


def worker(stage):
    from scripts.windows_appcontainer import worker_appcontainer_sid
    from scripts.run_mvp import run_single_experiment
    job = json.loads((stage/"job.json").read_text())
    denial = check_file_boundary(job["protected"])
    if worker_appcontainer_sid() != job["sid"] or set(denial.values()) != {"access_denied"}:
        raise PermissionError(denial)
    Path("isolation.json").write_text(json.dumps(denial))
    cfg = yaml.safe_load((stage/"config.yaml").read_text())
    data = np.load(stage/"features.npy", mmap_mode="r")
    keys = pd.read_parquet(stage/"keys.parquet")
    bundle, _, _ = build_pre_event_bundle(
        keys.user_id.to_numpy(), keys.item_id.to_numpy(), keys.timestamp.to_numpy(),
        keys.event_id.to_numpy(), data, None, Path("metadata"), cfg["data"]["datasets"][0], (.7,.15,.15),
        True, stage/"features.npy", "JODIE", "post-interaction state", 256,
        validation_prefix=job["split"])
    run_single_experiment(bundle, "M4", cfg, Path("run"))


def main():
    root = Path.cwd()
    stage = OUT/"input"
    stage.mkdir(parents=True,exist_ok=True)
    src = root/"data/reddit/reddit.csv"
    split = json.loads(src.with_name("dataset_manifest.json").read_text())["split_metadata"]
    n = split["train_count"]+split["val_count"]
    with src.open("rb") as f:
        f.readline()
        width = len(f.readline().split(b","))
    cols = [0,1,2,*range(4,width)]
    mapped = np.lib.format.open_memmap(stage/"features.npy",mode="w+",dtype="float32",shape=(n,width-4))
    keys = []
    pos = 0
    for chunk in pd.read_csv(src,skiprows=1,header=None,names=range(width),usecols=cols,
                            nrows=n,chunksize=4096):
        mapped[pos:pos+len(chunk)] = chunk.iloc[:,3:].to_numpy(dtype=np.float32)
        keys.append(chunk.iloc[:,:3].copy())
        pos += len(chunk)
    assert pos == n
    del mapped
    keys = pd.concat(keys,ignore_index=True).rename(columns={0:"user_id",1:"item_id",2:"timestamp"})
    keys["event_id"] = keys.index
    keys.to_parquet(stage/"keys.parquet",index=False)
    cfg = yaml.safe_load(Path("configs/mvp_4060_v1.3.yaml").read_text(encoding="utf8"))
    cfg.update(validation_only=True,phase="reddit_val_smoke")
    cfg["data"]["datasets"]=["reddit"]
    cfg["train"]["max_epochs"]=1
    (stage/"config.yaml").write_text(yaml.safe_dump(cfg))
    (stage/"job.json").write_text(json.dumps(dict(split=split,sid=appcontainer_identity(),protected={"raw_reddit":str(src)})))
    entry=stage/"entry.py"
    entry.write_text(f"import sys\nsys.path.insert(0,{str(root)!r})\nfrom scripts.reddit_validation_smoke import worker\nfrom pathlib import Path\nworker(Path({str(stage)!r}))\n")
    launch=launch_worker(root,stage,entry,timeout_ms=7200000)
    (OUT/"launch.json").write_text(json.dumps(launch,indent=2))
    work=Path(launch["work_dir"])
    for name in ["worker_stdout.log","worker_stderr.log","system_ram.csv","isolation.json"]:
        if (work/name).exists(): shutil.copy2(work/name,OUT/name)
    if launch["exit_code"] or launch["stop_reason"]: raise RuntimeError(launch)
    shutil.copytree(work/"run",OUT/"run")
    evaluate(src,stage,split,width)


def evaluate(src,stage,split,width):
    from sklearn.metrics import average_precision_score, roc_auc_score
    scores=OUT/"run/scores.parquet"
    (OUT/"score_freeze.json").write_text(json.dumps({"sha256":sha256(scores)}))
    df=pd.read_parquet(scores,filters=[("split","=","val")]).sort_values("event_id")
    start=split["train_count"]
    raw=pd.read_csv(src,header=None,skiprows=1+start,nrows=split["val_count"],names=range(width),usecols=[0,2,3])
    assert np.array_equal(df.event_id,np.arange(start,start+len(raw)))
    assert np.array_equal(df.node_id,"u_"+raw[0].astype(str)) and np.array_equal(df.timestamp,raw[2])
    y=raw[3].to_numpy()
    assert set(y)=={0,1} and np.isfinite(df.final_score).all()
    temporal=df.loc[df.aT>0,"raw_sT"]
    report=dict(train_rows=start,val_rows=len(df),pos=int(y.sum()),ap=average_precision_score(y,df.final_score),
                auroc=roc_auc_score(y,df.final_score),class_median=[float(df.final_score[y==i].median()) for i in (0,1)],
                temporal_mad=float((temporal-temporal.median()).abs().median()))
    (OUT/"validation.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__": main()


