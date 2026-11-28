"""Two preregistered causal residual rounds on the frozen seed-42 validation window."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import threading
import time
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.cp02_worker import check_file_boundary
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import evaluate, lock_keys, validation_context
from scripts.phase2a_source import PROJECT, V1_BASE, V1_PROJECT, V2_ROOT, SOURCE_TASKS, load_json, stage_entry
from scripts.phase2a_uci import load_queries
from scripts.run_v2_validation import UCI, INPUT_FILES, uci_val_inputs
from scripts.windows_appcontainer import appcontainer_identity, launch_worker, worker_appcontainer_sid
from src.utils.atomic_state import write_json

CONFIG = PROJECT / "configs/residual_rounds.json"
V21 = V1_PROJECT / "branches/v2.1/outputs/mvp_v2.1"
REFERENCE = V1_BASE / "phase2_val_ablation"
TASKS = (*SOURCE_TASKS, UCI)


def ram_gib():
    m = psutil.virtual_memory()
    return (m.total - m.available) / 2**30


def available_gib():
    """Round 5 triad gate: headroom is measured on *available* RAM, never on absolute usage."""
    return psutil.virtual_memory().available / 2**30


@contextmanager
def memory_guard(config):
    released = gc.collect()
    initial = ram_gib()
    floor = float(config.get("available_ram_gib_floor", 2.5))
    deadline = time.monotonic() + 240
    while available_gib() < floor:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Available RAM below the Round 5 floor of {floor} GiB")
        time.sleep(5)
    state = {"before_gc_wait_gib":initial,"preflight_available_gib":available_gib(),
             "sampled_peak_ram_gib":0.,"gc_collected":released}
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            state["sampled_peak_ram_gib"] = max(state["sampled_peak_ram_gib"],ram_gib())
            stop.wait(.15)
    monitor = threading.Thread(target=sample,daemon=True)
    monitor.start()
    try:
        yield state
    finally:
        stop.set()
        monitor.join()


def read_arrays(path, names):
    """Read only requested, scalar columns and retain one compact buffer per field."""
    file = pq.ParquetFile(path)
    out = {n:np.empty(file.metadata.num_rows,dtype=np.int64 if n=="event_id" else np.float32) for n in names}
    pos = 0
    for batch in file.iter_batches(batch_size=16384,columns=list(names),use_threads=False):
        for name,col in zip(names,batch.columns,strict=True):
            out[name][pos:pos+len(batch)] = col.to_numpy(zero_copy_only=False)
        pos += len(batch)
    if pos != file.metadata.num_rows:
        raise ValueError("Incomplete streaming Parquet read")
    return out


def align(receiver, donor, name):
    if not np.array_equal(receiver, donor["event_id"]):
        order = np.argsort(donor["event_id"])
        if len(np.unique(donor["event_id"])) != len(order):
            raise ValueError("Donor event IDs are not unique")
        pos = np.searchsorted(donor["event_id"][order],receiver)
        if (pos >= len(order)).any() or not np.array_equal(donor["event_id"][order[pos]],receiver):
            raise ValueError("No exact event join")
        return donor[name][order[pos]]
    return donor[name]


def combine(ids, anchor, evidence, available, train, weight):
    valid = (available > 0) & (ids < train)
    if not valid.any():
        return anchor.copy(), {"available_training":0,"increment_limit":0.}
    low,high = (float(x) for x in np.quantile(evidence[valid],(.5,.9)))
    central = np.quantile(anchor[ids < train],(.25,.75))
    amplitude = float(weight*max(central[1]-central[0],1e-6))
    residual = np.clip((evidence-low)/max(high-low,1e-6),0,1)
    score = anchor + amplitude*np.where(available > 0,residual,0)
    if not np.array_equal(score[available <= 0],anchor[available <= 0]):
        raise ValueError("Unavailable channel changed anchor scores")
    return score, {"median":low,"p90":high,"available_training":int(valid.sum()),"increment_limit":amplitude}


def checked_path(task, mode):
    folder = REFERENCE / task / "seed42" / mode
    data = load_json(folder/"metrics.json")
    path = V1_PROJECT / data["scores"]
    if sha256(path) != data["scores_sha256"]:
        raise ValueError(f"Archived reference score changed: {task}/{mode}")
    return path


def m4_reference(task):
    row, = [r for r in load_json(V21/"v21_validation.json")["records"] if
            r["task"]==task and r["model"]=="M4" and r.get("reliability")=="q75" and r["epochs"]==1]
    path = V1_PROJECT / row["scores"]
    if sha256(path) != row["scores_sha256"]:
        raise ValueError("Decoupled anchor source is not the frozen validation artifact")
    fields = read_arrays(path,("event_id","qS","qA","qT","aS","aA","aT"))
    score = (fields["aS"]*fields["qS"]+fields["aA"]*fields["qA"]+fields["aT"]*fields["qT"]) / (
             fields["aS"]+fields["aA"]+fields["aT"]+np.float32(1e-8))
    return {"event_id":fields["event_id"],"final_score":score}


def worker(stage):
    import torch
    job=load_json(stage/"job.json")
    denied = check_file_boundary(job["protected"])
    if worker_appcontainer_sid()!=job["sid"] or set(denied.values())!={"access_denied"}:
        raise PermissionError(f"Raw UCI access was not blocked: {denied}")
    if any(sha256(stage/k)!=v for k,v in job["inputs"].items()):
        raise ValueError("Staged input fingerprint mismatch")
    write_json(Path("isolation.json"),denied)
    torch.set_num_threads(2)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")
    torch.cuda.reset_peak_memory_stats()
    p,q=(pd.read_parquet(stage/name) for name in ("events.parquet","queries.parquet"))
    train=job["train_count"]
    seed=job["seed"]
    if job["round"]==1:
        from src.models.edge_smoke import run_edge_smoke
        for mode in ("M1","M2"):
            state=torch.load(stage/f"{mode}.pt",map_location="cpu",weights_only=False)
            if (state["mode"],state["seed"],state["epochs"],state["completed_epochs"])!=(mode,seed,1,1):
                raise ValueError("Expected a completed frozen legacy edge checkpoint")
            # Only the sandbox copy gets the metadata expected by the current reader.
            state["protocol"]=(mode,seed,1,256,1,2,8,.5,.2,.30,False,False,False)
            state["epoch_diagnostics"]=[]
            checkpoint=Path(f"replay_{mode}.pt")
            torch.save(state,checkpoint)
            attrs=run_edge_smoke(p,q,train,torch.device("cuda"),mode=mode,seed=seed,epochs=1,
                                 checkpoint=checkpoint,neighbors=1)
            attrs[["event_id","qS","aS","final_score"]].to_parquet(f"{mode}.parquet",index=False)
            del attrs,state
            gc.collect()
            torch.cuda.empty_cache()
        detail={}
        files=("M1.parquet","M2.parquet")
    else:
        from src.models.dual_view import replay
        encoder = job.get("pair_encoder", "attention")
        options = {"negative_pool": job.get("negative_pool", "mixed"),
                   "use_direct_prefix": job.get("use_direct_prefix", True),
                   "conditioned_attention": job.get("conditioned_attention", True),
                   "mask_explicit_history": job.get("mask_explicit_history", False),
                   "novel_beta": job.get("novel_beta", 0.0),
                   "familiarity_dropout": job.get("familiarity_dropout", 0.0),
                   "score_conditioned": job.get("score_conditioned")}
        data,detail=replay(p,q.drop(columns="variant"),train,edge_query=True,bipartite=False,
                           device="cuda",seed=seed,negatives=job["negatives"],include_shift=False,
                           pair_encoder=encoder, **options)
        if data.a_shift.any() or np.any(data["shift"]):
            raise ValueError("Shift must be disabled in the pair-only worker")
        detail["pair_encoder"] = encoder
        detail.update(options)
        data[["event_id","pair","a_pair"]].to_parquet("pair.parquet",index=False)
        files=("pair.parquet",)
    write_json(Path("worker_receipt.json"),{**detail,
               "allocated_gib":torch.cuda.max_memory_allocated()/2**30,
               "reserved_gib":torch.cuda.max_memory_reserved()/2**30,
               "files_sha256":{name:sha256(Path(name)) for name in files}})


def replay_uci(folder, round_no, config):
    ready=folder/"worker_receipt.json"
    if ready.is_file():
        r=load_json(ready)
        identity=("pair_encoder","negative_pool","use_direct_prefix","conditioned_attention",
                  "mask_explicit_history")
        defaults={"pair_encoder":"attention","negative_pool":"mixed",
                  "use_direct_prefix":True,"conditioned_attention":True,
                  "mask_explicit_history":False}
        if any(r.get(k,defaults[k])!=config.get(k,defaults[k]) for k in identity):
            raise ValueError("Existing UCI worker output used a different encoder or ablation switch")
        if any(sha256(folder/k)!=v for k,v in r["files_sha256"].items()):
            raise ValueError("Previously frozen UCI worker output changed")
        return r
    gc.collect()
    if available_gib() < float(config.get("available_ram_gib_floor", 2.5)):
        raise RuntimeError("Available RAM below the Round 5 floor; UCI worker launch rejected")
    stage=folder/"input"
    stage.mkdir(exist_ok=True,parents=True)
    events,n,tables=uci_val_inputs()
    if len(tables["dual_matched"]) != 433:
        raise ValueError("Unexpected Dual-Matched size")
    events.to_parquet(stage/"events.parquet",index=False)
    narrow=[q[["event_id","user_id","item_id","timestamp","score_time"]].assign(variant=key)
            for key,q in tables.items()]
    pd.concat(narrow,ignore_index=True).to_parquet(stage/"queries.parquet",index=False)
    del events,tables,narrow
    original_hashes={}
    files=["events.parquet","queries.parquet"]
    if round_no==1:
        for mode in ("M1","M2"):
            original=REFERENCE/UCI/"seed42"/mode
            ckpt=original/"last.pt"
            expected=load_json(original/"completion.json")["files_sha256"]["last.pt"]
            if sha256(ckpt)!=expected:
                raise ValueError(f"Frozen legacy checkpoint changed: {mode}")
            shutil.copyfile(ckpt,stage/f"{mode}.pt")
            files.append(f"{mode}.pt")
            original_hashes[mode]=expected
    raw=PROJECT/"data/uci_message"
    raw=raw/load_json(raw/"dataset_manifest.json")["file"]
    write_json(stage/"job.json",{"round":round_no,"seed":config["seed"],"negatives":config["negative_candidates"],
                "pair_encoder":config.get("pair_encoder", "attention"),
                "negative_pool":config.get("negative_pool", "mixed"),
                "use_direct_prefix":config.get("use_direct_prefix", True),
                "conditioned_attention":config.get("conditioned_attention", True),
                "mask_explicit_history":config.get("mask_explicit_history", False),
                "train_count":n,"sid":appcontainer_identity(),"protected":{"raw_uci":str(raw)},
                "inputs":{k:sha256(stage/k) for k in files}})
    stage_entry(stage,"scripts.run_residual_rounds","worker")
    result=launch_worker(PROJECT,stage,stage/"entry.py",timeout_ms=300_000,
                         ram_limit_gib=float(config.get("max_system_ram_gib", 20.0)))
    write_json(folder/"launch.json",result)
    work=Path(result["work_dir"])
    if result["exit_code"] or result["stop_reason"]:
        error=Path(result["logs_dir"])/"worker_stderr.log"
        raise RuntimeError(f"UCI worker failed: {result['stop_reason']} {error.read_text(encoding='utf8',errors='replace')[-2200:]}")
    r=load_json(work/"worker_receipt.json")
    if max(r["allocated_gib"],r["reserved_gib"]) >= 6.3:
        raise RuntimeError("CUDA memory exceeds the loaded budget")
    for path,digest in r["files_sha256"].items():
        if sha256(work/path)!=digest:
            raise ValueError("Transport fingerprint mismatch")
        shutil.copyfile(work/path,folder/path)
    shutil.copyfile(work/"isolation.json",folder/"isolation.json")
    r.update(peak_ram_gib=result["peak_sampled_system_ram_gib"],source_checkpoint_sha256=original_hashes)
    write_json(ready,r)
    return r


def freeze_frame(path, ids, scores):
    frame=pd.DataFrame({"event_id":ids,"final_score":scores})
    if path.is_file():
        current=read_arrays(path,("event_id","final_score"))
        if not np.array_equal(ids,current["event_id"]) or not np.array_equal(scores,current["final_score"]):
            raise ValueError("Existing frozen candidate score differs")
    else:
        frame.to_parquet(path,index=False)
    return sha256(path)


def export_scores(root, round_no, config, prior_status):
    for task in TASKS:
        gc.collect()
        if available_gib() < float(config.get("available_ram_gib_floor", 2.5)):
            raise RuntimeError("Available RAM below the Round 5 floor before scoring")
        folder=root/task
        folder.mkdir(exist_ok=True)
        is_edge=task==UCI
        train=uci_val_inputs()[1] if is_edge else validation_context(task,outcomes=False)[1]
        m4=m4_reference(task)
        if round_no==1:
            if is_edge:
                replay_uci(folder,1,config)
                paths={mode:folder/f"{mode}.parquet" for mode in ("M1","M2")}
                for mode,path in paths.items():
                    original=read_arrays(checked_path(task,mode),("event_id","final_score","qS","aS"))
                    reproduced=read_arrays(path,("event_id","final_score","qS","aS"))
                    for field in ("final_score","qS","aS"):
                        difference=np.max(np.abs(align(original["event_id"],reproduced,field)-original[field]))
                        if difference > 1e-6:
                            raise ValueError(f"{mode} changed the original score/channel {field}: {difference}")
            else:
                paths={mode:checked_path(task,mode) for mode in ("M1","M2")}
            anchor=read_arrays(paths["M1"],("event_id","final_score"))
            view=read_arrays(paths["M2"],("event_id","qS","aS"))
            evidence,available=(align(anchor["event_id"],view,name) for name in ("qS","aS"))
            control=anchor
        else:
            if prior_status=="PASS":
                anchor=read_arrays(root.parent/"round1"/task/"candidate.parquet",("event_id","final_score"))
            else:
                anchor=m4
            control=read_arrays((root.parent/"round1"/task/"anchor.parquet"),("event_id","final_score"))
            if is_edge:
                replay_uci(folder,2,config)
                view=read_arrays(folder/"pair.parquet",("event_id","pair","a_pair"))
                evidence,available=(align(anchor["event_id"],view,name) for name in ("pair","a_pair"))
            else:
                evidence=available=np.zeros(len(anchor["event_id"]),dtype=np.float32)
        scores,cal=combine(anchor["event_id"],anchor["final_score"],evidence,available,train,config["weight"])
        inventories={
            "anchor":freeze_frame(folder/"anchor.parquet",anchor["event_id"],anchor["final_score"]),
            "M1":freeze_frame(folder/"M1_control.parquet",control["event_id"],control["final_score"]),
            "M4":freeze_frame(folder/"M4_control.parquet",m4["event_id"],m4["final_score"]),
            "candidate":freeze_frame(folder/"candidate.parquet",anchor["event_id"],scores),
        }
        write_json(folder/"score_freeze.json",{"sha256":inventories,"calibration":cal})
        del m4,anchor,control,available,evidence,scores
        if is_edge or round_no==1:
            del view
        print(f"Frozen {task} scores, RAM {ram_gib():.2f} GiB",flush=True)


def score_cohort(root, config):
    rows={}
    for task in TASKS:
        folder=root/task
        receipt=load_json(folder/"score_freeze.json")
        files={"anchor":"anchor","M1":"M1_control","M4":"M4_control","candidate":"candidate"}
        frames={}
        for name, stem in files.items():
            path=folder/(stem+".parquet")
            if sha256(path)!=receipt["sha256"][name]:
                raise ValueError("Validation score fingerprint mismatch")
            frames[name] = pd.DataFrame(read_arrays(path,("event_id","final_score")))
        if task==UCI:
            graph,n,tables=uci_val_inputs()
            keys=lock_keys(graph,n)
            counts=pd.concat([keys.user_id.iloc[:n],keys.item_id.iloc[:n]]).value_counts()
            dual=tables["dual_matched"]
            allids=pd.concat([keys.event_id,dual.event_id])
            context=(keys,n,{"source_matched":dual},counts,counts)
            sub={k:d[d.event_id.isin(allids)] for k,d in frames.items()}
            rows[task]={k:evaluate(data,context)["source_matched_paired"] for k,data in sub.items()}
            rows[task]["delta_ci"]=resample_dual(dual,frames["M4"],frames["candidate"],config)
        else:
            context=validation_context(task)
            rows[task]={k:evaluate(data,context)["val"] for k,data in frames.items()}
        gc.collect()
    return rows


def resample_dual(dual, old, new, config):
    ids=pd.concat([dual.anchor_event_id,dual.event_id])
    scores=[v.set_index("event_id").loc[ids,"final_score"].to_numpy().reshape(2,-1) for v in (old,new)]
    blocks=list(dual.groupby("score_time").indices.values())
    rng=np.random.default_rng(config["bootstrap_seed"])
    deltas=[]
    for _ in range(config["bootstrap_repeats"]):
        ix=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        y=np.r_[np.zeros(len(ix)),np.ones(len(ix))]
        a,b=(s[:,ix].ravel() for s in scores)
        deltas.append((roc_auc_score(y,b)-roc_auc_score(y,a),average_precision_score(y,b)-average_precision_score(y,a)))
    q=np.quantile(deltas,(.025,.975),axis=0)
    return {"auroc":q[:,0].tolist(),"ap":q[:,1].tolist(),"blocks":len(blocks)}


def run(round_no):
    config=load_json(CONFIG)
    protocol_hash=sha256(CONFIG)
    out=V2_ROOT/"residual_rounds"
    folder=out/f"round{round_no}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"result.json").is_file():
        raise FileExistsError("Round already frozen")
    prior=load_json(out/"round1/result.json")["gate"] if round_no==2 else None
    with memory_guard(config) as ram:
        export_scores(folder,round_no,config,prior)
        metrics=score_cohort(folder,config)
    worker=load_json(folder/UCI/"worker_receipt.json")
    ram["worker_peak_ram_gib"]=worker["peak_ram_gib"]
    ram["sampled_peak_ram_gib"]=max(ram["sampled_peak_ram_gib"],ram["worker_peak_ram_gib"])
    if ram["sampled_peak_ram_gib"] >= config["max_system_ram_gib"]:
        raise RuntimeError(f"System RAM cap exceeded, evaluation not accepted: {ram}")
    btc=metrics["bitcoin_otc_real"]
    btc_reference=load_json(V2_ROOT/"channel_attribution.json")["bitcoin_otc_real"]["M2_attribute_only"]["ap"]
    real_gate=all(metrics[task]["candidate"][k] >= metrics[task]["M1"][k] for task in SOURCE_TASKS for k in ("auroc","ap"))
    dual=metrics[UCI]
    btc_gate=btc["candidate"]["auroc"]>=config["bitcoin_auroc_floor"] and btc["candidate"]["ap"]>=btc_reference
    if round_no==2:
        btc_gate &= all(btc["candidate"][k]>=btc["anchor"][k] for k in ("auroc","ap"))
    dual_gate=dual["candidate"]["auroc"]>=dual["M4"]["auroc"] and dual["delta_ci"]["ap"][0]>0
    passed=real_gate and btc_gate and dual_gate
    result={"round":round_no,"seed":config["seed"],"protocol_sha256":protocol_hash,"metrics":metrics,"ram":ram,
            "gate":"PASS" if passed else "ROLLBACK","real_ge_m1":real_gate,"dual_gate":dual_gate,
            "btc_gate":btc_gate,"bitcoin_ap_reference":btc_reference,
            "parent":"Round 1" if prior=="PASS" else ("M4-Decoupled" if round_no==2 else "M1")}
    write_json(folder/"result.json",result)
    log = PROJECT/"experiment_log.md"
    with log.open("a",encoding="utf8") as stream:
        stream.write(f"\n## Round {round_no} — {result['gate']}\n\n")
        stream.write(f"- 固定 base {result['parent']}。{'训练期校准 M2 空间残差' if round_no==1 else '仅加入历史边对兼容度，关闭突变项'}。\n")
        stream.write("- 代码 [评分入口](scripts/run_residual_rounds.py)，配置 [固定参数](configs/residual_rounds.json)。\n")
        stream.write(f"- 系统 RAM 峰值 {ram['sampled_peak_ram_gib']:.3f} GiB。Bitcoin 门槛 {btc_gate}，真实图 M1 门槛 {real_gate}，Dual 门槛 {dual_gate}。\n\n")
        stream.write("| 轨 | 底座 AUROC / AP | 本轮 AUROC / AP |\n|---|---:|---:|\n")
        for task,r in metrics.items():
            stream.write(f"| {task} | {r['anchor']['auroc']:.6f} / {r['anchor']['ap']:.8f} | {r['candidate']['auroc']:.6f} / {r['candidate']['ap']:.8f} |\n")
        stream.write(f"\n[完整冻结回执](outputs/mvp_v2.2/residual_rounds/round{round_no}/result.json)\n")
    write_json(out/"active_candidate.json",{
        "active_round":round_no if passed else (1 if prior=="PASS" else None),
        "fallback":"v2.1 M4-Decoupled",
        "last_gate":result["gate"]})
    print(f"Round {round_no}: {result['gate']}, peak RAM {ram['sampled_peak_ram_gib']:.3f} GiB",flush=True)
    for task,record in metrics.items():
        show=[(k,round(record[k]["auroc"],6),round(record[k]["ap"],8)) for k in ("anchor","candidate")]
        print(task,show,flush=True)
    print("Dual paired intervals",dual["delta_ci"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round",type=int,choices=(1,2))
    run(parser.parse_args().round)
