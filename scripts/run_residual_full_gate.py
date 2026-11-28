"""Three-seed validation follow-through for a passing edge-only Round 2."""
from __future__ import annotations

import gc
from collections import defaultdict
import statistics

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES
from scripts.phase2a_source import PROJECT, V2_ROOT, load_json
from scripts.phase2a_evaluation import evaluate
from scripts.report_v2_validation import LockedValidation
from scripts.run_residual_rounds import (
    CONFIG, TASKS, UCI, V21, align, combine, memory_guard, read_arrays, replay_uci,
)
from src.utils.atomic_state import write_json

SEEDS = (42,43,44)
COHORTS = ("val","uniform","source_matched","dual_matched_paired")
CANDIDATE = "M4+Pair"
REFERENCE = "M4-Decoupled"


def val_scores(task, seed, model, boundary, query_ids):
    # Project only label-free scoring columns into the predeclared Val inventory.
    run = V21/"phase2_formal"/"runs"/task/f"seed{seed}"/model
    stamp = load_json(run/"freeze.json")
    path = run/"scores.parquet"
    if stamp["job"] != {"task":task,"seed":seed,"model":model} or sha256(path)!=stamp["files_sha256"]["scores.parquet"]:
        raise ValueError(f"Archived score fingerprint mismatch: {task}/{seed}/{model}")
    target = ds.field("event_id")
    allowed = (target >= 0) & (target < boundary)
    if len(query_ids):
        allowed |= target.isin(query_ids)
    table = ds.dataset(path,format="parquet").to_table(
        columns=["event_id","final_score"],filter=allowed,use_threads=False
    )
    scores=table.to_pandas()
    if not scores.event_id.is_unique or not np.isfinite(scores.final_score).all():
        raise ValueError("Invalid Val projection")
    return scores,stamp["files_sha256"]["scores.parquet"]


def run():
    parent=V2_ROOT/"residual_rounds"
    result=load_json(parent/"round2/result.json")
    if result["gate"]!="PASS" or result["parent"]!="M4-Decoupled":
        raise ValueError("Expected a passed edge-only Round 2")
    out=parent/"round2"/"full_val"
    out.mkdir(exist_ok=True)
    if (out/"metrics.json").exists():
        raise FileExistsError("Full Val matrix already frozen")
    config=load_json(CONFIG)
    raw=[]
    with memory_guard(config) as ram:
        context=LockedValidation()
        for seed in SEEDS:
            path=parent/"round2"/UCI if seed==42 else out/f"seed{seed}"
            receipt=replay_uci(path,2,dict(config,seed=seed))
            residual=read_arrays(path/"pair.parquet",("event_id","pair","a_pair"))
            for task in TASKS:
                edges=task==UCI
                if edges:
                    keys,train=context.keys,context.train
                    query_ids=pd.concat([q.event_id for q in context.queries.values()]).tolist()
                    evaluator=context.edge
                else:
                    source=context.source_tasks(task)
                    keys,train=source[:2]
                    query_ids=[]
                    def evaluator(scores):
                        return evaluate(scores,source)
                for name in ("M4",*BASELINES):
                    scores,digest=val_scores(task,seed,name,len(keys),query_ids)
                    row={"task":task,"seed":seed,"model":REFERENCE if name=="M4" else name,
                         "source_scores_sha256":digest,"metrics":evaluator(scores)}
                    raw.append(row)
                    if name!="M4":
                        continue
                    if edges:
                        ids=scores.event_id.to_numpy()
                        pair=align(ids,residual,"pair")
                        active=align(ids,residual,"a_pair")
                        score,calibration=combine(ids,scores.final_score.to_numpy(),pair,active,train,config["weight"])
                    else:
                        score=scores.final_score.to_numpy().copy()
                        calibration={"available_training":0,"increment_limit":0.}
                    dest=out/f"{task}_seed{seed}.parquet"
                    frozen=scores.assign(final_score=score)
                    if dest.is_file():
                        existing=pd.read_parquet(dest)
                        if not np.array_equal(existing.event_id,frozen.event_id) or not np.array_equal(existing.final_score,frozen.final_score):
                            raise ValueError("Would change a frozen Full Val candidate")
                    else:
                        frozen.to_parquet(dest,index=False)
                    raw.append({"task":task,"seed":seed,"model":CANDIDATE,"source_scores_sha256":digest,
                                "scores_sha256":sha256(dest),"calibration":calibration,
                                "metrics":evaluator(frozen)})
                print(f"seed={seed} {task} complete",flush=True)
                gc.collect()
            write_json(out/f"seed{seed}_worker.json",receipt)
    if ram["sampled_peak_ram_gib"]>=config["max_system_ram_gib"]:
        raise RuntimeError(f"Full Val exceeded RAM budget: {ram}")

    buckets=defaultdict(list)
    for row in raw:
        for cohort,metrics in row["metrics"].items():
            if cohort in COHORTS:
                buckets[row["model"],row["task"],cohort].append(metrics)
    rows=[]
    for (model,task,cohort),metrics in sorted(buckets.items()):
        if len(metrics)!=len(SEEDS):
            raise ValueError("Incomplete seed matrix")
        rows.append({"model":model,"task":task,"cohort":cohort,
                     **{f"{key}_{stat}":fn(x[key] for x in metrics)
                        for key in ("auroc","ap") for stat,fn in
                        (("mean",statistics.mean),("sd",statistics.stdev))}})
    # The deterministic frequency comparator has one pre-existing Val score per cohort.
    old=load_json(V21/"v21_validation.json")
    for row in old["records"]:
        if row["model"]=="Causal frequency":
            for cohort,m in row["metrics"].items():
                if cohort in COHORTS:
                    rows.append(dict(model=row["model"],task=row["task"],cohort=cohort,
                                     auroc_mean=m["auroc"],ap_mean=m["ap"],auroc_sd=0.,ap_sd=0.))
    table=pd.DataFrame(rows)
    if not table.groupby("model").size().eq(5).all():
        raise ValueError("Incomplete five-cohort table")
    averages=table.groupby("model")[["auroc_mean","ap_mean"]].mean()
    ranks={m:1+int((averages[m]>averages.loc[CANDIDATE,m]).sum()) for m in averages.columns}
    gate="PASS" if all(rank==1 for rank in ranks.values()) else "BELOW_LEADERS"
    table.to_csv(out/"standings.csv",index=False)
    write_json(out/"metrics.json",{"seeds":list(SEEDS),"stage":"Val-only","ram":ram,"rows":raw,
                                   "standings":rows,"macro":averages.to_dict("index"),"candidate_ranks":ranks,
                                   "result":gate})
    selection=load_json(parent/"active_candidate.json")
    selection.update(full_val_gate=gate,formal_evaluation_released=False)
    write_json(parent/"active_candidate.json",selection)
    with (PROJECT/"experiment_log.md").open("a",encoding="utf8") as log:
        log.write(f"\n### Round 2 Full Val Gate（42/43/44）\n\n"
                  f"- 五口径宏平均排名 AUROC {ranks['auroc_mean']}、AP {ranks['ap_mean']}。结论 {gate}。\n"
                  f"- 系统 RAM 峰值 {ram['sampled_peak_ram_gib']:.3f} GiB。"
                  "共用冻结正式训练的无标签 Val 评分作为对照，额外训练仅限边对头。\n"
                  "- [完整榜单](outputs/mvp_v2.2/residual_rounds/round2/full_val/standings.csv)\n")
    print(averages.sort_values("ap_mean",ascending=False).to_string())
    print("Full Val Gate:",gate,"RAM",ram["sampled_peak_ram_gib"])


if __name__=="__main__":
    run()
