"""Fixed UCI validation sensitivity matrix. Each setting has its own score receipt."""
from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import evaluate, lock_keys, validation_context
from scripts.phase2a_source import PROJECT, V1_BASE, V2_ROOT, launch, load_json, stage_entry
from scripts.phase2a_uci import MATCHED, UNIFORM, load_queries, source_matched_queries, uci_inputs
from scripts.windows_appcontainer import appcontainer_identity
from src.utils.atomic_state import write_json

TASK = "uci_message_injected"
SENS = V2_ROOT / "sensitivity"


def designs():
    for (short, long), alpha in product(((1,4),(2,8),(4,16)),(.3,.5,.7)):
        yield "windows", f"w{short}-{long}_alpha{alpha}", {"short_window":short,"med_window":long,"alpha_short":alpha}, .05
    for rows,k in product((64,128,256,512),(1,4,8)):
        yield "blocks", f"b{rows}_k{k}", {"block_rows":rows,"neighbors":k}, .05
    for tau,mask in product((.1,.2,.5),(.15,.30,.50)):
        yield "temperature_mask", f"tau{tau}_mask{mask}", {"temperature":tau,"mask_ratio":mask}, .05
    for ratio in (.01,.05,.10):
        yield "injection_rate", f"rate{ratio}", {}, ratio


def run(on_tick=None):
    SENS.mkdir(parents=True, exist_ok=True)
    stream, split = uci_inputs()
    n = split["train_count"]
    events = stream.iloc[:n+split["val_count"]]
    folder = PROJECT / "data/uci_message"
    manifest = load_json(folder / "dataset_manifest.json")
    counts = pd.concat([events.user_id.iloc[:n],events.item_id.iloc[:n]]).value_counts()
    summaries = []
    for family, tag, config, ratio in designs():
        target = SENS / tag
        stamp = target / "metrics.json"
        if stamp.is_file():
            existing = load_json(stamp)
            if sha256(PROJECT / existing["scores"]) != existing["scores_sha256"]:
                raise ValueError(f"Frozen sensitivity scores changed: {tag}")
            summaries.append(existing)
            continue
        stage = target / "input"
        stage.mkdir(exist_ok=True, parents=True)
        uniform = load_queries(V1_BASE / "phase2_smoke" / f"uci_message_val_{ratio}.csv")
        matched = load_queries(MATCHED) if ratio == .05 else source_matched_queries(stream,split,ratio)
        if not np.array_equal(uniform.timestamp,matched.timestamp):
            raise ValueError("Sensitivity anchors differ")
        # The anchor timestamp, injection ratio and chosen endpoints remain fixed
        # across block sizes. The cutoff moves to match the new atomic timeline.
        keys = lock_keys(events, n, block_rows=config.get("block_rows",256))
        mapping = keys.iloc[n:].drop_duplicates("timestamp").set_index("timestamp").score_time
        cohorts = {kind: table.assign(score_time=table.timestamp.map(mapping))
                   for kind,table in (("uniform",uniform),("source_matched",matched))}
        for table in cohorts.values():
            # Smaller blocks can only move the cutoff after the original one.
            # For larger blocks additionally validate candidate visibility before
            # scoring. Regenerate only the destinations that are no longer legal.
            if config.get("block_rows",256) > 256:
                endpoints = set(zip(stream.user_id,stream.item_id))
                anchor = keys.set_index("event_id")
                rng = np.random.default_rng(2026)
                for index,event in table.iterrows():
                    old = events.loc[events.timestamp < event.score_time]
                    seen = set(old.user_id) | set(old.item_id)
                    u,v = int(event.user_id),int(event.item_id)
                    if "anchor_event_id" not in table and u not in seen:
                        eligible = sorted(seen - {v})
                        u = int(rng.choice(eligible))
                        table.at[index,"user_id"] = u
                    if v not in seen or (u,v) in endpoints:
                        allowed = sorted(node for node in seen if node != u and (u,node) not in endpoints)
                        table.at[index,"item_id"] = int(rng.choice(allowed))
        combined = pd.concat([q.drop(columns=["anchor_event_id"],errors="ignore").assign(variant=k)
                              for k,q in cohorts.items()],ignore_index=True)
        events.to_parquet(stage / "events.parquet",index=False)
        combined.to_parquet(stage / "queries.parquet",index=False)
        write_json(stage / "job.json",{"seed":42,"epochs":1,"modes":["M4"],"sid":appcontainer_identity(),
                                      "train_count":n,"protected":{"raw":str(folder/manifest["file"])},
                                      "protocol":{"reliability_q75":True,"decoupled_inference":True,**config}})
        stage_entry(stage,"scripts.phase2a_edge","worker")
        result, work = launch(stage,target,timeout_ms=900_000,on_tick=on_tick)
        run_path = work / "runs/M4"
        scores = pd.read_parquet(run_path / "scores.parquet")
        dest = target / "scores.parquet"
        if not dest.exists():
            import shutil
            shutil.copy2(run_path / "scores.parquet",dest)
        digest = sha256(dest)
        if digest != load_json(run_path / "completion.json")["scores_sha256"]:
            raise ValueError(f"Score verification failed for {tag}")
        record = {"family":family,"setting":tag,"config":config,"ratio":ratio,
                  "scores_sha256":digest,"scores":dest.relative_to(PROJECT).as_posix(),
                  "queries_sha256":sha256(stage/"queries.parquet"),
                  "peak_ram_gib":result["peak_sampled_system_ram_gib"],
                  "metrics":evaluate(scores,(keys,n,cohorts,counts,counts))}
        write_json(stamp,record)
        summaries.append(record)
    write_json(SENS / "sensitivity_results.json",summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    opts = parser.parse_args()
    if opts.dry_run:
        for row in designs():
            print(row)
    else:
        run()


if __name__=="__main__":
    main()
