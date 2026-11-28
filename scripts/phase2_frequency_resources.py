"""Measure the fixed CPU frequency reference through the common validation interface."""
from __future__ import annotations

import time

import pandas as pd
import psutil
import numpy as np

from scripts.evaluate_cp02 import sha256
from scripts.phase2_formal_evaluation import frequency
from scripts.phase2a_baselines import TRACKS
from scripts.phase2a_evaluation import evaluate, validation_context
from scripts.phase2a_source import PROJECT, ROOT, load_json
from src.utils.atomic_state import write_json


def run():
    stored = load_json(ROOT / "causal_frequency_recency.json")
    metrics = []
    for task,key in zip(TRACKS,("reddit","bitcoin_otc","uci_message")):
        p = ROOT / task / "seed42" / "causal_frequency"
        p.mkdir(exist_ok=True,parents=True)
        context=validation_context(task,outcomes=False)
        events,train,queries,*_=context
        q=pd.concat(list(queries.values()),ignore_index=True) if queries else pd.DataFrame(columns=["score_time","event_id","user_id"])
        start=time.perf_counter()
        memory_start=psutil.virtual_memory()
        scores=frequency(events,q,train)
        elapsed=time.perf_counter()-start
        memory_end=psutil.virtual_memory()
        peak=max((m.total-m.available)/2**30 for m in (memory_start,memory_end))
        output=p / "scores.parquet"
        if not output.exists():
            scores.to_parquet(output,index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(output),scores)
        measures=evaluate(scores,validation_context(task))
        row=measures["uniform"] if queries else measures["val"]
        if not np.allclose([row["auroc"],row["ap"]],stored[key],atol=1e-12,rtol=1e-12):
            raise ValueError(f"Frequency baseline did not reproduce the known result for {task}")
        stamp=sha256(output)
        write_json(p/"score_freeze.json",{"sha256":stamp})
        info={"task":task,"model":"因果频次","seed":None,"split":"validation","metrics":measures,
              "scores":output.relative_to(PROJECT).as_posix(),"scores_sha256":stamp,
              "peak_vram_allocated_gib":0.0,"peak_vram_reserved_gib":0.0,"epoch_seconds":None,
              "seconds":elapsed,"peak_ram_gib":peak,"inference_events_per_second":len(scores)/elapsed,
              "nvidia_smi_process_vram_gib":None,"nvidia_smi_status":"cpu_only",
              "timing_scope":"Includes label-free prefix replay; RAM sampled at start/end."}
        write_json(p/"metrics.json",info)
        metrics.append(info)
        print(task,row["auroc"],row["ap"],flush=True)
    return metrics


if __name__=="__main__":
    run()
