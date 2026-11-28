"""Train and score a synthetic or user-supplied temporal graph on CPU or CUDA."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.phase4_mathoverflow_matcher import EVENTS, apply_self_loop_policy, query_tables
from src.models.dual_view import replay
from src.utils.metrics import compute_average_precision, compute_auroc


def synthetic_events():
    rng = np.random.default_rng(2026)
    source = rng.integers(0, 64, size=4096)
    target = (source // 16) * 16 + (source % 16 + rng.integers(1, 16, size=len(source))) % 16
    uncommon = rng.random(len(source)) < .08
    target[uncommon] = ((source[uncommon] // 16 + 1) % 4) * 16 + rng.integers(0, 16, uncommon.sum())
    timestamp = 1_000_000 + np.arange(len(source)) * 600
    return pd.DataFrame(dict(event_id=np.arange(len(source)), user_id=source,
                             item_id=target, timestamp=timestamp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="CSV with event_id,user_id,item_id,timestamp")
    parser.add_argument("--train-before", type=int, help="Train on timestamps strictly below this UTC Unix second")
    parser.add_argument("--out", type=Path, default=Path("demo_output"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=("e00", "R1"), default="R1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.input is None) != (args.train_before is None):
        parser.error("--input and --train-before must be provided together")
    if args.out.exists():
        parser.error("--out must be a new directory")
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("CUDA execution requires a BF16-capable GPU and a CUDA build of PyTorch")
    torch.set_num_threads(2)
    raw_events = pd.read_csv(args.input) if args.input else synthetic_events()
    if (list(raw_events.columns) != EVENTS or raw_events.isna().any().any()
            or any(not pd.api.types.is_integer_dtype(raw_events[col]) for col in EVENTS)
            or not raw_events.event_id.is_unique):
        parser.error("Input requires four integer fields in schema order and unique event IDs")
    events = apply_self_loop_policy(raw_events)
    cutoff = args.train_before if args.input else 1_000_000 + 3072 * 600
    train = int(events.timestamp.searchsorted(cutoff))
    tables, _ = query_tables(events, train)
    queries = pd.concat(tables.values(), ignore_index=True)
    if queries.empty:
        parser.error("No eligible comparison queries. Supply a longer history or a larger holdout.")
    scoring_fields = [*EVENTS, "score_time", "variant"]
    scores, run = replay(events, queries[scoring_fields], train, edge_query=True, bipartite=False,
                         device=args.device, seed=args.seed, negatives=2, include_shift=False,
                         pair_encoder="mixed_pair_history", negative_pool="mixed",
                         novel_beta=8 if args.model == "R1" else 0)
    scores = scores.loc[~scores.event_id.isin(events.event_id.iloc[:train]), ["event_id", "pair"]]
    scores = scores.rename(columns={"pair": "final_score"})
    by_id = scores.set_index("event_id", verify_integrity=True).final_score
    metrics = {}
    for name, table in {**tables, "strict_dual_novel": tables["dual_matched"].loc[tables["dual_matched"].strict_dual_novel]}.items():
        if table.empty:
            metrics[name] = {"pairs": 0, "auroc": None, "ap": None}
            continue
        values = by_id.loc[np.r_[table.anchor_event_id, table.event_id]].to_numpy()
        targets = np.repeat([0, 1], len(table))
        metrics[name] = {"pairs": len(table), "auroc": compute_auroc(targets, values),
                         "ap": compute_average_precision(targets, values)}
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(args.out / "scores.csv", index=False)
    summary = {"model": args.model, "seed": args.seed, "device": args.device,
               "synthetic_input": args.input is None, "train_events": train,
               "evaluation_events": len(events) - train, "metrics": metrics, "training": run}
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

