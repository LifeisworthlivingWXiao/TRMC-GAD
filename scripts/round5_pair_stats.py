"""Round 5 · E01: causal pair-history and topological statistical baselines.

Strictly validation-only. Statistics are computed from the committed prefix of each
score-time block, so no event ever sees its own block or any future block.

E01_pair_history  = equal-weight novelty fusion of co-occurrence count, bidirectional
                    frequency and recency gap, rank-normalised on training blocks only.
E01_topology      = equal-weight novelty fusion of Common Neighbors, Jaccard and
                    Adamic-Adar, defined only on user-user graphs (UCI, Bitcoin-OTC).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.phase2a_evaluation import lock_keys
from src.utils.atomic_state import write_json

BRANCH = Path(__file__).resolve().parents[1]
R4 = BRANCH / "outputs/mvp_v2.2/residual_rounds/round4"
REF = R4 / "causal_validation"
OUT = BRANCH / "outputs/mvp_v2.2/round5/e01"

TASKS = {
    "uci_message_injected": {
        "events": REF / "seed42/input/events.parquet",
        "meta": REF / "seed42/input/job.json",
        "meta_key": "train_count",
        "queries": REF / "queries/queries.parquet",
        "labels": {"uniform": "uci_message_injected_uniform_labels.parquet",
                   "source_matched": "uci_message_injected_source_matched_labels.parquet",
                   "dual_matched": "uci_message_injected_dual_matched_paired_labels.parquet",
                   "dual_matched_novel": "uci_message_injected_dual_matched_novel_paired_labels.parquet"},
        "graph": "user-user",
    },
    "bitcoin_otc_real": {
        "events": REF / "source_inputs/bitcoin_otc_real/events.parquet",
        "meta": REF / "source_inputs/bitcoin_otc_real/receipt.json",
        "meta_key": "train_count",
        "queries": REF / "source_inputs/bitcoin_otc_real/queries.parquet",
        "labels": {"val": "bitcoin_otc_real_val_labels.parquet"},
        "graph": "user-user",
    },
    "reddit_state_change": {
        "events": REF / "source_inputs/reddit_state_change/events.parquet",
        "meta": REF / "source_inputs/reddit_state_change/receipt.json",
        "meta_key": "train_count",
        "queries": REF / "source_inputs/reddit_state_change/queries.parquet",
        "labels": {"val": "reddit_state_change_val_labels.parquet"},
        "graph": "bipartite",
    },
}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pct(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ordered = np.sort(reference)
    if not len(ordered) or not np.isfinite(ordered).all():
        raise ValueError("Training calibration reference is empty or non-finite")
    return (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / (2 * len(ordered))


class Replay:
    """Committed-prefix state: directed pair counts, recency, undirected adjacency."""

    def __init__(self) -> None:
        self.directed: dict[tuple[int, int], list] = {}
        self.last: dict[tuple[int, int], float] = {}
        self.adj: dict[int, set] = {}
        self.origin: float | None = None

    def raw(self, u: int, v: int, st: float, topology: bool) -> tuple[float, float, float, float, float, float]:
        fwd = self.directed.get((u, v), [0])[0]
        rev = self.directed.get((v, u), [0])[0]
        count = fwd + rev
        bidir = min(fwd, rev)
        seen = max(self.last.get((u, v), -np.inf), self.last.get((v, u), -np.inf))
        gap = 0.0 if not np.isfinite(seen) else max(0.0, st - seen)
        if self.origin is not None and not np.isfinite(seen):
            gap = max(0.0, st - self.origin)
        cn = jac = aa = 0.0
        if topology:
            a, b = self.adj.get(u), self.adj.get(v)
            if a and b:
                inter = a & b
                cn = float(len(inter))
                if cn:
                    jac = cn / (len(a) + len(b) - cn)
                    aa = float(sum(1.0 / math.log1p(len(self.adj[w])) for w in inter))
        return (math.log1p(count), math.log1p(bidir), math.log1p(max(0.0, gap)), cn, jac, aa)

    def commit(self, u: int, v: int, ts: float) -> None:
        if self.origin is None or ts < self.origin:
            self.origin = ts
        self.directed.setdefault((u, v), [0])[0] += 1
        self.last[(u, v)] = ts
        self.adj.setdefault(u, set()).add(v)
        self.adj.setdefault(v, set()).add(u)


def replay_task(task: str, spec: dict) -> tuple[pd.DataFrame, dict]:
    meta = json.loads(spec["meta"].read_text(encoding="utf-8"))
    train = int(meta[spec["meta_key"]])
    events = pd.read_parquet(spec["events"])[["event_id", "user_id", "item_id", "timestamp"]]
    keys = lock_keys(events, train)
    if len(keys) != len(events):
        raise ValueError("lock_keys changed row count")
    topology = spec["graph"] == "user-user"
    queries = pd.read_parquet(spec["queries"])[["event_id", "user_id", "item_id", "score_time"]] \
        if spec["queries"].exists() else pd.DataFrame(columns=["event_id", "user_id", "item_id", "score_time"])
    qgroups = {st: frame for st, frame in queries.groupby("score_time", sort=False)} if len(queries) else {}

    state = Replay()
    fit: dict[str, list] = {k: [] for k in ("n_hist", "n_bidir", "gap_log", "cn", "jac", "aa")}
    rows = []
    blocks = list(keys.groupby("score_time", sort=False))
    started = time.perf_counter()
    for index, (st, block) in enumerate(blocks):
        is_train = bool((block.split == "train").all())
        u = block.user_id.to_numpy()
        v = block.item_id.to_numpy()
        eid = block.event_id.to_numpy()
        if is_train:
            for a, b in zip(u, v):
                values = state.raw(a, b, st, topology)
                for name, value in zip(("n_hist", "n_bidir", "gap_log", "cn", "jac", "aa"), values):
                    fit[name].append(value)
        else:
            for i, (a, b) in enumerate(zip(u, v)):
                rows.append((eid[i], *state.raw(a, b, st, topology), "val", st))
            group = qgroups.get(st)
            if group is not None:
                for row in group.itertuples(index=False):
                    rows.append((row.event_id, *state.raw(row.user_id, row.item_id, st, topology), "query", st))
        for a, b, ts in zip(u, v, block.timestamp.to_numpy()):
            state.commit(int(a), int(b), float(ts))
        if index % 200 == 0:
            print(f"  {task} block {index}/{len(blocks)} rows={len(rows)} "
                  f"elapsed={time.perf_counter() - started:.0f}s", flush=True)
    frame = pd.DataFrame(rows, columns=["event_id", "n_hist", "n_bidir", "gap_log", "cn", "jac", "aa", "kind", "score_time"])
    return frame, fit


def fuse(frame: pd.DataFrame, fit: dict, topology: bool) -> pd.DataFrame:
    out = frame.copy()
    out["E01_pair_history"] = (
        pct(out.gap_log.to_numpy(), np.asarray(fit["gap_log"]))
        + (1.0 - pct(out.n_hist.to_numpy(), np.asarray(fit["n_hist"])))
        + (1.0 - pct(out.n_bidir.to_numpy(), np.asarray(fit["n_bidir"])))
    ) / 3.0
    if topology:
        out["E01_topology"] = (
            (1.0 - pct(out.cn.to_numpy(), np.asarray(fit["cn"])))
            + (1.0 - pct(out.jac.to_numpy(), np.asarray(fit["jac"])))
            + (1.0 - pct(out.aa.to_numpy(), np.asarray(fit["aa"])))
        ) / 3.0
        out["E01_pair_plus_topology"] = (out["E01_pair_history"] + out["E01_topology"]) / 2.0
    return out


def grade(labels: pd.DataFrame, scores: pd.DataFrame, model: str) -> dict:
    joined = labels.merge(scores[["event_id", model]], on="event_id", validate="one_to_one", how="left")
    if joined[model].isna().any():
        raise ValueError(f"Missing E01 score for cohort rows: {model}")
    y = joined.target.to_numpy()
    value = joined[model].to_numpy()
    return {"auroc": float(roc_auc_score(y, value)), "ap": float(average_precision_score(y, value)),
            "rows": int(len(y)), "positives": int(y.sum())}


def selftest() -> None:
    """Causality guard: appending a future block must not change earlier scores."""
    def framed(rows, splits, cutoff):
        return pd.DataFrame(rows).assign(split=splits, score_time=cutoff)

    keys = pd.concat([
        framed({"event_id": [0, 1, 2], "user_id": [1, 2, 3], "item_id": [2, 3, 1], "timestamp": [0, 0, 0]},
               ["train"] * 3, 0),
        framed({"event_id": [3, 4, 5], "user_id": [1, 2, 1], "item_id": [2, 3, 3], "timestamp": [10, 10, 10]},
               ["train"] * 3, 10),
        framed({"event_id": [6, 7, 8], "user_id": [3, 4, 1], "item_id": [1, 1, 2], "timestamp": [20, 20, 20]},
               ["val"] * 3, 20),
    ], ignore_index=True)
    future = framed({"event_id": [9, 10, 11], "user_id": [1, 2, 3], "item_id": [2, 3, 1],
                     "timestamp": [100, 100, 100]}, ["train"] * 3, 100)

    def run(table: pd.DataFrame) -> dict:
        state = Replay()
        scores = {}
        for st, block in table.groupby("score_time", sort=False):
            for row in block.itertuples(index=False):
                if row.split == "val":
                    scores[row.event_id] = state.raw(row.user_id, row.item_id, st, True)
            for row in block.itertuples(index=False):
                state.commit(row.user_id, row.item_id, row.timestamp)
        return scores

    early, late = run(keys), run(pd.concat([keys, future], ignore_index=True))
    assert early == {key: late[key] for key in early}, "Future block changed earlier scores"
    print("selftest ok", early)


def main() -> None:
    if "--selftest" in sys.argv:
        selftest()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, artifacts, timing = [], [], {}
    for task, spec in TASKS.items():
        print(f"E01 replay {task}", flush=True)
        started = time.perf_counter()
        frame, fit = replay_task(task, spec)
        topology = spec["graph"] == "user-user"
        scored = fuse(frame, fit, topology)
        path = OUT / f"{task}_e01_scores.parquet"
        scored.drop(columns=["score_time"]).to_parquet(path, index=False)
        artifacts.append({"task": task, "path": path.name, "sha256": sha(path),
                          "rows": int(len(scored)), "queries": int((scored.kind == "query").sum()),
                          "graph": spec["graph"]})
        models = ["E01_pair_history"] + (["E01_topology", "E01_pair_plus_topology"] if topology else [])
        for cohort, name in spec["labels"].items():
            labels = pd.read_parquet(REF / "aligned" / name)
            for model in models:
                metrics.append({"task": task, "cohort": cohort, "model": model, **grade(labels, scored, model)})
        timing[task] = round(time.perf_counter() - started, 1)
        print(f"  done {task} in {timing[task]}s; topology={topology}", flush=True)
    frame = pd.DataFrame(metrics)
    write_json(OUT / "e01_metrics.json", {"split": "validation", "models": sorted(frame.model.unique()),
                                          "rows": metrics, "artifacts": artifacts, "seconds": timing})
    write_json(OUT / "receipt.json", {"step": "E01", "validation_only": True,
                                      "test_access": False, "metrics_sha256": sha(OUT / "e01_metrics.json"),
                                      "artifacts": artifacts})
    print(frame.pivot_table(index=["task", "cohort"], columns="model", values="auroc").round(4).to_string())
    print(frame.pivot_table(index=["task", "cohort"], columns="model", values="ap").round(4).to_string())


if __name__ == "__main__":
    main()
