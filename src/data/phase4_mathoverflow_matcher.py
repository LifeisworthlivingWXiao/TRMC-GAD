"""Frozen block-prefix matching for MathOverflow. Queries never enter history."""
from collections import defaultdict
from datetime import datetime, timezone
import math

import numpy as np
import pandas as pd

from src.data.base_temporal import pre_event_block_ranges

CUTOFF = int(datetime(2015, 7, 15, tzinfo=timezone.utc).timestamp())
BLOCK_ROWS = 256
ANCHOR_SEED = 2026
OLD_GAP = (60, 300, 1800, 7200, 86400, 604800)
GAP = (*OLD_GAP, *(86400 * d for d in (30, 90, 180, 365)))
COUNT = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAX_GAP_RATIO = 2.0
COUNT_RELAXATION = (0, 1, 2)
COHORTS = ("uniform", "source_matched", "dual_matched", "legacy_bins")
EVENTS = ["event_id", "user_id", "item_id", "timestamp"]
COLUMNS = [*EVENTS, "score_time", "variant", "anchor_event_id", "strict_dual_novel",
           "relaxation", "anchor_gap_seconds", "candidate_gap_seconds"]


def apply_self_loop_policy(events):
    """Keep physical event IDs and exact duplicate observation rows."""
    return (events.loc[events.user_id != events.item_id, EVENTS]
            .sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True))


def matched_destination(legal, gaps, count_bins, target, boundaries):
    """Widen count bins only, preserving exact gap bin and the pairwise gap cap."""
    target_gap = gaps[target]
    allowed = (np.searchsorted(boundaries, gaps[legal], side="right")
               == np.searchsorted(boundaries, target_gap, side="right"))
    log_distance = np.abs(np.log((gaps[legal] + 60) / (target_gap + 60)))
    allowed &= log_distance <= math.log(MAX_GAP_RATIO)
    distance = np.abs(count_bins[legal] - count_bins[target])
    for radius in COUNT_RELAXATION:
        indices = np.flatnonzero(allowed & (distance <= radius))
        if len(indices):
            index = indices[np.argmin(log_distance[indices])]
            return int(legal[index]), radius
    return None


def query_tables(events, train, *, anchor_ids=None):
    if (list(events.columns) != EVENTS or not events.event_id.is_unique
            or (events.user_id == events.item_id).any() or not 0 < train < len(events)):
        raise ValueError("Expected staged sorted real events without self loops")
    if (events.event_id < 0).any() or (events.event_id >= 1_000_000).any():
        raise ValueError("Physical IDs must be disjoint from query namespaces")
    keys, u, v, t = (events[k].to_numpy() for k in EVENTS)
    node_ids = np.unique(np.r_[u, v])
    ui, vi = np.searchsorted(node_ids, u), np.searchsorted(node_ids, v)
    splits = np.where(np.arange(len(t)) < train, "train", "val")
    streams = np.random.SeedSequence(ANCHOR_SEED).spawn(3)
    anchor_rng, uniform_rng, source_rng = map(np.random.default_rng, streams)
    anchors = (anchor_rng.choice(keys[train:], size=(len(t) - train) // 20, replace=False)
               if anchor_ids is None else np.asarray(anchor_ids))
    chosen = set(anchors.tolist())
    if len(chosen) != len(anchors) or not chosen.issubset(keys[train:]):
        raise ValueError("Expected unique validation anchors")
    count = np.zeros(len(node_ids), dtype=np.int64)
    last = np.zeros(len(node_ids), dtype=np.int64)
    history = defaultdict(set)
    rows = {cohort: [] for cohort in COHORTS}
    for a, b in pre_event_block_ranges(t, splits, BLOCK_ROWS):
        selected = [i for i in range(a, b) if keys[i] in chosen]
        if selected:
            cutoff = t[a]
            present = np.flatnonzero(count)
            gaps = cutoff - last
            if (gaps[present] <= 0).any():
                raise ValueError("Noncausal history state at cutoff")
            bins = np.searchsorted(COUNT, count, side="right")
            for i in selected:
                s, d = int(ui[i]), int(vi[i])
                if not count[s] or not count[d]:
                    continue
                legal = np.asarray([x for x in present if x not in history[s] and x not in (s, d)],
                                   dtype=np.int64)
                if not len(legal):
                    continue
                uniform = None
                for _ in range(4096):
                    x, y = map(int, uniform_rng.choice(present, size=2, replace=False))
                    if y not in history[x] and (x, y) not in ((s, d), (d, s)):
                        uniform = x, y
                        break
                if uniform is None:
                    continue
                candidates = {"uniform": (*uniform, -1),
                              "source_matched": (s, int(source_rng.choice(legal)), -1)}
                for name, boundaries in (("dual_matched", GAP), ("legacy_bins", OLD_GAP)):
                    pick = matched_destination(legal, gaps, bins, d, boundaries)
                    if pick is not None:
                        candidates[name] = (s, *pick)
                for j, name in enumerate(COHORTS, start=1):
                    if name in candidates:
                        x, y, level = candidates[name]
                        rows[name].append((j * 1_000_000 + int(keys[i]), int(node_ids[x]), int(node_ids[y]),
                                           int(t[i]), int(cutoff), name, int(keys[i]),
                                           d not in history[s] and y not in history[x],
                                           level, int(gaps[d]), int(gaps[y])))
        for i in range(a, b):
            x, y = int(ui[i]), int(vi[i])
            count[x] += 1
            count[y] += 1
            last[x] = last[y] = t[i]
            history[x].add(y)
            history[y].add(x)
    return {key: pd.DataFrame(items, columns=COLUMNS) for key, items in rows.items()}, anchors


def diagnostics(tables, anchors):
    dual = tables["dual_matched"]
    uniform = tables["uniform"].set_index("anchor_event_id")
    if dual.empty or not dual.strict_dual_novel.any():
        raise ValueError("No strict matched development pairs")

    def summarize(frame):
        control = uniform.loc[frame.anchor_event_id]
        gaps = {"real": frame.anchor_gap_seconds, "uniform": control.candidate_gap_seconds,
                "matched": frame.candidate_gap_seconds}
        medians = {k: float(col.median()) / 86400 for k, col in gaps.items()}
        return {"n": len(frame), "median_destination_gap_days": medians,
                "matched_to_real_smoothed_median_ratio": (medians["matched"] * 86400 + 60)
                                                         / (medians["real"] * 86400 + 60),
                "matched_paired_abs_log_gap_error_p90": float(np.quantile(np.abs(np.log(
                    (frame.candidate_gap_seconds + 60) / (frame.anchor_gap_seconds + 60))), .9))}

    return {"attempted_anchors": len(anchors), "matched_anchors": len(dual),
            "coverage": len(dual) / len(anchors), "counts_by_cohort": {k: len(v) for k, v in tables.items()},
            "matched_relaxation_counts": {str(i): int((dual.relaxation == i).sum()) for i in COUNT_RELAXATION},
            "all_matched": summarize(dual), "strict_dual_novel": summarize(dual[dual.strict_dual_novel])}

