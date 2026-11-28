"""Screen only the first 100,000 unlabeled MathOverflow interaction records."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
from urllib.request import urlopen
import bisect
import gzip
import json

import numpy as np

from src.data.base_temporal import pre_event_block_ranges

SOURCE = "https://snap.stanford.edu/data/sx-mathoverflow.txt.gz"
ROWS = 100_000
COUNT_BINS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
GAP_BINS = (60, 300, 1800, 7200, 86400, 604800)


def read_screening_prefix():
    with urlopen(SOURCE, timeout=45) as response, gzip.GzipFile(fileobj=response) as stream:
        raw = list(islice(stream, ROWS))
    if len(raw) != ROWS:
        raise ValueError("Unexpected screening prefix length")
    edges = np.array([tuple(map(int, row.split())) for row in raw], dtype=np.int64)
    if edges.shape != (ROWS, 3):
        raise ValueError("Expected SRC DST UNIXTS records")
    return edges, sha256(b"".join(raw)).hexdigest()


def audit(edges):
    times = edges[:, 2]
    init = np.searchsorted(times, times[int(ROWS * .8)], side="left")
    roles = np.where(np.arange(len(times)) < init, "history", "screen")
    blocks = pre_event_block_ranges(times, roles, 256)
    history, last, adjacent = Counter(), {}, defaultdict(set)
    rng = np.random.default_rng(2026)
    selected = set(rng.choice(np.arange(init, ROWS), size=(ROWS - init) // 20, replace=False))
    matched, novel_matched = 0, 0
    anchor_counts, uniform_counts, matched_counts = [], [], []
    anchor_gaps, uniform_gaps, matched_gaps = [], [], []
    seen_stats = Counter()
    for a, b in blocks:
        cutoff = int(times[a])
        indices = selected.intersection(range(a, b))
        if indices:
            nodes_by_activity = defaultdict(list)
            for node in last:
                key = (bisect.bisect_right(COUNT_BINS, history[node]),
                       bisect.bisect_right(GAP_BINS, cutoff - last[node]))
                nodes_by_activity[key].append(node)
            nodes = list(last)
            for i in sorted(indices):
                u, v, _ = map(int, edges[i])
                if u == v:
                    seen_stats["self_loop_anchors"] += 1
                    continue
                if u not in last or v not in last:
                    seen_stats["unseen_endpoint_anchors"] += 1
                    continue
                seen_stats["seen_endpoint_anchors"] += 1
                novel = v not in adjacent[u]
                seen_stats["bilateral_new_real_anchors"] += novel
                key = (bisect.bisect_right(COUNT_BINS, history[v]),
                       bisect.bisect_right(GAP_BINS, cutoff - last[v]))
                legal = [x for x in nodes_by_activity[key] if x not in (u, v) and x not in adjacent[u]]
                if not legal:
                    continue
                candidate = legal[int(rng.integers(len(legal)))]
                uniform = candidate
                for _ in nodes:
                    x = nodes[int(rng.integers(len(nodes)))]
                    if x not in (u, v) and x not in adjacent[u]:
                        uniform = x
                        break
                anchor_counts.append(history[v])
                uniform_counts.append(history[uniform])
                matched_counts.append(history[candidate])
                anchor_gaps.append(cutoff - last[v])
                uniform_gaps.append(cutoff - last[uniform])
                matched_gaps.append(cutoff - last[candidate])
                matched += 1
                novel_matched += novel
        for u, v, t in edges[a:b].tolist():
            history[u] += 1
            history[v] += 1
            last[u] = last[v] = t
            adjacent[u].add(v)
            adjacent[v].add(u)
    return {
        "prefix_history_rows": int(init),
        "prefix_screening_rows": int(ROWS - init),
        "screening_sample_anchors": len(selected),
        "matched_anchors": matched,
        "coverage_all_sampled_anchors": matched / len(selected),
        "coverage_seen_distinct_endpoint_anchors": matched / seen_stats["seen_endpoint_anchors"],
        "matched_bilateral_new_anchor_pairs": novel_matched,
        **seen_stats,
        "matched_cohort_destination_count_median": dict(zip(
            ("real", "uniform_seen", "dual_matched"),
            [float(np.median(x)) for x in (anchor_counts, uniform_counts, matched_counts)], strict=True)),
        "matched_cohort_destination_gap_seconds_median": dict(zip(
            ("real", "uniform_seen", "dual_matched"),
            [float(np.median(x)) for x in (anchor_gaps, uniform_gaps, matched_gaps)], strict=True)),
    }


def main():
    edges, digest = read_screening_prefix()
    path = Path(__file__).resolve().parents[1] / "outputs/mvp_v2.2/round5/phase4_mathoverflow_screen.json"
    receipt = {
        "source": SOURCE,
        "prefix_rows": len(edges),
        "uncompressed_prefix_sha256": digest,
        "timestamp_first": int(edges[0, 2]),
        "timestamp_last": int(edges[-1, 2]),
        "latest_screened_timestamp": int(edges[:, 2].max()),
        "earliest_screened_timestamp": int(edges[:, 2].min()),
        "timestamp_reversals": int((np.diff(edges[:, 2]) < 0).sum()),
        "nodes": len(set(edges[:, :2].flatten())),
        "repeated_triples_beyond_first": len(edges) - len(set(map(tuple, edges.tolist()))),
        "self_loops": int((edges[:, 0] == edges[:, 1]).sum()),
        "event_key": "source snapshot SHA-256 + physical data row index",
        "original_event_id_column": False,
        "native_anomaly_label_column": False,
        "test_access": False,
        "scoring_or_evaluation_started": False,
        "coverage": audit(edges[np.argsort(edges[:, 2], kind="stable")]),
    }
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

