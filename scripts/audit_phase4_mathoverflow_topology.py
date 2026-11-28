"""Audit the official MathOverflow file using only public unlabeled topology."""
from datetime import datetime, timezone
from gzip import decompress
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from scripts.screen_phase4_mathoverflow import SOURCE
from src.utils.atomic_state import read_json, write_json

OUT = Path(__file__).resolve().parents[1] / "outputs/mvp_v2.2/round5"
EXPECTED_ROWS = 506_550
CUTOFF = int(datetime(2015, 7, 15, tzinfo=timezone.utc).timestamp())


def utc(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()


def inventory(edges, prefix_rows, cutoff):
    u, v, timestamps = edges.T
    loops = u == v
    prospective = timestamps >= cutoff
    differences = np.diff(timestamps)
    nonloop = ~loops
    candidate = prospective & nonloop
    history = ~prospective & nonloop
    candidate_times = timestamps[candidate]
    development_nodes = np.unique(edges[history, :2])
    plain_edges = np.unique(edges, axis=0, return_counts=True)[1]
    prefix_max = timestamps[:prefix_rows].max()
    return {
        "rows": len(edges),
        "nodes": int(np.unique(edges[:, :2]).size),
        "first_utc": utc(timestamps.min()),
        "last_utc": utc(timestamps.max()),
        "physical_adjacent_inversions": int(np.count_nonzero(differences < 0)),
        "maximum_backwards_jump_seconds": int(max(0, -differences.min())),
        "rows_after_prefix_at_or_before_prefix_max": int(np.count_nonzero(timestamps[prefix_rows:] <= prefix_max)),
        "first_100000_sha_bound_max_utc": utc(prefix_max),
        "repeated_triples_beyond_first": int((plain_edges - 1).sum()),
        "exact_duplicates_are_distinct_physical_events": True,
        "self_loops": int(loops.sum()),
        "proposed_start_utc": utc(cutoff),
        "candidate_raw_rows": int(prospective.sum()),
        "candidate_self_loops": int((prospective & loops).sum()),
        "candidate_nonself_rows": int(candidate.sum()),
        "candidate_distinct_utc_days": int(np.unique(candidate_times // 86400).size),
        "candidate_distinct_timestamps": int(np.unique(candidate_times).size),
        "candidate_rows_from_screened_physical_prefix": int(prospective[:prefix_rows].sum()),
        "candidate_history_visible_both_endpoints_at_window_start": int(
            np.count_nonzero(candidate & np.isin(u, development_nodes) & np.isin(v, development_nodes))
        ),
        "prespecified_five_percent_anchor_budget_before_matching": int(candidate.sum()) // 20,
        "development_nonself_rows": int(history.sum()),
        "split_key": "utc timestamp, never physical row order",
        "event_order_within_splits": ["timestamp", "original physical data row ordinal"],
    }


def main():
    prefix = read_json(OUT / "phase4_mathoverflow_screen.json")
    with urlopen(SOURCE, timeout=45) as response:
        compressed = response.read()
    payload = decompress(compressed)
    raw = payload.splitlines(keepends=True)
    num_screened = prefix["prefix_rows"]
    prefix_digest = sha256(b"".join(raw[:num_screened])).hexdigest()
    if prefix_digest != prefix["uncompressed_prefix_sha256"]:
        raise ValueError("Official file no longer agrees with the screening prefix")
    edges = np.loadtxt(BytesIO(payload), dtype=np.int64, ndmin=2)
    if len(raw) != EXPECTED_ROWS or edges.shape != (EXPECTED_ROWS, 3):
        raise ValueError(f"Unexpected SNAP record inventory: {edges.shape}")
    receipt = {
        "source": SOURCE,
        "compressed_sha256": sha256(compressed).hexdigest(),
        "topology_sha256": sha256(payload).hexdigest(),
        "reverified_screening_prefix_sha256": prefix_digest,
        "labels_accessed": False,
        "confirmatory_queries_generated": False,
        "models_scored": False,
        **inventory(edges, num_screened, CUTOFF),
    }
    path = OUT / "checkpoint_b_review"
    path.mkdir(exist_ok=True)
    write_json(path / "mathoverflow_topology_audit.json", receipt)
    print(receipt)


if __name__ == "__main__":
    main()

