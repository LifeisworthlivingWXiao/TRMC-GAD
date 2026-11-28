"""Causal boundaries of the locked Phase 4 matcher and bounded prefix reader."""
from gzip import compress
from io import BytesIO

import numpy as np
import pandas as pd

from scripts.phase4_mathoverflow_dry_run import read_records
from src.data.phase4_mathoverflow_matcher import (
    EVENTS, GAP, apply_self_loop_policy, matched_destination, query_tables,
)


def test_byte_cap_stops_at_exact_prespecified_newline():
    payload = b"1 2 10\n3 4 20\n5 6 99999\n"
    assert read_records(BytesIO(compress(payload)), 2) == b"1 2 10\n3 4 20\n"


def test_relaxation_preserves_tail_bin_and_gap_cap():
    day = 86400
    gaps = np.array([35, 36, 95, 32]) * day
    counts = np.array([3, 4, 3, 6])
    assert matched_destination(np.array([1, 2, 3]), gaps, counts, 0, GAP) == (1, 1)
    assert matched_destination(np.array([2, 3]), gaps, counts, 0, GAP) is None
    assert matched_destination(np.array([1]), np.array([400, 900]) * day, counts[:2], 0, GAP) is None


def test_same_block_future_and_self_loop_never_become_history():
    rows = [
        (0, 1, 4, 1), (1, 2, 5, 1), (2, 3, 6, 1), (3, 7, 7, 1),
        (4, 1, 2, 2), (5, 1, 3, 2), (6, 9, 2, 2), (7, 2, 7, 3),
    ]
    frame = apply_self_loop_policy(pd.DataFrame(rows, columns=EVENTS))
    gold, _ = query_tables(frame, 3, anchor_ids=[4])
    assert gold["dual_matched"].strict_dual_novel.tolist() == [True]
    assert 7 not in set(gold["dual_matched"].item_id)
    assert 9 not in set(gold["dual_matched"].item_id)
    changed = frame.loc[frame.event_id != 7]
    latest, _ = query_tables(changed, 3, anchor_ids=[4])
    for key in gold:
        pd.testing.assert_frame_equal(gold[key], latest[key])

