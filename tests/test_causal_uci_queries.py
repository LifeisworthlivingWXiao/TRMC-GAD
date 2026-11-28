import pandas as pd

from scripts.repair_round4_validation import causal_queries


def test_same_block_and_future_real_edges_cannot_filter_queries():
    cols = ["event_id", "user_id", "item_id", "timestamp"]
    train = [(i, i, (i + 1) % 8, 1.) for i in range(8)]
    val = [(8, 0, 1, 10.), (9, 2, 3, 10.)]
    prefix = pd.DataFrame(train + val, columns=cols)
    before = causal_queries(prefix, 8, [8])
    # Realize each proposed query in the scored block or after it. Candidate
    # selection must be independent of those realizations.
    injected_as_real = [(10 + j, int(q.user_id.iloc[0]), int(q.item_id.iloc[0]), t)
                        for j, (t, q) in enumerate(zip([10., 11., 1000.], before.values()))]
    after = causal_queries(pd.DataFrame(train + val + injected_as_real, columns=cols), 8, [8])
    for name, frame in before.items():
        assert len(frame) == 1
        pd.testing.assert_frame_equal(frame, after[name])
