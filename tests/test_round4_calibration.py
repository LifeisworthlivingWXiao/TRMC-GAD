import numpy as np
import pandas as pd

from scripts.run_residual_round4 import COHORTS, DUAL, calibrate


def test_late_outcomes_do_not_influence_fusion_choice():
    scores = pd.Series([0., 2., 4., 0., 4., 0., 2., 0., 2.])
    pair = np.array([0., 2., 4., 4., 0., 2., 0., 2., 0.])
    times = pd.Series([-3, -2, -1, 0, 0, 1, 1, 2, 2])
    rows = pd.DataFrame({"event_id": list(range(3, 9)), "score_time": times.iloc[3:].to_numpy(),
                         "target": [1, 0, 1, 0, 1, 0]})
    config = {"calibration_fraction": 1 / 3, "initial_pair_weight": .5,
              "candidate_pair_weights": [0., .5, 1.], "auroc_floors": {DUAL: .568}}
    args = (scores, pair, np.ones(len(scores), dtype=bool), 3, times)
    original, first = calibrate(*args, dict.fromkeys(COHORTS, rows), scores, config)
    changed = rows.assign(target=np.where(rows.score_time > 0, 1 - rows.target, rows.target))
    replay, second = calibrate(*args, dict.fromkeys(COHORTS, changed), scores, config)
    assert first == second and first["late_pair_weight"] == 1. and first["initial_pair_weight"] == .5
    pd.testing.assert_series_equal(original, replay)
