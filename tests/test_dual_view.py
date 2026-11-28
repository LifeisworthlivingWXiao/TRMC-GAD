import numpy as np
import pandas as pd
import pytest
import torch

from src.baselines.phase2_replay import EVENT_FIELDS, PrefixState
from src.models.dual_view import (
    PairHead, PairMessageHead, PairPrefix, fuse, matched_alternatives, mixed_alternatives, pair_inputs, replay,
)


def fixture():
    block = (np.arange(256) % 16)
    u = np.tile(block, 7)
    v = (u + 1 + np.repeat(np.arange(7), 256)) % 16
    events = pd.DataFrame(dict(event_id=np.arange(len(u)), user_id=u, item_id=v,
                               timestamp=np.repeat(np.arange(7), 256).astype(float)), columns=EVENT_FIELDS)
    query = pd.DataFrame(dict(event_id=[99999], user_id=[7], item_id=[2], timestamp=[5.], score_time=[5.]))
    return events, query


def test_matched_contrast_uses_admissible_prefix():
    h = PrefixState(10, 0)
    s = np.arange(1, 10)
    h.commit(s, s, 1., np.empty((len(s), 0)))
    h.commit(np.array([1]),np.array([2]),2.,np.empty((1,0)))
    u,v=np.array([1,1]),np.array([3,4])
    rows, neg=matched_alternatives(h,u,v,3.,np.random.default_rng(42),2)
    assert len(rows)>0 and set(neg).isdisjoint({0,1,2,3,4})
    assert all(h.last[k]<3 and h.count[k,1]>0 for k in neg)


@pytest.mark.parametrize("encoder", ["attention", "endpoint_messages", "mixed_pair_history"])
def test_dual_view_future_ties_and_query_isolation(encoder):
    torch.set_num_threads(2)
    data,q=fixture()
    args=dict(train=1024,edge_query=True,bipartite=False,device="cpu",seed=42,negatives=2,
              pair_encoder=encoder)
    with_query, info = replay(data,q,**args)
    assert info["pair_active_train_rows"]>0 and info["pair_train_loss"]>0
    assert with_query.loc[with_query.event_id==99999,"a_pair"].item()
    empty = q.iloc[:0]
    real,_ = replay(data,empty,**args)
    pd.testing.assert_frame_equal(real,with_query[with_query.event_id!=99999].reset_index(drop=True))
    changed=data.sample(frac=1,random_state=8).copy()
    changed.loc[changed.timestamp==6,"item_id"] = (changed.loc[changed.timestamp==6,"item_id"]+1)%16
    result,_ = replay(changed,q,**args)
    mask = (with_query.event_id < 1536)|(with_query.event_id==99999)
    pd.testing.assert_frame_equal(with_query[mask].reset_index(drop=True),
                                  result[result.event_id.isin(with_query.loc[mask,"event_id"])].reset_index(drop=True))


def test_endpoint_messages_start_at_original_and_receive_gradients():
    state = PrefixState(4, 0)
    state.commit(np.array([0, 0, 2]), np.array([1, 2, 3]), 1., np.empty((3, 0)))
    inputs = pair_inputs(state, np.array([0, 0]), np.array([1, 3]), 2., "cpu")
    torch.manual_seed(42)
    original = PairHead()
    torch.manual_seed(42)
    modified = PairMessageHead()
    before = modified(*inputs)
    torch.testing.assert_close(before, original(*inputs), rtol=0, atol=0)
    optimizer = torch.optim.SGD(modified.parameters(), lr=.1)
    before.sum().backward()
    assert torch.count_nonzero(modified.message.weight.grad) > 0
    optimizer.step()
    assert not torch.equal(modified(*inputs), before)


def test_uniform_arm_can_reach_activity_unmatched_prefix_nodes():
    state = PairPrefix(7)
    edges = [(0, 1)] + [(3, 2)] * 8 + [(4, 5)]
    u, v = map(np.array, zip(*edges))
    state.commit(u, v, 1., np.empty((len(u), 0)))
    source, destination = np.array([0, 0]), np.array([2, 5])
    matched, uniform = mixed_alternatives(state, source, destination, 2., np.random.default_rng(6))
    assert len(matched[0]) == 0
    np.testing.assert_array_equal(uniform[0], [0, 1])
    assert set(uniform[1]) <= {3, 4}
    assert all(state.last[uniform[1]] < 2.)


def test_block_prefix_pair_features_symmetry_and_history_commit():
    state = PairPrefix(4)
    u, v = np.array([0, 1, 0]), np.array([2, 2, 1])
    state.commit(u, v, 1., np.empty((3, 0)))
    _, _, _, pair = pair_inputs(state, np.array([0, 1]), np.array([1, 0]), 2., "cpu")
    torch.testing.assert_close(pair[0], pair[1])
    assert pair[0, 1] == 1 and float(pair[0, 4]) == pytest.approx(1 / 3)
    state.commit(np.array([0]), np.array([1]), 2., np.empty((1, 0)))
    with pytest.raises(RuntimeError, match="uncommitted or future"):
        pair_inputs(state, np.array([0]), np.array([1]), 2., "cpu")


def test_source_score_has_no_current_destination_or_label_input():
    data,q=fixture()
    args=dict(train=1024,edge_query=False,bipartite=True,device="cpu",seed=42,negatives=2)
    original,_ = replay(data,q.iloc[:0],**args)
    changed=data.copy()
    changed.loc[changed.timestamp==6,"item_id"] = (changed.loc[changed.timestamp==6,"item_id"]+1)%16
    result,_ = replay(changed,q.iloc[:0],**args)
    pd.testing.assert_frame_equal(original,result)
    assert not original.a_pair.any()
    with pytest.raises(ValueError,match="label-free"):
        replay(changed.assign(rating=1),q.iloc[:0],**args)


def test_fusion_keeps_anchor_and_fits_only_train():
    ids=np.arange(8)
    base=pd.DataFrame(dict(event_id=ids,final_score=ids*.25))
    x=pd.DataFrame(dict(event_id=ids,pair=ids,shift=ids,a_pair=False,a_shift=True))
    result, stats=fuse(base,x,ids[:4], pair_weight=.25,shift_weight=.25)
    modified=x.copy()
    modified.loc[modified.event_id==7,"shift"]=10000
    changed, after=fuse(base,modified,ids[:4],pair_weight=.25,shift_weight=.25)
    assert stats==after
    np.testing.assert_array_equal(result["pair_only"],base.final_score)
    np.testing.assert_array_equal(result["both"][:-1],changed["both"][:-1])

