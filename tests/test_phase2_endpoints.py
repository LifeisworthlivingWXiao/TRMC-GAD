import numpy as np
import pandas as pd
import pytest
from src.data.phase2_protocol import model_fields,protocol,validation_targets

def events():
    return pd.DataFrame(dict(event_id=[9,8,2,1],user_id=[1,1,1,1],item_id=[7]*4,timestamp=[0,0,10,100]))

def test_label_cannot_enter_model():
    with pytest.raises(ValueError,match="columns"):
        model_fields(events().assign(y_true=1),protocol())

def test_message_proxy_strict_future_and_right_censor():
    target=validation_targets("uci_message",events(),protocol(),split_end=100)
    assert target.to_dict("list")==dict(event_id=[9,8,2],y_true=[1,1,0])

@pytest.mark.parametrize("dataset,col,values",[
    ("reddit","state_label",[0,1,0,1]),("bitcoin_otc","rating",[2,-2,5,-1])])
def test_edge_endpoint_join_by_identity(dataset,col,values):
    obs=pd.DataFrame(dict(event_id=events().event_id)).assign(**{col:values})
    y=validation_targets(dataset,events(),protocol(),observed=obs.iloc[::-1],split_end=100)
    assert y.set_index("event_id").y_true.reindex(events().event_id).tolist()==[0,1,0,1]
    with pytest.raises(ValueError,match="alignment"):
        validation_targets(dataset,events(),protocol(),observed=obs.iloc[1:],split_end=100)

def test_unavailable_fusion_preserves_zero_and_monotone_direction():
    from scripts.run_mvp import fuse_scores_availability
    zero=np.zeros(3)
    active=np.array([0,1,1])
    score,available=fuse_scores_availability(qS=np.array([9.,1.,3.]),qA=zero,qT=zero,
        aS=active,aA=zero,aT=zero,r_it=zero,beta=1.,gamma=1.,use_reliability=False)
    assert available.tolist()==[False,True,True] and score[0]==0 and score[1]<score[2]

