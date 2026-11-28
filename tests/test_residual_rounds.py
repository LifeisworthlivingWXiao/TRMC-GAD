import numpy as np
import pytest

from scripts.run_residual_rounds import align, combine


def test_spatial_residual_hard_mask_and_training_only():
    ids=np.arange(8)
    base=np.arange(8,dtype="float32")
    aux=np.arange(8,dtype="float32")
    mask=np.ones(8,dtype="float32")
    mask[-1]=0
    out,fitted=combine(ids,base,aux,mask,4,.25)
    modified=aux.copy()
    modified[-2:]=100
    new,stats=combine(ids,base,modified,mask,4,.25)
    assert fitted==stats
    np.testing.assert_array_equal(out[:6],new[:6])
    assert out[-1]==base[-1]
    assert ((out-base)<=fitted["increment_limit"]).all()


def test_residual_requires_exact_events():
    data={"event_id":np.array([14,10,11]),"q":np.array([1,2,3])}
    np.testing.assert_array_equal(align(np.array([10,11]),data,"q"),[2,3])
    with pytest.raises(ValueError,match="event join"):
        align(np.array([10,12]),data,"q")

def test_streamed_arrow_boolean_availability(tmp_path):
    import pandas as pd
    from scripts.run_residual_rounds import read_arrays
    p=tmp_path/"residual.parquet"
    pd.DataFrame({"event_id":[0,1],"a_pair":[True,False]}).to_parquet(p,index=False)
    np.testing.assert_array_equal(read_arrays(p,("event_id","a_pair"))["a_pair"],[1,0])
