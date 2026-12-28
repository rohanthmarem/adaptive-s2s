import numpy as np
import pytest

from scripts import v6_prominence_units as audit


def test_nonlexical_intervals_include_untrimmed_edges_and_exclude_rounding():
    words=[["a",.03,.12],["b",.120012,.3],["a",.34,.42],["c",.42,.47]]
    got=audit.gaps(words,.6)
    np.testing.assert_allclose(got[0],[.03,.13])
    np.testing.assert_allclose(got[1],[.04])
    for data,total in [([],1.),(words,.20),([["a",.4,.1]],1.),([["a",0.,.2],["b",.19,.32]],1.),(words,np.nan)]:
        with pytest.raises(ValueError):audit.gaps(data,total)


def test_all_answers_count_twice_when_a_worker_repeats():
    one={"stem":"x","score":[0,1]}
    other={"stem":"x","score":[1,0]}
    rows={"a":{"annotations":[one,one]},"b":{"annotations":[other]}}
    scores=audit.responses(rows)
    assert scores["x"][0]==3
    np.testing.assert_allclose(scores["x"][1],[1/3,2/3])
    with pytest.raises(ValueError):
        audit.responses({"a":{"annotations":[one,{"stem":"x","score":[0]}]}})


def test_no_real_words_or_model_outputs_change_when_extra_intervals_are_counted():
    p=np.array([.6,.34,.8,.23])
    y=np.array([.5,.6,1.,0.])
    primary=audit.metrics(y,p)
    extra=audit.metrics(y,p,2,0.)
    assert extra["bce"]==pytest.approx(primary["bce"]*4/6)
    assert extra["pearson"]==pytest.approx(np.corrcoef(np.r_[p,0,0],np.r_[y,0,0])[0,1])
    assert audit.metrics(y,p,2,.2)["bce"]==pytest.approx(extra["bce"]-2*np.log(.8)/6)
    assert primary["count"]==4 and extra["count"]==6
    assert np.array_equal(p,[.6,.34,.8,.23])
    for target,score,n,q in [(y,p[:2],1,0),(y,np.full(4,np.nan),0,0),(y,p,-1,0),(y,p,3,1.4)]:
        with pytest.raises(ValueError):audit.metrics(target,score,n,q)
