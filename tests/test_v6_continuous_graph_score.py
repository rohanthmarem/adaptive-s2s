import pytest

from scripts.v6_continuous_graph_score import profile_cuts


def results(laugh, filled):
    return {"alerts": {"laugh": {"passes": laugh}, "filled_pause": {"passes": filled}}}


@pytest.mark.parametrize("side", ["validation", "test"])
def test_failed_graph_check_abstains_even_with_float_approval(side):
    data = {s: results(True, True) for s in ("validation", "test")}
    assert profile_cuts((None, 0.98), data) == (None, 0.98)
    data[side] = results(True, False)
    assert profile_cuts((None, 0.98), data) == (None, None)
    del data[side]
    with pytest.raises(ValueError):
        profile_cuts((None, 0.98), data)
