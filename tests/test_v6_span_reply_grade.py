from copy import deepcopy

import pytest

from scripts import v6_span_reply_grade as bridge


def test_the_antecedent_in_the_preregistration_commit_is_the_only_correction():
    source = bridge.run.registration()
    before = deepcopy(source)
    spec = bridge.amend(source, bridge.history())
    assert spec["antecedents"]["score"] == bridge.history()
    assert spec["supplied_score"] == source["antecedents"]["score"]
    assert spec["fit_sha"] == bridge.run.sha(bridge.run.FIT)
    assert spec["forecast_sha"] == bridge.run.sha(bridge.run.PRED)
    assert spec["stage"] == "score"
    assert source == before
    with pytest.raises(ValueError, match="Changed P63 reference"):
        bridge.run.binding(source, "score")


@pytest.mark.parametrize("key", ["predictions", "score", "fit", "plan"])
def test_changed_reference_is_refused(key):
    source = bridge.run.registration()
    source["antecedents"][key] = "a" * 64
    with pytest.raises(ValueError):
        bridge.amend(source, bridge.history())


def test_changed_historical_grade_is_refused():
    with pytest.raises(ValueError):
        bridge.amend(bridge.run.registration(), "f" * 64)


@pytest.mark.parametrize("path", ["PRED", "FIT"])
def test_cannot_switch_to_new_prediction_or_fit(path, monkeypatch):
    monkeypatch.setattr(bridge.run, path, bridge.run.PLAN)
    with pytest.raises(ValueError):
        bridge.amend(bridge.run.registration(), bridge.history())
