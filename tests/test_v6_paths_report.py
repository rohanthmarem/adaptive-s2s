import pytest

from scripts import v6_paths_report as report


def fixture():
    return {"partial12": 0.70, "joint": 0.68, "serial": 0.70, "fork": 0.70}


def test_choose_only_on_development_and_break_ties_in_advance():
    assert report.select(fixture()) == "partial12"
    assert report.select(fixture() | {"joint": 0.72, "serial": 0.72}) == "joint"
    assert report.select(fixture() | {"fork": 0.71}) == "fork"


def test_every_candidate_must_be_present_and_finite():
    v = fixture()
    for invalid in [
        {"joint": 0.90},
        v | {"fork": float("nan")},
        v | {"partial9": 0.71},
        v | {"serial": 1.01},
    ]:
        with pytest.raises(ValueError):
            report.select(invalid)


def test_registered_architectures_are_equal_in_trainable_size():
    data = {
        name: {"trainable": 20, "weights": 30 if name == "joint" else 40, "updates": 30}
        for name in ["fork", "serial", "joint"]
    }
    report.budgets(data)
    data["serial"]["trainable"] = 19
    with pytest.raises(ValueError):
        report.budgets(data)
