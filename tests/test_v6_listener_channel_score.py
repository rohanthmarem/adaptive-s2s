import math

import pytest

from scripts import v6_listener_channel_score as report


def paired(delta):
    return {"delta": delta, "ci": [delta - 0.006, delta + 0.006], "valid": 10000}


def rows():
    return {
        k: {
            d: {"listener_ce": paired(-0.013), "majority_accuracy": paired(0.002)}
            for d in (*report.fit.DOMAINS, "equal_domain")
        }
        for k in report.comparisons()
    }


def test_primary_is_exploratory():
    out = report.gates(rows())
    assert out["passed"] and out["wins"] == 3
    assert not out["promote"] and not out["confirmed"]
    assert len(report.conditions()) == 29
    assert report.PRIMARY not in report.comparisons()
    assert "marginal.repeated_current" in report.comparisons()


@pytest.mark.parametrize("key", report.RULE["strict"])
def test_control_interval_cannot_include_zero(key):
    result = rows()
    result[key]["equal_domain"]["listener_ce"]["ci"][1] = 0.0
    assert not report.gates(result)["passed"]


def test_effect_must_be_large():
    result = rows()
    result["late.self"]["equal_domain"]["listener_ce"] = paired(-0.009)
    gate = report.gates(result)
    assert not gate["passed"] and not gate["material"]


def test_require_two_domains():
    result = rows()
    for d in report.fit.DOMAINS[:2]:
        result["late.self"][d]["listener_ce"] = paired(0)
    assert not report.gates(result)["passed"]
    result["late.self"][report.fit.DOMAINS[0]]["listener_ce"] = paired(-0.00001)
    assert report.gates(result)["passed"]


@pytest.mark.parametrize("delta,ok", [(-0.005, True), (-0.006, False), (0.002, True)])
def test_cannot_trade_off_majority(delta, ok):
    result = rows()
    result["late.self"]["equal_domain"]["majority_accuracy"] = paired(delta)
    assert report.gates(result)["passed"] == ok


@pytest.mark.parametrize("metric", ["listener_ce", "majority_accuracy"])
@pytest.mark.parametrize("bad", ["nan", "missing", "reversed", "zero", "ordered"])
def test_invalid_evidence(metric, bad):
    result = rows()
    row = result["late.self"][report.fit.DOMAINS[-1]][metric]
    if bad == "nan":
        row["delta"] = math.nan
    elif bad == "missing":
        row["valid"] = 9998
    elif bad == "reversed":
        row["ci"].reverse()
    elif bad == "zero":
        row["valid"] = 0
    else:
        row["delta"] = 3
    with pytest.raises(ValueError):
        report.gates(result)


def test_references_are_exhaustive():
    panel = rows()
    del panel["guided_medium232.self"]
    with pytest.raises(ValueError):
        report.gates(panel)
    with pytest.raises(ValueError):
        report.require(panel)


@pytest.mark.parametrize("bad", ["extra", "missing", "duplicate", "actors"])
def test_matched_series(bad):
    panel = {name: dict.fromkeys(report.fit.DOMAINS, None) for name in report.conditions()}
    report.require(panel)
    if bad == "extra":
        panel["new"] = panel["deeper.self"]
    elif bad == "missing":
        del panel["anchor.empty"]
    elif bad == "duplicate":
        panel["marginal.other"] = panel["marginal.self"]
    else:
        del panel["parallel.self"][report.fit.DOMAINS[0]]
    with pytest.raises(ValueError):
        report.require(panel)
