import math

import pytest

from scripts.v6_qwen_scope import allow, scope


def test_scope_recovers_eligibility_from_conditional_choice():
    assert scope(.3, math.log(1 / 2)) == pytest.approx(.9)
    assert scope(.45, 0.) == pytest.approx(.9)
    assert scope(.6, math.log(2)) == pytest.approx(.9)


@pytest.mark.parametrize("posterior, margin", [(.51, 0), (.2, -1000.), (-1., 2.), (.1, math.nan)])
def test_scope_rejects_inconsistent_margins(posterior, margin):
    with pytest.raises(ValueError):
        scope(posterior, margin)


def test_consensus_cannot_invent_actions():
    assert allow(1, 0, .99, "agree") == -1
    assert allow(0, 0, .35, "agree") == 0
    assert allow(1, -1, .9, "agree") == -1
    assert allow(-1, 1, .88, "scope") == -1
    assert allow(1, -1, .5, "scope") == -1
    assert allow(1, -1, .91, "scope") == 1
    assert allow(0, 1, .49, "scope") == -1


def test_scope_does_not_use_activity_class_when_deciding():
    for action in (1, 0, -1):
        assert allow(action, -1, .8, "scope") == allow(action, 1, .8, "scope") == action
        assert allow(action, -1, .22, "scope") == -1
    with pytest.raises(ValueError):
        allow(0, 1, .89, "other")
