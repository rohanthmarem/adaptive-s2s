import json
from hashlib import sha256
from pathlib import Path

import pytest

from inkling_duplex.reasoning_factors import FACTORS, factor_features
from inkling_duplex.reasoning_review import inspect_arithmetic, review_model
from inkling_duplex.reasoning_tree import parse_story

DATA = Path(__file__).resolve().parents[1] / "experiments" / "reasoning"
STORY = "I have 7 apples. I gave away 5 apples. How many apples do I have left?"


def test_offline_model_is_the_one_selected():
    report = json.loads((DATA / "tree_fit.json").read_text())
    for key, name in [
        ("model", "tree_model"),
        ("selection", "tree_selection"),
        ("protocol", "tree_protocol"),
    ]:
        assert sha256((DATA / (name + ".json")).read_bytes()).hexdigest() == report[key]
    heads = review_model().factored
    assert set(FACTORS) == set(heads.direct.labels)
    assert set(FACTORS.values()) == {(x, y) for x in heads.operation.labels for y in heads.whole.labels}
    assert review_model().threshold == report["calibration"]["chosen_threshold"]


def test_renumbering_preserves_the_equation_even_if_it_reverses_the_sign():
    a = inspect_arithmetic(STORY)
    b = inspect_arithmetic(STORY.replace("7", "3"))
    assert a.expression == b.expression == ("-", 0, 1)
    assert a.confidence == b.confidence and (a.value, b.value) == (2, -2)
    assert not hasattr(a, "direct_reply")


def test_unit_and_actor_cues_change_the_representation():
    a = parse_story(
        "Lane has three pears. Anya has five pears. How many more pears does Lane have than Anya?"
    )
    b = parse_story("Lane has 3 pears. Anya has 5 pears. How many more pears does Anya have than Lane?")
    assert a.values == b.values and factor_features(a) != factor_features(b)


@pytest.mark.parametrize(
    "kw",
    [
        {"final": False},
        {"history": ["a prior story"]},
        {"uncertain": True},
        {"alternatives": [STORY.replace("5", "15")]},
        {"alternatives": [STORY] * 9},
    ],
)
def test_ambiguous_or_context_dependent_requests_have_no_proposal(kw):
    assert inspect_arithmetic(STORY, **kw) is None


@pytest.mark.parametrize(
    "story",
    [
        STORY.split(" How")[0],
        STORY.replace("7", "around 7"),
        STORY.replace("5", "sorry, 5"),
        STORY.replace("5", "5%"),
        STORY + " And how much did they cost?",
        STORY + " Please give me the answer tomorrow.",
        "Read this to me. I have 6 pens. I give away 3.",
        "I have ten dollars, then sixty dollars, actually four dollars. How many dollars do I have?",
    ],
)
def test_review_is_also_selective_before_scoring(story):
    assert inspect_arithmetic(story) is None
