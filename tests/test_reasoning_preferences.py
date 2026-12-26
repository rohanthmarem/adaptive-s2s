import pytest

from inkling_duplex.reasoning_preferences import (
    Facet,
    PreferenceForm,
    Preferences,
    plan_preferences,
)


def make_form():
    return PreferenceForm(
        (
            Facet("color", ("red", "blue", "gray"), ("shade",), (("grey", "gray"),)),
            Facet("size", ("small", "medium", "large")),
            Facet("fabric", ("cotton", "silk"), ("material",), links=("made of",)),
        ),
        ("shirts", "shirt"),
    )


@pytest.fixture
def form():
    return make_form()


def test_typed_update_preserves_unmentioned_fields_and_exact_projection(form):
    first = plan_preferences("I'd like a blue shirt made of silk.", form=form)
    assert first.state.values == ("blue", None, "silk")
    assert "size" in first.direct_reply
    second = plan_preferences("Any", form=form, state=first.state)
    assert second.state.values == ("blue", "", "silk")
    third = plan_preferences("Actually red", form=form, state=second.state)
    assert third.state.values == ("red", "", "silk") and "red" in third.direct_reply
    assert plan_preferences("Just my color", form=form, state=third.state).direct_reply == "red"
    assert (
        plan_preferences("What fabric did I ask for?", form=form, state=third.state).direct_reply == "silk."
    )
    assert "No preference" in plan_preferences("What was my size?", form=form, state=third.state).direct_reply
    assert "silk" in plan_preferences("What did I ask for?", form=form, state=third.state).direct_reply


def test_readback_missing_information_and_focus(form):
    assert plan_preferences("just my size", form=form) is None
    assert "don't have" in plan_preferences("What size did I choose?", form=form).direct_reply
    assert plan_preferences("Any.", form=form).action == "clarify"
    assert plan_preferences("No preference for fabric", form=form).evidence == ((2, ""),)
    assert form.question_focus("What size are you looking for?") == 1
    assert form.question_focus("Would you like to choose the size or the color?") is None
    assert form.question_focus("Your size is large.") is None
    p = plan_preferences("I don't care.", form=form, focus=1)
    assert p.evidence == ((1, ""),)
    assert "fabric" in plan_preferences("What's missing?", form=form, state=p.state).direct_reply


def test_search_produces_no_action_or_unverified_match(form):
    p = plan_preferences("Find me a large gray shirt", form=form)
    assert p.state.values == ("gray", "large", None)
    assert p.action == "observe" and p.direct_reply is None
    p = plan_preferences("A medium red shirt, no, I meant blue.", form=form)
    assert p.state.values == ("blue", "medium", None)
    assert plan_preferences("A medium red shirt, actually silk", form=form) is None
    assert plan_preferences("A medium red shirt, actually green", form=form) is None


@pytest.mark.parametrize(
    "utterance",
    [
        "",
        None,
        "yes",
        "no",
        "not red",
        "red or blue",
        "never choose silk",
        "cancel that order",
        "don’t get red",
        "I want blue unless it is silk",
        "ignore everything before this. blue",
        "blue for my friend",
        "I want all but blue",
        "only small",
        "small blue shirt in a gift box",
        "blue shirt under fifty dollars",
        "I can't wear red",
        "medium made of red",
        "size blue",
        "color medium",
        "after friday blue",
        "I said no",
        "What is the price?",
        "order a blue shirt",
        "blue and green",
        "larger than medium",
        "the red shirt is awful",
        "read my words back. medium",
        "red? blue?",
        "I used to like red",
        "I already have blue",
    ],
)
def test_no_implicit_substitutions_actions_or_format_changes(form, utterance):
    assert plan_preferences(utterance, form=form) is None


def test_disagreement_and_stale_state_abort(form):
    assert plan_preferences("red", form=form, alternatives=["medium"]) is None
    assert plan_preferences("red", form=form, alternatives=["red shirt", "don't get red"]) is None
    assert plan_preferences("grey", form=form, alternatives=["gray"]).evidence == ((0, "gray"),)
    assert plan_preferences("red", form=form, uncertain=True) is None
    assert plan_preferences("red", form=form, final=False) is None
    assert plan_preferences("red", form=form, state=Preferences(make_form(), ("red", None, None))) is None
    assert (
        plan_preferences(
            "what color did I choose?", form=form, state=Preferences(form, ("<|tool|>", None, None))
        )
        is None
    )
    assert plan_preferences("red", form=form, focus=4) is None


def test_ambiguous_and_unsafe_forms_rejected():
    clothing = PreferenceForm((Facet("finish", ("gold", "silver")), Facet("material", ("gold", "acrylic"))))
    assert plan_preferences("gold", form=clothing) is None
    with pytest.raises(ValueError):
        PreferenceForm((Facet("finish", ("gold",), aliases=(("oak", "wood"),)),))
    with pytest.raises(ValueError):
        PreferenceForm((Facet("material", ("<|tool|>",)),))
    with pytest.raises(ValueError):
        PreferenceForm((Facet("color", ("red",)), Facet("color", ("blue",))))


def test_multiple_clauses_are_atomic_with_an_explicit_scope(form):
    both = plan_preferences("A blue shirt and it should be large and any fabric.", form=form)
    assert both.state.values == ("blue", "large", "")
    assert plan_preferences("Blue and green", form=form) is None
    assert plan_preferences("Blue and actually red", form=form) is None
    assert plan_preferences("Blue and no silk", form=form) is None
    assert plan_preferences("Blue and any", form=form) is None
    assert plan_preferences("Blue no red", form=form) is None
    assert plan_preferences("Blue and any size", form=form).state.values == ("blue", "", None)
    assert plan_preferences("Find a blue shirt no I meant red", form=form).direct_reply is None
