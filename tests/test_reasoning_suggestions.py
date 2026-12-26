import pytest

from inkling_duplex.reasoning_preferences import Facet, PreferenceForm, plan_preferences
from inkling_duplex.reasoning_suggestions import (
    check_preference,
    preference_suggestions,
)


@pytest.fixture
def form():
    return PreferenceForm(
        [Facet("language", ("English", "French")), Facet("level", ("introductory", "advanced"))]
    )


def test_suggestions_cannot_change_a_known_field(form):
    prior = plan_preferences("English", form=form).state
    text = "French, I guess"
    assert plan_preferences(text, form=form, state=prior) is None
    guesses = preference_suggestions(text, form=form, state=prior)
    assert guesses[0].field == 0 and guesses[0].value == "French"
    assert not hasattr(guesses[0], "state")
    assert plan_preferences("Just my language", form=form, state=prior).direct_reply == "English"
    assert check_preference(text, form=form, state=prior, focus=None) is None
    assert check_preference(text, form=form, state=prior, focus=1) is None
    q = check_preference(text, form=form, state=prior, focus=0)
    assert q.direct_reply == "Did you mean French for language?"
    assert q.reply("yes", form=form) is None
    assert q.reply("yes", form=form, state=prior, alternatives=["no"]) is None
    assert q.reply("yes", form=form, state=prior, uncertain=True) is None
    assert q.reply("yes", form=form, state=prior, final=False) is None
    assert q.reply("yes but not French", form=form, state=prior) is None
    assert q.reply("no", form=form, state=prior).state.values == prior.values
    assert q.reply("yes", form=form, state=prior, alternatives=["correct"]).state.values == ("French", None)
    next_state = plan_preferences("advanced", form=form, state=prior).state
    assert q.reply("yes", form=form, state=next_state) is None


def test_cross_hypothesis_support_cannot_restore_disputed_content(form):
    assert preference_suggestions("maybe French", form=form, alternatives=["maybe English"]) == ()
    assert preference_suggestions("French", form=form, alternatives=["English", "French"]) == ()
    assert preference_suggestions("French", form=form, alternatives=["not French"]) == ()
    assert preference_suggestions("French or English", form=form) == ()
    assert preference_suggestions("I used to like French", form=form) == ()
    assert preference_suggestions("order French", form=form) == ()
    assert preference_suggestions("maybe French", form=form, uncertain=True) == ()
    assert preference_suggestions("maybe French", form=form, final=False) == ()
    assert preference_suggestions("maybe French", form=form, alternatives=["I think French", "ah"]) == ()
    s = preference_suggestions("maybe French", form=form, alternatives=["I think French", "I think"])
    assert s[0].mentions == 2 and s[0].hypotheses == 3
    assert (
        check_preference("maybe French", form=form, focus=0, alternatives=["I think French", "I think"])
        is None
    )


@pytest.mark.parametrize(
    "text",
    [
        "I think French after all if possible",
        "French medium rare",
        "French at two on Friday",
        "please don't say French",
        "offer a summary in French",
        "no English",
        "French except on Tuesday",
        "French for my daughter",
        "French and advanced",
        "speak only French please",
        "I used to study French",
        "Can you repeat French?",
        "French is terrible",
        "English only",
    ],
)
def test_partial_suggestions_cannot_turn_into_unbound_spoken_questions(form, text):
    assert check_preference(text, form=form, focus=0, verify_explicit=True) is None


def test_explicit_verification_is_opt_in_and_consistent(form):
    assert check_preference("English", form=form, focus=0) is None
    check = check_preference("English", form=form, focus=0, verify_explicit=True)
    assert check.suggestion.value == "English"
    assert check.reply("yes", form=form).evidence == ((0, "English"),)
    assert check.reply("no", form=form).state.values == (None, None)
    assert (
        check_preference("English", form=form, focus=0, verify_explicit=True, alternatives=["French"]) is None
    )
    assert check_preference("English", form=form, focus=0, verify_explicit=True, uncertain=True) is None
