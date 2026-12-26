import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_preferences import (
    CURRENT,
    FIRST,
    FOCUSED,
    LAST,
    REPAIR,
    SHADOW,
    build,
    predict,
    selection,
    stats,
)

from inkling_duplex.reasoning_preferences import plan_preferences


def form():
    return build(
        {
            "food": (
                "steakhouse",
                "seafood",
                "gastropub",
                "barbeque",
                "north american",
                "american",
                "italian",
            ),
            "pricerange": ("cheap", "moderate", "expensive"),
            "area": ("north", "centre", "east", "west"),
        }
    )


def test_counterfactual_substitution_changes_one_slot():
    schema = form()
    prior = (None, None, None)
    goal = ("italian", "cheap", "east")
    after = ("italian", "cheap", "west")
    assert selection(prior, goal) == ()
    assert selection(goal, after) == (2,)
    values = {}
    for arm in (CURRENT, FIRST, LAST, FOCUSED, REPAIR, SHADOW):
        state, previous, _ = predict(arm, schema, "", "cheap italian restaurant in the east", (), None)
        assert previous == goal
        _, updated, _ = predict(arm, schema, "", "how about west", (), state)
        values[arm] = updated
    assert values[CURRENT] == (None, None, "west")
    assert values[FIRST] == goal
    assert all(values[a] == after for a in (LAST, FOCUSED, REPAIR, SHADOW))
    assert stats(values[CURRENT], goal, goal, after, (2,))["previously_correct_lost"] == 2


def test_canonical_multiword_does_not_insert_an_area():
    schema = form()
    for arm in (LAST, REPAIR):
        _, values, _ = predict(arm, schema, "", "north american food", (), None)
        assert values == ("north american", None, None)
        _, values, _ = predict(arm, schema, "", "north american food in the west", (), None)
        assert values == ("north american", None, "west")


def test_tentative_mentions_never_become_committed_values():
    schema = form()
    state, values, _ = predict(SHADOW, schema, "", "cheap", (), None)
    assert values == (None, "cheap", None)
    state, tentative, proposals = predict(SHADOW, schema, "", "maybe expensive", (), state)
    assert proposals and tentative == (None, "expensive", None)
    assert state[0].values == values
    assert plan_preferences("Just my price range", form=schema, state=state[0]).direct_reply == "cheap"
    _, again, _ = predict(SHADOW, schema, "", "cheap", (), state)
    assert again == values


def test_focus_is_derived_from_actual_prompt_without_oracle_state():
    schema = form()
    for arm in (FOCUSED, REPAIR, SHADOW):
        _, values, _ = predict(arm, schema, "What kind of food do you prefer?", "any", (), None)
        assert values == ("", None, None)
        _, values, _ = predict(arm, schema, "How can I help you?", "any", (), None)
        assert values == (None, None, None)
