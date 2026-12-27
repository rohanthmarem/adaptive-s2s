import copy

import pytest

from inkling_duplex import engine
from inkling_duplex.engine import Settings, generate_reply, plan_turn
from inkling_duplex.llm import Inkling, Turn, render_prompt
from scripts.v6_fragment_proof import alternatives


def dialogue():
    return [
        Turn("user", "hello"),
        Turn("assistant", "Yes."),
        Turn("user", "Could you", '"Could you" evidence=noisy'),
        Turn("assistant", ""),
        Turn("user", "recheck"),
        Turn("assistant", ""),
        Turn("user", "the time?", '"the time?" evidence=good hesitation=high'),
    ]


class Model:
    append_prefill = False

    def __init__(self):
        self.prompt = self.prefix = None

    def stream(self, prompt, stats):
        self.prompt = prompt
        yield "Which time zone?"

    prime = Inkling.prime

    def prime_prefix(self, prompt):
        self.prefix = prompt
        return len(prompt)


@pytest.mark.parametrize("policy", ["guarded", "raw"])
def test_join_only_changes_the_prompt_after_planning(policy):
    model = Model()
    history = dialogue()
    before = copy.deepcopy(history)
    settings = Settings(reply_policy=policy)
    generate_reply(model, settings, history, lambda *_: None)
    control = model.prompt
    joined = Settings(reply_policy=policy, join_unspoken=True)
    assert plan_turn(joined, history) == plan_turn(settings, history)
    generate_reply(model, joined, history, lambda *_: None)
    assert model.prompt == alternatives(control)["join"]
    assert model.prompt.endswith(
        'recheck\n"the time?" evidence=good hesitation=high<|end_message|><|message_model|><|content_text|>'
    )
    assert history == before


@pytest.mark.parametrize("text", ["—", " ", "Uh huh.", "All set. —"])
def test_spoken_or_interrupted_turn_keeps_both_boundary_markers(text):
    model = Model()
    history = [Turn("user", "a"), Turn("assistant", text), Turn("user", "b")]
    settings = Settings(join_unspoken=True)
    generate_reply(model, settings, history, lambda *_: None)
    assert model.prompt == render_prompt(settings.system, history)


def test_join_ignores_stray_adjacent_users_and_empty_first_message():
    turns = [
        Turn("assistant", ""),
        Turn("user", "a"),
        Turn("user", "b"),
        Turn("assistant", ""),
    ]
    assert engine.join_user_fragments(turns) == turns


def test_prime_matches_joined_prompt_before_and_after_speech():
    settings = Settings(join_unspoken=True, reply_policy="guarded", use_prosody=True)
    hist = dialogue()
    model = Model()
    for past in (hist[:4], hist[:6]):
        engine.prime_reply(model, settings, past, "try again")
        generate_reply(model, settings, hist, lambda *_: None)
        assert model.prompt.startswith(model.prefix)
        assert "try" not in model.prefix and "Could you" not in model.prefix
    full = [*hist, Turn("assistant", "Which time zone?")]
    engine.prime_reply(model, settings, full)
    generate_reply(
        model, settings, [*full, Turn("user", "Central please.")], lambda *_: None
    )
    assert model.prompt.startswith(model.prefix)
    assert "Could you\nrecheck\nthe time?" in model.prefix
    assert "evidence" not in model.prefix.split("Could you")[1]


def test_preserve_final_tag_and_skip_earlier_ranking_instruction():
    model = Model()
    settings = Settings(join_unspoken=True)
    history = [
        Turn("user", "a", '"a" urgency=high'),
        Turn("assistant", ""),
        Turn("user", "b"),
    ]
    generate_reply(model, settings, history, lambda *_: None)
    assert model.prompt == alternatives(render_prompt(settings.system, history))["join"]


def test_direct_decisions_still_bypass_generation(monkeypatch):
    history = dialogue()
    model = Model()
    seen = []

    def direct(settings, turns, *a, **kw):
        assert turns == history
        return turns, "What time?"

    monkeypatch.setattr(engine, "plan_turn", direct)
    generate_reply(
        model, Settings(join_unspoken=True), history, lambda p, _: seen.append(p)
    )
    assert model.prompt is None and seen == ["What time?"]


def test_reject_string_switch():
    with pytest.raises(TypeError):
        Settings(join_unspoken="false")


def test_control_shaped_user_text_cannot_trigger_a_join():
    from scripts.v6_fragment_proof import BOUNDARY

    history = [Turn("user", "first" + BOUNDARY + "second")]
    assert engine.join_user_fragments(history) == history


def test_prime_is_unchanged_without_the_switch():
    settings = Settings(reply_policy="raw")
    history = dialogue()[:4]
    model = Model()
    engine.prime_reply(model, settings, history, "next phrase")
    expected = Model()
    expected.prime(settings.system, settings.effort, history, "next phrase")
    assert model.prefix == expected.prefix
