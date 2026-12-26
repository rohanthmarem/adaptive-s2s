import pytest

from inkling_duplex.engine import Settings, generate_reply, prior_turns
from inkling_duplex.llm import RANKING_GUIDANCE, Turn
from inkling_duplex.policy import POLICY_GUIDANCE


class Recorder:
    def __init__(self):
        self.requests = []

    def stream(self, prompt, stats):
        self.requests.append(prompt)
        yield "A short answer."


@pytest.mark.parametrize("policy", ["policy", "guarded"])
def test_direct_reply_keeps_raw_turns_out_of_history_prompts(policy):
    settings = Settings(use_prosody=True, reply_policy=policy)
    llm, phrases = Recorder(), []
    user = Turn("user", "I'm good, thanks.", '"I\'m good, thanks." w1-w3 urgency=high evidence=good')
    generate_reply(llm, settings, [user], lambda p, _: phrases.append(p))
    assert phrases == ["No problem."]
    assert not llm.requests
    assert not prior_turns(settings, [user])[0].cue_suffix
    assert "urgency=high" in user.cue_suffix
    custom = Settings(use_prosody=True, reply_policy=policy, system="Translate each turn.")
    generate_reply(llm, custom, [user], lambda p, _: phrases.append(p))
    assert len(llm.requests) == 1 and "Translate each turn." in llm.requests[0]


def test_current_hint_and_priming_keep_transcripts_and_strip_stale_tags():
    llm = Recorder()
    history = [
        Turn("user", "Hi.", '"Hi." w1 tone=angry evidence=good'),
        Turn("assistant", "Hi!"),
        Turn("user", "I need help.", '"I need help." w1-w3 urgency=high evidence=good'),
    ]
    settings = Settings(use_prosody=True, reply_policy="policy")
    generate_reply(llm, settings, history, lambda p, _: True)
    prompt = llm.requests[0]
    assert "tone=angry" not in prompt and "urgency=high" not in prompt
    assert "Lead with the answer" in prompt and POLICY_GUIDANCE in prompt
    assert "Hi." in prompt and RANKING_GUIDANCE not in prompt
    assert history[0].cue_suffix
    with pytest.raises(ValueError):
        Settings(reply_policy="other")


def test_learned_planner_has_an_identical_text_control_and_honors_weak_voicing(tmp_path):
    import json
    from types import SimpleNamespace

    from inkling_duplex.engine import plan_turn

    path = tmp_path / "planner.json"
    path.write_text(json.dumps(dict(text=dict(bias=-1, weights={}), voice=dict(bias=0, weights={"terminal:rise": 2}),
                                    threshold=0, strength=1)))
    message = Turn("user", "We should see", '"We should see" w1-w3 terminal=rise length=usual rate=stable evidence=good')
    options = dict(affect_encoder="v6", planner_checkpoint=str(path))
    learned = Settings(reply_policy="planner", **options)
    text = Settings(reply_policy="planner-text", **options)
    assert learned.system == text.system and POLICY_GUIDANCE in learned.system
    assert "Leave room" in plan_turn(learned, [message])[0][0].text
    assert plan_turn(text, [message])[0][0].text == message.text
    assert plan_turn(learned, [message], span=SimpleNamespace(evidence="weak"))[0][0].text == message.text
    assert not plan_turn(learned, [message])[1]
    with pytest.raises(ValueError, match="planner"):
        Settings(reply_policy="guarded", planner_checkpoint=str(path))


@pytest.mark.parametrize(
    "mode, encoder, allowed",
    [("guarded", None, False), ("policy", None, True), ("policy", "new", False)],
)
def test_span_intensity_is_calibrated_only_for_v5_compact_policy(monkeypatch, mode, encoder, allowed):
    from inkling_duplex import engine

    seen = []
    original = engine.plan_reply

    def capture(*args, **kwargs):
        seen.append(kwargs.pop("span"))
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "plan_reply", capture)
    settings = Settings(reply_policy=mode, use_span_policy=True, affect_encoder=encoder)
    span = object()
    engine.plan_turn(settings, [Turn("user", "I'm not sure.")], span=span)
    assert seen == [span if allowed else None]


@pytest.mark.parametrize("exception", (TypeError, ValueError))
def test_voice_failure_never_retries_without_style(exception):
    from inkling_duplex.engine import synthesize_with_style

    seen = []

    class Voice:
        def synthesize(self, text, *, style=None):
            seen.append(style)
            if style is not None:
                raise exception("voice failure")

    with pytest.raises(exception, match="voice failure"):
        synthesize_with_style(Voice(), "Thanks", "warm")
    assert seen == ["warm"]
