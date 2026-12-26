import pytest

from inkling_duplex.engine import Settings, generate_reply, plan_turn
from inkling_duplex.fdb import load_settings
from inkling_duplex.llm import Turn


class RecordingDecode:
    def __init__(self):
        self.prompts = []

    def stream(self, prompt, stats):
        self.prompts.append(prompt)
        yield "Here's an answer."


@pytest.mark.parametrize("policy", ["raw", "guarded", "policy", "planner-text", "planner", "check-text"])
def test_opt_in_calculation_uses_raw_final_words_and_skips_generation(policy):
    settings = Settings(reply_policy=policy, use_reasoning=True)
    user = Turn("user", "Is twenty plus forty at least sixty?", '"No" urgency=high')
    llm = RecordingDecode()
    utterances, trace = [], {}
    generate_reply(llm, settings, [user], lambda phrase, _: utterances.append(phrase), decision=trace)
    assert not llm.prompts
    assert utterances == ["Yes, that's 60."]
    assert trace["source"] == "reasoning" and trace["action"] == "answer"
    assert trace["domain"]
    assert not ({"transcript", "text", "reply"} & trace.keys())


def test_verified_mode_is_opt_in_and_preserves_generation_and_previous_turns():
    user = Turn("user", "Is twenty plus forty at least sixty?")
    assert not plan_turn(Settings(), [user])[1]
    assert not plan_turn(Settings(use_reasoning=True, system="Speak in Italian."), [user])[1]
    assert not plan_turn(Settings(use_reasoning=True), [Turn("assistant", "Hi"), user])[1]
    for text in ("Wait, is 2 plus 2 four?", "Repeat is 5 times 5 more than 30.", "How do I study math?"):
        question = Turn("user", text)
        a = plan_turn(Settings(reply_policy="policy"), [question])
        b = plan_turn(Settings(reply_policy="policy", use_reasoning=True), [question])
        assert a == b


def test_precedence_and_settings_round_trip():
    assert not load_settings(None).use_reasoning
    settings = load_settings('{"reply_policy":"planner-text","use_reasoning":true}')
    direct = Turn("user", "What's the guest Wi-Fi password?")
    baseline = plan_turn(Settings(reply_policy="planner-text"), [direct])
    assert plan_turn(settings, [direct]) == baseline and baseline[1]
    with pytest.raises(TypeError):
        load_settings('{"use_reasoning":"false"}')


@pytest.mark.parametrize("speculate", [False, True])
@pytest.mark.parametrize(("source", "text"), [
    ("reasoning", "Is twenty plus forty at least sixty?"),
    ("grounding", "What gate is my train boarding at?"),
])
def test_direct_route_is_only_logged_on_the_final_endpoint(tmp_path, speculate, source, text):
    import numpy as np
    import soundfile as sf

    from inkling_duplex.live import FileSource, LiveComponents, converse
    from inkling_duplex.speech import EnergyVoiceActivity, StaticTurnEnd

    class Voice(RecordingDecode):
        def transcribe(self, audio):
            return text

        def synthesize(self, phrase):
            return np.full(480, 0.1, dtype=np.float32)

    voice = Voice()
    settings = Settings(use_reasoning=True, use_grounding=True, reply_policy="policy", end_silence_s=0.55, speculate=speculate)
    path = tmp_path / "turn.wav"
    audio = np.sin(np.arange(16_000) * 0.05).astype(np.float32) * 0.2
    sf.write(path, audio, 16_000)
    data = converse(FileSource(path, tail_s=2, realtime=False), settings, "unused",
                    components=LiveComponents(voice, EnergyVoiceActivity(), StaticTurnEnd(), voice, voice))
    events = [row for row in data["events"] if "decision" in row]
    assert len(events) == 1 and events[0]["type"] == "endpoint"
    assert events[0]["decision"]["source"] == source
    assert not voice.prompts
