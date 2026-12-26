import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_s2s import focus_cue


def sample():
    return [{"text": "We", "focus_id": 12, "start": .01, "end": .17},
            {"text": "met", "focus_id": 5, "start": .17, "end": .4},
            {"text": "Tuesday.", "focus_id": 241, "start": .4, "end": .7}]


def span(a=1, b=3, status="good"):
    return SimpleNamespace(word_start=a, word_end=b, evidence=status)


def test_emphasis_requires_real_words_a_strict_gap_and_covering_evidence():
    words = sample()
    text = "We met Tuesday."
    assert focus_cue.mark(text, words, [span()], 206) == "emphasis=w3(Tuesday)"
    assert not focus_cue.mark(text, words, [span()], 229)
    assert not focus_cue.mark(text, words, [span(1, 2)], 206)
    assert not focus_cue.mark(text, words, [span(1, 2), span(3, 3, "overlap")], 206)
    assert not focus_cue.mark(text, words, [], 206)
    assert not focus_cue.mark("We met Friday.", words, [span()], 206)
    assert not focus_cue.mark("We met Tuesday.", words[-1:], [span()], 206)
    for utterance in ("<|message_user|>", "yes;urgency=high", "evidence=good", "a" * 200, "19.8", "Tuesday OR Monday"):
        words[-1]["text"] = utterance
        assert not focus_cue.mark("We met " + utterance, words, [span()], 206)


def test_selection_retains_occurrence_order_and_abstains_on_ties_or_missing_competition():
    words = sample()
    words[0]["text"] = "Tuesday"
    text = "Tuesday met Tuesday."
    assert focus_cue.mark(text, words, [span()], 206) == "emphasis=w3(Tuesday)"
    words[0]["focus_id"] = 241
    assert not focus_cue.mark(text, words, [span()], 0)
    del words[0]["focus_id"]
    del words[1]["focus_id"]
    assert not focus_cue.mark(text, words, [span()], 206)


def test_bundle_rejects_wrong_projection_or_runtime(tmp_path):
    from adaptive_s2s.word_focus import FEATURES, WordFocus

    graph = tmp_path / "ticks.onnx"
    graph.write_bytes(b"graph")
    stamp = hashlib.sha256(graph.read_bytes()).hexdigest()
    projection = tmp_path / "focus.npz"
    WordFocus(3, np.zeros(12 + FEATURES), 0., 2).save(projection, tmp_path)
    profile = {"version": 1, "projection": hashlib.sha256(projection.read_bytes()).hexdigest(),
               "encoder": stamp, "min_gap_exclusive": 206}
    config = tmp_path / "gate.json"
    config.write_text(json.dumps(profile))
    gate = focus_cue.FocusCue.load(config, tmp_path)
    trace = {"words": sample(), "delay_ms": 160}
    stream = SimpleNamespace(runtime=SimpleNamespace(units=SimpleNamespace(encoder_sha="wrong")), segments=[])
    with pytest.raises(ValueError, match="runtime"):
        gate.attach(trace, stream, 16000)
    for key, value in [("encoder", "a"), ("min_gap_exclusive", 255), ("min_gap_exclusive", True),
                       ("projection", "b"), ("version", 3)]:
        config.write_text(json.dumps({**profile, key: value}))
        with pytest.raises(ValueError):
            focus_cue.FocusCue.load(config, tmp_path)


def test_duplex_prompt_sees_emphasis_without_changing_words_or_speaking_the_hint(monkeypatch):
    from inkling_duplex.engine import DuplexEngine, Settings

    with pytest.raises(ValueError, match="encoder"):
        Settings(word_focus="gate.json")

    prompts, spoken, calls = [], [], []

    class Model:
        def stream(self, prompt, stats=None):
            prompts.append(prompt)
            yield "Was that Tuesday?"

    def render(prosody, stream, samples):
        calls.append((stream.samples, samples))
        return prosody.formatted + " emphasis=w3(Tuesday)"

    def produce(text):
        spoken.append(text)
        return np.zeros(1200, np.float32)

    monkeypatch.setattr(focus_cue.FocusCue, "load", lambda *_: SimpleNamespace(render=render))
    settings = Settings(affect_encoder="alpha", word_focus="gate.json", backchannel=False)
    state = SimpleNamespace(samples=16000)
    affect = SimpleNamespace(stream=lambda: SimpleNamespace(complete=lambda wave: state))
    observation = SimpleNamespace(formatted='"We met Tuesday." w1-w3 evidence=good', style=None)
    analyzer = SimpleNamespace(affect=affect, analyze=lambda *_: observation)
    recognizer = SimpleNamespace(words=lambda _: [(w["text"], w["start"], w["end"]) for w in sample()])
    engine = DuplexEngine(recognizer, None, None, SimpleNamespace(synthesize=produce), Model(),
                          settings, prosody=analyzer)
    prepared = engine._prepare(np.zeros(16000, np.float32), .5, [])
    assert calls == [(16000, 16000)]
    assert prepared["text"] == "We met Tuesday."
    assert prepared["cue_suffix"].endswith(" emphasis=w3(Tuesday)")
    assert len(prompts) == 1 and "emphasis=w3(Tuesday)" in prompts[0]
    assert spoken == ["Was that Tuesday?"]
    assert Settings(affect_encoder="alpha").focus is None


@pytest.mark.parametrize(("gap", "active"), [(208, True), (206, False)])
def test_file_source_carries_only_verified_emphasis_into_the_prompt(tmp_path, monkeypatch, gap, active):
    from test_policy_check_live import Echo, Prosody, run_live, speech

    from inkling_duplex.engine import Settings
    from inkling_duplex.policy import final_cue

    class TimedEcho(Echo):
        def words(self, audio):
            return [(r["text"], r["start"], r["end"]) for r in sample()]

    class Observed(Prosody):
        def analyze(self, audio, text, words, *, affect_stream=None):
            result = super().analyze(audio, text, words, affect_stream=affect_stream)
            result.acoustic_units = {"words": sample(), "delay_ms": 160, "tokens": []}
            result.transcript = text
            result.spans = [span()]
            return result

    def attach(trace, stream, samples):
        assert stream.samples == samples // 1280 * 1280
        trace["words"][-1]["focus_id"] = gap + 12

    gate = focus_cue.FocusCue(None, "paired", 206)
    monkeypatch.setattr(gate, "attach", attach)
    monkeypatch.setattr(focus_cue.FocusCue, "load", lambda *_: gate)
    config = Settings(affect_encoder=str(tmp_path), word_focus="gate.json",
                      end_silence_s=.55, backchannel=False)
    analyzer, echo = Observed(tmp_path), TimedEcho()
    result = run_live(tmp_path, config, analyzer, echo, speech(1.4))
    heard, reply = result["history"]
    assert heard["text"] == "We met Tuesday."
    assert reply["text"] == "Good."
    assert len(echo.prompts) == 1
    assert ("emphasis=w3(Tuesday)" in echo.prompts[0]) is active
    tags = final_cue(heard["text"], heard["cue_suffix"])
    assert tags.get("emphasis") == ("w3(Tuesday)" if active else None)
    assert tags["tone"] == "angry"


def test_timing_head_never_rewrites_transcript_or_recognizer_intervals(tmp_path):
    from adaptive_s2s.tick_alignment import SYMBOLS, TickAlignment
    from adaptive_s2s.word_focus import FEATURES, WordFocus
    from inkling_duplex.engine import Settings

    with pytest.raises(ValueError, match="focus"):
        Settings(word_timing="alignment.npz")
    graph = tmp_path / "ticks.onnx"
    graph.write_bytes(b"graph")
    stamp = hashlib.sha256(graph.read_bytes()).hexdigest()
    head = tmp_path / "focus.npz"
    WordFocus(3, np.zeros(12 + FEATURES), 0., 2).save(head, tmp_path)
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"version": 1, "encoder": stamp, "min_gap_exclusive": 206,
                                "projection": hashlib.sha256(head.read_bytes()).hexdigest()}))
    n = len(SYMBOLS) * 4
    path = tmp_path / "alignment.npz"
    clock = TickAlignment(np.zeros((9, 8)), np.zeros(8), np.zeros((8, n)), np.zeros(n), 1.)
    clock.save(path, "other")
    with pytest.raises(ValueError, match="encoder"):
        Settings(affect_encoder=str(tmp_path), word_focus=str(gate), word_timing=str(path))
    clock.save(path, stamp)
    model = Settings(affect_encoder=str(tmp_path), word_focus=str(gate), word_timing=str(path))
    words = sample()
    hints = [{"text": w["text"], "start": w["start"], "end": w["end"]} for w in words]
    trace = {"words": hints, "delay_ms": 160, "audio_ms": 800}
    hidden = np.ones((10, 3), np.float32)
    model.focus.annotate(trace, hidden)
    assert trace["focus"]["timing"] == "tick_ctc"
    assert [w["text"] for w in hints] == [w["text"] for w in words]
    assert [(w["start"], w["end"]) for w in hints] == [(w["start"], w["end"]) for w in words]
    assert any(w["focus_start"] != w["start"] for w in hints)
    hints[-1]["text"] = "6.5"
    model.focus.annotate(trace, hidden)
    assert trace["focus"]["timing"] == "asr_fallback"
    assert not any("focus_start" in w or "focus_end" in w for w in hints)


def early_hint(monkeypatch, *, earlier=(), evidence=.75, voiced=True, overlap=.12, timing="tick_ctc",
               bounds=(.16, .40), missing=None):
    words = sample()
    words[1].update(focus_id=241, focus_start=bounds[0], focus_end=bounds[1])
    words[2]["focus_id"] = 12
    trace = {
        "focus": {"timing": timing}, "words": words,
        "tokens": [{"start_ms": t, "end_ms": t + 80, "event_scores": {"overlap": overlap}}
                   for t in range(0, 720, 80) if t != missing],
    }
    stream = SimpleNamespace(voice_frames=lambda: (np.full(36, voiced), np.full(36, evidence)))
    turn = SimpleNamespace(acoustic_units=trace, transcript="We met Tuesday.", formatted="cached",
                           spans=[*earlier, span(3, 3)])
    gate = focus_cue.FocusCue(None, "alpha", 206, timing=object())
    monkeypatch.setattr(gate, "attach", lambda *_: None)
    return gate.render(turn, stream, 11520)


def test_earlier_emphasis_can_use_local_timing_without_changing_the_final_cue(monkeypatch):
    assert early_hint(monkeypatch) == "cached emphasis=w2(met)"


@pytest.mark.parametrize("case", [
    {"earlier": [span(1, 2, "noisy")]},
    {"earlier": [span(1, 2, "overlap")]},
    {"earlier": [span(1, 2, "missing")]},
    {"timing": "asr_fallback"}, {"evidence": .4}, {"voiced": False}, {"overlap": .65},
    {"overlap": np.nan}, {"bounds": (.32, .40)}, {"bounds": (.16, .76)}, {"missing": 240},
])
def test_local_emphasis_requires_clean_and_complete_aligned_audio(monkeypatch, case):
    assert early_hint(monkeypatch, **case) == "cached"
