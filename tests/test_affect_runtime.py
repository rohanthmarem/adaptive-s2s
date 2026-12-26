from dataclasses import asdict

import numpy as np
import pytest
import torch

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer, CausalProsodyStudent, ProsodyQuantiles
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.engine import Settings, preview_prosody
from inkling_duplex.llm import Turn, render_prompt


@pytest.fixture
def encoder(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(12)
        model = StreamingAffect(EncoderConfig(width=32, layers=2)).eval()
    target = tmp_path / "encoder.pt"
    torch.save({"config": asdict(model.cfg), "weights": model.state_dict()}, target)
    return AffectRuntime.load(target)


def sample():
    t = np.arange(32000 + 407, dtype=np.float32) / 16000
    return 0.3 * np.sin(2 * np.pi * (180 + 2 * t) * t)


def test_acoustic_tokens_follow_word_times_but_never_enter_the_prompt(encoder):
    student = CausalProsodyStudent(with_affect_head=True, with_ranking_head=True).eval()
    plain = CausalProsodyAnalyzer(student, affect=encoder)
    units = AcousticUnits(torch.eye(32), torch.zeros(32), lag=2)
    augmented = CausalProsodyAnalyzer(student, affect=AffectRuntime(encoder.model, units=units))
    audio = sample()
    words = [("I", 0.0, 0.16), ("see", 0.40, 1.9)]
    old, _ = preview_prosody(plain, audio, "I see", words)
    new, _ = preview_prosody(augmented, audio, "I see", words)
    assert "acoustic_units" not in old.to_dict()
    trace = new.to_dict()["acoustic_units"]
    assert [t["word_index"] for t in trace["tokens"][:6]] == [0, 0, None, None, None, 1]
    assert len(trace["tokens"]) == 23 and trace["delay_ms"] == 160
    assert (new.formatted, new.style, new.ranking_logits) == (old.formatted, old.style, old.ranking_logits)
    unaligned, _ = preview_prosody(augmented, audio, "I see", [])
    assert not unaligned.acoustic_units["words"]
    assert all(t["word_index"] is None for t in unaligned.acoustic_units["tokens"])


def test_rank_fusion_checks_identity_and_changes_only_the_requested_axis(encoder):
    student = CausalProsodyStudent(with_ranking_head=True).eval()
    rank = {"base_sha": "specific",
            "urgency": {"base": 1, "bias": 0, "direction": torch.zeros(64)},
            "hesitation": {"base": 0.5, "bias": 2, "direction": torch.zeros(64)}}
    mixed = AffectRuntime(encoder.model, rank_fusion=rank)
    with pytest.raises(ValueError, match="matching base"):
        CausalProsodyAnalyzer(student, affect=mixed)
    student.checkpoint_sha = "specific"
    stream = mixed.stream()
    stream.push(sample()[:1280])
    result = CausalProsodyAnalyzer(student, affect=mixed).analyze(sample(), "I see", affect_stream=stream)
    reference = CausalProsodyAnalyzer(student).analyze(sample(), "I see")
    assert result.ranking_logits["urgency"] == pytest.approx(reference.ranking_logits["urgency"])
    assert result.ranking_logits["hesitation"] == pytest.approx(0.5 * reference.ranking_logits["hesitation"] + 2)
    assert result.evidence == reference.evidence


def test_stream_handles_incomplete_tail_and_stale_prefix(encoder):
    audio = sample()
    stream = encoder.stream()
    stream.push(audio[:1280])
    stream.push(audio[1280:12800])
    older = stream.predict(7)
    full = stream.complete(audio)
    baseline = encoder.stream().complete(audio).predict(25)
    assert full.predict(25)["probs"] == pytest.approx(baseline["probs"], abs=2e-6)
    assert full.predict(7)["probs"] == pytest.approx(older["probs"], abs=2e-6)
    assert full.samples == 32000
    replacement = stream.complete(-audio[:16000])
    assert replacement is not stream
    assert replacement.samples == 15360
    assert encoder.stream().complete(audio[:1000]).predict(1) is None
    with pytest.raises(ValueError):
        stream.push(audio[:15])


def test_only_affect_changes_and_a_speculative_preview_does_not_commit(encoder):
    student = CausalProsodyStudent(with_affect_head=True, with_ranking_head=True).eval()
    base = CausalProsodyAnalyzer(student)
    with torch.no_grad():
        encoder.model.head[1].weight.zero_()
        encoder.model.head[1].bias.zero_()
        encoder.model.head[1].bias[5] = 20
    hybrid = CausalProsodyAnalyzer(student, ProsodyQuantiles(), affect=encoder)
    audio = sample()
    ordinary, old_state = preview_prosody(base, audio, "I see", [])
    stream = encoder.stream()
    stream.push(audio[:1280])
    upgraded, new_state = preview_prosody(hybrid, audio, "I see", [], affect_stream=stream)
    assert ordinary.ranking_logits == upgraded.ranking_logits
    np.testing.assert_array_equal(old_state.speaker_tick_ema, new_state.speaker_tick_ema)
    assert old_state.speaker_turns_seen == new_state.speaker_turns_seen == 1
    assert hybrid.state.speaker_turns_seen == 0
    assert upgraded.style.tone == "sad"
    assert upgraded.spans[-1].affect_probs["sad"] > 0.99
    prompt = render_prompt("Reply", [Turn("user", "I see", upgraded.formatted)])
    assert "tone=sad" in prompt
    silent = hybrid.analyze(np.zeros_like(audio), "I see")
    assert "tone=" not in silent.formatted
    assert silent.style.tone == "neutral"


def test_encoder_configuration_is_explicit(encoder, tmp_path):
    no_model = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError):
        CausalProsodyAnalyzer.from_checkpoint(affect_path=no_model)
    with pytest.raises(ValueError):
        CausalProsodyAnalyzer(affect=encoder)
    assert Settings(affect_encoder="x.pt").use_prosody


def test_confidence_controls_only_the_discrete_tone(encoder):
    with pytest.raises(ValueError, match="probability"):
        AffectRuntime(encoder.model, {"tone_threshold": float("nan")})
    student = CausalProsodyStudent(with_affect_head=True, with_ranking_head=True).eval()
    with torch.no_grad():
        encoder.model.head[1].weight.zero_()
        encoder.model.head[1].bias.zero_()
        encoder.model.head[1].bias[5] = 1.8
    audio = sample()
    base = CausalProsodyAnalyzer(student, affect=encoder).analyze(audio, "I see")
    filtered = AffectRuntime(encoder.model, {"tone_threshold": 0.5})
    restrained = CausalProsodyAnalyzer(student, affect=filtered).analyze(audio, "I see")
    assert "tone=sad" in base.formatted and base.spans[-1].affect_probs["sad"] < 0.5
    assert "tone=" not in restrained.formatted
    assert base.ranking_logits == restrained.ranking_logits
    for left, right in zip(base.spans, restrained.spans, strict=True):
        assert asdict(left) | {"tone": ""} == asdict(right)
    assert Settings().affect_encoder is None
    with pytest.raises(ValueError):
        AffectRuntime(encoder.model, {"temperature": 0})


def test_waveform_filters_are_prefix_exact_and_reusable(tmp_path):
    from adaptive_s2s.causal_frontend import CausalSpeechStem

    stem = CausalSpeechStem(12).eval()
    model = StreamingAffect(EncoderConfig(features=54, width=32, layers=1)).eval()
    path = tmp_path / "hybrid.pt"
    torch.save({"weights": model.state_dict(), "config": asdict(model.cfg), "stem": stem.state_dict()}, path)
    runtime = AffectRuntime.load(path)
    a = sample()[:3 * 1280]
    stream = runtime.stream()
    for piece in np.split(a, 3):
        stream.push(piece)
    whole = runtime.stream().complete(a)
    torch.testing.assert_close(torch.cat(stream.segments, 1), whole.segments[0], atol=3e-5, rtol=1e-5)
    assert stream.waveform_tail.shape == (1, 80)
    assert stream.predict(1)["probs"] == pytest.approx(whole.predict(1)["probs"], abs=1e-5)
    with pytest.raises(ValueError):
        stem.features(torch.zeros(1, 111))
