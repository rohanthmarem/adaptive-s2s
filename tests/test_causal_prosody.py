import numpy as np
import pytest
import torch

from adaptive_s2s.causal_prosody import (
    CAUSAL_FEATURES,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    CausalProsodyStudent,
    ProsodyQuantiles,
    SpanCue,
    extract_causal_frames,
    format_cue_suffix,
    style_directive_from_cues,
)
from adaptive_s2s.delivery_model import HOP, RATE, STEPS


def _sine_chirp(duration_s: float, f0_start: float, f0_end: float, amp: float = 0.25) -> np.ndarray:
    n = int(round(duration_s * RATE))
    t = np.arange(n, dtype=np.float32) / RATE
    # Linear chirp in log-frequency (semitones)
    f_t = f0_start * ((f0_end / f0_start) ** (t / max(duration_s, 1e-4)))
    phase = 2.0 * np.pi * np.cumsum(f_t) / RATE
    # Add 2nd & 3rd harmonics so it behaves like a realistic voiced glottal pulse
    sig = amp * (0.6 * np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase))
    return sig.astype(np.float32)


def test_causal_acoustic_extractor_zero_future_leakage_and_chunk_invariance():
    rng = np.random.default_rng(7)
    prefix = _sine_chirp(2.4, 140.0, 210.0)
    tail_a = np.zeros(int(2.72 * RATE), dtype=np.float32)
    tail_b = rng.normal(0.0, 0.3, int(2.72 * RATE)).astype(np.float32)

    f_a, _, _ = extract_causal_frames(np.concatenate([prefix, tail_a]))
    f_b, _, _ = extract_causal_frames(np.concatenate([prefix, tail_b]))
    prefix_frames = len(prefix) // HOP
    assert np.array_equal(f_a[:prefix_frames], f_b[:prefix_frames])

    # Streaming chunk-by-chunk equals single-shot extraction bit-for-bit
    full = np.concatenate([prefix, tail_b])
    state = CausalAcousticState()
    chunks = []
    step = HOP * 7
    for i in range(0, (len(full) // HOP) * HOP, step):
        seg = full[i : min(i + step, (len(full) // HOP) * HOP)]
        c, _, state = extract_causal_frames(seg, state)
        chunks.append(c)
    streamed = np.concatenate(chunks, axis=0)
    assert np.allclose(streamed, f_b, atol=1e-6)


def test_causal_prosody_student_strict_prefix_invariance():
    torch.manual_seed(0)
    model = CausalProsodyStudent().eval()
    prefix = _sine_chirp(2.4, 150.0, 220.0)
    rest = _sine_chirp(2.72, 220.0, 110.0, amp=0.4)
    full = np.concatenate([prefix, rest])
    padded = np.concatenate([prefix, np.zeros_like(rest)])

    f_full, _, _ = extract_causal_frames(full)
    f_pad, _, _ = extract_causal_frames(padded)
    n_prefix_ticks = (len(prefix) // HOP) // STEPS

    out_full = model.predict_events(f_full)
    out_pad = model.predict_events(f_pad)
    assert np.allclose(out_full["event_probs"][:n_prefix_ticks], out_pad["event_probs"][:n_prefix_ticks], atol=1e-5)
    assert np.allclose(out_full["contour"][:n_prefix_ticks], out_pad["contour"][:n_prefix_ticks], atol=1e-5)


def test_analyzer_distinguishes_firm_falling_vs_trailing_rising_same_words():
    # Two separate fresh analyzers (same speaker history) on identical words "Friday works"
    firm_audio = _sine_chirp(0.70, 185.0, 130.0)
    trailing_audio = _sine_chirp(1.25, 145.0, 235.0)
    firm_words = [("Friday", 0.0, 0.35), ("works", 0.35, 0.70)]
    trailing_words = [("Friday", 0.0, 0.45), ("works", 0.45, 1.25)]

    a_firm = CausalProsodyAnalyzer(quantiles=ProsodyQuantiles())
    a_trail = CausalProsodyAnalyzer(quantiles=ProsodyQuantiles())
    r_firm = a_firm.analyze(firm_audio, "Friday works", firm_words)
    r_trail = a_trail.analyze(trailing_audio, "Friday works", trailing_words)

    assert r_firm.spans[0].terminal == "fall"
    assert r_trail.spans[0].terminal == "rise"
    assert r_trail.spans[0].length == "long"
    assert r_trail.hesitation_score > r_firm.hesitation_score
    assert r_firm.formatted.startswith('"Friday works" w1-w2 terminal=fall')
    assert r_trail.formatted.startswith('"Friday works" w1-w2 terminal=rise')
    assert r_trail.style.clarify_hint is True
    assert r_firm.style.clarify_hint is False


def test_missing_evidence_stays_explicit_and_does_not_overreact():
    silent = np.zeros(int(0.6 * RATE), dtype=np.float32)
    analyzer = CausalProsodyAnalyzer()
    res = analyzer.analyze(silent, "Friday works", [("Friday", 0.0, 0.3), ("works", 0.3, 0.6)])
    assert res.evidence == "missing"
    assert res.formatted == '"Friday works" evidence=missing'
    assert "terminal=" not in res.formatted
    assert res.style.clarify_hint is False
    assert res.style.speed == pytest.approx(1.0)

    # Noisy and overlap evidence also gate unreliable prosody tokens at the decoder
    noisy_span = SpanCue(1, 2, "rise", "long", "slower", "noisy", appeal_likely=True)
    assert noisy_span.to_compact_str() == "evidence=noisy"
    overlap_span = SpanCue(1, 2, "rise", "long", "slower", "overlap", uncertain_likely=True, overlap_prob=0.88)
    assert overlap_span.to_compact_str() == "evidence=overlap"
    ov_style = style_directive_from_cues([overlap_span])
    assert ov_style.evidence == "overlap"
    assert ov_style.clarify_hint is False

    # Good evidence with uncertain_likely emits explicit uncertain=likely cue
    unc_span = SpanCue(1, 2, "flat", "usual", "stable", "good", uncertain_likely=True)
    assert "uncertain=likely" in unc_span.to_compact_str()


def test_causal_prosody_v3_all_heads_strict_prefix_invariance():
    torch.manual_seed(1)
    model = CausalProsodyStudent(with_unit_head=True, with_stance_head=True, with_overlap_head=True).eval()
    prefix = _sine_chirp(2.4, 150.0, 220.0)
    rest = _sine_chirp(2.72, 220.0, 110.0, amp=0.4)
    full = np.concatenate([prefix, rest])
    padded = np.concatenate([prefix, np.zeros_like(rest)])

    f_full, _, _ = extract_causal_frames(full)
    f_pad, _, _ = extract_causal_frames(padded)
    n_prefix_ticks = (len(prefix) // HOP) // STEPS

    out_full = model.predict_events(f_full)
    out_pad = model.predict_events(f_pad)
    assert np.allclose(out_full["event_probs"][:n_prefix_ticks], out_pad["event_probs"][:n_prefix_ticks], atol=1e-5)
    assert np.allclose(out_full["overlap_probs"][:n_prefix_ticks], out_pad["overlap_probs"][:n_prefix_ticks], atol=1e-5)
    u_full = model.predict_unit_span(out_full["hidden"], 0, n_prefix_ticks)
    u_pad = model.predict_unit_span(out_pad["hidden"], 0, n_prefix_ticks)
    s_full = model.predict_stance_span(out_full["hidden"], 0, n_prefix_ticks)
    s_pad = model.predict_stance_span(out_pad["hidden"], 0, n_prefix_ticks)
    assert all(abs(u_full[k] - u_pad[k]) < 1e-5 for k in u_full)
    assert all(abs(s_full[k] - s_pad[k]) < 1e-5 for k in s_full)


def test_causal_prosody_v4_all_5_heads_strict_prefix_invariance_and_affect_gating():
    from adaptive_s2s.causal_prosody import AFFECT_LABELS

    torch.manual_seed(2)
    model = CausalProsodyStudent(
        with_unit_head=True, with_stance_head=True, with_overlap_head=True, with_affect_head=True
    ).eval()
    prefix = _sine_chirp(2.4, 150.0, 220.0)
    rest = _sine_chirp(2.72, 220.0, 110.0, amp=0.4)
    full = np.concatenate([prefix, rest])
    padded = np.concatenate([prefix, np.zeros_like(rest)])

    f_full, _, _ = extract_causal_frames(full)
    f_pad, _, _ = extract_causal_frames(padded)
    n_prefix_ticks = (len(prefix) // HOP) // STEPS

    out_full = model.predict_events(f_full)
    out_pad = model.predict_events(f_pad)
    a_full = model.predict_affect_span(out_full["hidden"], 0, n_prefix_ticks)
    a_pad = model.predict_affect_span(out_pad["hidden"], 0, n_prefix_ticks)
    assert a_full is not None and a_pad is not None
    assert set(a_full["probs"].keys()) == set(AFFECT_LABELS)
    assert all(abs(a_full["probs"][k] - a_pad["probs"][k]) < 1e-5 for k in AFFECT_LABELS)
    assert abs(a_full["valence"] - a_pad["valence"]) < 1e-5
    assert abs(a_full["arousal"] - a_pad["arousal"]) < 1e-5

    # Good evidence emits tone/valence/arousal; overlap/noisy/missing gates them out completely!
    ang_span = SpanCue(1, 3, "fall", "usual", "faster", "good", tone="angry", valence_bin="neg", arousal_bin="high")
    assert "tone=angry" in ang_span.to_compact_str()
    assert "valence=neg" in ang_span.to_compact_str()
    assert "arousal=high" in ang_span.to_compact_str()
    assert style_directive_from_cues([ang_span]).tone == "angry"
    assert "calm" in style_directive_from_cues([ang_span]).instruct

    ov_ang = SpanCue(1, 3, "fall", "usual", "faster", "overlap", tone="angry", valence_bin="neg", arousal_bin="high")
    assert ov_ang.to_compact_str() == "evidence=overlap"
    assert style_directive_from_cues([ov_ang]).tone == "neutral"

    # Borderline non-neutral tie abstains from discrete tone while still emitting calibrated valence/arousal
    va_only = SpanCue(1, 3, "flat", "usual", "slower", "good", tone="", valence_bin="neg", arousal_bin="low")
    s_va = va_only.to_compact_str()
    assert "tone=" not in s_va and "valence=neg" in s_va and "arousal=low" in s_va


def test_causal_prosody_v5_wider_architecture_strict_prefix_invariance():
    torch.manual_seed(5)
    model = CausalProsodyStudent(
        frame_dim=112,
        tick_dim=160,
        with_unit_head=True,
        with_stance_head=True,
        with_overlap_head=True,
        with_affect_head=True,
    ).eval()
    prefix = _sine_chirp(2.0, 140.0, 210.0)
    rest = _sine_chirp(2.4, 210.0, 110.0, amp=0.35)
    f_full, _, _ = extract_causal_frames(np.concatenate([prefix, rest]))
    f_pad, _, _ = extract_causal_frames(np.concatenate([prefix, np.zeros_like(rest)]))
    n_ticks = (len(prefix) // HOP) // STEPS
    o_full = model.predict_events(f_full)
    o_pad = model.predict_events(f_pad)
    a_full = model.predict_affect_span(o_full["hidden"], 0, n_ticks)
    a_pad = model.predict_affect_span(o_pad["hidden"], 0, n_ticks)
    assert a_full is not None and a_pad is not None
    assert all(abs(a_full["probs"][k] - a_pad["probs"][k]) < 1e-5 for k in a_full["probs"])
    assert abs(a_full["valence"] - a_pad["valence"]) < 1e-5


def test_format_cue_suffix_caps_spans_and_escapes_transcript():
    spans = [
        SpanCue(1, 2, "rise", "long", "slower", "good"),
        SpanCue(3, 4, "fall", "usual", "stable", "good"),
        SpanCue(5, 6, "flat", "short", "faster", "good"),
    ]
    out = format_cue_suffix('He said "Friday works"', spans, max_spans=2)
    assert out.startswith('"He said \\"Friday works\\"" ')
    assert out.count("evidence=") == 2
    assert style_directive_from_cues([]).evidence == "missing"


def test_cli_prosody_subcommand_on_synthetic_wav(tmp_path):
    import json
    import soundfile as sf
    from adaptive_s2s.cli import main

    wav_path = tmp_path / "sample.wav"
    out_path = tmp_path / "prosody.json"
    sf.write(wav_path, _sine_chirp(0.9, 140.0, 220.0), RATE)
    rc = main(["prosody", str(wav_path), "--text", "Friday works", "-o", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text())
    assert data["transcript"] == "Friday works"
    assert "terminal=rise" in data["formatted"]
    assert data["evidence"] in ("good", "noisy", "missing")

