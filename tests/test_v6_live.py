from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def test_measured_onset_uses_output_samples_and_refuses_missing_audio(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from types import SimpleNamespace

    from v6_live import measure

    log = tmp_path / "timing.json"
    path = log.with_suffix(".wav")
    summary = {
        "events": [{"type": "endpoint", "heard": "what is that", "t": 1.0}],
        "history": [
            {"role": "user", "text": "what is that", "cue_suffix": "evidence=good"},
            {"role": "assistant", "text": "I see."},
        ],
        "timings": [{"kind": "affect", "seconds": 0.001}],
        "endpoint_to_audio_s": [0.1],
    }
    llm = SimpleNamespace(streams=[{"complete": True, "first_token_s": 0.08}])
    voice = SimpleNamespace(calls=[{"style": {"speed": 1.01}}])
    signal = np.zeros(48000, np.float32)
    sf.write(path, signal, 24000)
    assert not measure(summary, log, llm, voice)["valid"]
    signal[30000:33000] = 0.25
    sf.write(path, signal, 24000)
    report = measure(summary, log, llm, voice)
    assert report["audio_after_endpoint_s"] == pytest.approx(0.25)
    assert report["valid"] and report["styles"] == 1
    summary["history"][-1]["text"] = "tone=angry"
    assert not measure(summary, log, llm, voice)["valid"]


def test_vad_reset_context_and_stream_equivalence_leave_samples_alone():
    from faster_whisper.vad import get_vad_model

    from inkling_duplex.speech import VAD_FRAME, SileroStream

    x = np.random.default_rng(17).normal(0, 0.05, VAD_FRAME * 48).astype(np.float32)
    copy = x.copy()
    expected = get_vad_model()(np.pad(x, (0, VAD_FRAME))).reshape(-1)[:-1]
    detector = SileroStream()
    single = np.array([detector.feed(block) for block in x.reshape(-1, VAD_FRAME)])
    np.testing.assert_allclose(single, expected, atol=1e-6)
    np.testing.assert_allclose(detector.frame_probabilities(x), expected, atol=1e-6)
    np.testing.assert_array_equal(x, copy)
    assert detector.frame_probabilities(x[:10]).size == 0
    with pytest.raises(ValueError):
        detector.feed(x[:128])
    with pytest.raises(ValueError):
        detector.feed(np.full(VAD_FRAME, np.nan))


def test_missing_optional_silero_package_keeps_streaming_vad(monkeypatch):
    import sys

    from inkling_duplex.speech import VoiceActivity

    monkeypatch.setitem(sys.modules, "silero_vad", None)
    vad = VoiceActivity()
    x = np.zeros(512, np.float32)
    p = vad.feed(x)
    assert 0 <= p < 0.1
    vad.reset()
    assert p == vad.feed(x)


def test_live_timing_links_each_utterance_to_the_same_encoder_and_planner(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_live import measure

    path = tmp_path / "turn.json"
    sf.write(path.with_suffix(".wav"), np.r_[np.zeros(1500), np.ones(500) * 0.25], 1000)
    token = {"word_index": None, "event_scores": {"laugh": 0.1}}
    summary = {
        "history": [
            {"role": "user", "text": "Okay", "cue_suffix": ""},
            {"role": "assistant", "text": "Hi."},
        ],
        "events": [
            {
                "type": "endpoint",
                "t": 1.0,
                "heard": "Okay",
                "check": {"action": "hold"},
                "acoustic_units": {"tokens": [token, {"word_index": 0}]},
            }
        ],
        "timings": [
            {"kind": "affect", "seconds": 0.002},
            {"kind": "turn", "seconds": 0.01},
        ],
        "endpoint_to_audio_s": [0.46],
        "last_voice_to_audio_s": [1.12],
    }
    result = measure(summary, path, SimpleNamespace(streams=[]), SimpleNamespace(calls=[]))
    assert result["valid"] and result["earliest_pcm_after_last_voice_s"] == pytest.approx(1.16)
    assert result["check_actions"] == ["hold"] and result["checks"] == 1
    assert result["token_pairs"] == 2 and result["word_aligned_pairs"] == result["scored_pairs"] == 1
    assert result["stage_ms"]["turn"] == 10.0
