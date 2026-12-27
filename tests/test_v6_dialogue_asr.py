import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def args(**extra):
    values = {
        "encoder": Path("encoder"),
        "word_timing": Path("clock.npz"),
        "word_focus": Path("focus.json"),
        "event_head": Path("delivery.json"),
        "endpoint": "energy",
        "streaming_asr": "gamma_text",
    }
    return SimpleNamespace(**(values | extra))


def test_replay_preserves_v5_and_full_utterance_paths():
    from v6_live import options_for, streaming_options

    plain = args(streaming_asr=None)
    assert streaming_options(plain) == {}
    assert options_for(plain, "bundle")["word_timing"] == "clock.npz"
    assert options_for(plain, "v5")["affect_encoder"] is None
    with pytest.raises(ValueError, match="v5"):
        options_for(args(), "v5")


def test_clock_coverage_is_explicit_and_aligned_once():
    from v6_live import options_for, streaming_options

    value = options_for(args(), "bundle")
    assert value["word_timing"] is None
    assert value["word_focus"] == "focus.json"
    with pytest.raises(ValueError, match="timing"):
        streaming_options(args(word_timing=None))
    with pytest.raises(ValueError, match="stream"):
        streaming_options(args(streaming_asr="unknown"))


@pytest.mark.parametrize("name,native", [("gamma_text", False), ("gamma_native", True)])
def test_pinned_stream_options_bind_every_utterance_to_requested_encoder(
    monkeypatch, name, native
):
    import decode_live_asr_assets
    import v6_live

    events = []

    def load(**kwargs):
        events.append(kwargs)
        return SimpleNamespace(close=lambda: events.append("closed"))

    monkeypatch.setitem(
        sys.modules,
        "decode_live_asr_gamma.pipeline",
        SimpleNamespace(StreamingASR=SimpleNamespace(load=load)),
    )
    monkeypatch.setattr(
        decode_live_asr_assets, "verify", lambda: events.append("verify")
    )
    config = v6_live.streaming_options(args(streaming_asr=name))
    assert events == ["verify"]
    for _ in range(2):
        entry = v6_live.streaming_arguments(config)
        assert list(entry) == ["streaming_asr"]
        entry["streaming_asr"].close()
    expected = {
        "bundle": Path("encoder"),
        "head_path": Path("clock.npz"),
        "native_times": native,
    }
    assert events == ["verify", expected, "closed", expected, "closed"]
    assert v6_live.streaming_arguments({}) == {}
