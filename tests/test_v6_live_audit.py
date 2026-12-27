import pytest

from scripts.v6_live_audit import forwarded, matched_latency, tagged


def test_delivery_proof_requires_current_user_not_history_or_instructions():
    phrase = '"I think so" heard=filled_pause@480ms'
    prompt = f"You heard=filled_pause@480ms <|message_user|><|content_text|>{phrase}<|end_message|><|message_model|><|content_text|>"
    assert forwarded(phrase, prompt)
    assert not forwarded(
        phrase,
        prompt
        + "yeah<|end_message|><|message_user|><|content_text|>ok<|end_message|><|message_model|><|content_text|>",
    )
    assert not forwarded(phrase, "User says " + phrase)
    assert not forwarded("", prompt)


def test_spoken_text_mention_does_not_count_as_an_alert():
    assert not tagged('"heard=filled_pause@w1" w1 rate=stable')
    assert tagged('"uh" w1 heard=filled_pause@w1')
    assert tagged('"of course" w2 heard=filled_pause@1250ms')
    assert not tagged('"of course" w2 heard=filled_pause@12')
    assert not tagged('"of course" w2 heard=filled_pause@12msx')
    assert not tagged("heard=filled_pause@235ms")


def test_matched_latency_excludes_multiturn_for_all_arms_and_reports_denominator():
    runs = {
        "previous": {"a": 0.8, "b": None, "c": 1.0, "d": 2.2},
        "trial": {"a": 1.0, "b": 1.2, "c": 1.0, "d": None},
    }
    result = matched_latency(runs)
    assert result["complete"] == 2 and result["files"] == 4
    assert result["medians"] == {"previous": 0.9, "trial": 1.0}
    runs["trial"].pop("a")
    with pytest.raises(ValueError):
        matched_latency(runs)
    with pytest.raises(ValueError):
        matched_latency({"v5": {"a": float("nan")}})


def test_history_alone_does_not_imply_language_model_read_the_cue():
    from scripts.v6_live_audit import row_evidence

    suffix = '"uh" w1 heard=filled_pause@w1'
    event = {
        "type": "endpoint",
        "heard": "uh",
        "audio_start_sample": 8000,
        "decision": {"source": "policy"},
        "acoustic_units": {
            "alerts": [{"start_ms": 0, "end_ms": 300, "event": "filled_pause"}]
        },
    }
    run = {
        "users": 1,
        "prompts": 0,
        "cue_suffixes": [suffix],
        "styles": 1,
        "delivered_ms": [650],
    }
    summary = {"history": [{"role": "user", "cue_suffix": suffix}], "events": [event]}
    trace = {
        "synthesis_calls": [{"text": "Thanks.", "style": {"speed": 1.06}}],
        "streams": [],
    }
    counts = row_evidence(run, summary, trace)
    assert counts["events_to_history"] == counts["direct_policy"] == 1
    assert counts["events_to_prompt"] == 0
    run["delivered_ms"] = [150]
    with pytest.raises(ValueError):
        row_evidence(run, summary, trace)


def test_identical_float_wavs_can_have_different_peak_metadata(tmp_path):
    import soundfile as sf

    from scripts.v6_live_audit import pcm_identity, signature

    path = tmp_path / "clip.wav"
    sf.write(path, [0.0, 0.1, -0.2, 0.3], 16000, subtype="FLOAT")

    def identify():
        return pcm_identity(
            {
                "path": str(path),
                "sha256": signature(path),
                "start_sample": 0,
                "end_sample": 4,
            }
        )

    original = identify()
    raw = bytearray(path.read_bytes())
    raw[raw.index(b"PEAK") + 12] ^= 1
    path.write_bytes(raw)
    assert identify() == original
    raw[-2] ^= 1
    path.write_bytes(raw)
    assert identify() != original
    with pytest.raises(ValueError):
        pcm_identity(original | {"path": str(path), "sha256": "bad"})
