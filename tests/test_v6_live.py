from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def test_measured_onset_uses_output_samples_and_refuses_missing_audio(
    monkeypatch, tmp_path
):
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
    for cue in ("heard=filled_pause@640ms", "emphasis=w4", "HEARD = filled_pause@w2"):
        voice.calls[0]["text"] = f"Hey {cue}"
        assert not measure(summary, log, llm, voice)["valid"]
        voice.calls[0].pop("text")
    llm.streams[0]["prompt"] = "A word heard=filled_pause@320ms"
    summary["history"][0]["cue_suffix"] = llm.streams[0]["prompt"]
    report = measure(summary, log, llm, voice)
    assert report["event_cues"] == report["event_prompts"] == 1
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


def test_live_timing_links_each_utterance_to_the_same_encoder_and_planner(
    monkeypatch, tmp_path
):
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
                "audio_start_sample": 2048,
                "heard": "Okay",
                "check": {"action": "hold"},
                "acoustic_units": {
                    "tokens": [token, {"word_index": 0}],
                    "alerts": [
                        {"event": "filled_pause", "start_ms": 160, "end_ms": 320}
                    ],
                },
            }
        ],
        "timings": [
            {"kind": "affect", "seconds": 0.002},
            {"kind": "turn", "seconds": 0.01},
        ],
        "endpoint_to_audio_s": [0.46],
        "last_voice_to_audio_s": [1.12],
    }
    result = measure(
        summary, path, SimpleNamespace(streams=[]), SimpleNamespace(calls=[])
    )
    assert result["valid"] and result[
        "earliest_pcm_after_last_voice_s"
    ] == pytest.approx(1.16)
    assert result["delivered_ms"] == [368]
    assert result["alerts"] == 1 and result["event_cues"] == 0
    assert result["check_actions"] == ["hold"] and result["checks"] == 1
    assert (
        result["token_pairs"] == 2
        and result["word_aligned_pairs"] == result["scored_pairs"] == 1
    )
    assert result["stage_ms"]["turn"] == 10.0


def test_events_require_bound_profile_before_loading_live_components(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_live import options_for

    args = SimpleNamespace(
        encoder=Path("v6"),
        endpoint="smart",
        word_focus=None,
        word_timing=None,
        check_head=None,
        event_head=None,
    )
    for name in ("events", "recent-events", "bundle"):
        with pytest.raises(ValueError, match="event"):
            options_for(args, name)
    args.event_head = Path("voice.json")
    base = options_for(args, "v5")
    assert base["affect_encoder"] is None and base["event_head"] is None
    single = options_for(args, "events")
    assert single["event_head"] == "voice.json" and not single["recent_affect"]
    pair = options_for(args, "recent-events")
    assert pair == dict(single, recent_affect=True)
    with pytest.raises(ValueError, match="focus"):
        options_for(args, "bundle")
    args.word_focus = Path("emphasis.json")
    args.word_timing = Path("timing.npz")
    full = options_for(args, "bundle")
    assert full == dict(
        pair,
        word_focus="emphasis.json",
        word_timing="timing.npz",
        reply_policy="guarded",
        use_reasoning=True,
    )
    assert options_for(args, "separate") == dict(full, reply_policy="separate")
    assert options_for(args, "reasoning")["event_head"] is None
    assert options_for(args, "check-text")["reply_policy"] == "check-text"
    with pytest.raises(ValueError):
        options_for(args, "random")


def test_combined_replay_keeps_events_in_generated_prompts_but_never_overrides_direct_answers(
    monkeypatch,
):
    from inkling_duplex.engine import Settings, plan_turn
    from inkling_duplex.llm import Turn, render_prompt

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_live import REPLAY_POLICIES

    mode = REPLAY_POLICIES["bundle"]
    config = Settings(use_prosody=True, reply_policy=mode, use_reasoning=True)
    text = "My sketches are in the top drawer"
    suffix = f'"{text}" w1-w7 evidence=good heard=filled_pause@480ms'
    transcript = Turn("user", text, suffix)
    messages, direct = plan_turn(config, [transcript])
    assert not direct
    assert render_prompt(config.system, messages).count(suffix) == 1
    question = "What is 3 plus 7?"
    observation = Turn("user", question, suffix.replace(text, question))
    decision = {}
    _, answer = plan_turn(config, [observation], decision=decision)
    assert decision["source"] == "reasoning"
    assert answer and "heard=" not in answer


def test_comparable_endpoint_modes_share_the_same_silence_clock(monkeypatch):
    from types import SimpleNamespace

    from inkling_duplex.engine import Settings
    from inkling_duplex.turns import TurnTaker

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_live import options_for

    def simulate(endpoint, pulses):
        args = SimpleNamespace(
            endpoint=endpoint,
            encoder=Path("v6"),
            event_head=None,
            word_focus=None,
            word_timing=None,
            check_head=None,
        )
        cfg = Settings(**options_for(args, "v5"))
        taker = TurnTaker(cfg, lambda *_: "text", lambda *_: 1.0)
        out = []
        for i, p in enumerate(pulses):
            out.extend(
                (e.kind, i) for e in taker.step((i + 1) * 0.032, p, 0.032, False)
            )
        return out

    simple = [1] * 12 + [0] * 35
    assert simulate("smart", simple) == [("endpoint", 18)]
    assert simulate("confirm", simple) == [("candidate", 18), ("endpoint", 30)]
    assert simulate("fixed608", simple) == [("endpoint", 30)]
    midway = [1] * 12 + [0] * 10 + [1] * 12 + [0] * 28
    assert simulate("confirm", midway) == [
        ("candidate", 18),
        ("candidate", 40),
        ("endpoint", 52),
    ]
    for delay in (0, 10, 22, 100, 3001):
        assert simulate("fixed608", [0] * delay + simple) == [("endpoint", 30 + delay)]
    with pytest.raises(ValueError):
        simulate("unknown", simple)


def test_calibrated_deadlines_are_opt_in_and_cleanup_on_failure(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reasoning_gap_smart_live as smart
    import v6_live as live

    mode = "smart-calibrated"
    vad, turn = object(), object()
    closed = []
    gate = SimpleNamespace(close=lambda wait: closed.append(wait))
    seen = []

    def bind(v, e):
        seen.append((v, e))
        return gate

    monkeypatch.setattr(smart.SmartDeadline, "bind", bind)
    args = SimpleNamespace(endpoint=mode, encoder=Path("gamma"), word_timing=None)
    cfg = live.Settings(**live.options_for(args, "v5"))
    assert cfg.floor == "rules"
    assert cfg.end_silence_s == 0.224 and cfg.max_silence_s >= 1.248
    assert mode in live.SMART_END
    with live.deadline_for("smart", vad, turn, None) as default:
        assert default is None
    assert not seen
    with (
        pytest.raises(RuntimeError, match="audio interrupted"),
        live.deadline_for(mode, vad, turn, None) as bound,
    ):
        assert bound is gate
        raise RuntimeError("audio interrupted")
    assert closed == [True] and seen == [(vad, turn)]
