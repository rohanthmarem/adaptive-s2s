import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import v6_delivery_guidance as guide
from scripts import v6_guided_delivery_call as guided


def render(*, system_prompt, history, user_text, num_audio_tokens):
    assert not history and user_text == "I missed the bus."
    start, pad, end = guide.data.FROZEN["audio_start_pad_end"]
    prefix = [start] + [pad] * num_audio_tokens + [end] if num_audio_tokens else []
    return [3 if system_prompt == guide.CFG["system"] else 7, *prefix, 6]


def resources(probs):
    source = Mock()
    source.take.return_value = ("live-state", "stream")
    return SimpleNamespace(
        source=source,
        estimate=Mock(return_value=probs),
        banks={"requested": "code-table"},
        model="decoder",
        render=render,
        stops=[31, 32],
        vocab=SimpleNamespace(
            all_special_ids=[31, 32, 33], decode=lambda seq, **kw: "Glad to help."
        ),
        fingerprint="verified-table",
    )


@pytest.mark.parametrize("i", range(5))
@pytest.mark.parametrize("decoder", ["direct", "steered"])
def test_each_readout_uses_the_frozen_evaluation_case_once(monkeypatch, i, decoder):
    wave = np.ones(2601, dtype=np.float32)
    text = "I missed the bus."
    cases, rows = guide.schedule([text], render)
    expected = cases[rows[0][decoder][i]]
    state = resources(np.eye(5)[i])
    generate = Mock(return_value={"tokens": [18, 31], "first": 0.1, "elapsed": 0.31})
    monkeypatch.setattr(guide, "generate", generate)
    result = guided.complete(wave, " " + text, decoder, state)
    state.source.take.assert_called_once_with(wave, text)
    state.estimate.assert_called_once_with("live-state")
    generate.assert_called_once_with("decoder", "code-table", [31, 32], expected)
    assert result["text"] == "Glad to help." and result["speakable"]
    assert result["tick_source"] == "stream"
    assert result["control"] == decoder
    assert result["audio_tokens"] == (0 if i == 0 and decoder == "steered" else 8)
    assert result["bridge_sha"] == "verified-table"
    if expected["mode"] == "steered":
        assert expected["audio"][0] == 7 and expected["text"][0] == 3
    if expected["mode"] == "text":
        assert set(expected) == {"text", "mode"}


def test_invalid_oversized_and_malformed_never_speak(monkeypatch):
    wave = np.ones(4012, dtype=np.float32)
    state = resources(np.ones(5))
    generate = Mock(return_value={"tokens": [33, 31], "first": 0.1, "elapsed": 0.2})
    monkeypatch.setattr(guide, "generate", generate)
    with pytest.raises(ValueError):
        guided.complete(wave, "I missed the bus.", "steered", state)
    state = resources(np.eye(5)[0])
    with pytest.raises(guided.call.reply.InvalidTurn):
        guided.complete(wave, " ", "steered", state)
    with pytest.raises(guided.call.reply.InvalidTurn):
        guided.complete(wave[:22], "I missed the bus.", "steered", state)
    with pytest.raises(ValueError):
        guided.complete(wave, "I missed the bus.", "requested", state)
    state.source.take.assert_not_called()
    state.render = lambda **kw: render(**kw) + [6] * guide.data.TRAINING["max_prompt"]
    with pytest.raises(guided.call.reply.InvalidTurn):
        guided.complete(wave, "I missed the bus.", "direct", state)
    generate.assert_not_called()
    state.render = render
    assert not guided.complete(wave, "I missed the bus.", "direct", state)["speakable"]
    generate.return_value = {"tokens": [3] * guide.infer.LIMIT, "first": 0.1, "elapsed": 0.2}
    limited = guided.complete(wave, "I missed the bus.", "direct", state)
    assert limited["limited"] and not limited["speakable"]
    generate.return_value = {"tokens": [3, 31, 4], "first": 0.1, "elapsed": 0.2}
    with pytest.raises(ValueError):
        guided.complete(wave, "I missed the bus.", "direct", state)


@pytest.mark.parametrize("replay", [True, False])
def test_thread_ownership_and_revocation(monkeypatch, replay):
    events = []

    @contextmanager
    def session(args):
        events.append(threading.current_thread())
        yield resources(np.eye(5)[2])
        events.append(threading.current_thread())

    main = threading.current_thread()
    monkeypatch.setattr(guided.call, "session", session)
    monkeypatch.setattr(guided.app, "readout", lambda name: ("classifier", "seal"))
    monkeypatch.setattr(guided.app, "estimate", lambda stream, clf: np.eye(5)[2])
    monkeypatch.setattr(guided, "verify", lambda: None)
    args = guided.arguments(["--mic"] + (["--replay"] if replay else []))

    def fake(model, table, stops, case):
        assert case["index"] == 2 and case["mode"] == "steered"
        events.append(threading.current_thread())
        return {"tokens": [5, 31], "first": 0.02, "elapsed": 0.09}

    monkeypatch.setattr(guide, "generate", fake)
    turn = SimpleNamespace(
        samples=np.ones(3335, dtype=np.float32), text="I missed the bus.", previous="Old turn"
    )
    with guided.serving(args) as (agent, source):
        assert (source is None) == replay
        assert agent(turn, lambda: False) is None
        state = iter([True, True, False])
        assert agent(turn, lambda: next(state)) is None
        assert agent.measurements[-1]["status"] == "revoked"
        assert agent(turn, lambda: True) == "Glad to help."
        assert agent.measurements[-1]["status"] == "spoken_candidate"
        assert agent.measurements[-1]["ignored_tail_samples"] == 775
    assert len(events) == 4 and len(set(events)) == 1 and main not in events


def test_limits_and_recipe_match_dev():
    assert guided.arguments(["--mic"]).encoder + ".pooled" == guide.SPEC["main"]
    assert guided.arguments(["--direct", "--mic"]).decoder == "direct"
    assert guided.arguments(["--file", "speaker.wav"]).decoder == "steered"
    for flags in [
        ["--mic", "--out", "logs"],
        ["--mic", "--mode", "oracle"],
        ["--file", "x", "--mic"],
    ]:
        with pytest.raises(SystemExit):
            guided.arguments(flags)
    guided.verify()
