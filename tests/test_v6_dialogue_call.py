import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.spoken_history import Exchange
from scripts import v6_dialogue_call as app


class Decoder:
    def __init__(self):
        self.calls = []
        self.reply = [1002, 1003]

    def generate(self, ids, pad, stops, limit, *, bridge, slots):
        self.calls.append((ids.tolist()[0], slots.clone()))
        return self.reply, 0.06, 0.17


class Vocab:
    all_special_ids = (1003,)

    def __init__(self):
        self.text = "Go ahead."

    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["role"] + "=" + m["content"] + "\n" for m in messages) + "assistant="

    def encode(self, words, **kwargs):
        return list(map(ord, words.replace(app.call.data.PLAN["system"], "Call")))

    def decode(self, ids, **kwargs):
        return self.text


def resources():
    steps = []

    def take(samples, text):
        steps.append((len(samples), text))
        return len(steps) % 5, "stream"

    return SimpleNamespace(
        model=Decoder(),
        vocab=Vocab(),
        stops=[1003],
        banks={"requested": object()},
        fingerprint="model",
        steps=steps,
        source=SimpleNamespace(take=take),
        estimate=lambda stream: np.eye(5)[stream],
    )


def item(text="Hey", heard=None):
    return EndpointAudio(np.ones(1543, dtype=np.float32), text, heard)


def agent(mode="audio"):
    res = resources()
    return app.DialogueReplies(None, res, "trial", mode), res


def test_two_turns_use_distinct_live_codes_without_assistant_or_label_leakage():
    speaker, res = agent()
    assert speaker.generate(item("Pick forty"), lambda: True) == "Go ahead."
    res.vocab.text = "Forty."
    assert speaker.generate(item("What number?", "Go ahead."), lambda: True) == "Forty."
    assert res.steps == [(1543, "Pick forty"), (1543, "What number?")]
    ids, w = res.model.calls[-1]
    assert torch.equal(w, torch.eye(5)[[1, 2]])
    prompt = "".join(chr(i) for i in ids if i < 128)
    assert prompt.endswith("user=Pick forty\nassistant=Go ahead.\nuser=What number?\nassistant=")
    assert "Forty." not in prompt
    m = speaker.measurements
    assert [x["audio_tokens"] for x in m] == [8, 16]
    assert [x["history_exchanges"] for x in m] == [0, 1]
    assert m[1]["ignored_tail_samples"] == 263
    assert m[1]["prompt_tokens"] == len(ids)
    assert m[1]["tick_source"] == "stream"
    assert "forty" not in str(m).lower()


@pytest.mark.parametrize("mode,n", [("off", 0), ("words", 1)])
def test_history_controls_use_only_current_code(mode, n):
    speaker, res = agent(mode)
    speaker.generate(item(), lambda: True)
    speaker.generate(item("Right?", "Go ahead."), lambda: True)
    assert speaker.measurements[-1]["history_exchanges"] == n
    assert torch.equal(res.model.calls[-1][1], torch.eye(5)[[2]])


@pytest.mark.parametrize("prior", ["Go", None, "Different.", "Go ahead. —"])
def test_partial_or_absent_playout_resets_continuity(prior):
    speaker, _ = agent()
    speaker.generate(item(), lambda: True)
    speaker.generate(item("No.", prior), lambda: True)
    assert speaker.measurements[-1]["history_exchanges"] == 0


def test_revoked_after_decoding_cannot_seed_memory_even_on_matching_reply():
    speaker, _ = agent()
    first = iter((True, False))
    assert speaker.generate(item(), lambda: next(first)) is None
    assert speaker.measurements[-1]["status"] == "revoked"
    speaker.generate(item("Question", "Go ahead."), lambda: True)
    assert speaker.measurements[-1]["history_exchanges"] == 0


def test_suppressed_or_invalid_results_break_memory():
    speaker, res = agent()
    for thing in ["<think>", " "]:
        res.vocab.text = thing
        assert speaker.generate(item(), lambda: True) is None
        assert speaker.measurements[-1]["status"] == "blocked"
    res.vocab.text = "Go ahead."
    res.model.reply = [1002]
    assert speaker.generate(item(), lambda: True) is None
    assert speaker.measurements[-1]["status"] == "incomplete"
    res.model.reply = [1002, 1003]
    before = len(res.steps)
    assert speaker.generate(item("<|im_start|>"), lambda: True) is None
    assert speaker.measurements[-1] == {"input_samples": 1543, "status": "invalid_input"}
    assert len(res.steps) == before
    assert speaker.generate(item("x" * 400), lambda: True) is None
    assert speaker.measurements[-1]["status"] == "invalid_input"
    assert len(res.model.calls) == 3
    speaker.generate(item("No", "Go ahead."), lambda: True)
    assert speaker.measurements[-1]["history_exchanges"] == 0


def test_turn_with_invalid_audio_code_or_prompt_does_not_decode():
    res = resources()
    res.estimate = lambda s: np.array([2, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        app.complete(item().samples, "x", (), "audio", res)
    with pytest.raises(app.call.reply.InvalidTurn):
        app.respond("a" * 400, 2, (Exchange("A", "B", 1),), "words", res)
    assert not res.model.calls


@pytest.mark.parametrize("replay", [True, False])
def test_worker_owns_memory_and_clears_it_on_shutdown(replay):
    launches = []
    res = resources()

    @contextmanager
    def make_session(args):
        launches.append(threading.get_ident())
        yield res
        launches.append(threading.get_ident())

    with patch.object(app, "session", make_session):
        args = SimpleNamespace(encoder="trial", memory="audio", replay=replay)
        with app.serving(args) as (speaker, source):
            assert source is (None if replay else res.source)
            assert speaker(item(), lambda: True) == "Go ahead."
        assert speaker.history.confirm("Go ahead.") == ()
    assert launches[0] == launches[1] != threading.get_ident()


def test_cli_keeps_memory_explicit_and_disables_mic_files():
    assert app.arguments(["--mic"]).memory == "audio"
    assert app.arguments(["--file", "x", "--memory", "words"]).memory == "words"
    for bad in [["--mic", "--memory", "all"], ["--mic", "--out", "x"], ["--file", "x", "--mic"]]:
        with pytest.raises(SystemExit):
            app.arguments(bad)


def test_cancel_after_candidate_resets_even_if_cut_rounds_to_the_whole_phrase():
    speaker, _ = agent()
    speaker.generate(item(), lambda: True)
    speaker.invalidate()
    speaker.generate(item("Other question", "Go ahead."), lambda: True)
    assert speaker.measurements[-1]["history_exchanges"] == 0
    speaker.generate(item("One more", "Go ahead."), lambda: True)
    assert speaker.measurements[-1]["history_exchanges"] == 1


def test_live_cancel_invalidates_memory_before_stopping_synthesis():
    actions = []

    class Voice:
        def cancel(self):
            actions.append("cut")

    instrumented = app.dialogue_voice(Voice, lambda: actions.append("discard"))
    instrumented.cancel()
    assert actions == ["discard", "cut"]


def test_cancel_inside_decoder_marks_the_completed_request_revoked():
    speaker, res = agent()
    decode = res.model.generate

    def during_decode(*args, **kwargs):
        speaker.invalidate()
        return decode(*args, **kwargs)

    with patch.object(res.model, "generate", during_decode):
        assert speaker.generate(item(), lambda: True) is None
    assert speaker.measurements[-1]["status"] == "revoked"
    assert speaker.generate(item("Next", "Go ahead."), lambda: True) == "Go ahead."
    assert speaker.measurements[-1]["history_exchanges"] == 0
