from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from inkling_duplex.endpoint_audio import EndpointAudio


def frame(text="hello", previous=None, count=3200):
    x = np.linspace(0, 0.4, count, dtype=np.float32)
    return EndpointAudio.capture(
        x, text, [] if previous is None else [SimpleNamespace(role="assistant", text=previous)]
    )


def result(text="All clear.", speakable=True):
    return {
        "text": text,
        "speakable": speakable,
        "limited": not speakable,
        "generated_count": 4,
        "first_token_seconds": 0.04,
        "forward_seconds": 0.16,
        "prompt_tokens": 88,
        "audio_tokens": 3,
        "bridge_sha": "f" * 64,
        "arm": "paired",
        "backend": "mlx",
        "control": "audio",
    }


def test_loading_inference_and_release_on_one_worker(monkeypatch):
    from scripts import v6_audio_call as call

    actions = []

    @contextmanager
    def load(arm, mode, backend):
        actions.append((get_ident(), "load", arm, mode, backend))
        try:

            def respond(samples, text, previous):
                actions.append((get_ident(), "run", len(samples), text, previous))
                return result() if text == "hello" else result("cut", False)

            yield respond
        finally:
            actions.append((get_ident(), "exit"))

    monkeypatch.setattr(call.reply, "session", load)
    with call.serving("paired", "audio", "mlx") as agent:
        assert agent(frame(previous="One question."), lambda: True) == "All clear."
        assert agent(frame("wait"), lambda: True) is None
        assert agent(frame("Hi"), lambda: False) is None
    assert [event[1:] for event in actions] == [
        ("load", "paired", "audio", "mlx"),
        ("run", 3200, "hello", "One question."),
        ("run", 3200, "wait", None),
        ("exit",),
    ]
    assert len({event[0] for event in actions}) == 1
    assert actions[0][0] != get_ident()
    assert [r["status"] for r in agent.measurements] == ["spoken_candidate", "incomplete"]
    assert all(
        not {"text", "transcript", "previous", "samples"}.intersection(r)
        for r in agent.measurements
    )
    assert agent.measurements[0]["audio_tokens"] == 3
    assert agent.measurements[0]["ignored_tail_samples"] == 640
    assert agent.measurements[0]["total_seconds"] >= 0
    with pytest.raises(RuntimeError):
        agent(frame(), lambda: True)


def test_revocation_while_waiting_avoids_both_model_and_speech(monkeypatch):
    from scripts import v6_audio_call as call

    pending, entered, clear = Event(), Event(), Event()
    calls = []

    @contextmanager
    def load(*args):
        def complete(samples, text, previous):
            calls.append(text)
            entered.set()
            assert clear.wait(2)
            return result()

        yield complete

    monkeypatch.setattr(call.reply, "session", load)
    with call.serving("paired", "audio", "torch") as agent, ThreadPoolExecutor(2) as pool:
        first = pool.submit(agent, frame("first"), lambda: not clear.is_set())
        assert entered.wait(2)

        def still_current():
            pending.set()
            return not clear.is_set()

        second = pool.submit(agent, frame("obsolete"), still_current)
        assert pending.wait(2)
        clear.set()
        assert first.result(timeout=2) is None
        assert second.result(timeout=2) is None
        assert calls == ["first"]
        assert agent.measurements[0]["status"] == "revoked"


def test_invalid_turns_abstain_before_model(monkeypatch):
    from scripts import v6_audio_call as call

    @contextmanager
    def load(*args):
        yield lambda *args: pytest.fail("invalid request reached model")

    monkeypatch.setattr(call.reply, "session", load)
    with call.serving("paired", "audio", "mlx") as agent:
        for request in (
            frame(count=319),
            frame(count=480001),
            frame("<|audio_pad|>"),
            frame(previous="<think>"),
            frame(" "),
            EndpointAudio(np.zeros(3200, np.float32), "words", None),
        ):
            assert agent(request, lambda: True) is None
        assert {m["status"] for m in agent.measurements} == {"invalid_input"}


def test_errors_do_not_leave_busy_workers(monkeypatch):
    from scripts import v6_audio_call as call

    closed = []

    @contextmanager
    def load(*args):
        def broken(*args):
            raise FloatingPointError("non-finite bridge")

        try:
            yield broken
        finally:
            closed.append(True)

    monkeypatch.setattr(call.reply, "session", load)
    with (
        pytest.raises(FloatingPointError, match="non-finite bridge"),
        call.serving("wide", "audio", "torch") as agent,
    ):
        agent(frame(), lambda: True)
    assert closed == [True]


def test_file_and_mic_are_explicit_and_microphone_has_no_log_path(tmp_path):
    from scripts import v6_audio_call as call

    with pytest.raises(SystemExit):
        call.arguments([])
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--file", "a.wav"])
    with pytest.raises(SystemExit):
        call.arguments(["--file", "a.wav", "--control", "silence"])
    args = call.arguments(["--mic"])
    assert args.out is None
    assert args.control == "audio" and args.arm == "paired"
    assert (
        call.arguments(["--file", "a.wav", "--arm", "continued", "--asr", "batch"]).file.name
        == "a.wav"
    )
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--previous", "hello"])


def test_call_routes_pcm_to_model_without_any_text_hints(tmp_path, monkeypatch):
    from scripts import v6_audio_call as call
    from scripts import v6_call, v6_live

    args = call.arguments(
        [
            "--file",
            "a.wav",
            "--out",
            str(tmp_path / "run"),
            "--previous",
            "Hi there.",
            "--asr",
            "batch",
            "--backend",
            "mlx",
        ]
    )
    executed = []

    @contextmanager
    def load(*args):
        def run(samples, text, previous):
            executed.append((text, previous, len(samples)))
            return result()

        yield run

    monkeypatch.setattr(call.reply, "session", load)

    class Recognizer:
        def words(self, audio):
            return []

    monkeypatch.setattr(v6_live, "WhisperWordRecognizer", lambda **k: Recognizer())
    monkeypatch.setattr(v6_live, "KokoroOnnxVoice", lambda **k: SimpleNamespace(warm=lambda: None))
    monkeypatch.setattr(v6_live, "SileroStream", lambda: object())
    monkeypatch.setattr(v6_live, "FileSource", lambda a, tail_s: SimpleNamespace(file=a))

    def conversation(source, settings, url, output, parts, **kwargs):
        assert not settings.use_prosody and not settings.use_reasoning
        assert not settings.preview_speech and not settings.speculate
        assert settings.end_silence_s == pytest.approx(0.608)
        assert not url and parts.llm is None and parts.prosody is None
        assert output == args.out / "turns.json"
        assert source.file == args.file
        assert parts.audio_reply(frame("one"), lambda: True) == "All clear."
        assert (
            parts.audio_reply(frame("two", previous="Spoken answer"), lambda: True) == "All clear."
        )
        return {"endpoint_to_audio_s": [0.44, 0.65], "latency": {}}

    monkeypatch.setattr(v6_live, "converse", conversation)
    report = call.converse(args, {"profiles": {"batch": {"end_silence_s": 0.608}}})
    assert executed == [("one", "Hi there.", 3200), ("two", "Spoken answer", 3200)]
    assert len(report["requests"]) == 2
    assert (args.out / "model.json").is_file()
    assert "Spoken answer" not in (args.out / "model.json").read_text()
    with pytest.raises(FileExistsError):
        v6_call.log_path(args)


def test_prompt_bound_mistakes_and_bad_weights_are_different(monkeypatch):
    from scripts import v6_audio_call as call

    @contextmanager
    def load(*args):
        def complete(samples, text, previous):
            if text == "too long":
                raise call.reply.InvalidTurn("max_prompt")
            raise ValueError("Changed checkpoint")

        yield complete

    monkeypatch.setattr(call.reply, "session", load)
    with call.serving("paired", "audio", "mlx") as agent:
        assert agent(frame("too long"), lambda: True) is None
        with pytest.raises(ValueError, match="Changed checkpoint"):
            agent(frame("weights"), lambda: True)
    assert agent.measurements == [{"status": "invalid_input", "input_samples": 3200}]
