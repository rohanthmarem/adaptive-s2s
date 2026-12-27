import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from inkling_duplex import live
from inkling_duplex.engine import Settings
from inkling_duplex.llm import Turn
from inkling_duplex.speech import VAD_FRAME, EnergyVoiceActivity, StaticTurnEnd


def test_snapshot_is_readonly_takes_only_previous_spoken_assistant():
    from inkling_duplex.endpoint_audio import EndpointAudio

    audio = np.linspace(-0.5, 0.5, 8000, dtype=np.float32)
    previous = Turn("assistant", "I can take that —", cue_suffix="discard")
    request = EndpointAudio.capture(audio, "answer", [Turn("user", "ignore"), previous])
    audio[:] = 0
    previous.text = "wrong"
    assert request.samples[-1] == 0.5
    assert request.previous == "I can take that"
    assert request.text == "answer"
    with pytest.raises(ValueError):
        request.samples.setflags(write=True)
    for prior in [[], [Turn("assistant", "—")], [previous, Turn("user", "fragment")]]:
        assert EndpointAudio.capture(audio, "answer", prior).previous is None


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((2, 1600), np.float32),
        np.zeros(3, np.int16),
        np.empty(0, np.float32),
        np.full(100, np.inf, dtype=np.float32),
    ],
)
def test_invalid_audio_rejected(invalid):
    from inkling_duplex.endpoint_audio import EndpointAudio

    with pytest.raises(ValueError):
        EndpointAudio.capture(invalid, "reply", [])


class Loop:
    def __init__(self):
        self.source = np.concatenate(
            [np.full(n * VAD_FRAME, v, np.float32) for n, v in [(12, 0.0), (23, 0.25), (18, 0.0)]]
        )
        self.answered = threading.Event()
        self.recognized = []
        self.played = []
        self.frames = self

    def start(self, player, recorder):
        self.samples = iter(self.source.reshape(-1, VAD_FRAME))
        self.player = player
        self.ending = False

    def get(self, timeout):
        frame = next(self.samples, None)
        if frame is not None:
            return frame
        if self.ending:
            return None
        self.ending = True
        assert self.answered.wait(timeout=2)
        raise queue.Empty()

    def words(self, audio):
        self.recognized.append(audio.copy())
        return [("one", 0.0, 0.3), ("turn", 0.3, 0.6)]

    def synthesize(self, text):
        self.played.append(text)
        return np.full(2048, 0.15, np.float32)


def rig(reply):
    source = Loop()
    stack = live.LiveComponents(
        source, EnergyVoiceActivity(), StaticTurnEnd(), source, None, audio_reply=reply
    )

    class Published(queue.Queue):
        def put(self, row, *args, **kwargs):
            super().put(row, *args, **kwargs)
            if row[2] is None:
                source.answered.set()

    def run(**choices):
        return live.converse(
            source,
            Settings(speculate=False, **choices),
            "unused",
            components=stack,
            audio_handoff=lambda src: Published(),
        )

    return SimpleNamespace(source=source, components=stack, run=run)


def test_live_receives_exact_asr_pcm_and_only_speaks_published_reply(monkeypatch):
    requests = []

    def reply(turn, current):
        assert current()
        requests.append(turn)
        return "I can do that."

    runner = rig(reply)
    monkeypatch.setattr(live, "generate_reply", lambda *a, **k: pytest.fail("Text decoder called"))
    summary = runner.run()
    assert len(requests) == len(runner.source.recognized) == 1
    np.testing.assert_array_equal(requests[0].samples, runner.source.recognized[0])
    assert requests[0].text == "one turn"
    assert requests[0].previous is None
    assert runner.source.played == ["I can do that."]
    assert [turn["text"] for turn in summary["history"]] == ["one turn", "I can do that."]
    assert len(summary["endpoint_to_audio_s"]) == 1


def test_audio_abstention_never_reaches_tts():
    runner = rig(lambda turn, current: None)
    report = runner.run()
    assert not runner.source.played
    assert report["endpoint_to_audio_s"] == []


def test_worker_errors_surface_on_the_live_thread():
    def broken(turn, current):
        runner.source.answered.set()
        raise ValueError("Bad encoder weights")

    runner = rig(broken)
    with pytest.raises(ValueError, match="Bad encoder weights"):
        runner.run()
    assert not runner.source.played


def test_audio_reply_refuses_a_second_policy_or_decoder():
    runner = rig(lambda *args: None)
    for options in (
        {"use_reasoning": True},
        {"use_grounding": True},
        {"use_prosody": True},
        {"reply_policy": "guarded"},
        {"join_unspoken": True},
        {"preview_speech": True},
    ):
        with pytest.raises(ValueError):
            runner.run(**options)
    runner.components.llm = object()
    with pytest.raises(ValueError, match="decoder"):
        runner.run()


def test_revoked_generation_cannot_publish():
    from inkling_duplex.endpoint_audio import EndpointAudio

    turn = EndpointAudio.capture(np.ones(4096, np.float32), "answer", [])
    sent = []
    state = {"active": True}

    def cancel(request, current):
        state["active"] = False
        return "Don't play this."

    turn.deliver(cancel, lambda: state["active"], lambda *v: sent.append(v))
    turn.deliver(
        lambda *a: pytest.fail("stale request ran"), lambda: False, lambda *v: sent.append(v)
    )
    assert not sent
