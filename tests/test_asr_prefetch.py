import queue
import threading

import numpy as np
import pytest

from inkling_duplex.engine import Settings
from inkling_duplex.live import LiveComponents, SharedASR, converse
from inkling_duplex.speech import VAD_FRAME, EnergyVoiceActivity, StaticTurnEnd


class Recognizer:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def words(self, audio):
        self.calls += 1
        self.started.set()
        assert self.release.wait(timeout=3)
        return [(str(len(audio)), 0, 1)]


def test_running_asr_is_reused_only_for_the_exact_audio():
    recognizer = Recognizer()
    shared = SharedASR(recognizer)
    samples = np.zeros(16000, np.float32)
    try:
        assert shared.prefetch(0, 1, samples)
        assert recognizer.started.wait(timeout=3)
        assert not shared.prefetch(0, 1.5, samples)
        recognizer.release.set()
        assert shared.recognize(0, 1, samples.copy()) == ("16000", [("16000", 0, 1)])
        assert shared.prefetch_hits == 1
        assert shared.recognize(0, 1, samples)[0] == "16000"
        assert recognizer.calls == 1
        assert shared.prefetch(1, 2, samples)
        assert shared.recognize(1, 2, samples + 0.3)[0] == "16000"
        assert shared.prefetch_hits == 1
        assert shared.recognize(1, 2.00025, np.zeros(16004, np.float32))[0] == "16004"
    finally:
        recognizer.release.set()
        shared.close()


def test_failed_unused_speculation_cannot_publish_a_transcript():
    class FirstFails:
        def transcribe(self, audio):
            if len(audio) == 0:
                raise RuntimeError("too short")
            return "published"

    shared = SharedASR(FirstFails())
    try:
        assert shared.prefetch(0, 0, np.array([]))
        assert shared.recognize(0, 1, np.zeros(16000)) == ("published", [])
        assert shared.prefetch_hits == 0
    finally:
        shared.close()


class Source:
    def __init__(self):
        self.frames = queue.Queue()

    def start(self, player, recorder):
        for i in range(44):
            self.frames.put(np.full(VAD_FRAME, 0.4 if 2 < i < 23 else 0, np.float32))
        self.frames.put(None)


class Voice:
    def synthesize(self, text, **kwargs):
        raise AssertionError("No speech should escape an unconfirmed pause")


@pytest.mark.parametrize("mode, prob, expected", [("off", 1, 0), ("always", 0, 1), ("predicted", 0.72, 1), ("predicted", 0.1, 0)])
def test_live_prefetch_never_releases_unconfirmed_text(mode, prob, expected):
    from types import SimpleNamespace

    recognizer = Recognizer()
    seen = []

    class TurnEnd:
        def probability(self, audio):
            seen.append(len(audio))
            if expected:
                assert recognizer.started.wait(timeout=3)
            recognizer.release.set()
            return 0.0

    class Stream:
        samples = 0
        tick_samples = 1280

        def change_probability(self):
            assert self.samples
            return prob

        def push(self, audio):
            self.samples += len(audio)

    prosody = SimpleNamespace(affect=SimpleNamespace(speaker_change=True, stream=Stream))
    components = LiveComponents(recognizer, EnergyVoiceActivity(), TurnEnd(), Voice(), None, prosody=prosody)
    result = converse(Source(), Settings(asr_prefetch=mode), "none", components=components)
    assert len(seen) > 1
    assert recognizer.calls == expected
    assert result["latency"]["asr_prefetches"] == expected
    assert result["latency"]["asr_prefetch_hits"] == 0
    assert result["history"] == []
    assert all(e["type"] != "endpoint" for e in result["events"])


def test_prefetch_guard_rejects_invalid_or_missing_configuration():
    with pytest.raises(ValueError):
        Settings(asr_prefetch="unknown")
    with pytest.raises(ValueError):
        Settings(asr_prefetch="always", floor="model")
    components = LiveComponents(Recognizer(), EnergyVoiceActivity(), StaticTurnEnd(), Voice(), None)
    with pytest.raises(ValueError, match="speaker-change"):
        converse(Source(), Settings(asr_prefetch="predicted"), "none", components=components)
