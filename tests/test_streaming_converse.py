import queue
from types import SimpleNamespace

import numpy as np
import pytest

from inkling_duplex import live
from inkling_duplex.engine import Settings
from inkling_duplex.speech import (
    INPUT_RATE,
    VAD_FRAME,
    EnergyVoiceActivity,
    RecognizedSpeech,
    StaticTurnEnd,
)
from inkling_duplex.streaming_asr import StreamingAdapter


class Input:
    def __init__(self, runs):
        self.frames = queue.Queue()
        self.source = np.concatenate(
            [np.full(n * VAD_FRAME, v, np.float32) for n, v in runs]
        )

    def start(self, player, recorder):
        for frame in self.source.reshape(-1, VAD_FRAME):
            self.frames.put(frame)
        self.frames.put(None)


class Offline:
    def __init__(self):
        self.audio = []

    def words(self, audio):
        self.audio.append(audio.copy())
        return [("offline", 0.0, len(audio) / INPUT_RATE)]


class Online:
    def __init__(self, status="ok"):
        self.status = status
        self.blocks = []
        self.stops = 0
        self.closed = 0

    def begin(self):
        self.blocks.append([])
        return self

    def push(self, audio):
        self.blocks[-1].append(audio.copy())

    def finish_text(self):
        return "online"

    def finish(self):
        self.stops += 1
        length = sum(map(len, self.blocks[-1])) / INPUT_RATE
        value = RecognizedSpeech("online", (("online", 0.0, length),))
        return SimpleNamespace(status=self.status, speech=value)

    def cancel(self):
        pass

    def close(self):
        self.closed += 1


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(live, "generate_reply", lambda *args, **kwargs: None)
    offline, online = Offline(), Online()
    stack = live.LiveComponents(
        offline, EnergyVoiceActivity(), StaticTurnEnd(), None, None
    )

    def run(source, **settings):
        return live.converse(
            source,
            Settings(**settings),
            "none",
            components=stack,
            streaming_asr=StreamingAdapter(online),
        )

    return SimpleNamespace(offline=offline, online=online, run=run, stack=stack)


def heard(report):
    return [turn["text"] for turn in report["history"] if turn["role"] == "user"]


def test_exact_stream_carries_preroll_two_endpoint_frames_and_fresh_state(rig):
    source = Input([(11, 0), (41, 0.2), (19, 0), (17, 0.35), (15, 0)])
    report = rig.run(source)
    assert heard(report) == ["online", "online"]
    assert report["latency"]["streaming_asr"] == {"ok": 2}
    assert report["latency"]["asr_calls"] == 0
    assert rig.online.closed == 1
    assert [item["status"] for item in report["streaming_turns"]] == ["ok", "ok"]
    for item in report["streaming_turns"]:
        assert item["received"] == item["consumed"] > 0
        assert item["seconds"]["stop"] >= 0
        assert item["start_sample"] >= 0
    assert not rig.offline.audio
    assert len([t for t in report["timings"] if t["kind"] == "streaming_asr_wait"]) == 2
    assert len(rig.online.blocks) == 2
    for observed, (i, j) in zip(rig.online.blocks, [(11, 59), (71, 95)], strict=True):
        start = int((i * VAD_FRAME / INPUT_RATE - 0.3) * INPUT_RATE)
        np.testing.assert_array_equal(
            np.concatenate(observed), source.source[start : j * VAD_FRAME]
        )


def test_alignment_rejection_falls_back_once_with_same_pcm(rig):
    rig.online.status = "declined"
    report = rig.run(Input([(20, 0.4), (18, 0)]))
    assert rig.online.stops == 1
    assert rig.online.closed == 1
    assert heard(report) == ["offline"]
    assert report["latency"]["asr_calls"] == 1
    np.testing.assert_array_equal(
        rig.offline.audio[0], np.concatenate(rig.online.blocks[0])
    )


def test_turn_open_at_shutdown_never_publishes(rig):
    report = rig.run(Input([(20, 0.4)]))
    assert report["latency"]["streaming_asr"] == {"cancelled": 1}
    assert [row["status"] for row in report["streaming_turns"]] == ["cancelled"]
    assert not heard(report)
    assert rig.online.closed == 1
    assert rig.online.stops == 0
    assert not rig.offline.audio


def test_speech_resuming_after_speculation_never_releases_early_text(rig):
    source = Input([(24, 0.4), (9, 0), (16, 0.7), (30, 0)])
    report = rig.run(source, statement_silence_s=0.6, question_silence_s=0.6)
    assert rig.online.stops == 1
    assert heard(report) == ["offline"]
    assert rig.online.closed == 1
    assert len(rig.offline.audio) == 1
    assert np.any(rig.offline.audio[0] == 0.7)


def test_ordinary_asr_does_not_require_or_load_streams(rig):
    report = live.converse(
        Input([(20, 0.4), (18, 0)]), Settings(), "none", components=rig.stack
    )
    assert "streaming_asr" not in report["latency"]
    assert "streaming_turns" not in report
    assert heard(report) == ["offline"]
    assert not rig.online.blocks
    assert rig.online.closed == 0


def test_no_duplicate_stream_and_speculative_full_decode(rig):
    with pytest.raises(ValueError, match="prefetch"):
        rig.run(Input([(20, 0.4)]), asr_prefetch="always")
    assert rig.online.closed == 1


def test_source_failure_closes_dedicated_worker(rig):
    def fail(*args):
        raise RuntimeError("start failed")

    with pytest.raises(RuntimeError, match="start failed"):
        rig.run(SimpleNamespace(start=fail))
    assert rig.online.closed == 1


def test_exact_already_recognized_text_wins_with_or_without_capture():
    offline = Offline()
    shared = live.SharedASR(offline)
    block = np.ones(16000, np.float32)
    first = shared.recognition(0.0, 1.0, block)
    other = RecognizedSpeech("different", (("different", 0.0, 1.0),))
    capture = SimpleNamespace(resolve=lambda *args: other)
    assert shared.recognition(0.0, 1.0, block.copy(), capture=capture) is first
    assert shared.recognition(0.0, 1.0, -block, capture=capture) is other
    assert shared.recognition(0.0, 1.0, -block.copy()) is other
    assert len(offline.audio) == 1
    assert shared.cache_hits == 2
