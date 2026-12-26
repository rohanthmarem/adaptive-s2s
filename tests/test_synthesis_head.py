import queue
import sys
import time
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from inkling_duplex import live
from inkling_duplex.engine import BACKCHANNEL_CLIPS, DuplexEngine, Result, Settings
from inkling_duplex.speech import EnergyVoiceActivity, OUTPUT_RATE, StaticTurnEnd, VAD_FRAME
from inkling_duplex.synthesis_head import MARGIN, MAX_SKIP, SILENT_PEAK, trim_leading_quiet


FIRST = "The train leaves at noon."
NEXT = "Wait on platform two."


def clip(lead=1250):
    speech = np.linspace(-0.2, 0.2, 2100, dtype=np.float32)
    return np.concatenate((np.zeros(lead, np.float32), speech, np.zeros(3100, np.float32), speech))


@pytest.mark.parametrize("lead", [0, 17, MARGIN, MARGIN + 70, MAX_SKIP, MAX_SKIP + MARGIN, OUTPUT_RATE])
def test_only_quiet_samples_before_the_first_onset_are_removed(lead):
    original = clip(lead)
    samples = original.copy()
    trimmed = trim_leading_quiet(FIRST, samples)
    skipped = len(original) - len(trimmed)
    limit = max(0, min(MAX_SKIP, lead - MARGIN))
    assert max(0, limit - OUTPUT_RATE // 1000) <= skipped <= limit
    assert np.shares_memory(trimmed, samples)
    np.testing.assert_array_equal(trimmed, original[skipped:])
    np.testing.assert_array_equal(original, samples)


def test_quietest_point_before_weak_attack_is_preserved_with_lookbehind():
    audio = clip()
    audio[:800] = -SILENT_PEAK * 0.9
    audio[800] = -SILENT_PEAK
    audio[800 - MARGIN - 9] = 0
    np.testing.assert_array_equal(trim_leading_quiet(FIRST, audio), audio[800 - MARGIN - 9:])


@pytest.mark.parametrize("phrase", [
    *BACKCHANNEL_CLIPS, "Got it,", "Oh, okay.", "I see.", "Sounds good!", "Oh no,", "Uh-huh.",
    "Thanks.", "Absolutely.", "Of course.", "Understood.", "Got it, let's go.", "Sure, I can help.", "",
    "Got it thanks!", "Thank you so much!", "Mm hmm. I understand.", "Yes of course!", "I hear you now.",
    "No problem.", "That makes sense.", "Sounds good to me.", "‘I   understand now.’",
])
def test_acknowledgements_keep_their_entire_waveform(phrase):
    audio = clip()
    assert trim_leading_quiet(phrase, audio) is audio


@pytest.mark.parametrize("audio", [
    np.zeros(0, np.float32), np.full(4200, 0.0008, np.float32), np.ones((1800, 2), np.float32),
    np.full(2500, np.nan, np.float32), np.zeros(1024, np.int16),
])
def test_invalid_silent_and_unsupported_audio_are_left_alone(audio):
    assert trim_leading_quiet(FIRST, audio) is audio


@pytest.mark.parametrize(("enabled", "first"), [(False, FIRST), (True, FIRST), (True, "Got it,")])
def test_offline_commit_keeps_later_pauses_history_and_interruption_cutoffs(enabled, first):
    audio = clip()
    voice = SimpleNamespace(synthesize=lambda text: audio)
    engine = DuplexEngine(None, None, None, voice, None, Settings(trim_leading_quiet=enabled, backchannel=True))
    assert all(item is audio for item in engine.backchannel_audio)
    prepared = dict(
        text="When does it leave?", at=0.5, costs={}, cue_suffix="", prosody_state=None,
        rendered=[(first, 0.8, audio), (NEXT, 0.95, audio)],
    )
    result = Result(output=np.zeros(2 * OUTPUT_RATE, np.float32))
    reply = engine._commit(prepared, 1.0, result)
    start, follow = reply.chunks
    expected = trim_leading_quiet(first, audio) if enabled else audio
    np.testing.assert_array_equal(start.audio, expected)
    assert follow.audio is audio and follow.start == start.end
    assert start.start == 1.0 and result.history[-1].text == first + " " + NEXT
    cut = start.start + len(expected) / (2 * OUTPUT_RATE)
    engine._cut(result, cut)
    assert reply.interrupted_at == start.end == cut and follow.end == follow.start
    assert NEXT not in result.history[-1].text


class Source(queue.Queue):
    def __init__(self, resume, interrupt):
        super().__init__()
        self.resume = resume
        self.interrupt = interrupt
        self.finished_first = Event()
        self.frames = self
        self.index = 0
        self.received = []

    def start(self, player, recorder):
        self.player = player
        self.deadline = time.monotonic() + 3

    def get(self, timeout):
        assert time.monotonic() < self.deadline
        if self.index == 28 and self.resume:
            assert self.finished_first.wait(timeout=1)
        i = self.index
        if i < 75:
            self.index += 1
            voiced = i < 20 or (self.resume and 29 <= i < 43)
            return np.full(VAD_FRAME, 0.1 if voiced else 0.0, np.float32)
        if not self.received:
            if len(self.player.queue) < 2:
                return super().get(timeout=timeout)
            self.received = list(self.player.queue)
            if self.interrupt:
                self.player.pull(len(self.received[0][0]) // 2)
        if self.interrupt and i < 90:
            self.index += 1
            return np.full(VAD_FRAME, 0.1, np.float32)
        return None


@pytest.mark.parametrize(("enabled", "first", "resume", "interrupt"), [
    (False, FIRST, False, False), (True, FIRST, False, False), (True, "Got it,", False, False),
    (True, FIRST, True, False), (True, FIRST, False, True),
])
def test_live_trims_only_first_committed_clip_even_with_preview_or_user_resumption(enabled, first, resume, interrupt):
    source = Source(resume, interrupt)
    samples = clip()
    cancellations = []
    replies = iter((["An outdated reply."] if resume else []) + [first])

    def synthesize(text):
        if text == "An outdated reply.":
            source.finished_first.set()
        return samples

    def stream(prompt, stats):
        yield next(replies)
        yield " " + NEXT

    components = live.LiveComponents(
        SimpleNamespace(transcribe=lambda audio: "Please change the destination."),
        EnergyVoiceActivity(), StaticTurnEnd(),
        SimpleNamespace(synthesize=synthesize, cancel=lambda: cancellations.append(True)),
        SimpleNamespace(stream=stream),
    )
    settings = Settings(
        preview_speech=True, speculate=True, trim_leading_quiet=enabled,
        question_silence_s=0.55, statement_silence_s=0.55,
    )
    result = live.converse(source, settings, "unused", components=components)
    assert [entry[1] for entry in source.received] == [first, NEXT]
    expected = trim_leading_quiet(first, samples) if enabled else samples
    np.testing.assert_array_equal(source.received[0][0], expected)
    assert source.received[1][0] is samples
    assert len(result["endpoint_to_audio_s"]) == 1
    assert len(cancellations) >= 1 + int(resume or interrupt)
    if interrupt:
        assert any(event["type"] == "barge_in" for event in result["events"])
        assert not source.player.active and NEXT not in result["history"][-1]["text"]
    else:
        assert result["history"][-1]["text"] == first + " " + NEXT


def test_shutdown_cancels_in_flight_audio_without_publishing_a_partial_turn():
    started, cancelled, stopped = Event(), Event(), Event()

    class ClosingSource(Source):
        def get(self, timeout):
            if self.index == 50:
                assert started.wait(timeout=1)
                return None
            return super().get(timeout)

    def synthesize(text):
        started.set()
        assert cancelled.wait(timeout=1)
        stopped.set()
        return clip()

    source = ClosingSource(False, False)
    components = live.LiveComponents(
        SimpleNamespace(transcribe=lambda audio: "Please change the destination."),
        EnergyVoiceActivity(), StaticTurnEnd(),
        SimpleNamespace(synthesize=synthesize, cancel=cancelled.set),
        SimpleNamespace(stream=lambda prompt, stats: iter([FIRST])),
    )
    result = live.converse(source, Settings(trim_leading_quiet=True), "unused", components=components)
    assert stopped.wait(timeout=1) and cancelled.is_set()
    assert not result["endpoint_to_audio_s"] and not source.player.active
    assert result["history"][-1]["text"] == ""


def test_cli_opt_in_and_explicit_override(monkeypatch):
    seen = []
    monkeypatch.setattr(live, "MicSource", object)

    def capture(_, settings, *args):
        seen.append((settings.trim_leading_quiet, settings.preview_speech, settings.use_grounding))
        return {"latency": {}}

    monkeypatch.setattr(live, "converse", capture)
    for args in (
        [], ["--trim-leading-quiet", "--preview-speech", "--use-grounding"],
        ["--settings", '{"trim_leading_quiet":true}', "--no-trim-leading-quiet"],
    ):
        monkeypatch.setattr(sys, "argv", ["live", *args])
        live.main()
    assert seen == [(False, False, False), (True, True, True), (False, False, False)]
    with pytest.raises(TypeError):
        Settings(trim_leading_quiet="false")
