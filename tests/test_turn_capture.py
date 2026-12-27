from types import SimpleNamespace

import numpy as np

from inkling_duplex.speech import INPUT_RATE, VAD_FRAME, RecognizedSpeech
from inkling_duplex.streaming_asr import MAX_SAMPLES, StreamingAdapter
from inkling_duplex.turn_capture import TurnCapture


class Recorder:
    def __init__(self, status="ok"):
        self.status = status
        self.seen = []
        self.closed = False
        self.cancelled = 0

    def begin(self):
        self.seen.append([])
        return self

    def push(self, block):
        self.seen[-1].append(block.copy())

    def finish_text(self):
        return "done"

    def finish(self):
        count = sum(map(len, self.seen[-1]))
        speech = RecognizedSpeech("done", (("done", 0.0, count / INPUT_RATE),))
        return SimpleNamespace(status=self.status, speech=speech)

    def cancel(self):
        self.cancelled += 1

    def close(self):
        self.closed = True


def test_turn_spans_carry_fractional_rounding_and_exact_pre_roll():
    model = Recorder()
    capture = TurnCapture(StreamingAdapter(model))
    source = np.arange(1010 * VAD_FRAME, dtype=np.float32)

    def clock(i):
        return i * VAD_FRAME / INPUT_RATE

    def span(a, b):
        return source[int(a * INPUT_RATE) : int(b * INPUT_RATE)]

    start = clock(710) - 0.03
    drift = 0
    try:
        for i in range(711, 1008):
            drift += int(clock(i) * INPUT_RATE) != i * VAD_FRAME
            capture.advance(start, clock(i), span)
        assert drift > 0
        expected = span(start, clock(1008))
        result = capture.resolve(start, clock(1008), expected)
        assert result.text == "done"
        np.testing.assert_array_equal(np.concatenate(model.seen[-1]), expected)
        assert all(len(block) == VAD_FRAME for block in model.seen[-1][:-1])
        assert capture.counts == {"ok": 1}
    finally:
        capture.close()
    assert model.closed
    assert model.cancelled == 1


def test_resumed_candidate_must_use_complete_fallback():
    source = np.ones(3 * INPUT_RATE, np.float32)
    model = Recorder()
    capture = TurnCapture(StreamingAdapter(model))
    try:
        capture.advance(0.0, 1.0, lambda a, b: source[:INPUT_RATE])
        assert capture.resolve(0.0, 1.0, source[:INPUT_RATE]).text == "done"
        capture.advance(0.0, 2.0, lambda a, b: source[: 2 * INPUT_RATE])
        assert capture.resolve(0.0, 2.0, source[: 2 * INPUT_RATE]) is None
        assert len(model.seen) == 1
        capture.reset()
        capture.advance(2.0, 3.0, lambda a, b: source[-INPUT_RATE:])
        assert capture.resolve(2.0, 3.0, source[-INPUT_RATE:]).text == "done"
        assert len(model.seen) == 2
    finally:
        capture.close()


def test_new_start_cancels_prior_and_refuses_stale_endpoint():
    samples = np.ones(INPUT_RATE, np.float32)
    adapter = StreamingAdapter(Recorder())
    capture = TurnCapture(adapter)
    try:
        for start in [0.0, 1.0]:
            capture.advance(start, start + 1.0, lambda a, b: samples)
        assert capture.counts == {"cancelled": 1}
        assert capture.resolve(0.0, 1.0, samples) is None
        assert capture.resolve(1.0, 2.0, samples).text == "done"
    finally:
        capture.close()


def test_missing_or_altered_pcm_never_supplies_words():
    samples = np.ones(INPUT_RATE, np.float32)
    capture = TurnCapture(StreamingAdapter(Recorder()))
    try:
        capture.advance(0.0, 1.0, lambda a, b: samples)
        assert capture.resolve(0.0, 1.0, -samples) is None
        capture.advance(1.0, 2.0, lambda a, b: samples[:-1])
        assert capture.resolve(1.0, 2.0, samples) is None
        capture.advance(2.0, 3.0, lambda a, b: samples)
        assert capture.resolve(2.0, 3.0, samples[:-1]) is None
        assert capture.counts.get("ok", 0) == 0
    finally:
        capture.close()


def test_no_stream_restart_for_oversize_eof_or_unsupported_audio():
    source = np.ones(MAX_SAMPLES + VAD_FRAME, np.float32)
    capture = TurnCapture(StreamingAdapter(Recorder("unsupported")))
    try:
        end = len(source) / INPUT_RATE
        capture.advance(0.0, end, lambda a, b: source)
        capture.advance(0.0, end + 1.0, lambda a, b: source[:INPUT_RATE])
        assert capture.resolve(0.0, end, source) is None
        assert capture.counts == {"over_window": 1}
        capture.reset()
        capture.advance(0.0, 1.0, lambda a, b: source[:INPUT_RATE])
        assert capture.resolve(0.0, 1.0, source[:INPUT_RATE]) is None
        assert capture.counts["unsupported"] == 1
        capture.advance(2.0, 3.0, lambda a, b: source[:INPUT_RATE])
    finally:
        capture.close()
    assert capture.counts.get("ok", 0) == 0
    assert sum(capture.counts.values()) == 3
