from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from inkling_duplex.speech import INPUT_RATE, VAD_FRAME, RecognizedSpeech
from inkling_duplex.streaming_asr import MAX_SAMPLES, StreamingAdapter

PCM = np.linspace(-0.5, 0.5, 5 * VAD_FRAME + 19, dtype=np.float32)
WORDS = (("I", 0.0, 0.04), ("know.", 0.04, 0.15))
SPEECH = RecognizedSpeech("I know.", WORDS)


class Backend:
    def __init__(self, *, block="", fail=""):
        self.block = block
        self.fail = fail
        self.entered = Event()
        self.resume = Event()
        self.ids = set()
        self.log = []
        self.active = False
        self.blocks = []
        self.text = SPEECH.text
        self.final = SimpleNamespace(status="ok", speech=SPEECH)

    def record(self, stage):
        self.ids.add(get_ident())
        self.log.append(stage)
        if self.block == stage:
            self.block = ""
            self.entered.set()
            if not self.resume.wait(2):
                raise AssertionError("Test worker stuck")
        if self.fail == stage:
            self.fail = ""
            raise RuntimeError("decoder exception")

    def begin(self):
        assert not self.active
        self.record("begin")
        self.active = True
        return self

    def push(self, block):
        assert self.active
        self.record("push")
        self.blocks.append(block.copy())

    def finish_text(self):
        assert self.active
        self.record("flush")
        return self.text

    def finish(self):
        assert self.active
        self.record("align")
        return self.final

    def cancel(self):
        assert self.active
        self.active = False
        self.record("cancel")

    def close(self):
        assert not self.active
        self.record("close")


@contextmanager
def running(*, block="", fail="", timeout_s=1):
    model = Backend(block=block, fail=fail)
    adapter = StreamingAdapter(model, timeout_s=timeout_s)
    try:
        yield model, adapter
    finally:
        model.resume.set()
        adapter.close()
    assert len(model.ids) == 1 and get_ident() not in model.ids
    assert model.log.count("close") == 1


def complete(adapter, at=0):
    turn = adapter.begin(at)
    assert turn.push(at, PCM)
    return turn.stop(at + len(PCM), PCM)


def test_irregular_preroll_is_reblocked_without_padding_and_uses_owned_memory():
    with running(block="push") as (model, adapter):
        offset = 2937
        frame = PCM.copy()
        turn = adapter.begin(offset)
        assert turn.push(offset, frame[:703])
        assert model.entered.wait(1)
        assert turn.push(offset + 703, frame[703:])
        frame.fill(0)
        model.resume.set()
        assert turn.stop(offset + len(PCM), PCM) == SPEECH
        assert [len(x) for x in model.blocks] == [512] * 5 + [19]
        np.testing.assert_array_equal(np.concatenate(model.blocks), PCM)
        assert turn.stop(offset + len(PCM), PCM) is None
        assert not turn.push(offset, PCM)
        turn.cancel()
        stats = turn.metrics()
        assert stats["received"] == stats["consumed"] == stats["peak_pending_samples"] == len(PCM)
        assert stats["status"] == "ok"
        assert stats["seconds"]["push"] >= stats["seconds"]["slowest_push"] > 0
        assert stats["seconds"]["stop"] >= stats["seconds"]["align"]
        assert adapter.counts == {"ok": 1}


@pytest.mark.parametrize("stage", ["begin", "push", "flush", "align", "cancel"])
def test_inflight_cancel_never_commits_or_cancels_a_new_turn(stage):
    with running(block=stage) as (model, adapter), ThreadPoolExecutor(1) as replies:
        turn = adapter.begin(0)
        assert turn.push(0, PCM)
        outcome = replies.submit(turn.stop, len(PCM), PCM)
        assert model.entered.wait(1)
        turn.cancel()
        try:
            assert outcome.result(timeout=0.5) is None
            assert turn.metrics()["draining"]
            fresh = adapter.begin(0)
            assert fresh.push(0, PCM)
            assert not turn.push(0, PCM)
            turn.cancel()
        finally:
            model.resume.set()
        assert fresh.stop(len(PCM), PCM) == SPEECH
        assert not turn.metrics()["draining"]
        assert model.log.count("cancel") == 2
        assert model.log.index("cancel") < model.log.index("begin", 1)
        assert model.log.count("align") == 1 + (stage in ("align", "cancel"))
        assert adapter.counts == {"cancelled": 1, "ok": 1}


def test_revisions_coalesce_while_an_old_native_call_is_blocked():
    with running(block="push") as (model, adapter):
        old = adapter.begin(10)
        assert old.push(10, PCM)
        assert model.entered.wait(1)
        for i in range(80):
            fresh = adapter.begin(i)
            assert fresh.push(i, PCM)
        assert old.stop(10 + len(PCM), PCM) is None
        model.resume.set()
        assert fresh.stop(79 + len(PCM), PCM) == SPEECH
        assert model.log.count("begin") == 2
        assert model.log.count("flush") == 1
        assert len(model.blocks) == 7
        assert adapter.counts == {"superseded": 80, "ok": 1}


@pytest.mark.parametrize("change", ["end", "pcm", "length", "type"])
def test_origin_and_pcm_identity_are_both_required(change):
    with running() as (model, adapter):
        turn = adapter.begin(40)
        assert turn.push(40, PCM)
        other = PCM.copy()
        if change == "pcm":
            other[-1] += 1e-5
        elif change == "length":
            other = other[:-1]
        elif change == "type":
            other = other.astype(np.float64)
        assert turn.stop(40 + len(PCM) + (change == "end"), other) is None
        assert turn.metrics()["status"] == "mismatch"
        assert complete(adapter) == SPEECH
        assert model.log.count("flush") == 1


def test_sample_holes_replays_and_bad_pcm_poison_only_that_turn():
    with running() as (model, adapter):
        for first in [134, 136]:
            turn = adapter.begin(35)
            assert turn.push(35, PCM[:100])
            assert not turn.push(first, PCM[100:])
            assert turn.stop(35 + len(PCM), PCM) is None
        for bad in [
            np.zeros(0, np.float32),
            np.array([np.nan], dtype="f"),
            np.array([np.inf], dtype="f"),
            np.ones((32, 2), dtype="f"),
            np.zeros(5, dtype=np.int16),
        ]:
            assert not adapter.begin(0).push(0, bad)
        assert not adapter.begin(0).push(0, np.zeros(MAX_SAMPLES + 1, dtype="f"))
        assert model.log == []
        assert complete(adapter) == SPEECH
        assert adapter.counts == {"discontinuous": 2, "bad_audio": 5, "over_window": 1, "ok": 1}


@pytest.mark.parametrize(
    "reason", ["empty", "unsupported", "no_path", "no_ticks", "over_window", "text_only"]
)
def test_declined_timing_never_supplies_text_to_the_prosody_fallback(reason):
    with running() as (model, adapter):
        model.final.status = reason
        assert complete(adapter) is None
        assert adapter.counts == {reason: 1}


@pytest.mark.parametrize(
    "words",
    [
        (),
        (("I", 0, 0.15),),
        (("I", 0, 0.02), ("know", 0.02, 0.1)),
        (("I", 0, 0), ("know.", 0.0, 0.09)),
        (("I", 0, 0.02), ("know.", 0.01, 0.09)),
        (("I", -0.01, 0.05), ("know.", 0.1, 0.15)),
        (("I", 0, 0.05), ("know.", 0.1, (len(PCM) + 1) / INPUT_RATE)),
        (("I", 0, 0.05), ("know.", 0.1, float("nan"))),
    ],
)
def test_missing_rewritten_and_unusable_spans_decline(words):
    with running() as (model, adapter):
        model.final.speech = RecognizedSpeech(SPEECH.text, words)
        assert complete(adapter) is None
        assert adapter.counts == {"invalid": 1}


def test_no_revision_after_final_text():
    with running() as (model, adapter):
        model.text = "I know?"
        assert complete(adapter) is None
        assert adapter.counts == {"invalid": 1}


@pytest.mark.parametrize("stage", ["begin", "push", "flush", "align"])
def test_decoder_errors_decline_and_the_next_request_starts_fresh(stage):
    with running(fail=stage) as (_model, adapter):
        turn = adapter.begin(0)
        assert turn.push(0, PCM)
        assert turn.stop(len(PCM), PCM) is None
        assert turn.metrics()["error"] == "RuntimeError"
        assert complete(adapter) == SPEECH
        assert adapter.counts == {"decoder_error": 1, "ok": 1}


def test_stop_timeout_retires_the_generation_before_native_return():
    with running(block="align", timeout_s=0.05) as (model, adapter):
        assert complete(adapter) is None
        assert model.entered.is_set()
        model.resume.set()
        assert complete(adapter) == SPEECH
        assert adapter.counts == {"timeout": 1, "ok": 1}


def test_shutdown_during_flush_is_serialized_and_idempotent():
    with running(block="flush") as (model, adapter), ThreadPoolExecutor(2) as pool:
        old = pool.submit(complete, adapter)
        assert model.entered.wait(1)
        closing = pool.submit(adapter.close)
        try:
            assert old.result(timeout=0.5) is None
            with pytest.raises(RuntimeError):
                adapter.begin(0)
        finally:
            model.resume.set()
        closing.result(timeout=1)
        assert "align" not in model.log
        assert adapter.counts == {"closed": 1}


def test_native_cancel_failure_is_fatal_and_never_returns_cached_text():
    model = Backend(fail="cancel")
    adapter = StreamingAdapter(model)
    assert complete(adapter) is None
    with pytest.raises(RuntimeError):
        adapter.begin(0)
    with pytest.raises(RuntimeError, match="shut down"):
        adapter.close()
    assert adapter.counts == {"backend_failed": 1}
    assert model.log[-1] == "close"


@pytest.mark.parametrize("reason", ["mismatch", "resumed"])
def test_ring_reuse_and_new_audio_while_waiting_for_alignment_cancel_the_result(reason):
    with running(block="align") as (model, adapter), ThreadPoolExecutor(1) as pool:
        turn = adapter.begin(0)
        assert turn.push(0, PCM)
        request = PCM.copy()
        waiting = pool.submit(turn.stop, len(request), request)
        assert model.entered.wait(1)
        if reason == "mismatch":
            request[-1] = 0
        else:
            assert not turn.push(len(PCM), PCM[:VAD_FRAME])
        model.resume.set()
        assert waiting.result(timeout=1) is None
        assert adapter.counts == {reason: 1}
        assert complete(adapter) == SPEECH


def test_exact_live_spans_when_integer_sample_time_rounds_back_by_one():
    frame_end = 1001 * VAD_FRAME
    endpoint = int((frame_end / INPUT_RATE) * INPUT_RATE)
    assert endpoint == frame_end - 1
    first = 977 * VAD_FRAME
    audio = np.linspace(-0.1, 0.1, frame_end - first, dtype=np.float32)
    with running() as (model, adapter):
        wrong = adapter.begin(first)
        assert wrong.push(first, audio)
        assert wrong.stop(endpoint, audio[:-1]) is None
        fresh = adapter.begin(first)
        current = first
        for n in range(first + VAD_FRAME, frame_end + 1, VAD_FRAME):
            end = int((n / INPUT_RATE) * INPUT_RATE)
            assert fresh.push(current, audio[current - first : end - first])
            current = end
        assert fresh.stop(endpoint, audio[:-1]) == SPEECH
        np.testing.assert_array_equal(np.concatenate(model.blocks[-24:]), audio[:-1])
        assert adapter.counts == {"mismatch": 1, "ok": 1}


@pytest.mark.parametrize("with_path", [True, False])
def test_real_turn_bounds_and_clock_pipeline_with_fake_decode_and_features(monkeypatch, with_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from decode_live_asr_gamma.pipeline import StreamingASR

    from inkling_duplex.engine import preview_prosody
    from inkling_duplex.live import SharedASR
    from inkling_duplex.turns import TurnSettings, TurnTaker

    backend = Backend()
    backend.final = RecognizedSpeech("I know.", (("I", 3.0, -1.0), ("know.", 4, 6)))
    encodings = []
    features = SimpleNamespace(segments=encodings, push=lambda x: encodings.append(x.reshape(1, -1, 1280)))
    ctc = Mock(return_value=[(0.3, 0.4), (0.5, 0.78)] if with_path else None)
    model = StreamingASR(backend, SimpleNamespace(stream=lambda: features), SimpleNamespace(align=ctc))
    adapter = StreamingAdapter(model)
    classic = Mock(return_value=[("fallback", 0.1, 0.6)])
    shared = SharedASR(SimpleNamespace(words=classic))
    taker = TurnTaker(TurnSettings(speculate=False), lambda a, b: "", lambda a, b: 1)
    ring = np.linspace(-0.3, 0.4, 48 * VAD_FRAME, dtype="f")
    turn = None
    try:
        for i in range(1, 48):
            t = i * VAD_FRAME / INPUT_RATE
            events = taker.step(t, float(12 < i < 32), VAD_FRAME / INPUT_RATE, False)
            if taker.turn_open and turn is None:
                first = cursor = int(taker.turn_start * INPUT_RATE)
                turn = adapter.begin(first)
            end = int(t * INPUT_RATE)
            if turn is not None:
                assert turn.push(cursor, ring[cursor:end])
                cursor = end
            if events:
                (event,) = events
                assert event.kind == "endpoint"
                assert first == int(event.start * INPUT_RATE)
                assert end == int(event.end * INPUT_RATE)
                audio = ring[first:end].copy()
                speech = turn.stop(end, audio) or shared.recognition(event.start, event.end, audio)
                break
        else:
            pytest.fail("No endpoint")
        np.testing.assert_array_equal(np.concatenate(backend.blocks), audio)
        hidden, labels, duration = ctc.call_args.args
        assert labels == ("i", "know")
        assert duration == len(audio) / INPUT_RATE
        np.testing.assert_array_equal(hidden.reshape(-1), audio[: len(audio) // 1280 * 1280])
        observe = Mock(return_value="observed")
        analyzer = SimpleNamespace(state=SimpleNamespace(clone=lambda: "state"), analyze=observe)
        assert preview_prosody(analyzer, audio, speech.text, list(speech.words), affect_stream=features) == (
            "observed",
            "state",
        )
        expected = [("I", 0.3, 0.4), ("know.", 0.5, 0.78)] if with_path else [("fallback", 0.1, 0.6)]
        assert observe.call_args.args[2] == expected
        assert observe.call_args.kwargs["affect_stream"] is features
        assert classic.call_count == int(not with_path)
        assert adapter.counts == {"ok" if with_path else "no_path": 1}
    finally:
        shared.close()
        adapter.close()
