import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_s2s.config import DEFAULT_POLICY
from adaptive_s2s.tts import KokoroTTS
from adaptive_s2s.types import VoiceControls
from inkling_duplex.phrases import PhraseSplitter
from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE, PhraseSynthesis


def test_preview_waits_for_confirmation_and_does_not_change_the_split():
    stream = PhraseSplitter()
    assert stream.feed("Got it,") == []
    assert stream.preview() == stream.preview() == "Got it,"
    assert stream.feed(" Friday for the architecture review.") == ["Got it,"]
    assert stream.preview() == "Friday for the architecture review."
    assert stream.flush() == ["Friday for the architecture review."]
    assert stream.preview() is None


@pytest.mark.parametrize("text", ["Sure,", "Uh", "Call Dr.", "You owe $1,", "Pay 3.", "Around 10:", "I can help "])
def test_no_preview_for_incomplete_or_ambiguous_text(text):
    stream = PhraseSplitter()
    assert stream.feed(text) == []
    assert stream.preview() is None


def test_preview_uses_confirmed_typography_and_floor():
    stream = PhraseSplitter()
    assert stream.feed("**That’s fine**,") == []
    assert stream.preview() == "That's fine,"
    assert stream.feed(" go ahead,") == ["That's fine,"]
    assert stream.preview() is None
    assert stream.feed(" please!") == []
    assert stream.preview() == "go ahead, please!"
    assert stream.feed(" Next") == ["go ahead, please!"]
    assert stream.flush() == ["Next"]


def test_future_finished_before_confirmation_is_reused_only_once():
    calls, sent = [], []
    ready = Event()

    def synth(text):
        calls.append(text)
        ready.set()
        return np.ones(4, np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, synth, lambda p, a: sent.append((p, a)), lambda: True, cancel=lambda: None)
        q.preview("Sounds good,")
        q.preview("Sounds good,")
        assert ready.wait(1)
        pool.submit(lambda: None).result(timeout=1)
        assert not sent
        assert q.submit("Sounds good,")
        q.preview(None)
        assert q.submit("we can wait.")
        q.finish()
    assert [p for p, _ in sent] == calls == ["Sounds good,", "we can wait."]
    assert all(np.array_equal(a, np.ones(4)) for _, a in sent)


@pytest.mark.parametrize("retract", [True, False])
def test_mismatched_audio_is_cancelled_and_never_published(retract):
    started = Event()
    cancelled = Event()
    sent = []

    def synth(text):
        if text == "Visit example.":
            started.set()
            assert cancelled.wait(2)
        return np.ones(4, np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, synth, lambda p, a: sent.append(p), lambda: True, cancel=cancelled.set)
        q.preview("Visit example.")
        assert started.wait(1)
        if retract:
            q.preview(None)
            assert cancelled.is_set()
        assert q.submit("Visit example.org instead.")
        q.finish()
    assert cancelled.is_set()
    assert sent == ["Visit example.org instead."]


def test_queued_preview_cancel_does_not_cut_previous_confirmed_phrase():
    started, finish_first = Event(), Event()
    calls, sent = [], []

    def synth(text):
        calls.append(text)
        if text == "First one.":
            started.set()
            assert finish_first.wait(2)
        return np.ones(2, np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, synth, lambda p, a: sent.append(p), lambda: True, cancel=lambda: pytest.fail("cut committed speech"))
        assert q.submit("First one.")
        assert started.wait(1)
        q.preview("Bad preview.")
        q.preview(None)
        assert q.submit("Correct phrase.")
        finish_first.set()
        q.finish()
    assert calls == sent == ["First one.", "Correct phrase."]


def test_stale_reply_drops_preview_and_cannot_publish_already_scheduled_audio():
    active, started, released = Event(), Event(), Event()
    active.set()
    sent = []

    def synth(text):
        started.set()
        assert released.wait(2)
        return np.ones(3, np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, synth, lambda p, a: sent.append(p), active.is_set)
        q.preview("Early audio.")
        assert q.submit("Early audio.")
        assert started.wait(1)
        active.clear()
        released.set()
        assert q.submit("Stale reply.") is False
        q.finish()
    assert sent == []


def test_empty_audio_suppressed_and_real_failures_propagate():
    def synth(text):
        if text == "Broken.":
            raise RuntimeError("synthesizer failed")
        return np.empty(0, np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, synth, lambda *_: pytest.fail("empty audio"), lambda: True, cancel=lambda: None)
        assert q.submit("Cancelled.")
        q.preview("Broken.")
        assert q.submit("Broken.")
        with pytest.raises(RuntimeError, match="synthesizer failed"):
            q.finish()


def fake_voice(tmp_path, create):
    model = tmp_path / "model.onnx"
    voices = tmp_path / "voices.bin"
    model.touch()
    voices.touch()
    voice = KokoroOnnxVoice(model_path=model, voices_path=voices, speed=1.02)
    voice.tts._model = SimpleNamespace(create=create)
    return voice


def test_finishing_preview_cannot_pass_its_late_cancellation_to_the_next_turn(tmp_path):
    preview_started, finish_preview = Event(), Event()
    next_started, cancelled = Event(), Event()
    sent = []

    def create(text, **kwargs):
        if text == "Old preview.":
            preview_started.set()
            assert finish_preview.wait(2)
        else:
            next_started.set()
            assert cancelled.wait(2)
        return np.ones(32), OUTPUT_RATE

    voice = fake_voice(tmp_path, create)

    def cancel():
        finish_preview.set()
        next_started.wait(0.05)
        voice.cancel()
        cancelled.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        old = PhraseSynthesis(pool, voice.synthesize, lambda text, _: sent.append(text), lambda: True, cancel)
        new = PhraseSynthesis(pool, voice.synthesize, lambda text, _: sent.append(text), lambda: True, voice.cancel)
        old.preview("Old preview.")
        assert preview_started.wait(1)
        new.submit("New turn.")
        old.preview(None)
        new.finish()
    assert sent == ["New turn."]


def test_voice_warm_is_idempotent_and_preserves_speed_pause_and_sample_rate(tmp_path):
    calls = []

    def create(text, **kwargs):
        calls.append((text, kwargs))
        return np.ones(80, np.float64), OUTPUT_RATE

    voice = fake_voice(tmp_path, create)
    assert not len(voice.synthesize("  "))
    assert not calls
    voice.warm()
    voice.warm()
    assert len(calls) == 1
    for multiplier, target in [(0.92, 1.02 * 0.92), (1.06, 1.02 * 1.06), (0.5, 0.85), (1.4, 1.15)]:
        audio = voice.synthesize("First part. Second part.", style=SimpleNamespace(speed=multiplier))
        assert audio.dtype == np.float32
        assert len(audio) == 160 + round(OUTPUT_RATE * DEFAULT_POLICY.base_pause_ms / 1000)
        assert not audio[80:-80].any()
        for _, kwargs in calls[-2:]:
            assert kwargs == {"voice": voice.voice, "speed": voice.tts.engine_speed(target), "lang": "en-us"}
    voice.warm()
    assert len(calls) == 9


def test_invalidation_drops_entire_result_and_stops_at_sentence_boundary(tmp_path):
    calls = []
    started, release = Event(), Event()

    def create(text, **kwargs):
        calls.append(text)
        started.set()
        assert release.wait(2)
        return np.ones(80), OUTPUT_RATE

    voice = fake_voice(tmp_path, create)
    with ThreadPoolExecutor(max_workers=1) as pool:
        stale = pool.submit(voice.synthesize, "First part. Do not synthesize.")
        assert started.wait(1)
        voice.cancel()
        release.set()
        result = stale.result(timeout=1)
    assert result.size == 0 and result.dtype == np.float32
    assert voice.synthesize("New reply.").size == 80
    assert calls == ["First part.", "New reply."]


def test_cancel_does_not_hide_next_failure(tmp_path):
    def fail(text, **kwargs):
        raise RuntimeError("bad model")

    voice = fake_voice(tmp_path, fail)
    voice.cancel()
    with pytest.raises(RuntimeError, match="bad model"):
        voice.synthesize("Test.")


def test_wrong_rate_rejected_before_playback(tmp_path):
    voice = fake_voice(tmp_path, lambda *args, **kwargs: (np.ones(80), 16000))
    with pytest.raises(RuntimeError, match="16000"):
        voice.synthesize("Test.")


def test_decimal_and_domain_stay_in_the_same_utterance(tmp_path):
    calls = []

    def create(text, **kwargs):
        calls.append(text)
        return np.ones(8), OUTPUT_RATE

    voice = fake_voice(tmp_path, create)
    parts = ["It costs 3.50 today.", 'Visit example.org and click "Next."', "Any questions?"]
    audio = voice.synthesize(" ".join(parts))
    assert calls == parts
    assert len(audio) == 3 * 8 + 2 * round(OUTPUT_RATE * DEFAULT_POLICY.base_pause_ms / 1000)


def test_incomplete_number_never_reaches_preview_or_confirmation():
    splitter = PhraseSplitter()
    assert splitter.feed("It costs 3.") == []
    assert splitter.preview() is None
    assert splitter.feed("50 today.") == []
    assert splitter.preview() == "It costs 3.50 today."
    assert splitter.flush() == ["It costs 3.50 today."]


def test_thread_limit_respects_small_hosts_and_runtime_override(monkeypatch):
    monkeypatch.setattr("inkling_duplex.speech.os.cpu_count", lambda: 2)
    assert KokoroOnnxVoice().tts.cpu_threads == 2
    assert KokoroOnnxVoice(cpu_threads=0).tts.cpu_threads == 0
    with pytest.raises(ValueError):
        KokoroTTS(cpu_threads=-1)


def test_older_kokoro_from_session_still_caps_cpu_and_receives_cancel(tmp_path, monkeypatch):
    import onnxruntime as ort

    runs = []

    class Session:
        def __init__(self, path, options, providers):
            assert providers == ["CPUExecutionProvider"]
            assert options.intra_op_num_threads == 2

        def run(self, outputs, inputs, options):
            runs.append(options)
            return np.ones(32), OUTPUT_RATE

    class LegacyKokoro:
        @classmethod
        def from_session(cls, session, path):
            return SimpleNamespace(create=lambda text, **kwargs: session.run(None, {}))

    monkeypatch.setattr(ort, "InferenceSession", Session)
    monkeypatch.setitem(sys.modules, "kokoro_onnx", SimpleNamespace(Kokoro=LegacyKokoro))
    monkeypatch.setitem(sys.modules, "kokoro_onnx.session", None)
    monkeypatch.setenv("ONNX_PROVIDER", "CPUExecutionProvider")
    model = tmp_path / "model.onnx"
    voices = tmp_path / "voices.bin"
    model.touch()
    voices.touch()
    voice = KokoroOnnxVoice(model_path=model, voices_path=voices, cpu_threads=2)
    assert len(voice.synthesize("First.")) == 32
    voice.cancel()
    assert len(voice.synthesize("Next.")) == 32
    assert runs[0].terminate and not runs[1].terminate


def test_cancel_is_scoped_to_one_voice(tmp_path):
    started, resume = Event(), Event()

    def create(text, **kwargs):
        started.set()
        assert resume.wait(2)
        return np.ones(32), OUTPUT_RATE

    first = fake_voice(tmp_path, create)
    second = fake_voice(tmp_path, create)
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(first.tts.synthesize, "First voice.", VoiceControls())
        assert started.wait(1)
        second.cancel()
        resume.set()
        audio, rate = active.result(timeout=1)
    assert len(audio) == 32 and rate == OUTPUT_RATE


@pytest.mark.slow
def test_cached_onnx_run_receives_cancellation_and_subsequent_request_succeeds(monkeypatch):
    voice = KokoroOnnxVoice(cpu_threads=2)
    if not (voice.tts.model_path.is_file() and voice.tts.voices_path.is_file()):
        pytest.skip("Kokoro model files are not cached")
    pytest.importorskip("kokoro_onnx.session")
    monkeypatch.setenv("ONNX_PROVIDER", "CPUExecutionProvider")
    voice.warm()
    session = voice.tts._load().sess
    assert session.get_session_options().intra_op_num_threads == 2
    entered, resume, interrupted = Event(), Event(), Event()
    run = session.run

    def hold(*args, **kwargs):
        entered.set()
        assert resume.wait(2)
        try:
            return run(*args, **kwargs)
        except Exception:
            interrupted.set()
            raise

    monkeypatch.setattr(session, "run", hold)
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(voice.synthesize, "Old reply.")
        assert entered.wait(2)
        voice.cancel()
        resume.set()
        assert active.result(timeout=5).size == 0
    assert interrupted.is_set()
    assert voice.synthesize("New reply.").size > OUTPUT_RATE // 4


@pytest.mark.parametrize("preview", [True, False])
def test_cancel_between_worker_dispatch_and_onnx_start_skips_inference(tmp_path, preview):
    called, published = [], []
    entered, resume, active = Event(), Event(), Event()
    active.set()

    def create(text, **kwargs):
        called.append(text)
        return np.ones(32), OUTPUT_RATE

    voice = fake_voice(tmp_path, create)

    def delayed(text):
        entered.set()
        assert resume.wait(2)
        return voice.synthesize(text)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, delayed, lambda p, a: published.append(p), active.is_set, cancel=voice.cancel)
        if preview:
            q.preview("Old reply.")
        else:
            q.submit("Old reply.")
        assert entered.wait(1)
        if preview:
            q.preview(None)
        else:
            active.clear()
            voice.cancel()
        resume.set()
        q.finish()
    assert not published and not called
    assert voice.synthesize("Fresh reply.").size > 0
    assert called == ["Fresh reply."]


def test_preview_waits_for_the_closing_quote():
    stream = PhraseSplitter()
    assert stream.feed('He said "take care.') == []
    assert stream.preview() is None
    assert stream.feed('"') == []
    assert stream.preview() == 'He said "take care."'
    assert stream.feed(" Next") == ['He said "take care."']


def test_preview_is_disabled_without_a_cancel_callback():
    rendered, sent = [], []

    def synthesize(text):
        rendered.append(text)
        return np.ones(2, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        q = PhraseSynthesis(pool, synthesize, lambda p, a: sent.append(p), lambda: True)
        q.preview("Unconfirmed reply.")
        q.submit("Confirmed reply.")
        q.finish()
    assert rendered == sent == ["Confirmed reply."]
