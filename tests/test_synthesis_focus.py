from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soxr

from inkling_duplex.synthesis_focus import (
    GAIN_DB, MAX_EXTRA, PEAK_CEILING, RATE, WordSpan, WordTarget, apply_focus,
)
from inkling_duplex.synthesis_focus_kokoro import PAUSE, FocusVoice, kokoro_words


def vowel(hz=181.0, amplitude=0.16):
    t = np.arange(8400) / RATE
    cycle = 2 * np.pi * hz * t
    x = amplitude * (np.sin(cycle) + 0.2 * np.sin(2 * cycle))
    x[:600] *= np.linspace(0, 1, 600)
    x[-600:] *= np.linspace(1, 0, 600)
    return x.astype(np.float32)


def pair(hz=181.0, amplitude=0.16):
    signal = vowel(hz, amplitude)
    words = (WordSpan("move", 0, 8400, 2200, 6200), WordSpan("move", 9600, 18000, 11800, 15800))
    return np.concatenate((signal, np.zeros(1200, np.float32), signal)), words


def pitch(signal):
    return RATE / np.mean(np.diff(np.flatnonzero(np.diff(np.sign(signal)) > 0)))


@pytest.mark.parametrize("hz", [84, 105, 176, 204, 295, 384])
@pytest.mark.parametrize("index", [0, 1])
def test_same_spelling_uses_the_selected_occurrence_and_preserves_every_other_sample(hz, index):
    audio, words = pair(hz)
    original = audio.copy()
    neutral = apply_focus(audio, words)
    assert neutral.audio is audio and neutral.status == "neutral"
    result = apply_focus(audio, words, WordTarget(index, "Move"))
    assert result.status == "accent" and 0 < result.added <= MAX_EXTRA
    assert result.cycles >= 6 and result.gain_db == GAIN_DB
    assert result.audio.dtype == audio.dtype and len(result.audio) == len(audio) + result.added
    start, stop = words[index].start, words[index].end
    marked = result.words[index]
    assert (marked.start, marked.end) == (start, stop + result.added)
    assert marked.start < marked.vowel_start < marked.vowel_end < marked.end
    np.testing.assert_array_equal(original, audio)
    np.testing.assert_array_equal(result.audio[:start + 1], original[:start + 1])
    np.testing.assert_array_equal(result.audio[marked.end - 1:], original[stop - 1:])
    sibling = result.words[1 - index]
    before = words[1 - index]
    np.testing.assert_array_equal(result.audio[sibling.start:sibling.end], original[before.start:before.end])
    center = result.audio[marked.vowel_start:marked.vowel_end]
    assert 0.75 < 12 * np.log2(pitch(center) / hz) < 2.1
    assert 1.5 < 20 * np.log10(np.std(center) / np.std(audio[start + 2200:start + 6200])) < 2.6
    assert np.max(abs(np.diff(result.audio))) < 1.4 * np.max(abs(np.diff(audio)))


def test_level_and_length_arms_isolate_their_cues():
    audio, words = pair()
    target = WordTarget(0, "move")
    louder = apply_focus(audio, words, target, mode="level")
    longer = apply_focus(audio, words, target, mode="length")
    assert louder.added == 0 and louder.cycles == 0 and louder.gain_db == GAIN_DB
    assert longer.added > 0 and longer.gain_db == 0 and longer.cycles
    center = longer.audio[2200:6200 + longer.added]
    assert abs(12 * np.log2(pitch(center) / 181)) < 0.1
    assert abs(20 * np.log10(np.std(center) / np.std(audio[2200:6200]))) < 0.2
    np.testing.assert_array_equal(longer.audio[8400 + longer.added:], audio[8400:])


def test_pitch_glide_keeps_its_direction_and_the_leading_fricative_is_not_repeated():
    t = np.arange(12000) / RATE
    signal = (0.11 * np.sin(2 * np.pi * (105 * t + 110 * t ** 2))).astype(np.float32)
    signal[:2200] = np.random.default_rng(51).normal(0, 0.034, 2200)
    word = WordSpan("save", 0, len(signal), 3400, 9000)
    result = apply_focus(signal, (word,), WordTarget(0, "save"))
    assert result.status == "accent" and result.added > 0
    assert pitch(result.audio[-3000:]) > pitch(result.audio[3000:5500])
    np.testing.assert_allclose(
        result.audio[700:2200], signal[700:2200] * 10 ** (GAIN_DB / 20), atol=1e-7,
    )


def test_low_headroom_cannot_clip_or_quietly_rescale_the_rest():
    audio, words = pair()
    audio[:8400] = vowel(amplitude=0.89)
    result = apply_focus(audio, words, WordTarget(0, "move"))
    assert result.audio.dtype == audio.dtype and result.gain_db < GAIN_DB
    assert np.max(np.abs(soxr.resample(result.audio, RATE, 8 * RATE))) <= PEAK_CEILING
    np.testing.assert_array_equal(result.audio[8400 + result.added:], audio[8400:])
    audio[1000] = 1.01
    rejected = apply_focus(audio, words, WordTarget(0, "move"), mode="level")
    assert rejected.status == "headroom" and rejected.audio is audio


def test_noise_is_not_repeated_and_silence_stays_silent():
    audio, words = pair()
    audio[:8400] = np.random.default_rng(902).normal(0, 0.06, 8400)
    target = WordTarget(0, "move")
    result = apply_focus(audio, words, target)
    assert result.status == "level_fallback" and result.added == 0
    longer = apply_focus(audio, words, target, mode="length")
    assert longer.audio is audio and longer.status == "no_periodic_region"
    audio[:8400] = 0
    assert apply_focus(audio, words, target).audio is audio


@pytest.mark.parametrize("target", [
    WordTarget(-1, "move"), WordTarget(1, "moved"), WordTarget(2, "move"), WordTarget(True, "move"),
])
def test_bad_targets_fail_closed(target):
    audio, words = pair()
    result = apply_focus(audio, words, target)
    assert result.status == "wrong_target" and result.audio is audio
    assert apply_focus(audio, (), target).audio is audio


def test_corrupt_audio_and_overlapping_words_are_rejected():
    audio, words = pair()
    target = WordTarget(0, "move")
    with pytest.raises(ValueError, match="overlapping"):
        apply_focus(audio, (words[0], words[1].shifted(-1201)), target)
    audio[1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        apply_focus(audio, words, target)


VOCAB = {" ": 16, "m": 55, "u": 63, "v": 64, "ˈ": 156, "ː": 158, ".": 4, "ə": 83}
SYMBOLS = {v: k for k, v in VOCAB.items()}


def trace():
    phones = "mˈuːv mˈuːv."
    duration = [4, 2, 1, 4, 4, 2, 2, 2, 1, 4, 4, 2, 1, 4]
    return dict(
        tokens=[0, *(VOCAB[p] for p in phones), 0], durations=duration,
        frames=2 * sum(duration), trim_head=1800, trim_end=19800,
    )


def test_token_clock_uses_trimmed_padding_stress_and_the_real_sentence_pause():
    audio, _ = pair()
    words = kokoro_words("Move move.", audio, [trace()], SYMBOLS)
    assert words == (WordSpan("Move", 600, 8400, 2400, 7200), WordSpan("move", 9600, 17400, 11400, 16200))
    joined = np.concatenate((audio, np.zeros(PAUSE, np.float32), audio))
    timed = kokoro_words("Move move. Move move.", joined, [trace(), trace()], SYMBOLS)
    assert timed == words + tuple(w.shifted(len(audio) + PAUSE) for w in words)
    joined[len(audio) + 20] = 0.01
    assert not kokoro_words("Move move. Move move.", joined, [trace(), trace()], SYMBOLS)


@pytest.mark.parametrize("text", ["Move it now.", "Move 2.", "Move NASA.", "Move-to-move.", "Move. Move.", ""])
def test_untrusted_word_to_phoneme_alignment_is_not_guessed(text):
    audio, _ = pair()
    assert not kokoro_words(text, audio, [trace()], SYMBOLS)


def test_inconsistent_token_clocks_never_move_a_different_word():
    audio, _ = pair()
    for key, value in (("frames", 3), ("trim_end", 100), ("durations", [1]), ("tokens", [1])):
        assert not kokoro_words("Move move.", audio, [trace() | {key: value}], SYMBOLS)
    assert not kokoro_words("Move move.", audio, [trace()], {})


def test_single_pass_voice_preserves_style_and_cancels_an_in_flight_render():
    audio, _ = pair()
    started, release = Event(), Event()
    calls = []
    style = SimpleNamespace(speed=0.94)
    stages = SimpleNamespace(events=[])

    def reset(mode, callback):
        assert (mode, callback) == ("full", None)
        stages.events.clear()

    def render(text, style):
        calls.append((text, style))
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=1)
        stages.events.append(trace())
        return audio

    stages.reset = reset
    voice = FocusVoice(SimpleNamespace(synthesize=render, cancel=release.set), stages, VOCAB)
    target = WordTarget(1, "move")
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(voice.render, "Move move.", style, target=target)
        assert started.wait(timeout=1)
        voice.cancel()
        assert job.result(timeout=1).audio.size == 0
    assert voice.render("Move move.", style, target=target, is_current=lambda: False).audio.size == 0
    result = voice.render("Move move.", style, target=target)
    assert calls == [("Move move.", style)] * 2
    assert result.added > 0 and result.status == "accent"
    assert voice.synthesize("Move move.", style) is audio
    assert len(calls) == 3
