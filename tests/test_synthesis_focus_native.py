import sys
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inkling_duplex.synthesis_focus import WordTarget
from inkling_duplex.synthesis_focus_native import (
    NativeShape, NativeVoice, controls, phone_words, word_clock,
)


@pytest.mark.parametrize(("text", "ipa", "split"), [
    ("Wait for the taxi.", "wˈeɪt fɚðə tˈæksi.", "fɚ"),
    ("Read from the album.", "ɹˈiːd fɹʌmðɪ ˈælbəm.", "fɹʌm"),
    ("Hop in the wagon.", "hˈɑːp ɪnðə wˈæɡən.", "ɪn"),
    ("Go with the crowd.", "ɡˈoʊ wɪððə kɹˈaʊd.", "wɪð"),
    ("Turn on the heater.", "tˈɜːn ɔnðə hˈiːɾɚ.", "ɔn"),
    ("End of the chapter.", "ˈɛnd ʌvðə tʃˈæptɚ.", "ʌv"),
    ("Stand at a window.", "stˈænd æɾə wˈɪndoʊ.", "æɾ"),
    ("Look for an exit.", "lˈʊk fɚɹən ˈɛɡzɪt.", "fɚɹ"),
])
def test_joined_espeak_groups_preserve_every_phone_and_offset(text, ipa, split):
    words = phone_words(text, ipa)
    assert len(words) == 4
    assert ipa[words[1].start:words[1].end] == split
    assert words[1].end == words[2].start
    assert words[3].end == len(ipa) - 1
    assert words[3].text == text.split()[-1][:-1]
    assert "".join(ipa[w.start:w.end] for w in words) == ipa.replace(" ", "").rstrip(".")


def test_primary_stress_drives_only_its_nucleus_and_accounts_for_padding():
    ipa = "ˈəʊpən ɹˌiːˈoʊpən ɹˈiːd."
    words = phone_words("Open reopen read.", ipa)
    second = words[1]
    assert ipa[second.vowel_start:second.vowel_end] == "oʊ"
    feed = controls(len(ipa), second, NativeShape(3.0, 2.5, 2))
    frames = feed["focus_frames"]
    assert frames.shape == (len(ipa) + 2,) and frames.dtype == np.int64
    assert np.sum(frames) == 2
    assert np.sum(frames[second.vowel_start + 1:second.vowel_end + 1]) == 2
    assert feed["focus_edges"].tolist() == [second.start, second.vowel_start, second.vowel_end, second.end]
    assert not controls(len(ipa), None, NativeShape(3, 2, 1))["focus_frames"].any()
    duration = np.full(len(ipa) + 2, 2, np.int64) + frames
    output = word_clock(words, duration, 240, int(duration.sum()) * 600 - 500, 10)
    assert output[0].start == 970
    assert output[1].end == (second.end + 1) * 1200 - 240 + 1200 + 10
    assert output[2].start == (words[2].start + 1) * 1200 - 240 + 1200 + 10


@pytest.mark.parametrize(("text", "phones"), [
    ("near the river", "nɪɹðə ɹˈɪvɚ"), ("Hold for the bell.", "hˈoʊld fˈɪðə bˈɛl."),
    ("Meet at 8", "miːt æt eɪt"), ("Use USB", "juːz juːɛsbiː"), ("same same", "sˈeɪm"),
    ("Old-fashioned.", "ˈoʊld fˈæʃənd."), ("Win", "wˈɪn əɡˈɛn"),
])
def test_unknown_or_ambiguous_expansions_fail_closed(text, phones):
    assert phone_words(text, phones) == ()


@pytest.mark.parametrize("values", [(-1, 2, 0), (3, 9, 1), (3, 2, 9), (np.nan, 0, 0), (3, 2, 1.5)])
def test_out_of_range_requests_are_rejected(values):
    with pytest.raises(ValueError):
        NativeShape(*values)


class SimulatedSession:
    def __init__(self):
        self.calls = []
        self.entered = Event()
        self.release = Event()
        self.release.set()

    def run(self, names, feed):
        assert names is None
        self.calls.append(feed)
        self.entered.set()
        assert self.release.wait(3)
        frames = np.full(feed["tokens"].size, 2, dtype=np.int64) + feed["focus_frames"]
        wave = np.sin(2 * np.pi * 160 * np.arange(frames.sum() * 600) / 24000).astype(np.float32)
        return 0.16 * wave, frames


def simulator():
    session = SimulatedSession()
    ipa = "pˈæs ðə pˈæs."
    tokens = SimpleNamespace(tokenize=lambda x: list(range(1, len(x) + 1)))
    engine = SimpleNamespace(
        sess=session, tokenizer=tokens,
        _prepare=lambda *args: (np.zeros((8, 1, 256), np.float32), ipa, [(ipa, 0.0)]),
        _style_for=lambda style, size: style[0],
    )
    tts = SimpleNamespace(_load=lambda: engine)

    def speak(text, style):
        wave, rate = tts._model.create(text, speed=style.speed, voice="test", lang="en-us")
        assert rate == 24000
        return wave

    voice = SimpleNamespace(tts=tts, synthesize=speak, cancel=lambda: session.release.set())
    return NativeVoice(voice), session


def test_repeated_word_single_neural_pass_and_negative_controls():
    voice, session = simulator()
    style = SimpleNamespace(speed=0.94)
    req = WordTarget(2, "pass")
    text = "Pass the pass."
    base = voice.render(text, style)
    focused = voice.render(text, style, target=req, shape=NativeShape(3, 2, 2))
    assert len(session.calls) == 2 and focused.status == "native"
    assert len(focused.audio) - len(base.audio) == 1200
    assert focused.words[0] == base.words[0] and focused.words[2].start == base.words[2].start
    assert session.calls[-1]["speed"][0] == pytest.approx(0.94)
    assert np.array_equal(session.calls[0]["tokens"], session.calls[1]["tokens"])
    assert np.array_equal(session.calls[0]["style"], session.calls[1]["style"])
    wrong = voice.render(text, style, target=WordTarget(1, "pass"))
    assert wrong.status == "wrong_target" and np.array_equal(wrong.audio, base.audio)
    level = voice.render(text, style, target=req, mode="level")
    assert level.status == "level" and len(level.audio) == len(base.audio)
    assert np.array_equal(level.audio[:level.words[2].start], base.audio[:level.words[2].start])
    assert not np.array_equal(level.audio, base.audio)
    neutral = voice.render(text, style, target=req, mode="sham")
    assert np.array_equal(neutral.audio, base.audio)
    assert all(not entry["focus_frames"].any() for entry in session.calls[2:])


def test_cancelled_render_cannot_publish_or_poison_the_next_request():
    voice, session = simulator()
    style = SimpleNamespace(speed=1.0)
    session.release.clear()
    returned = []
    thread = Thread(target=lambda: returned.append(voice.render("Pass the pass.", style, target=WordTarget(0, "Pass"))))
    thread.start()
    assert session.entered.wait(2)
    voice.cancel()
    thread.join(2)
    assert returned[0].status == "cancelled" and not returned[0].audio.size
    assert voice.render("Pass the pass.", style).status == "neutral"
    assert voice.render("Pass the pass.", style, is_current=lambda: False).status == "cancelled"
    assert len(session.calls) == 2


def test_actual_frontend_preserves_the_baseline_inputs_trim_speed_and_cross_sentence_pause(tmp_path):
    from kokoro_onnx import Kokoro
    from inkling_duplex.speech import KokoroOnnxVoice

    session = SimulatedSession()
    path = tmp_path / "model.onnx"
    path.touch()
    voices = tmp_path / "voices.bin"
    with voices.open("wb") as stream:
        np.savez(stream, stub=np.arange(510 * 256, dtype=np.float32).reshape(510, 1, 256))
    session._model_path = str(path)
    session.get_modelmeta = lambda: SimpleNamespace(custom_metadata_map={})
    session.get_inputs = lambda: [
        SimpleNamespace(name=k, type="tensor(int64)" if k == "tokens" else "tensor(float)")
        for k in ("tokens", "style", "speed")
    ]
    session.get_outputs = lambda: [SimpleNamespace(name=k) for k in ("audio", "focus_steps")]
    engine = Kokoro.from_session(session, str(voices))
    voice = KokoroOnnxVoice(voice="stub", model_path=path, voices_path=voices, cpu_threads=1)
    voice.tts._model = engine
    style = SimpleNamespace(speed=1.05)
    phrase = "Rock the boat. Raise the sail."
    fake = session.run

    def neutral(names, feed):
        wave, steps = fake(names, feed | dict(focus_frames=np.zeros(feed["tokens"].size, np.int64)))
        return [wave]

    session.run = neutral
    original = voice.synthesize(phrase, style=style)
    session.run = fake
    adapter = NativeVoice(voice)
    baseline = adapter.render(phrase, style=style)
    assert baseline.calls == 2 and np.array_equal(baseline.audio, original)
    for original_call, new_call in zip(session.calls[:2], session.calls[2:4], strict=True):
        for key in ("tokens", "style", "speed"):
            assert np.array_equal(original_call[key], new_call[key])
        assert original_call["speed"][0] != pytest.approx(style.speed)
    altered = adapter.render(phrase, style=style, target=WordTarget(5, "sail"), shape=NativeShape(3, 2, 1))
    assert altered.status == "native" and len(altered.words) == 6 and altered.calls == 2
    assert not session.calls[-2]["focus_frames"].any() and session.calls[-1]["focus_frames"].sum() == 1
    assert altered.words[:5] == baseline.words[:5]
    assert altered.words[5].end - baseline.words[5].end == 600
