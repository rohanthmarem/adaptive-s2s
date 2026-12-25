import numpy as np
import pytest

from adaptive_s2s import delivery_words as delivery
from adaptive_s2s.types import Transcript, Word


def stub_transcript(monkeypatch, words):
    transcript = Transcript(" ".join(w.text for w in words), words, model="base.en")
    monkeypatch.setattr(delivery.WhisperASR, "transcribe", lambda self, audio: transcript)
    return transcript


def test_ctc_repeated_letter_needs_an_intervening_blank():
    scores = np.eye(2)[[1, 0, 1]]
    path = delivery._ctc_path(scores, [1, 1])
    assert path.tolist() == [1, 2, 3]
    assert delivery._ctc_path(scores[:2], [1, 1]) is None


def test_refines_timing_without_changing_words(monkeypatch):
    transcript = stub_transcript(monkeypatch, [Word("I", 0, 0.4, 0.9), Word("a!", 0.4, 1, 0.8)])

    class Aligner:
        def run(self, outputs, inputs):
            assert inputs["input_values"].shape == (1, 16000)
            frames = np.zeros(49, dtype=int)
            frames[[10, 20, 32]] = [1, 2, 3]
            return [np.eye(4)[frames][None]]

    monkeypatch.setattr(delivery, "_aligner", lambda: (Aligner(), {"I": 1, "|": 2, "A": 3}))
    result = delivery.transcribe_words(np.linspace(-1, 1, 16000))
    first, second = result.words
    assert result.text == transcript.text
    assert [(w.text, w.prob) for w in result.words] == [("I", 0.9), ("a!", 0.8)]
    assert 0 < first.start < 0.21 < first.end < second.start < 0.65 < second.end < 1


def test_long_recording_aligns_short_windows_with_absolute_offsets(monkeypatch):
    stub_transcript(monkeypatch, [Word("I", 0.2, 0.8)])
    durations = []

    class Aligner:
        def run(self, outputs, inputs):
            n = inputs["input_values"].shape[1]
            durations.append(n / 16000)
            scores = np.zeros((1, (n - 400) // 320 + 1, 3))
            scores[0, 15, 1] = 1
            return [scores]

    monkeypatch.setattr(delivery, "_aligner", lambda: (Aligner(), {"I": 1, "|": 2}))
    audio = np.ones(42 * 16000)
    audio[12 * 16000 : 13 * 16000] = 0
    result = delivery.transcribe_words(audio)
    assert 12 < durations[0] < 13
    assert max(durations) <= 15
    assert sum(durations) == pytest.approx(42)
    assert len(result.words) == len(durations)
    assert result.text == " ".join("I" for _ in durations)
    for word, offset in zip(result.words, np.cumsum([0] + durations[:-1]), strict=True):
        assert word.start < offset + 0.31 < word.end
    assert all(a.end <= b.start for a, b in zip(result.words, result.words[1:]))


def test_long_note_retains_offsets_with_no_aligner(monkeypatch):
    stub_transcript(monkeypatch, [Word("5", 0.2, 0.8)])
    monkeypatch.setattr(delivery, "_aligner", lambda: (None, {}))
    audio = np.ones(19 * 16000)
    audio[10 * 16000 : 11 * 16000] = 0
    first, second = delivery.transcribe_words(audio).words
    assert first == Word("5", 0.2, 0.8)
    assert 10 < second.start < second.end < 12
    assert second.end - second.start == pytest.approx(0.6)


def test_unsupported_text_retains_recognizer_times(monkeypatch):
    transcript = stub_transcript(monkeypatch, [Word("$59", 0.3, 0.7)])
    monkeypatch.setattr(delivery, "_aligner", lambda: (None, {}))
    assert delivery.transcribe_words(np.ones(16000)).words == transcript.words


def test_unavailable_aligner_falls_back_with_warning(monkeypatch):
    transcript = stub_transcript(monkeypatch, [Word("I", 0.3, 0.7)])

    def offline():
        raise OSError("offline")

    monkeypatch.setattr(delivery, "_aligner", offline)
    with pytest.warns(RuntimeWarning, match="offline"):
        assert delivery.transcribe_words(np.ones(16000)) == transcript


def test_no_words_does_not_load_aligner(monkeypatch):
    monkeypatch.setattr(delivery, "_aligner", lambda: pytest.fail("Unexpected aligner load"))
    transcript = stub_transcript(monkeypatch, [])
    assert delivery.transcribe_words(np.zeros(16000)) == transcript
    assert delivery.transcribe_words(np.ones(16000)) == transcript


def test_aligner_artifact_requires_pinned_digest(monkeypatch, tmp_path):
    import huggingface_hub

    path = tmp_path / "model_quantized.onnx"
    path.write_bytes(b"corrupt")

    def download(repo, filename, *, revision):
        assert repo == "Xenova/wav2vec2-base-960h"
        assert filename == "onnx/model_quantized.onnx"
        assert revision == "a19f851b3d42865797e410752b4c570c871e4825"
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(ValueError, match="checksum"):
        delivery._artifact("onnx/model_quantized.onnx", "0" * 64)


def test_model_error_keeps_original_text_and_bounds_word_times(monkeypatch):
    stub_transcript(monkeypatch, [Word("I", -0.2, 2.0)])

    class BrokenSession:
        def run(self, outputs, inputs):
            raise RuntimeError("CTC runtime error")

    monkeypatch.setattr(delivery, "_aligner", lambda: (BrokenSession(), {"I": 1}))
    with pytest.warns(RuntimeWarning, match="CTC runtime error"):
        result = delivery.transcribe_words(np.ones(16000))
    assert result.text == "I"
    assert result.words == [Word("I", 0.0, 1.0)]


def test_speech_filter_omits_noise_but_preserves_spoken_timing():
    original = np.ones(4 * 16000, dtype=np.float32)
    original[:16000] = 9
    original[32000:48000] = 9
    seen = []

    def recognize(chunk):
        assert np.max(chunk) == 1
        seen.append(len(chunk))
        return {
            "text": " yes.",
            "segments": [{"words": [{"word": " yes.", "start": 0.05, "end": 1.3, "probability": 0.9}]}],
        }

    regions = [{"start": 16000, "end": 32000}, {"start": 48000, "end": 64000}]
    result = delivery.filtered_transcript(original, regions, recognize)
    assert result.text == "yes. yes."
    assert [w.start for w in result.words] == pytest.approx([1.05, 3.05])
    assert [w.end for w in result.words] == [2.0, 4.0]
    assert seen == [16000, 16000]
    assert delivery.filtered_transcript(original, [], recognize).words == []
    with pytest.raises(ValueError, match="speech intervals"):
        delivery.filtered_transcript(original, regions[::-1], recognize)


def test_filtered_audio_does_not_invent_words_or_regress_timestamps():
    original = np.zeros(16000, dtype=np.float32)
    regions = [{"start": 0, "end": 16000}]
    result = delivery.filtered_transcript(original, regions, lambda _: pytest.fail("No speech"))
    assert result.text == "" and not result.words

    def invalid(chunk):
        return {
            "text": " hi",
            "segments": [{"words": [{"word": " hi", "start": 0.7, "end": 0.6, "probability": 0.5}]}],
        }

    with pytest.raises(ValueError, match="word time"):
        delivery.filtered_transcript(original + 1, regions, invalid)


def test_ctc_refinement_preserves_words_and_absolute_times_across_boundaries(monkeypatch):
    monkeypatch.setattr(delivery, "_aligner", lambda: (None, {}))
    monkeypatch.setattr(delivery, "_windows", lambda audio: [(0, 16000), (16000, 32000)])
    transcript = Transcript(
        "two words", [Word("two", 0.1, 0.4, 0.7), Word("words", 1.5, 1.82, 0.9)], model="test"
    )

    def align(data, words, session, vocab):
        return [Word(words[0].text, 0.12, 0.32, words[0].prob)]

    monkeypatch.setattr(delivery, "_align_window", align)
    result = delivery.refine_times(np.ones(32000), transcript)
    assert result.text == transcript.text
    assert [w.text for w in result.words] == ["two", "words"]
    assert [w.start for w in result.words] == pytest.approx([0.12, 1.32])
    assert [w.prob for w in result.words] == [0.7, 0.9]
    assert transcript.words[1].start == 1.5
    monkeypatch.setattr(delivery, "_align_window", lambda data, words, session, vocab: words)
    assert delivery.refine_times(np.ones(32000), transcript) == transcript
