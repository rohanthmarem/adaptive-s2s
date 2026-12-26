import numpy as np
import pytest


def test_focus_quantization_preserves_order_but_omits_unavailable_values():
    from adaptive_s2s.word_focus import quantize_focus

    values = np.linspace(0, 1, 10001)
    codes = quantize_focus(values)
    assert codes.dtype == np.uint8
    assert codes.min() == 1 and codes.max() == 255
    assert np.all(np.diff(codes.astype(int)) >= 0)
    assert np.max(np.abs((codes.astype(float) - 1) / 254 - values)) <= .5 / 254 + 1e-8
    for invalid in (1.01, np.nan, -1):
        with pytest.raises(ValueError):
            quantize_focus([invalid])


def test_focus_per_word_ignores_punctuation_short_phrases_and_unseen_audio(tmp_path):
    from adaptive_s2s.word_focus import WordFocus

    graph = tmp_path / "ticks.onnx"
    graph.write_bytes(b"123")
    weights = np.zeros(11 + 4 * 3)
    weights[11] = 4
    head = WordFocus(3, weights, 0., 2)
    head.save(tmp_path / "focus.npz", tmp_path)
    loaded = WordFocus.load(tmp_path / "focus.npz", tmp_path)
    h = np.zeros((18, 3), dtype=np.float32)
    h[8:12, 0] = 1
    trace = {"audio_ms": 1440, "delay_ms": 160, "words": [
        {"text": "wait", "start": 0., "end": .48},
        {"text": "Now!", "start": .48, "end": .80},
        {"text": ".", "start": .81, "end": .81},
        {"text": "please", "start": .88, "end": 1.24},
        {"text": "later", "start": 1.36, "end": 1.44},
    ]}
    loaded.attach(trace, h)
    ids = [item.get("focus_id", 0) for item in trace["words"]]
    assert ids[1] > ids[0] == ids[3] > 0
    assert ids[2] == ids[4] == 0
    assert trace["focus"]["available_ms"] == 1440
    graph.write_bytes(b"other")
    with pytest.raises(ValueError, match="encoder"):
        WordFocus.load(tmp_path / "focus.npz", tmp_path)


def test_changing_last_phrase_cannot_rewrite_previous_emphasis():
    from adaptive_s2s.word_focus import WordFocus

    rng = np.random.default_rng(5)
    head = WordFocus(3, rng.standard_normal(23), -1., 2)
    original = rng.standard_normal((85, 3)).astype(np.float32)
    changed = original.copy()
    changed[50:] *= 55

    def focus(hidden):
        trace = {"audio_ms": 6800, "delay_ms": 160, "words": [
            dict(text="go", start=i * .5 + offset, end=i * .5 + .4 + offset)
            for offset in (0., 4.) for i in range(4)
        ]}
        head.attach(trace, hidden)
        return [w["focus_id"] for w in trace["words"][:4]]

    assert focus(original) == focus(changed)
