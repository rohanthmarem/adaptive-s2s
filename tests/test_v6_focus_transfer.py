from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_focus_byte_probe_preserves_missing_words_and_uses_matching_intervals():
    from v6_focus_transfer import coded, differences

    fold = frozenset(["speaker"])
    margins = {fold: {"margin": .2}}
    queries = [("one", "two", word, fold, True) for word in ("ok", "now")]
    scores = {
        (fold, "asr", "one"): {"ok": .8},
        (fold, "asr", "two"): {"ok": .55, "now": 1.},
    }
    quantized = coded(scores)
    assert quantized[fold, "asr", "one"].keys() == {"ok"}
    assert abs(quantized[fold, "asr", "one"]["ok"] - .8) <= .5 / 254
    assert differences(queries, "asr", margins, scores, quantized) == 0


def test_asr_only_probe_keeps_zero_word_utterances():
    from v6_focus_transfer import form_bank

    samples = {"c1": (["ok", "sure"], {"shape": np.ones((2, 5))}),
               "c2": ([], {"shape": np.empty((0, 5))})}
    text, spans, features = form_bank(samples)
    assert text["c2"] == []
    assert features["shape"][spans["c2"]].shape == (0, 5)
    samples["c2"] = (["oops"], {"shape": np.empty((0, 5))})
    with pytest.raises(ValueError):
        form_bank(samples)


def test_cached_views_bind_words_feature_shapes_and_transcriptions(tmp_path):
    from v6_focus_transfer import form_bank, read_views, write_views

    audio = form_bank({"file": (["first", "last"], {"v5": np.eye(2)}), "b": ([], {"v5": np.empty((0, 2))})})
    path = tmp_path / "captured.npz"
    write_views(path, {"whisper": audio, "realigned": audio}, {"sha": "a"})
    with pytest.raises(ValueError, match="inputs"):
        read_views(path, {"sha": "b"})
    restored = read_views(path, {"sha": "a"})
    for key in ("whisper", "realigned"):
        tokens, spans, data = restored[key]
        assert tokens == audio[0] and spans == audio[1]
        np.testing.assert_array_equal(data["v5"], np.eye(2))
    with pytest.raises(ValueError):
        write_views(path, {"whisper": (audio[0], audio[1], {"v5": np.ones((1, 2))})}, {"sha": "a"})
