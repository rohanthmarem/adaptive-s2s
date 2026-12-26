from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_alignment_transfer

    return v6_alignment_transfer


def test_realignment_is_local_to_scoring_and_preserves_raw_asr(mod):
    raw = [{"text": "Go", "start": 0., "end": .6, "focus_id": 7},
           {"text": "now.", "start": .6, "end": .8}]
    head = SimpleNamespace(align=lambda hidden, words, duration: [(.1, .3), (.35, .75)])
    words, moved = mod.refine(raw, head, np.zeros((10, 3)), .8)
    assert moved and words[0] == {"text": "Go", "start": .1, "end": .3}
    assert words[1]["text"] == "now." and raw[0]["focus_id"] == 7
    head.align = lambda *_: None
    plain, moved = mod.refine(raw, head, np.zeros((10, 3)), .8)
    assert not moved and plain[0] == {"text": "Go", "start": 0., "end": .6}
    assert raw[0]["end"] == .6


def test_same_clip_alignment_with_missing_words_counts_failures(mod):
    original = [{"id": 1, "words": [{"text": "Hi."}]}, {"id": 2, "words": []}]
    mod.verify(original, original)
    with pytest.raises(ValueError):
        mod.verify(original, original[:1])
    with pytest.raises(ValueError):
        mod.verify(original, [{"id": 1, "words": [{"text": "he."}]}, original[1]])


def test_paired_stress_interval_resamples_transcripts(mod):
    groups = ["one", "one", "two", "two"]
    assert mod.clustered(groups, [1, 1, 0, 0], [0, 0, 1, 1])["ci95"] == [-1., 1.]
    assert mod.clustered(groups, [1, 0, 1, 0], [0, 0, 0, 0])["ci95"] == [.5, .5]
