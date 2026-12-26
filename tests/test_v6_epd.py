from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def epd(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_epd

    return v6_epd


def test_hidden_manifest_cannot_supply_an_answer_or_duplicate(epd):
    sha = "a" * 64
    row = {"id": sha[:24], "sha256": sha, "path": "audio.wav"}
    ref = {"id": row["id"], "text": "we can talk"}
    assert epd.validate([row], [ref], 1) == [(row, ref["text"])]
    for invalid in (row | {"label": 1}, row | {"sha256": "b" * 64}):
        with pytest.raises(ValueError):
            epd.validate([invalid], [ref], 1)
    with pytest.raises(ValueError):
        epd.validate([row], [ref | {"target": "talk"}], 1)
    with pytest.raises(ValueError):
        epd.validate([row] * 2, [ref] * 2, 2)


def test_no_reference_imputation_and_raw_asr_fallback(epd):
    aligner = SimpleNamespace(align=lambda hidden, tokens, seconds: None)
    reference = [{"text": "turn"}, {"text": "right"}]
    raw = [{"text": w["text"], "start": i / 2, "end": (i + 1) / 2} for i, w in enumerate(reference)]
    assert epd.times(reference, aligner, None, 1.) == (reference, "missing")
    assert epd.times(raw, aligner, None, 1.) == (raw, "asr_fallback")
    assert epd.times(raw, None, None, 1.) == (raw, "raw")
    assert epd.times([], aligner, None, 1.) == ([], "missing")


def test_no_exposure_on_tied_codes_or_strict_threshold(epd):
    def label(codes):
        trace = [{"text": "word", "focus_id": i} for i in codes]
        return epd.package("clip", trace, "raw", 206)

    assert not label([255, 49])["gate"]
    assert label([255, 48])["gate"]
    assert not label([0, 255])["gate"]
    assert not label([255, 255])["gate"]
    assert label([5, 225])["peak"] == 1
    assert label([])["peak"] is None


def test_alignment_preserves_lexical_sequence_and_input_times(epd):
    aligner = SimpleNamespace(align=lambda hidden, tokens, seconds: [(.1, .6), (.7, .9)])
    inp = [{"text": "turn", "start": 0., "end": .5}, {"text": "right", "start": .5, "end": 1.}]
    out, name = epd.times(inp, aligner, np.zeros((12, 1)), 1.)
    assert name == "tick_ctc"
    assert inp[1]["start"] == .5
    assert out[1] == {"text": "right", "start": .7, "end": .9}
