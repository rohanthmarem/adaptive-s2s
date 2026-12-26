from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def source(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_alignment_data

    return v6_alignment_data


def test_selection_requires_known_speakers_and_no_cross_split_identity(source):
    train = {"split": "train", "speakers": {"A": "E01"}, "team": "red", "meeting": "red-a"}
    test = {"split": "validation", "speakers": {"B": "B02"}, "team": "blue", "meeting": "blue-a"}
    source.verify([train, test])
    for field in ("speakers", "team", "meeting"):
        with pytest.raises(ValueError):
            source.verify([train, {**test, field: train[field]}])
    with pytest.raises(ValueError):
        source.verify([{**test, "split": "hold"}])


def test_readout_preserves_frames_and_repeated_letters(source):
    letters = "bell|boy"
    targets = [source.ALPHABET.index(c) for c in letters]
    expected = [0, *targets[:3], 0, *targets[3:], 0]
    table = np.eye(len(source.ALPHABET))[expected]
    result = source.forced(np.asarray(table), ["bell", "boy"])
    assert result.tolist() == expected
    with pytest.raises(ValueError):
        source.forced(table[:len(letters)], ["bell", "boy"])


def test_clips_require_real_aligned_words(source):
    tokens = [["So", 10., 10.4], ["we", 10.4, 10.6], ["can", 10.8, 11.3], ["go", 11.3, 12.]]
    marked = {"start": 10., "end": 12., "clean": True, "words": tokens}
    result = source.select_turn(marked, 20.)
    assert result["words"] == ["so", "we", "can", "go"]
    assert result["reference"][0] == pytest.approx([.24, .64])
    for bad in [{"clean": False}, {"words": tokens[::-1]}, {"words": tokens[:-1]},
                {"words": [*tokens[:3], ["24", 11.4, 12.]]}]:
        assert source.select_turn({**marked, **bad}, 20.) is None
