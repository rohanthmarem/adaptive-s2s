import io
import wave

import numpy as np
import pytest

from scripts import v6_persian as fa


def test_prior_inventory_is_the_reference_without_the_two_duplicates():
    cfg = fa.protocol()
    assert cfg["prior"]["usable"] == 2998
    assert cfg["encoding"]["labels"] == {
        "anger": 0,
        "fear": 2,
        "happiness": 3,
        "neutral": 4,
        "sadness": 5,
        "surprise": 7,
    }
    assert sum(cfg["source"]["expected"].values()) == 3000
    assert cfg["source"]["matching_transcript_ids"] == 2838
    assert not cfg["encoding"]["remote"]


def row(key="F01A01", emotion="anger", label="0", split="test"):
    return {
        "utterance_id": key,
        "file_name": "data/" + key + ".wav",
        "speaker_id": key[:3],
        "gender": key[0],
        "emotion": emotion,
        "label": label,
        "split": split,
    }


def test_file_identity_is_independent_of_metadata_numbers():
    x = fa.roster_row(row("F10W03", "surprise", "5"))
    assert x.id == "F10W03" and x.speaker == "F10" and x.label == 7
    assert x.split == "test"
    assert fa.roster_row(row("M04F12", "fear", "1")).label == 2
    assert fa.roster_row(row("M21N106", "neutral", "3")).label == 4


@pytest.mark.parametrize(
    "change",
    [
        {"speaker_id": "M01"},
        {"gender": "M"},
        {"label": "1"},
        {"emotion": "unverified"},
        {"split": "dev"},
        {"utterance_id": "F01F01"},
        {"file_name": "other/F01A01.wav"},
        {"file_name": "data/F01N01.wav"},
        {"name": "other"},
    ],
)
def test_no_silent_transcript_or_label_substitutions(change):
    with pytest.raises(ValueError):
        fa.roster_row(row() | change)


def test_all_published_classes_include_fear_even_when_rare():
    info = [row(), row("F01A02"), row("M01N01", "neutral", "3", "train")]
    inventory = fa.roster(info)
    assert list(inventory) == ["F01A01", "F01A02", "M01N01"]
    for bad in ([], info + [row()], info + [row("F01A03", split="train")]):
        with pytest.raises(ValueError):
            fa.roster(bad)


@pytest.mark.parametrize("sr", [22050, 44100])
def test_normalize_and_compare_exact_legacy_frames(sr):
    rng = np.random.default_rng(1283)
    x = rng.integers(-12000, 12000, size=sr // 3, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setframerate(sr)
        f.setnchannels(1)
        f.setsampwidth(2)
        f.writeframes(x.tobytes())
    blob = buf.getvalue()
    y, rate = fa.signal(blob)
    assert len(y) == 1280 * 4 and y.dtype == np.float32 and rate == sr
    expected = fa.original.features("female", blob)
    fa.require_frames([y], {"frames": expected, "ticks": np.array([4])})
    for f, t in [
        (expected + 0.0001, [4]),
        (expected, [3]),
        (expected.astype("d"), [4]),
        (expected, [4, 0]),
    ]:
        with pytest.raises(ValueError):
            fa.require_frames([y], {"frames": f, "ticks": np.array(t)})


@pytest.mark.parametrize(
    "rate,width,channels,samples",
    [(16000, 2, 1, 3000), (44100, 1, 1, 10000), (44100, 2, 2, 13000), (22050, 2, 1, 10)],
)
def test_input_format(rate, width, channels, samples):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as f:
        f.setframerate(rate)
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.writeframes(bytes(width * channels * samples))
    with pytest.raises(ValueError):
        fa.signal(stream.getvalue())


def test_variable_counts_stay_matched_without_leaking_future_or_identity():
    ids = np.repeat(np.arange(5), [1, 3, 8, 12, 15])
    n = len(ids)
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    p = fa.timeline(ids)
    assert set(p) == {"actors", "self", "foreign", "rounds"}
    assert p["self"].shape == p["foreign"].shape == (8, n, 8)
    np.testing.assert_array_equal(p["actors"], ids)
    assert (p["rounds"] == 0).sum() == 40
    assert np.array_equal(p["self"] < 0, p["foreign"] < 0)
    assert np.array_equal(p["rounds"], fa.timeline(ids)["rounds"])
    assert len({x.tobytes() for x in p["rounds"]}) == 8
    for d, clock in enumerate(p["rounds"]):
        for a in range(5):
            assert sorted(clock[ids == a].tolist()) == list(range((ids == a).sum()))
        for i, r in enumerate(clock):
            own, foreign = (p[name][d, i, : min(8, r)] for name in ["self", "foreign"])
            assert (own >= 0).all() and (foreign >= 0).all()
            assert (ids[own] == ids[i]).all() and (ids[foreign] != ids[i]).all()
            assert len(set(ids[foreign])) <= 1 and len(set(foreign)) == len(own)
            np.testing.assert_array_equal(clock[own], np.arange(max(0, r - 8), r))
            assert (clock[foreign] < r).all()
            assert (p["self"][d, i, min(8, r) :] == -1).all()


@pytest.mark.parametrize(
    "ids",
    [
        np.zeros(8, int),
        np.array([], int),
        np.zeros(10, float),
        np.array([0, 2] * 10),
        np.arange(24),
        np.array([[1, 2]]),
    ],
)
def test_donors_must_supply_all_history_lengths(ids):
    with pytest.raises(ValueError):
        fa.timeline(ids)
