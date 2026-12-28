import hashlib
import io

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_scope_source as source


def test_only_the_normalized_words_reach_the_detector():
    item = {
        "S1": "Alex only mailed SUE cards.",
        "S2": "Alex DIDN’T mail Jo cards.",
        "focus": "unused",
        "A": "wrong",
    }
    mask = source.unmarked(item)
    assert mask == (
        ("alex", "only", "mailed", "sue", "cards"),
        ("alex", "didn't", "mail", "jo", "cards"),
    )
    assert mask == source.unmarked(
        {"S1": "alex only mailed Sue CARDS", "S2": "Alex didn't MAIL jo cards!", "focus": 77}
    )
    with pytest.raises(ValueError):
        source.unmarked({"S1": "one two three", "S2": "end"})


def test_cohort_preserves_exact_duplicates_and_checks_full_denominator():
    a = ("alice", "only", "taught", "kai", "history")
    b = ("alex", "only", "showed", "iris", "puppets")
    c = ("alex", "also", "showed", "iris", "socks")
    rows = [(a, c), (a, c), (b, c)]
    spec = {"n": 3, "distinct_first": 2, "distinct_both": 2, "repeated_both": 1}
    assert source.structure(rows, spec) == 1
    for bad in (rows[:-1], [(a, c)] * 3, [(a, c), (b, c), (c, c)]):
        with pytest.raises(ValueError):
            source.structure(bad, spec)


def test_exact_payload_verified_before_using_cached_bytes(tmp_path):
    raw = b"abc xyz"
    asset = {"size": len(raw), "sha": hashlib.sha1(b"blob 7\0" + raw).hexdigest()}
    path = tmp_path / "sample.wav"
    path.write_bytes(raw)
    assert source.payload(tmp_path, "sample.wav", asset, False) == raw
    path.write_bytes(b"xxc xyz")
    with pytest.raises(ValueError):
        source.payload(tmp_path, "sample.wav", asset, False)
    with pytest.raises(ValueError):
        source.payload(tmp_path, "../attack", asset, False)
    with pytest.raises(ValueError):
        source.payload(tmp_path, "missing.wav", asset, False)


def test_stereo_waves_are_finite_mono_and_resampled_to_the_registered_grid():
    buf = io.BytesIO()
    a = np.sin(np.arange(44100) * 0.04) * 0.3
    sf.write(buf, np.stack((a, a), axis=1), 44100, format="WAV")
    x = source.samples(buf.getvalue())
    assert x.shape == (16000,)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()
    with pytest.raises(ValueError):
        source.samples(b"junk")


def test_second_sentence_is_removed_before_realigning_the_premise():
    key = ("a", "b", "c", "d", "e"), ("f", "g", "h", "i", "j")
    wave = np.linspace(-0.4, 0.4, 32000, dtype=np.float32)
    observed = []

    def align(x, words):
        observed.append((x.copy(), words))
        if len(words) == 10:
            return [(3 * i, 3 * i + 2) for i in range(4)] + [
                (12, 20),
                (21, 30),
                (31, 40),
                (41, 50),
                (51, 60),
                (61, 70),
            ]
        return [(4 * i, 4 * i + 4) for i in range(5)]

    prefix, times = source.premise(wave, key, align)
    np.testing.assert_array_equal(prefix, wave[: 20 * 320])
    np.testing.assert_array_equal(observed[1][0], prefix)
    assert observed[1][1] == key[0]
    assert len(times) == 5 and times[-1] == (16, 20)
    other = wave.copy()
    other[20 * 320 :] *= -1
    again, second = source.premise(other, key, align)
    np.testing.assert_array_equal(prefix, again)
    assert second == times


def test_unusable_alignment_yields_a_masked_row_without_using_the_full_recording():
    key = ("a", "b", "c", "d", "e"), ("f", "g", "h", "i", "j")

    def impossible(wave, words):
        raise ValueError("Infeasible CTC alignment")

    x, times = source.premise(np.ones(32000, "f4"), key, impossible)
    assert times is None and not x.any() and len(x) == 1280

    def bug(wave, words):
        raise RuntimeError("missing model")

    with pytest.raises(RuntimeError):
        source.premise(np.ones(32000, "f4"), key, bug)


def test_immutable_git_index_and_asset_limits(tmp_path):
    data = {
        "sha": "1" * 40,
        "truncated": False,
        "tree": [{"path": "data/stimuli/f1.json", "sha": "2" * 40, "type": "blob", "size": 999}],
    }
    refs = source.index(data, "1" * 40)
    assert set(refs) == {"data/stimuli/f1.json"}
    for bad in (
        dict(data, truncated=True),
        dict(data, sha="3" * 40),
        dict(data, tree=data["tree"] * 2),
    ):
        with pytest.raises(ValueError):
            source.index(bad, "1" * 40)
