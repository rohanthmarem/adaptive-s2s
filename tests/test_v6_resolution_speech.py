
import numpy as np
import pytest

from scripts import v6_resolution_aesdd as ae


@pytest.mark.parametrize(
    "name,label,expect",
    [
        ("a01 (1).wav", 0, (1, 1, 0, "")),
        ("f11 (01).wav", 2, (1, 11, 2, "")),
        ("f20 (6).wav", 2, (6, 20, 2, "")),
        ("h04 (5)b.wav", 3, (5, 4, 3, "b")),
        ("d15 (3).wav", 1, (3, 15, 1, "")),
        ("s01 (5)a.wav", 4, (5, 1, 4, "a")),
    ],
)
def test_greek_speaker_script_and_take(name, label, expect):
    assert ae.decode(name, label) == expect


@pytest.mark.parametrize(
    "name",
    [
        "h00 (1).wav",
        "h09 (0).wav",
        "h12.mp3",
        "../h05 (2).wav",
        "h19 (5)c.wav",
        "h21 (1).wav",
        "h3 (1).wav",
        "h04 (7).wav",
        "a07 (2).wav",
    ],
)
def test_does_not_infer_roles(name):
    with pytest.raises(ValueError):
        ae.decode(name, 3)


def test_header_only_splits(tmp_path):
    ids = np.repeat(np.arange(1, 7), 10)
    for mode, n in (("speaker", 6), ("clip", 10)):
        cuts = list(ae.folds(ids, 7161, mode))
        assert len(cuts) == n
        assert sorted(np.concatenate([test for _, _, test in cuts])) == list(range(60))
        for i, (fit, val, test) in enumerate(cuts):
            assert sorted(np.concatenate([fit, val, test])) == list(range(60))
            np.testing.assert_array_equal(val, cuts[(i + 1) % n][2])
            if mode == "speaker":
                assert len(set(ids[fit])) == 4 and set(ids[val]).isdisjoint(ids[test])
                assert set(ids[fit]).isdisjoint(ids[test]) and set(ids[fit]).isdisjoint(ids[val])
    with pytest.raises(ValueError):
        list(ae.folds(ids, 71, "text"))


def test_ambiguous_or_duplicate_roles_never_silently_filtered():
    with pytest.raises(ValueError):
        ae.validate_rows([(1, 1, 0, ""), (1, 1, 0, "")], 2)
    with pytest.raises(ValueError):
        ae.validate_rows([(1, 1, 0, "")], 2)
    assert ae.validate_rows([(1, 1, 0, ""), (1, 1, 0, "b")], 2) is None


def test_multiple_occurrences_of_same_recording_are_reported():
    data = [np.array([t, t], dtype="f") for t in (0, 0.5, 0)]
    rows = [(1, 1, 0, ""), (2, 1, 0, ""), (1, 1, 0, "b")]
    keys = ae.identities(data, rows)
    assert keys[0] == keys[2] != keys[1]
    assert len(keys[0]) == 64
    with pytest.raises(ValueError):
        ae.identities(data, [*rows[:2], (2, 3, 0, "")])
