import numpy as np
import pytest

from scripts import v6_scope_cues as cues


def bundle():
    rows = [
        (tuple("abcde"), tuple("mnon")),
        (tuple("zzzzz"), tuple("aaaa")),
        (tuple("abcde"), tuple("bfef")),
        (tuple("abcde"), tuple("mnon")),
    ]
    values = np.arange(20, dtype=np.float32).reshape(4, 5) / 5
    return rows, values


def test_cyclic_control_ignores_hypotheses_and_stays_in_first_sentence():
    words, values = bundle()
    arms = cues.controls(words, values)
    assert set(arms) == {"muted", "shuffled", "reversed", "swap", "text"}
    assert np.array_equal(arms["shuffled"], values[[3, 1, 0, 2]])
    assert np.array_equal(arms["reversed"], values[:, ::-1])
    assert np.array_equal(arms["swap"], values[:, [0, 1, 2, 4, 3]])
    for k in ("muted", "text"):
        assert not arms[k].any()
    changed = [(s, tuple("zzjj")) for s, h in words]
    assert np.array_equal(cues.controls(changed, values)["shuffled"], arms["shuffled"])
    assert np.array_equal(values, bundle()[1])


def test_no_cues_when_word_alignment_is_invalid():
    _, values = bundle()
    valid = np.array([True, False, True, True])
    with pytest.raises(ValueError):
        cues.check(values, valid)
    values[1] = 0
    cues.check(values, valid)
    with pytest.raises(ValueError):
        cues.check(values, valid[:2])
    with pytest.raises(ValueError):
        cues.check(values[:, :4], valid)
    with pytest.raises(ValueError):
        cues.check(values + np.nan, valid)
    for v in (6.0001, -6.0001):
        values[0, 1] = v
        with pytest.raises(ValueError):
            cues.check(values, valid)


def test_asset_parity_requires_exact_matching_part_sizes_and_zero_fallback():
    words, values = bundle()
    for bad in (values[:2], values.astype(np.int32), values[:, :4], values + np.nan):
        with pytest.raises(ValueError):
            cues.controls(words, bad)
    with pytest.raises(ValueError):
        cues.controls(words + words, values)
    with pytest.raises(ValueError):
        cues.controls([(tuple("a"), tuple("abcde"))] * 4, values)
