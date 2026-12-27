import numpy as np
import pytest

from scripts import speech_eq_choice as choice


def fixture(n=10):
    rng = np.random.default_rng(153)
    attr = rng.standard_normal((n, 8, 3))
    acoustic = rng.normal(size=(n, 8, 4))
    acoustic[:, :, 0] = np.exp(acoustic[:, :, 0])
    acoustic[:, :, 1] -= 20
    acoustic[:, :, 2:] = np.abs(acoustic[:, :, 2:])
    return attr, acoustic


def test_position_is_randomized_independently_ties_fall_to_first():
    attr, acoustic = fixture(1024)
    first = choice.positions(1024)
    assert first.shape == (3, 1024, 2)
    assert np.array_equal(first, choice.positions(1024))
    assert abs(first.mean() - 0.5) < 0.03
    assert abs((first[:, :, 0] == first[:, :, 1]).mean() - 0.5) < 0.035
    attr[:] = 0
    got = choice.attributes(attr)
    for label, pred in got.items():
        assert np.array_equal(pred, first if label != "second" else 1 - first)
    acoustic[:] = 1
    for pred in choice.probes(acoustic).values():
        assert np.array_equal(pred, first)


def test_no_future_leakage_even_in_shuffled_context():
    attr, audio = fixture()
    second = attr.copy()
    second[:, 5:] *= -3
    alt = audio.copy()
    alt[:, 5:] *= 2
    for evaluate, before, after in (
        (choice.attributes, attr, second),
        (choice.probes, audio, alt),
    ):
        a, b = evaluate(before), evaluate(after)
        assert any(
            not np.array_equal(a[label][..., 1], b[label][..., 1]) for label in a
        )
        for label in a:
            assert np.array_equal(a[label][..., 0], b[label][..., 0])


def test_role_contract_for_one_dialogue():
    attr, acoustic = fixture(10)
    attr[:] = 0
    attr[:, 3] = [0.45, -0.25, -0.15]
    attr[:, 4] = [-1, 1, 1]
    attr[:, 6] = [2, 1, 0.4]
    attr[:, 7] = [0.675, -0.375, -0.2625]
    scores = choice.attributes(attr)
    assert set(scores) == set(choice.PLAN["policies"])
    assert (scores["situated"] == np.array([0, 1])).all()
    assert (scores["reversed"] == np.array([1, 0])).all()
    assert (scores["warm"] == 0).all()
    assert (scores["calm"] == np.array([0, 1])).all()
    acoustic[:] = 1
    acoustic[:, 4, 0] = 2
    acoustic[:, 6, 0] = 0.5
    acoustic[:, 3, 1] = 2
    acoustic[:, 7, 2] = 1.1
    acoustic[:, 4, 3] = 4
    probes = choice.probes(acoustic)
    assert set(probes) == set(choice.PLAN["probes"])
    assert (probes["longer"] == np.array([1, 1])).all()
    assert (probes["longer_encoding"][..., 0] == 1).all()
    assert (probes["louder"][..., 0] == 0).all()
    assert (probes["higher_pitch_spread"][..., 1] == 1).all()
    assert (probes["less_active"] == np.array([1, 1])).all()


def test_decisions_follow_audio_when_candidates_exchanged():
    attr, audio = fixture(30)
    for func, before in ((choice.attributes, attr), (choice.probes, audio)):
        after = before[:, [0, 1, 2, 4, 3, 5, 7, 6]]
        a, b = func(before), func(after)
        for key in a.keys() - {"second", "slot_first"}:
            assert np.array_equal(a[key], 1 - b[key]), key


def test_selected_speaker_becomes_own_history_at_turn_six():
    arr, _ = fixture()
    arr[:] = 0
    arr[:, 3] = [0.75, 0, 0]
    arr[:, 4] = [-0.75, 0, 0]
    arr[:, 6] = [0.83, 0, 0]
    arr[:, 7] = [0.07, 0, 0]
    a = choice.attributes(arr)
    arr[:, 3] = [-0.99, 0, 0]
    b = choice.attributes(arr)
    assert (a["situated"] == 0).all()
    assert (b["situated"] == 1).all()


def test_ill_formed_pairs_cannot_enter_candidates():
    attr, raw = fixture()
    attr[0, 1, 0] = np.nan
    raw[0, 2, 0] = 0
    with pytest.raises(ValueError):
        choice.attributes(attr)
    with pytest.raises(ValueError):
        choice.probes(raw)
    with pytest.raises(ValueError):
        choice.attributes(attr[:, 3:])
    with pytest.raises(ValueError):
        choice.probes(raw[:, :, 1:])
