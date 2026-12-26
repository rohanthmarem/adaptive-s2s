import numpy as np
import pytest


def test_bounded_alignment_recovers_repeated_letters_and_real_silence():
    from adaptive_s2s.tick_alignment import SYMBOLS, intervals

    sequence = "_____w__i_l_l__|________i_t________"
    y = np.eye(len(SYMBOLS))[list(map(SYMBOLS.index, sequence))]
    boundaries = intervals(y, ["will", "it"], len(sequence) / 50)
    assert len(boundaries) == 2
    assert 0 < boundaries[0][0] < boundaries[0][1] < boundaries[1][0] < boundaries[1][1] < .7
    assert boundaries[1][0] > .4
    assert intervals(y, ["will", "19"], .7) is None
    assert intervals(y[:4], ["will"], .7) is None
    assert intervals(y, [], .7) is None


def test_alignment_refuses_bad_duration_or_scores_and_limits_trellis():
    from adaptive_s2s.tick_alignment import SYMBOLS, intervals

    scores = np.ones((32, len(SYMBOLS)))
    assert intervals(scores, ["t" * 10000], .64) is None
    assert intervals(scores, ["the"], 17.) is None
    assert intervals(scores, ["the"], .1) is None
    scores[0, 1] = np.nan
    with pytest.raises(ValueError):
        intervals(scores, ["test"], .64)


def test_emissions_use_only_this_turn_and_round_trip(tmp_path):
    from adaptive_s2s.tick_alignment import SYMBOLS, TickAlignment, context

    h = np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]], np.float32)
    grid = context(len(h))
    assert h[grid].reshape(4, -1).tolist() == [
        [1., 2., 3., 4., 5., 6.], [3., 4., 5., 6., 7., 8.],
        [5., 6., 7., 8., 7., 8.], [7., 8., 7., 8., 7., 8.],
    ]
    rng = np.random.default_rng(3)
    n = len(SYMBOLS) * 4
    layer = TickAlignment(rng.normal(size=(6, 8)) / 3, np.zeros(8),
                          rng.normal(size=(8, n)) / 4, np.zeros(n), 1.)
    assert layer.emissions(h).shape == (16, len(SYMBOLS))
    out = tmp_path / "timing.npz"
    layer.save(out, "locked")
    restored = TickAlignment.load(out, "locked")
    np.testing.assert_allclose(layer.emissions(h), restored.emissions(h), atol=.006)
    with pytest.raises(ValueError, match="encoder"):
        TickAlignment.load(out, "wrong")
    with pytest.raises(ValueError):
        restored.emissions(np.ones((4, 3)))
