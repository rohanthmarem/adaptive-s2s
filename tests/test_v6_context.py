import numpy as np
import pytest

from scripts import v6_context as context


def test_independent_state_resets_never_change_waveform_length():
    pcm = np.arange(23, dtype=np.float32)

    def feature(block, state):
        last = float(state or 0)
        summed = np.cumsum(block) + last
        return summed[:, None], None, summed[-1]

    full, independent = context.views(pcm, 10, feature)
    np.testing.assert_array_equal(full[:, 0], pcm.cumsum())
    np.testing.assert_array_equal(independent[10:20, 0], pcm[10:20].cumsum())
    np.testing.assert_array_equal(independent[-3:, 0], pcm[-3:].cumsum())
    with pytest.raises(ValueError):
        context.views(pcm, 0, feature)


def test_factorial_effect_holds_other_interventions_fixed_and_clusters():
    y = np.zeros((4, 8))
    y[:, 4:] = 1
    keys = ["a", "a", "b", "c"]
    group = ["cremad", "cremad", "cremad", "ravdess"]
    a = context.estimate(y, group, keys)
    assert a["reset_acoustics"]["mean"] == 1
    assert a["reset_encoder"]["ci95"] == [0.0, 0.0]
    assert a["average_local_probabilities"]["mean"] == 0
    y[0, :] = 0
    assert context.estimate(y, group, keys)["reset_acoustics"]["mean"] == 0.875
    with pytest.raises(ValueError):
        context.estimate(y[:3], group, keys)


def test_replay_must_match_both_archived_paths():
    p = np.array([[[0.3, 0.7], [0.1, 0.9]]] * 8)
    ref = p[[0, 7]].copy()
    assert context.compare(p, ref) == 0
    p[-1, 1, 0] = 0.2
    with pytest.raises(ValueError):
        context.compare(p, ref)


def test_clip_weighting_does_not_use_padded_ticks():
    assert context.sizes(17, 8).tolist() == [8, 8, 1]
    assert context.sizes(16, 8).tolist() == [8, 8]
    with pytest.raises(ValueError):
        context.sizes(0, 8)
