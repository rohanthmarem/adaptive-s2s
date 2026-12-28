import numpy as np
import pytest
import torch

from adaptive_s2s import listener_reference as lr


def test_only_finished_turns_in_same_session_can_change_reference():
    current = np.array([[1, 2], [3, -1], [-5, -4], [5, 3]], np.float32)
    indices = np.array([[-1, -1], [0, -1], [0, 1], [1, 2]])
    hist = lr.reference(current, indices)
    np.testing.assert_allclose(hist[0], 0)
    np.testing.assert_allclose(hist[1], current[0] / 3)
    np.testing.assert_allclose(hist[2], current[:2].mean(0) / 2)
    np.testing.assert_allclose(hist[3], current[1:3].mean(0) / 2)
    mutated = current.copy()
    mutated[-2:] = 100
    np.testing.assert_array_equal(lr.reference(mutated, indices)[:3], hist[:3])
    session = lr.Session(width=2, limit=2)
    for x, expected in zip(current, hist, strict=True):
        np.testing.assert_allclose(session.vector(), expected)
        session.push(x)
    session.reset()
    np.testing.assert_array_equal(session.vector(), np.zeros(2))


def test_memory_does_not_alias_caller_or_observation():
    session = lr.Session(width=2, limit=8)
    a = np.array([3, 6], np.float32)
    session.push(a)
    a[:] = np.nan
    session.vector()[:] = np.inf
    np.testing.assert_allclose(session.vector(), [1, 2])
    with pytest.raises(ValueError):
        session.push(a)
    with pytest.raises(ValueError):
        session.push(np.zeros(3))
    np.testing.assert_allclose(session.vector(), [1, 2])


@pytest.mark.parametrize("corrupt", [[1, -1], [-2, -1], [4, -1], [0, -2], [-1, 0], [0.5, -1]])
def test_bad_reference_fails_closed(corrupt):
    with pytest.raises(ValueError):
        lr.reference(np.ones((2, 6), np.float32), np.array([[-1, -1], corrupt]))


def test_moments_obey_clip_boundaries():
    frames = np.array([[1, 2], [3, 4], [8, 2]], np.float16)
    lengths = np.array([2, 1])
    np.testing.assert_allclose(lr.pool(frames, lengths), [[2, 3, 1, 1], [8, 2, 0, 0]])
    with pytest.raises(ValueError):
        lr.pool(frames, np.array([1, 1]))
    with pytest.raises(ValueError):
        lr.pool(frames, np.array([3, 0]))


def test_temperature_is_applied_before_pooling_observable_classes():
    y = torch.log(torch.tensor([[1.0, 1, 1, 1, 2, 1, 3, 1]] * 3))
    logp = lr.visible(y, torch.tensor([6, 7, 8]), 2.0)
    torch.testing.assert_close(logp.exp().sum(1), torch.ones(3))
    torch.testing.assert_close(logp[0].exp(), torch.tensor([1, 1, 1, 1, 4, 1, 0, 0]) / 9)
    torch.testing.assert_close(logp[1].exp(), torch.tensor([1, 1, 1, 1, 13, 1, 0, 1]) / 19)
    torch.testing.assert_close(logp[2].exp(), torch.tensor([1, 1, 1, 1, 4, 1, 9, 1]) / 19)
    with pytest.raises(ValueError):
        lr.visible(y, torch.tensor([7, 8, 9]), 2.0)


def test_nonzero_history_weight_only_changes_reference_network():
    x = torch.randn(9, 12)
    for valid in (False, True):
        torch.manual_seed(33)
        m = lr.ReferenceHead(12, 22, 0, valid).eval()
        raw = m(x, torch.zeros_like(x))
        changed = m(x, torch.ones_like(x))
        assert (not torch.equal(raw, changed)) == valid
        assert raw.shape == (9, 8)
        if not valid:
            baseline = raw
        else:
            torch.testing.assert_close(raw, baseline, rtol=0, atol=0)
