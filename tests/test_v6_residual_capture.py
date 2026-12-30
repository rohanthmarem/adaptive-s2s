import numpy as np
import pytest
import torch

from scripts import v6_residual_capture as c


def test_rotation_keeps_first_coordinates_and_handles_lone_speaker():
    speakers = np.array(["D", "P", "D", "A", "P", "D"])
    donor, single = c.rotation(speakers)
    assert single == 1
    np.testing.assert_array_equal(donor, [5, 4, 0, 3, 1, 2])
    initial = np.arange(24, dtype=np.float32).reshape(6, 4)
    delta = np.zeros_like(initial)
    delta[:, 2:] = np.arange(1, 7)[:, None]
    inputs = c.intervene(initial, initial + delta, donor)
    np.testing.assert_array_equal(inputs["zero"], initial)
    np.testing.assert_array_equal(inputs["rotate"], initial + delta[donor])
    np.testing.assert_array_equal(inputs["rotate"][:, :2], initial[:, :2])


@pytest.mark.parametrize(
    "bad",
    [np.zeros(6, dtype=int), np.arange(5), np.arange(6, dtype=float), np.arange(1, 7)],
)
def test_bad_donors_fail_before_inference(bad):
    x = np.zeros((6, 3), np.float32)
    with pytest.raises(ValueError):
        c.intervene(x, x, bad)


def test_ablations_preserve_prior_queries_after_turn_zero():
    seen = []

    class Head:
        def __call__(self, x, h):
            seen.append((x.clone(), h.clone()))
            return (x + 2 * h,)

    history = np.array(
        [[[-1, -1], [0, -1], [0, 1]], [[-1, -1], [0, -1], [1, -1]]], np.int32
    )
    previous = np.arange(24, dtype=np.float32).reshape(3, 8)
    query = previous + 1
    expected = np.stack([c.fit.ref.features.reference(previous, h) for h in history])
    z = c.interrupted(Head(), query, previous, history, 2.0)
    np.testing.assert_array_equal(z, 2 * (query + 2 * expected))
    for j, (current, h) in enumerate(seen):
        torch.testing.assert_close(current, torch.from_numpy(query))
        np.testing.assert_array_equal(h, expected[j])


def test_diagnostic_packet_reproduces_every_axis(tmp_path):
    z = np.zeros((3, 8, 5, 8), np.float32)
    path = tmp_path / "packet.npz"
    m = {"kind": "zero"}
    first = c.save_check(path, m, z, True)
    assert first["shape"] == [3, 8, 5, 8]
    assert first == c.save_check(path, m, z, False)
    z[1, 2, 4, 7] = 1
    with pytest.raises(ValueError):
        c.save_check(path, m, z, False)
    with pytest.raises(ValueError):
        c.save_check(path, m, z[0], False)


def test_anchor_fit_is_newer_than_reference_but_speech_order_is_identical():
    old = {"fit": "historical", "trajectory": {"corpus": "row1"}, "reader": "old"}
    gated = old | {"fit": "gated", "baseline": "old-checksum"}
    c.lineage(old, old, gated, "gated", "old-checksum")
    for record in (
        gated | {"trajectory": {"corpus": "row2"}},
        gated | {"fit": "historical"},
        gated | {"baseline": "changed"},
    ):
        with pytest.raises(ValueError):
            c.lineage(old, old, record, "gated", "old-checksum")
    with pytest.raises(ValueError):
        c.lineage(old, old | {"fit": "other"}, gated, "gated", "old-checksum")
