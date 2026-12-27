import numpy as np
import pytest

from scripts import v6_transition_features as features


def test_completed_ticks_are_isolated_across_boundaries():
    x = np.arange(36 * 42).reshape(36, 42).astype(np.float32)
    lengths = np.array([1, 5, 3])
    full = features.project_panel("raw", None, x, lengths)
    np.testing.assert_allclose(full, x.reshape(-1, 4, 42).mean(1))
    elapsed = features.project_panel("elapsed", None, x, lengths)
    assert elapsed.shape[0] == 9
    np.testing.assert_array_equal(elapsed[[1, 6]], np.tile(elapsed[0], (2, 1)))
    b = features.project_panel("elapsed", None, x[:12] * 0, [3])
    np.testing.assert_array_equal(elapsed[1:4], b)
    for bad in [[1, 2], [1, 0, 8], [-2, 11], [1.0, 5.0, 3.0]]:
        with pytest.raises(ValueError):
            features.project_panel("elapsed", None, x, bad)


def test_recurrent_state_resets_once_per_utterance_even_in_batches():
    import torch

    class Model:
        def encode_ticks(self, x):
            return x[:, ::4].cumsum(1)

    x = np.arange(36 * 42).reshape(36, 42).astype(np.float32)
    model = Model()
    h = features.project_panel("v5", model, x, [2, 3, 4], batch=2)
    np.testing.assert_allclose(h[5:], x[20::4].cumsum(0))
    np.testing.assert_allclose(
        h[:3], features.project_panel("v5", model, x[:12], [2, 1])
    )
    changed = x.copy()
    changed[12:] += 1000
    np.testing.assert_array_equal(
        h[:3], features.project_panel("v5", model, changed, [2, 3, 4])[:3]
    )
    assert h.dtype == np.float32
    assert torch.isfinite(torch.from_numpy(h)).all()


def test_development_blocks_are_bound_to_the_exact_split_and_inputs(tmp_path):
    p = tmp_path / "00000.npz"
    row = {
        "tag": "abc",
        "split": "train",
        "offset": 0,
        "n": [1, 2],
        "x": np.ones((12, 42)),
        "y": np.tile([0.08, 0.0, 0.0, 0.0], (3, 1)),
    }
    np.savez(p, **row)
    x, y, n = features.load_block(p, "abc", "train", 0, 2)
    assert len(x) == 12 and len(y) == 3 and list(n) == [1, 2]
    for key, value in [
        ("tag", "stale"),
        ("split", "validation"),
        ("offset", 24),
        ("n", [3]),
        ("n", [1, 3]),
        ("y", row["y"] * 1.2),
        ("x", row["x"] * np.nan),
    ]:
        np.savez(p, **{**row, key: value})
        with pytest.raises(ValueError):
            features.load_block(p, "abc", "train", 0, 2)


def test_prefix_and_local_predictions_match_unpadded_v5():
    import torch

    class Head:
        def forward_spans(self, h, mask):
            return ((h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)), None

    class Model:
        affect_head = Head()

    hidden = np.random.default_rng(11).normal(size=(20, 8)).astype(np.float32)
    for width in [None, 16]:
        p = features.reference_scores("v5", Model(), hidden, width)
        for t in [1, 9, 17, 20]:
            mean = hidden[max(0, t - (width or t)) : t].mean(0)
            expected = torch.softmax(torch.tensor(mean)[[4, 0, 3, 5]], 0).numpy()
            np.testing.assert_allclose(p[t - 1], expected, atol=1.0e-6)
