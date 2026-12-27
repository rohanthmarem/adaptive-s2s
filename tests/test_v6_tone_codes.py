from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def tone(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_tone_codes

    return v6_tone_codes


def test_linear_projection_preserves_mean_score(tone):
    rng = np.random.default_rng(33)
    frames = rng.normal(size=(64, 24, 12)).astype(np.float32)
    target = np.tile(np.arange(4), 16)
    data = frames.mean(1)
    w, b = tone.classifier(data, target, 4)
    assert w.shape == (4, 12)
    np.testing.assert_allclose((frames @ w.T + b).mean(1), data @ w.T + b, atol=2e-6)


def test_quantizer_assignments_match_nearest_prototype(tone):
    rng = np.random.default_rng(71)
    w = rng.normal(size=(7, 19)).astype(np.float32)
    b = rng.normal(size=7).astype(np.float32)
    x = rng.normal(size=(384, 19)).astype(np.float32)
    z = x @ w.T + b
    scale = z.std(0)
    centers = (z / scale)[::3]
    result = tone.fold(w, b, scale, centers)
    scores = x @ result["weight"].numpy().T + result["bias"].numpy()
    nearest = np.square((z / scale)[:, None] - centers[None]).sum(-1).argmin(1)
    np.testing.assert_array_equal(scores.argmax(1), nearest)
    np.testing.assert_allclose(result["values"], centers * scale, atol=1e-6)


def test_prefix_histograms_only_include_emitted_ticks(tone):
    values = torch.tensor([[1, 2, 0, 1, 3], [0, 1, 2, 3, 1]])
    counts = torch.tensor([4, 5])
    frequencies = tone.histogram(values, counts, 4, 2)
    np.testing.assert_allclose(frequencies, [[0.5, 0.5, 0, 0], [0, 1/3, 1/3, 1/3]])
    with pytest.raises(ValueError):
        tone.histogram(values, counts - 2, 4, 2)


def test_never_fit_task_directions_on_evaluation_speakers(tone):
    x = np.eye(16, dtype=np.float32)
    rows = [{"corpus": "cremad", "label_idx": i % 6, "split": "test"} for i in range(16)]
    with pytest.raises(ValueError, match="train"):
        tone.directions(rows, x)


def test_small_batches_preserve_train_rows_and_exact_sample_with_ragged_lengths(
    tone, monkeypatch
):
    monkeypatch.setitem(tone.SPEC, "ticks_per_domain", 47)

    def reference(x, rng):
        return x[rng.choice(len(x), 47, replace=False)].float().numpy()

    hidden = torch.randn(
        (204, 81, 13), generator=torch.Generator().manual_seed(24)
    ).half()
    lengths = torch.arange(204) % 73 + 5
    indices = np.random.default_rng(4).permutation(204)[::2]
    expected = tone.reduce(hidden[indices].float(), lengths[indices])["hidden"]
    actual = tone.actor_means(hidden, lengths, indices)
    np.testing.assert_array_equal(actual, expected)
    valid = torch.arange(tone.DELAY, hidden.size(1))[None] < lengths[indices, None]
    sampled = reference(hidden[indices, tone.DELAY :][valid], np.random.default_rng(81))
    actual = tone.sample_actors(hidden, lengths, indices, np.random.default_rng(81))
    np.testing.assert_array_equal(actual, sampled)
    ami = hidden[:, 2:-2]
    np.testing.assert_array_equal(
        reference(ami.flatten(0, 1), np.random.default_rng(183)),
        tone.sample_ticks(ami, np.random.default_rng(183)),
    )


def test_project_each_domain_before_merging_without_reordering_ticks(tone):
    rng = np.random.default_rng(818)
    weight = rng.normal(size=(14, 384)).astype(np.float32)
    bias = rng.normal(size=14).astype(np.float32)
    domains = [rng.normal(size=(64, 384)).astype(np.float32) for _ in range(3)]
    expected = np.concatenate(domains) @ weight.T + bias
    np.testing.assert_allclose(tone.project_samples(weight, bias, iter(domains)), expected, atol=1e-5, rtol=1e-5)
