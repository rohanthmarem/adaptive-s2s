import pytest
import torch

from adaptive_s2s.attention_moments import FrameAttention, OnlineMoments, moments


def sample():
    rng = torch.Generator().manual_seed(902)
    x = torch.randn(3, 11, 12, generator=rng)
    return x, torch.randn(3, 11, 2, 2, generator=rng), torch.tensor([11, 1, 5])


def reference(x, scores):
    groups = x.double().reshape(len(x), 3, 2, -1).transpose(1, 2)
    values = []
    for q in (None, 0, 1):
        combined = []
        for g in (0, 1):
            z = groups[:, g]
            weights = (
                torch.ones(len(x), dtype=torch.float64) / len(x)
                if q is None
                else scores[:, g, q].double().softmax(0)
            )
            weights = weights[:, None, None]
            mean = (weights * z).sum(0)
            var = (weights * (z - mean).square()).sum(0)
            combined.append((mean, (var + 1e-5).sqrt()))
        values.append(
            torch.cat([torch.cat([a[j] for a in combined], -1).flatten() for j in (0, 1)])
        )
    return torch.stack(values).float()


def test_query_order_and_source_channels():
    x, scores, n = sample()
    got = moments(x, scores, n)
    assert got.shape == (3, 3, 24)
    for i, size in enumerate(n):
        torch.testing.assert_close(
            got[i], reference(x[i, :size], scores[i, :size]), atol=2e-6, rtol=1e-6
        )


def test_ignores_all_padding_and_has_no_padding_gradient():
    x, scores, lengths = sample()
    mask = torch.arange(x.size(1)) >= lengths[:, None]
    expected = moments(x, scores, lengths)
    x[mask] = float("nan")
    scores[mask] = float("inf")
    x.requires_grad_()
    scores.requires_grad_()
    got = moments(x, scores, lengths)
    torch.testing.assert_close(expected, got, atol=0, rtol=0)
    got.square().mean().backward()
    for grad in (x.grad, scores.grad):
        assert torch.isfinite(grad).all()
        assert grad[mask].count_nonzero() == 0
        assert grad[~mask].count_nonzero() > 0


def test_queries_move_in_opposite_directions_without_changing_the_uniform_reference():
    x = torch.arange(4).float().view(1, 4, 1).expand(1, -1, 12)
    scores = torch.zeros(1, 4, 2, 2)
    scores[0, -1, :, 0] = 1e4
    scores[0, 0, :, 1] = 1e4
    direct = moments(x, scores, torch.tensor([4]))
    reverse = moments(x, scores.flip(1), torch.tensor([4]))
    torch.testing.assert_close(direct[0, :, 0], torch.tensor([1.5, 3.0, 0.0]))
    torch.testing.assert_close(direct[:, [0, 2, 1]], reverse)


@pytest.mark.parametrize("mode", ["uniform", "random", "learned"])
def test_stream_and_batch_at_every_prefix_and_after_reset(mode):
    x, _, n = sample()
    torch.manual_seed(782)
    model = FrameAttention(12, mode).eval()
    model.set_statistics(torch.linspace(-1, 1, 24), torch.linspace(0.5, 2, 24))
    past = torch.full((1, 24), 0.5)
    with torch.inference_mode():
        for i, size in enumerate(n):
            stream = model.stream()
            for end in range(1, int(size) + 1):
                got = stream.push(x[i, end - 1], past)
                prefix = x[i : i + 1, :end]
                expected = model(prefix, torch.tensor([end]), past)
                torch.testing.assert_close(got, expected, atol=3e-6, rtol=1e-6)
                assert stream.count == end
                torch.testing.assert_close(
                    stream.summary(),
                    model.summarize(prefix, torch.tensor([end])),
                    atol=3e-6,
                    rtol=1e-6,
                )
            stream.reset()
            assert stream.count == 0
            with pytest.raises(ValueError):
                stream.summary()
            torch.testing.assert_close(
                stream.push(x[i, 0], past),
                model(x[i : i + 1, :1], torch.tensor([1]), past),
                atol=3e-6,
                rtol=1e-6,
            )


def test_numerically_stable_after_many_logit_max_changes():
    rng = torch.Generator().manual_seed(902)
    x = torch.randn(101, 12, generator=rng)
    scores = torch.randn(101, 2, 2, generator=rng) * 1e5
    s = OnlineMoments(12)
    retained = s.elements
    assert 0 < retained < 200
    for v, a in zip(x, scores, strict=True):
        s.update(v, a)
        assert s.elements == retained
    torch.testing.assert_close(s.read(), reference(x, scores), atol=1e-6, rtol=1e-6)


def test_constant_signal_and_zero_scores():
    x, scores, n = sample()
    x[:] = 16
    v = moments(x, scores, n)
    torch.testing.assert_close(v[:, :, :12], torch.full_like(v[:, :, :12], 16))
    torch.testing.assert_close(
        v[:, :, 12:], torch.full_like(v[:, :, 12:], 1e-5**0.5), atol=1e-6, rtol=1e-6
    )
    z = moments(sample()[0], torch.zeros_like(scores), n)
    torch.testing.assert_close(z[:, 0], z[:, 1])
    torch.testing.assert_close(z[:, 0], z[:, 2])


@pytest.mark.parametrize(
    "what", ["empty", "past", "width", "groups", "oversize", "float", "bad_frame", "bad_score"]
)
def test_rejects_bad_prefix_inputs(what):
    x, scores, n = sample()
    if what == "empty":
        n[1] = 0
    if what == "past":
        n[1] = -1
    if what == "width":
        x = x[:, :, :11]
    if what == "groups":
        scores = scores[:, :, :1]
    if what == "oversize":
        n[0] = 12
    if what == "float":
        n = n.float()
    if what == "bad_frame":
        x[0, 0, 0] = float("nan")
    if what == "bad_score":
        scores[1, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError):
        moments(x, scores, n)


@pytest.mark.parametrize("mode", ["uniform", "random", "learned"])
def test_gradient_and_intervention(mode):
    x, _, n = sample()
    torch.manual_seed(7)
    model = FrameAttention(12, mode)
    prior = torch.zeros(3, 24)
    z = model(x, n, prior)
    assert z.shape == (3, 8)
    z.square().mean().backward()
    for name, p in model.named_parameters():
        if name.startswith("scorer.") and mode != "learned":
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    model.eval()
    with torch.inference_mode():
        combined = model.summarize(x, n)
        assert torch.equal(combined[:, 0], combined[:, 1]) == (mode == "uniform")
        assert not torch.equal(model(x, n, prior), model(x, n, prior + 1))
        if mode != "uniform":
            assert not torch.equal(combined[:, 1], combined[:, 2])


def test_invalid_inputs_do_not_change_stream():
    x, scores, _ = sample()
    stream = OnlineMoments(12)
    stream.update(x[0, 0], scores[0, 0])
    before = stream.read()
    for frame, score in [(x[0, 0, :6], scores[0, 0]), (x[0, 0], scores[0, 0] + float("inf"))]:
        with pytest.raises(ValueError):
            stream.update(frame, score)
        assert stream.count == 1
        assert torch.equal(stream.read(), before)
    model = FrameAttention(12, "learned")
    with pytest.raises(ValueError):
        model.stream()
    with pytest.raises(ValueError):
        model.set_statistics(torch.zeros(24), torch.zeros(24))
    with pytest.raises(ValueError):
        FrameAttention(12, "shuffled")
    with pytest.raises(ValueError):
        FrameAttention(10, "learned")
