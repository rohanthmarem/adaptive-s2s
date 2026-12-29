import pytest
import torch

from inkling_duplex import speech_centroids as c


def slots(n=5, width=3):
    x = torch.zeros(n, width, 324)
    x[:, :, :320] = torch.arange(width)[None, :, None] + torch.arange(n)[:, None, None] * 10
    x[:, :, -2:] = x[:, :, :2] + 100
    x[:, :, -3] = 0.32
    x[:, :, -4] = x[:, :, -3].cumsum(1)
    return x


def training():
    return c.fit(slots(), torch.arange(5), torch.arange(5))


def test_equal_area_for_short_tail_and_padding():
    x = slots(1)
    x[:, 1, -3] = 0.08
    x[:, 1, -4] = 0.4
    x[:, 2] = 0
    y = c.normalize(x)
    assert y.shape == (1, 8, 324)
    torch.testing.assert_close(y[0, :, 0], torch.tensor([0, 0, 0, 0, 0, 0, 0.6, 1.0]))
    torch.testing.assert_close(y[0, :, -1], 100 + y[0, :, 0])
    torch.testing.assert_close(y[0, :, -4], torch.arange(1, 9) * 0.32)
    torch.testing.assert_close(y[0, :, -3], torch.full((8,), 0.32))


@pytest.mark.parametrize("width", [1, 2, 4, 7, 8, 12, 21])
def test_integral_is_per_recording(width):
    x = slots(3, width)
    x[2, -1, -3] = 0.16
    x[:, :, -4] = x[:, :, -3].cumsum(1)
    y = c.normalize(x)
    torch.testing.assert_close(
        y[:, :, 1].mean(1), (x[:, :, 1] * x[:, :, -3]).sum(1) / x[:, :, -3].sum(1)
    )
    torch.testing.assert_close(y[1:], c.normalize(x[1:]), atol=0, rtol=0)
    if width == 8:
        torch.testing.assert_close(y[:2], x[:2])


def test_each_speaker_has_one_vote_in_each_tone():
    x = slots(7, 1)
    y = c.fit(x, torch.tensor([0, 0, 0, 1, 2, 3, 4]), torch.tensor([3, 3, 4, 3, 3, 4, 4]))
    torch.testing.assert_close(y[0, :, 58], torch.full((8,), 12.5))
    torch.testing.assert_close(y[:, 0, -1], torch.tensor([112.5, 130, 140, 150, 160]))
    ix = torch.tensor([3, 4, 6, 1, 2, 0, 5])
    z = c.fit(
        x[ix], torch.tensor([0, 0, 0, 1, 2, 3, 4])[ix], torch.tensor([3, 3, 4, 3, 3, 4, 4])[ix]
    )
    torch.testing.assert_close(y, z, atol=0, rtol=0)


@pytest.mark.parametrize(
    "change", ["short", "negative", "repeat", "unknown", "float", "missing_actor", "ndim"]
)
def test_bad_training_labels(change):
    t = torch.arange(5)
    s = torch.arange(5)
    if change == "negative":
        s[0] = -1
    if change == "repeat":
        t[-1] = 1
    if change == "unknown":
        t[-1] = 5
    if change == "float":
        s = s.float()
    if change == "short":
        t = t[:-1]
    if change == "missing_actor":
        s = s[1:]
    if change == "ndim":
        t = t[None]
    with pytest.raises(ValueError):
        c.fit(slots(), t, s)


@pytest.mark.parametrize(
    "change", ["shape", "clock", "noncontiguous", "zero", "inf", "nan", "dtype", "blank"]
)
def test_reject_unknown_timing(change):
    x = slots()
    if change == "shape":
        x = x[:, :, :323]
    if change == "clock":
        x[0, 1, -4] += 0.03
    if change == "noncontiguous":
        x[0, 1] = 0
    if change == "zero":
        x[0] = 0
    if change == "inf":
        x[1, 1, 5] = torch.inf
    if change == "nan":
        x[0, 0, -2] = torch.nan
    if change == "dtype":
        x = x.half()
    if change == "blank":
        x = x[:0]
    with pytest.raises(ValueError):
        c.normalize(x)


def test_decisions_and_probabilities_are_different():
    table = training()
    q = torch.tensor([[0.0, 0.45, 0.45, 0.1, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]])
    saved = table.clone()
    assert torch.equal(c.render(table, q), table[[1, 2]])
    z = c.render(table, q, soft=True)
    torch.testing.assert_close(z[0], table[1] * 0.45 + table[2] * 0.45 + table[3] * 0.1)
    assert torch.equal(z[:, :, -4:-2], table[:2, :, -4:-2])
    assert torch.equal(saved, table)


@pytest.mark.parametrize(
    "change",
    ["too_few", "clock", "duration", "width", "nan", "dtype", "probability", "number", "rank"],
)
def test_refuse_corrupt_tables_and_probabilities(change):
    table = training()
    q = torch.eye(5)
    if change == "too_few":
        table = table[:4]
    if change == "clock":
        table[2, 0, -4] = 0
    if change == "duration":
        table[:, :, -4:-2] *= 0.5
    if change == "width":
        table = table[:, :, :323]
    if change == "nan":
        table[3, 2, 1] = torch.nan
    if change == "dtype":
        table = table.double()
    if change == "probability":
        q[1, 1] = 0.99
    if change == "number":
        q[0, 0] = torch.inf
    if change == "rank":
        q = q[0]
    with pytest.raises(ValueError):
        c.render(table, q)


def test_ablation_preserves_clocks_and_isolates_energy():
    x = training()
    y = c.ablate(x, "energy_only")
    assert torch.equal(x[:, :, -4:], y[:, :, -4:])
    torch.testing.assert_close(y[:, :, :320], x[:, :, :320].mean(0).expand(5, -1, -1))
    flat = c.ablate(x, "flattened")
    torch.testing.assert_close(flat[:, :, 0], x[:, :, 0].mean(1, keepdim=True).expand(-1, 8))
    torch.testing.assert_close(flat[:, :, -1], x[:, :, -1].mean(1, keepdim=True).expand(-1, 8))
    rev = c.ablate(x, "time_reversed")
    for result in [flat, rev]:
        assert torch.equal(result[:, :, -4:-2], x[:, :, -4:-2])
    assert torch.equal(rev[:, :, :320], x.flip(1)[:, :, :320])
    assert torch.equal(rev[:, :, -2:], x.flip(1)[:, :, -2:])
    with pytest.raises(ValueError):
        c.ablate(x, "relabel")


def test_query_clock_and_energy_only():
    q = torch.eye(5)
    x = training()
    y = slots(5, 4)
    y[2, 2:] = 0
    y[0, 1:] = 0
    prior = y.clone()
    out = c.clocked(x, q, y)
    assert torch.equal(y, prior)
    assert torch.equal(y[:, :, -4:], out[:, :, -4:])
    assert not out[2, 2:].any()
    assert not out[0, 1:].any()
    torch.testing.assert_close(out[0, 0, :320], x[0, :, :320].mean(0))
    torch.testing.assert_close(out[2, :2, :320], x[2, :, :320].reshape(2, 4, 320).mean(1))
    y[:, :, :320] += 12 * (y[:, :, -3:-2] > 0)
    assert torch.equal(c.clocked(x, q, y), out)
    with pytest.raises(ValueError):
        c.clocked(x, q, y[:-1])
