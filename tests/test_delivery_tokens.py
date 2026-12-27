import copy

import pytest
import torch

from inkling_duplex.delivery_tokens import DeliveryTokens
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_PAD_ID as MARKER


def table():
    torch.manual_seed(312)
    return DeliveryTokens(12, 0.06)


def test_every_slot_replaces_just_the_marker_and_uses_weighted_codes():
    module = table()
    ids = torch.tensor([[3, *([MARKER] * 8), 6, 3], [1, *([MARKER] * 8), 2, 4]])
    base = torch.randn(*ids.shape, 12, dtype=torch.float16)
    p = torch.tensor([[0.0, 1, 0, 0, 0], [0.0, 0.8, 0, 0.2, 0]])
    code = module(torch.eye(5))
    y = module.inject(ids, base, p)
    expected = torch.stack([code[1], code[1] * 0.8 + code[3] * 0.2])
    assert module.trainable == 480
    torch.testing.assert_close(code.square().mean(-1).sqrt(), torch.full((5, 8), 0.06))
    assert y.dtype == base.dtype
    torch.testing.assert_close(y[:, 1:9], expected.half())
    assert torch.equal(y[ids != MARKER], base[ids != MARKER])
    assert torch.equal(module(p, zero=True), torch.zeros_like(expected))
    assert not torch.equal(expected[0], expected[1])
    assert not torch.equal(code[:, 0], code[:, 1])
    with pytest.raises(ValueError):
        module.inject(ids[:, :8], base[:, :8], p)


def test_soft_table_trainable_gradients_and_round_trip():
    t = table()
    controls = torch.tensor([[0.01, 0.01, 0.03, 0.04, 0.91], [0.12, 0.38, 0.5, 0, 0]])
    saved = t.export()
    copy_t = DeliveryTokens.restore(saved)
    assert torch.equal(t(controls), copy_t(controls))
    opt = torch.optim.AdamW(t.parameters(), lr=0.1)
    before = t(controls).detach().clone()
    t(controls)[:, :, 0].sum().backward()
    assert torch.isfinite(t.codes.grad).all()
    assert (t.codes.grad.norm(dim=-1) > 0).all()
    opt.step()
    assert not torch.equal(before, t(controls))
    assert torch.equal(before, DeliveryTokens.restore(saved)(controls))
    for field, bad in [
        ("width", 14),
        ("rms", float("nan")),
        ("names", ("other",)),
        ("codes", torch.full_like(t.codes, float("inf"))),
    ]:
        modified = copy.deepcopy(saved)
        modified[field] = bad
        with pytest.raises(ValueError):
            DeliveryTokens.restore(modified)


@pytest.mark.parametrize(
    "probabilities",
    [
        torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
        torch.tensor([[0, 0, 1, 0, 0]]),
        torch.ones(2, 5),
        torch.empty(0, 5),
        torch.tensor([[float("nan"), 0.0, 0.0, 0.0, 1.0]]),
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
        torch.tensor([[1.0, 0.1, -0.1, 0.0, 0.0]]),
    ],
)
def test_requires_posterior_inside_simplex(probabilities):
    for empty in (True, False):
        with pytest.raises(ValueError):
            table()(probabilities, zero=empty)


def test_stable_shapes_and_output_across_batch_sizes():
    p = torch.softmax(torch.randn(6, 5), -1)
    t = table()
    torch.testing.assert_close(t(p), torch.cat([t(x[None]) for x in p]))
    assert t.cfg.pad == MARKER and t.cfg.embedding == 12
    assert torch.all(t(p).abs() <= 0.06 * (12**0.5))
    for rms in [float("nan"), float("inf"), -1, 0]:
        with pytest.raises(ValueError):
            DeliveryTokens(12, rms)
