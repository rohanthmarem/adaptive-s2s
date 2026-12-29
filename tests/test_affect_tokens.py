import pytest
import torch

from inkling_duplex.affect_tokens import AFFECTS, AffectTokens
from inkling_duplex.delivery_tokens import DeliveryTokens


def prompt():
    return torch.tensor([[9, 248070] + [248076] * 8 + [248071, 19]])


def test_rows_act_directly_on_only_the_eight_native_positions():
    assert AFFECTS == ("neutral", "happy", "sad", "angry", "fearful")
    table = AffectTokens(19, 0.015)
    code = torch.tensor([4, 1, 4, 0])
    ids = prompt().repeat(4, 1)
    x = torch.randn(*ids.shape, 19, dtype=torch.float16)
    saved = x.clone()
    y = table.inject(ids, x, code)
    assert table.trainable == 5 * 8 * 19
    mask = ids != 248076
    assert torch.equal(y[mask], x[mask]) and torch.equal(x, saved)
    assert y.dtype == x.dtype
    assert torch.equal(y[:, 2:10], table(code).half())
    assert torch.equal(y[0, 2:10], y[2, 2:10]) and not torch.equal(y[0, 2:10], y[1, 2:10])
    assert torch.count_nonzero(table.inject(ids, x, code, zero=True)[~mask]) == 0
    z = table(code)
    assert torch.allclose(z.square().mean(-1).sqrt(), torch.full((4, 8), 0.015))
    (y.float() * x.float()).sum().backward()
    assert table.codes.grad.abs().sum((1, 2)).gt(0).tolist() == [True, True, False, False, True]


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([-1]),
        torch.tensor([5]),
        torch.tensor([1.0]),
        torch.tensor([True]),
        torch.tensor([[1]]),
        torch.tensor([], dtype=torch.long),
    ],
)
def test_invalid_choices_cannot_select_a_token_even_when_zeroed(value):
    with pytest.raises(ValueError):
        AffectTokens(19, 0.01)(value, zero=True)


def test_synthetic_delivery_labels_cannot_alias_this_experiment():
    table = AffectTokens(19, 0.015)
    previous = DeliveryTokens(19, 0.015)
    with pytest.raises(ValueError):
        AffectTokens.restore(previous.export())
    with pytest.raises(ValueError):
        DeliveryTokens.restore(table.export())
    restored = AffectTokens.restore(table.export())
    assert not restored.training
    assert torch.equal(restored(torch.arange(5)), table(torch.arange(5)))
    assert restored.codes.data_ptr() != table.codes.data_ptr()
    for bad in (0.0, float("inf"), float("nan")):
        data = table.export()
        data["codes"][1, 6].fill_(bad)
        with pytest.raises(ValueError):
            AffectTokens.restore(data)


@pytest.mark.parametrize("replace", [1, 2, 6, 9, 10])
def test_marker_failure_before_decoder(replace):
    ids = prompt()
    ids[0, replace] = 43
    with pytest.raises(ValueError):
        AffectTokens(7, 0.015).inject(ids, torch.randn(1, 12, 7), torch.tensor([2]))


def test_discontinuous_audio_cannot_satisfy_slot_count():
    ids = prompt()
    ids[0, 0], ids[0, 5] = 248076, 31
    with pytest.raises(ValueError):
        AffectTokens(7, 0.015).inject(ids, torch.randn(1, 12, 7), torch.tensor([2]))


@pytest.mark.parametrize(
    "width,scale", [(False, 1), (-2, 0.01), (3, 0.0), (4, float("nan")), (4, float("inf"))]
)
def test_invalid_table_dimensions(width, scale):
    with pytest.raises(ValueError):
        AffectTokens(width, scale)
