import copy
import json
from pathlib import Path

import pytest
import torch

from inkling_duplex import action_seed as seeds

PLAN = json.loads(Path("experiments/encoder_v6/action_seed_plan.json").read_bytes())
INIT = PLAN["initialization"]


def encode(unit):
    return [sum(unit.encode()) % 350 + 1, len(unit)] if unit != "." else [11]


def archive():
    return seeds.tokens(INIT["units"], encode, INIT["random_seed"], 500)


def weights():
    return torch.randn(512, 17, generator=torch.Generator().manual_seed(38))


def test_seed_bank_keeps_original_vocabulary_and_shape():
    x = archive()
    assert x.dtype == torch.long and x.shape == (2, 5, 3, 8, 2)
    assert torch.equal(x, archive())
    assert torch.equal(x[0] < 0, x[1] < 0)
    assert set(x[0].flatten().tolist()) & set(x[1].flatten().tolist()) == {-1}
    assert x[0, 0, 0, 0].tolist() == encode(" Respond")
    assert x[0, 1, 1, 7].tolist() == [11, -1]
    assert torch.equal(x[0], seeds.tokens(INIT["units"], encode, 42, 500)[0])
    assert not torch.equal(x[1], seeds.tokens(INIT["units"], encode, 42, 500)[1])


@pytest.mark.parametrize("bad", [0, -2, False, 12.5, "240000"])
def test_bad_vocabulary_size(bad):
    with pytest.raises(ValueError):
        seeds.tokens(INIT["units"], encode, 4, bad)


@pytest.mark.parametrize("bad", [[], [-1], [500], [1.2], [True], [2] * 18])
def test_bad_token(bad):
    with pytest.raises(ValueError):
        seeds.tokens(INIT["units"], lambda _: bad, 4, 500)


@pytest.mark.parametrize("bad", ["count", "row", "slot", "duplicate", "words", "end", "space"])
def test_bad_paraphrase_bank(bad):
    units = copy.deepcopy(INIT["units"])
    if bad == "count":
        units.pop()
    if bad == "row":
        units[-1].pop()
    if bad == "slot":
        units[-1][0].pop()
    if bad == "duplicate":
        units[-1][0] = units[0][0]
    if bad == "words":
        units[0][1][0] = "two words"
    if bad == "end":
        units[0][1][-1] = "?"
    if bad == "space":
        units[0][1][1] = " again"
    with pytest.raises(ValueError):
        seeds.tokens(units, encode, 1, 500)


def test_means_each_unit_then_each_variant_before_normalization():
    x = archive()
    x[0, 0, 0, 1, 1] = -1
    x[1, 0, 0, 1, 1] = -1
    w = weights().requires_grad_()
    start = torch.get_rng_state()
    a = seeds.table(w, x, "action", INIT["rotate"], 9)
    assert torch.equal(start, torch.get_rng_state())
    assert a.trainable == 5 * 8 * 17
    assert torch.equal(seeds.table(w, x, "exchange", INIT["rotate"], 9).codes, a.codes)
    assert torch.equal(
        seeds.table(w, x, "rotated", INIT["rotate"], 9).codes, a.codes[INIT["rotate"]]
    )
    assert not torch.equal(seeds.table(w, x, "vocabulary", INIT["rotate"], 9).codes, a.codes)
    assert not torch.equal(seeds.table(w, x, "gaussian", INIT["rotate"], 9).codes, a.codes)
    slot = x[0, 0, :, 1]
    expected = torch.stack([w[ids[ids >= 0]].mean(0) for ids in slot]).mean(0)
    torch.testing.assert_close(a.codes[0, 1], expected / expected.square().mean().sqrt())
    assert a.rms == pytest.approx(w.square().mean().sqrt().item())
    torch.testing.assert_close(a.codes.square().mean(-1), torch.ones(5, 8))
    a(torch.arange(5)).sum().backward()
    assert w.grad is None
    assert a.codes.grad is not None
    assert torch.isfinite(a.codes.grad).all()


@pytest.mark.parametrize("arm", ["action", "rotated", "vocabulary", "gaussian", "exchange"])
def test_reset_preserves_token_scale_and_native_checkpoint_round_trip(arm):
    w, x = weights().half(), archive()
    first = seeds.table(w, x, arm, INIT["rotate"], 19)
    second = seeds.table(w, x, arm, INIT["rotate"], 19)
    ids = torch.arange(5)
    assert torch.equal(first.codes, second.codes)
    torch.testing.assert_close(first(ids).square().mean(-1).sqrt(), torch.full((5, 8), first.rms))
    assert torch.equal(first(ids), seeds.AffectTokens.restore(first.export())(ids))
    assert first.codes.is_leaf and first.codes.dtype == torch.float32


@pytest.mark.parametrize(
    "bad",
    [
        "pad",
        "empty",
        "mask",
        "type",
        "missing",
        "nan",
        "zero",
        "outside",
        "reuse",
        "arm",
        "rotate",
        "identity",
    ],
)
def test_reject_corrupt_tables(bad):
    w, x = weights(), archive()
    arm = "action"
    rotate = INIT["rotate"]
    if bad == "pad":
        x[:, 0, 0, 1, 0] = -1
    if bad == "empty":
        x[:, 0, 1, 1, :] = -1
    if bad == "mask":
        x[0, 2, 1, 1, 1] = -1
    if bad == "type":
        x = x.float()
    if bad == "missing":
        x = x[:, :4]
    if bad == "nan":
        w[x[0, 0, 0, 0, 0], 0] = torch.nan
    if bad == "zero":
        w.zero_()
    if bad == "outside":
        x[1, 0, 0, 1, 0] = len(w)
    if bad == "reuse":
        x[1, 0, 0, 1, 0] = x[0, 0, 0, 1, 0]
    if bad == "arm":
        arm = "unknown"
    if bad == "rotate":
        rotate = [1, 2, 3, 4, 1]
    if bad == "identity":
        rotate = [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        seeds.table(w, x, arm, rotate, 1)
