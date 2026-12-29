import pytest
import torch

from inkling_duplex.affect_tokens import AFFECTS, SLOTS
from inkling_duplex.speech_prompt import RADIUS, VARIANTS, SpeechPrompt


def reference():
    return torch.randn((len(AFFECTS), SLOTS, 16), generator=torch.Generator().manual_seed(184))


def ids():
    return torch.tensor([[2, 248070, *([248076] * 8), 248071, 12, 71]] * 3)


@pytest.mark.parametrize("variant", VARIANTS)
def test_exact_start_and_budget(variant):
    original = reference().requires_grad_()
    table = SpeechPrompt(original, variant)
    expected = (
        original.mean(0, keepdim=True).expand_as(original) if variant == "pooled" else original
    )
    assert torch.equal(table.values(), expected)
    with torch.no_grad():
        table.delta.normal_().mul_(400.0)
    result = table.values()
    ratio = (result - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert ratio.max() <= RADIUS + 1e-6
    torch.testing.assert_close(ratio.mean(), torch.tensor(0.25), atol=1e-4, rtol=0)
    assert list(dict(table.named_parameters())) == ["delta"]
    assert table.delta.numel() == 16 * (1 if variant == "shared" else len(AFFECTS))
    result.sum().backward()
    assert original.grad is None
    assert table.delta.grad.isfinite().all()


def test_routing_does_not_change_non_audio_or_unseen_rows():
    table = SpeechPrompt(reference(), "transfer")
    token_ids = ids()
    text = torch.randn(*token_ids.shape, 16, dtype=torch.float16)
    saved = text.clone()
    slots = torch.tensor([4, 1, 4])
    new = table.inject(token_ids, text, slots)
    assert torch.equal(text, saved)
    audio = token_ids == 248076
    assert torch.equal(new[~audio], text[~audio])
    assert torch.equal(new[audio].view(3, 8, 16), reference()[slots].half())
    assert new.dtype == text.dtype
    new.float().sum().backward()
    assert table.delta.grad.abs().sum(1).gt(0).tolist() == [False, True, False, False, True]
    torch.testing.assert_close(
        table.delta.grad[4], 0.5 * reference()[4].square().mean(-1).sqrt().sum().expand(16)
    )
    assert not table.inject(token_ids, text, slots, True)[audio].any()
    token_ids[:, 5] = 2
    with pytest.raises(ValueError):
        table.inject(token_ids, text, slots)


def test_tying_and_update_size():
    basis = reference()
    table = SpeechPrompt(basis, "shared")
    with torch.no_grad():
        table.delta.fill_(2.0)
    delta = (table.values() - basis) / basis.square().mean(-1, keepdim=True).sqrt()
    torch.testing.assert_close(delta, torch.full_like(basis, 0.5 / (5**0.5)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_round_trip_is_detached_and_owned(variant):
    layer = SpeechPrompt(reference(), variant)
    with torch.no_grad():
        layer.delta.normal_()
    weights = layer.export()
    restored = SpeechPrompt.restore(weights)
    assert not restored.training and restored.variant == variant
    assert torch.equal(layer.values(), restored.values())
    with torch.no_grad():
        layer.delta.zero_()
        weights["delta"].fill_(float("nan"))
    assert torch.isfinite(restored.values()).all()
    assert not torch.equal(restored.values(), layer.values())


@pytest.mark.parametrize(
    "fault",
    [
        "variant",
        "radius",
        "shape",
        "dtype",
        "labels",
        "inf",
        "extra",
        "zero",
        "nan",
        "positions",
        "delta_count",
        "width",
    ],
)
def test_reject_malformed_tables(fault):
    payload = SpeechPrompt(reference(), "transfer").export()
    if fault == "variant":
        payload["variant"] = "experimental"
    if fault == "radius":
        payload["radius"] *= 2
    if fault == "shape":
        payload["source"] = payload["source"].flatten(0, 1)
    if fault == "dtype":
        payload["source"] = payload["source"].half()
    if fault == "labels":
        payload["labels"] = AFFECTS[::-1]
    if fault == "inf":
        payload["source"][0, 1, 1] = float("inf")
    if fault == "extra":
        payload["unchecked"] = 1
    if fault == "zero":
        payload["source"][2, 3] = 0
    if fault == "nan":
        payload["delta"][2, 1] = float("nan")
    if fault == "positions":
        payload["source"] = payload["source"][:, :-1]
    if fault == "delta_count":
        payload["delta"] = payload["delta"][:1]
    if fault == "width":
        payload["delta"] = payload["delta"][:, :-1]
    with pytest.raises(ValueError):
        SpeechPrompt.restore(payload)


@pytest.mark.parametrize("codes", [[-1], [5], [0.0], [False], [], [[2]]])
def test_cue_integrity(codes):
    with pytest.raises(ValueError):
        SpeechPrompt(reference(), "transfer")(torch.tensor(codes))
