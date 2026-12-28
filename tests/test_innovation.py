import copy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import innovation as iv
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def settings():
    return iv.ChangeConfig(
        width=16,
        heads=2,
        layers=2,
        kernel=3,
        expansion=2,
        dropout=0.2,
        taps=(1, 2, 3),
        tapped_width=24,
        projection=8,
        prior_ticks=3,
        channels=6,
    )


def encoder(width):
    return StreamingAffect(
        EncoderConfig(features=6, width=width, layers=3, heads=2, kernel=3, dropout=0.25)
    )


def assembled(width=24, centered=True):
    torch.manual_seed(176)
    return iv.DualScale(encoder(16), encoder(width), iv.ChangePath(settings()), centered).eval()


@pytest.mark.parametrize("prior", [1, 6])
def test_speaker_offset_fades_without_inspecting_future(prior):
    x = torch.tensor([[[1.0, -2.0], [1.0, -2.0], [5.0, 10.0]]])
    result, total = iv.innovation(x, prior)
    expected = x - x.cumsum(1) / torch.arange(prior + 1, prior + 4).view(1, -1, 1)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(total, x.sum(1))
    half, previous = iv.innovation(x[:, :2], prior)
    rest, final = iv.innovation(x[:, 2:], prior, 2, previous)
    torch.testing.assert_close(torch.cat((half, rest), 1), result)
    torch.testing.assert_close(final, total)
    torch.testing.assert_close(previous, x[:, :2].sum(1))
    shifted, _ = iv.innovation(x + 97.0, prior)
    expected_offset = 97.0 * prior / torch.arange(prior + 1, prior + 4)
    torch.testing.assert_close((shifted - result)[0, :, 0], expected_offset)


def test_precision_and_state_ownership():
    x = torch.full((2, 30, 4), 4000.0, dtype=torch.float16)
    y, total = iv.innovation(x, 6)
    assert y.dtype == x.dtype and total.dtype == torch.float32
    assert (total == 120000).all() and y.isfinite().all()
    assert total.untyped_storage().nbytes() == 2 * 4 * 4
    with pytest.raises(ValueError):
        iv.innovation(x, 0)
    with pytest.raises(ValueError):
        iv.innovation(x[:, :0], 6)
    with pytest.raises(ValueError):
        iv.innovation(x, 6, -1)
    with pytest.raises(ValueError):
        iv.innovation(x, 6, 30)
    with pytest.raises(ValueError):
        iv.innovation(x, 6, 0, total)
    with pytest.raises(ValueError):
        iv.innovation(x, 6, 30, total[:1])
    with pytest.raises(ValueError):
        iv.innovation(x, 6, 30, total.half())


@pytest.mark.parametrize(
    "field,value",
    [
        ("taps", ()),
        ("taps", (1, 2, 2)),
        ("taps", (0, 2, 3)),
        ("tapped_width", 17),
        ("width", 13),
        ("heads", 0),
        ("kernel", 1),
        ("projection", 0),
        ("layers", 0),
        ("prior_ticks", 0),
        ("dropout", 1.0),
        ("channels", -1),
    ],
)
def test_rejects_invalid_config(field, value):
    with pytest.raises(ValueError):
        replace(settings(), **{field: value})


@pytest.mark.parametrize("width", [12, 24])
@pytest.mark.parametrize("centered", [True, False])
@torch.no_grad()
def test_streaming_matches_fused_and_keeps_exact_10m_anchor(width, centered):
    model = assembled(width, centered)
    x = torch.randn(3, 68, 6)
    whole, complete = model.encode(x)
    assert whole.shape == (3, 17, 32)
    torch.testing.assert_close(whole[:, :, :16], model.anchor.encode(x)[0], rtol=0, atol=0)
    state = None
    sections = []
    for block in x.split([4, 12, 4, 32, 16], dim=1):
        y, state = model.encode(block, state)
        sections.append(y)
    assert state.offset == 17 and state.centered is centered
    torch.testing.assert_close(torch.cat(sections, 1), whole, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state.change.total, complete.change.total, atol=2e-5, rtol=2e-5)
    z = x.clone()
    z[:, 28:] = torch.randn_like(z[:, 28:]) * 30
    torch.testing.assert_close(whole[:, :7], model.encode(z)[0][:, :7], atol=1e-5, rtol=1e-5)
    for i in range(3):
        torch.testing.assert_close(
            model.encode(x[i : i + 1])[0], whole[i : i + 1], atol=2e-5, rtol=2e-5
        )


@torch.no_grad()
def test_delta_intervention_holds_weights_and_inputs_fixed():
    model = assembled()
    x = torch.randn(2, 52, 6)
    alternative = copy.deepcopy(model)
    alternative.centered = False
    main, state = model.encode(x)
    control, _ = alternative.encode(x)
    assert torch.equal(main[:, :, :16], control[:, :, :16])
    assert (main[:, :, 16:] - control[:, :, 16:]).abs().max() > 0.01
    with pytest.raises(ValueError):
        alternative.encode(x, state)


def test_rejects_misaligned_parent_or_cache():
    with pytest.raises(ValueError):
        assembled(16)
    with pytest.raises(ValueError):
        iv.DualScale(encoder(12), encoder(24), iv.ChangePath(settings()), True)
    with pytest.raises(ValueError):
        iv.DualScale(
            encoder(16), encoder(24), iv.ChangePath(replace(settings(), taps=(1, 4))), True
        )
    model = assembled()
    frames = torch.randn(2, 40, 6)
    for invalid in (frames[:, :0], frames[:0], frames[:, :3], frames[:, :, 1:], frames[0]):
        with pytest.raises(ValueError):
            model.encode(invalid)
    _, state = model.encode(frames)
    for bad in (
        state._replace(anchor=state.anchor[:-1]),
        state._replace(parent=state.parent[:1]),
        state._replace(change=state.change._replace(layers=())),
        state._replace(offset=9),
        state._replace(offset=0),
        state._replace(change=state.change._replace(total=state.change.total[:, 1:])),
    ):
        with pytest.raises(ValueError):
            model.encode(frames, bad)
    with pytest.raises(ValueError):
        model.encode(frames[:1], state)


def test_path_only_is_trainable_and_transfer_is_strict():
    model = assembled(12).train()
    assert not model.anchor.training and not model.parent.training and model.change.training
    x = torch.randn(2, 32, 6)
    y, _ = model.encode(x)
    F.mse_loss(y, torch.randn_like(y)).backward()
    assert not any(
        p.requires_grad or p.grad is not None
        for m in (model.parent, model.anchor)
        for p in m.parameters()
    )
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.change.parameters())
    assert model.change.projections[0].weight.grad.abs().max() > 0


def test_smaller_control_is_feature_repetition_without_random_projection():
    model = assembled(12)
    taps = tuple(torch.randn(2, 4, 12) for _ in range(3))
    wide = tuple(torch.cat((v, v), -1) for v in taps)
    h, _ = model.change(taps, True)
    torch.testing.assert_close(h, model.change(wide, True)[0], rtol=0, atol=0)
    for bad in (
        taps[:-1],
        (taps[0][:, 1:], *taps[1:]),
        tuple(t[:, :, :8] for t in taps),
        taps[:2] + wide[-1:],
    ):
        with pytest.raises(ValueError):
            model.change(bad, True)
