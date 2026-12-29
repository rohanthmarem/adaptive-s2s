import pytest
import torch

from inkling_duplex import speech_direction as direction
from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig


def fixture():
    torch.manual_seed(903)
    x = torch.randn(6, 3, 10)
    valid = torch.arange(3)[None, :] < torch.tensor((2, 1, 2, 3, 3, 2))[:, None]
    x[..., -3] = 0.32
    x[..., -4] = x[..., -3].cumsum(1)
    x[~valid] = 0
    net = (
        TimedBridge.from_chunks(SlotConfig(10, 1, 16, 32, 699), x, 0.13)
        .requires_grad_(False)
        .eval()
    )
    pairs = torch.tensor([[0, 2], [0, 3], [1, 4], [1, 5]])
    label = torch.tensor([0, 0, 1, 2, 3, 4])
    return x, net, pairs, label


def test_same_actor_directions_ignore_shared_offsets_and_balance_neutral_clips():
    labels = torch.tensor([0, 0, 1, 2, 3, 4, 2])
    rows = torch.tensor([[0, 2], [0, 3], [0, 4], [1, 5], [1, 6]])
    neutral = torch.tensor([0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 100.0])[:, None]
    expected = torch.eye(4)
    values = torch.cat([torch.zeros(2, 4), expected, expected[1:2]])
    values[3] *= 0.25
    values[6] *= 1.75
    center, delta = direction.contrasts(values + neutral, rows, labels)
    assert torch.equal(center, torch.full((4,), 50.0))
    assert torch.equal(delta, expected)
    assert torch.equal(direction.contrasts(values, rows.flip(0), labels)[1], expected)


def test_empty_unrepresented_and_confident_cues():
    logits = torch.zeros(3, 8, 8)
    logits[:, torch.arange(8), torch.arange(8)] = 1000
    y = direction.posterior(logits)
    for i, key in enumerate(direction.CHOICE):
        if key in direction.LABELS:
            assert torch.equal(y[i], torch.eye(5)[direction.LABELS.index(key)])
        else:
            assert torch.equal(y[i], torch.tensor(direction.MASS))
    assert torch.equal(y, direction.posterior(logits, True))
    logits.zero_()
    logits[2, 0, 1] = 0.8
    logits[0, 0, 5] = 2.0
    mean = logits.double().mean(0)
    p = mean.softmax(1)
    want = p[:, [4, 3, 5, 0, 2]] + p[:, [1, 6, 7]].sum(1, keepdim=True) * torch.tensor(
        direction.MASS
    )
    torch.testing.assert_close(direction.posterior(logits), want.float())
    assert torch.equal(direction.posterior(logits, True)[0], torch.eye(5)[2])


@pytest.mark.parametrize("gain", [-1.0, 0.0, 1.0, 2.0])
def test_clock_and_native_token_locations_are_identical(gain):
    x, parent, pairs, labels = fixture()
    center, axes = direction.fit(parent, x, pairs, labels)
    output = direction.SpeechDirection(parent, center, axes, gain=gain)
    assert not output.training and not any(p.requires_grad for p in output.parameters())
    p = torch.eye(5)[labels]
    values = direction.condition(x, p)
    active = validate_mask(values)
    assert torch.equal(values[..., -4:], x[..., -4:])
    assert torch.equal(values[..., :6], x[..., :6])
    anchor = parent(x)
    mean = anchor.sum(1) / active.sum(1, keepdim=True)
    torch.testing.assert_close(center, mean[:2].mean(0))
    torch.testing.assert_close(axes, mean[pairs[:, 1]] - mean[pairs[:, 0]])
    shift = ((p[:, 1:] - 0.125) @ axes) * gain
    expected = anchor + shift[:, None, :] * active.unsqueeze(-1)
    assert torch.equal(output(values, True), anchor)
    torch.testing.assert_close(output(values), expected)
    assert (output(values)[~active] == 0).all()
    padded = torch.arange(6 * 8).reshape(6, 8).long()
    padded[:, 2:5][active] = 699
    text = torch.randn(6, 8, 32).half()
    injected = output.inject(padded, text, values)
    assert torch.equal(injected[padded == 699], expected[active].half())
    assert torch.equal(injected[padded != 699], text[padded != 699])
    padded[0, 0] = 699
    with pytest.raises(ValueError):
        output.inject(padded, text, values)


def test_overwrite_moves_only_the_means_in_the_learned_subspace():
    x, parent, pairs, labels = fixture()
    center, axes = direction.fit(parent, x, pairs, labels)
    model = direction.SpeechDirection(parent, center, axes, overwrite=True)
    post = direction.posterior(torch.randn(3, len(x), 8))
    y = direction.condition(x, post)
    out = model(y)
    mean = out.sum(1) / validate_mask(y).sum(1, keepdim=True)
    torch.testing.assert_close((mean - center) @ model.inverse, post[:, 1:], atol=2e-5, rtol=0)
    shift = out - parent(x)
    torch.testing.assert_close(shift @ model.inverse @ axes, shift, atol=1e-5, rtol=0)
    assert torch.allclose(shift[0, 0], shift[0, 1])
    assert not torch.count_nonzero(shift[0, 2])


@pytest.mark.parametrize(
    "error",
    [
        "subset",
        "repeated",
        "missing_class",
        "flipped",
        "mismatch",
        "bounds",
        "negative",
        "dtype",
        "nan",
        "unused",
    ],
)
def test_bad_pairs_do_not_create_directions(error):
    x, anchor, pairs, labels = fixture()
    if error == "subset":
        pairs = pairs[1:]
    elif error == "repeated":
        pairs = torch.cat((pairs, pairs[:1]))
    elif error == "missing_class":
        labels[-1] = 2
    elif error == "flipped":
        pairs[0] = pairs[0].flip(0)
    elif error == "mismatch":
        labels = labels[:-1]
    elif error == "bounds":
        pairs[0, 0] = len(labels)
    elif error == "negative":
        pairs[0, 0] = -1
    elif error == "dtype":
        pairs = pairs.float()
    elif error == "nan":
        x[0, 0, 1] = torch.nan
    else:
        pairs[:, 0] = 0
    with pytest.raises(ValueError):
        direction.fit(anchor, x, pairs, labels)


@pytest.mark.parametrize(
    "error",
    [
        "rank",
        "width",
        "posterior",
        "negative",
        "zero",
        "drift",
        "malformed",
        "nan",
        "prob",
        "seed",
        "precision",
        "overflow",
    ],
)
def test_unaligned_features_and_cues_are_rejected(error):
    x, parent, pairs, labels = fixture()
    center, axes = direction.fit(parent, x, pairs, labels)
    model = direction.SpeechDirection(parent, center, axes)
    logits = torch.randn(3, len(x), 8)
    p = direction.posterior(logits)
    with pytest.raises(ValueError):
        if error == "rank":
            direction.SpeechDirection(parent, center, axes * 0)
        elif error == "width":
            model(x)
        elif error == "posterior":
            direction.condition(x, p[1:])
        elif error == "negative":
            direction.condition(x, -p)
        elif error == "zero":
            direction.condition(x, p * 0)
        elif error == "drift":
            packed = direction.condition(x, p)
            packed[0, 1, 6:11] = torch.eye(5)[0]
            model(packed)
        elif error == "malformed":
            direction.posterior(logits[:, :, :5])
        elif error == "nan":
            direction.condition(x, p * torch.nan)
        elif error == "prob":
            direction.condition(x, p * 2)
        elif error == "seed":
            direction.posterior(logits[1:])
        elif error == "precision":
            direction.posterior(logits.half())
        else:
            direction.posterior(logits * torch.inf)
