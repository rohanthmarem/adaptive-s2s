import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import softmax

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_listener_fit as fit
from scripts.v6_italian_predict import seven

PLAN = json.loads(Path("experiments/encoder_v6/listener_growth_plan.json").read_bytes())


def toy():
    rng = np.random.default_rng(901)
    n = 48
    ticks = rng.integers(1, 9, n)
    classes = np.resize([6, 8, 7], n)
    y = rng.integers(0, classes)
    y[(y == 6) & (classes == 7)] = 7
    votes = np.eye(8)[y]
    return {
        "ticks": ticks,
        "train": np.arange(n) % 4 != 0,
        "classes": classes,
        "y": y,
        "votes": votes,
        "frames": rng.integers(-127, 128, size=(ticks.sum() * 4, 42), dtype=np.int8),
    }


def test_italian_neutral_uses_both_probabilities_only_in_italian():
    pred = torch.randn(3, 2, 8, dtype=torch.double, requires_grad=True)
    target = torch.zeros_like(pred)
    target[:, :, 4] = 1
    ids = torch.tensor([6, 8, 7])
    out = fit.losses(pred, target, ids, [0.2, 0.8])
    probs = pred.detach().softmax(-1)
    named = probs[:, :, 4].clone()
    named[-1] += probs[-1, :, 6]
    torch.testing.assert_close(out, -named.log() @ pred.new_tensor([0.2, 0.8]))
    out.sum().backward()
    assert pred.grad[-1, :, 6].max() < 0 and pred.grad[:2, :, 6].min() > 0


def test_gradient_and_published_collapse_agree():
    rng = np.random.default_rng(971)
    state = toy()
    raw = rng.normal(size=(48, 2, 8))
    labels = state["votes"]
    codes = state["classes"]
    args = raw, labels, codes, PLAN["tuning"]
    v = rng.normal(size=10)
    value, deriv = fit.objective(v, *args)
    out = np.einsum("nhi,h->ni", raw, v[:2]) + v[2:]
    p = softmax(out, 1)
    row = codes == 7
    merged = np.zeros_like(p[row])
    merged[:, [0, 1, 2, 3, 4, 5, 7]] = softmax(seven(out[row]), 1)
    p[row] = merged
    assert value == pytest.approx(
        -np.log(p[range(48), state["y"]]).mean() + 0.001 * (v[2:] ** 2).sum()
    )
    for unit, grad in zip(np.eye(10) * 1e-5, deriv, strict=True):
        numeric = (fit.objective(v + unit, *args)[0] - fit.objective(v - unit, *args)[0]) / 2e-5
        assert grad == pytest.approx(numeric, abs=1e-7)


def test_device_storage_preserves_padding_masks_and_english_isolation():
    state = toy()
    examples = fit.Examples(state, "english", "cpu")
    assert len(examples.train) == 24 and len(examples.dev) == 8
    assert (state["classes"][np.r_[examples.train, examples.dev]] != 7).all()
    x, mask = examples.batch(np.array([0, 1, 3, 4]))
    assert (~mask).any()
    assert torch.equal(
        x.unflatten(1, (-1, 4))[~mask], torch.zeros_like(x.unflatten(1, (-1, 4))[~mask])
    )
    torch.testing.assert_close(x[0, :4], torch.tensor(state["frames"][:4]) / 31.75)
    for regime in ("mixed", "english"):
        examples = fit.Examples(state, regime, "cpu")
        weights = examples.weight.numpy()
        assert not weights[~state["train"]].any()
        contribution = [weights[state["classes"] == k].sum() for k in (6, 8, 7)]
        np.testing.assert_allclose(contribution, [12, 12, 0 if regime == "english" else 12])


@pytest.mark.parametrize(
    "field,replacement", [("ticks", 0), ("classes", 3), ("y", 9), ("votes", np.nan)]
)
def test_reject_malformed_rows(field, replacement):
    state = toy()
    state[field][0] = replacement
    with pytest.raises(ValueError):
        fit.Examples(state, "mixed", "cpu")


def test_reject_invisible_calm_target_and_id_leakage():
    state = toy()
    state["votes"][2] = np.eye(8)[6]
    with pytest.raises(ValueError):
        fit.Examples(state, "mixed", "cpu")
    with pytest.raises(ValueError):
        fit.Examples(toy() | {"speaker_ids": np.arange(48)}, "english", "cpu")


def test_fit_freezes_best_and_pairs_orders():
    parent = StreamingAffect(EncoderConfig(width=16, layers=1, heads=2, pool_width=12))
    state = {"config": vars(parent.cfg), "weights": parent.state_dict()}
    options = PLAN | {"train": PLAN["train"] | {"epochs": 2, "batch_size": 11}}
    samples = fit.Examples(toy(), "mixed", "cpu")
    snapshot, report, scores = fit.fit(state, samples, options, 51701)
    selected = report["selected"]
    assert selected == np.argmin([k["loss"] for k in report["grid"]])
    assert report["steps"] == 8
    assert scores.shape == (3, 12, 2, 8)
    parent.load_state_dict(snapshot["weights"], strict=True)
    np.testing.assert_allclose(
        fit.evaluate(parent, samples, options)[0], scores[selected], atol=2e-6
    )
    assert report["permutations"] == fit.orders(samples, options["train"], 51701)
