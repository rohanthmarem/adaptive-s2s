import numpy as np
import pytest
import torch

from inkling_duplex.reasoning_acts import ActAdapter, ActReadout
from scripts import v6_reasoning_acts_fit as fit
from scripts import v6_reasoning_acts_inputs as inputs
from scripts import v6_reasoning_acts_panel as panel


def artificial(start, stop, first):
    rng = np.random.default_rng(start + 120)
    n = 6 * (stop - start)
    order = rng.permutation(n)
    ids = rng.integers(0, 256, (n, 32), np.uint8)
    bank = {
        "id": ids,
        "actor": np.repeat(np.arange(start, stop, dtype=np.int32), 6),
        "phrase": np.tile(np.repeat(np.array([first, first + 1], np.uint8), 3), n // 6),
        "views": rng.normal(size=(n, 3, 5, 192)).astype(np.float32),
        "logits": rng.normal(size=(n, 3, 3, 8)).astype(np.float32),
        "prosody": rng.normal(size=(n, 20)).astype(np.float32),
        "valid": np.arange(n) >= 3,
    }
    acts = np.tile(np.arange(3, dtype=np.uint8), n // 3)
    bank["prosody"][:, 0] = acts
    for field in ("views", "logits", "prosody"):
        bank[field][:3] = 0
    return (
        {k: v[order] for k, v in bank.items()},
        {"id": ids[::-1], "act": acts[::-1]},
        acts[order],
    )


@pytest.fixture
def small(monkeypatch):
    spec = panel.protocol()
    spec["split"]["train"] = dict(rows=48, triplets=16, start=0, stop=8, pairs=[[1, 2]])
    spec["split"]["held"] = dict(rows=12, triplets=4, start=8, stop=10, pairs=[[7, 8]])
    spec["cheap"]["epochs"] = 1
    spec["adapter"]["epochs"] = 1
    monkeypatch.setattr(inputs, "protocol", lambda: spec)
    monkeypatch.setattr(fit, "protocol", lambda: spec)
    return artificial(0, 8, 1)


@pytest.mark.parametrize("key", ["actor", "phrase", "valid", "id", "views", "logits", "prosody", "metadata"])
def test_grid_guard(small, key):
    bank, _, _ = small
    a, b = np.flatnonzero(bank["valid"])[:2]
    if key in ("actor", "phrase"):
        bank[key][a] = 99
    elif key == "valid":
        bank["valid"][a] = False
    elif key in ("id", "views"):
        bank[key][a] = bank[key][b]
    elif key == "logits":
        bank[key][a] = np.nan
    elif key == "prosody":
        bank[key][~bank["valid"]] = 1
    else:
        bank["act"] = np.zeros(len(bank["id"]), np.uint8)
    with pytest.raises(ValueError):
        inputs.Recordings("train", bank)


def test_join_uses_only_opaque_keys(small):
    bank, table, act = small
    data = inputs.Recordings("train", bank)
    assert np.array_equal(data.join(table), act)
    assert not np.array_equal(act, table["act"])
    for key in ("act", "id"):
        bad = {k: v.copy() for k, v in table.items()}
        bad[key][0] = bad[key][1]
        with pytest.raises(ValueError):
            data.join(bad)
    table["id"][0, 0] ^= 1
    with pytest.raises(ValueError):
        data.join(table)
    native = np.ones(data.count, bool)
    assert np.array_equal(data.native_complete(native), data.valid)
    native[0] = False
    with pytest.raises(ValueError):
        data.native_complete(native)


def test_delta_slots_and_matched_controls(small):
    bank, _, acts = small
    data = inputs.Recordings("train", bank)
    p = np.eye(3, dtype=np.float32)[acts]
    p[~data.valid] = 0
    audio = data.tokens("continuous", p)
    views = bank["views"].reshape(len(acts), 3, 960)
    np.testing.assert_array_equal(audio[:, 0, :960], views[:, 2])
    np.testing.assert_array_equal(audio[:, 1:, :960], np.diff(views, axis=1))
    np.testing.assert_array_equal(data.tokens("views", p)[:, :, :960], audio[:, :, :960])
    assert not data.tokens("views", p)[:, :, 960:].any()
    assert not data.tokens("prosody", p)[:, :, :960].any()
    assert not data.tokens("text", p).any()
    np.testing.assert_array_equal(data.tokens("listener", p)[:, :, :24], bank["logits"].reshape(len(acts), 3, 24))
    np.testing.assert_array_equal(data.tokens("posterior", p), data.tokens("hard", p))
    np.testing.assert_array_equal(data.tokens("terminal", p), np.repeat(audio[:, :1], 3, axis=1))
    np.testing.assert_array_equal(data.cheap("light"), bank["prosody"])
    assert data.cheap("full").shape == (data.count, 2972)
    for seed in (None, 123):
        donors = data.donors(seed)
        assert np.array_equal(np.sort(donors), np.arange(data.count))
        assert np.array_equal(data.actor[donors], data.actor)
        assert np.array_equal(data.phrase[donors], data.phrase)
        if seed is None:
            assert (donors != np.arange(data.count)).all()
            assert np.array_equal(donors[donors[donors]], np.arange(data.count))


def test_standardization_cannot_see_other_actors_or_invalid(small):
    bank, _, _ = small
    x = bank["prosody"]
    fit_mask = bank["valid"] & (bank["actor"] % 4 != 1)
    stats = inputs.scale_fit(x, fit_mask)
    x[~fit_mask] = 1e4
    np.testing.assert_array_equal(inputs.scale_fit(x, fit_mask), stats)
    scaled = inputs.scale_apply(x, stats, bank["valid"])
    assert not scaled[~bank["valid"]].any()
    np.testing.assert_allclose(scaled[fit_mask].mean(0), 0, atol=1e-6)
    assert scaled.max() == 6


def test_residual_identity_mask_and_gradients():
    model = ActAdapter()
    assert sum(p.numel() for p in model.parameters()) == 128352
    hidden = torch.randn(7, 1024).half()
    slots = torch.randn(7, 3, 980)
    mode = torch.arange(7) % 2 == 0
    initial = model(hidden, slots)
    assert torch.equal(initial, hidden)
    initial.float().sum().backward()
    assert model.output.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.output.weight.fill_(0.01)
    slots[~mode] = float("nan")
    got = model(hidden, slots, valid=mode)
    assert torch.isfinite(got).all() and torch.equal(got[~mode], hidden[~mode])
    assert not torch.equal(got[mode], hidden[mode])
    assert model(hidden, slots, enabled=False) is hidden
    assert model(hidden, None) is hidden
    with pytest.raises(ValueError):
        model(hidden, slots[:, :2])


def test_native_readout_and_parity_veto():
    h = torch.randn(5, 1024).half()
    head = torch.randn(4, 1024).half()
    norm = torch.randn(1024).half()
    reference = torch.nn.functional.rms_norm(h.float(), (1024,), 1 + norm.float(), eps=1e-6).half()
    output = ActReadout(norm, head)(h)
    assert torch.equal(output, reference.float() @ head.float().T)
    with pytest.raises(ValueError):
        fit.readout({"hidden": h.numpy(), "head": head.numpy(), "norm": norm.numpy(), "native": output.numpy() + 100})


def test_crossfit_training_and_blind_interventions(small):
    bank, labels, _ = small
    training = inputs.Recordings("train", bank)
    held = inputs.Recordings("held", artificial(8, 10, 7)[0])
    acts = training.join(labels)
    cheap, _ = fit.fit_cheap(training, acts)
    probes = fit.predict_cheap(held, cheap)
    assert set(probes) == {"full", "light"}
    known = cheap["sequence"].copy()
    known[0] = held.sequence[held.valid][0]
    with pytest.raises(ValueError):
        held.reject_overlap(cheap["id"], known)
    with pytest.raises(ValueError):
        held.reject_overlap(held.bank["id"], cheap["sequence"])
    h = torch.randn(240, 1024).half()
    norm = torch.zeros(1024).half()
    head = torch.randn(4, 1024).half() / 32
    pack = {
        "hidden": h.numpy(), "norm": norm.numpy(), "head": head.numpy(),
        "native": ActReadout(norm, head)(h).numpy(),
    }
    starts = []
    for arm in ("continuous", "text", "shuffled", "hard"):
        weights, info = fit.fit_one(training, acts, pack, cheap["oof.full"], arm, 54011)
        starts.append(info["initial"])
        assert info["actions"] == 45 * 24
        pred = fit.predict_one(held, pack, probes["full"], weights, arm, 54011)
        assert pred[arm].shape == (12, 24, 4)
        if arm == "continuous":
            np.testing.assert_array_equal(pred["cyclic_audio"], pred[arm][held.donors()])
            assert not np.array_equal(pred["opposite_gloss"], pred[arm])
        if arm == "text":
            np.testing.assert_array_equal(pred[arm], pred[arm][held.donors()])
    assert len(set(starts)) == 1
