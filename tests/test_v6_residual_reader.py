import numpy as np
import pytest
import torch

from adaptive_s2s import speaker_views as sv
from scripts import v6_residual_reader as reader


def panel():
    rng = np.random.default_rng(253)
    mask = np.arange(42) % 3 != 0
    rows = {name: rng.normal(size=(42, 23)).astype(np.float32) for name in reader.NAMES}
    bases = {k: sv.fit_projection(v, mask, 6) for k, v in rows.items()}
    return mask, rows, bases


def test_block_packing_preserves_training_and_dev_order():
    mask, rows, bases = panel()
    scales = reader.scales(rows, bases, mask, "discarded")
    held = {k: x[~mask] for k, x in rows.items()}
    tr, dev = reader.partition(rows, bases, mask, "discarded", scales, chunk=7)
    assert tr.shape == (28, 3, 23)
    assert dev.shape == (14, 3, 23)
    assert torch.equal(dev, reader.inputs(held, bases, "discarded", scales))
    for i, name in enumerate(reader.TAPS):
        assert float(tr[:, i].square().mean()) == pytest.approx(1, abs=1e-6)
        assert np.max(np.abs(tr[:, i].numpy() @ bases[name].axes)) < 1e-6
    with pytest.raises(ValueError):
        reader.inputs(held, bases, "full", dict(list(scales.items())[1:]))


def test_equal_width_projected_validation_keeps_anchors_intact():
    mask, rows, bases = panel()
    cfg = reader.base.CFG | {"rank": 6, "hidden": 12, "fusion": 16}
    model = reader.fit.Listener(cfg, 23, 3, 2, 87).eval()
    with torch.no_grad():
        model.update.right.normal_(std=0.15)
    stem = reader.project(rows, bases, 0.25)
    s = reader.scales(rows, bases, mask, "full")
    extra = reader.inputs(rows, bases, "full", s)
    target = model.update(torch.from_numpy(stem), extra).detach().numpy()
    live = reader.merged(model, bases, "full", 0.25, s)
    assert set(live) == set(reader.NAMES)
    actual = reader.project(rows, live, 0.25)
    np.testing.assert_array_equal(actual[:, :12], stem[:, :12])
    np.testing.assert_allclose(target, actual, atol=2e-6)
    assert any(not np.array_equal(live[k].axes, bases[k].axes) for k in reader.TAPS)


def test_rejects_changed_selection_or_false_stamp():
    seq = [[{"seed": s, "score": 1.0 + i} for s in reader.base.SEEDS] for i in (0, 1)]
    item = {"selected": 0, "cases": seq}
    assert reader.base.chosen(item) == 0
    with pytest.raises(ValueError):
        reader.base.chosen(item | {"selected": 1})
    with pytest.raises(ValueError):
        reader.checkpoint("other", 0, reader.base.SEEDS[0])
    with pytest.raises(ValueError):
        reader.checkpoint("full", 0, 0)
    with pytest.raises(ValueError):
        reader.checkpoint("full", 2, reader.base.SEEDS[0])
