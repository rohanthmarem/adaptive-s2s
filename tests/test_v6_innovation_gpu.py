import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.resolution_loss import Targets
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_innovation_gpu as fit


def example():
    base = json.loads(Path("experiments/encoder_v6/innovation_plan.json").read_text())
    base["design"].update(
        width=16,
        embedding=16,
        heads=2,
        layers=1,
        kernel=3,
        expansion=2,
        taps=[1, 2, 3],
        tapped_width=24,
        projection=8,
        channels=6,
        prior_ticks=3,
        output=32,
    )
    base["source"].update(
        windows=11,
        inputs={
            "x": ["int8", 7, 4, 6],
            "speech": ["int8", 7, 96],
            "mid": ["int8", 7, 96],
            "final": ["float16", 768],
        },
    )
    base["optimizer"].update(batch=4, epochs=2, subset=6)
    torch.manual_seed(9)

    def model(width):
        cfg = EncoderConfig(features=6, width=width, layers=3, heads=2, kernel=3)
        return StreamingAffect(cfg).requires_grad_(False).eval()

    models = {"continued": model(12), "wide": model(24)}
    data = {
        k: torch.randint(-120, 120, (11, *tail)).to(getattr(torch, dtype))
        for k, (dtype, *tail) in base["source"]["inputs"].items()
    }
    return models, data, base


def test_frame_supervision_excludes_future_and_preserves_final():
    _, _, plan = example()
    torch.manual_seed(32)
    x = Targets(torch.randn(2, 8, 96), torch.randn(2, 8, 96), torch.randn(2, 768))
    actual = fit.residual_targets(x, plan)
    assert torch.equal(actual.final, x.final)
    for result, entry in zip(actual[:2], x[:2], strict=True):
        for i in range(8):
            expected = entry[:, i] - entry[:, : i + 1].sum(1) / (i + 1 + 3)
            torch.testing.assert_close(result[:, i], expected)
    aligned = Targets(*(torch.roll(v, 2, 1) for v in actual[:2]), actual.final)
    loss, terms = fit.core.predictions_loss(aligned, actual, plan["loss"])
    assert loss.abs().item() < 2e-6 and terms.abs().max().item() < 2e-6
    wrong = fit.core.predictions_loss(actual, actual, plan["loss"])[0]
    assert wrong.item() > 1


def test_control_has_same_shape_and_initialization():
    models, x, plan = example()
    torch.manual_seed(198)
    units, signature = fit.build(plan, "cpu")
    assert list(units) == plan["arms"]
    assert {fit.core.state_digest(m.state_dict()) for m in units.values()} == {signature}
    for n in units:
        size = sum(p.numel() for p in units[n].parameters())
        assert size > sum(p.numel() for p in units[n].change.parameters()) > 0
    paths = fit.taps(models, x["x"].flatten(1, 2).float(), plan)
    assert paths["wide"][0].shape == (11, 7, 24)
    assert paths["continued"][-1].shape == (11, 7, 12)
    assert all(len(p) == 3 for p in paths.values())
    assert len({m.change.projections[0].weight.data_ptr() for m in units.values()}) == 4


def test_reproducible_controlled_optimization_covers_tail_and_restores_paths():
    encoders, x, plan = example()
    before = {k: fit.core.state_digest(m.state_dict()) for k, m in encoders.items()}
    models, info = fit.fit(encoders, x, plan)
    same, info2 = fit.fit(encoders, x, plan)
    assert info == info2
    assert info["updates"] == 6 and info["windows"] == 22 and len(info["epochs"]) == 2
    assert info["epochs"][0]["order"] != info["epochs"][1]["order"]
    assert info["branch"] < info["trainable"]
    assert before == {k: fit.core.state_digest(m.state_dict()) for k, m in encoders.items()}
    for epoch in info["epochs"]:
        assert list(epoch["loss"]) == plan["arms"]
        assert np.isfinite(np.stack(list(epoch["loss"].values()))).all()
        assert all(len(loss) == 5 for loss in epoch["loss"].values())
    final = {fit.core.state_digest(m.state_dict()) for m in models.values()}
    assert info["initial"] not in final and len(final) == 4
    assert final == {fit.core.state_digest(m.state_dict()) for m in same.values()}
    for name, m in models.items():
        reloaded = fit.new_student(plan)
        reloaded.load_state_dict(m.state_dict(), strict=True)
        parent, condition = name.split("_")
        path = fit.iv.DualScale(
            StreamingAffect(EncoderConfig(features=6, width=16, heads=2, layers=2)),
            encoders[parent],
            reloaded.change,
            condition == "delta",
        ).eval()
        assert path.encode(x["x"].flatten(1, 2).float())[0].shape == (11, 7, 32)


@pytest.mark.parametrize(
    "tamper",
    ["training", "frozen", "arms", "width", "shape", "count", "missing", "ticks", "nan", "coeff"],
)
def test_rejects_invalid_controlled_fit(tamper):
    models, x, p = example()
    if tamper == "training":
        models["continued"].train()
    elif tamper == "frozen":
        models["wide"].requires_grad_(True)
    elif tamper == "arms":
        p["arms"] = p["arms"][:2]
    elif tamper == "width":
        models["wide"] = copy.deepcopy(models["continued"])
    elif tamper == "shape":
        x["mid"] = x["mid"][:, :, :48]
    elif tamper == "count":
        p["source"]["windows"] += 1
    elif tamper == "missing":
        del x["speech"]
    elif tamper == "ticks":
        p["loss"]["lag"] = 6
    elif tamper == "nan":
        x["final"].fill_(torch.nan)
    elif tamper == "coeff":
        p["loss"]["final"] = float("nan")
    with pytest.raises((ValueError, FloatingPointError)):
        fit.fit(models, x, p)


def test_identical_paths_when_the_parent_and_delta_are_identical():
    models, x, p = example()
    paths = fit.taps(models, x["x"].flatten(1, 2).float(), p)
    nets, _ = fit.build(p, "cpu")
    torch.manual_seed(45)
    state = fit.core.random_state(torch.device("cpu"))
    x1 = nets["wide_delta"](paths["wide"], True)
    fit.core.restore_random(torch.device("cpu"), state)
    x2 = nets["wide_level"](paths["wide"], True)
    assert all(torch.equal(a, b) for a, b in zip(x1, x2, strict=True))
    fit.core.restore_random(torch.device("cpu"), state)
    x3 = nets["wide_level"](paths["wide"], False)
    assert not torch.equal(x1.mid, x3.mid)
