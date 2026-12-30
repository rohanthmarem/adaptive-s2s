from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_semantic_transfer as run
from scripts import v6_semantic_transfer_score as grade


@pytest.fixture
def tiny(monkeypatch):
    rows = tuple(
        (
            ("system", "Talk"),
            ("user", "First. Next."),
            ("assistant", "Okay."),
            ("user", q),
        )
        for q in ("First", "Next")
    )
    hashes = run.language.identities(rows)
    full = np.array([[0.2, 0.5, 0.3], [0.6, 0.2, 0.2], [0.0, 0.0, 0.0]], np.float32)
    bank = {
        "id": np.arange(96, dtype=np.uint8).reshape(3, 32),
        "full": full,
        "light": full.copy(),
    }

    def fake(_, prompt, encoder):
        at = rows.index(prompt)
        table = np.eye(4)[np.array([2, at, 3])]
        return dict.fromkeys(run.model.ARMS, table)

    monkeypatch.setattr(run.model, "predict_all", fake)
    return rows, hashes, bank


def evaluate(tiny):
    return run.forecast(*tiny, {}, None, 1)[0]


def test_uses_act_posterior_and_actual_query_in_opaque_order(tiny):
    rows, hashes, bank = tiny
    forecast, stats = run.forecast(*tiny, {}, None, 1)
    assert stats["empty_local"] == 0
    assert np.array_equal(forecast["id"], bank["id"])
    assert np.array_equal(forecast["text_id"], hashes)
    for name in run.model.ARMS:
        arm = run.reader_view(forecast, name)
        assert arm["marginal"].tolist() == [[0, 1], [2, 2], [-2, -2]]
        assert arm["opposite_query"].tolist() == [[1, 0], [2, 2], [-2, -2]]
        assert arm["no_audio"].tolist() == [[-1, -1], [-1, -1], [-2, -2]]
        assert arm["conditional"].shape == (len(rows), 3, 4)
        assert np.array_equal(arm["hard_route"], arm["light_marginal"])


@pytest.mark.parametrize(
    "damage", ["id", "hashes", "audio", "light", "dimensions", "names"]
)
def test_reject_bad_or_missing_forecast_inputs(tiny, damage, monkeypatch):
    rows, hashes, bank = tiny
    if damage == "id":
        bank["id"][0] = bank["id"][1]
    elif damage == "hashes":
        tiny = (rows, hashes[::-1], bank)
    elif damage == "audio":
        bank["full"][1] = np.nan
    elif damage == "light":
        bank["light"][0] = 0
    else:
        bad = (
            dict.fromkeys(run.model.ARMS, np.zeros((2, 4)))
            if damage == "dimensions"
            else {}
        )
        monkeypatch.setattr(run.model, "predict_all", lambda *a: bad)
    with pytest.raises(ValueError):
        evaluate(tiny)


@pytest.mark.parametrize(
    "module", ["scripts.v6_natural_act_panel_key", "scripts.v6_act_transfer_panel_key"]
)
def test_predict_rejects_open_keys(tiny, module, monkeypatch):
    monkeypatch.setitem(sys.modules, module, object())
    with pytest.raises(ValueError):
        evaluate(tiny)


@pytest.mark.parametrize(
    "damage", ["id", "text_id", "marginal", "opposite_query", "conditional"]
)
def test_comparator_requires_exact_ordinary_trace(tiny, damage):
    arm = run.reader_view(evaluate(tiny), "p60")
    prior = {k: v.copy() for k, v in arm.items()}
    prior["conditional"] += 1.0e-14
    assert grade.reference(arm, prior) < 1.0e-10
    prior[damage].flat[0] += 1
    with pytest.raises(ValueError):
        grade.reference(arm, prior)


@pytest.mark.parametrize("field", ["all_rows", "all_targets", "rows", "targets"])
def test_two_keys_have_to_be_identical(field):
    raw = {k: np.arange(6) for k in ("all_rows", "all_targets", "rows", "targets")}
    key = SimpleNamespace(**raw)
    assert grade.agree(key, key) is key
    with pytest.raises(ValueError):
        grade.agree(key, SimpleNamespace(**(raw | {field: raw[field][::-1]})))


def test_win_needs_action_truth_override_and_controls():
    limit = {
        "strict4": 0.6,
        "style": 0.45,
        "truth_joint": 0.5,
        "override": 0.9,
        "positive_lower_bound_against": ["p60", "no_audio"],
        "noninferior_original_vs_p60": -0.05,
    }
    ok = {"mean": 1.0}
    arm = {
        "strict4": ok,
        "style": [ok] * 4,
        "truth": {"joint": ok},
        "override_accuracy": ok,
    }
    positive = {"p60": {"interval": [0.1, 0.2]}, "no_audio": {"interval": [0.5, 0.7]}}
    assert grade.gates(arm, positive, -0.01, limit)["pass"]
    assert not grade.gates(arm, positive, -0.06, limit)["pass"]
    assert not grade.gates(arm, positive | {"p60": {"interval": [0, 0.2]}}, 0.0, limit)[
        "pass"
    ]
    assert not grade.gates(
        arm | {"style": [ok] * 3 + [{"mean": 0.4}]}, positive, 0.0, limit
    )["pass"]
    assert not grade.gates(
        arm | {"override_accuracy": {"mean": 0.8}}, positive, 0.0, limit
    )["pass"]
    assert not grade.gates(
        arm | {"truth": {"joint": {"mean": 0.49}}}, positive, 0.0, limit
    )["pass"]


def test_full_factorial_orders_and_strict_counterfactuals():
    rows = np.arange(1536).reshape(4, 4, 4, 4, 2, 3)
    matched = np.stack(
        [
            rows[:, :, a, b]
            for missing in (1, 2)
            for a, b in ((3, missing), (missing, 3))
        ],
        axis=2,
    ).reshape(4, 4, 24)
    grid = SimpleNamespace(
        all_rows=rows, rows=matched, all_targets=np.zeros((*rows.shape, 3), int)
    )
    choice = np.zeros((12, 384), np.int8)
    data = SimpleNamespace(order=np.arange(12).reshape(1, 4, 3))
    full = np.ones((1, 4), bool)
    first, direct, all_values = grade.extended(choice, data, grid, full)
    assert first["strict4"]["correct"] == 64
    assert direct.all() and all_values.all()
    choice[1, matched[0, 0, 0]] = 1
    info, direct, all_values = grade.extended(choice, data, grid, full)
    assert info["strict4"]["correct"] == 63
    assert info["inverse_strict4"]["correct"] == 64
    assert info["truth"]["joint"]["correct"] == 127
    assert info["accuracy"]["correct"] == 4607


def test_missing_original_voice_and_two_different_strict_counts():
    grid = SimpleNamespace(targets=np.zeros((10, 24, 3), int))
    data = SimpleNamespace(
        order=np.arange(12).reshape(1, 4, 3), phrases=np.arange(7, 11)
    )
    choices = np.zeros((12, 24), np.int8)
    choices[:3, :] = -2
    choices[4, 1] = 1
    full = np.ones((1, 4), bool)
    result, direct, joint = grade.original(choices, data, grid, full)
    assert joint is None and direct.shape == (1, 4, 2, 2)
    assert result["strict4"]["correct"] == 12
    assert result["both_polarities_strict8"]["correct"] == 11
    assert result["missing"] == 72
    assert result["accuracy"]["correct"] == 215
    result, _, _ = grade.original(choices, data, grid, full & (data.phrases != 7))
    assert result["strict4"]["mean"] == 1
    assert result["accuracy"]["n"] == 216


def test_sealed_forecasts_require_every_panel_and_fresh_replay(
    tiny, monkeypatch, tmp_path
):
    rows, hashes, bank = tiny
    config = {
        "panels": {"one": 2, "two": 2},
        "counts": [3],
        "batch": 1,
        "controls": [
            "hard_route",
            "marginal",
            "light_marginal",
            "no_audio",
            "opposite_query",
        ],
    }
    monkeypatch.setattr(run.store, "PRIVATE", tmp_path)
    monkeypatch.setattr(run, "ROOT", tmp_path / "bank")
    monkeypatch.setattr(run.trained, "load", dict)
    monkeypatch.setattr(
        run.model,
        "Encoder",
        lambda: SimpleNamespace(clear=lambda: None, stats=lambda: {"hits": 0}),
    )
    monkeypatch.setattr(
        run, "panels", lambda: dict.fromkeys(config["panels"], (rows, hashes))
    )
    binding = {"study": "toy"}
    seal = run.forecasts(config, binding, bank) | {"binding": binding}
    assert set(run.predictions(config, seal)) == set(config["panels"])
    run.forecasts(config, binding, bank, seal)
    with pytest.raises(ValueError):
        run.predictions(config, seal | {"panels": {"one": seal["panels"]["one"]}})
    bank["full"][0] = [0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        run.forecasts(config, binding, bank, seal)
    with pytest.raises(ValueError):
        run.predictions(config, seal | {"binding": {"study": "another"}})
    run.bank("two").write_bytes(b"modified")
    with pytest.raises(ValueError):
        run.predictions(config, seal)
