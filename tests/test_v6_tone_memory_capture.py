import copy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from inkling_duplex.tone_memory import ToneAdapter
from scripts import v6_tone_memory_capture as capture
from scripts import v6_tone_memory_fit as fit
from scripts import v6_tone_memory_inputs as inputs
from test_v6_tone_memory_fit import example, export_pack
from test_v6_tone_memory_inputs import bank


def model_for(arm, seed):
    model = ToneAdapter(1024, seed=seed)
    random = torch.Generator().manual_seed(seed + 141 * fit.ARMS.index(arm))
    with torch.no_grad():
        model.out.normal_(std=0.08, generator=random)
    return model.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def sparse():
    torch.set_num_threads(1)
    pack = export_pack()
    training = example()
    b = bank(skip={("a1", "IOM", "SAD")})
    code = b.code.copy()
    code[1] = -1
    rng = np.random.default_rng(944)
    held = replace(
        b, views=rng.standard_normal(b.views.shape).astype(np.float32),
        prefix=rng.standard_normal(b.prefix.shape).astype(np.float32), code=code,
    )
    pristine = fit.bank_hash(training), fit.bank_hash(held), fit.fingerprint(pack)
    with (
        patch.object(inputs.data.Example, "permission", side_effect=AssertionError),
        patch.object(inputs, "load_bank", side_effect=AssertionError),
        patch.object(fit, "train_one", side_effect=AssertionError),
    ):
        panels, receipts = capture.replay(pack, training, held, model_for)
    assert pristine == (fit.bank_hash(training), fit.bank_hash(held), fit.fingerprint(pack))
    return panels, receipts, pack, training, held


def test_blind_grid_preserves_absence_off_and_abstention(sparse):
    grids, receipts, pack, _, held = sparse
    for name, blocks in (("p45", 1), ("novel", 4)):
        table = grids[name]
        assert set(table) == {
            "absolute", "constant", "neutral", "exchange", "other_actor", "other_words",
            "words_swapped", "prior_only", "off", "constant_fit", "hard", "shuffled",
            "relative", "foreign_relative", "relative_foreign",
        }
        join = inputs.local_join(held, name)
        assert receipts[name] == fit.fingerprint(join)
        assert table["absolute"]["margins"].shape == (3, 2, blocks, 21, 2, 2)
        assert table["absolute"]["available"].sum() == 6 * 21 * blocks
        assert table["hard"]["available"].sum() == 5 * 21 * blocks
        assert table["other_actor"]["available"].sum() == 4 * 21 * blocks
        assert table["other_words"]["available"].sum() == 4 * 21 * blocks
        assert table["off"]["available"].sum() == 6 * 21 * blocks
        for item in table.values():
            assert not item["available"][0, :, :, 0].any()
            assert not item["margins"][:, ~item["available"]].any()
        off = table["off"]["margins"]
        assert np.array_equal(off[0], off[2])
        present = join["slots"] >= 0
        tx = join["text"][join["slots"][present]]
        expected = fit.Readout(pack)(torch.from_numpy(pack[name])).numpy()
        np.testing.assert_allclose(off[0][present], expected[tx], atol=1e-5, rtol=0)


def test_real_control_mapping_against_independent_single_row_forward(sparse):
    grids, _, pack, training, held = sparse
    index = (1, 0, 7, 0, 1)
    join = inputs.local_join(held, "p45")
    row = join["slots"][index]
    probe, original = join["audio"][row], join["text"][row]
    read = fit.Readout(pack)
    for name, arm, view in (
        ("absolute", "absolute", "absolute"), ("constant", "absolute", "constant"),
        ("neutral", "absolute", "neutral"), ("constant_fit", "constant", "constant"),
        ("shuffled", "shuffled", "absolute"), ("relative", "relative", "relative"),
        ("relative_foreign", "relative", "foreign_relative"),
        ("foreign_relative", "foreign_relative", "foreign_relative"),
        ("words_swapped", "absolute", "absolute"),
    ):
        text = join["words_swapped"][row] if name == "words_swapped" else original
        acoustic, ok = held.arm(view, training=training)
        assert ok[probe]
        model = model_for(arm, fit.SEEDS[2])
        hidden = torch.from_numpy(pack["p45"][[text]])
        value = read(model(hidden, torch.from_numpy(acoustic[[probe]])))[0]
        assert float(value) == pytest.approx(grids["p45"][name]["margins"][(2, *index)], abs=0.002)
    abs_margin = grids["p45"]["absolute"]["margins"]
    assert np.array_equal(abs_margin[..., ::-1], grids["p45"]["exchange"]["margins"])
    assert not np.array_equal(abs_margin, grids["p45"]["off"]["margins"])


def test_prior_comparisons_never_repair_missing_history_with_current():
    held = bank(skip={("a2", "ITS", "SAD")})
    for name in ("relative", "foreign_relative"):
        values, valid = fit.acoustic(held, name, example())
        assert not valid.any() and not values.any()
    assert held.arm("absolute")[1].all()
    assert held.arm("prior_only")[1].sum() == 4


def test_unexpected_join_or_wrong_cohort_rejected_before_prediction():
    torch.set_num_threads(1)
    held, training = bank(), example()
    join = inputs.local_join(held, "p45")
    for k in ("target", "shuffled", "reference"):
        with patch.object(inputs, "local_join", return_value=join | {k: None}), pytest.raises(ValueError):
            capture._join(held, "p45")
    for k in ("audio", "text", "words_swapped", "slots"):
        damaged = join[k].copy()
        damaged.flat[0] = -1
        with patch.object(inputs, "local_join", return_value=join | {k: damaged}), pytest.raises(ValueError):
            capture._join(held, "p45")
    for k in ("audio", "text", "words_swapped"):
        changed = np.roll(join[k], 1)
        with patch.object(inputs, "local_join", return_value=join | {k: changed}), pytest.raises(ValueError):
            capture._join(held, "p45")
    with pytest.raises(ValueError):
        capture.replay(export_pack(), training, training, model_for)
    with pytest.raises(ValueError):
        capture.replay(export_pack(), training, held, lambda arm, seed: ToneAdapter(1024))


def test_mismatched_controls_and_unavailable_values_fail_closed(sparse):
    grids = sparse[0]
    for name in ("exchange", "other_actor", "other_words", "off", "constant", "neutral", "prior_only"):
        changed = copy.deepcopy(grids)
        loc = (1, 1, 0, 0, 1, 0)
        changed["p45"][name]["margins"][loc] += 2.0
        with pytest.raises(ValueError):
            capture.validate(changed, 2)
    for field, value in (("margins", np.nan), ("margins", 1), ("available", True)):
        changed = copy.deepcopy(grids)
        changed["novel"]["hard"][field].flat[0] = value
        with pytest.raises(ValueError):
            capture.validate(changed, 2)
    changed = copy.deepcopy(grids)
    changed["p45"]["shuffled"]["labels"] = np.ones(3)
    with pytest.raises(ValueError):
        capture.validate(changed, 2)


def synthetic_grids():
    rng = np.random.default_rng(492)
    result = {}
    for panel, blocks in (("p45", 1), ("novel", 4)):
        shape = (18, blocks, 21, 2, 2)
        base = rng.standard_normal((3, *shape)).astype(np.float32)
        arrays = {}
        for key in capture.ARMS:
            x = base.copy()
            if key in ("off", "constant", "neutral", "constant_fit", "prior_only"):
                x[..., 1] = x[..., 0]
            if key == "off":
                x[1:] = x[:1]
            if key == "other_actor":
                x = np.roll(base, -1, axis=1)
            if key == "exchange":
                x = base[..., ::-1].copy()
            if key == "other_words":
                x = base[..., ::-1, :].copy()
            arrays[key] = {"margins": x, "available": np.ones(shape, bool)}
        result[panel] = arrays
    return result


def test_only_a_bound_complete_capture_can_be_reopened(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    path = folder / "panel.npz"
    monkeypatch.setattr(capture, "ARTIFACT", path)
    grids = synthetic_grids()
    arrays = {k: grids[p][a][f] for k, (p, a, f) in capture.fields().items()}
    meta = {
        "source": {"test": 1}, "arrays": fit.fingerprint(arrays), "panels": capture.summary(grids),
        "joins": {"p45": "test", "novel": "test"}, "held_coverage": {"actors": 18, "probes": 72},
        "seconds": 1, "process_peak_rss_bytes": 1000,
    }
    fit.save_once(path, arrays, meta)
    record, loaded = capture.read(meta["source"])
    assert loaded["novel"]["absolute"]["margins"].shape == (3, 18, 4, 21, 2, 2)
    assert capture.summary(loaded)["p45"]["slots"] == 1512
    with pytest.raises(ValueError):
        capture.read({"test": 0})
    with (
        patch.object(capture, "committed", return_value=record),
        patch.object(capture, "signature", return_value=meta["source"]),
        patch.object(fit, "frozen", return_value={}),
        patch.object(inputs, "load_bank", side_effect=AssertionError),
        patch.object(fit, "exported", side_effect=AssertionError),
    ):
        replayed = capture.frozen()
        assert capture.summary(replayed) == meta["panels"]
        with path.open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError):
            capture.frozen()


def test_capture_waits_for_committed_fit_before_touching_held_bank(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "PRED", tmp_path / "new.json")
    with (
        patch.object(fit, "frozen", side_effect=ValueError("unsealed")),
        patch.object(inputs, "load_bank", side_effect=AssertionError),
        patch.object(fit, "exported", side_effect=AssertionError),
        pytest.raises(ValueError, match="unsealed"),
    ):
        capture.main(["--capture"])
