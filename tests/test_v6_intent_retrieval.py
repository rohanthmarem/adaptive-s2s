from __future__ import annotations

import sys

import numpy as np
import pytest

from scripts import v6_intent_retrieval as model
from scripts import v6_intent_retrieval_run as run
from scripts import v6_support_act as prior
from scripts import v6_support_act_fit as training
from tests.test_v6_support_act import Toy, toy


def dense(unit):
    j = {"ping.": 0, "pong.": 1, "stop.": 2}.get(unit, 3)
    return np.eye(4, 384)[j]


def make_reader():
    panel = toy()
    supervision = training.supervision(panel)
    key = model.Keys(Toy(), dense)
    base, _ = training.subset(
        panel,
        supervision,
        np.ones(len(panel.messages), bool),
        (key.semantic, key.lexical),
    )
    tags = training.units(supervision.contrasts, set(panel.intervention))
    bank = key.bank(tags)
    return panel, model.Reader(base, bank, 0, key)


def test_registration():
    spec, binding = run.preflight()
    assert spec["study"] == "P81"
    assert spec["deployment"] is spec["promotion"] is False
    assert binding["receipts"] == {}
    assert len(model.OPTIONS) == 18


def test_similarity_and_role_competition():
    keys = model.Keys(Toy(), dense)
    bank = keys.bank({"ping.": 0, "pong.": 1, "stop.": 2, "stuff.": 3})
    for unit, expected in ((("ping.",), -1), (("stop.",), 1), (("stop.", "ping."), 0)):
        scores = model.margins(bank, keys.encode(unit))
        index = model.OPTIONS.index((1.0, 0.0, 0.04))
        assert scores[index] == pytest.approx(expected + 0.04)
        assert np.isfinite(scores).all()
    np.testing.assert_array_equal(bank["role"], [0, 0, 1, 2])
    assert sorted(bank["shuffled"]) == sorted(bank["role"])


def test_normalization_and_zero_rows():
    x = np.array([[0.0, 0.0], [3.0, 4.0]])
    np.testing.assert_allclose(model.normalize(x), [[0, 0], [0.6, 0.8]])
    with pytest.raises(ValueError):
        model.normalize(np.array([[np.nan, 0.0]]))


@pytest.mark.parametrize(
    "tags", [{}, {"ping.": 1, "pong.": 3}, {"a.": 0, "b.": 2, "c.": 4}]
)
def test_missing_class_or_invalid_label(tags):
    with pytest.raises(ValueError):
        model.Keys(Toy(), dense).bank(tags)


def test_calibration_ignores_rank_and_finds_lower_log_loss():
    grid = np.full((4, len(model.OPTIONS)), 0.05)
    y = np.array([False, True, False, True])
    grid[:, 1:3] = np.where(y, 0.05, -0.05)[:, None]
    index, loss = model.choose(grid, y)
    assert index == 1
    assert loss[1] == pytest.approx(np.logaddexp(0, -1.25))
    with pytest.raises(ValueError):
        model.choose(grid, np.ones(4, bool))
    grid[0, 2] = np.nan
    with pytest.raises(ValueError):
        model.choose(grid, y)


def test_only_override_changes_on_raw_messages():
    panel, reader = make_reader()
    seen = set()
    for messages, mode in zip(panel.messages, panel.mode, strict=True):
        before = prior.read(reader.base, messages, reader.keys.semantic)
        now, tables = reader.all(messages)
        np.testing.assert_array_equal(now.facts, before.facts)
        np.testing.assert_allclose(
            now.mode[:2] / now.mode[:2].sum(), before.mode[:2] / before.mode[:2].sum()
        )
        assert set(tables) == set(prior.ARMS)
        assert (now.mode[2] > 0.5) == (mode == 2)
        np.testing.assert_allclose(now.scores(reader.base), tables["factor"])
        np.testing.assert_allclose(reader.predict(messages), tables["factor"])
        seen.add(int(mode))
    assert seen == {0, 1, 2}


def test_adding_irrelevant_history_cannot_amplify_a_single_match():
    panel, reader = make_reader()
    example = panel.messages[0]
    repeated = (example[0], ("user", "Background. " * 10 + example[1][1]), *example[2:])
    assert reader.all(example)[0].mode[2] == reader.all(repeated)[0].mode[2]
    unknown = (*example[:-1], ("user", "outside"))
    main, tables = reader.all(unknown)
    assert not main.available
    assert all(
        np.array_equal(table, np.full((3, 4), 0.25)) for table in tables.values()
    )


def test_blind_routing_matches_raw_metadata(monkeypatch):
    panel, reader = make_reader()
    from scripts import v6_semantic_transfer as reference

    for key in reference.KEYS:
        monkeypatch.delitem(sys.modules, key, raising=False)
    rows = panel.messages[:6]
    hashes = run.parent.language.identities(rows)
    audio = np.vstack([np.eye(3), [0.5, 0.5, 0], [0, 0, 0]]).astype(np.float32)
    blind = {
        "id": np.arange(160, dtype=np.uint8).reshape(5, 32),
        "full": audio,
        "light": audio,
    }
    values = run.forecast(rows, hashes, blind, reader, 2)
    for key in prior.ARMS:
        for route in run.parent.ROUTES:
            assert (values[f"{key}.{route}"][-1] == -2).all()
        assert (values[f"{key}.hard_route"][-2] == -1).all()
    with pytest.raises(ValueError):
        run.forecast(rows, hashes[::-1], blind, reader, 2)
    monkeypatch.setitem(sys.modules, run.parent._blind().KEYS[0], object())
    with pytest.raises(ValueError, match="keys"):
        run.forecast(rows, hashes, blind, reader, 2)


def test_no_silent_archive_change(tmp_path, monkeypatch):
    monkeypatch.setattr(run.store, "PRIVATE", tmp_path)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    state = {"x": np.arange(8)}
    context = {"trial": 1}
    a = run.archive("fit", state, context)
    assert run.archive("fit", state, context, a) == a
    with pytest.raises((ValueError, FileExistsError)):
        run.archive("fit", {"x": state["x"] + 1}, context, a)
    with pytest.raises(ValueError):
        run.sealed("fit", {"binding": {"trial": 2}, "archives": {"fit": a}})


def test_identity_rejects_fact_drift():
    original = {
        k: np.arange(3)
        for k in ("id", "text_id", "facts", "available", "lexical.conditional")
    }
    run.match(original, original)
    for name in original:
        with pytest.raises(ValueError):
            run.match(original, original | {name: original[name][::-1]})
