import json
from itertools import product

import numpy as np
import pytest

from scripts import v6_conditioned_act as reader
from scripts import v6_conditioned_act_data as language
from scripts import v6_conditioned_act_replay as replay
from scripts import v6_conditioned_act_run as run
from scripts import v6_conditioned_act_score as grade
from scripts import v6_reasoning_acts_inputs as inputs
from scripts import v6_reasoning_acts_panel as panel
from scripts import v6_reasoning_acts_replay as previous_replay
from scripts import v6_reasoning_acts_score as previous
from scripts import v6_reasoning_acts_text as public


def examples(pair):
    texts, labels = [], []
    for reverse, side, query in product(range(2), repeat=3):
        orientation = ("sunward", "moonward")[reverse]
        left, right = pair[side], pair[1 - side]
        history = f"{orientation}! {left} drifts east. {right} drifts west."
        texts.append((("user", history), ("assistant", "moonward"), ("user", pair[query])))
        labels.append([3, int((query == side) ^ reverse), 2])
    return texts, np.asarray(labels)


def test_reader_learns_interaction_and_relabeling_without_phrase_lookup():
    x1, y1 = examples(("Rose quartz", "River stone"))
    x2, y2 = examples(("Blue field", "Dust road"))
    x, y = x1 + x2, np.concatenate((y1, y2))
    unseen, targets = examples(("Silver bridge", "Paper cloud"))
    state = reader.fit(x, y)
    predictions = reader.predict(state, unseen)
    np.testing.assert_array_equal(reader.choose(predictions["product"]), targets)
    for arm in ("additive", "history_only", "local_only"):
        assert (reader.choose(predictions[arm])[:, 1] != targets[:, 1]).any()
    perm = np.array([2, 3, 1, 0])
    changed = reader.predict(reader.fit(x, perm[y]), unseen)
    np.testing.assert_array_equal(reader.choose(changed["product"]), perm[targets])
    for row, expected in zip(unseen, predictions["product"], strict=True):
        altered = (row[0], ("assistant", "drifts east"), row[-1])
        np.testing.assert_allclose(reader.predict(state, [altered])["product"][0], expected, rtol=1e-12)
    with pytest.raises(ValueError):
        reader.fit(x, y[:, :2])
    with pytest.raises(ValueError):
        reader.fit(x[:1], y[:1])


def test_marginal_can_disagree_with_hard_and_preserves_missing_and_ties():
    conditional = np.array([
        [[0.51, 0.49, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        [[0, 0, 1, 0]] * 3,
        [[0.5, 0.5, 0, 0]] * 3,
    ])
    posterior = np.array([[0.51, 0.49, 0], [0.5, 0.5, 0], [0, 0, 0]])
    np.testing.assert_array_equal(reader.route(conditional, posterior), [[1, 2, -1], [1, 2, -1], [-2, -2, -2]])
    np.testing.assert_array_equal(
        reader.route(conditional, posterior, hard=True), [[0, 2, -1], [-1, -1, -1], [-2, -2, -2]]
    )
    assert reader.choose(np.array([[0.5, 0.5 - 1e-11, 0, 0]]))[0] == -1
    with pytest.raises(ValueError):
        reader.route(conditional, posterior + 0.01)
    with pytest.raises(ValueError):
        reader.route(conditional, posterior * np.nan)
    with pytest.raises(ValueError):
        reader.route(conditional[:, :2], posterior)


@pytest.fixture
def synthetic(monkeypatch):
    spec = panel.protocol()
    pairs = (
        ("Blue bird", "White stone"), ("Spring breeze", "Summer rain"), ("Wood chair", "Pearl ring"),
        ("Cloud shadow", "Pink crystal"), ("Apple tree", "Glass tower"),
    )
    spec["language"]["glosses"] = [line for pair in pairs for line in pair]
    spec["split"]["held"].update(start=210, stop=212, rows=24, triplets=8)
    spec["evaluation"]["draws"] = 47
    monkeypatch.setattr(public, "PAIRS", pairs)
    for module in (language, panel, grade, previous, previous_replay, inputs):
        monkeypatch.setattr(module, "protocol", lambda: spec)
    return spec


def test_training_without_public_panel_and_prediction_without_keys(synthetic, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Forbidden before committed prediction")

    with monkeypatch.context() as isolated:
        isolated.setattr(public, "public_prompts", forbidden)
        isolated.setattr(run, "frozen", forbidden)
        isolated.setattr(run, "references", forbidden)
        isolated.setattr(run, "archive", lambda *args: "synthetic")
        report = run.execute("fit", None, {}, {}, {})
        assert report["diagnostics"]["leave_pair_out"]["product"]["n"] == 432
    model, _ = language.train()
    monkeypatch.setattr(panel, "parse", forbidden)
    monkeypatch.setattr(grade, "panel", forbidden)
    monkeypatch.setattr(language, "training_examples", forbidden)
    monkeypatch.setattr(run, "references", forbidden)
    blind = {"id": np.zeros((1, 32), np.uint8), "full": np.eye(3, dtype=np.float32)[:1]}
    blind["light"] = blind["full"]
    blind["unexpected"] = object()
    predicted = run.predict(model, blind)
    assert predicted["marginal"].shape == (1, 96)
    with pytest.raises(ValueError):
        language.counterparts(language.held_texts()[1:])


def sample(spec):
    rng = np.random.default_rng(12)
    n = 24
    perm = rng.permutation(n)
    ids = rng.integers(0, 256, (n, 32), dtype=np.uint8)
    acts = np.tile(np.arange(3, dtype=np.uint8), 8)
    key = {
        "id": ids[::-1], "act": acts[::-1], "bank_id": ids[perm],
        "actor": np.repeat(np.array([210, 211], np.int32), 12)[perm],
        "phrase": np.tile(np.repeat(np.arange(7, 11, dtype=np.uint8), 3), 2)[perm],
        "valid": perm >= 3, "native": perm >= 6,
    }
    data = grade.Joined(key, ids[perm])
    blind = {"id": ids[perm]}
    for name in (*spec["adapter"]["fits"], "reversed_deltas", "opposite_gloss"):
        blind[name] = rng.normal(size=(3, n, 24, 4)).astype(np.float32)
    blind["text"].fill(0)
    blind["native_text"] = np.zeros((n, 24, 4), np.float32)
    blind["cyclic_audio"] = blind["continuous"][:, data.donors()]
    blind["full"] = np.eye(3, dtype=np.float32)[acts[perm]]
    blind["full"][~key["valid"]] = 0
    blind["light"] = blind["full"][:, [1, 2, 0]]
    return data, blind, key


def test_paired_replay_with_reordered_keys_and_incomplete_triplets(synthetic):
    data, blind, key = sample(synthetic)
    reference = previous.score(data, blind, data.acts, key["native"])
    assert previous_replay.reconcile(blind, key, reference)["verified"]
    model, _ = language.train()
    predicted = run.predict(model, blind)
    masks = {"full": [2, 8, 32, 576], "complete": [2, 7, 28, 504], "native_complete": [2, 6, 24, 432]}
    plan = {"grading": {"masks": masks, "mask_fields": ["actors", "triplets", "groups", "actions"]}}
    results = grade.score(data, blind, predicted, reference, plan)
    full = results["panels"]["full"]
    assert full["metrics"]["marginal"] == reference["full"]["metrics"]["parsed_full"]
    assert full["metrics"]["marginal"]["strict4"]["correct"] == 28
    assert full["metrics"]["marginal"]["missing"] == 72
    assert full["metrics"]["no_audio"]["strict4"]["correct"] == 0
    assert full["paired"]["marginal"]["opposite_query"]["wins"] == 28
    assert full["paired"]["hard_route"]["marginal"]["losses"] == 0
    assert replay.reconcile(blind, key, predicted, results)["arms"] == 27
    full["paired"]["marginal"]["parsed_full"]["wins"] += 1
    with pytest.raises(ValueError, match="wins"):
        replay.reconcile(blind, key, predicted, results)
    predicted["text_id"] = predicted["text_id"][::-1]
    with pytest.raises(ValueError, match="order"):
        grade.score(data, blind, predicted, reference, plan)


def test_commit_boundary_and_source_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "PLAN", tmp_path / "conditioned_act_plan.json")
    monkeypatch.setattr(run.store, "committed", run.store.sha)
    with pytest.raises(FileNotFoundError):
        run.chain("predict", {})
    receipt = {"binding": {"receipts": {}}, "study": "P60", "stage": "fit", "promotion": False, "deployment": False}
    run.receipt("fit").write_text(json.dumps(receipt))
    binding, records = run.chain("predict", {})
    assert set(binding["receipts"]) == set(records) == {"fit"}
    with pytest.raises(ValueError, match="chain"):
        run.chain("predict", {"numpy": "changed"})
    with pytest.raises(FileNotFoundError):
        run.chain("score", {})
