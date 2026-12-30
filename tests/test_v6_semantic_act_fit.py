from __future__ import annotations

import json
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from scripts import v6_conditioned_act as p60
from scripts import v6_semantic_act as reader
from scripts import v6_semantic_act_data as data
from scripts import v6_semantic_act_fit as fit
from scripts import v6_semantic_act_run as run


BASE = data.Style(
    "Start here.",
    ("Request one.", "Request two.", "Request one. Cancel both."),
    ('"{}" passed both.', '"{}" failed one.', '"{}" failed two.'),
    False,
)


def source():
    pairs = (("Amber hill", "Red river"), ("Pink tree", "Blue train"), ("Green cloud", "White snow"))
    messages, targets, groups = [], [], []
    for pair, lines in enumerate(pairs):
        for missing, ready, backward, mode, asked in product(range(2), range(2), range(2), range(3), range(2)):
            facts = [BASE.facts[0 if i == ready else missing + 1].format(line) for i, line in enumerate(lines)]
            if backward:
                facts.reverse()
            history = " ".join((BASE.context, BASE.requests[mode], *facts))
            messages.append((("system", "Test"), ("user", history), ("assistant", "Ready"), ("user", lines[asked])))
            targets.append((3, 3, 3) if mode == 2 else (3, 2 if (asked == ready) == (mode == 0) else 0, 1))
            groups.append(pair)
    return tuple(messages), np.asarray(targets), np.asarray(groups)


@pytest.fixture(scope="module")
def panel():
    return data.make_panel(source(), BASE)


def test_only_original_grid_supplies_supervision(monkeypatch, panel):
    seed = source()
    lang = {
        "preference": BASE.context, "direct": BASE.requests[0], "negated": BASE.requests[1],
        "override": "Cancel both.", "facts": dict(zip(("ready", "approval", "review"), BASE.facts, strict=True)),
    }
    monkeypatch.setattr(data.original, "training_examples", lambda: seed)
    monkeypatch.setattr(data.original, "protocol", lambda: {"language": lang})
    monkeypatch.setattr(data.original, "held_texts", lambda: pytest.fail("Only training is in scope"))
    rebuilt = data.training()
    assert rebuilt.messages == panel.messages and rebuilt.messages[:144] == seed[0]
    assert len(set(rebuilt.messages)) == 5328
    assert np.array_equal(rebuilt.actions, np.tile(seed[1], (37, 1)))
    for variant in range(37):
        assert [item[-1] for item in rebuilt.messages[variant * 144:(variant + 1) * 144]] == [item[-1] for item in seed[0]]
    with pytest.raises(ValueError, match="reconstruct"):
        data.make_panel(seed, replace(BASE, context="Different."))
    broken = seed[2].copy()
    broken[0] = 2
    with pytest.raises(ValueError, match="Overlapping source phrase pairs"):
        data.make_panel((seed[0], seed[1], broken), BASE)


def test_every_joint_fold_excludes_both_roles_and_both_phrases(panel):
    banks, splits, audits = fit.partition(panel)
    assert tuple(map(len, banks)) == (3, 3)
    assert len(splits) == len(audits) == 66
    assignments = np.zeros(len(panel.messages), int)
    for (pair, train, held), check in zip(splits, audits, strict=True):
        assert (panel.pair[held] == pair).all() and not (panel.pair[train] == pair).any()
        assert check["train"] == train.sum() and check["held"] == held.sum()
        styles = (set(panel.instruction[held]) | set(panel.fact[held])) - {0}
        assert not styles.intersection(set(panel.instruction[train]) | set(panel.fact[train]))
        assert sorted(styles) == check["excluded_styles"]
        assert (train & panel.base).sum() == 96
        assignments[held] += 1
    assert (assignments == 1).all()
    bad = panel.instruction.copy()
    bad[-1] = 0
    with pytest.raises(ValueError):
        list(data.folds(replace(panel, instruction=bad)))


def _mock_head(x, y, mass, *, product=True):
    assert len(x) == len(y) == len(mass)
    width = (1 + reader.WIDTH) ** 2 if product else 1 + 2 * reader.WIDTH
    weights = np.zeros((width, 12), np.float64)
    weights[0] = np.average(np.eye(4)[y].reshape(len(x), 12), axis=0, weights=mass)
    weights[1, 0] = 0.25
    weights[-1, 1] = 0.5
    return {"mean": x.mean(0), "scale": np.ones((2, reader.WIDTH)), "weight": weights}


def _mock_encoder(unit, references):
    return np.array([[(len(unit) + i * len(ref)) % 13 / 13 for i in range(3)] for ref in references])


def _state(panel):
    bank = reader.references(panel.messages[:144])
    state = {"references": reader.pack_banks(bank)}
    n = 144
    baseline = p60.fit(panel.messages[:n], panel.actions[:n])
    for arm in reader.ARMS:
        head = baseline if arm == "p60" else _mock_head(
            np.zeros((n, 2, reader.WIDTH)), panel.actions[:n], np.ones(n), product=arm != "additive"
        )
        state.update({arm + "." + name: value for name, value in head.items()})
    return state


def test_single_dialogue_api_matches_all_arms_and_frozen_route(panel, monkeypatch):
    state = _state(panel)
    monkeypatch.setattr(reader, "default_encoder", lambda: _mock_encoder)
    msg = panel.messages[0]
    first = reader.predict(state, msg)
    assert first.dtype == np.float64 and first.shape == (3, 4)
    assert np.isfinite(first).all() and np.allclose(first.sum(axis=1), 1)
    arms = reader.predict_all(state, msg, _mock_encoder)
    assert set(arms) == set(reader.ARMS) and np.array_equal(first, arms["semantic"])
    expected = p60.predict(p60.fit(panel.messages[:144], panel.actions[:144]), [msg])["product"][0]
    assert np.array_equal(arms["p60"], expected)
    modified = (msg[0], ("user", msg[1][1].replace('"', "")), msg[2], msg[3])
    assert np.array_equal(first, reader.predict(state, modified))
    actions = p60.route(first[None], np.vstack((np.eye(3), np.zeros(3))))
    assert np.array_equal(actions[:3, 0], p60.choose(first)) and actions[3, 0] == -2
    for other in panel.messages[12:15]:
        reader.predict(state, other)
    assert np.array_equal(first, reader.predict(state, msg))


def test_fold_dispatch_and_mass_with_mocked_solver_and_no_model(panel, monkeypatch):
    counts = []

    def capture(x, y, mass, *, product=True):
        counts.append((len(x), mass.sum(), product))
        return _mock_head(x, y, mass, product=product)

    monkeypatch.setattr(fit, "rss", lambda: 1)
    monkeypatch.setattr(reader, "fit_head", capture)
    state, oof = fit.fit(panel, _mock_encoder)
    assert len(counts) == 66 * 3 + 3 + 4
    assert sum(not product for _, _, product in counts) == 67
    for n, total, _ in counts:
        expected = n if n <= 144 else 288 if n == len(panel.messages) else 192
        assert total == pytest.approx(expected)
    assert all(np.isfinite(v).all() and v.shape == (5328, 3, 4) for v in oof.values())
    assert reader.predict(state, panel.messages[-1], _mock_encoder).shape == (3, 4)


def test_training_audit_does_not_drop_wrong_or_tied_pairs(panel):
    state = _state(panel)
    oof = {name: np.eye(4)[panel.actions] for name in reader.ARMS}
    oof["semantic"][0, 1] = 0.25
    audit = fit.audit(panel, state, oof)
    correct = audit["paired"]["all"]["original_only"]
    treated = audit["paired"]["all"]["semantic"]
    assert correct["six_correct"] == 2664 and correct["correct"] == 15984
    assert treated["ties"] == 1 and treated["tables"] == 5327 and treated["six_correct"] == 2663
    assert treated["both_correct_change"] == correct["both_correct_change"] - 1
    assert audit["paired"]["original"]["semantic"]["ties"] == 1
    assert audit["paired"]["augmented"]["semantic"]["ties"] == 0
    assert audit["interventions"]["original"]["semantic"] == {
        "sets": 24, "four_questions": 23, "six_override": 24, "all_eighteen": 23,
    }
    assert audit["interventions"]["augmented"]["semantic"]["all_eighteen"] == 864
    broken = panel.intervention.copy()
    broken[0] += 1
    with pytest.raises(ValueError, match="polarity"):
        fit._interventions(replace(panel, intervention=broken), oof, {})
    assert json.loads(json.dumps(audit, allow_nan=False)) == audit
    with pytest.raises(ValueError):
        fit.validate(state | {"extra": np.ones(1)}, oof, 5328)
    with pytest.raises(ValueError):
        fit.validate(state | {"semantic.scale": np.zeros((2, reader.WIDTH))}, oof, 5328)
    oof["semantic"][1, 2] = 0
    with pytest.raises(ValueError, match="distribution"):
        fit.validate(state, oof, 5328)


@pytest.mark.parametrize("flags", [("--verify",), ("--verify", "fit")])
def test_fit_replay_cli_is_the_only_verification_mode(flags, monkeypatch, capsys):
    monkeypatch.setattr(run.sys, "argv", ["p70", *flags])
    monkeypatch.setattr(run, "verify", lambda: {"state": "fixture"})
    monkeypatch.setattr(run.nli, "rss", lambda: 1024)
    run.main()
    result = json.loads(capsys.readouterr().out)
    assert result["stage"] == "verify" and result["result"] == {"state": "fixture"}


def test_immutable_fit_seal_and_exact_replay_on_fake_assets(tmp_path, panel, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(run.store, "PRIVATE", root)
    monkeypatch.setattr(run, "ARCHIVE", root / "fit.npz")
    monkeypatch.setattr(run, "RECEIPT", root / "fit.json")
    binding = {"source": "fixture"}
    monkeypatch.setattr(run, "registration", lambda: dict(binding))
    monkeypatch.setattr(run.data, "training", lambda: panel)
    monkeypatch.setattr(run.nli, "rss", lambda: 1024)
    locked = set()

    def committed(path):
        if path not in locked:
            raise ValueError("Not committed")
        return run.store.sha(path)

    monkeypatch.setattr(run.store, "committed", committed)
    state = _state(panel)
    oof = {name: np.eye(4)[panel.actions] for name in reader.ARMS}
    arrays = run._pack(state, oof)
    audit = fit.audit(panel, state, oof)
    cost = {
        "seconds": 1.0, "peak_rss_bytes": 4096, "cold_ns": [100] * 12, "warm_ns": [50] * 12,
        "encoder": {"hits": 3, "batches": 4, "pairs": 12, "padded_tokens": 100, "load_ns": 2, "compute_ns": 8},
    }
    monkeypatch.setattr(run, "_compute", lambda: (arrays, audit, cost))
    run.fit()
    with pytest.raises(FileExistsError):
        run.fit()
    binding["source"] = "other"
    with pytest.raises(ValueError):
        run.seal()
    assert not run.RECEIPT.exists()
    binding["source"] = "fixture"
    sealed = run.seal()
    assert sealed["training_only"] == audit and not sealed["promotion"] and not sealed["deployment"]
    with pytest.raises(FileExistsError):
        run.seal()
    with pytest.raises(ValueError, match="Not committed"):
        run.load()
    locked.add(run.RECEIPT)
    assert set(run.load()) == set(state)
    assert run.verify()["oof"] == audit["oof"]
    arrays["semantic.weight"][0, 0] += 1
    with pytest.raises(ValueError, match="replay"):
        run.verify()
    run.ARCHIVE.write_bytes(run.ARCHIVE.read_bytes() + b"unexpected")
    with pytest.raises(ValueError, match="hash"):
        run.load()
