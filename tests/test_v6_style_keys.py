from __future__ import annotations

import csv
import io
from dataclasses import replace

import numpy as np
import pytest

from scripts import reasoning_styletalk_release as release
from scripts import v6_style_keys as model
from scripts import v6_style_keys_data as data
from scripts import v6_style_keys_run as run
from scripts import v6_style_keys_score as scores
from scripts.reasoning_direct_store import digest, file_hash, save
from scripts.reasoning_styletalk_audio import key_for
from scripts.reasoning_styletalk_model import Words, features


def sample(*, lock=False):
    rows = [
        ("visit", "I can stay", "The new chair"),
        ("visit", "I can stay", "Let's stop here"),
        ("room", "The NEW chair!", "Connection"),
        ("network", "Connection?", "Here is a code"),
        ("train", "Today is nice", "Want to walk"),
        ("trip", "The bus is coming", "Then let's run"),
        ("trip", "The bus is coming", "There is time"),
        ("ride", "Want to bike", "I brought a helmet"),
    ]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow((*release.FIELDS, *release.STYLES))
    records, bank = {}, {}
    for i, (group, sentence, reply) in enumerate(rows):
        path = f"current/{i}.wav"
        tag = "sealed" if lock and group in ("visit", "trip") else ("sad", "cheerful")[i % 2]
        writer.writerow((group, f"A (neutral): Previous {group}", "B [fast]: " + sentence, "A: " + reply,
                         path, f"response/{i}.wav", tag, "normal", "quiet", "forbidden", "forbidden", "forbidden"))
        key = key_for(path)
        records[key] = {"sha256": digest(i)}
        bank[key] = np.full(data.WIDTH, i + 1.0)
    return buffer.getvalue().encode(), records, bank, list(records)


def test_transitive_links_and_custody():
    payload, records, bank, keys = sample(lock=True)
    train, blind, audit, truth = data.split(payload, records, bank, [keys[3]])
    assert truth is None
    assert audit["crossings"] == 0 and audit["training_rows"] == 2
    assert audit["prior_overlap"] == 0 and audit["expanded_overlap"] == 1
    assert audit["pilot_components_touched_dyads"] == 1 and audit["singleton_rows_purged_for_dyads"] == 2
    assert set(train.replies) == {"Want to walk", "I brought a helmet"}
    assert not hasattr(blind, "pairs") and not hasattr(blind, "styles") and not hasattr(blind, "replies")
    for queries in (train.queries, blind):
        for words in queries.words:
            assert ("A", "previous") in features(words)
            assert ("C", words.current.split()[0].casefold()) in features(words)
            assert "neutral" not in words.history and "fast" not in words.current
    unlocked = sample()[0]
    again, held, counts, answers = data.split(unlocked, records, bank, [keys[3]], reveal=True)
    assert counts == audit and train.roots == again.roots and answers.ids == blind.ids
    assert run.numeric_digest(run.serialize(held)) == run.numeric_digest(run.serialize(blind))
    assert run.numeric_digest(run.serialize_training(again)) == run.numeric_digest(run.serialize_training(train))
    assert not (set(answers.roots) & set(train.roots))
    for i, j in answers.pairs:
        assert held.words[i] == held.words[j] and answers.styles[i, 0] != answers.styles[j, 0]


@pytest.mark.parametrize("collision", ["pcm", "pooled", "surface"])
def test_duplicate_quarantines_entire_dyad(collision):
    payload, records, bank, keys = sample()
    left, right = keys[6], keys[7]
    if collision == "pcm":
        records[right] = dict(records[left])
        del bank[left], bank[right]
    else:
        region = data.POOLED if collision == "pooled" else data.SURFACE
        bank[right][region] = bank[left][region]
    train, held, counts, answers = data.split(payload, records, bank, [], reveal=True)
    assert len(train.replies) == 1 and counts["dyads"] == 2 and counts["usable_dyads"] == 1
    assert counts["blocked_by_reason"]["duplicate_" + collision] == 2
    assert not held.audio[~held.valid].any()
    assert sorted(held.valid[answers.pairs].sum(axis=1)) == [0, 2]


def cached():
    table = {digest(i): dict(rate=16000, width=2, channels=1, sha256=digest([i]), frames=n)
             for i, n in enumerate((3839, 3840, 3843))}
    keys, _, _ = data.layout(table)
    ticks, tails = np.divmod([table[k]["frames"] for k in keys], 1280)
    low = np.column_stack([ticks, np.zeros((3, 8))])
    widths = {"timing": 1, "pitch_level_clock": 9, "contour": 16, "pooled": 640, "causal42": 84, "static32": 32}
    arrays = {name: np.zeros((3, width), float) for name, width in widths.items()}
    arrays.update(keys=np.asarray(keys, dtype="S64"), ticks=ticks, tails=tails, timing=ticks[:, None].copy(),
                  pitch_level_clock=low, contour=np.column_stack((low, np.ones((3, 6)), np.log(ticks))))
    spec = {
        "split": {"raw_rows": 3, "repeated_rows": 0, "unique_pcm_cached": 3},
        "assets": {"ordered_keys": digest(keys), "ticks": 8, "tail_samples": 1282, "widths": widths},
    }
    return table, arrays, spec


def test_clock_and_pooled_layout():
    records, arrays, spec = cached()
    arrays["pooled"][:, 320] = 7
    arrays["causal42"][:, -1] = 11
    arrays["static32"][:] = 81
    bank = data.cache(records, arrays, spec)
    values = np.asarray(list(bank.values()))
    np.testing.assert_allclose(values[:, 0], np.log([2, 3, 3]))
    assert values.shape == (3, 739) and np.all(values[:, 335] == 7)
    assert np.all(values[:, 9:15] == 1) and np.all(values[:, -1] == 11)
    assert not (values == 81).any() and np.array_equal(values[1], values[2])


@pytest.mark.parametrize("field", ["keys", "tails", "ticks", "timing", "contour", "pooled", "pitch_level_clock"])
def test_cache_misalignment_rejected(field):
    records, arrays, spec = cached()
    if field == "keys":
        arrays[field] = arrays[field][::-1]
    elif field == "pooled":
        arrays[field][0, 9] = np.nan
    elif field == "contour":
        arrays[field][1, -1] += 1
    else:
        arrays[field][0] += 1
    with pytest.raises(ValueError):
        data.cache(records, arrays, spec)


def exercise():
    rng = np.random.default_rng(429)
    n = 150
    choice = np.arange(n) % 2
    voices = rng.normal(size=(n, data.WIDTH))
    voices[:, 0] = choice
    words = tuple(Words(f"A: new room {i % 11}", f"can we talk at {i % 7}") for i in range(n))
    labels = np.column_stack((choice, np.arange(n) % 3, np.arange(n) % 3))
    train = data.Training(
        data.Queries(tuple(map(str, range(n))), words, voices, np.ones(n, bool)),
        tuple(f"speaker_{i // 2}" for i in range(n)), tuple(("yes now", "please wait")[i] for i in choice), labels,
    )
    sizes = 12
    valid = np.arange(sizes) < sizes - 2
    audio = voices[:sizes].copy()
    audio[~valid] = 0
    pairs = np.arange(sizes).reshape(-1, 2)
    ids = tuple("blind_" + str(i) for i in range(sizes))
    held = data.Queries(ids, tuple(words[i // 2] for i in range(sizes)), audio, valid)
    masks = np.arange(len(pairs))
    truth = data.Answers(
        ids, tuple(f"new_{i // 2}" for i in range(sizes)), pairs, train.replies[:sizes], labels[:sizes].copy(),
        masks == 2, masks >= 2, masks == 3,
    )
    return train, held, truth


def test_oof_style_never_uses_same_component_targets():
    train, _, _ = exercise()
    fold = model.folds(train.roots)
    assert np.array_equal(fold[::2], fold[1::2])
    target = model.categorical(train.styles)
    original = model.crossfit(train.queries.audio, train.roots, target)
    changed = target.copy()
    changed[fold == 0] = 1 - changed[fold == 0]
    perturbed = model.crossfit(train.queries.audio, train.roots, changed)
    np.testing.assert_array_equal(original[fold == 0], perturbed[fold == 0])
    assert not np.allclose(original[fold != 0], perturbed[fold != 0])
    for p in np.split(original, model.CUTS, axis=1):
        np.testing.assert_allclose(p.sum(axis=1), 1)


def test_derangement_preserves_strata_and_vetoes_impossible_donors():
    roots = ("a", "a", "a", "b", "c", "c", "d", "e", "f")
    tags = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2])
    order, ok = model.derangement(roots, tags, np.ones(len(roots), bool))
    assert np.array_equal(tags[order], tags)
    assert np.flatnonzero(ok).tolist() == [4, 5, 6, 7]
    assert all(roots[i] != roots[order[i]] for i in np.flatnonzero(ok))


def test_context_and_audio_donors_exclude_transitive_relatives():
    _, blind, original = exercise()
    answers = replace(original, roots=("shared",) * 4 + original.roots[4:])
    index = np.arange(len(blind.ids))
    h = (index // 2).astype(float)[:, None]
    x = model.Keys(h, index[:, None], {"signal": index[:, None]}, blind.valid)
    rotated, contexts, counts = scores.donors(x, answers)
    assert counts.tolist() == [3, 3, 4, 4, 4, 0]
    np.testing.assert_allclose(contexts.context[:4], 3)
    assert not contexts.valid[-2:].any() and not rotated.valid[-2:].any()
    for i in np.flatnonzero(rotated.valid):
        j = rotated.blocks["signal"][i, 0]
        assert rotated.posterior[i, 0] == j
        assert answers.roots[i] != answers.roots[j] and answers.styles[i, 0] == answers.styles[j, 0]


def test_reference_vocabulary_excludes_singletons_and_held_words():
    train = ("green green!", "green red!", "blue red!")
    terms, idf = model.vocabulary(train, 2048)
    held = ("green red", "blue", "magenta")
    matrix, coverage = model.vectorize(held, terms, idf)
    np.testing.assert_allclose(np.linalg.norm(matrix.toarray(), axis=1), [1, 0, 0])
    report = scores.novelty(train, held, coverage, terms)
    assert report["words"] == 4 and report["seen_words"] == 3 and report["retained_words"] == 2
    assert coverage["empty"] == 2


def test_reference_direction_and_ties():
    pair = np.arange(8).reshape(4, 2)
    words = np.tile(np.eye(2), (4, 1))
    forecast = np.array([[1, 0], [0, 1], [3, 0], [1, 0], [1, 1], [1, 1], [1, 0], [0, 1]], float)
    mask = np.arange(8) < 6
    result = scores.evaluate(forecast, words, pair, mask)
    assert result.both.tolist() == [1, 0, 0, 0]
    assert result.metrics()["assignment"] == 2 and result.metrics()["turns"] == 3
    np.testing.assert_array_equal(result.assignment, [2, 2, 0, 0])
    swapped = scores.evaluate(forecast, words[pair[:, ::-1].ravel()], pair, mask)
    np.testing.assert_array_equal(swapped.margin, -result.margin)
    words[[0, 2]] = 0
    assert not scores.evaluate(forecast, words, pair, mask).both.any()


def test_cluster_interval_uses_complete_groups_and_weights_dyads():
    values = np.array([1, 1, -1])
    result = scores.intervals(["x", "x", "y"], {"a": values, "b": np.zeros(3)})
    assert result["a"] == {"mean": 1 / 3, "low": -1, "high": 1}
    assert result["b"] == {"mean": 0, "low": 0, "high": 0}
    same = scores.intervals(["x"] * 3, {"a": values})
    assert same["a"]["low"] == same["a"]["high"] == same["a"]["mean"] == 1 / 3


def test_fit_forecast_controls_ignore_row_order_and_candidate_set():
    train, blind, answers = exercise()
    state, audit = model.fit(train)
    assert sum(audit["fold_rows"]) == len(train.roots)
    forecasts = model.predict(state, blind)
    assert set(forecasts) == {*model.ARMS, "posterior"}
    assert not set(model.ORACLES) & set(forecasts)
    assert not forecasts["posterior"][~blind.valid].any()
    one = data.Queries(("independent",), (blind.words[3],), blind.audio[3:4], blind.valid[3:4])
    solo = model.predict(state, one)
    for arm, value in forecasts.items():
        np.testing.assert_allclose(value[3], solo[arm][0], atol=1e-11)
    with pytest.raises(ValueError, match="answer_alignment"):
        scores.score(state, train, blind, replace(answers, ids=answers.ids[::-1]), forecasts)
    report = scores.score(state, train, blind, answers, forecasts)
    assert report["inference"]["dyads"] == 6 and report["inference"]["components"] == 6
    assert report["inference"]["promotion"] is False and report["inference"]["deployment"] is False
    assert report["arms"]["full"]["eligible"] == 5
    assert report["arms"]["no_audio"]["both"] == report["arms"]["text"]["both"] == 0
    assert report["sensitivity"]["isolated_nonpilot"]["n"] == 2
    assert report["controls"]["audio_missing_pairs"] == 1 and report["controls"]["within_emotion_donor_rows"] == 10
    assert report["controls"]["other_context_donors"][4] == 5
    assert set(report["inference"]["checks"]) >= {"context_interaction", "paired_lower95_vs_soft"}
    assert "yes now" not in run.encode(report).decode()


def test_frozen_algebra_and_degenerate_directions():
    x = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    scaled = model.normalized(x, model.scale(x))
    assert not scaled[:, 1].any()
    assert not model.principal(x, 12)[:, 1:].any()
    h = np.arange(4.0)[:, None]
    z = model.product(h, scaled)
    np.testing.assert_array_equal(z[:, :2], scaled)
    np.testing.assert_array_equal(z[:, 2:], 0.5 * scaled * h)
    np.testing.assert_array_equal(model.product(h, scaled, interaction=False), scaled)
    fitted = model.ridge(x, np.ones((4, 1)))
    np.testing.assert_allclose(model.apply(x, fitted), 1.0)


def test_support_requires_context_and_true_style_increment():
    n = 5
    valid = np.ones(n, bool)
    success = scores.Result(np.ones((n, 2)), valid)
    missed = scores.Result(np.zeros((n, 2)), valid)
    roots = list("abcde")
    results = {name: missed for name in (*scores.GATE, "other_context", "other_context_soft", "true_style")}
    results.update(full=success, true_full=success)
    panels = {
        "isolated_nonpilot": {"usable": n, "both": {"full": n, "soft": 0}},
        "swap_eligible": {"n": n, "both": {"full": n, "within_emotion": 0}},
    }
    assert scores.synthesis(roots, results, panels)["supports_followup"]
    for name in ("other_context", "true_style", *scores.GATE):
        assert not scores.synthesis(roots, results | {name: success}, panels)["supports_followup"]
    panels["swap_eligible"]["n"] = 0
    assert not scores.synthesis(roots, results, panels)["supports_followup"]


def test_private_storage_is_bound_and_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOCAL", tmp_path.resolve() / "storage")
    train, blind, _ = exercise()
    encoded = run.serialize_training(train)
    assert not ({"styles", "responses", "roots", "pairs"} & run.serialize(blind).keys())
    binding = {"plan": "test"}
    proof = run.persist("train", encoded, binding)
    record = {"archives": {"train": proof}, "binding": binding}
    assert run.unpack_training(run.sealed("train", record)).replies == train.replies
    with pytest.raises(ValueError, match="new_archive"):
        run.persist("train", encoded, binding)
    with pytest.raises(ValueError, match="bank_binding"):
        run.sealed("train", record | {"binding": {"plan": "other"}})
    with pytest.raises(ValueError, match="archive_shape"):
        run.numeric_digest({"unsafe": np.array([{}], object)})
    with run.archive("train").open("ab") as stream:
        stream.write(b"extra")
    with pytest.raises(ValueError, match="bank_identity"):
        run.sealed("train", record)


def test_pipeline_synthetic_receipts_before_join(tmp_path, monkeypatch):
    train, blind, answers = exercise()
    events = []
    locked = {}
    folder = tmp_path / "receipts"

    def custodian(spec, *, reveal=False):
        if reveal:
            assert "predict" in locked
        events.append(reveal)
        return train, blind, {"rows": len(answers.ids)}, answers if reveal else None

    def pin(path):
        stage = path.stem
        if stage not in locked or file_hash(path) != locked[stage]:
            raise ValueError("not_committed")
        return locked[stage]

    def registration():
        return {"study": "P80"}, {"plan": "test", "receipts": {}}

    monkeypatch.setattr(run, "LOCAL", tmp_path.resolve() / "numeric")
    monkeypatch.setattr(run, "path", lambda name: folder / (name + ".json"))
    monkeypatch.setattr(run, "pinned", pin)
    monkeypatch.setattr(run, "preflight", registration)
    monkeypatch.setattr(data, "prepare", custodian)
    for stage in run.STAGES:
        spec, binding, prior = run.registration(stage)
        audit, archives = run.execute(stage, spec, binding, prior)
        receipt = {
            "study": "P80", "stage": stage, "binding": binding, "audit": audit, "archives": archives,
            "peak_rss_bytes": 500, "seconds": 1.0, "promotion": False, "deployment": False,
        }
        save(run.path(stage), receipt)
        if stage == "predict":
            with pytest.raises(ValueError, match="not_committed"):
                run.registration("score")
            assert events == [False]
        locked[stage] = file_hash(run.path(stage))
    assert events == [False, True, False, True] and audit["score"] and audit["blind"]
    with run.path("prepare").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="not_committed"):
        run.registration("replay")
