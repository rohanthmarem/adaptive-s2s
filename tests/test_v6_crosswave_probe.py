import json
from collections import Counter

import numpy as np
import pytest

from scripts import v6_crosswave_probe as study
from scripts import v6_crosswave_probe_bind as bind
from scripts import v6_crosswave_probe_score as scorer
from scripts.v6_cache import digest, save


def roster():
    split = ["train"] * 66 + ["validation"] * 8 + ["test"] * 13
    return [
        bind.data.Entry(f"clip-{i}-{j}", f"s{i:02d}", label, role)
        for i, role in enumerate(split) for j, label in enumerate(bind.data.AXES)
    ]


def sample(fold, perfect=0):
    test = fold[2]
    choices = np.zeros((3, len(test)), np.int64)
    choices[:perfect] = test % 6
    return {
        "test": test,
        "prob": np.eye(6, dtype=np.float32)[choices] * 0.94 + 0.01,
        "selection": np.array([[1, 1], [15, 2], [100, 0]], np.int64),
    }


def views():
    return {
        k: np.zeros((3, 2560 if k in bind.direct.audio.KEYS else 2), np.float32)
        for k in bind.direct.VIEWS
    }


def test_each_transfer_receipt_must_be_present_and_committed_before_private_reads(
    monkeypatch, tmp_path
):
    names = bind.CFG["required_first"]
    paths = tuple(tmp_path / (k + ".json") for k in names)
    monkeypatch.setattr(bind, "DIRECT", paths)
    monkeypatch.setattr(bind, "code", lambda: {})
    monkeypatch.setattr(bind, "pin", digest)
    monkeypatch.setattr(bind.direct, "contract", lambda: pytest.fail("private reads"))
    for path in paths:
        with pytest.raises(ValueError, match="Freeze and commit"):
            bind.prepare()
        path.write_bytes(b"{}")
    assert set(bind.release()) == set(names)

    def reject_uncommitted(path):
        if path == paths[-1]:
            raise ValueError("uncommitted")
        return digest(path)

    monkeypatch.setattr(bind, "pin", reject_uncommitted)
    with pytest.raises(ValueError, match="uncommitted"):
        bind.prepare()


def test_direct_score_requires_exact_archive_actor_order_and_refrozen_metrics(monkeypatch):
    direct = bind.direct
    data = bind.data
    rows = [r._replace(speaker=f"speaker-{i // 12}") for i, r in enumerate(roster()[:24])]
    monkeypatch.setattr(data, "N", len(rows))
    schedule = data.schedule(rows)
    keys = {k: data.fingerprint(v) for k, v in schedule.items()}
    manifest = {"inputs": {"schedule": keys}, "excluded": 2}
    shape = [3, 4, 8, len(rows), 8]
    logits = np.zeros(shape, np.float32)
    digest_value = "a" * 64
    cfg = {
        "pins": {data.RESULT.name: digest_value},
        "primary": "cross", "scope": "fixture",
        "score": {"support": [4] * 6, "full_indices": list(data.AXES)},
    }
    support = {
        "clips": len(rows), "speakers": 2, "order": list(data.ROLES),
        "bootstrap_speakers": 10000, "resampled": 0, "draw_hash": digest_value,
        "counts": [4] * 6, "full_indices": list(data.AXES),
    }
    models = {k: {} for k in ("cross", *direct.BASELINES)}
    contrasts = {k + ".self": {} for k in direct.BASELINES}
    metrics = support | {"models": models, "contrasts": contrasts}
    signed = {
        data.RESULT: support | {"code": digest_value, "predictions": digest_value, "models": models},
        data.PRED: {
            "inputs": {}, "arrays": dict.fromkeys(direct.BASELINES, digest_value), "shape": shape,
        },
        direct.PRED: {
            "inputs": dict.fromkeys(("features", "earlier", "fit"), digest_value),
            "shape": shape, "schedule": keys, "sha": digest_value,
            "logits": dict.fromkeys(models, data.fingerprint(logits)),
        },
        direct.RESULT: metrics | {
            "plan": direct.PLAN_SHA, "predictions": digest_value, "source": digest_value,
            "main": "cross", "scope": "fixture", "previous_overlap": len(rows),
            "duplicates_dropped": 2, "scale_claim": False, "promote": False,
        },
    }
    monkeypatch.setattr(bind, "pin", lambda path: digest_value)
    monkeypatch.setattr(bind, "committed", signed.__getitem__)
    monkeypatch.setattr(direct, "schedule", lambda source: schedule)
    monkeypatch.setattr(direct.listen, "marker", lambda: {})
    monkeypatch.setattr(direct.listen, "read", lambda *args: logits)
    monkeypatch.setattr(direct, "archive", lambda *a, expected: ({"logits": logits}, expected))
    monkeypatch.setattr(direct, "metrics", lambda *a: metrics)
    args = cfg, {"fit": digest_value}, manifest, rows
    bind.direct_scores(*args, True)
    with pytest.raises(ValueError, match="misaligned"):
        bind.direct_scores(*args[:3], rows[::-1], False)
    monkeypatch.setattr(direct, "metrics", lambda *a: metrics | {"counts": [3] * 6})
    with pytest.raises(ValueError, match="did not reproduce"):
        bind.direct_scores(*args, True)
    signed[direct.PRED]["logits"]["cross"] = "0" * 64
    with pytest.raises(ValueError, match="transfer bytes"):
        bind.direct_scores(*args, False)


@pytest.mark.parametrize("problem", ["swapped", "sign", "missing", "nan", "sd", "dtype"])
def test_signed_anchor_bytes_and_unchanged_xlsr_observations(problem):
    arrays = views()
    arrays["wide_delta"][0, 0] = 0.25
    anchors = {k: arrays[k].copy() for k in bind.direct.bank.SHARED}
    assert set(bind.verify_views(arrays, anchors, 3)) == set(arrays)
    if problem == "swapped":
        arrays["wide_delta"] = arrays["wide_delta"][::-1]
    if problem == "sign":
        arrays["small"][0, 1] = -0.0
    if problem == "missing":
        del arrays["x15"]
    if problem == "nan":
        arrays["x8"][2, 1] = np.nan
    if problem == "sd":
        arrays["x18"][1, 1280] = -0.1
    if problem == "dtype":
        arrays["x15"] = arrays["x15"].astype(np.float16)
    with pytest.raises(ValueError):
        bind.verify_views(arrays, anchors, 3)


@pytest.mark.parametrize("error", ["overlap", "block", "ticks", "hash", "witness", "missing", "gap"])
def test_shards_bind_original_blocks_and_independent_checks(error):
    manifest = {"rows": 4, "ticks": 6, "blocks": [{"n": 2, "ticks": 4}, {"n": 2, "ticks": 2}]}
    rows = [
        {"block": 0, "lo": 0, "hi": 2, "ticks": 4, "sha": "2" * 64},
        {"block": 1, "lo": 2, "hi": 4, "ticks": 2, "sha": "3" * 64},
    ]
    errors = {
        name: {
            kind: dict.fromkeys(bind.direct.audio.export.LIMITS, 0.0)
            for kind in ("mean", "std", "state")
        }
        for name in bind.direct.audio.KEYS
    }
    replay = [{"lo": 2, "hi": 4, "errors": {"3": errors}}]
    frozen = {"shards": rows, "replay": replay}
    bind.check_shards(manifest, frozen)
    if error == "overlap":
        rows[1]["lo"] -= 1
    if error == "block":
        rows[0]["block"] = 1
    if error == "ticks":
        rows[0]["ticks"] -= 1
    if error == "hash":
        rows[0]["sha"] = rows[1]["sha"]
    if error == "witness":
        replay[0]["errors"] = {"4": errors}
    if error == "missing":
        del errors["x15"]["mean"]
    if error == "gap":
        replay.clear()
    with pytest.raises(ValueError):
        bind.check_shards(manifest, frozen)


def test_held_labels_are_unreadable_and_training_geometry_excludes_validation(monkeypatch):
    rows = roster()
    task = study.jobs(rows)[0]
    train, valid, test = task.fold
    for i in test:
        rows[i] = object()
    arrays = views()
    projected = np.zeros((len(rows), 384), np.float32)

    def project(actual, fields, ids):
        assert actual is arrays
        assert fields == ["small", "wide_delta", "x8", "x15", "x18"]
        np.testing.assert_array_equal(ids, train)
        return projected

    def fit(features, y, split):
        assert features is projected and split is task.fold
        for role in (train, valid):
            np.testing.assert_array_equal(y[role], role % 6)
        assert np.all(y[test] == -1)
        return sample(split)

    monkeypatch.setattr(study.prior.probe, "project", project)
    monkeypatch.setattr(study.prior, "fit_all", fit)
    assert study.estimate(arrays, rows, task)[1] == study.data.fingerprint(projected)


def test_fit_reuses_original_six_class_seed_recipe_on_synthetic_features(monkeypatch):
    import torch

    rows = roster()[:42]
    fold = tuple(np.arange(a, b) for a, b in ((0, 30), (30, 36), (36, 42)))
    job = study.Job("clip", "x15", 0, fold)
    rng = np.random.default_rng(781)
    arrays = {"x15": rng.normal(size=(42, 10)).astype(np.float32)}
    project = study.prior.probe.project
    monkeypatch.setitem(study.CFG["preprocess"], "rank", 6)
    monkeypatch.setitem(study.prior.original.RECIPE, "epochs", 1)
    monkeypatch.setattr(study.prior.probe, "project", lambda a, k, i: project(a, k, i, rank=6))
    with torch.random.fork_rng(devices=[]):
        expected = study.prior.estimate(arrays, ["x15"], np.arange(42) % 6, fold)
        actual, projection = study.estimate(arrays, rows, job)
    assert study.pack(expected, "5" * 64, projection) == study.pack(actual, "5" * 64, projection)
    assert actual["selection"][:, 0].tolist() == [1, 1, 1]


@pytest.mark.parametrize("problem", ["wrong_fold", "selection", "nan", "other_inputs", "trailing"])
def test_forecast_validity_checked_independently_of_the_checksum(problem):
    job = study.jobs(roster())[0]
    values = sample(job.fold)
    key = job.signature({"release": 1})
    projection = "4" * 64
    if problem == "wrong_fold":
        values["test"] = values["test"][::-1]
    if problem == "selection":
        values["selection"][0, 1] = len(job.fold[1]) + 1
    if problem == "nan":
        values["prob"][0, 0, 1] = np.nan
    payload = study.pack(values, key, projection)
    if problem == "other_inputs":
        key = job.signature({"release": 2})
    if problem == "trailing":
        payload += b"\0"
    with pytest.raises(ValueError):
        study.unpack(payload, key, job.fold)


@pytest.fixture
def local(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    seals = tuple(root / path.name for path in study.SEALS)
    monkeypatch.setattr(study, "SEALS", seals)
    monkeypatch.setattr(study, "ROOT", root / "probe")
    monkeypatch.setattr(study, "BUILT", set())
    monkeypatch.setattr(study, "usage", lambda: 20.0)
    for module in (study, scorer):
        monkeypatch.setattr(module, "PRED", seals[0])
        monkeypatch.setattr(module, "REPLAY", seals[1])
        monkeypatch.setattr(module, "pin", digest)
    monkeypatch.setattr(study, "RESULT", seals[2])
    monkeypatch.setattr(bind.teacher, "RESULT", root / "prior.json")
    bind.teacher.RESULT.write_bytes(b"{}")
    monkeypatch.setitem(scorer.original.RULE["uncertainty"], "draws", 101)
    monkeypatch.setitem(study.CFG["endpoint"]["uncertainty"], "draws", 101)
    return root


def previous(rows):
    held, metrics = {}, {}
    for mode in bind.CFG["protocols"]:
        folds = bind.prior.probe.folds(rows, mode)
        held[mode] = {
            arm: [sample(fold, 2 if arm == "teacher" else 0) for fold in folds]
            for arm in bind.CFG["baselines"]
        }
        metrics[mode] = scorer.original.evaluate(rows, held[mode], mode)
    return held, metrics


def test_interrupted_fit_resumes_then_separately_replays_and_regrades_all_modes(local, monkeypatch):
    rows = roster()
    tasks = study.jobs(rows)
    inputs = {"implementation": {}, "direct": {}, "prior": {}}
    monkeypatch.setattr(bind, "prepare", lambda score: ({}, rows, inputs))
    monkeypatch.setattr(bind, "code", lambda: {})
    monkeypatch.setattr(bind, "release", lambda: {})
    monkeypatch.setattr(scorer, "reproduce", lambda entries, _: previous(entries))
    calls = []
    pauses = [5]

    def estimate(arrays, entries, job):
        if pauses and len(calls) == pauses[0]:
            pauses.clear()
            raise study.Paused()
        calls.append(job.file.stem)
        return sample(job.fold, 3 if job.arm == "cross" else 1), job.signature(inputs)

    monkeypatch.setattr(study, "estimate", estimate)
    with pytest.raises(study.Paused):
        study.run("fit")
    assert study.inventory(tasks, True) == 5
    with pytest.raises(ValueError):
        study.inventory(tasks, False)
    with pytest.raises(FileExistsError):
        study.publish(tasks[0].file, b"replacement")
    study.run("fit")
    assert calls == [task.file.stem for task in tasks]
    with pytest.raises(ValueError, match="fresh process"):
        study.run("seal")
    study.BUILT.clear()
    study.run("verify")
    study.run("seal")
    report = json.loads(study.PRED.read_bytes())
    assert (report["folds"], report["fits"]) == (63, 189)
    assert not any("prob" in item or "test" in item for item in report["trials"])
    for stage in ("score", "fit", "seal"):
        with pytest.raises(ValueError, match="Wrong stage"):
            study.run(stage)
    study.run("replay")
    counts = Counter(calls)
    assert all(counts[j.file.stem] == 1 + (j.number == 0) for j in tasks)
    replay = json.loads(study.REPLAY.read_bytes())
    assert (replay["folds"], replay["fits"]) == (9, 27)
    study.run("score")
    result = json.loads(study.RESULT.read_bytes())
    assert result["passed"] is True
    assert not result["scale_claim"] and not result["deploy"] and not result["promote"]
    assert set(result["metrics"]) == {"speaker", "clip", "provided"}
    for mode, record in result["metrics"].items():
        assert record["passed"] is (True if mode == "speaker" else None)
        assert record["sample_count"] == (13 * 6 if mode == "provided" else len(rows))
        assert set(record["cross_minus"]) == set(bind.CFG["baselines"]) | {"acoustic_only", "x15"}
        assert record["cross_minus"]["gated"]["delta"] == pytest.approx(5 / 6)
        assert record["cross_minus"]["teacher"]["delta"] == pytest.approx(5 / 18)
        assert record["x15_minus_wf8"]["delta"] == pytest.approx(5 / 18)
        assert record["x15_minus_teacher"]["delta"] == pytest.approx(-5 / 18)
        assert record["acoustic_only_minus_gated"]["delta"] == pytest.approx(5 / 18)
    study.run("verify")
    study.RESULT.write_bytes(study.RESULT.read_bytes() + b" ")
    with pytest.raises(ValueError, match="aggregate"):
        study.run("verify")
    assert len(calls) == 72


def test_previous_teacher_trial_is_bound_to_original_selection_indices_and_sha(local, monkeypatch):
    rows = roster()
    mode = "provided"
    fold = bind.prior.probe.folds(rows, mode)[0]
    specs = {"order": "frozen"}
    metadata = specs | {"mode": mode, "number": 0, "indices": list(map(bind.data.fingerprint, fold))}
    monkeypatch.setattr(bind.prior, "ROOT", local / "earlier")
    trials = {}
    for arm in bind.CFG["baselines"]:
        path = bind.prior.ROOT / mode / arm / "00.npz"
        values = sample(fold)
        save(path, metadata | {"arm": arm}, values)
        trials[arm] = [{
            "hash": digest(path), "held": len(fold[2]), "fit": len(fold[0]),
            "validation": len(fold[1]), "selection": values["selection"].tolist(),
        }]
    assert set(scorer.forecasts(rows, mode, specs, trials)) == set(bind.CFG["baselines"])
    trials["teacher"][0]["selection"][1][0] = 3
    with pytest.raises(ValueError, match="Prior validation"):
        scorer.forecasts(rows, mode, specs, trials)


@pytest.mark.parametrize("change", ["draw_hash", "bootstrap_resampled", "order", "teacher"])
def test_score_rejects_changed_prior_draws_or_teacher_metrics(local, change):
    rows = roster()
    earlier, reference = previous(rows)
    mode = "provided"
    fold = bind.prior.probe.folds(rows, mode)[0]
    held = {name: [sample(fold)] for name in bind.CFG["arms"]}
    if change == "teacher":
        reference[mode]["models"]["teacher"]["uar"] = 0.0
    else:
        reference[mode][change] = "changed"
    with pytest.raises(ValueError):
        scorer.evaluate(rows, mode, held, earlier[mode], reference[mode])


def test_unexpected_file_or_discontinuous_resume_is_refused(local):
    tasks = study.jobs(roster())
    assert study.inventory(tasks, True) == 0
    study.publish(tasks[1].file, b"orphan")
    with pytest.raises(ValueError, match="contiguous"):
        study.inventory(tasks, True)


def test_replay_requires_exact_first_fold_numerics(local, monkeypatch):
    rows = roster()
    tasks = study.jobs(rows)
    monkeypatch.setattr(
        study, "estimate", lambda arrays, rows, item: (sample(item.fold), "5" * 64)
    )
    _, report = study.collect(tasks, {}, rows, {}, True)
    monkeypatch.setattr(
        study, "estimate", lambda arrays, rows, item: (sample(item.fold), "6" * 64)
    )
    with pytest.raises(ValueError, match="reproduce byte"):
        study.replay(tasks, report, {}, rows)


def test_budget_refuses_unbounded_fit_or_overlapping_timer(monkeypatch):
    monkeypatch.setattr(study.signal, "getitimer", lambda kind: (1, 0))
    for seconds in (0, -1, True, 3):
        with pytest.raises(ValueError):
            with study.budget(seconds):
                pytest.fail("budget did not stop")
