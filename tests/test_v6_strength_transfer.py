import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_features as light
from scripts import v6_perceived_strength_replay as reference
from scripts import v6_strength_transfer as cli
from scripts import v6_strength_transfer_cache as cache
from scripts import v6_strength_transfer_fit as fit
from scripts import v6_strength_transfer_score as metrics
from scripts.v6_cache import digest, save
from test_v6_perceived_strength import frames, make_workbook


def test_design_lock_and_comparisons():
    plan = cache.registration()
    assert plan["design"]["primary"] == fit.ARMS[0] == "gated_20"
    assert plan["design"]["comparator"] == "ordered"
    assert tuple(plan["population"]["held_actors"]) == light.LEGACY
    assert len(fit.ARMS) == len(set(fit.ARMS)) == 80
    assert len(fit.WIDTHS) == 68
    assert all(a != b and {a, b} <= set(fit.ARMS) for a, b in metrics.comparisons())
    assert all((f"{arm}_8", f"{arm}_hard") in metrics.comparisons() for arm in fit.READERS)


def test_equal_width_unique_sources_and_remainder_rule():
    keys = fit.BUNDLES["gated"]
    views = {key: np.full((2, 192), i) for i, key in enumerate(keys)}
    for width, counts in [(8, [1, 1, 2, 2, 2]), (20, [4] * 5), (160, [32] * 5)]:
        expected = np.repeat(np.arange(5), counts)
        np.testing.assert_array_equal(fit.combine(views, keys, width)[1], expected)
        assert fit.combine(views, ["small"], width).shape == (2, width)
    with pytest.raises(ValueError):
        fit.combine(views, ["small", "small"], 20)


def test_emotion_bottlenecks_use_same_calibrated_scores():
    x = np.array([[5000, 5000, -500, -1, 1, 2, 0, 9], [4, 3, 2, 1, 5, 6, 8, 7]], np.float32)
    bank = fit.bottlenecks(x)
    np.testing.assert_array_equal(bank["logits"], x)
    np.testing.assert_array_equal(bank["hard"], np.eye(8)[[0, 6]])
    np.testing.assert_allclose(bank["posterior"].sum(1), 1)
    np.testing.assert_allclose(bank["posterior"][0, :2], 0.5)
    with pytest.raises(ValueError):
        fit.bottlenecks(x[:, :7])


def test_pair_fit_and_independent_solve_with_zero_column():
    rng = np.random.default_rng(74)
    x = rng.normal(size=(72, 20))
    x[:, 4] = 1
    y = rng.uniform(0, 100, len(x))
    coef, rank = fit.solve(x, y)
    assert rank == 19 and coef[4] == 0
    np.testing.assert_allclose(coef, light.fit_delta(x, light.triplets(len(y)), y))
    np.testing.assert_allclose(fit.solve(x, y, True)[0], coef, atol=1e-10)
    offset = np.repeat(np.arange(len(y) // 3), 3)
    np.testing.assert_allclose(fit.solve(x + offset[:, None], y + offset)[0], coef, atol=1e-10)
    with pytest.raises(ValueError):
        fit.solve(x[:-1], y[:-1])
    shuffled = fit.permuted(y)
    assert not np.array_equal(y, shuffled)
    np.testing.assert_array_equal(shuffled, fit.permuted(y))
    np.testing.assert_array_equal(np.sort(y.reshape(-1, 3)), np.sort(shuffled.reshape(-1, 3)))


def _row(index, fold, speaker):
    return {"corpus": "ravdess", "id": str(index), "speaker": "ravdess_" + speaker, "fold": fold, "n_ticks": 8}


@pytest.mark.parametrize("fault", [{"id": "0"}, {"fold": 0}, {"n_ticks": 65}, {"n_ticks": False}])
def test_speaker_overlap_clock_and_identity_guards(fault):
    records = [_row(0, -1, "a11"), _row(1, -1, "a11"), _row(2, 2, "a04")]
    assert cache.source_order(records, cache.DEV) == (2,)
    assert cache.source_order(records, cache.HELD) == (0, 1)
    records[1].update(fault)
    with pytest.raises(ValueError):
        cache.source_order(records, cache.HELD)


def test_canonical_legacy_slice_and_independent_take_check(monkeypatch):
    names = data.official_names()
    records = [_row(i, -1, "a" + k[-6:-4]) for i, k in enumerate(names)]
    indices = list(range(1440))
    monkeypatch.setattr(data, "transfer_indices", lambda rows: tuple(indices))
    second = indices.copy()
    monkeypatch.setattr(reference, "_transfer", lambda rows: (names, second))
    chosen = cache.held_indices(records)
    assert len(chosen) == 300 and chosen[0] == 420 and chosen[-1] == 1319
    assert all(i // 60 + 1 in light.LEGACY for i in chosen)
    second[420], second[421] = second[421], second[420]
    with pytest.raises(ValueError):
        cache.held_indices(records)


def test_gather_and_chronology_are_independent_of_storage_order():
    order = (3, 7, 1)
    np.testing.assert_array_equal(cache.gather(order, (7, 1, 3), True), [1, 2, 0])
    for requested in [(3, 1), (3, 3, 1), (3, 7, 8)]:
        with pytest.raises(ValueError):
            cache.gather(order, requested, True)
    rows = [_row(i, -1, str(i)) for i in order]
    trajectory = {
        "n": 3, "speakers": 3, "ids": cache.frozen._identity([str(i) for i in order]),
        "order": cache.frozen._identity([(str(i), f"ravdess_{i}") for i in order]),
    }
    cache._trajectory(rows, trajectory)
    with pytest.raises(ValueError):
        cache._trajectory(rows[::-1], trajectory)
    rows[1]["speaker"] = "ravdess_changed"
    with pytest.raises(ValueError):
        cache._trajectory(rows, trajectory)


def test_same_take_and_cross_split_collisions_are_fatal():
    repeated = np.arange(96, dtype=np.uint8).reshape(3, 32)
    cache.distinct(repeated, ())
    with pytest.raises(ValueError):
        cache.distinct(repeated, repeated[1:2])
    with pytest.raises(ValueError):
        cache.distinct(repeated[[0, 0, 2]], ())
    x, y = frames(2)
    original = light.extract([x], 1)
    with pytest.raises(ValueError):
        light.extract([x, y], 2, exclude=original.fingerprints)
    with pytest.raises(ValueError):
        light.extract([x, x.copy()], 2)


def test_donor_holds_line_emotion_instruction_and_take_fixed_across_five_actors():
    names = data.official_names(light.LEGACY)
    rows = np.arange(300, dtype=np.float64)
    values = {k: np.tile(rows[:, None], (1, n)) for k, n in fit.WIDTHS.items()}
    bank = {k: np.tile(rows[:, None] * 3, (1, 20)) for k in light.VIEWS}
    prosody = np.eye(len(light.FITS), 20)
    weights = np.zeros(fit.TOTAL)
    weights[0] = 1
    scores = fit.predict(values, weights, bank, prosody, names)
    np.testing.assert_array_equal(scores, fit.reconstruct(values, weights, bank, prosody, names))
    donors = np.concatenate((rows[60:], rows[:60]))
    np.testing.assert_array_equal(scores[:, fit.ARMS.index("gated_foreign")], donors)
    np.testing.assert_array_equal(scores[:, fit.ARMS.index("foreign")], 3 * donors)
    for arm in ("literal", "first", "second"):
        column = scores[:, fit.ARMS.index(arm)]
        actual = column[::2] - column[1::2]
        assert np.all(actual == {"literal": 0, "first": 1, "second": -1}[arm])
    with pytest.raises(ValueError):
        fit.predict(values, weights, bank, prosody, names[::-1])


def test_seal_and_sidecar_are_both_required(tmp_path):
    path = tmp_path / "data.npz"
    marker = {"ticks": [3, 2], "ids": "two"}
    save(path, marker, {"row": np.arange(2)})
    sha = digest(path)
    np.testing.assert_array_equal(cache._packet(path, sha, marker)["row"], [0, 1])
    with pytest.raises(ValueError):
        cache._packet(path, sha, marker | {"ticks": [2, 3]})
    with pytest.raises(ValueError):
        cache._packet(path, sha, marker | {"ids": "one"})
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        cache._packet(path, sha, marker)


def test_every_seed_and_empty_history_must_reproduce():
    locked = np.zeros((3, 4, 4, 5, 8), np.float32)
    base = np.random.default_rng(19).normal(size=(3, 5, 8)).astype(np.float32)
    locked[:, 2] = base[:, None]
    indices = np.array([4, 2, 3, 1, 0])
    x = base[:, indices].copy()
    assert cache.check_logits(x, locked, indices) == 0
    with pytest.raises(ValueError):
        cache.check_logits(x, locked, np.arange(5))
    with pytest.raises(ValueError):
        cache.check_logits(x, locked, np.zeros(5, dtype=int))
    x[2, 3, 7] += 1e-3
    with pytest.raises(ValueError):
        cache.check_logits(x, locked, indices)
    locked[0, 2, 1, 1, 1] += 0.01
    with pytest.raises(ValueError):
        cache.check_logits(base[:, indices], locked, indices)
    locked.fill(0)
    x.fill(0)
    x[:, 2, 7] = 1e-6
    with pytest.raises(ValueError):
        cache.check_logits(x, locked, indices)


def test_all_six_head_ledgers_calibrate_once_and_use_saved_view_order(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "POOLS", {k: tmp_path / k for k in cache.POOLS})
    order = np.array([1, 2, 0])
    x = {k: np.full((3, 192), i, np.float32) for i, k in enumerate(cache.WIDTHS)}
    for array in x.values():
        array[:, 0] += order
    ledgers = {}
    fits, sources, predictions = {}, {}, {}
    for family, arms in fit.DESIGN["readers"].items():
        base = family == cache.SPEAKER
        column = "training" if base else "selection"
        ledgers[family + "_plan"] = {
            column: {"rank": 192, "exponents": [0], "names": ["self", "foreign", "empty"]},
            "views": {},
        }
        fits[family] = {"metadata": {"fixture": True}, "models": {}}
        sources[family] = {"arrays" if base else "hashes": {"hash": "fixture"}}
        predictions[family] = {"arrays": {}}
        for arm in arms:
            names = fit.BUNDLES[arm] * (5 if arm == "small" else 1)
            ledgers[family + "_plan"]["views"][arm] = names
            cases = []
            locked = np.zeros((3, 4, 4, 3, 8), np.float32)
            for j, seed in enumerate(cache.SEEDS):
                temperature = (0.5, 1.0, 2.0)[j]
                path = cache.POOLS[family] / "heads" / f"{arm}.0.{seed}.npz"
                meta = {"fixture": True, "arm": arm, "power": 0, "seed": seed}
                if not base:
                    meta["views"] = names
                save(path, meta, {"inverse_temperature": np.array(temperature), "seed": np.array(float(j))})
                cases.append({"seed": seed, "file": digest(path), "inverse_temperature": temperature})
                value = (x[names[-1]][:, 0] + j) * np.float32(temperature)
                locked[j, 2, :, :, 0] = value[np.argsort(order)]
            fits[family]["models"][arm] = {"selected": 0, "cases": [cases]}
            folder = "predictions" if family == cache.DEEP else "prediction"
            dest = cache.POOLS[family] / folder / (arm + ".ravdess.npz")
            key = "arrays" if base else "views"
            save(dest, {"arm": arm, "domain": "ravdess", key: {"hash": "fixture"}}, {"logits": locked})
            predictions[family]["arrays"][arm] = {"ravdess": {"shape": list(locked.shape), "sha": digest(dest)}}
    monkeypatch.setattr(cache, "_ledger", ledgers.__getitem__)

    def read(state, views):
        result = np.zeros((len(views), 8), np.float32)
        result[:, 0] = views[:, 4, 0] + state["seed"]
        return result

    monkeypatch.setattr(cache.frozen, "_empty_logits", read)
    layout = cache.Layout("ravdess", [], None, order, sources, fits, predictions)
    logits, parity = cache.listener_logits(layout, x)
    assert parity == dict.fromkeys(fit.READERS, 0)
    np.testing.assert_allclose(logits["small"][:, 0], (3.5 * order + 5) / 3)
    fits[cache.WAVE]["models"]["gated"]["cases"][0].reverse()
    with pytest.raises(ValueError):
        cache.listener_logits(layout, x)


def test_fixed_basis_mask_and_identical_shared_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "WIDTHS", {"small": 192})
    monkeypatch.setattr(cache, "POOLS", {cache.SPEAKER: tmp_path, cache.WAVE: tmp_path})
    monkeypatch.setattr(cache, "_ledger", lambda name: {"inputs": {"arrays": {"train": "mask"}}})
    path = tmp_path / "basis/small.npz"
    meta = {"input": "small", "rank": 192, "mask": "mask", "data": "08" * 32}
    basis = {
        "mean": np.ones(192), "center": np.ones(192), "std": np.full(192, 2.0),
        "axes": np.eye(192), "variance": np.full(192, 4.0),
    }
    save(path, meta, basis)
    shared = {k: {"metadata": {"projection": {"small": digest(path)}}} for k in cache.POOLS}
    fitted = cache._bases(shared)["small"]
    output = cache.frozen._project(fitted, np.full((2, 192), 30, np.float32))
    np.testing.assert_allclose(output, 2.5)
    shared[cache.WAVE]["metadata"]["projection"]["small"] = "ab" * 32
    with pytest.raises(ValueError):
        cache._bases(shared)
    shared[cache.WAVE]["metadata"]["projection"]["small"] = digest(path)
    path.with_suffix(".json").write_text(json.dumps({"sha": digest(path), "inputs": meta | {"mask": "held"}}))
    with pytest.raises(ValueError):
        cache._bases(shared)


def _example_cache(root, monkeypatch, fault):
    monkeypatch.setattr(cache, "ROOT", root)
    monkeypatch.setattr(cache, "CHUNK", root / "chunk")
    monkeypatch.setattr(cache, "POOLS", {k: root / k for k in cache.POOLS})
    n = 65 if fault is None else 3
    names = [f"clip_{i}" for i in range(n)]
    ticks = np.arange(n, dtype=np.int32) % 8 + 1
    ident = cache.frozen._identity(names)
    split = cache.DEV

    def write(path, stamp, **fields):
        save(path, stamp, fields)
        return digest(path)

    def values(width, offset=0):
        return np.repeat((np.arange(n, dtype=np.float32) + offset)[:, None], width, axis=1)

    base = values(640)
    anchor = write(root / "listener_reference" / split / "guided_medium232.npz", {}, values=base)
    joined = np.concatenate((base.reshape(n, 2, 320), values(640, 4).reshape(n, 2, 320)), 2)
    if fault == "anchor":
        joined[1, 0, 0] += 1
    wide = write(root / "innovation/listener" / split / "wide_delta.npz", {}, values=joined.reshape(n, -1))
    final = values(1536, 10)
    meta = {"device": "cpu", "split": split, "branch": "adapted", "block": 128}
    source = cache.CHUNK / split / "parts/adapted/0.00000.npz"
    stamp = meta | {"group": 0, "ids": ident, "start": 0, "n": n, "ticks": cache._hash(ticks)}
    check = write(source, stamp, values=final, hash=np.zeros(32, np.uint8))
    block = {"sha": check, "frames": "00" * 32}
    if fault == "final":
        final[0, 0] += 1
    original = cache.CHUNK / split / "adapted.npz"
    packet = write(original, meta | {"blocks": [block]}, values=final)
    inputs = {
        "anchored": anchor, "second": {"wide_delta": wide},
        "original": {"branch": packet, "evidence": digest(original.with_suffix(".json"))},
    }
    layers = cache.POOLS[cache.SPEAKER] / split / "00000.npz"
    layer_meta = inputs | {"block": block, "start": 0, "rows": n}
    old = write(layers, layer_meta, early=values(1536, 2), middle=values(1536, 3))
    speaker = {"rows": n, "inputs": inputs, "parts": [old]}
    wf, raw, deep = ({"inputs": {"split": split}, "parts": {}} for _ in range(3))
    for start in range(0, n, 64):
        filename = f"{start:05d}.npz"
        window = slice(start, start + 64)
        stamp = {"split": split, "offset": start, "group": 0, "ticks": ticks[window].tolist()}
        ids = cache.frozen._identity(names[window])
        for branch, source, tags in (
            ("wf", wf, ("wf4", "wf8", "wf12", "wf16")),
            ("raw", raw, ("raw4", "raw8", "raw16")),
            ("deep", deep, ("wf8", "wf16", "pair20", "pair24", "acted20", "acted24", "aligned20", "aligned24")),
        ):
            pieces = {tag: values(2048, 15)[window] for tag in tags}
            if branch == "deep":
                location = cache.POOLS[cache.DEEP] / split
                marker = stamp | {"ids": ids}
                if fault == "prefix":
                    pieces["wf8"][0, 1] += 1
            else:
                location = cache.POOLS[cache.WAVE] / split / branch
                marker = stamp | {"rows": ids}
                if fault == "clock":
                    marker["ticks"] = marker["ticks"][::-1]
            source["parts"][filename] = write(location / filename, marker, **pieces)
    sources = {cache.SPEAKER: speaker, cache.WAVE: {"parts": {"wf": wf, "raw": raw}}, cache.DEEP: deep}
    return cache.Layout(split, names, ticks, np.array([n - 1, 0, 1]), sources, {}, {})


@pytest.mark.parametrize("fault", [None, "anchor", "clock", "prefix", "final"])
def test_aligned_frozen_arrays_and_terminal_short_block(tmp_path, monkeypatch, fault):
    layout = _example_cache(tmp_path, monkeypatch, fault)
    monkeypatch.setattr(cache, "_bases", lambda fits: dict.fromkeys(cache.WIDTHS))
    monkeypatch.setattr(cache.frozen, "_project", lambda basis, raw: raw[:, :192])
    if fault:
        with pytest.raises(ValueError):
            cache.recover(layout)
        return
    views, hashes = cache.recover(layout)
    assert len(set(map(bytes, hashes))) == 3
    for key, shift in (("small", 0), ("wide_delta", 4), ("final", 10), ("pair24", 15)):
        np.testing.assert_array_equal(views[key][:, 0], [64 + shift, shift, 1 + shift])


def test_blinded_join_ignores_unrequested_answers_and_rejects_swaps(tmp_path):
    path = tmp_path / "scores.xlsx"
    names = data.official_names(light.LEGACY)[:2]
    other = data.official_names((7,))[0]
    y = np.array([[1] * 10, [5] * 10], np.int64)
    make_workbook(path, [other, *names[::-1]], [[999] * 10, *y[::-1]])
    sheet, joined = metrics.load_panel(path, names)
    np.testing.assert_array_equal(joined, y)
    np.testing.assert_array_equal(reference.responses(path, sheet, names), y)
    for keys, votes, change in (
        (names, y, True), (names, y + 1, False),
        (names[:1], y[:1], False), (names + names, np.tile(y, (2, 1)), False),
    ):
        make_workbook(path, keys, votes, change)
        with pytest.raises(ValueError):
            metrics.load_panel(path, names)


def test_exact_actor_units_and_sign_flips_include_ties():
    weights, flips = metrics.schedules()
    assert weights.shape == (3125, 5) and flips.shape == (32, 5)
    assert np.all(weights.sum(axis=1) == 5)
    effect = metrics.contrast(np.full(5, 60), weights, flips)
    assert effect["mean"] == 1 and effect["ci95"] == [1, 1]
    assert effect["p_positive"] == 1 / 32 and effect["p_two_sided"] == 2 / 32
    single = metrics.contrast(np.array([60, 0, 0, 0, 0]), weights, flips)
    assert single["actor_ties"] == 4 and single["mean"] == 0.2
    assert single["p_positive"] == 0.5 and single["p_two_sided"] == 1
    assert single["ci95"][0] == 0
    tied = metrics.contrast(np.zeros(5, dtype=int), weights, flips)
    assert tied["p_positive"] == tied["p_two_sided"] == 1


def test_human_and_model_ties_stay_in_the_denominator():
    votes = np.repeat(np.tile([3, 2], 150)[:, None], 10, axis=1)
    votes[:2] = 1
    x = np.zeros((300, len(fit.ARMS)))
    x[::2, 0] = 1
    x[2, 0] = 1e-9
    x[4, 0] = -1
    report = metrics.assess(x, votes)
    first, second = (report["arms"][key] for key in fit.ARMS[:2])
    assert first["wins"] == 147 and first["losses"] == 1 and first["ties"] == 2
    assert first["mean"] == 148 / 150 and second["mean"] == 0.5
    assert second["model_ties"] == 150 and second["both_tied"] == 1
    assert second["delta_pearson"] is None
    assert report["contrasts"][report["primary"]]["per_actor"] == pytest.approx([13 / 30, 0.5, 0.5, 0.5, 0.5])


def test_all_stages_require_locked_predecessors(tmp_path, monkeypatch):
    paths = {k: tmp_path / v.name for k, v in cli.RECEIPTS.items()}
    monkeypatch.setattr(cli, "RECEIPTS", paths)
    monkeypatch.setattr(cli.previous, "_committed", digest)
    monkeypatch.setattr(cli, "signature", lambda: {"fixture": True})
    monkeypatch.setattr(cli, "evaluate", lambda *args: pytest.fail("No data before receipts"))
    with pytest.raises(FileNotFoundError):
        cli.run("score")
    paths["fit"].write_text(json.dumps({"study": "P51B"}))
    with pytest.raises(ValueError):
        cli.run("predict")
    with pytest.raises(FileExistsError):
        cli.run("fit")


def test_synthetic_fit_prediction_score_and_replay(tmp_path, monkeypatch):
    paths = {k: tmp_path / v.name for k, v in cli.RECEIPTS.items()}
    monkeypatch.setattr(cli, "RECEIPTS", paths)
    monkeypatch.setattr(cli, "WORK", tmp_path / "private")
    monkeypatch.setattr(cli, "signature", lambda: {"fixture": True})
    committed = {}

    def pinned(path):
        if path not in committed or digest(path) != committed[path]:
            raise ValueError("Uncommitted receipt")
        return committed[path]

    monkeypatch.setattr(cli.previous, "_committed", pinned)
    metadata = {"order": cache.registration()["population"]["order"]}
    train = tuple(range(885))
    transfer = tuple(range(885, 1185))
    fake = frames(1185)
    target = np.random.default_rng(13).uniform(0, 100, len(train))
    cohort = SimpleNamespace(indices=train, support=lambda: metadata)
    features = light.extract(fake[:885], 885)
    initial = light.fit(features, target)
    monkeypatch.setattr(cli, "_prosody", lambda: (metadata, initial, features.fingerprints))
    monkeypatch.setattr(data, "inventory", lambda: ())
    monkeypatch.setattr(data, "training", lambda rows: cohort)
    monkeypatch.setattr(data, "training_labels", lambda *args: target)
    monkeypatch.setattr(reference, "_cohort", lambda *args: (train, target))
    monkeypatch.setattr(cache, "held_indices", lambda rows: transfer)
    monkeypatch.setattr(cache, "layout", lambda rows, selected, split: selected)
    monkeypatch.setattr(data, "active_rows", lambda rows, indices: fake[list(indices)])
    monkeypatch.setattr(data, "verified", lambda path: tmp_path / path.name)

    def recover(indices, exclude):
        rng = np.random.default_rng(len(indices))
        hashes = rng.integers(0, 256, size=(len(indices), 32), dtype=np.uint8)
        cache.distinct(hashes, exclude)
        views = {name: rng.standard_normal((len(indices), 192), dtype=np.float32) for name in cache.WIDTHS}
        return views, hashes

    def readers(indices, views):
        logits = {arm: views["small"][:, i:i + 8] for i, arm in enumerate(fit.READERS)}
        return logits, {}

    monkeypatch.setattr(cache, "recover", recover)
    monkeypatch.setattr(cache, "listener_logits", readers)
    cli.run("fit")
    with pytest.raises(ValueError, match="Uncommitted"):
        cli.run("predict")
    committed[paths["fit"]] = digest(paths["fit"])
    cli.run("predict")
    with pytest.raises(ValueError, match="Uncommitted"):
        cli.run("score")
    committed[paths["predict"]] = digest(paths["predict"])
    assert not (tmp_path / data.BOOK.name).exists()
    names = data.official_names(light.LEGACY)
    y = np.random.default_rng(932).integers(1, 6, (300, 10))
    make_workbook(tmp_path / data.BOOK.name, names[::-1], y[::-1])
    cli.run("score")
    with pytest.raises(ValueError, match="Uncommitted"):
        cli.run("replay")
    committed[paths["score"]] = digest(paths["score"])
    cli.run("replay")
    result = json.loads(paths["replay"].read_bytes())["result"]
    assert result["verified_scores"] == 24000 and result["pair_directions"] == 12000
    assert result["ratings"] == 3000 and result["exact_recount"]
    with pytest.raises(FileExistsError):
        cli.store("fit", data=np.ones(2))
    private = cli.WORK / "predict.npz"
    private.write_bytes(b"changed")
    with pytest.raises(ValueError):
        cli._scores({"predict": json.loads(paths["predict"].read_bytes())["result"]})
