import csv
import hashlib
import json
import zipfile

import numpy as np
import pytest

from scripts import v6_perceived_strength as cli
from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_features as audio
from scripts import v6_perceived_strength_replay as replay
from scripts import v6_perceived_strength_score as score


def frames(count, length=12):
    x = np.random.default_rng(243).uniform(-1, 1, (count, length, 42)).astype(np.float16)
    x[:, :, 36] = 1
    x[:, ::5, 36] = -1
    return x


def test_registered_arms_and_population():
    plan = json.loads(data.PLAN.read_bytes())
    assert hashlib.sha256(data.PLAN.read_bytes()).hexdigest() == data.REGISTERED
    assert tuple(plan["arms"]) == audio.ARMS
    assert tuple(plan["assessment"]["primary_controls"]) == audio.CONTROLS
    assert tuple(plan["descriptors"]["global"]) == audio.FIELDS[:12]
    assert tuple(plan["transfer"]["legacy"]["actors"]) == audio.LEGACY
    assert len(set(data.official_names())) == 1440
    assert len(set(data.official_names(audio.LEGACY))) == 300
    assert data.official_names()[0] == "03-01-01-01-01-01-01.wav"
    assert data.official_names()[-1] == "03-01-08-02-02-02-24.wav"
    assert data.official_names()[60].endswith("-02.wav")
    assert data.official_names()[30].endswith("-02-01-01.wav")


def test_contour_uses_only_complete_available_ticks():
    x = frames(1)[0]
    first, available = audio.contour(x, 1280)
    assert available and first.shape == (20,) and first[0] == 0.08
    x[4:] = np.nan
    np.testing.assert_array_equal(audio.contour(x, 2559)[0], first)
    empty, valid = audio.contour(x, 1279)
    assert not valid and not empty.any()
    for sample in (-1, 2560, 1280.0, 5120, True):
        with pytest.raises(ValueError):
            audio.contour(x, sample)
    with pytest.raises(ValueError):
        audio.contour(x.astype(np.float32), 1280)


@pytest.mark.parametrize("voiced", [0, 1, 2, 4, 12, 47, 240])
def test_scalar_reference_and_counterfactuals(voiced):
    x = frames(1, 256)[0]
    x[:, 36] = -1
    x[:voiced, 36] = 1
    fingerprint = hashlib.sha256(x.tobytes()).digest()
    values = audio.features(x, fingerprint)
    np.testing.assert_allclose(values, replay.scalar_features(x, fingerprint), atol=1e-12, rtol=0)
    np.testing.assert_allclose(values[0], audio.contour(x, 64 * 1280)[0])
    np.testing.assert_array_equal(values[1:, :12], np.tile(values[0, :12], (3, 1)))
    assert values[0, 1] == voiced / 256
    assert not values[:, 12 + max(0, voiced - 1):].any()
    if voiced < 2:
        assert not values[:, 12:].any()
    if voiced == 0:
        assert not values[:, 2:6].any()


def test_pitch_time_order_and_flat_signal():
    x = frames(1)[0]
    x[:, 36] = 1
    x[:, 33] = np.linspace(-0.9, 0.9, 12)
    a, _ = audio.contour(x, 3840)
    x[:, 33] = x[::-1, 33].copy()
    b, _ = audio.contour(x, 3840)
    assert a[12] < 0 < b[12]
    np.testing.assert_allclose(a[:12], b[:12])
    np.testing.assert_allclose(a[12::2], -b[12::2], atol=1e-14)
    x[:, 33] = -0.125
    flat, available = audio.contour(x, 3840)
    assert available and flat[2] == -0.125 and not flat[12:].any()


def test_repeated_complete_frames_and_missing_rows_stop():
    x, y = frames(2)
    train = audio.extract([x], 1)
    for rows, count in (([x, x.copy()], 2), ([x], 2), ([x[:-1]], 1)):
        with pytest.raises(ValueError):
            audio.extract(rows, count)
    with pytest.raises(ValueError, match="Repeated"):
        audio.extract([y, x], 2, exclude=train.fingerprints)


@pytest.mark.parametrize("fault", ["hole", "tail", "count", None])
def test_v4_mask_and_suffix(tmp_path, monkeypatch, fault):
    x = np.zeros((1, 256, 42), dtype=np.float16)
    mask = np.zeros((1, 64), dtype=bool)
    mask[0, :2] = True
    if fault == "hole":
        mask[0, 0] = False
        mask[0, 2] = True
    if fault == "tail":
        x[0, 8, 0] = 1
    np.save(tmp_path / data.FRAMES.name, x)
    np.save(tmp_path / data.MASK.name, mask)
    monkeypatch.setattr(data, "verified", lambda path: tmp_path / path.name)
    rows = data.active_rows([{"n_ticks": 3 if fault == "count" else 2}], [0])
    if fault:
        with pytest.raises(ValueError):
            list(rows)
    else:
        assert next(rows).shape == (8, 42)


def crema():
    records = []
    for i in range(59):
        speaker = f"cremad_{1001 + i}"
        labels = [("NEU", "XX")]
        if i < 8:
            labels.extend(("ANG", k) for k in data.LEVELS)
        if i == 3:
            labels.append(("SAD", "HI"))
        for emotion, level in labels:
            name = f"{speaker}_IEO_{emotion}_{level}"
            records.append({
                "corpus": "cremad", "speaker": speaker, "id": name, "sentence_code": "IEO",
                "label_idx": data.ACTED.index(emotion), "fold": i % 4,
                "path": f"training/{name.removeprefix('cremad_')}.wav", "soft_target": [1 / 6] * 6,
            })
    records.extend([
        {"corpus": "cremad", "speaker": "a", "fold": -1},
        {"corpus": "cremad", "speaker": "b", "fold": 4},
    ])
    return records


def voice_rows(cohort):
    return [
        {
            "fileName": name, "": str(100001 + i), "numResponses": "6",
            "meanEmoResp": str(10 + i % 3 * 31 + i % 7), **dict.fromkeys("ADFHNS", "1"),
        }
        for i, name in enumerate(cohort.names)
    ]


def test_complete_training_groups_and_voice_only_keys():
    records = crema()
    train = data.training(records)
    assert train.support()["present_clips_in_incomplete_triplets"] == 1
    assert train.support()["clips"] == 24 and train.support()["triplets"] == 8
    votes = voice_rows(train)
    others = [votes[0] | {"": "200001", "meanEmoResp": "99"}]
    y = data.intensities(others + votes[::-1], records, train)
    np.testing.assert_array_equal(y[:3], [10, 42, 74])
    for bad in (votes + votes[:1], votes[:-1], votes[:-1] + [votes[-1] | {"A": "2"}]):
        with pytest.raises(ValueError):
            data.intensities(bad, records, train)
    with pytest.raises(ValueError):
        data.training(records + [records[0] | {"fold": -1}])


def test_ordered_and_independent_ridge():
    x = frames(24)
    y = np.linspace(0.0, 12.0, len(x))
    bank = audio.extract(x, len(x))
    np.testing.assert_array_equal(audio.triplets(3), [[1, 0], [2, 0], [2, 1]])
    models = audio.fit(bank, y)
    np.testing.assert_allclose(models, replay.refit(bank, y), atol=1e-7)
    np.testing.assert_allclose(models, audio.fit(bank, y + 8.0), atol=1e-9)
    assert not models[1, [1, 2, 3, 4, 5, 8, 9, 10, 11]].any()
    assert not models[2, 12:].any()
    with pytest.raises(ValueError):
        audio.fit_delta(bank["ordered"], np.array([[0, -1]]), y)
    with pytest.raises(ValueError):
        audio.triplets(7)


def make_workbook(path, names, responses, change_code=False):
    ns = 'xmlns="urn:sheet"'
    strings = ["Filename"] + [f"R{i}" for i in range(1, 11)] + list(names)
    book = (
        f'<workbook {ns} xmlns:r="urn:rel"><sheets>'
        '<sheet name="Speech_EmoIntensity" r:id="rId9"/></sheets></workbook>'
    )
    links = (
        '<Relationships><Relationship Id="rId9" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    shared = f'<sst {ns}>' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>"
    header = '<row r="3"><c r="A3" t="s"><v>0</v></c>' + "".join(
        f'<c r="{letter}3" t="s"><v>{i}</v></c>' for i, letter in enumerate("PQRSTUVWXY", 1)
    ) + "</row>"
    xml = [f'<worksheet {ns}><sheetData>', header]
    for i, (name, votes) in enumerate(zip(names, responses, strict=True), 4):
        meta = list(map(int, name[:-4].split("-")))
        if change_code:
            meta[0] = 2
        xml.append(f'<row r="{i}"><c r="A{i}" t="s"><v>{i + 7}</v></c>')
        xml.extend(
            f'<c r="{letter}{i}"><v>{value}</v></c>'
            for letter, value in zip("IJKLMNOPQRSTUVWXY", meta + list(votes), strict=True)
        )
        xml.append("</row>")
    xml.append("</sheetData></worksheet>")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", book)
        archive.writestr("xl/_rels/workbook.xml.rels", links)
        archive.writestr("xl/sharedStrings.xml", shared)
        archive.writestr("xl/worksheets/sheet1.xml", "".join(xml))


def test_intensity_header_identity_and_ordinals(tmp_path):
    path = tmp_path / "fake.xlsx"
    names = data.official_names()[:2]
    y = np.array([[3] * 10, [5] * 10])
    make_workbook(path, names[::-1], y[::-1])
    sheet, result = data.read_panel(path, names)
    np.testing.assert_array_equal(result, y)
    np.testing.assert_array_equal(replay.responses(path, sheet, names), y)
    for titles in (["Speech_Intensity", "Speech_EmoIntensity"], ["Song_Intensity", "Speech_Intensity_RT"]):
        with pytest.raises(ValueError):
            data.intensity_sheet(titles)
    for keys, votes, change in (
        (names[:1], y[:1], False), (names + names, np.tile(y, (2, 1)), False),
        (names, y, True), (names, y + 1, False),
    ):
        make_workbook(path, keys, votes, change)
        with pytest.raises(ValueError):
            data.read_panel(path, names)


def test_pairwise_ties_and_inversion():
    x = np.array([[2.0], [1.0], [0.0], [1.0], [3.0], [3 + 1e-9], [4.0], [3.0]])
    y = np.array([4.0, 2.0, 3.0, 2.0, 4.0, 3.0, 3.0, 3.0])
    np.testing.assert_array_equal(score.agreement(x, y).ravel(), [1.0, 0.0, 0.5, 0.5])
    np.testing.assert_array_equal(score.agreement(-x, y), 1 - score.agreement(x, y))
    with pytest.raises(ValueError):
        replay.compare(x, -x)


def test_order_cannot_pass_via_take_number_or_tied_supervision():
    x = np.zeros((1440, len(audio.ARMS)))
    panel = np.tile(np.array([[5], [1], [1], [5]]), (360, 10))
    x[:, 0] = x[:, audio.ARMS.index("acted")] = panel[:, 0]
    x[:, audio.ARMS.index("first")] = np.tile([1, 0], 720)
    balanced = score.assess(x, panel)
    assert balanced["decision"] == {"ordered_evidence": True, "perceptual_advantage": False}
    assert balanced["all"]["arms"]["first"]["concordance"] == 0.5
    assert balanced["all"]["arms"]["literal"]["pooled_pearson"] is None
    assert balanced["legacy"]["support"]["pairs"] == 150
    assert balanced["all"]["support"]["ratings"] == 14400
    assert balanced["all"]["arms"]["ordered"]["pooled_spearman"] == pytest.approx(1)
    assert balanced["all"]["arms"]["ordered"]["breakdown"]["emotion"]["1"]["pairs"] == 48
    x[:, audio.ARMS.index("first")] = x[:, 0]
    assert not score.assess(x, panel)["decision"]["ordered_evidence"]
    with pytest.raises(ValueError):
        score.assess(x[:-1], panel)
    with pytest.raises(ValueError):
        score.assess(x, panel.astype(float))


def test_actor_bootstrap_moves_thirty_pairs_together():
    credits = np.zeros((720, len(audio.ARMS)), dtype=np.float64)
    credits[:360, 0] = 1
    credits[:, 1] = credits[:, 0]
    ci, deltas = score.intervals(credits)
    assert ci[0, 1] - ci[0, 0] > 0.3
    np.testing.assert_array_equal(deltas[1], [0, 0])
    np.testing.assert_allclose(24 * ci[0], np.round(24 * ci[0]), atol=1e-10)


def test_receipt_locks_precede_access(tmp_path, monkeypatch):
    paths = {s: tmp_path / f"{s}.json" for s in cli.STAGES}
    monkeypatch.setattr(cli, "RECEIPTS", paths)
    monkeypatch.setattr(cli, "_committed", lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    monkeypatch.setattr(cli, "signature", lambda: {"fixed": True})
    monkeypatch.setattr(cli, "_score", lambda prior: pytest.fail("Unexpected rating access"))
    with pytest.raises(FileNotFoundError):
        cli.run("score")
    paths["fit"].write_text(json.dumps({
        "study": "P51B", "stage": "fit", "sources": {"fixed": False}, "ancestors": {},
    }))
    with pytest.raises(ValueError, match="Incompatible"):
        cli.run("predict")
    with pytest.raises(FileExistsError):
        cli.run("fit")


def test_private_arrays_cannot_be_overwritten_or_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    fingerprint = cli._store("fit", x=np.ones(2))
    with pytest.raises(FileExistsError):
        cli._store("fit", x=np.arange(2))
    with pytest.raises(ValueError, match="Malformed"):
        cli._load("fit", fingerprint, {"x": ((3,), np.float64)})
    (tmp_path / "fit.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        cli._load("fit", fingerprint, {"x": ((2,), np.float64)})


def _simulated_records(tmp_path):
    records = crema()
    train = data.training(records)
    rows = voice_rows(train)
    with (tmp_path / data.CSV.name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows[::-1])
    manifest = []
    lookup = {}
    emotions = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgusted", "surprised")
    for i, name in enumerate(reversed(data.official_names())):
        actor, line, emotion, level, take = replay._keys(name)
        item = {
            "emotion": emotions[emotion - 1], "intensity": ("normal", "strong")[level - 1],
            "voice": f"a{actor:02}", "sentence": line - 1, "repetition": take,
            "file": f"target/clip{i}.wav",
        }
        uid = f"ravdess_clip{i}"
        manifest.append(item)
        lookup[name] = {"id": uid}
        records.append({"corpus": "ravdess", "id": uid, "path": item["file"]})
    (tmp_path / data.rav.MANIFEST.name).write_text(json.dumps(manifest))
    return records, lookup


def test_all_stages_on_simulated_twins(tmp_path, monkeypatch):
    records, lookup = _simulated_records(tmp_path)
    x = frames(len(records))
    paths = {s: tmp_path / f"{s}.json" for s in cli.STAGES}
    monkeypatch.setattr(cli, "RECEIPTS", paths)
    monkeypatch.setattr(cli, "signature", lambda: {"simulated": True})
    monkeypatch.setattr(cli, "_committed", lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    monkeypatch.setattr(data, "ROOT", tmp_path / "private")
    monkeypatch.setattr(data, "inventory", lambda: records)
    monkeypatch.setattr(data, "active_rows", lambda rows, indices: (x[i] for i in indices))
    monkeypatch.setattr(data, "verified", lambda path: tmp_path / path.name)
    monkeypatch.setattr(data.rav, "records", lambda: lookup)
    cli.run("fit")
    cli.run("predict")
    predictions = json.loads(paths["predict"].read_bytes())["result"]
    assert predictions["shape"] == [1440, 11]
    assert predictions["order"] == data.alignment()
    scores = cli._frozen_scores({"predict": predictions})
    np.testing.assert_array_equal(scores[:60, audio.ARMS.index("foreign")], scores[60:120, 0])
    np.testing.assert_array_equal(scores[-60:, audio.ARMS.index("foreign")], scores[:60, 0])
    names = data.official_names()
    panel = np.random.default_rng(932).integers(1, 6, (1440, 10))
    make_workbook(tmp_path / data.BOOK.name, names[::-1], panel[::-1])
    cli.run("score")
    cli.run("replay")
    checked = json.loads(paths["replay"].read_bytes())["result"]
    assert checked["verified_scores"] == 15840 and checked["verified_pair_directions"] == 7920
    assert checked["ratings_verified"] == 14400
    assert checked["independent_pair_counts_and_intervals"]
    metrics = json.loads(paths["score"].read_bytes())["result"]["metrics"]
    metrics["all"]["arms"]["ordered"]["wins"] += 1
    with pytest.raises(ValueError, match="Independent paired counts"):
        replay.recount(scores, panel, names, metrics)
