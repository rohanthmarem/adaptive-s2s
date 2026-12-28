import io
import zipfile
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pytest

from scripts import v6_mcae as corpus
from scripts import v6_mcae_predict as inference
from scripts import v6_mcae_score as score


@pytest.mark.parametrize("actor,script,label", [(1, 171, 3), (6, 200, 1), (4, 40, 7), (3, 1, 2)])
def test_names_bind_actor_script_and_mandarin_class_permutation(actor, script, label):
    name = f"{actor}{label}{script:03}"
    key = corpus.parse(name)
    assert (key.actor, key.sentence) == (actor, script)
    assert key.emotion == [4, 3, 0, 2, 5, 1, 6][label - 1]
    assert key.name() == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        "13",
        "13000",
        "61201",
        "1101",
        "110011",
        "73001",
        "18001",
        "1111a",
        "０１００１",
        "/11001",
        "11001.wav",
    ],
)
def test_invalid_labels_never_enter_the_panel(name):
    with pytest.raises(ValueError):
        corpus.parse(name)


def archive(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for n, values in files:
            z.writestr(n, values)
    data.seek(0)
    return data


def test_only_safe_unique_audio_names_in_deterministic_order():
    items = [
        ("a/11002.WAV", b"b"),
        ("a/11001.wav", b"a"),
        ("a/.DS_Store", b"junk"),
        ("__MACOSX/a/._11001.wav", b"x"),
    ]
    for order in (items, items[::-1]):
        assert list(corpus.members(archive(order), "neutral")) == [("11001", b"a"), ("11002", b"b")]
    for n in (
        "a/13001.wav",
        "other/11002.wav",
        "a/x11001.wav",
        "../11003.wav",
        "/11003.wav",
        "a/11003.mp3",
        "a/11004.wav.bak",
    ):
        with pytest.raises(ValueError):
            list(corpus.members(archive([items[0], (n, b"bad")]), "neutral"))


def test_grid_has_a_single_canonical_held_actor_script_cell_per_file():
    values = [f"{i}{k}{j:03}" for i, j, k in product(range(1, 7), range(1, 201), range(1, 8))]
    spec = dict(corpus.PUB, validated=8400)
    summary = corpus.grid(values, spec)
    assert summary["actor"] == [1400] * 6 and summary["class"] == [1200] * 7
    with pytest.raises(ValueError):
        corpus.grid([values[1]] + values[1:], spec)
    with pytest.raises(ValueError):
        corpus.grid(values[:-1], spec)


def test_count_contrast_is_declared_before_ratings():
    pub = corpus.PUB
    assert sum(pub["table4"]) == sum(pub["valid_by_actor"]) == pub["validated"] == 6675
    assert sum(pub["body"]) == 6190
    assert sum(pub["actors"]) == pub["assessed"] == 8379
    assert len(inference.prediction_names()) == 46
    assert set(inference.prediction_names()) == {
        n
        for g in inference.frozen.STUDIES
        for family in inference.frozen.families(g).values()
        for n in family
    }


def test_wav_and_decoded_channels_are_both_accounted_for():
    import soundfile as sf

    def wave(x):
        f = io.BytesIO()
        sf.write(f, x, 48000, format="WAV", subtype="FLOAT")
        return corpus.inspect_wave(f.getvalue())

    zeros = np.zeros(16000, dtype=np.float32)
    stereo = np.column_stack((zeros, zeros))
    assert wave(zeros)[0] == (48000, 1, "FLOAT")
    assert wave(stereo)[0] == (48000, 2, "FLOAT")
    assert wave(zeros)[1] != wave(stereo)[1]
    for x in [zeros[:6], np.column_stack((zeros, stereo)), np.full(len(zeros), np.nan)]:
        with pytest.raises(ValueError):
            wave(x)


def test_sealed_public_snapshot_table_is_complete():
    assert len(corpus.files(False)) == 7
    assert len(corpus.files(True)) == 6
    assert all(x.endswith(".zip") for x in corpus.files(False))
    assert all(x.endswith(".csv") for x in corpus.files(True))
    assert len(set(corpus.files(False)) & set(corpus.files(True))) == 0


def test_fetch_checks_hash_and_byte_count_even_for_a_cached_path(tmp_path):
    import hashlib

    path = Path(tmp_path) / "sample.zip"
    path.write_bytes(b"known")
    stamp = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": 5}
    assert corpus.check_file(path, stamp) == path
    for change in ({"sha256": "0" * 64}, {"bytes": 2}):
        with pytest.raises(ValueError):
            corpus.check_file(path, stamp | change)


def test_filter_disagreement_at_integer_rater_boundaries():
    for correct, other, accepted in (
        (17, 12, (False, False)),
        (18, 15, (True, False)),
        (18, 18, (False, False)),
        (19, 17, (True, True)),
        (19, 18, (False, False)),
        (40, 0, (True, True)),
    ):
        counts = [other, 0, 0, 0, correct, 0, 40 - other - correct]
        assert score.inclusion(counts, 4) == accepted
    for invalid in [[0] * 7, [5] * 8, [-1, 1, 0, 0, 40, 0, 0], [0.5, 0.5, 0, 0, 39, 0, 0]]:
        with pytest.raises(ValueError):
            score.inclusion(invalid, 2)


def rater(i):
    return {
        "filename": "13001",
        "username": str(20230001 + i),
        "emotionresult": "anger",
        "intensity": "7",
    }


def test_votes_are_distinct_valid_and_complete():
    rows = [rater(i) for i in range(40)]
    counts, people = score.accumulate(rows, 1)
    assert len(people) == 40 and list(counts["13001"]) == [40, 0, 0, 0, 0, 0, 0]
    for defect in (
        {"filename": "23001"},
        {"username": ""},
        {"username": rater(1)["username"]},
        {"emotionresult": "other"},
        {"intensity": "0"},
        {"intensity": "10"},
        {"intensity": "1.2"},
    ):
        with pytest.raises(ValueError):
            score.accumulate([rows[0] | defect, *rows[1:]], 1)
    for broken in (rows[:-1], rows + [rater(40)], []):
        with pytest.raises(ValueError):
            score.accumulate(broken, 1)


def test_only_distinct_majorities_for_identical_speaker_and_sentence():
    names = ["11003", "12003", "13003", "14003", "15003", "11004", "22003"]
    keys = [corpus.parse(n) for n in names]
    votes = np.eye(7)[[4, 3, 3, 0, 5, 1, 2]]
    votes[3] = [0.5, 0.5, 0, 0, 0, 0, 0]
    for order in permutations(range(4)):
        idx = np.array([*order, 4, 5, 6])
        matches = score.pair_design([keys[i] for i in idx], votes[idx])
        assert len(matches) == 5
        assert {tuple(sorted((idx[i], idx[j]))) for i, j, _, _ in matches} == {
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 4),
            (2, 4),
        }
        assert all((votes[idx[i], c], votes[idx[j], d]) == (1, 1) for i, j, c, d in matches)
    with pytest.raises(ValueError):
        score.pair_design(keys, votes[:-1])


def test_actor_weighting_differs_from_pooled_when_the_panel_is_unbalanced():
    actors = np.array([1, 1, 1, 1, 2, 2, 3, 3])
    lines = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    values = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 6.0, 6.0])
    design = score.Design(actors, lines, 600, 817)
    result = design.effect(values)
    assert result["delta"] == pytest.approx(3)
    assert result["pooled"] == pytest.approx(2.25)
    assert result["leave_one_out"] == [1.5, 4.5]
    assert result["by_actor"] == [0.0, 3.0, 6.0]
    assert result["sign_p"] == 0.5
    assert result == score.Design(actors, lines, 600, 817).effect(values)
    assert score.sign_test(np.ones(6)) == 0.03125
    assert score.sign_test(np.zeros(6)) == 1
    for y in (values[:-1], np.full(8, np.nan), np.ones((8, 1)), np.full(8, np.inf)):
        with pytest.raises(ValueError):
            design.effect(y)


def test_crossed_draws_with_missing_actors_cannot_silently_narrow_intervals():
    study = score.Design(np.array([1, 1, 1, 2, 2, 3]), np.array([1, 2, 3, 1, 2, 3]), 600, 817)
    with pytest.raises(ValueError, match="Too few supported"):
        study.effect(np.array([0.0, 0.0, 0.0, 3.0, 3.0, 6.0]))


def test_crossed_interval_reweights_sentences_identically_for_all_actors():
    actors = np.array([1, 1, 1, 2, 2, 2])
    lines = np.array([1, 2, 2, 1, 1, 2])
    x = np.array([1, 2, 3, 5, 6, 7], dtype=float)
    design = score.Design(actors, lines, 500, 412)
    boot = []
    for a, b in zip(design.people, design.scripts, strict=True):
        selected = []
        for actor in np.repeat([1, 2], a):
            values = []
            for sentence in np.repeat([1, 2], b):
                values.extend(x[(actors == actor) & (lines == sentence)])
            selected.append(np.mean(values))
        boot.append(np.mean(selected))
    assert design.effect(x)["crossed_ci"] == pytest.approx(np.quantile(boot, [0.025, 0.975]))


def test_gate_needs_all_diagnostics_and_the_registered_direction():
    ce = {"delta": -0.025, "ci": [-0.04, -0.002], "crossed_ci": [-0.05, -0.003], "sign_p": 0.03125}

    def take(majority=0, **overrides):
        return all(
            score.gate(
                {"listener_ce": ce | overrides, "majority_accuracy": {"delta": majority}}
            ).values()
        )

    assert take()
    assert not take(delta=-0.01999)
    assert not take(majority=-0.001)
    assert not take(sign_p=0.0625)
    assert not take(ci=[-0.04, 0.0])
    assert not take(crossed_ci=[-0.05, 0.01])
