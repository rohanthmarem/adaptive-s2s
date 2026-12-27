import numpy as np
import pytest

from scripts.v6_rhapsodie import blocks, differences, domain, parse, tokens


def test_separate_prepared_speech_even_if_the_session_is_interactive():
    assert domain("planned", "interactive") == "planned"
    assert domain("semi-spontaneous", "interactive") == "semi_spontaneous"
    assert domain("spontaneous", "non-interactive") == "spontaneous_monologue"
    assert domain("spontaneous", "semi-interactive") == "spontaneous_dialogue"
    with pytest.raises(ValueError):
        domain("unspecified", "semi-interactive")


def test_speaker_boundaries_and_overlaps_never_create_a_phrase():
    tiers = {
        "word": [(i, i + 1.0, "voilà") for i in range(8)],
        "locuteur": [
            (0.0, 2.0, "$L1"),
            (2.0, 3.0, "$L1-$L2"),
            (3.0, 5.0, "$L2"),
            (5.0, 8.0, "$L1"),
        ],
        "prom": [(i, i + 1.0, k) for i, k in enumerate("0WWSS00S")],
        "hes": [(i, i + 1.0, "H" if i == 3 else "") for i in range(8)],
    }
    words, stats = tokens(tiers, 7.99)
    turns = list(blocks(words))
    assert list(map(len, turns)) == [2, 2, 3]
    assert stats["overlap"] == 1
    assert turns[0][1].targets == (False, True, False)
    assert turns[1][0].targets == (True, True, True)
    assert [row.start for row in words] == [0, 1, 3, 4, 5, 6, 7]


def test_grid_keeps_unmarked_syllables_and_refuses_duplicate_tiers():
    line = 'name = "hes"\nintervals: size = 1\nintervals [1]:\nxmin = 0\nxmax = 1.0\ntext = ""\n'
    assert parse(line)["hes"] == [(0.0, 1.0, "")]
    with pytest.raises(ValueError):
        parse(line + line)
    with pytest.raises(ValueError):
        parse(line.replace("size = 1", "size = 2"))


def test_comparison_requires_the_same_recordings_in_every_arm():
    data = {
        "1": {"timing": 0.1, "listeners": 0.5},
        "2": {"timing": 0.3, "listeners": 0.3},
    }
    summary = differences(data, "timing")
    assert summary["listeners"]["delta"] == pytest.approx(0.2)
    assert summary["listeners"]["wins"] == 1
    data["1"]["timing"] = np.nan
    with pytest.raises(ValueError):
        differences(data, "timing")


def test_precision_scores_tied_levels_as_one_decision():
    from scripts.v6_rhapsodie import precision

    y = np.array([0, 1, 0, 1], dtype=bool)
    scores = np.array([11, 11, 5, 12], np.uint8)
    assert precision(y, scores) == pytest.approx((1 + 2 / 3) / 2)
    assert precision(y[::-1], scores[::-1]) == pytest.approx((1 + 2 / 3) / 2)
    assert precision(y, np.ones_like(y, float)) == pytest.approx(0.5)


def test_projections_see_only_the_original_lagged_phrase_regardless_of_labels():
    from scripts.v6_rhapsodie import Word, project

    phrase = [
        Word(0.16, 0.24, "ici", "$L2", (False, False, True), 0),
        Word(0.24, 0.40, "là", "$L2", (True, True, True), 0),
    ]

    class Head:
        def predict(self, words, times, states):
            assert words == ["ici", "là"]
            assert times == [(0, 4), (4, 12)]
            np.testing.assert_array_equal(states, [[2], [3], [4]])
            return np.array([3, 5])

    pred = project(phrase, np.arange(20)[:, None], {"listeners": Head()})
    np.testing.assert_array_equal(pred["rotated"], [5, 3])


def test_bounded_waveform_conversion_matches_the_single_read(tmp_path):
    import io
    from zipfile import ZIP_DEFLATED, ZipFile

    import soundfile as sf
    import soxr

    from scripts.v6_rhapsodie import audio

    for i, samples in enumerate((65536, 2 * 65536 + 711)):
        x = np.random.default_rng(i).normal(0, 0.1, size=samples).astype(np.float32)
        buffer = io.BytesIO()
        sf.write(buffer, x, samplerate=44100, format="WAV", subtype="FLOAT")
        path = tmp_path / f"{i}.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as output:
            output.writestr("mono.wav", buffer.getvalue())
        with ZipFile(path) as source:
            actual = audio(source, "mono")
        np.testing.assert_array_equal(actual, soxr.resample(x, 44100, 16000))


def test_drop_truncated_records_whole_without_dropping_valid_silences():
    from scripts.v6_rhapsodie_audit import sensitivity

    rows = {
        "a": {
            "domain": "spontaneous_dialogue",
            "coverage": {"outside": 3},
            "ap": {"strong": {"timing": 0.1, "listeners": 0.9}},
        },
        "b": {
            "domain": "spontaneous_dialogue",
            "coverage": {"silent": 20},
            "ap": {"strong": {"timing": 0.5, "listeners": 0.6}},
        },
        "c": {
            "domain": "planned",
            "coverage": {"silent": 20},
            "ap": {"strong": {"timing": 0.3, "listeners": 0.7}},
        },
    }
    result = sensitivity(
        rows, {"a": (314.0, 247.0), "b": (14.0, 14.0), "c": (56.0, 56.0)}
    )
    assert result["untruncated"]["recordings"] == 1
    assert result["untruncated"]["vs_timing"]["listeners"]["delta"] == pytest.approx(
        0.1
    )
    assert result["leave_one_recording_out"]["max"] == pytest.approx(0.8)
    assert result["leave_one_recording_out"]["min"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        sensitivity(rows, {"a": (314.0, 247.0)})
