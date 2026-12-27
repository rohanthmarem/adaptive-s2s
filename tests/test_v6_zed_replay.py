import copy

import numpy as np
import pytest

from scripts import v6_zed_replay as replay


def test_blind_pack_requires_native_rate_and_covers_the_last_partial_tick():
    import io

    import soundfile as sf

    stream = io.BytesIO()
    sf.write(stream, np.zeros(3250), 16000, format="WAV")
    x = replay.pcm(stream.getvalue())
    assert len(x) == 3250
    file = io.BytesIO()
    sf.write(file, np.zeros(3250), 8000, format="WAV")
    with pytest.raises(ValueError):
        replay.pcm(file.getvalue())
    assert replay.boundaries([3250, 1280]).tolist() == [0, 3, 4]


def test_decisions_are_bound_to_files_before_annotations_and_keep_repeated_speakers():
    examples = {
        "spk3_2": {
            "duration": 0.16,
            "emotion": [{"emo": "sad", "start": 0.04, "end": 0.12}],
        },
        "spk3_3": {
            "duration": 0.24,
            "emotion": [{"emo": "angry", "start": 0.0, "end": 0.16}],
        },
    }
    ids = sorted(examples)
    rows, ref, keys = replay.references(ids, [2560, 3840], examples)
    assert keys == ["spk3", "spk3"]
    assert len(rows) == len(ref) == 2
    np.testing.assert_allclose(ref[0], [[0.04, 0, 0, 0.04], [0.04, 0, 0, 0.04]])
    for bad in [["spk3_2", "spk3_2"], ["spk3_2"]]:
        with pytest.raises(ValueError):
            replay.references(bad, [2560, 3840], examples)
    altered = copy.deepcopy(examples)
    altered["spk3_2"]["duration"] = 0.25
    with pytest.raises(ValueError):
        replay.references(ids, [2560, 3840], altered)


def test_matched_comparisons_keep_all_labels_and_no_tolerance_collar():
    import itertools

    ids = [f"spk{i // 2}_1{i}" for i in range(6)]
    samples = [6400] * 6
    items = {
        k: {"duration": 0.4, "emotion": [{"emo": kind, "start": 0.08, "end": 0.32}]}
        for k, kind in zip(ids, itertools.cycle(["happy", "angry", "sad"]))
    }
    rows, ref, speakers = replay.references(ids, samples, items)
    probs = [r / 0.08 for r in ref]
    refname = "v5_causal_prefix"
    outcome = replay.estimate(
        rows,
        ref,
        speakers,
        {"guided_medium232": probs, refname: replay.study.constant([5] * 6, 0)},
        "guided_medium232",
    )
    assert outcome["arms"][refname]["EDER"] == pytest.approx(0.6)
    assert outcome["primary"]["mean"] == pytest.approx(-0.6)
    assert outcome["primary"]["speakers"] == 3
    assert outcome["arms"]["guided_medium232"]["late"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        replay.estimate(
            rows,
            ref,
            speakers,
            {"guided_medium232": probs[:-1], refname: probs},
            "guided_medium232",
        )


def test_paper_example_with_the_transition_rounded_to_an_80ms_boundary():
    y = replay.zed.reference(1.22, "angry", 0.39, 1.1)
    observed = np.arange(len(y)) * 0.08
    pred = (observed >= 0.6).astype(int)
    score = replay.zed.observation(y, np.eye(4)[pred])
    assert score["EDER"] == pytest.approx((0.64 - 0.39 + 0.12) / 1.22)
