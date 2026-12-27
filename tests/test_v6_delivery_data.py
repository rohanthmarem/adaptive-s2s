import numpy as np
import pytest

from scripts import v6_delivery_data as data


def pair(index=0, split="train"):
    return tuple(
        {
            "text": f"heard {index}",
            "split": split,
            "delivery": d,
            "teacher_response": r,
            "utterance_id": str(index),
        }
        for d, r in [("sarcastic", "Right."), ("sad", "I am here.")]
    )


def render(**options):
    n = options["num_audio_tokens"]
    assert options["system_prompt"] == data.PLAN["system"]
    assert not options["history"]
    assert set(options) == {"history", "num_audio_tokens", "system_prompt", "user_text"}
    assert options["user_text"].startswith("heard")
    return [31, 248070, *([248076] * n), 248071, 7]


def encode(text):
    return list(map(ord, text))


def batch(rows, split="train", renderer=render, encoder=encode):
    return data.language(rows, split, renderer, encoder, [15, 13])


def test_only_the_posteriors_differ_in_the_paired_inputs():
    values, meta = batch([pair(), pair(1)])
    assert set(values) == {"audio", "target", "pairs", "small"}
    assert values["pairs"].tolist() == [[0, 1], [2, 3]]
    assert values["audio"].shape == (4, 12)
    assert np.all(values["audio"] == values["audio"][0])
    assert values["small"].tolist() == np.eye(5)[[4, 2, 4, 2]].tolist()
    assert values["target"][0].tolist() == encode("Right.") + [15] + [248044] * 4
    assert meta == {
        "pairs": 2,
        "duplicates": 0,
        "over_limit": [],
        "max_prompt": 12,
        "max_reply": 11,
        "max_tokens": 42,
    }


def test_identical_targets_stay_in_development():
    rows = pair(0, "validation")
    rows[1]["teacher_response"] = rows[0]["teacher_response"]
    values, summary = batch([rows], "validation")
    assert np.array_equal(*values["target"])
    assert summary["duplicates"] == summary["pairs"] == 1


def test_drop_only_entire_train_pairs_with_an_overlimit_sequence():
    rows = pair()
    rows[1]["teacher_response"] = "g" * 160
    values, summary = batch([rows, pair(1)])
    assert summary["over_limit"] == ["0"]
    assert values["pairs"].tolist() == [[0, 1]]
    assert len(values["audio"]) == len(values["target"]) == len(values["small"]) == 2
    for item in rows:
        item["split"] = "validation"
    with pytest.raises(ValueError):
        batch([rows], "validation")
    with pytest.raises(ValueError):
        batch([pair()], renderer=lambda **opts: render(**opts) + [7] * 240)


def test_untrusted_payloads_cannot_inject_special_tokens_or_mix_splits():
    for rows in (pair(0, "validation"), pair(0, "test")):
        with pytest.raises(ValueError):
            batch([rows])
        with pytest.raises(ValueError):
            batch([rows], "test")
    for token in [248070, 248076, 248071, 15, 13, 248044]:
        with pytest.raises(ValueError):
            batch([pair()], encoder=lambda _, token=token: [token])
    for marker in [248070, 248071, 248076]:
        with pytest.raises(ValueError):
            batch([pair()], renderer=lambda marker=marker, **opts: render(**opts) + [marker])
    with pytest.raises(ValueError):
        batch([pair()], renderer=lambda **opts: render(**opts)[::-1])
    bad = pair()
    bad[1]["text"] = "different"
    with pytest.raises(ValueError):
        batch([bad])
    bad = pair()
    bad[0]["delivery"] = bad[1]["delivery"]
    with pytest.raises(ValueError):
        batch([bad])
