import numpy as np
import pytest

from scripts import v6_transition_data as data


def clips():
    return [
        {
            "fold": k,
            "speaker": str(k),
            "corpus": "c",
            "label": emotion,
            "path": f"{k}_{emotion}_{i}",
        }
        for k in (1, 4, -1)
        for emotion in data.zed.LABELS
        for i in range(4)
    ]


def test_assembly_uses_balanced_transitions_from_individual_training_actors():
    training = data.plan(clips(), "train", 2, 17)
    assert training == data.plan(list(reversed(clips())), "train", 2, 17)
    assert len(training) == 24
    assert all(x["speaker"] == "1" for x in training)
    assert all(len(set(x["files"])) == len(x["files"]) for x in training)
    assert {
        e: sum(r["target"] == e for r in training) for e in data.zed.LABELS[1:]
    } == {"angry": 8, "happy": 8, "sad": 8}
    assert {sum(r["slots"] == seq for r in training) for seq in data.SEQUENCES} == {6}
    assert all(x["speaker"] == "4" for x in data.plan(clips(), "validation", 1, 17))
    with pytest.raises(ValueError):
        data.plan(clips(), "test", 1, 17)


def test_assembly_rejects_cross_fold_identity():
    inputs = clips()
    inputs[0]["speaker"] = "4"
    with pytest.raises(ValueError):
        data.plan(inputs, "train", 1, 17)


def test_frame_labels_conserve_nonintegral_endpoints():
    segments = {
        "a": np.ones(3831, np.float32) * 0.25,
        "b": np.ones(1713, np.float32) * 0.11,
    }
    item = {"slots": "en", "files": ["a", "b"], "target": "happy"}
    wave, Y = data.assemble(item, segments.__getitem__)
    assert wave.dtype == np.float32
    assert Y[:, 2].sum() == pytest.approx(3831 / 16000)
    assert Y[:, 0].sum() == pytest.approx(1713 / 16000)
    assert wave.shape == (len(Y) * 1280,)
    assert not wave[5544:].any()
    assert Y.sum() == pytest.approx(5544 / 16000)
