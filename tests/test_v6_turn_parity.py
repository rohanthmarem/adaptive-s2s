import numpy as np
import pytest

from adaptive_s2s.turn_codes import TurnCodec
from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_turn_parity as study


def example(seed=103):
    rng = np.random.default_rng(seed)
    return TurnCodec(
        ProductVocabulary(
            np.zeros(16, "f"),
            np.ones(16, "f"),
            np.arange(16),
            rng.normal(size=(8, 128, 2)).astype("f"),
        )
    )


def test_text_selection_includes_all_readings_in_any_recording_order():
    texts = ["negative", "wh", "negative", "falling", "falling", "wh", "falling"]
    keep = study.translated(texts, 2)
    assert keep.dtype == np.bool_
    assert len({s for s, i in zip(texts, keep) if i}) == 2
    assert keep[0] == keep[2] and keep[1] == keep[-2] and keep[3] == keep[4] == keep[6]
    np.testing.assert_array_equal(study.translated(texts[::-1], 2)[::-1], keep)
    for m in (-1, 0, 4):
        with pytest.raises(ValueError):
            study.translated(texts, m)


def test_byte_matrix_keeps_trailing_zeros_and_validates_vocabulary():
    codec = example()
    ids = np.zeros((3, 8, 8), np.uint8)
    ids[0, 0, 2] = 26
    packets = [codec.pack(row) for row in ids]
    saved = study.matrix(packets)
    assert saved.shape == (3, 64) and saved.dtype == np.uint8
    assert saved[-1].tobytes() == packets[-1]
    np.testing.assert_array_equal(study.recover(codec, saved), ids)
    with pytest.raises(ValueError):
        study.recover(example(100), saved)
    with pytest.raises(ValueError):
        study.matrix([packets[0][1:], packets[1] + b"x"])
    with pytest.raises(ValueError):
        study.recover(codec, saved.astype(np.int32))
    saved[0, 4] ^= 8
    with pytest.raises(ValueError):
        study.recover(codec, saved)


def test_paired_validation_binds_replay_and_reference_order():
    codec = example()
    keys = np.array(["a" * 64, "b" * 64])
    ids = np.zeros((2, 8, 8), np.uint8)
    ids[0, 4, 0] = 52
    original = study.matrix([codec.pack(row) for row in ids])
    mask = np.array([True, True])
    record = {"offline": original, "stream": original.copy(), "keys": keys, "translate": mask}
    study.validate(codec, record, keys, ids, mask)
    for k, v in (
        ("keys", keys[::-1]),
        ("offline", original[::-1]),
        ("translate", ~mask),
        ("stream", original[:1]),
        ("labels", np.ones(2)),
    ):
        with pytest.raises(ValueError):
            study.validate(codec, record | {k: v}, keys, ids, mask)
    with pytest.raises(ValueError, match="chunk"):
        study.match([b"a"], [b"b"])
    with pytest.raises(ValueError):
        study.match([], [])


def test_reader_direction_cannot_depend_on_ground_truth():
    assert study.direction("FEMALE") == "MALE"
    assert study.direction("MALE") == "FEMALE"
    with pytest.raises(ValueError):
        study.direction("other")
