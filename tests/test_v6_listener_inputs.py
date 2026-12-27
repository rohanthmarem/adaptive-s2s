import io
import wave

import numpy as np
import pytest

from scripts import v6_listener_inputs as inputs


def pcm(values, rate=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.asarray(values, dtype="<i2").tobytes())
    return data.getvalue()


def test_audio_identity_separates_duration_from_padding_and_checks_input():
    assert inputs.pcm_hash(pcm([1, 3])) != inputs.pcm_hash(pcm([1, 3, 0]))
    with pytest.raises(ValueError):
        inputs.pcm_hash(pcm([12], 8000))


def test_only_new_ids_and_nonmatching_audio_enter_ambiguous_partition():
    old = {"a": ("1", "p"), "b": ("2", "q")}
    new = old | {"c": ("1", "q"), "d": ("2", "p")}
    key = {"a": "aa", "b": "bb", "c": "cc", "d": "dd"}
    assert inputs.difference(old, new, key, key, 2) == ["c", "d"]
    for changed in ({"c": "aa"}, {"c": "dd"}, {"a": "dd"}):
        with pytest.raises(ValueError):
            inputs.difference(old, new, key, key | changed, 2)
    with pytest.raises(ValueError):
        inputs.difference(old, new | {"c": ("3", "r")}, key, key, 2)


def test_ordered_float_inputs_keep_every_frame_and_ignore_padding():
    values = np.arange(12 * 42, dtype=np.float32).reshape(12, 42)
    block = inputs.take(np.array([1, 2]), values, np.array([False, True]))
    np.testing.assert_array_equal(block["frames"], values[4:])
    assert block["ticks"].tolist() == [2]
    with pytest.raises(ValueError):
        inputs.take(np.array([2, 2]), values, np.array([True, True]))
    with pytest.raises(ValueError):
        inputs.take(np.array([1, 2]), values, np.array([1, 0]))
