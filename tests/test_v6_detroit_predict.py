import numpy as np
import pytest

from scripts import v6_detroit_predict as capture
from scripts.v6_cache import save


def test_predictions_require_matching_sources_and_probabilities_in_range(tmp_path):
    meta = {"ticks": 4, "arm": "small", "head": "first"}
    path = tmp_path / "x.npz"
    p = np.full((4, 2), 0.5, np.float32)
    save(path, meta, {"scores": p})
    np.testing.assert_array_equal(capture.read(path, meta), p)
    with pytest.raises(ValueError):
        capture.read(path, meta | {"head": "retrained"})
    for bad in (p[:, 0], p + 1, p[:-1], p.astype(np.float16)):
        save(path, meta, {"scores": bad})
        with pytest.raises(ValueError):
            capture.read(path, meta)


def test_line_max_has_no_excess_delay_and_uses_both_event_columns():
    p = np.zeros((80, 2), np.float32)
    p[11, 1] = 0.3
    p[12, 0] = 0.4
    p[13, 1] = 0.7
    p[14, 1] = 0.9
    p[15, :] = 1
    intervals = np.array([[9, 13], [68, 78]])
    scores = capture.line_values(p, intervals, np.square(np.arange(80, dtype=float)))
    np.testing.assert_allclose(scores["aligned"][0], [0.9, 0.4])
    np.testing.assert_allclose(scores["on_time"][0], [0.3, 0.4])
    np.testing.assert_allclose(scores["shift_5s"][1], [1.0, 1.0])
    np.testing.assert_allclose(scores["rms"][0], np.sqrt(np.mean([81, 100, 121, 144])))
    np.testing.assert_array_equal(scores["duration"], [4, 10])
    for bad in ((-1, 5), (1, 2), (76, 79)):
        with pytest.raises(ValueError):
            capture.line_values(p, np.asarray([bad]), np.zeros(len(p)))
