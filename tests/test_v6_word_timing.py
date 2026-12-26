from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_word_timing

    return v6_word_timing


def test_compare_only_spans_with_full_followup_inside_original_chunk(timing):
    panel = SimpleNamespace(spans=np.array([[0, 4, 6], [0, 1, 2], [1, 2, 5]]),
                            y=np.array([2, 0, 1]), teams=np.array([3, 3, 2]), vocab=["a", "b", "c"])
    kept = timing.interior(panel, 9, 4)
    np.testing.assert_array_equal(kept.spans, [[0, 1, 2], [1, 2, 5]])
    np.testing.assert_array_equal(kept.y, [0, 1])
    np.testing.assert_array_equal(kept.teams, [3, 2])
    assert kept.vocab == panel.vocab
    with pytest.raises(ValueError):
        timing.later(np.zeros((2, 9, 1)), kept, 5, 256)
    with pytest.raises(ValueError):
        timing.later(np.zeros((2, 9, 1)), kept, -2, 256)
