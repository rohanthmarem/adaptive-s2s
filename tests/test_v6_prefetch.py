from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def prefetch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_prefetch

    return v6_prefetch


def test_equal_recording_weight_and_balanced_order_without_labels(prefetch):
    rows = [{"meeting": name, "stop": i, "shift": i % 2} for name in ("x", "y", "z") for i in range(21)]
    cases = list(prefetch.selection(rows, 6))
    assert len(cases) == 18
    for name in ("x", "y", "z"):
        found = [(r["stop"], order) for r, order in cases if r["meeting"] == name]
        assert len({t for t, _ in found}) == len({order for _, order in found}) == 6
    for row in rows:
        row["shift"] = 1 - row["shift"]
    assert cases == list(prefetch.selection(rows, 6))


def test_partial_prefetch_saves_work_without_changing_approved_text(prefetch):
    class Words:
        def transcribe(self, audio):
            return "ready"

    for approved in (False, True):
        for decision, expected in (("off", False), ("always", True), ("predicted", True)):
            result = prefetch.replay(Words(), lambda audio, p=approved: (float(p), 0), 0.72, np.zeros(16000), decision)
            assert result["confirmed"] == approved
            assert result["requested"] == expected
            assert result["hit"] == (expected and approved)
            assert (result["answer"] is not None) == approved


def test_prefetch_rejects_different_transcripts(prefetch):
    item = {"answer": "original", "confirmed": True}
    with pytest.raises(ValueError):
        prefetch.validate({"off": item, "always": item, "predicted": item | {"answer": "different"}})
