from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def delivery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_stress_decode

    return v6_stress_decode


def test_forced_reference_without_a_path_never_scores_even_spacing(delivery):
    example = "Back to back."
    wave = np.zeros(16000, dtype="f")
    result = delivery.force(example, wave, lambda _, t: t)
    assert result.text == example and result.words == [] and result.source == "locked"
    with pytest.raises(ValueError):
        delivery.force("1:25.", wave, lambda _, t: t)


def test_output_keeps_occurrences_distinct_and_sends_no_hidden_fields(delivery):
    def shifted(_, t):
        return replace(t, words=[replace(w, start=w.start + .04) for w in t.words])
    aligned = delivery.force("Back to back.", np.zeros(16000, dtype="f"), shifted)
    rows = [vars(w).copy() for w in aligned.words]
    rows[0]["focus_id"] = 8
    rows[-1]["focus_id"] = 241
    rows[-1]["label"] = "test"
    out = delivery.output_words({"words": rows})
    assert [r["text"] for r in out] == ["Back", "to", "back."]
    assert [r.get("focus_id") for r in out] == [8, None, 241]
    assert set(out[2]) == {"text", "start", "end", "focus_id"}
