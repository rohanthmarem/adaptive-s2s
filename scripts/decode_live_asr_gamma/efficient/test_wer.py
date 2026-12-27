from __future__ import annotations

import pytest
from decode_live_asr_gamma.efficient.wer import measure


def sample():
    return [
        {"id": "a", "status": "ok", "text_digest": "good"},
        {"id": "b", "status": "ok", "text_digest": "also_good"},
    ], {
        "a": {"text_digest": "good", "edits": {"substitutions": 2}, "counts": {"ref": 10, "edits": 2}},
        "b": {"text_digest": "also_good", "edits": {"deletions": 1}, "counts": {"ref": 2, "edits": 1}},
    }


def test_exact_text_uses_pooled_word_error():
    rows, reference = sample()
    assert measure(rows, reference)["wer"] == 3 / 12


@pytest.mark.parametrize("change", [{"text_digest": "changed"}, {"status": "timeout"}])
def test_unmatched_turn_withholds_aggregate_wer(change):
    rows, reference = sample()
    rows[1].update(change)
    result = measure(rows, reference)
    assert result["wer"] is None
    assert result["matched_counts"]["words"] == 10
    assert result["unknown"] == ["b"]


def test_inconsistent_edits_rejected():
    rows, reference = sample()
    reference["a"]["counts"]["edits"] += 1
    with pytest.raises(ValueError):
        measure(rows, reference)
