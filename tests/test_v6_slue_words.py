import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_slue_words as words


def test_resume_skips_immutable_transcripts_and_rejects_input_changes(tmp_path):
    path = tmp_path / "batch.json"
    marker = {"request": 21, "length": 4}
    values = ["yes", "no", "", "two"]
    calls = []

    def transcribe(x):
        calls.append(x)
        return values[x]

    with pytest.raises(RuntimeError):
        words.transcribe_part(path, marker, iter([0, 1]), transcribe)
    assert words.transcribe_part(path, marker, iter(range(4)), transcribe) == values
    assert calls == [0, 1, 2, 3]
    assert words.transcribe_part(path, marker, None, None) == values
    with pytest.raises(ValueError):
        words.transcribe_part(path, marker | {"request": 22}, None, None)
    x = json.loads(path.read_text())
    x["words"][0] = "changed"
    path.write_text(json.dumps(x))
    with pytest.raises(ValueError):
        words.transcribe_part(path, marker, None, None)


def test_logits_in_the_released_order_and_count_empty_outputs():
    token = SimpleNamespace(encode=lambda s: SimpleNamespace(ids=[0, 90, 2]))

    def run(_, feed):
        np.testing.assert_array_equal(feed["input_ids"], [[0, 90, 2]])
        np.testing.assert_array_equal(feed["attention_mask"], [[1, 1, 1]])
        return [np.array([[-0.9, 0.2, 1.6]])]

    model = SimpleNamespace(run=run)
    assert words.sentiment(model, token, "yup") == pytest.approx(2.5)
    assert words.sentiment(None, None, "  ") == 0
