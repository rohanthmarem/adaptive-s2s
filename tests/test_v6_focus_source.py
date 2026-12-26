import importlib
from pathlib import Path

import pytest


@pytest.fixture
def source(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("v6_focus_source")


def test_marker_and_punctuation_do_not_change_aligner_text(source):
    plain = "They're still well-known musicians?"
    assert source.words(plain) == source.words("*They're* still well-known musicians!")
    assert source.words(plain) == ["they're", "still", "well", "known", "musicians"]
    assert source.stress("They're *still* well-*known* musicians!") == [0, 1, 0, 1, 0]
    with pytest.raises(ValueError, match="Unbalanced"):
        source.stress("They *are.")


def test_excludes_benchmark_ids_and_all_same_scripts(source):
    records = [
        {"id": "a", "text": "He *said* so.", "style": "emphasis"},
        {"id": "b", "text": "*He* said so?", "style": "emphasis"},
        {"id": "c", "text": "One, please!", "style": "emphasis"},
        {"id": "d", "text": "What?", "style": "default"},
    ]
    assert source.training(records, {"a"}) == {"c"}
    with pytest.raises(ValueError, match="Missing"):
        source.training(records, {"e"})
