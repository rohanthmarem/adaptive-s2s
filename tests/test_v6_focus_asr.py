from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_segment_whisper_words_without_reference_strings():
    from v6_focus_asr import segments

    items = [("Thank-you", .02, .22), ("…", .22, .30), ("Mum’s", .3, .3), ("42", .38, .72)]
    rows = segments(items)
    assert [x[0] for x in rows] == ["thank", "you", "mum's"]
    assert rows[0][1] == 1 and rows[0][2] == rows[1][1]
    assert rows[1][2] == 11
    assert rows[2][2] > rows[2][1]
    assert segments([]) == []
