from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_parse_xwaves_ignores_file_header_and_keeps_ambiguous_hesitation_label():
    from v6_ivie import points

    raw = b"nfields 1\r\n#\r\n  1.0  100 P\r\n 1.1 115 \r\n 1.24  100 #\r\n  2.0 100 %\r\n"
    assert points(raw) == {"P": [1.], "%": [2.], "#": [1.24]}
    for bad in [b"#\n1.0 100 tone", b"1.2 100 P", b"#\n2.02 100 P\n1.82 100 P", b"#\nnan 100 P"]:
        with pytest.raises(ValueError):
            points(bad)


def test_dialogues_sharing_an_accent_are_excluded_together():
    from v6_ivie import training_ids

    rows = ["b-c2-f2_6", "b-m2-f2_6", "b-m2-m1_2", "n-m2-f1_4", "n-c2-m1_3", "l-m2-m1_2"]
    assert training_ids(rows, "b-c2-f2_6") == ["n-m2-f1_4", "l-m2-m1_2"]
    with pytest.raises(ValueError):
        training_ids(rows, "l-m2-m1_2")
