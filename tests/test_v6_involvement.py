from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest


@pytest.fixture
def involvement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_involvement

    return v6_involvement


def test_nested_icsi_segments_count_each_timed_word_once(involvement, tmp_path):
    from prepare_icsi import annotations
    from v6_involvement_data import participation

    namespace = 'xmlns:nite="http://nite.sourceforge.net/"'
    seg = '<segment participant="p" starttime="1" endtime="2">'
    words = '<w nite:id="1" c="W" starttime="1.2" endtime="1.7">um</w>'
    with ZipFile(tmp_path / "sample.zip", "w") as z:
        z.writestr("ICSIplus/Segments/test.A.segs.xml",
                   f'<root {namespace}>{seg}{seg}<nite:child href="#id(1)"/></segment></segment></root>')
        z.writestr("ICSIplus/Words/test.A.words.xml", f"<root {namespace}>{words}</root>")
    with ZipFile(tmp_path / "sample.zip") as z:
        assert annotations(z, "test")[0] == [(1.2, 1.7, "filler", "p", "um")]
    events = {"start": np.array([0, 1]), "end": np.array([2, 3]), "speaker": np.array(["p", "q"])}
    assert participation(events, "p", 0, 2) == pytest.approx(2 / 3)
    assert participation(events, "p", 4, 5) == 0


def test_paired_speaker_auc_weights_people_equally_and_ignores_one_class(involvement):
    def row(speaker, event, pred, meeting="a"):
        return dict(speaker=speaker, meeting=meeting, label=event, scores={"v5": 0.4, "new": pred})

    rows = [row("A", True, 1), row("A", False, 0)] * 5
    rows.extend([row("B", True, 0), row("B", False, 1, "b"), row("C", True, 1)])
    result = involvement.compare(rows, 1000)
    assert result["scored"] == 12
    assert result["speakers"] == 2
    assert result["models"]["new"]["auc"] == 0.5
    assert result["models"]["new"]["delta_ci95"] == [-0.5, 0.5]
    restricted = involvement.compare(rows, 1000, True)
    assert restricted["models"]["new"]["auc"] == 1
    assert "ci95" not in restricted["models"]["new"]
    with pytest.raises(ValueError, match="both labels"):
        involvement.compare(rows[:1], 10)


def test_icsi_channel_change_is_paired_by_participant_and_timing(involvement):
    def rows(clean):
        return [dict(speaker=person, meeting="a", start=i, end=i + 1, label=i, scores={"s": i if clean else 1 - i})
                for person in ["A", "B"] for i in [0, 1]]

    result = involvement.paired_channels(rows(False), rows(True)[::-1], 1000)
    assert result["s"] == {"delta": 1, "better": 2, "delta_ci95": [1, 1]}
    with pytest.raises(ValueError, match="misaligned"):
        involvement.paired_channels(rows(False), rows(True)[:-1], 1000)
