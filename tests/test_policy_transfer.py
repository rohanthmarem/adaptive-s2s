import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_policy_transfer import length_match
from policy_icsi import adjacency_links, interference, meeting_rows, source_before


def test_reused_pair_numbers_need_a_local_prior_source_from_another_speaker():
    assert adjacency_links("38b+.39a", "a") == ["39"]
    assert adjacency_links("39b-2+.40a", "b") == ["39"]
    sources = [
        (0, 2, "a", "Unrelated earlier section"),
        (61, 64, "b", "Should we pick"),
        (65, 67, "b", "the yellow one?"),
        (75, 78, "c", "A later question"),
    ]
    assert source_before(sources, "a", 70) == "Should we pick the yellow one?"
    assert source_before(sources, "b", 70) == ""
    assert source_before([*sources, (60, 62, "d", "Another speaker")], "a", 70) == ""


def test_icsi_parser_uses_word_boundaries_omits_punctuation_and_drops_mixed_tags():
    with ZipFile(BytesIO(), "w") as archive:
        names = []
        for owner, words, tag, link, start in [
            ("A", ["Want", "another"], "qy", "8a", 1),
            ("B", ["Well", "maybe"], "s^am", "8b", 4),
            ("C", ["Mixed", "act"], "s^aa^m", "8b", 7),
        ]:
            name = f"ICSIplus/DialogueActs/T.{owner}.dialogue-acts.xml"
            names.append(name)
            header = '<nite:root xmlns:nite="http://nite.sourceforge.net/">'
            xml = (
                header
                + "".join(
                    f'<w nite:id="w{i}" starttime="{i + start}" endtime="{i + start + 0.5}" c="W">{word}</w>'
                    for i, word in enumerate(words)
                )
                + '<w nite:id="w2" c=".">?</w></nite:root>'
            )
            archive.writestr(f"ICSIplus/Words/T.{owner}.words.xml", xml)
            archive.writestr(
                name,
                header + f'<act nite:id="{owner}" type="{tag}" adjacency="{link}" participant="{owner}" '
                f'starttime="{start}" endtime="{start + 2}"><nite:child href="file#id(w0)..id(w2)"/>'
                "</act></nite:root>",
            )
        [(row, words)] = list(meeting_rows(archive, "T", names))
        assert row["text"] == "Well maybe"
        assert row["source"] == "Want another"
        assert row["target"] == 1
        assert words == [("Well", 4, 4.5), ("maybe", 5, 5.5)]


def test_interference_ignores_self_and_detects_nested_and_adjacent_spans():
    events = [(0, 5, "word", "a", ""), (1, 4, "word", "b", ""), (2, 3, "word", "c", "")]
    observed = interference(events, "a")
    assert not observed(0, 1)
    assert observed(3.1, 3.2)
    assert not observed(4, 5)
    assert not interference(events[:1], "a")(3, 4)


def test_exact_length_ranking_gives_no_credit_for_speaker_or_length():
    rows = [
        {"speaker": owner, "text": text}
        for owner, text in (
            ("a", "One"),
            ("a", "Two"),
            ("a", "Three"),
            ("b", "Four"),
            ("a", "Five six"),
        )
    ]
    y = np.array([1, 0, 0, 1, 0])
    z = np.array([1.0, 1.0, 0, 0, 3.0])
    score = length_match(rows, y, z)
    assert score["speaker_word_count_groups"] == 1
    assert score["speakers"] == 1
    assert score["within_group_rank_accuracy"]["estimate"] == pytest.approx(0.75)
    assert length_match(rows, y, np.ones(5))["within_group_rank_accuracy"]["estimate"] == 0.5
