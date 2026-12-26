import sys
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from policy_check_responses import ID, Act, first_responses, timed_acts


def test_linked_inform_must_follow_the_source_and_come_from_another_person():
    acts = {
        "source": Act("A", 5, 2.0, 3.0),
        "self": Act("A", 4, 3.0, 4.0),
        "overlap": Act("B", 4, 2.9, 4.0),
        "earliest": Act("C", 9, 3.1, 3.5),
        "inform": Act("D", 4, 3.6, 4.5),
        "late": Act("D", 4, 8.01, 9.0),
    }
    links = []
    for target in ("late", "overlap", "self", "absent", "inform", "earliest"):
        link = Element("adjacency-pair")
        SubElement(link, "pointer", role="source", href="A.xml#id(source)")
        SubElement(link, "pointer", role="target", href=f"B.xml#id({target})")
        links.append(link)
    assert first_responses(acts, links[:4]) == {}
    assert first_responses(acts, links) == {"source": "earliest"}
    assert first_responses(acts, reversed(links)) == {"source": "earliest"}


def test_unspoken_markers_stalls_and_fragments_do_not_count_as_information():
    words = [
        Element("w", {ID: "a", "starttime": "1", "endtime": "1.5"}),
        Element("w", {ID: "b", "starttime": "1.5", "endtime": "2"}),
        Element("w", {ID: "p", "punc": "true", "endtime": "9"}),
    ]
    acts = []
    for code in (2, 3, 4):
        node = Element("dact", {ID: f"k{code}"})
        SubElement(node, "pointer", role="da-aspect", href=f"da-types.xml#id(ami_da_{code})")
        SubElement(node, "child", href="A.xml#id(a)..id(p)")
        acts.append(node)
    assert dict(timed_acts(words, acts, "A")) == {"k4": Act("A", 4, 1, 2)}
