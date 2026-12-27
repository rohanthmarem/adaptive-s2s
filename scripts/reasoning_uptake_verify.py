from collections import defaultdict
from decimal import Decimal
from xml.etree import ElementTree as XML

from reasoning_uptake_data import NAME, Response

OUTCOMES = {
    1: "backchannel",
    2: "stall_fragment",
    3: "stall_fragment",
    4: "inform",
    5: "elicit",
    8: "elicit",
    11: "elicit",
    13: "elicit",
    6: "proposal",
    7: "proposal",
    9: "assess",
}


def members(node):
    return [piece.split(")")[0] for piece in node.get("href", "").split("id(")[1:]]


def decode(archive, meeting, speakers):
    onset = defaultdict(list)
    spans = defaultdict(set)
    for ch in speakers:
        prefix = f"{meeting}.{ch}"
        rows = list(XML.fromstring(archive.read("words/" + prefix + ".words.xml")))
        words = {}
        index = {}
        keys = []
        for i, entry in enumerate(rows):
            uid = entry.attrib[NAME]
            index[uid] = i
            keys.append(uid)
            if (
                entry.tag != "w"
                or entry.get("punc") == "true"
                or not (entry.text or "").strip()
            ):
                continue
            start = Decimal(entry.get("starttime", "-1"))
            end = Decimal(entry.get("endtime", "-1"))
            if start.is_finite() and end.is_finite() and 0 <= start <= end:
                times = int(start * 1000000), int(end * 1000000)
                words[uid] = times
                onset[ch].append((*times, uid))
        onset[ch].sort()
        for act in XML.fromstring(
            archive.read("dialogueActs/" + prefix + ".dialog-act.xml")
        ):
            types = []
            seq = []
            for element in act:
                if element.get("role") == "da-aspect":
                    types.extend(members(element))
                if element.tag.rsplit("}", 1)[-1] == "child":
                    refs = members(element)
                    lo, hi = index[refs[0]], index[refs[-1]]
                    seq.extend(k for k in keys[lo : hi + 1] if k in words)
            if (
                len(types) == 1
                and types[0].startswith("ami_da_")
                and types[0][7:].isdigit()
            ):
                for uid in seq:
                    spans[uid].add(
                        (act.attrib[NAME], int(types[0][7:]), seq[0], seq[-1])
                    )
    edges = defaultdict(set)
    for item in XML.fromstring(
        archive.read("dialogueActs/" + meeting + ".adjacency-pairs.xml")
    ):
        parts = defaultdict(list)
        for node in item:
            parts[node.get("role")].extend(members(node))
        for dst in parts["target"]:
            edges[dst].update(parts["source"])
    return onset, {k: next(iter(v)) for k, v in spans.items() if len(v) == 1}, edges


def follow(q, stream, acts, incoming):
    origin = acts.get(q.last.key)
    name, kind, _, last = origin or ("", 0, "", "")
    if last != q.last.key:
        name, kind = "", 0
    common = {"source_id": name, "source": kind}
    end = q.last.end
    upcoming = {}
    for ch, sequence in stream.items():
        for start, _, token in sequence:
            if start >= end and token != q.last.key:
                upcoming[ch] = (start - end, token)
                break
    gap = min((delta for delta, _ in upcoming.values()), default=4_000_001)
    if gap > 4_000_000:
        return Response("silence", **common)
    speakers = [ch for ch, (delta, _) in upcoming.items() if delta == gap]
    if len(speakers) > 1:
        return Response("tie", **common)
    if speakers[0] == q.last.channel:
        return Response("self", **common)
    word = upcoming[speakers[0]][1]
    if word not in acts or acts[word][2] != word:
        return Response("unaligned", **common)
    dst, code, _, _ = acts[word]
    return Response(
        OUTCOMES.get(code, "other"), kind, code, gap, name in incoming[dst], name, dst
    )


def independent(archive, row, source, old):
    stream, acts, incoming = decode(archive, row["meeting"], row["speakers"])
    raw = {(key, start, end, ch) for ch, v in stream.items() for start, end, key in v}
    if raw != {(e.key, e.start, e.end, e.channel) for e in source.events if e.text}:
        raise ValueError("Word times differ from independent decimal conversion")
    results = []
    for q in source.questions:
        r = follow(q, stream, acts, incoming)
        a = acts.get(q.last.key, ("",))[0] in old
        b = bool(incoming[r.target_id] & old)
        results.append((r, a, b))
    return results
