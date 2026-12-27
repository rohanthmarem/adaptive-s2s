from __future__ import annotations

import hashlib
import re
from pathlib import Path

from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.gold import DATA, corpus, source, treebank

DEV = {
    name: (DATA[name][0].replace("-test.", "-dev."), checksum)
    for name, checksum in (
        ("ewt", "de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12"),
        ("gum", "3d82f594c1945994230f6376ef5f7251954764e692fb063cddf4f698ee286f91"),
    )
}
RELATIONS = {"flat", "fixed", "nummod", "goeswith"}


def development_source(folder, name, fetch=False):
    url, checksum = DEV[name]
    path = folder / Path(url).name
    if fetch and not path.exists():
        from urllib.request import urlopen

        with urlopen(url, timeout=8) as handle:
            raw = handle.read(3_000_001)
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unexpected UD development bytes")
    if fetch and not path.exists():
        with path.open("xb") as handle:
            handle.write(raw)
    return raw.decode()


def canonical(text):
    return speakable(text).casefold()


def previous_texts(folder, rows, measured):
    seen = {canonical(c.text) for c in cases()}
    seen.update(canonical(c.text) for c in rows)
    seen.update(canonical(c.text) for c, _ in measured)
    for name in (*DATA, "diagnostic"):
        for _, p in corpus(name, folder):
            seen.add(canonical(p.text))
            seen.update(map(canonical, p.parts))
    return seen


def validate_disjoint(test, dev):
    counts = {}
    for key in ("newdoc id", "sent_id"):
        pattern = re.compile("^# " + key + " = (.*)$", re.M)
        old, new = (set(pattern.findall(raw)) for raw in (test, dev))
        if not old or not new or old & new:
            raise ValueError("Reference and validation documents must be disjoint")
        counts[key.replace(" ", "_")] = len(new)
    return counts


def lexical_gaps(block, text):
    arcs = {}
    locations = {}
    cursor = 0
    for line in block.splitlines():
        if not line[:1].isdigit():
            continue
        fields = line.split("\t")
        key, form = fields[:2]
        if "." in key:
            continue
        i, _, last = key.partition("-")
        i = int(i)
        if not last:
            arcs[i] = fields[3], int(fields[6]), fields[7].split(":")[0]
        if i in locations:
            continue
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(form, cursor):
            return None
        end = cursor + len(form)
        for n in range(i, int(last or i) + 1):
            locations[n] = cursor, end
        cursor = end
    if cursor != len(text):
        return None
    gaps = set()
    for i, (pos, head, rel) in arcs.items():
        if not head:
            continue
        if rel not in RELATIONS and not (rel == "compound" and pos == arcs[head][0] == "PROPN"):
            continue
        a, b = sorted((locations[i], locations[head]))
        if text[a[1]:b[0]].isspace():
            gaps.add(a[1])
    return gaps


def validation(folder, name, seen, flow):
    raw = development_source(folder, name)
    flow.update(validate_disjoint(source(folder, name), raw))
    blocks = iter(raw.strip().split("\n\n"))
    for key, passage in enumerate(treebank(raw)):
        aligned = [next(blocks) for _ in passage.parts]
        flow["paragraphs"] += 1
        duplicate = canonical(passage.text) in seen or any(canonical(p) in seen for p in passage.parts)
        if duplicate:
            flow["previous_text_paragraphs"] += 1
            flow["previous_text_sentences"] += len(passage.parts)
        cursor = 0
        links = set()
        raw_text = passage.text
        for part, gap, block in zip(passage.parts, (*passage.separators, ""), aligned, strict=True):
            if "# text = " + part not in block.splitlines():
                raise ValueError("Reference offsets shifted")
            edges = lexical_gaps(block, part)
            if edges is None:
                flow["unaligned_proxy_sentences"] += 1
            else:
                links.update(len(speakable(raw_text[:cursor + i])) for i in edges)
            cursor += len(part) + len(gap)
        yield key, passage, links, "seen" if duplicate else "clean"
    if next(blocks, None) is not None:
        raise ValueError("Missing annotation blocks")
