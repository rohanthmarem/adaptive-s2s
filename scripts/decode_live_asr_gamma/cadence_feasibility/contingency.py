from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from .eligibility import RATE, census, describe, digest
from .inventory import ICSI, ICSI_HELD, ICSI_MIXES, SPLITS, cache_inventory

NITE = "{http://nite.sourceforge.net/}"
SPELLING = re.compile("[a-z]+(?:['-][a-z]+)*")
PUNCTUATION = frozenset((".", "CM", "RQUOTE", "LQUOTE", "QUOTE", "P"))


def bounds(item):
    a = float(item.get("starttime", "nan"))
    b = float(item.get("endtime", "nan"))
    if math.isfinite(b) and 0 <= a < b and round(a * RATE) < round(b * RATE):
        return round(a * RATE), round(b * RATE)
    return None


def region(segment, words, positions, stem):
    outer = bounds(segment)
    if not outer:
        raise ValueError("Unbounded activity")
    person = segment.get("participant")
    if not person or stem.endswith("."):
        return [(*outer, "", "")]
    items = []
    for child in segment.findall(NITE + "child"):
        file, _, ref = child.attrib["href"].partition("#")
        if file != stem + ".words.xml":
            raise ValueError("Foreign word track")
        ids = re.findall(r"id\(([^)]+)\)", ref)
        if not 1 <= len(ids) <= 2 or positions[ids[0]] > positions[ids[-1]]:
            raise ValueError("Invalid timed word range")
        items.extend(words[positions[ids[0]]:positions[ids[-1]] + 1])
    result = []
    for w in items:
        token = (w.text or "").lower().replace("’", "'")
        if w.tag == "w" and w.get("c") in PUNCTUATION and not any(c.isalnum() for c in token):
            continue
        times = bounds(w)
        if (
            w.tag != "w" or w.get("c") != "W" or not SPELLING.fullmatch(token) or not times
            or w.get("trunc") == "true" or times[0] < outer[0] or times[1] > outer[1]
        ):
            return [(*outer, person, "")]
        result.append((*times, person, token))
    return result or [(*outer, person, "")]


def stream(bank, keys, meeting):
    result = []
    for key in keys:
        if not key.startswith(f"ICSIplus/Segments/{meeting}.") or not key.endswith(".segs.xml"):
            continue
        stem = Path(key).name.removesuffix(".segs.xml")
        words = list(ElementTree.fromstring(bank.read(f"ICSIplus/Words/{stem}.words.xml")))
        pos = {w.attrib[NITE + "id"]: i for i, w in enumerate(words)}
        if len(pos) != len(words):
            raise ValueError("Ambiguous annotation ids")
        for segment in ElementTree.fromstring(bank.read(key)).iter("segment"):
            result.extend(region(segment, words, pos, stem))
    if not result:
        raise ValueError("No intervals")
    return sorted(result)


def investigate(inputs, policy, checkpoint, blocked):
    from ..cadence import cohort

    held = inputs.read(ICSI_HELD)
    mixtures = inputs.read(ICSI_MIXES)
    cfg = policy["contingency"]
    inputs.check(ICSI, cfg["annotations_sha256"])
    inputs.check(SPLITS, cfg["split_archive_sha256"])
    with ZipFile(SPLITS) as z:
        training = {
            Path(s).stem for s in z.namelist()
            if s.startswith(cfg["train_directory"]) and s.endswith(".json")
        }
    if len(training) != 161 or mixtures["archive_sha"] != cfg["annotations_sha256"]:
        raise ValueError("Changed independent inventory")
    available = mixtures["audio_sha256"]
    permitted = sorted((training & set(available)) - set(held))
    prior, cache = cache_inventory(permitted)
    excluded = blocked | set(held.values()) | {available[k] for k in prior}
    rows = []
    rejected = Counter()
    with ZipFile(ICSI) as z:
        keys = z.namelist()
        for name in permitted:
            checkpoint()
            if available[name] in excluded:
                rejected["protected_or_measured"] += 1
                continue
            try:
                events = stream(z, keys, name)
            except (ValueError, KeyError, ElementTree.ParseError) as error:
                rejected[type(error).__name__] += 1
                continue
            meeting = {"meeting": name, "samples": max(b for _, b, *_ in events)}
            rows.extend(describe(cohort.candidates(events, meeting), events, available[name], "ICSI", "icsi"))
    report, witnesses = census(rows, policy["target_per_length"])
    return {
        "evaluated": True, "audio_verified": False, "candidate_meetings": len(permitted),
        "eligible_meetings": len(permitted) - sum(rejected.values()),
        "legacy_cache_matches": len(prior), "legacy_filenames": cache,
        "blocked_test_meetings": len(held), "rejected": dict(rejected),
        "meeting_digest": digest(permitted), "recording_revision": mixtures["revision"],
        "capacity": report,
    }, rows, witnesses
