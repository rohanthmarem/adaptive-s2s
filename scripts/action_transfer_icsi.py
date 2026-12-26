import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from enum import StrEnum
from itertools import accumulate
from pathlib import Path
from xml.etree import ElementTree as ET

CONFIG = Path(__file__).resolve().parents[1] / "experiments/reasoning/action_transfer.json"
SPEC = json.loads(CONFIG.read_text())
RULE = SPEC["decision"]
FORMS = frozenset(RULE["word_forms"])
NITE = "{http://nite.sourceforge.net/}"
PUNCTUATION = {".", "CM", "RQUOTE", "LQUOTE", "QUOTE"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp(el, key):
    raw = el.get(key)
    return round(1000 * float(raw)) if raw else -1


def word_indices(el, filename, positions):
    for child in el.findall(NITE + "child"):
        file, _, ref = child.get("href", "").partition("#")
        match = re.fullmatch(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?", ref)
        if file != filename or not match:
            raise ValueError("Misdirected NXT word range")
        start = positions.get(match[1], -1)
        end = positions.get(match[2] or match[1], -1)
        if not 0 <= start <= end:
            raise ValueError("Missing or reversed NXT word range")
        yield from range(start, end + 1)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    actor: str
    word: str = ""
    act: str = ""
    uncertain: bool = False


class Reference:
    def __init__(self, spans, channel):
        self.spans = sorted(spans, key=lambda x: x.start)
        self.starts = [x.start for x in self.spans]
        self.ends = list(accumulate((x.end for x in self.spans), max))
        self.cues = [x for x in self.spans if x.word in FORMS and x.act and not x.uncertain]
        self.channel = channel

    def between(self, left, right):
        first = bisect_right(self.ends, left)
        stop = bisect_left(self.starts, right)
        return [x for x in self.spans[first:stop] if x.end > left]


def assignments(mrt, meeting):
    header = mrt.read(f"transcripts/{meeting}.mrt").split(b"<Transcript ", 1)[0] + b"</Meeting>"
    root = ET.fromstring(header)
    files = {x.get("Name"): x.get("AudioFile") for x in root.iter("Channel")}
    return {x.attrib["Name"]: files.get(x.get("Channel")) for x in root.iter("Participant")}


def acts_by_word(archive, stem, positions, channels, counts):
    path = f"ICSIplus/DialogueActs/{stem}.dialogue-acts.xml"
    if path not in archive.NameToInfo:
        counts["missing_act_files"] += 1
        return {}
    result = {}
    for act in ET.fromstring(archive.read(path)).iter("dialogueact"):
        actor = act.attrib["participant"]
        channel = act.get("channel", "")
        valid = (
            channel.startswith("c")
            and (channels.get(actor) or "").casefold() == f"chan{channel[1:]}.sph".casefold()
        )
        if not valid:
            counts["invalid_act_channels"] += 1
        for i in word_indices(act, stem + ".words.xml", positions):
            if i in result:
                counts["duplicate_act_links"] += 1
                result[i] = None
            else:
                result[i] = (actor, act.get("type", "")) if valid else None
    return result


def spoken(node):
    return node.tag == "vocalsound" or (node.tag == "w" and node.get("c") not in PUNCTUATION)


def add_spans(rows, words, indices, actor, acts, left, right, counts):
    bounds = [(timestamp(words[i], "starttime"), timestamp(words[i], "endtime")) for i in indices]
    for offset, index in enumerate(indices):
        node = words[index]
        if not spoken(node):
            continue
        start, end = bounds[offset]
        word = (node.text or "").casefold() if node.get("c") == "W" else ""
        counts["words"] += bool(word)
        counts["listed_words"] += word in FORMS
        if not 0 <= start < end or not actor:
            counts["uncertain_spans"] += 1
            counts["uncertain_words"] += bool(word)
            counts["uncertain_listed_words"] += word in FORMS
            lower = start if start >= 0 else next((b for _, b in reversed(bounds[:offset]) if b >= 0), left)
            upper = end if end >= 0 else next((a for a, _ in bounds[offset + 1 :] if a >= 0), right)
            if lower >= upper:
                lower, upper = min(left, lower, upper), max(right, lower, upper)
            if not 0 <= lower < upper:
                raise ValueError("Unbounded NXT occupancy")
            rows.append(Span(lower, upper, actor, uncertain=True))
            continue
        link = acts.get(index)
        if link and link[0] != actor:
            raise ValueError("Conflicting NXT segment and dialogue-act participants")
        if word in FORMS and not link:
            counts["unlinked_listed_words"] += 1
        rows.append(Span(start, end, actor, word, link[1] if link else ""))


def read_meeting(archive, mrt, meeting, counts):
    channels = assignments(mrt, meeting)
    rows = []
    for path in sorted(archive.namelist()):
        if not path.startswith(f"ICSIplus/Words/{meeting}.") or not path.endswith(".words.xml"):
            continue
        name = Path(path).name
        stem = name.removesuffix(".words.xml")
        words = list(ET.fromstring(archive.read(path)))
        positions = {node.attrib[NITE + "id"]: i for i, node in enumerate(words)}
        if len(positions) != len(words):
            raise ValueError("Duplicate NXT IDs")
        segments = ET.fromstring(archive.read(f"ICSIplus/Segments/{stem}.segs.xml"))
        if stem == meeting + ".":
            counts["unassigned_tracks"] += 1
            counts["unassigned_words"] += sum(x.get("c") == "W" for x in words)
            for segment in segments.iter("segment"):
                left, right = timestamp(segment, "starttime"), timestamp(segment, "endtime")
                if not 0 <= left < right:
                    raise ValueError("Invalid unassigned track interval")
                rows.append(Span(left, right, "", uncertain=True))
                counts["unassigned_segments"] += 1
            continue
        acts = acts_by_word(archive, stem, positions, channels, counts)
        seen = set()
        for segment in segments.iter("segment"):
            actor = segment.attrib["participant"]
            indices = list(word_indices(segment, name, positions))
            left, right = timestamp(segment, "starttime"), timestamp(segment, "endtime")
            if (
                actor not in channels
                or not 0 <= left < right
                or any(i in seen for i in indices)
                or len(indices) != len(set(indices))
            ):
                raise ValueError("Invalid NXT segment assignment")
            seen.update(indices)
            counts["segments"] += 1
            counts["act_timed_segments"] += segment.get("timing-provenance") == "dialogueact"
            if not indices:
                rows.append(Span(left, right, actor, uncertain=True))
                counts["empty_segments"] += 1
            add_spans(rows, words, indices, actor, acts, left, right, counts)
        for i, node in enumerate(words):
            if i in seen or not spoken(node):
                continue
            left = next((b for x in reversed(words[:i]) if (b := timestamp(x, "endtime")) >= 0), 0)
            right = next((a for x in words[i + 1 :] if (a := timestamp(x, "starttime")) >= 0), 2**31)
            counts["unsegmented_spans"] += 1
            add_spans(rows, words, [i], "", {}, left, right, counts)
    if not rows:
        raise ValueError("Empty ICSI meeting")
    return Reference(rows, channels)


class Censor(StrEnum):
    DURATION = "duration"
    TRUNCATED = "truncated_context"
    PRIOR = "same_speaker_prior"
    COMPETING = "other_speaker_during_token"
    OWN_GAP = "same_speaker_before_decision"
    OTHER_GAP = "other_speaker_before_decision"
    UNCERTAIN = "uncertain_timing"


@dataclass(frozen=True, slots=True)
class Outcome:
    reason: Censor | None = None
    own_ms: int = 0
    other_ms: int = 0
    target: int | None = None
    strict_shift: int | None = None
    manual_contrast: int | None = None


def covered_ms(intervals, left, right):
    total = 0
    for a, b in sorted(intervals):
        end = min(right, b)
        total += max(0, end - max(left, a))
        left = max(left, end)
    return total


def speech_outcome(ms):
    if ms >= RULE["minimum_occupancy_ms"]:
        return 1
    return 0 if ms == 0 else None


def choose(ref, cue, cut, recording_ms, isolated=False):
    low, high = RULE["duration_ms"]
    if not low <= cue.end - cue.start <= high:
        return Outcome(Censor.DURATION)
    left = cue.start - RULE["prior_same_speaker_gap_ms"]
    right = cut + RULE["horizon_ms"]
    if left < 0 or right > recording_ms or cut < cue.end:
        return Outcome(Censor.TRUNCATED)
    nearby = ref.between(left, right)
    own = [x for x in nearby if x.actor == cue.actor and x is not cue and not x.uncertain]
    others = [x for x in nearby if x.actor != cue.actor and not x.uncertain]
    if any(x.start < cue.start for x in own):
        return Outcome(Censor.PRIOR)
    if not isolated and any(x.start < cue.end and x.end > cue.start for x in others):
        return Outcome(Censor.COMPETING)
    if any(x.start < cut for x in own):
        return Outcome(Censor.OWN_GAP)
    if not isolated and any(cue.end <= x.start < cut for x in others):
        return Outcome(Censor.OTHER_GAP)
    for x in nearby:
        if x.uncertain and (not x.actor or x.actor == cue.actor or (not isolated and x.end > cue.start)):
            return Outcome(Censor.UNCERTAIN)
    same = covered_ms(((x.start, x.end) for x in own), cut, right)
    other = covered_ms(((x.start, x.end) for x in others), cut, right)
    target = speech_outcome(same)
    shift = None
    if target == 1 and not other:
        shift = 1
    if target == 0 and speech_outcome(other) == 1 and len({x.actor for x in others if x.end > cut}) == 1:
        shift = 0
    manual = target if (cue.act == "b") == (target == 0) else None
    return Outcome(None, same, other, target, shift, manual)
