from __future__ import annotations

import codecs
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal

from scripts.reasoning_ifadv_support import (
    Recording,
    Stop,
    Turn,
    function,
    require,
    single_word,
)

NS = 1_000_000_000
DURATION = 900 * NS
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
VALUE = re.compile(rf'(?:"(?:[^"]|"")*"|<exists>|{NUMBER})')
IDENTIFIER = re.compile(r"DV([AB])([1-9][0-9]?)([FM][0-9]{2}[A-Z]{1,2})([0-9]{0,2})", re.ASCII)
CHUNK = re.compile(IDENTIFIER.pattern + r"C", re.ASCII)
ROLE = {
    "ort": "orthography",
    "orthography": "orthography",
    "orthografie": "orthography",
    "fct": "function",
    "function": "function",
    "functie": "function",
    "func": "function",
}
DELIMITER = re.compile(r"[\s:.|_-]+")


@dataclass(frozen=True, slots=True, repr=False)
class Tier:
    name: str
    intervals: tuple[tuple[int, int, str], ...]
    point: bool


def fields(text):
    for line in text.splitlines():
        raw = line.strip()
        if not raw or raw.startswith("!") or raw == "item []:":
            continue
        if re.fullmatch(r"(?:item|intervals|points)\s*\[\d+\]\s*:", raw):
            continue
        if not raw.startswith('"'):
            raw = re.sub(r"^(?:[A-Za-z ]+:\s*)?[A-Za-z ]+\s*=\s*", "", raw)
            raw = re.sub(r"^tiers\?\s*", "", raw)
        match = VALUE.match(raw)
        require(match, "grid_field")
        suffix = raw[match.end():].strip()
        require(not suffix or suffix.startswith("!"), "grid_field")
        yield match.group()


def number(value):
    require(len(value) <= 40 and re.fullmatch(NUMBER, value), "grid_time")
    seconds = Decimal(value)
    require(0 <= seconds <= 901 and -40 <= seconds.as_tuple().exponent <= 3, "grid_time")
    return int((seconds * NS).to_integral_value(rounding=ROUND_HALF_EVEN))


def count(value, maximum):
    require(re.fullmatch("[0-9]{1,6}", value) and int(value) <= maximum, "grid_count")
    return int(value)


def quoted(value):
    require(value.startswith('"') and value.endswith('"'), "grid_string")
    return value[1:-1].replace('""', '"')


def parse(data):
    try:
        encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
        stream = fields(data.decode(encoding))
        require(quoted(next(stream)) in {"ooTextFile", "ooTextFile short"}, "grid_format")
        require(quoted(next(stream)) == "TextGrid", "grid_class")
        require(number(next(stream)) == 0 and number(next(stream)) == DURATION, "grid_domain")
        require(next(stream) == "<exists>", "grid_empty")
        n = count(next(stream), 128)
        require(n > 0, "grid_empty")
        tiers = []
        for _ in range(n):
            kind, name = quoted(next(stream)), quoted(next(stream))
            require(kind in {"IntervalTier", "TextTier"}, "grid_tier")
            require(number(next(stream)) == 0 and number(next(stream)) == DURATION, "tier_domain")
            is_point = kind == "TextTier"
            entries = []
            cursor = -1 if is_point else 0
            for _ in range(count(next(stream), 100_000)):
                start = number(next(stream))
                if is_point:
                    require(cursor < start <= DURATION, "grid_point")
                    cursor = start
                    quoted(next(stream))
                else:
                    end = number(next(stream))
                    require(cursor == start < end <= DURATION, "grid_partition")
                    cursor = end
                    entries.append((start, end, quoted(next(stream)).strip()))
            require(is_point or cursor == DURATION, "grid_coverage")
            tiers.append(Tier(name, tuple(entries), is_point))
        require(next(stream, None) is None, "grid_trailing")
        return tiers
    except UnicodeError:
        raise Stop("grid_encoding") from None
    except StopIteration:
        raise Stop("grid_truncated") from None


def schema(tiers):
    totals = Counter(grids=1)
    for tier in tiers:
        fields = DELIMITER.split(tier.name.strip())
        totals["point_tiers" if tier.point else "interval_tiers"] += 1
        totals["intervals"] += len(tier.intervals)
        totals["tier_full_identity"] += any(IDENTIFIER.fullmatch(field) for field in fields)
        totals["tier_identity_fragment"] += bool(IDENTIFIER.search(tier.name))
        totals["tier_bare_identity"] += bool(IDENTIFIER.fullmatch(tier.name))
        totals["tier_word_or_phone"] += any(field.casefold() in {"awd", "fon", "word", "words", "wrd", "phn"} for field in fields)
        for role in {ROLE.get(field.casefold()) for field in fields} - {None}:
            totals["tier_named_" + role] += 1
        for _, _, value in tier.intervals:
            if value:
                totals["occupied_intervals"] += 1
                totals["chunk_code_intervals"] += bool(CHUNK.fullmatch(value))
                totals["embedded_chunk_code"] += bool(CHUNK.search(value))
    return totals


def identities(tiers, session, left_suffix):
    speakers = defaultdict(set)
    for tier in tiers:
        for match in IDENTIFIER.finditer(tier.name):
            side, number, speaker, _ = match.groups()
            require(int(number) == session, "wrong_session")
            speakers[side].add(speaker)
    require(set(speakers) == {"A", "B"} and all(len(keys) == 1 for keys in speakers.values()), "unverified_dyad")
    keys = tuple(next(iter(speakers[side])) for side in ("A", "B"))
    require(keys[0][3:] == left_suffix and keys[0] != keys[1], "speaker_identity")
    return Recording(session, keys, ())


def map_tier(tier, session):
    fields = DELIMITER.split(tier.name.strip())
    roles = [ROLE[field.casefold()] for field in fields if field.casefold() in ROLE]
    if not roles:
        return None
    require(not tier.point and len(fields) == 2 and len(roles) == 1, "ambiguous_role")
    ids = [match for field in fields if (match := IDENTIFIER.fullmatch(field))]
    require(len(ids) == 1, "missing_session_identity")
    side, number, speaker, _ = ids[0].groups()
    require(int(number) == session, "wrong_session")
    return roles[0], side, speaker


def payload(raw, session, side, speaker):
    if not CHUNK.search(raw):
        return raw, None
    parts = re.split(r"[\t|;: ]+", raw, maxsplit=1)
    require(len(parts) == 2 and CHUNK.fullmatch(parts[0]) and not CHUNK.search(parts[1]), "chunk_layout")
    code = CHUNK.fullmatch(parts[0])
    require(code[1] == side and int(code[2]) == session and code[3] == speaker, "chunk_identity")
    return parts[1].strip(), parts[0]


def channel(session, side, speaker, roles, stats):
    require(set(roles) == {"orthography", "function"}, "missing_role")
    spans = defaultdict(dict)
    boundaries = {}
    for role, tier in roles.items():
        for start, end, text in tier.intervals:
            if text:
                value, code = payload(text, session, side, speaker)
                if code:
                    require(boundaries.setdefault(code, (start, end)) == (start, end), "chunk_reuse")
                if value:
                    spans[start, end][role] = value, code
    turns = []
    known = 0
    for (start, end), parts in sorted(spans.items()):
        orthography, ort_id = parts.get("orthography", ("", None))
        label, fct_id = parts.get("function", ("", None))
        require(not (ort_id and fct_id) or ort_id == fct_id, "conflicting_chunk")
        matched = len(parts) == 2
        stats["matched_spans"] += matched
        stats["orthography_only"] += not label
        stats["function_only"] += not orthography
        act = function(label) if matched else None
        known += act is not None
        stats["recognized_function"] += act is not None
        stats["unknown_function"] += matched and act is None
        stats["modified_function"] += act is not None and len(act) > 1
        if turns and turns[-1].end > start:
            previous = turns.pop()
            turns.append(Turn(previous.start, max(previous.end, end), speaker, None, None))
            stats["overlapping_unlinked_spans_merged"] += 1
        else:
            turns.append(Turn(start, end, speaker, single_word(orthography), act))
    require(known > 0, "no_exact_recognized_join")
    return turns


def recording(tiers, session, left_suffix, stats):
    keys = identities(tiers, session, left_suffix).speakers
    sides = defaultdict(dict)
    for tier in tiers:
        mapping = map_tier(tier, session)
        if mapping is None:
            continue
        role, side, speaker = mapping
        require(role not in sides[side, speaker], "duplicate_role")
        sides[side, speaker][role] = tier
    require(set(sides) == {("A", keys[0]), ("B", keys[1])}, "missing_role")
    turns = []
    for (side, speaker), roles in sides.items():
        turns.extend(channel(session, side, speaker, roles, stats))
    return Recording(session, keys, tuple(turns))


def roster(recordings):
    keys = {key for r in recordings for key in r.speakers}
    require(len(keys) == 34, "roster_size")
    require(Counter(k[0] for k in keys) == {"F": 24, "M": 10}, "roster_groups")
    require(len({key[3:] for key in keys}) == len(keys), "ambiguous_letter_code")
