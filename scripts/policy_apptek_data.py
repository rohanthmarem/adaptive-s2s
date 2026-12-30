from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from scripts import policy_spokenwoz as io
from scripts.policy_spokenwoz_data import canonical, digest


ROOT = Path("experiments/policy/apptek")
PROTOCOL = "e831f86498d89cda5b199e9d8874a0708453953daa6c5dffc81c6d270b9923b4"
PLAN = io.json_object(io.checked(ROOT / "plan.json", PROTOCOL, 65536))
HELD = PLAN["sources"]["held"]
TRAIN = PLAN["sources"]["train"]
EXEC = PLAN["execution"]
SCORE = PLAN["score"]
SUPPORT = SCORE["support"]
ROLES = ("customer", "agent")
SIDES = ("fit", "held")


def key(value):
    return digest(canonical(value))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def words(text):
    require(type(text) is str, "invalid_reference")
    plain = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", re.sub(r"<[^>]*>", " ", plain)))


def identifier(value):
    require(type(value) is str and value == value.strip() and 0 < len(value) <= 256, "bad_identity")
    item = unicodedata.normalize("NFKC", value).casefold()
    require(item not in {"?", "-", "-1", "unknown", "none", "n/a", "null", "nan", "na", "unk",
                         "unavailable", "anonymous", "unspecified"}, "anonymous_identity")
    return item


def sample(value):
    require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1800, "invalid_seconds")
    return round(value * 16000)


@dataclass(frozen=True)
class Segment:
    role: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Call:
    issue: str
    accent: str
    rate: int
    frames: int
    people: dict
    channels: dict
    segments: tuple[Segment, ...]

    @property
    def dyad(self):
        return key(sorted(self.people.values()))

    def path(self, role):
        return f"test/{self.accent}/audio/{self.issue}_channel{self.channels[role]}.wav"


def basename(row, split):
    suffix = r"_channel([12])" if split else ""
    value = re.fullmatch(r"audio/([A-Za-z0-9_. -]+)" + suffix + r"\.wav", row["file_name"])
    require(value and not value[1].startswith(".") and value[1] == value[1].strip(), "invalid_audio_path")
    return value[1], int(value[2]) if split else None


def ordered(segments):
    return tuple(sorted(segments, key=lambda s: (s.start, s.end, s.role)))


def calls(accent, channels, diarization):
    catalog = defaultdict(dict)
    identities = {}

    def actor(row):
        value = row["speaker_id"]
        normalized = identifier(value)
        require(identities.setdefault(normalized, value) == value, "ambiguous_spelling")
        return normalized

    for row in channels:
        name, number = basename(row, True)
        require(identifier(row["accent"]) == accent.casefold(), "channel_accent")
        role = row["role"]
        require(role in ROLES and role not in catalog[name], "channel_role")
        catalog[name][role] = (number, actor(row), identifier(row["gender"]),
                               identifier(row["domain"]), words(row["text"]))
    output = []
    for row in diarization:
        name, _ = basename(row, False)
        require(name in catalog and identifier(row["accent"]) == accent.casefold(), "missing_or_duplicate_call")
        legs = catalog.pop(name)
        require(set(legs) == set(ROLES), "role_coverage")
        positions = {r: x[0] for r, x in legs.items()}
        people = {r: x[1] for r, x in legs.items()}
        require(set(positions.values()) == {1, 2} and len(set(people.values())) == 2, "ambiguous_binding")
        require(all(x[3] == identifier(row["domain"]) for x in legs.values()), "domain_conflict")
        duration = sample(row["duration"])
        require(duration > 0 and isinstance(row["segments"], list), "invalid_call_shape")
        events = []
        for s in row["segments"]:
            role = s["role"]
            require(role in legs and actor(s) == people[role]
                    and identifier(s["gender"]) == legs[role][2], "timed_identity")
            start, end = sample(s["start"]), sample(s["end"])
            require(start < end <= duration + 320, "timing_outside_call")
            events.append(Segment(role, start, min(duration, end), words(s["text"])))
            require(start < events[-1].end, "empty_interval")
        events = ordered(events)
        require(len(set(events)) == len(events), "repeated_segment")
        for role in ROLES:
            expected = legs[role][4]
            actual = " ".join(s.text for s in events if s.role == role and s.text)
            require(expected and expected == actual, "channel_transcript")
        require(legs["agent"][4] != legs["customer"][4], "identical_transcripts")
        output.append(Call(name, accent, 16000, duration, people, positions, events))
    require(not catalog and output, "incomplete_binding")
    return sorted(output, key=lambda c: c.issue)


def choose(all_calls, accents=None):
    if accents is None:
        accents = HELD["accents"]
    owner, grouped = {}, defaultdict(list)
    require(len({c.issue for c in all_calls}) == len(all_calls), "duplicate_call")
    for call in all_calls:
        for person in call.people.values():
            require(owner.setdefault(person, call.accent) == call.accent, "cross_accent_identity")
        grouped[call.accent].append(call)
    require(set(grouped) == set(accents), "accent_coverage")
    panel = []
    for accent in accents:
        choices = []
        for a, b in combinations(sorted(grouped[accent], key=lambda c: c.issue), 2):
            if a.dyad == b.dyad or set(a.people.values()).isdisjoint(b.people.values()):
                choices.append((key(["P98", accent, a.issue, b.issue]), a, b))
        require(choices, "no_disjoint_dyads")
        _, a, b = min(choices, key=lambda x: x[0])
        panel.extend((a, b))
    partners = {}
    for c in panel:
        for p in c.people.values():
            require(partners.setdefault(p, c.dyad) == c.dyad, "multiple_dyads")
    return panel


@dataclass(frozen=True)
class Example:
    token: str
    source: str
    issue: str
    dyad: str
    caller: str
    agent: str
    role: str
    start: int
    end: int
    current: str
    previous: str
    history: tuple[tuple[str, str], ...]
    duration: float
    ticks: int
    gap: int
    elapsed: int
    count: int
    previous_ms: int
    previous_gap: int
    recent_ms: int


def example(call, index):
    now = call.segments[index]
    if now.role not in call.people or (call.rate == 16000 and now.role != "customer"):
        return None, "not_customer"
    if not now.text:
        return None, "empty"
    if now.start < 0 or (now.end - now.start) * 1000 < 80 * call.rate:
        return None, "duration"
    cut = now.end + call.rate // 5
    if cut > call.frames:
        return None, "cut_unobserved"
    prior = []
    for j, s in enumerate(call.segments):
        if s.start > cut:
            break
        if index == j:
            continue
        if s.end > now.start:
            return None, "overlap_or_early_onset"
        prior.append(s)
    prior.sort(key=lambda s: (s.end, s.start, s.role))
    previous = next((s for s in reversed(prior) if s.role != now.role), None)
    if previous is None:
        return None, "no_prior_partner"
    partner, = (r for r in call.people if r != now.role)
    source = "hcrc" if call.rate == 20000 else "apptek"
    issue = key([source, call.issue])
    role = now.role
    token = key([source, issue, role, now.start, now.end])
    history = tuple(("caller" if s.role == role else "agent", s.text) for s in prior[-6:])

    def ms(frames):
        return round(frames * 1000 / call.rate)

    return Example(
        token, source, issue, key([source, call.dyad]), key([source, call.people[role]]), key([source, call.people[partner]]),
        role, now.start, now.end, now.text, previous.text, history, (now.end - now.start) * 1000 / call.rate,
        min(16, math.ceil((now.end - now.start) / (call.rate * 2 // 25))),
        ms(now.start - prior[-1].end), ms(now.start), len(prior), max(1, ms(previous.end - previous.start)),
        ms(now.start - previous.end), ms(sum(s.end - s.start for s in prior[-6:])),
    ), "accepted"


def anchor(call, index):
    return example(call, index)[0]


def offers(call):
    require(call.rate in {16000, 20000} and ordered(call.segments) == call.segments, "event_order")
    counts, queries = Counter(), []
    for i in range(len(call.segments)):
        item, reason = example(call, i)
        counts[reason] += 1
        if item is not None:
            queries.append(item)
    queries.sort(key=lambda q: q.token)
    require(len({q.token for q in queries}) == len(queries), "duplicate_anchor")
    if call.rate == 20000 and len(queries) > 24:
        counts["over_cap"] = len(queries) - 24
        queries = queries[:24]
    return queries, counts


def outcome(call, item):
    cut = item.end + call.rate // 5
    horizon = cut + call.rate
    events = [s for s in call.segments if cut < s.start <= min(horizon, call.frames - 1)]
    if not events:
        return "quiet" if call.frames >= horizon else "censored"
    first = min(s.start for s in events)
    onsets = [s for s in events if s.start == first]
    if len(onsets) != 1:
        return "tie"
    return "self" if onsets[0].role == item.role else "agent"


def match(items):
    groups = defaultdict(list)
    for i, row in enumerate(items):
        if row.current:
            groups[row.caller, row.dyad, row.current].append(i)
    result, used = [], set()
    for indices in groups.values():
        candidates = []
        for i, j in combinations(indices, 2):
            a, b = items[i], items[j]
            distance = abs(a.duration - b.duration)
            if distance > SCORE["max_ms"]:
                continue
            left = {w for _, t in a.history for w in t.split()}
            right = {w for _, t in b.history for w in t.split()}
            candidates.append((a.issue != b.issue, distance, -len(left & right),
                               key(sorted((a.token, b.token))), i, j))
        for *_, i, j in sorted(candidates):
            if i not in used and j not in used:
                result.append((i, j))
                used.update((i, j))
    return sorted(result)


def permutation(items):
    offset = max(Counter(r.dyad for r in items).values(), default=0)
    require(0 < 2 * offset <= len(items), "dyad_derangement")
    indices = sorted(range(len(items)), key=lambda i: (items[i].dyad, items[i].token))
    shuffled = [None] * len(items)
    for i, j in zip(indices, indices[offset:] + indices[:offset], strict=True):
        require(items[i].dyad != items[j].dyad, "identity_control")
        shuffled[i] = j
    return shuffled
