from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from unicodedata import normalize

TICK_NS = 80_000_000
MARGIN_NS = 20_000_000
FOLDS = 5
BASE_FUNCTIONS = "bchrfkimo"


class Stop(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def single_word(text):
    word = normalize("NFC", text.strip().casefold()).rstrip(".,?!…").rstrip()
    if not word.isalpha() or word in {"xxx", "ggg", "www"}:
        return None
    return word


def function(text):
    value = text.strip()
    if re.fullmatch(f"[{BASE_FUNCTIONS}](?:u|a|ua|au)?", value):
        return value
    return None


@dataclass(frozen=True, slots=True, repr=False)
class Turn:
    start: int
    end: int
    speaker: str
    word: str | None
    act: str | None

    @property
    def duration(self):
        return self.end - self.start

    @property
    def ticks(self):
        return self.duration // TICK_NS


@dataclass(frozen=True, slots=True, repr=False)
class Recording:
    session: int
    speakers: tuple[str, str]
    turns: tuple[Turn, ...]


def components(recordings):
    links = defaultdict(set)
    for recording in recordings:
        a, b = recording.speakers
        require(a != b, "self_pair")
        links[a].add(b)
        links[b].add(a)
    seen = set()
    result = []
    for seed in sorted(links):
        if seed in seen:
            continue
        stack, members = [seed], set()
        while stack:
            member = stack.pop()
            if member not in members:
                members.add(member)
                stack.extend(links[member] - members)
        seen.update(members)
        sessions = tuple(sorted(r.session for r in recordings if r.speakers[0] in members))
        result.append(sessions)
    return result


def component_order(sessions):
    key = "P90_fold:" + ",".join(map(str, sessions))
    return -len(sessions), hashlib.sha256(key.encode("ascii")).digest()


def split(recordings):
    require(len({r.session for r in recordings}) == len(recordings), "duplicate_session")
    groups = sorted(components(recordings), key=component_order)
    loads, assignments = [0] * FOLDS, {}
    for group, sessions in enumerate(groups):
        fold = min(range(FOLDS), key=loads.__getitem__)
        loads[fold] += len(sessions)
        for session in sessions:
            assignments[session] = (group, fold)
    participants = Counter()
    by_speaker = {}
    for recording in recordings:
        for speaker in recording.speakers:
            participants[speaker] += 1
            assigned = assignments[recording.session]
            require(by_speaker.setdefault(speaker, assigned) == assigned, "participant_leakage")
    return assignments, {
        "components": len(groups),
        "speakers": len(participants),
        "speaker_slots": sum(participants.values()),
        "repeated_speakers": sum(n > 1 for n in participants.values()),
        "largest_component_sessions": max(map(len, groups), default=0),
        "sessions_per_fold": loads,
        "speaker_overlap_across_folds": 0,
    }


def overlap_states(recording, turns):
    channels = {speaker: ([], []) for speaker in recording.speakers}
    for turn in turns:
        require(turn.speaker in channels and 0 <= turn.start < turn.end, "invalid_turn")
        starts, ends = channels[turn.speaker]
        require(not ends or turn.start >= ends[-1], "within_channel_overlap")
        starts.append(turn.start)
        ends.append(turn.end)
    a, b = recording.speakers
    states = []
    for turn in turns:
        starts, ends = channels[b if turn.speaker == a else a]

        states.append(overlap_kind(turn, starts, ends))
    return states


def overlap_kind(turn, starts, ends):
    for expansion, state in ((0, "overlap"), (MARGIN_NS, "near_partner")):
        index = bisect_right(ends, turn.start - expansion)
        if index < len(starts) and starts[index] < turn.end + expansion:
            return state
    return "clean"


@dataclass(frozen=True, slots=True, repr=False)
class Episode:
    session: int
    anchor: Turn
    target: Turn

    @property
    def key(self):
        return self.session, self.anchor.speaker, self.anchor.word


def opportunities(recording):
    turns = sorted(recording.turns, key=lambda t: (t.start, t.end, t.speaker))
    states = overlap_states(recording, turns)
    onsets = Counter(t.start for t in turns)
    counts = Counter()
    meaning, action = [], []
    for i, lead in enumerate(turns):
        counts["occupied"] += 1
        counts[states[i]] += 1
        counts["unknown_or_unlinked"] += lead.act is None
        counts["shorter_than_tick"] += lead.ticks == 0
        if lead.word is None:
            continue
        counts["single_word"] += 1
        counts["single_ja"] += lead.word == "ja"
        if lead.act is None or not lead.ticks or states[i] != "clean":
            counts["ineligible_source"] += 1
            continue
        counts["eligible_source"] += 1
        if lead.act in ("r", "k"):
            meaning.append(Episode(recording.session, lead, lead))
            counts["meaning_" + lead.act] += 1
            if lead.word == "ja":
                counts["meaning_ja_" + lead.act] += 1
                if i and turns[i - 1].speaker == lead.speaker:
                    counts["meaning_ja_same_previous_" + lead.act] += 1
        if i + 1 == len(turns):
            counts["next_absent"] += 1
            continue
        follow = turns[i + 1]
        if onsets[follow.start] != 1:
            counts["next_simultaneous"] += 1
        elif follow.speaker == lead.speaker:
            counts["next_same_speaker"] += 1
        elif states[i + 1] != "clean":
            counts["next_" + states[i + 1]] += 1
        elif not follow.ticks:
            counts["next_short"] += 1
        elif follow.act not in ("r", "c"):
            counts["next_other_or_unknown"] += 1
        else:
            action.append(Episode(recording.session, lead, follow))
            counts["next_" + follow.act] += 1
            counts["next_ja_" + follow.act] += lead.word == "ja"
    return counts, meaning, action


def pair_episodes(episodes, negative, *, ja=False, same_act=False):
    bins = defaultdict(lambda: ([], []))
    used = set()
    exclusions = Counter()
    for episode in sorted(episodes, key=lambda e: (e.session, e.anchor.start)):
        source, target = episode.anchor, episode.target
        if ja and source.word != "ja":
            continue
        require(target.act in ("r", negative) and source.word is not None, "panel_label")
        exclusions["eligible"] += 1
        rows = {(episode.session, source), (episode.session, target)}
        if used.intersection(rows):
            exclusions["reused_endpoint"] += 1
            continue
        used.update(rows)
        key = episode.key + ((source.act,) if same_act else ())
        bins[key][int(target.act == negative)].append(episode)
    pairs = [pair for pos, neg in bins.values() for pair in zip(pos, neg)]
    exclusions["no_counterpart"] = (
        exclusions["eligible"] - exclusions["reused_endpoint"] - len(pairs) * 2
    )
    return pairs, dict(exclusions)


def assess(pairs, assignments):
    groups, speakers, sessions, anchors = Counter(), set(), set(), set()
    fold_counts = [0] * FOLDS
    fold_groups = [set() for _ in range(FOLDS)]
    duration = Counter()
    source_functions = Counter()
    for pos, neg in pairs:
        require(pos.key == neg.key and pos.anchor != neg.anchor, "lexical_mismatch")
        group, fold = assignments[pos.session]
        groups[group] += 1
        speakers.add(pos.anchor.speaker)
        sessions.add(pos.session)
        fold_counts[fold] += 1
        fold_groups[fold].add(group)
        for e in (pos, neg):
            anchors.add((e.session, e.anchor))
            source_functions[e.anchor.act[0]] += 1
            duration["partial_tail_intervals"] += e.anchor.duration % TICK_NS != 0
            duration["complete_ticks"] += e.anchor.ticks
        delta = pos.anchor.duration - neg.anchor.duration
        duration["r_longer" if delta > 0 else "r_shorter" if delta < 0 else "equal_ns"] += 1
        duration["equal_complete_ticks"] += pos.anchor.ticks == neg.anchor.ticks
        duration["within_20ms"] += abs(delta) <= MARGIN_NS
    n = len(pairs)
    require(len(anchors) == 2 * n, "anchor_reuse")
    largest = max(groups.values(), default=0)
    gates = {
        "pairs": n >= 48,
        "speakers": len(speakers) >= 12,
        "components": len(groups) >= 8,
        "test_folds": min(fold_counts) >= 3,
        "train_folds": n - max(fold_counts) >= 32,
        "largest_component": n > 0 and largest * 4 <= n,
    }
    return {
        "pairs": n,
        "components": len(groups),
        "anchor_speakers": len(speakers),
        "sessions": len(sessions),
        "largest_component_pairs": largest,
        "test_pairs": fold_counts,
        "train_pairs": [n - v for v in fold_counts],
        "test_components": [len(group) for group in fold_groups],
        "identical_word_pairs": n,
        "source_functions": dict(source_functions),
        "same_source_function_pairs": sum(p.anchor.act == n.anchor.act for p, n in pairs),
        "duration": dict(duration),
        "gates": gates,
        "sufficient": all(gates.values()),
    }, anchors


def support(recordings):
    assignments, graph = split(recordings)
    totals, meanings, actions = Counter(), [], []
    for recording in recordings:
        stats, meaning, action = opportunities(recording)
        totals.update(stats)
        meanings.extend(meaning)
        actions.extend(action)
    panels, primary = {}, []
    for name, episodes, negative, ja, same_act in (
        ("meaning_ja", meanings, "k", True, False),
        ("meaning_any", meanings, "k", False, False),
        ("action_any", actions, "c", False, False),
        ("action_ja", actions, "c", True, False),
        ("action_same_source_function", actions, "c", False, True),
    ):
        pairs, flow = pair_episodes(episodes, negative, ja=ja, same_act=same_act)
        report, anchors = assess(pairs, assignments)
        report["flow"] = flow
        report["primary"] = name in {"meaning_ja", "action_any"}
        if report["primary"]:
            primary.append(anchors)
        else:
            del report["sufficient"], report["gates"]
        panels[name] = report
    return {
        "graph": graph,
        "coverage": dict(totals),
        "panels": panels,
        "shared_primary_anchors": len(primary[0] & primary[1]),
    }
