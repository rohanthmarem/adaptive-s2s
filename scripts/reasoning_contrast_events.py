from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from zipfile import ZipFile

from scripts.reasoning_contrast_source import (
    ARCHIVE,
    CLOCK,
    FRAME,
    INVENTORY,
    PRIOR,
    SCENARIO,
    annotations,
    collides,
    conversation,
    meetings,
    sha,
    stream_name,
    write_inputs,
)
from scripts.reasoning_floor_data import ROOT, digest, save


@dataclass(frozen=True, slots=True)
class Token:
    name: str
    speaker: str
    lexical: str
    meeting: str
    start: int
    width: int

    @property
    def bucket(self):
        return self.speaker, self.lexical.casefold()


@dataclass(frozen=True, slots=True)
class Change:
    focus: str
    anchor: str | None
    later: bool
    exact: bool


@dataclass(slots=True)
class Events:
    tokens: dict[str, Token]
    changes: list[Change]
    repeats: set[str]
    clean: list[str]
    counts: Counter

    def matches(self, mode, limit=1):
        by_word = defaultdict(list)
        used = set()
        queues = {}
        assigned = defaultdict(list)
        for key in self.clean:
            control = self.tokens[key]
            by_word[control.bucket].append(control)
        for item in sorted(self.changes, key=lambda x: sha("target/" + x.focus)):
            target = self.tokens[item.focus]
            choices = [
                v
                for v in by_word[target.bucket]
                if v.name not in used
                and (
                    v.meeting != target.meeting
                    or abs(v.start - target.start) >= 2 * CLOCK
                )
            ]
            if mode == "duration_bin":
                choices = [
                    v for v in choices if v.width // FRAME == target.width // FRAME
                ]
            elif mode != "uniform":
                raise ValueError("Unknown matching method")
            if not choices:
                continue
            queues[item.focus] = sorted(
                choices, key=lambda v: sha("neutral/" + item.focus + "/" + v.name)
            )
        for _ in range(limit):
            for key, options in queues.items():
                chosen = next((v.name for v in options if v.name not in used), None)
                if chosen is not None:
                    used.add(chosen)
                    assigned[key].append(chosen)
        yield from assigned.items()


def without_nearby_disfluency(words, blocked):
    present = [i for i, v in enumerate(words) if v is not None]
    return {
        idx
        for j, idx in enumerate(present)
        if not blocked.intersection(present[max(0, j - 2) : j + 3])
    }


def collect(sessions):
    events = Events({}, [], set(), [], Counter())
    counts = events.counts
    if len({s["team"] for s in sessions}) != 1:
        raise ValueError("Each event pool must belong to one team")
    with ZipFile(ARCHIVE) as archive:
        for session in sessions:
            meeting = session["meeting"]
            for role, words, positions, others in conversation(archive, session):
                stream = stream_name(session, role)
                blocked, revisions, repeat = annotations(
                    archive, stream, words, positions, counts
                )
                clean = without_nearby_disfluency(words, blocked)
                speaker = session["speakers"][role]
                for i, word in enumerate(words):
                    if word is None:
                        continue
                    counts["raw_words"] += 1
                    if not word.ready:
                        counts["invalid_or_short"] += 1
                        continue
                    if collides(word, others):
                        counts["mixed_voice"] += 1
                        continue
                    if not word.recorded(session):
                        counts["outside_recording"] += 1
                        continue
                    key = word.key
                    if key in events.tokens:
                        raise ValueError("Word reused")
                    events.tokens[key] = Token(
                        key,
                        speaker,
                        word.text,
                        meeting,
                        word.start,
                        word.width,
                    )
                    if i in clean:
                        events.clean.append(key)
                    if i in repeat:
                        events.repeats.add(key)
                for revision in revisions:
                    focus = words[revision.target].key
                    if focus not in events.tokens:
                        counts["target_not_eligible"] += 1
                        continue
                    anchor = (
                        None if revision.stable is None else words[revision.stable].key
                    )
                    if anchor not in events.tokens:
                        anchor = None
                    later = bool(anchor and revision.stable < revision.target)
                    events.changes.append(Change(focus, anchor, later, revision.exact))
    targets = {p.focus for p in events.changes}
    if (
        len(targets) != len(events.changes)
        or targets.intersection(events.clean)
        or targets.intersection(events.repeats)
    ):
        raise ValueError("Conflicting correction labels")
    counts.update(
        {
            "eligible": len(events.tokens),
            "ordinary": len(events.clean),
            "exact_repeated_words": len(events.repeats),
            "changed": len(events.changes),
            "one_for_one": sum(c.exact for c in events.changes),
            "choice": sum(c.anchor is not None for c in events.changes),
            "matched": sum(1 for _ in events.matches("uniform")),
            "same_duration_bin": sum(1 for _ in events.matches("duration_bin")),
        }
    )
    return events


def prepare():
    sessions = [m for m in meetings() if m["part"] == "fit"]
    inventory = {
        "trials": write_inputs(),
        "ami_design_only": dict(collect(sessions).counts),
        "local_files": {
            str(p.relative_to(ROOT)): digest(p) for p in (ARCHIVE, SCENARIO, PRIOR)
        },
    }
    save(INVENTORY, inventory)
    return inventory


if __name__ == "__main__":
    print(prepare())
