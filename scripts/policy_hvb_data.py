from __future__ import annotations

import hashlib
import os
import re
import stat
import unicodedata
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from scripts import policy_spokenwoz as io
from scripts.policy_spokenwoz_data import canonical, digest


PROTOCOL = "346b3d06c2530b5cbe9509d3c41de9be11a1cfb531aca2b47c8913f2c222a9b8"
PATH = Path("experiments/policy/hvb/plan.json")
PLAN = io.json_object(io.checked(PATH, PROTOCOL, 65536))
CONFIG = PLAN["census"]
ROLES = ("caller", "agent")
SIDES = ("fit", "held")


def key(value):
    return digest(canonical(value))


def person(value):
    if not isinstance(value, str):
        raise ValueError("missing_identity")
    clean = unicodedata.normalize("NFKC", value).strip().casefold()
    if clean in ("", "n/a", "na", "none", "null", "unknown", "nan", "-1", "unk"):
        raise ValueError("missing_identity")
    if re.fullmatch(r"\d+(?:\.0+)?", clean):
        return str(int(clean.split(".")[0]))
    return clean


@dataclass(frozen=True, slots=True)
class Segment:
    source: str
    loc: tuple[str, int]
    issue: str
    person: str
    role: str
    channel: int
    index: int
    start: int
    duration: int

    @property
    def end(self):
        return self.start + self.duration


@dataclass(frozen=True, slots=True)
class Anchor:
    current: Segment
    previous: Segment
    history: tuple[Segment, ...]
    elapsed: int
    count: int

    @property
    def caller(self):
        return self.current.person

    @property
    def agent(self):
        return self.previous.person

    @property
    def issue(self):
        return self.current.issue

    @property
    def token(self):
        return key([CONFIG["salt"], "sample", self.issue, self.current.index])


@dataclass(frozen=True, slots=True)
class Inventory:
    panels: dict
    outcomes: dict
    report: dict


def partition(people):
    ordered = sorted(set(people), key=lambda p: key([CONFIG["salt"], "split", p]))
    middle = len(ordered) // 2
    return {"fit": set(ordered[:middle]), "held": set(ordered[middle:])}


def invalid_call(rows):
    if len({r.source for r in rows}) != 1:
        return "source_crossing"
    if any(min(r.start, r.index) < 0 or r.duration < 1 for r in rows):
        return "timestamp_or_index"
    if len({r.index for r in rows}) != len(rows):
        return "duplicate_index"
    if {r.role for r in rows} != set(ROLES):
        return "roles"
    if any(len({r.person for r in rows if r.role == role}) != 1 for role in ROLES):
        return "multiple_people_per_role"
    if len({r.person for r in rows}) != 2:
        return "same_person"
    if len({(r.role, r.channel) for r in rows}) != 2 or len({r.channel for r in rows}) != 2:
        return "channels"
    return None


def eligibility(rows, i):
    now = rows[i]
    if now.role != "caller":
        return "agent"
    if (i and rows[i - 1].start == now.start) or (i + 1 < len(rows) and rows[i + 1].start == now.start):
        return "simultaneous"
    if any(r.end > now.start for r in rows[:i]):
        return "prior_overlap"
    if not any(r.role == "agent" for r in rows[:i]):
        return "no_prior_agent"
    return "eligible"


def anchor(rows, i):
    if eligibility(rows, i) != "eligible":
        return None
    previous = next(r for r in reversed(rows[:i]) if r.role == "agent")
    return Anchor(rows[i], previous, tuple(rows[max(0, i - 6):i]), rows[i].start - rows[0].start, i)


def choose(anchors):
    return tuple(sorted(anchors, key=lambda a: a.token)[:CONFIG["cap_each"]])


def next_segment(rows, i):
    if i + 1 == len(rows):
        return "terminal", None
    nxt = rows[i + 1]
    if i + 2 < len(rows) and rows[i + 2].start == nxt.start:
        return "simultaneous", None
    if nxt.start < rows[i].end:
        return "overlap", None
    if nxt.index != rows[i].index + 1:
        return "gap_or_inversion", None
    if nxt.role == "caller":
        return "caller_continuation", None
    return "agent", nxt


def population(rows):
    actors = {r.person for r in rows}
    by_role = {role: {r.person for r in rows if r.role == role} for role in ROLES}
    return {
        "rows": len(rows), "issues": len({r.issue for r in rows}), "people": len(actors),
        "both_roles_people": len(by_role["agent"] & by_role["caller"]),
        "rows_by_role": dict(Counter(r.role if r.role in ROLES else "unrecognized" for r in rows)),
        "people_by_role": {role: len(group) for role, group in by_role.items()},
    }


def overlap(a, b):
    cross = {}
    for role in ROLES:
        for other in ROLES:
            left = {r.person for r in a if r.role == role}
            right = {r.person for r in b if r.role == other}
            cross[role + "_" + other] = len(left & right)
    return {
        "people": len({r.person for r in a} & {r.person for r in b}),
        "issues": len({r.issue for r in a} & {r.issue for r in b}),
        "by_role": cross,
    }


def intervals(rows, counts):
    end = -1
    for i, r in enumerate(rows):
        if r.start < end:
            counts["overlapping_rows"] += 1
        end = max(end, r.end)
        if i:
            diff = r.index - rows[i - 1].index
            counts["index_gap"] += int(diff > 1)
            counts["index_inversion"] += int(diff < 0)
            counts["same_onset"] += int(r.start == rows[i - 1].start)


def panel(name, retained, selected, gates, calls, locations, blocked):
    limits = CONFIG["structural_stop"]
    following = {}
    counts = Counter()
    immediate = []
    for a in selected:
        status, successor = next_segment(calls[a.issue], locations[a.current.loc])
        following[a.token] = (status, successor)
        counts[status] += 1
        if successor is not None:
            immediate.append(a)
    support = {
        "selected": len(selected), "immediate": len(immediate),
        "immediate_calls": len({a.issue for a in immediate}),
        "immediate_caller_people": len({a.caller for a in immediate}),
        "immediate_agent_people": len({a.agent for a in immediate}),
    }
    for label, value in support.items():
        threshold = "immediate_per_role_people" if label.endswith("_people") else label
        if value < limits[threshold + "_each_min"]:
            blocked.add(name + "." + label)
    if len(following) != len(selected):
        raise ValueError("Ambiguous query key")
    summary = {
        **population(retained), **support, "eligibility": dict(gates), "candidates": gates["eligible"],
        "capped": gates["eligible"] - len(selected), "next": dict(counts),
        "selected_calls": len({a.issue for a in selected}),
        "selected_by_source": dict(Counter(a.current.source for a in selected)),
        "selected_sha256": key([a.token for a in selected]),
        "transition_sha256": key([(a.token, kind, s.loc if s else None)
                                   for a in selected for kind, s in [following[a.token]]]),
    }
    return summary, following


def census(rows, check=lambda: None):
    limits = CONFIG["structural_stop"]
    by_source = {name: [] for name in PLAN["source"]["rows"]}
    calls = defaultdict(list)
    channels = defaultdict(set)
    blocked = set()
    locations = {}
    for r in rows:
        calls[r.issue].append(r)
        by_source[r.source].append(r)
        channels[r.role].add(r.channel)
    people = partition(r.person for r in rows)
    assignment = {p: name for name in SIDES for p in people[name]}
    if not limits["people_min"] <= len(assignment) <= limits["people_max"]:
        blocked.add("people")
    if (set(channels) != set(ROLES) or any(len(s) != 1 for s in channels.values())
            or len({r.channel for r in rows}) != 2):
        blocked.add("channel_mapping")
    invalid, funnel, chronology = Counter(), Counter(), Counter()
    row_funnel = Counter()
    retained = {name: [] for name in SIDES}
    pool = {name: [] for name in SIDES}
    gates = {name: Counter() for name in SIDES}
    for issue, group in calls.items():
        check()
        group.sort(key=lambda r: (r.start, r.index))
        why = invalid_call(group)
        if why:
            invalid[why] += 1
            funnel["invalid"] += 1
            row_funnel["invalid"] += len(group)
            if why == "source_crossing":
                blocked.add("source_crossing")
            continue
        intervals(group, chronology)
        sides = {assignment[r.person] for r in group}
        name = next(iter(sides)) if len(sides) == 1 else "crossed"
        funnel[name] += 1
        row_funnel[name] += len(group)
        if name == "crossed":
            continue
        retained[name].extend(group)
        for i, r in enumerate(group):
            if r.loc in locations:
                raise ValueError("Repeated row address")
            locations[r.loc] = i
            why = eligibility(group, i)
            gates[name][why] += 1
            if why == "eligible":
                pool[name].append(anchor(group, i))
    if not calls or sum(invalid.values()) > len(calls) * limits["max_invalid_call_fraction"]:
        blocked.add("invalid_calls")
    inter = overlap(retained["fit"], retained["held"])
    if inter["people"] or inter["issues"]:
        blocked.add("retained_overlap")
    panels = {name: choose(pool[name]) for name in SIDES}
    outcomes, summaries = {}, {}
    for name in SIDES:
        summaries[name], outcomes[name] = panel(
            name, retained[name], panels[name], gates[name], calls, locations, blocked,
        )
    report = {
        **population(rows), "source_counts": {name: population(v) for name, v in by_source.items()},
        "source_overlap": {a + "_" + b: overlap(by_source[a], by_source[b]) for a, b in combinations(by_source, 2)},
        "channel_count_by_role": {role: len(channels[role]) for role in ROLES},
        "distinct_channels": len({r.channel for r in rows}), "chronology": dict(chronology),
        "actor_partition": {name: len(group) for name, group in people.items()},
        "actor_partition_sha256": key({k: sorted(v) for k, v in people.items()}),
        "call_funnel": dict(funnel), "row_funnel": dict(row_funnel), "invalid": dict(invalid),
        "retained_overlap_people": inter["people"], "retained_overlap_issues": inter["issues"],
        "panels": summaries, "blocked": sorted(blocked),
    }
    return Inventory(panels, outcomes, report)


def shard_paths(work):
    root = io.local(work / "source")
    spec = PLAN["source"]
    if {p.name for p in root.iterdir()} != set(spec["sha256"]):
        raise ValueError("Expected only locked shards")
    paths = [io.local(root / name) for name in sorted(spec["sha256"])]
    if sum(p.stat().st_size for p in paths) != spec["bytes"]:
        raise ValueError("Unexpected archive size")
    return paths


def schema_ok(schema, pa):
    types = pa.types
    if len(schema) != len(set(schema.names)) or not set(CONFIG["columns"] + CONFIG["never_materialize"]) <= set(schema.names):
        return False
    kind = lambda field: schema.field(field).type
    string = lambda t: types.is_string(t) or types.is_large_string(t)
    audio, acts = kind("audio"), kind("dialog_acts")
    return (
        all(string(kind(name)) for name in ("issue_id", "speaker_id", "role", "text"))
        and all(types.is_integer(kind(name)) for name in ("channel", "start_ms", "duration_ms", "utt_index"))
        and (types.is_list(acts) or types.is_large_list(acts)) and string(acts.value_type)
        and types.is_struct(audio) and audio.get_field_index("bytes") >= 0
        and (types.is_binary(audio.field("bytes").type) or types.is_large_binary(audio.field("bytes").type))
    )


@contextmanager
def opened(path, check):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with os.fdopen(os.open(io.local(path), os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Invalid shard")
        hashed = hashlib.sha256()
        while block := handle.read(1 << 20):
            hashed.update(block)
            check()
        if hashed.hexdigest() != PLAN["source"]["sha256"][path.name]:
            raise ValueError("Input changed")
        handle.seek(0)
        parquet = pq.ParquetFile(handle, pre_buffer=False, memory_map=False)
        if not schema_ok(parquet.schema_arrow, pa):
            raise ValueError("Unknown corpus schema")
        yield parquet
        after = os.fstat(handle.fileno())
        if (not os.path.samestat(before, path.stat()) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
            raise ValueError("Shard changed during scan")


def segment(source, loc, row):
    if not isinstance(row["issue_id"], str) or not isinstance(row["role"], str):
        raise ValueError("missing_identity")
    issue = row["issue_id"].strip()
    if not issue or issue.casefold() in ("n/a", "unknown", "nan", "none", "null"):
        raise ValueError("missing_identity")
    role = row["role"].strip().casefold()
    if role == "customer":
        role = "caller"
    if any(type(row[k]) is not int for k in ("channel", "utt_index", "start_ms", "duration_ms")):
        raise ValueError("missing_timing_or_channel")
    return Segment(
        source, loc, issue, person(row["speaker_id"]), role, row["channel"],
        row["utt_index"], row["start_ms"], row["duration_ms"],
    )


def inspect(work, check):
    rows, missing, totals = [], Counter(), Counter()
    for path in shard_paths(work):
        source = path.name.partition("-")[0]
        with opened(path, check) as parquet:
            count = 0
            for batch in parquet.iter_batches(batch_size=256, columns=CONFIG["columns"], use_threads=False):
                check()
                for row in batch.to_pylist():
                    try:
                        rows.append(segment(source, (path.name, count), row))
                    except ValueError as exc:
                        missing[str(exc)] += 1
                    count += 1
            if count != parquet.metadata.num_rows:
                raise ValueError("Shard coverage mismatch")
            totals[source] += count
    if dict(totals) != PLAN["source"]["rows"]:
        raise ValueError("Unregistered source coverage")
    result = census(rows, check)
    result.report["missing"] = dict(missing)
    result.report["source_rows"] = dict(totals)
    result.report["blocked"] = sorted(set(result.report["blocked"]) | set(missing))
    return result
