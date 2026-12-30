import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from scripts import reasoning_readback_lock as lock
from scripts.reasoning_readback_census import GRID
from scripts.reasoning_readback_schema import CODE_NAME


@dataclass(frozen=True)
class Row:
    speaker: int
    condition: str
    target: str | None
    position: tuple[int, int, int]
    flagged_correct: bool
    no_alternative: bool

    @property
    def key(self):
        return self.speaker, self.condition, self.target


def canonical(text):
    return text.replace("0", "z") if GRID.fullmatch(text) else None


def fields(record):
    lock.require(isinstance(record, dict), "record_shape")
    normalized = {name.strip().casefold(): value for name, value in record.items()}
    lock.require(len(normalized) == len(record), "ambiguous_field")
    return normalized


def records(archive, table, allowed):
    result = []
    aliases = set()
    speakers = set()
    flags = Counter()
    for path, item in table.items():
        match = re.fullmatch(r"s([0-9]+)", path.stem.lower())
        lock.require(match and path.suffix.lower() == ".json", "speaker_file")
        speaker = int(match[1])
        lock.require(speaker in allowed and speaker not in speakers, "speaker_identity")
        speakers.add(speaker)
        for data in lock.decode(archive.read(item)):
            record = fields(data)
            lock.require(set(record) == {"block", "index", "subindex", "status", "spkr", "utterance",
                                         "transcription", "cond"}, "metadata_fields")
            record = {key: value.strip().lower() for key, value in record.items()}
            lock.require(re.fullmatch(r"s[0-9]+", record["spkr"]) and int(record["spkr"][1:]) == speaker
                         and record["cond"] in ("l", "p"), "row_identity")
            position = tuple(int(record[key]) for key in ("block", "index", "subindex"))
            transcript = record["transcription"]
            if transcript != "-":
                for token in re.findall(r"[a-z0-9]+", transcript):
                    if (alias := canonical(token)) is not None:
                        aliases.add(alias)
            flag = record["status"] == "correct"
            blank = transcript == "-"
            flags[("correct" if flag else "other") + ("_dash" if blank else "_explicit")] += 1
            result.append(Row(speaker, record["cond"], canonical(record["utterance"]), position, flag, blank))
    lock.require(speakers == allowed, "roster")
    return result, aliases, dict(flags)


def clock_status(source, policy):
    arrays = list(source.values()) if isinstance(source, dict) else []
    if len(arrays) != 1 or type(arrays[0]) is not list or not arrays[0]:
        return "layout"
    hz = policy["mono_hz"]
    end = 0.0
    first = last = None
    for data in arrays[0]:
        part = fields(data)
        if set(part) != {"offset", "duration", "phone"} or not isinstance(part["phone"], str):
            return "phone_fields"
        begin = part["offset"]
        duration = part["duration"]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (begin, duration)):
            return "nonfinite_clock"
        if duration <= 0 or begin < 0 or begin + duration > 10:
            return "clock_range"
        if (end - begin) * hz > 1 + 1e-7:
            return "overlap"
        end = begin + duration
        if part["phone"].strip().casefold() not in {"sil", "sil_s"}:
            first = begin if first is None else first
            last = end
    if first is None:
        return "no_active_interval"
    a, b = math.ceil(first * hz - 1e-7), math.floor(last * hz + 1e-7)
    n = math.floor(end * hz + 1e-7)
    edge = policy["background_samples_each"]
    if first * hz < edge - 1e-7 or (end - last) * hz < edge - 1e-7:
        return "edge_contamination"
    margin, tick = policy["margin_samples_each"], policy["samples_per_tick"]
    span = (min(b, n - margin) // tick - (max(a, margin) + tick - 1) // tick) * tick
    lo, hi = policy["speech_s"]
    return "eligible" if lo * hz <= span <= hi * hz else "core_length"


def alignment(archive, table, allowed, policy):
    clocks = {}
    for path, item in table.items():
        match = CODE_NAME.fullmatch(path.stem.lower())
        lock.require(match and path.suffix.lower() == ".json", "alignment_name")
        key = int(match[1]), match[2], canonical(match[3])
        lock.require(key[0] in allowed and key[2] is not None and key not in clocks, "alignment_identity")
        clocks[key] = clock_status(lock.decode(archive.read(item)), policy)
    return clocks


def components(targets, threshold):
    parent = {s: s for s in targets}
    intersections = Counter()

    def root(s):
        while parent[s] != s:
            s = parent[s]
        return s

    for a, b in combinations(sorted(targets), 2):
        overlap = len(targets[a] & targets[b])
        intersections[str(overlap)] += 1
        if overlap >= threshold:
            x, y = root(a), root(b)
            parent[max(x, y)] = min(x, y)
    return {speaker: root(speaker) for speaker in targets}, dict(intersections)


def blocking_reasons(pair, aliases, cross_list, positions, clocks):
    reasons = set()
    if len(pair) != 2 or {r.condition for r in pair} != {"p", "l"}:
        reasons.add("incomplete_or_duplicate_take")
    for row in pair:
        if positions[row.speaker, row.position] != 1:
            reasons.add("duplicate_position")
        if not row.flagged_correct or not row.no_alternative:
            reasons.add("nonqualifying_flag")
        if row.target in aliases:
            reasons.add("alternative_alias")
        if row.target in cross_list:
            reasons.add("cross_list_command")
        if row.key not in clocks:
            reasons.add("alignment_missing")
        elif clocks[row.key] != "eligible":
            reasons.add("provisional_clock")
    return reasons


def screen(rows, clocks, aliases, speakers, threshold):
    targets = {s: set() for s in speakers}
    pairs = defaultdict(list)
    positions = Counter()
    for row in rows:
        positions[row.speaker, row.position] += 1
        if row.target is not None:
            pairs[row.speaker, row.target].append(row)
            targets[row.speaker].add(row.target)
    groups, intersections = components(targets, threshold)
    membership = defaultdict(set)
    for speaker, commands in targets.items():
        for code in commands:
            membership[code].add(groups[speaker])
    cross_list = {code for code, owners in membership.items() if len(owners) > 1}
    eligible = {s: set() for s in speakers}
    ready_without_clocks = 0
    all_causes = Counter()
    primary_causes = Counter()
    for (speaker, command), pair in pairs.items():
        reasons = blocking_reasons(pair, aliases, cross_list, positions, clocks)
        ready_without_clocks += int(not (reasons - {"provisional_clock"}))
        if reasons:
            primary_causes[sorted(reasons)[0]] += 1
            all_causes.update(reasons)
        else:
            eligible[speaker].add(command)
    keys = Counter(r.key for r in rows if r.target is not None)
    known = set(keys)
    counts = {
        "metadata_rows": len(rows), "malformed_targets": sum(r.target is None for r in rows),
        "distinct_take_keys": len(keys), "excess_duplicate_rows": sum(keys.values()) - len(keys),
        "duplicate_position_rows": sum(n for n in positions.values() if n > 1),
        "alignment_keys": len(clocks), "matched": len(known & clocks.keys()),
        "metadata_only": len(known - clocks.keys()), "alignment_only": len(clocks.keys() - known),
        "non_dash_alias_codes": len(aliases), "cross_component_commands": len(cross_list),
        "pairwise_target_intersections": intersections, "candidate_speaker_command_union": len(pairs),
        "pair_loss_first_alphabetical_reason": dict(primary_causes),
        "pair_loss_all_reasons": dict(all_causes), "clock_counts": dict(Counter(clocks.values())),
        "provisional_pairs_before_clock": ready_without_clocks,
        "provisional_pairs_after_clock": sum(map(len, eligible.values())),
    }
    lock.require(sum(primary_causes.values()) + counts["provisional_pairs_after_clock"] == len(pairs),
                 "pair_denominator")
    return eligible, groups, targets, counts
