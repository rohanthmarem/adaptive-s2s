from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from scripts.reasoning_direct_store import require


PART = re.compile(r"(\d+)\s*([ab])(?:-(\d+))?(\+*)", re.I | re.ASCII)
MISSING = frozenset({"", "-", "_", "none", "null", "n/a"})


def phrase(raw, terminal):
    return " ".join((raw or "").casefold().split()).rstrip(terminal).rstrip()


def stamp(value):
    if value is None:
        return None
    try:
        value = str(value).strip()
        if re.fullmatch(r"\d+(?:\.\d+)?", value):
            number = Decimal(value)
            if Decimal("1e9") <= number < Decimal("4e9"):
                return int(number * 1_000_000)
            if Decimal("1e12") <= number < Decimal("4e12"):
                return int(number * 1_000)
            return None
        if not re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d\d:", value):
            return None
        instant = datetime.fromisoformat(value)
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=UTC)
        return round(instant.timestamp() * 1_000_000)
    except (ValueError, OverflowError, OSError, InvalidOperation):
        return None


@dataclass(frozen=True)
class Links:
    initiates: frozenset
    responds: frozenset
    unknown: bool
    continued: bool
    numbered: bool


def links(raw):
    first, second = set(), set()
    unknown = continued = numbered = False
    for segment in re.split(r"[.|]", str(raw or "").casefold()):
        token = segment.strip()
        if token in MISSING:
            continue
        match = PART.fullmatch(token)
        if not match:
            unknown = True
            continue
        number, side, speaker, repeats = match.groups()
        (first if side == "a" else second).add(int(number))
        continued |= bool(repeats)
        numbered |= bool(speaker)
    return Links(frozenset(first), frozenset(second), unknown, continued, numbered)


@dataclass(frozen=True)
class Turn:
    trial: str
    actor: str
    words: str
    start: int | None
    end: int | None
    ap: Links
    role: bool = False

    @property
    def timed(self):
        return self.start is not None and self.end is not None and self.end > self.start

    @property
    def group(self):
        return self.trial, self.actor, self.words


def training_turns(db, train, terminal):
    uri = db.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -2048")
        conn.execute("PRAGMA threads = 0")
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2**20)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(utterance)")}
        required = {"trial", "participant", "corrected_text", "asr_text", "start_timestamp",
                    "stop_timestamp", "adjacency_pairs"}
        require(required <= cols, "utterance_schema")
        roles = {r[1] for r in conn.execute("PRAGMA table_info(participant)")}
        role = next((
            f"{table}.{column}" for table, names in (("u", cols), ("p", roles))
            for column in ("role", "player_role", "participant_role") if column in names
        ), "NULL")
        sql = f"""
            SELECT u.trial, t.team, u.participant, p.team, u.corrected_text, u.asr_text,
                   u.start_timestamp, u.stop_timestamp, u.adjacency_pairs, NULLIF(trim({role}), '') IS NOT NULL
            FROM utterance AS u
            LEFT JOIN trial AS t ON t.id = u.trial
            LEFT JOIN participant AS p ON p.id = u.participant
            WHERE u.trial IN ({','.join('?' for _ in train)})
        """
        rows, bad, counts = [], set(), Counter()
        for trial, team, actor, assignment, corrected, original, start, end, ap, job in conn.execute(sql, tuple(train)):
            require(trial in train, "unauthorized_trial")
            if team != train[trial] or assignment != team or not actor:
                bad.add(trial)
            use_corrected = bool(corrected and corrected.strip())
            words = phrase(corrected if use_corrected else original, terminal)
            counts["corrected_nonempty"] += use_corrected
            counts["asr_absent"] += not bool(original and original.strip())
            rows.append(Turn(trial, actor, words, stamp(start), stamp(end), links(ap), bool(job)))
        require({r.trial for r in rows} == set(train), "missing_training_trials")
        counts["explicit_role_column"] = role != "NULL"
        counts["participant_or_team_mismatch_trials"] = len(bad)
        return rows, bad, counts


def channels(files, train, rosters, bad):
    tracks = defaultdict(list)
    checksums = Counter()
    invalid = set(bad)
    inventory = Counter()
    for record in files:
        data = record["dataFile"]
        name = data["filename"]
        if not name.lower().endswith(".wav"):
            continue
        trial_ids = re.findall(r"(?:^|_)Trial-(T\d+)(?=_|$)", name)
        authorized = set(trial_ids) & train.keys()
        if not authorized:
            continue
        inventory["training_wav_files"] += 1
        teams = re.findall(r"(?:^|_)Team-(TM\d+)(?=_|$)", name)
        members = re.findall(r"(?:^|_)Member-([A-Za-z0-9]+)(?=_|\.|$)", name)
        if len(trial_ids) != 1 or len(members) != 1 or teams != [train[trial_ids[0]]]:
            invalid.update(authorized)
            inventory["ambiguous_mapping"] += 1
            continue
        trial = trial_ids[0]
        actor = members[0]
        if actor not in rosters[trial]:
            invalid.add(trial)
            inventory["member_not_in_roster"] += 1
        checksum = data.get("checksum") or {}
        digest = (checksum.get("type"), checksum.get("value"))
        size = data.get("filesize")
        present = bool(digest[0] and digest[1])
        public = record.get("restricted", data.get("restricted")) is False
        sized = type(size) is int and size > 0
        inventory["restricted_or_unconfirmed"] += not public
        inventory["checksum_missing"] += not present
        inventory["size_missing"] += not sized
        if not (public and present and sized):
            invalid.add(trial)
            continue
        checksums[digest] += 1
        tracks[trial, actor].append((size, digest))
        inventory["public_bytes"] += size
    valid = set()
    for trial, roster in rosters.items():
        complete = len(roster) == 3 and all(len(tracks[trial, a]) == 1 for a in roster)
        inventory["roster_size_three"] += len(roster) == 3
        inventory["one_file_each"] += complete
        if complete and all(checksums[tracks[trial, a][0][1]] == 1 for a in roster) and trial not in invalid:
            valid.add(trial)
    inventory.update(matched_trials=len(valid), unknown_trials=len(train) - len(valid),
                     duplicate_digests=sum(n > 1 for n in checksums.values()))
    return valid, inventory


def possible_partners(turn, mission, horizon):
    for other in mission:
        if other.actor == turn.actor:
            continue
        if not other.ap.responds and not other.ap.unknown:
            continue
        if not (turn.ap.unknown or other.ap.unknown or turn.ap.initiates & other.ap.responds):
            continue
        if not turn.timed or not other.timed or 0 < other.start - turn.end <= horizon:
            yield other.actor


def upper_capacity(options):
    singles = Counter(next(iter(s)) for s in options if len(s) == 1)
    return min(len(options) // 2, len(options) - max(singles.values(), default=0))


def pair_support(groups):
    return {"nonreused_pairs": sum(groups.values()),
            "distinct_paired_phrases": len({g[2] for g, count in groups.items() if count}),
            "source_actors_with_pairs": len({g[1] for g, count in groups.items() if count}),
            "trials_with_pairs": len({g[0] for g, count in groups.items() if count})}


def ceilings(missions, horizon):
    repeated, initiation = Counter(), Counter()
    options = defaultdict(list)
    for mission in missions.values():
        for row in mission:
            if not row.words:
                continue
            repeated[row.group] += 1
            if not row.ap.initiates and not row.ap.unknown:
                continue
            initiation[row.group] += 1
            responders = set(possible_partners(row, mission, horizon))
            if responders:
                options[row.group].append(responders)
    return {
        "any_repeated_utterance": pair_support({g: n // 2 for g, n in repeated.items()}),
        "possible_initiators": pair_support({g: n // 2 for g, n in initiation.items()}),
        "possible_timely_reversals": pair_support({g: upper_capacity(v) for g, v in options.items()}),
    }


def outcomes(mission, horizon):
    first, second = defaultdict(list), defaultdict(list)
    for i, row in enumerate(mission):
        for ap in row.ap.initiates:
            first[ap].append(i)
        for ap in row.ap.responds:
            second[ap].append(i)
    stats = Counter()
    targets = defaultdict(set)
    compromised = set()
    for ap in first.keys() | second.keys():
        sources, replies = first[ap], second[ap]
        actors = {mission[i].actor for i in sources}
        responders = {mission[i].actor for i in replies}
        if len(actors) != 1 or actors & responders or not replies or any(
            not mission[i].actor or not mission[i].timed or mission[i].ap.unknown for i in sources + replies
        ):
            compromised.update(sources)
            stats["ambiguous_or_incomplete_chains"] += 1
            continue
        source = max(sources, key=lambda i: mission[i].end)
        if sum(mission[i].end == mission[source].end for i in sources) != 1:
            compromised.update(sources)
            stats["ambiguous_or_incomplete_chains"] += 1
            continue
        stats["resolved_chains"] += 1
        responding = targets[source]
        for actor in responders:
            start = min(mission[i].start for i in replies if mission[i].actor == actor)
            lag = start - mission[source].end
            if lag <= 0:
                stats["already_started_edges"] += 1
                compromised.add(source)
            elif lag > horizon:
                stats["late_edges"] += 1
            else:
                stats["timely_edges"] += 1
                responding.add(actor)
    eligible = []
    for i, respondents in targets.items():
        row = mission[i]
        if i in compromised:
            stats["overlap_or_unresolved_sources"] += 1
        elif len(respondents) == 1 and row.words:
            stats["one_timely_source"] += 1
            eligible.append((row, next(iter(respondents))))
        elif len(respondents) > 1:
            stats["both_timely_sources"] += 1
        elif not respondents:
            stats["no_timely_link_sources"] += 1
        else:
            stats["unusable_words"] += 1
    return stats, eligible


def nominal_pairs(eligible):
    pending, matched = defaultdict(deque), Counter()
    for row, actor in sorted(eligible, key=lambda v: (v[0].end, v[0].start, v[1])):
        waiting = pending[row.group]
        if waiting and waiting[0] != actor:
            waiting.popleft()
            matched[row.group] += 1
        else:
            waiting.append(actor)
    return pair_support(matched)


def audit(rows, train, files, bad, protocol):
    horizon = protocol["outcome"]["horizon_ms"] * 1000
    missions, rosters = defaultdict(list), defaultdict(set)
    syntax = Counter()
    for row in rows:
        require(row.trial in train, "unauthorized_trial")
        missions[row.trial].append(row)
        rosters[row.trial].add(row.actor)
        syntax["utterances"] += 1
        syntax["valid_times"] += row.timed
        syntax["nonempty_words"] += bool(row.words)
        syntax["role_present"] += row.role
        syntax["unparsed_AP"] += row.ap.unknown
        syntax["a_parts"] += len(row.ap.initiates)
        syntax["b_parts"] += len(row.ap.responds)
        syntax["multi_part"] += len(row.ap.initiates) + len(row.ap.responds) > 1
        syntax["numbered_speakers"] += row.ap.numbered
        syntax["continuations"] += row.ap.continued
    valid, mapping = channels(files, train, rosters, bad)
    optimistic = ceilings(missions, horizon)
    stats, mapped = Counter(), Counter()
    all_candidates, mapped_candidates = [], []
    for trial, mission in missions.items():
        counts, candidates = outcomes(mission, horizon)
        stats.update(counts)
        all_candidates.extend(candidates)
        if trial in valid:
            mapped.update(counts)
            mapped_candidates.extend(candidates)
    nominal = nominal_pairs(all_candidates)
    mapped_nominal = nominal_pairs(mapped_candidates)
    max_pairs = optimistic["possible_timely_reversals"]
    require(nominal["nonreused_pairs"] <= max_pairs["nonreused_pairs"], "upper_bound_violation")
    minima = dict(zip(protocol["minima"]["columns"], protocol["minima"]["train"], strict=True))
    active = [r for r in rows if r.ap.initiates or r.ap.unknown]
    limits = {
        "teams": len({train[r.trial] for r in active}),
        "source_actors": len({(train[r.trial], r.actor) for r in active}),
        "nonreused_pairs": max_pairs["nonreused_pairs"],
        "distinct_paired_phrases": max_pairs["distinct_paired_phrases"],
    }
    if not syntax["unparsed_AP"]:
        limits["timely_edges"] = syntax["b_parts"]
    below = sorted(k for k in limits if limits[k] < minima[k])
    coverage = sum(len(missions[t]) for t in valid) / len(rows)
    return {
        "eligible_for_audio": False,
        "decision": "stop_training_support" if below else "stop_pending_review",
        "below_minimum_even_without_role_or_audio_checks": below,
        "training_minimum": minima,
        "training_upper_limits": limits,
        "trial_count": len(missions),
        "team_count": len(set(train.values())),
        "participant_count": len({r.actor for r in rows if r.actor}),
        "syntax": syntax,
        "mapping": mapping,
        "channel_coverage_upper": coverage,
        "optimistic": optimistic,
        "nominal_unverified": dict(stats) | nominal,
        "mapped_unverified": dict(mapped) | mapped_nominal,
        "unknown": ["role_consistency", "clock_alignment", "audibility", "speaker_isolation",
                    "identity_disjointness_outside_train"],
    }
