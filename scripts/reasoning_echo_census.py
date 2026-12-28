import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from scripts import reasoning_echo as echo

ROLES = ("target", "neutral", "alternative")
ARMS = {"target_neutral": ROLES[:2], "target_alternative": ROLES[::2], "triple": ROLES}
PUBLISHED = {"human": {"inputs": 1453, "emotion": 120}, "synthesis": {"inputs": 3356, "emotion": 298}}
NUMBERS = frozenset("""
    zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
    sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety
    hundred thousand million billion first second third fourth fifth sixth seventh eighth ninth
    tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth
    nineteenth twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth
    hundredth thousandth
""".split())
READER_KEYS = ("speaker_id", "reader_id", "actor_id", "voice_id", "talker_id", "performer_id")
SCENE_KEYS = ("scenario_id", "scene_id", "scenario", "scene", "situation", "context", "conversation_id")
WORD_RE = re.compile(r"[^\W\d_]+|\d+")
FAMILY_RE = re.compile(r"\b([a-z]+)[ -]toned expressive voice\b", re.ASCII)
PLACEHOLDERS = frozenset({"", "n/a", "none", "null", "unknown", "missing", "-", "not available"})


def literal(value):
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFC", value.casefold().strip())
    return "" if text in PLACEHOLDERS else text


def words(value):
    return tuple(WORD_RE.findall(literal(value).replace("’", "").replace("'", "")))


def scrub(tokens):
    out = []
    for token in tokens:
        if token.isdecimal() or token in NUMBERS:
            if not out or out[-1] != "#":
                out.append("#")
        elif token in {"st", "nd", "rd", "th"} and out and out[-1] == "#":
            continue
        else:
            out.append(token)
    return tuple(out)


def within(left, right, budget):
    if abs(len(left) - len(right)) > budget:
        return False
    if left == right:
        return True
    high = budget + 1
    prev = {j: j for j in range(min(len(right), budget) + 1)}
    for i, x in enumerate(left, 1):
        row = {0: i} if i <= budget else {}
        for j in range(max(i - budget, 1), min(len(right), i + budget) + 1):
            row[j] = min(prev.get(j, high) + 1, row.get(j - 1, high) + 1,
                         prev.get(j - 1, high) + (x != right[j - 1]))
        if min(row.values(), default=high) > budget:
            return False
        prev = row
    return prev.get(len(right), high) <= budget


def neighbors(keys):
    seen = defaultdict(list)
    for text in sorted(keys, key=lambda t: (len(t), t)):
        n = len(text)
        budget = max(1, n // 5)
        common = Counter()
        for word, count in Counter(text).items():
            if n >= 3:
                for candidate, occurrences in seen[word]:
                    if len(candidate) >= n - budget:
                        common[candidate] += min(count, occurrences)
            seen[word].append((text, count))
        for candidate, count in common.items():
            if count >= n - budget and within(text, candidate, budget):
                yield text, candidate


def relative_path(value):
    if value is not None and not isinstance(value, str):
        return "", "malformed"
    if not literal(value):
        return "", "absent"
    if (value != value.strip() or "\\" in value or any(ord(c) < 32 or c in "?#%:" for c in value)
            or any(part in {"", ".", ".."} for part in value.split("/"))):
        return "", "malformed"
    return value, "unlisted"


def file_key(entry):
    if entry is None:
        return ""
    return entry.get("lfs_sha256") or entry["git_blob"]


def reader_id(mapping, role):
    values = set()
    for key in (*READER_KEYS, *(role + "_" + k for k in READER_KEYS)):
        value = mapping.get(key)
        if literal(value):
            values.add("s:" + value.strip())
        elif type(value) is int and value > 0:
            values.add("i:" + str(value))
    return next(iter(values)) if len(values) == 1 else ""


def family(value):
    tones = set(FAMILY_RE.findall(literal(value)))
    return next(iter(tones)) if len(tones) == 1 else ""


def references(value):
    if not isinstance(value, list):
        if isinstance(value, str):
            return "scalar", frozenset([words(value)]) if words(value) else frozenset()
        return "missing", frozenset()
    normalized = [words(x) for x in value]
    valid = frozenset(x for x in normalized if x)
    if len(value) != 5:
        state = "other_length"
    elif not all(normalized):
        state = "blank_or_invalid"
    elif len(valid) != 5:
        state = "duplicate"
    else:
        state = "five_distinct"
    return state, valid


@dataclass(frozen=True, slots=True)
class Take:
    state: str
    path: str
    content: str
    output: str
    transcripts: frozenset
    reader: str
    prompt: tuple
    direction: str
    ref_state: str
    refs: frozenset


def read_take(item, role, source, tree):
    info = item.get(role + "_audio_info")
    if not isinstance(info, dict):
        info = {}
    path, state = relative_path(info.get(role + "_input_audio_file"))
    prefix = "data_" + source + "/audio/"
    entry = tree.get(prefix + path) if path else None
    if entry is not None:
        state = "listed" if entry["size"] > 0 else "zero_bytes"
    output, _ = relative_path(info.get(role + "_response_audio_file"))
    reader = reader_id(info, role)
    fields = ("transcript", "speak_A", "input_transcript", role + "_transcript")
    transcripts = frozenset(t for key in fields if (t := words(info.get(key))))
    prompt = info.get("tts_prompt")
    cue = family(prompt)
    refs = references(item.get(role + "_response"))
    return Take(state, path, file_key(entry), output, transcripts, reader, words(prompt), cue, *refs)


@dataclass(frozen=True, slots=True)
class Script:
    source: str
    case: str
    text: tuple
    masked: tuple
    characters: tuple
    scenes: tuple
    topic: tuple
    requested: str
    emotion: str
    takes: dict


def script(item, source, tree):
    text = words(item.get("speak_A"))
    characters = tuple(words(item.get(key)) for key in ("role_A", "role_B"))
    scenes = tuple(t for key in SCENE_KEYS if (t := words(item.get(key))))
    cue = literal(item.get("spoken_info"))
    takes = {role: read_take(item, role, source, tree) for role in ROLES}
    return Script(source, literal(item.get("case_id")), text, scrub(text), characters, scenes,
                  words(item.get("topic")), cue, family(cue), takes)


def group_keys(row):
    yield "case", row.case
    yield "words", row.text
    yield "numbers", row.masked
    for scene in row.scenes:
        yield "scenario", scene
    if all(row.characters):
        yield "role_pair", tuple(sorted(row.characters))
    for character in row.characters:
        yield "character", character
    yield "topic", row.topic
    yield "script_or_reply", row.text
    for take in row.takes.values():
        yield "relative_path", literal(take.path)
        yield "object", take.content
        for reply in take.refs:
            yield "script_or_reply", reply


def components(size, edges):
    adjacency = [[] for _ in range(size)]
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    owners = [None] * size
    for root in range(size):
        if owners[root] is not None:
            continue
        owners[root] = root
        stack = [root]
        while stack:
            for other in adjacency[stack.pop()]:
                if owners[other] is None:
                    owners[other] = root
                    stack.append(other)
    return owners


def connect(rows):
    human = {i for i, row in enumerate(rows) if row.source == "human"}
    synth = set(range(len(rows))) - human
    buckets = defaultdict(lambda: defaultdict(set))
    for i, row in enumerate(rows):
        for kind, key in group_keys(row):
            if key:
                buckets[kind][key].add(i)

    edges = defaultdict(list)
    direct = defaultdict(set)
    anchor = set()
    same_target = set()
    same_requests = set()
    conflicts = set()
    multi_case = set()
    duplicate_source = set()
    partial = set()
    for kind, index in buckets.items():
        for members in index.values():
            first = min(members)
            edges[kind].extend((first, j) for j in members if j != first)
            if members & human:
                direct[kind].update(members & synth)
            if kind == "case":
                if len({rows[j].text for j in members}) > 1:
                    conflicts.update(members)
                if len(members & human) > 1 or len(members & synth) > 1:
                    duplicate_source.update(members)
                if members & synth:
                    for j in members & human:
                        matching = [k for k in members & synth if rows[j].text and rows[j].text == rows[k].text]
                        if len(matching) == 1:
                            anchor.add(j)
                            first_row, second_row = rows[j], rows[matching[0]]
                            if first_row.requested and first_row.requested == second_row.requested:
                                same_target.add(j)
                            if all(first_row.takes[r].prompt and first_row.takes[r].prompt == second_row.takes[r].prompt
                                   for r in ROLES):
                                same_requests.add(j)
                        elif matching:
                            multi_case.add(j)
                        else:
                            partial.add(j)
    for left, right in neighbors(buckets["numbers"]):
        a, b = buckets["numbers"][left], buckets["numbers"][right]
        edges["near_copy"].append((min(a), min(b)))
        if a & human:
            direct["near_copy"].update(b & synth)
        if b & human:
            direct["near_copy"].update(a & synth)
    missing = {i for i, row in enumerate(rows) if not row.case or not row.text or not all(row.characters)}
    bad = missing | conflicts | duplicate_source
    malformed_refs = {i for i, row in enumerate(rows)
                      if any(t.ref_state not in {"five_distinct", "duplicate"} for t in row.takes.values())}
    totals = {
        "human_exact_case_and_words_one_synthesis_match": len(anchor),
        "of_one_match_same_target_annotation": len(same_target),
        "of_one_match_all_request_strings_match": len(same_requests),
        "human_exact_case_and_words_multiple_matches": len(multi_case),
        "human_case_but_no_exact_words": len(partial),
        "human_without_matching_case": len(human - anchor - multi_case - partial),
        "human_missing_key": len(missing & human),
        "synthesis_missing_key": len(missing & synth),
        "synthesis_unresolved_reference_shape": len(malformed_refs & synth),
        "synthesis_case_conflicting_words": len(conflicts & synth),
        "synthesis_case_nonunique_within_source": len(duplicate_source & synth),
        "distinct_near_copy_edges": len(edges["near_copy"]),
        "direct_synthesis_rows_per_key": {},
    }
    taken, immediate, groups = [], set(), {}
    splits = {}
    for level, keys in (
        ("script_or_input", ("case", "words", "numbers", "near_copy", "relative_path", "object")),
        ("scenario_or_role_pair", ("scenario", "role_pair")),
        ("any_recurring_role", ("character",)),
        ("response_isolated", ("script_or_reply",)),
        ("topic_sensitivity", ("topic",)),
    ):
        if level == "response_isolated":
            bad.update(malformed_refs)
        for kind in keys:
            totals["direct_synthesis_rows_per_key"][kind] = len(direct[kind])
            taken.extend(edges[kind])
            immediate.update(direct[kind])
        owners = components(len(rows), taken)
        protected = {owners[i] for i in human}
        unresolved = {owners[i] for i in bad}
        touched = {i for i in synth if owners[i] in protected}
        allowed = {i for i in synth - touched if owners[i] not in unresolved}
        echo.check(immediate <= touched and not {owners[i] for i in allowed} & protected, "closure")
        echo.check(all(owners[a] == owners[b] for a, b in taken), "broken_edge")
        totals[level] = {
            "direct_synthesis_rows": len(immediate),
            "additional_transitive_rows": len(touched - immediate),
            "human_connected_synthesis_rows": len(touched),
            "additional_unresolved_rows": len(synth - touched - allowed),
            "unlinked_rows": len(allowed),
            "unlinked_groups": len({owners[i] for i in allowed}),
            "protected_groups": len(protected),
            "largest_group_rows": max(Counter(owners).values(), default=0),
        }
        splits[level] = allowed
        groups[level] = owners
    return totals, splits, groups


def arm(row, roles, reuse, response_objects):
    selected = [row.takes[key] for key in roles]
    contents = {take.content for take in selected}
    all_listed = all(take.state == "listed" for take in selected)
    unique = all_listed and len(contents) == len(selected)
    isolated = unique and all(reuse[key] == 1 for key in contents) and not contents & response_objects
    valid = isolated and bool(row.case and row.text and row.requested)
    readers = {take.reader for take in selected}
    known = "" not in readers
    common = valid and known and len(readers) == 1
    prompts = {take.prompt for take in selected}
    clear_prompts = valid and () not in prompts and len(prompts) == len(selected)
    scripted = all(take.transcripts == {row.text} for take in selected) and bool(row.text)
    any_conflict = any(take.transcripts and take.transcripts != {row.text} for take in selected)
    usable = valid and not any_conflict
    full_refs = usable and all(take.ref_state == "five_distinct" for take in selected)
    overlaps = any(a.refs & b.refs for a, b in combinations(selected, 2))
    mismatch = known and len(readers) > 1
    distinct = full_refs and not overlaps
    different_tone = False
    if "alternative" in roles:
        target = row.takes["target"].direction
        other = row.takes["alternative"].direction
        different_tone = bool(row.emotion and target == row.emotion and other and target != other)
    return {
        "rows": 1,
        "positive_size_all_roles": int(all_listed),
        "distinct_objects_within_row": int(unique),
        "globally_unreused_objects": int(isolated),
        "declared_script_and_target": int(valid),
        "contradicted_by_role_transcript": int(valid and any_conflict),
        "script_candidates": int(usable),
        "same_words_declared_separately_per_role": int(usable and scripted),
        "all_have_reader_fields": int(usable and known),
        "reader_fields_disagree": int(usable and mismatch),
        "matching_reader_fields": int(usable and common),
        "missing_or_ambiguous_reader": int(usable and not known),
        "different_request_strings_all_roles": int(usable and clear_prompts),
        "five_distinct_reference_texts_per_role": int(full_refs),
        "any_shared_normalized_reference": int(usable and overlaps),
        "five_distinct_and_disjoint_per_role": int(distinct),
        "distinct_requests_and_disjoint_references": int(distinct and clear_prompts),
        "matching_reader_and_disjoint_references": int(distinct and common),
        "same_reader_verified": 0,
        "signal_words_verified": 0,
    } | ({"alternative_tone_explicitly_different": int(usable and different_tone),
          "alternative_tone_different_and_disjoint_references": int(distinct and different_tone)}
         if "alternative" in roles else {})


def ledger(source, rows, inventory, reuse, response_objects):
    present = set()
    output = set()
    roles = {}
    prefix = f"data_{source}/audio/"
    for name in ROLES:
        takes = [row.takes[name] for row in rows]
        present.update(prefix + t.path for t in takes if t.path and prefix + t.path in inventory)
        output.update(prefix + t.output for t in takes if t.output and prefix + t.output in inventory)
        states = Counter(t.state for t in takes)
        refs = Counter(t.ref_state for t in takes)
        echo.check(sum(states.values()) == len(rows) == sum(refs.values()), "unbalanced_roles")
        roles[name] = {
            "denominator": len(rows),
            "input_counts": dict(states),
            "listed_positive_unique_objects": len({t.content for t in takes if t.state == "listed"}),
            "globally_reused_object_occurrences": sum(bool(t.content and reuse[t.content] > 1) for t in takes),
            "also_listed_as_response": sum(t.content in response_objects for t in takes),
            "reader_field_present": sum(bool(t.reader) for t in takes),
            "request_present": sum(bool(t.prompt) for t in takes),
            "request_with_unambiguous_emotion_pattern": sum(bool(t.direction) for t in takes),
            "role_transcript_present": sum(bool(t.transcripts) for t in takes),
            "references": dict(refs),
        }
    total = sum(roles[key]["input_counts"].get("listed", 0) for key in ROLES)
    emotion = sum(bool(r.emotion) for r in rows)
    return {
        "scripts": len(rows),
        "distinct_nonempty_case_ids": len({r.case for r in rows if r.case}),
        "distinct_nonempty_declared_scripts": len({r.text for r in rows if r.text}),
        "rows_with_scene_fields": sum(bool(r.scenes) for r in rows),
        "rows_with_missing_role_names": sum(not all(r.characters) for r in rows),
        "rows_with_missing_target_annotation": sum(not r.requested for r in rows),
        "target_emotion_pattern_rows": emotion,
        "target_emotion_published_count_match": emotion == PUBLISHED[source]["emotion"],
        "all_input_slots": len(rows) * len(ROLES),
        "positive_input_slots": total,
        "unresolved_or_absent_input_slots": len(rows) * len(ROLES) - total,
        "published_count_match": total == PUBLISHED[source]["inputs"],
        "published": PUBLISHED[source],
        "inventory_entries": len(inventory),
        "inventory_distinct_objects": len({file_key(info) for info in inventory.values()}),
        "inventory_lfs_entries": sum("lfs_sha256" in info for info in inventory.values()),
        "referenced_input_paths": len(present),
        "positive_input_distinct_objects": len({file_key(inventory[k]) for k in present if inventory[k]["size"] > 0}),
        "referenced_response_paths": len(output),
        "input_and_response_paths": len(present & output),
        "unreferenced_paths": len(inventory.keys() - present - output),
        "roles": roles,
    }


def coverage(group, rows, measurements, owners):
    result = {}
    for stratum, ids in (("all", group), ("target_emotion_pattern", {i for i in group if rows[i].emotion})):
        summary = {"scripts": len(ids), "groups": len({owners[i] for i in ids})}
        for name in ARMS:
            counts = Counter(dict.fromkeys(measurements[0][name], 0)) if measurements else Counter()
            for i in ids:
                counts.update(measurements[i][name])
            counts["rows"] = len(ids)
            for metric in ("script_candidates", "five_distinct_and_disjoint_per_role", "matching_reader_fields"):
                counts[metric + "_groups"] = len({owners[i] for i in ids if measurements[i][name][metric]})
            echo.check(counts["matching_reader_fields"] + counts["reader_fields_disagree"]
                       + counts["missing_or_ambiguous_reader"] == counts["script_candidates"], "reader_partition")
            summary[name] = dict(counts)
        result[stratum] = summary
    return result


def identity_evidence(entries):
    terms = {*READER_KEYS, "speaker", "reader", "actor", "speaker_name", "actor_name", "recorded_by",
             "speaker_uuid", "performer", "voice", "voice_name", "speaker_gender", "character_id",
             "speaker_info", "reader_info", "actor_info", "recording_id", "participant_id"}
    fields = terms | {r + "_" + k for r in ROLES for k in terms}
    script_keys, take_keys = Counter(), Counter()
    unknown = 0
    potential = re.compile(r"actor|reader|speaker|talker|voice|participant|performer|narrator|person.?id", re.I)
    stack = list(entries)
    while stack:
        data = stack.pop()
        if isinstance(data, dict):
            unknown += sum(1 for key in data if key not in fields and potential.search(key))
            stack.extend(x for x in data.values() if isinstance(x, (dict, list)))
        elif isinstance(data, list):
            stack.extend(x for x in data if isinstance(x, (dict, list)))
    for item in entries:
        script_keys.update(fields & item.keys())
        for name in ROLES:
            info = item.get(name + "_audio_info")
            if isinstance(info, dict):
                take_keys.update(fields & info.keys())
    return {"script_field_occurrences": dict(script_keys), "role_field_occurrences": dict(take_keys),
            "other_identity_like_key_occurrences": unknown}


def validate_aggregate(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            echo.check(isinstance(key, str) and re.fullmatch("[a-z_]{1,80}", key), "aggregate_key")
            validate_aggregate(value)
    else:
        echo.check(type(obj) in (bool, int) and obj >= 0, "aggregate_leaf")


def report(documents, inventories):
    rows = []
    per_source = {}
    response_objects = set()
    for source in echo.COUNTS:
        tree = inventories[source]
        prefix = f"data_{source}/audio/"
        scripts = [script(item, source, tree) for item in documents[source]]
        per_source[source] = scripts
        for row in scripts:
            for take in row.takes.values():
                if take.output and prefix + take.output in tree:
                    response_objects.add(file_key(tree[prefix + take.output]))
        rows.extend(scripts)
    reuse = Counter(t.content for r in rows for t in r.takes.values() if t.content)
    graph, splits, components_by_level = connect(rows)
    measured = [{name: arm(r, roles, reuse, response_objects) for name, roles in ARMS.items()} for r in rows]
    ledgers = {s: ledger(s, per_source[s], inventories[s], reuse, response_objects) for s in echo.COUNTS}
    strict = "response_isolated"
    groups = {s: {j for j, row in enumerate(rows) if row.source == s} for s in echo.COUNTS}
    panels = {s: coverage(ids, rows, measured, components_by_level[strict]) for s, ids in groups.items()}
    for level, ids in splits.items():
        if level != "topic_sensitivity":
            panels["unlinked_" + level] = coverage(ids, rows, measured, components_by_level[level])
    for record in panels.values():
        echo.check(record["all"]["scripts"] >= record["target_emotion_pattern"]["scripts"], "strata")
    result = {
        "sources": ledgers,
        "identity_schema": {s: identity_evidence(entries) for s, entries in documents.items()},
        "overlap": graph,
        "coverage": panels,
        "reader_holdout_established": False,
        "documented_same_physical_reader_verified": False,
        "verified_nonconfounded_groups": 0,
        "assigned_to_training": 0,
        "audio_accessed": False,
        "inference": False,
    }
    validate_aggregate(result)
    return result
