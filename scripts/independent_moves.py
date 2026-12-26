import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

STUDY = Path(__file__).resolve().parents[1] / "experiments/reasoning"
PROTOCOL = (STUDY / "independent_moves_protocol.json").read_bytes()
SPEC = json.loads(PROTOCOL)
NITE = "{http://nite.sourceforge.net/}"
ROLES = {"P": "user", "W": "system"}
ONTOLOGIES = {
    "SpeechAct_type": "speech_act_types.xml",
    "Task_type": "task_types.xml",
    "DialogueAct_type": "dialogue_act_types.xml",
}


class InvalidLink(ValueError):
    pass


class Act(NamedTuple):
    speech: str
    task: str
    dialogue: str


class Track(NamedTuple):
    words: list[ET.Element]
    positions: dict[str, int]
    spans: list[tuple[int, ...]]
    acts: dict[tuple[int, ...], Act | None]


class Turn(NamedTuple):
    role: str
    act: Act | None
    literal: tuple[str, ...]
    start: int
    end: int
    invalid: str | None = None


class Reply(NamedTuple):
    participant: str
    outcome: str
    literal: tuple[str, ...]
    task: str
    prompt: tuple[str, ...]
    duration: int


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lines(values):
    return "".join(value + "\n" for value in sorted(values)).encode("ascii")


def metadata(directory):
    data = {}
    for name, item in SPEC["sources"].items():
        with urlopen(item["url"], timeout=12) if directory is None else (directory / name).open("rb") as file:
            raw = file.read(5_000_001)
        if name == "match.zip":
            values = raw
        else:
            pattern = r'<option value="([OY]\d+)"' if name == "chooser.html" else r'href="([^"]+\.mix\.wav)"'
            values = set(re.findall(pattern, raw.decode()))
        if digest(values if isinstance(values, bytes) else lines(values)) != item["sha256"]:
            raise ValueError(f"Source changed: {name}")
        data[name] = values
    return data


def xml(archive, name):
    return ET.fromstring(archive.read("MATCHcorpus/" + name))


def by_id(nodes):
    result = {node.get(NITE + "id"): node for node in nodes}
    if None in result or len(result) != len(nodes):
        raise InvalidLink("Missing or duplicate NXT ID")
    return result


def partition(participants):
    plan = SPEC["split"]
    assigned = {}
    for group in "OY":
        members = sorted(
            (p for p in participants if p.startswith(group)),
            key=lambda p: digest((plan["key"] + p).encode("ascii")),
        )
        slots = [
            part for part in ("train", "dev", "test") for _ in range(plan["participants_per_stratum"][part])
        ]
        assigned.update(zip(members, slots, strict=True))
    fingerprint = digest(lines(f"{p}/{part}" for p, part in assigned.items()))
    if fingerprint != plan["participant_split_sha256"]:
        raise ValueError("Participant split changed")
    return assigned


def member_names(session):
    yield f"turns/{session}.turns.xml"
    for role in ROLES:
        yield f"transcript/{session}.{role}.words.xml"
        yield f"transcript/{session}.{role}.segments.xml"
        yield f"dialogueActs/{session}.{role}.dialog-act.xml"


def blind_split(archive, chooser, signals):
    roster = by_id(xml(archive, "corpusResources/participants.xml"))
    allowed = {p for p in chooser if roster[p].get("include") == "1"}
    people = partition(allowed)
    files = set(archive.namelist())
    missing = Counter()
    sessions = {}
    for p, part in sorted(people.items()):
        for index in range(1, 10):
            session = f"match_woz_subj_{p}_A{index}"
            if session + ".mix.wav" not in signals:
                missing["missing_signal"] += 1
            elif not all("MATCHcorpus/" + f in files for f in member_names(session)):
                missing["missing_annotation"] += 1
            else:
                sessions[session] = part
    summary = {
        "roster": len(roster),
        "outside_chooser": len(roster.keys() - chooser),
        "excluded_by_include": len(chooser - allowed),
        "eligible_participants": Counter(people.values()),
        "sessions": Counter(sessions.values()),
        "excluded_sessions": missing,
        "manifest_sha256": digest(manifest(sessions)),
    }
    return sessions, summary


def manifest(sessions):
    return lines(f"{session}\t{part}" for session, part in sessions.items())


def ontology(archive):
    return {
        role: {
            i: node.attrib["name"]
            for i, node in by_id(list(xml(archive, "ontologies/" + path).iter())).items()
        }
        for role, path in ONTOLOGIES.items()
    }


def annotation(node, names):
    values = {}
    for pointer in node.findall(NITE + "pointer"):
        role = pointer.get("role")
        if role not in ONTOLOGIES or role in values:
            raise InvalidLink("Unexpected ontology role")
        prefix = ONTOLOGIES[role] + "#id("
        href = pointer.get("href", "")
        code = href[len(prefix) : -1]
        if not href.startswith(prefix) or not href.endswith(")") or code not in names[role]:
            raise InvalidLink("Unknown ontology pointer")
        values[role] = names[role][code]
    if not values:
        return None
    if values.keys() != ONTOLOGIES.keys():
        raise InvalidLink("Incomplete annotation")
    return Act(values["SpeechAct_type"], values["Task_type"], values["DialogueAct_type"])


def children(node, filename, positions):
    indexes = []
    for child in node.findall(NITE + "child"):
        path, _, ref = child.get("href", "").partition("#")
        match = re.fullmatch(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?", ref)
        if path != filename or not match:
            raise InvalidLink("Wrong NXT child")
        first, last = match.groups()
        lo, hi = positions.get(first), positions.get(last or first)
        if lo is None or hi is None or hi < lo:
            raise InvalidLink("Missing or reversed NXT range")
        indexes.extend(range(lo, hi + 1))
    return tuple(indexes)


def side(archive, session, role, names):
    base = session + "." + role
    words = by_id(xml(archive, f"transcript/{base}.words.xml"))
    positions = {key: i for i, key in enumerate(words)}
    segments = by_id(xml(archive, f"transcript/{base}.segments.xml"))
    spans = [children(s, base + ".words.xml", positions) for s in segments.values()]
    acts = {}
    occupied = set()
    for node in xml(archive, f"dialogueActs/{base}.dialog-act.xml"):
        indexes = children(node, base + ".words.xml", positions)
        if not indexes or occupied.intersection(indexes):
            raise InvalidLink("Empty or overlapping act")
        occupied.update(indexes)
        acts[indexes] = annotation(node, names)
    return Track(list(words.values()), {key: i for i, key in enumerate(segments)}, spans, acts)


def milliseconds(value):
    if not value or not re.fullmatch(r"\d+(?:\.\d{1,3})?", value):
        return -1
    seconds, _, fraction = value.partition(".")
    return int(seconds) * 1000 + int(fraction.ljust(3, "0"))


def read_turn(node, session, role, track, used):
    words, positions, spans, acts = track
    ids = children(node, session + "." + role + ".segments.xml", positions)
    span = tuple(i for idx in ids for i in spans[idx])
    if (
        not span
        or used.intersection(span)
        or any(not spans[idx] for idx in ids)
        or span != tuple(range(span[0], span[-1] + 1))
    ):
        raise InvalidLink("Incomplete turn segmentation")
    used.update(span)
    act = acts.get(span)
    tokens = [words[i] for i in span if words[i].get("punc") != "true"]
    invalid = Turn(role, act, (), -1, -1, "nonlexical")
    if not tokens or any(
        t.tag != "w"
        or t.get("trunc")
        or not re.fullmatch(r"(?=.*[a-zA-Z0-9])[a-zA-Z0-9_',.:!?-]+", t.text or "")
        for t in tokens
    ):
        return invalid
    literal = tuple(t.text.casefold() for t in tokens)
    start = milliseconds(tokens[0].get("starttime"))
    end = start
    for token in tokens:
        left = milliseconds(token.get("starttime"))
        right = milliseconds(token.get("endtime"))
        if left < 0 or left < end or right <= left:
            return invalid._replace(literal=literal, invalid="invalid_time")
        end = right
    return Turn(role, act, literal, start, end)


def dialogue(archive, session, names):
    tree = xml(archive, f"turns/{session}.turns.xml")
    tracks = {r: side(archive, session, r, names) for r in ROLES}
    used = {r: set() for r in ROLES}
    turns = []
    for node in tree:
        role = node.get("agent")
        if role not in ROLES or node.get("speaker") != ROLES[role]:
            raise InvalidLink("Unexpected turn speaker")
        turns.append(read_turn(node, session, role, tracks[role], used[role]))
    participant_acts = tracks["P"].acts.values()
    return turns, Counter(act.speech if act else "unlabeled" for act in participant_acts)


def proposal_response(act):
    rule = SPEC["construct"]
    return next((name for name in ("accepted", "declined") if act.speech in rule[name]), None)


def outcome(act, prior):
    rule = SPEC["construct"]
    if act == Act("acknowledgement", "null", "acknowledgement"):
        return act.speech
    if act.speech in ("confirm_pos", "confirm_neg", "confirmimplicit_pos"):
        head, suffix = act.speech.split("_")
        if act.task in (*rule["tasks"], "finalbooking") and act.dialogue == f"{head}_{act.task}_{suffix}":
            return act.speech
    if (
        act.speech == "request_info"
        and act.task in ("help", "clarification", "repetition")
        and act.dialogue == "request_" + act.task
    ):
        return act.speech
    label = proposal_response(act)
    if not label or not prior or act.task not in rule["tasks"] or prior.task != act.task:
        return "other"
    if act.dialogue != act.speech.replace("_info", "_" + act.task):
        return "other"
    if prior.dialogue != prior.speech.replace("suggest", "suggest_" + act.task):
        return "other"
    if prior.speech in rule["suggestions"]:
        return label
    if re.fullmatch("suggest_[24](_explicit|_implicit)?", prior.speech):
        return "multiple_options"
    return "other"


def exclusion(turn, previous, following):
    if turn.invalid:
        return turn.invalid
    if not turn.act:
        return "not_one_annotated_act"
    if previous is None or previous.role != "W" or previous.invalid:
        return "missing_clean_prompt"
    if following and (following.role != "W" or following.invalid):
        return "uncertain_next_boundary"
    if previous.end > turn.start or (following and following.start < turn.end):
        return "overlap"
    for key, value in (("words", len(turn.literal)), ("duration_ms", turn.end - turn.start)):
        low, high = SPEC["eligibility"][key]
        if not low <= value <= high:
            return "outside_" + key
    return None


def pairs(replies, contrast, context=False, duration=False):
    groups = defaultdict(lambda: [0, 0])
    for reply in replies:
        if reply.outcome not in contrast:
            continue
        key = (reply.participant, reply.literal)
        if context:
            key += (reply.task, reply.prompt)
        if duration:
            key += (reply.duration // 80,)
        groups[key][contrast.index(reply.outcome)] += 1
    matched = {key: min(counts) for key, counts in groups.items() if min(counts)}
    return {"pairs": sum(matched.values()), "participants": len({k[0] for k in matched})}


def inventory(archive, sessions):
    names = ontology(archive)
    exclusions, invalid, raw, segments = Counter(), Counter(), Counter(), Counter()
    replies, candidates = [], []
    for session, part in sorted(sessions.items()):
        if part != "train":
            continue
        try:
            turns, speech_acts = dialogue(archive, session, names)
        except (ET.ParseError, InvalidLink) as error:
            invalid[type(error).__name__] += 1
            continue
        segments.update(speech_acts)
        participant = session.split("_")[3]
        for i, turn in enumerate(turns):
            if turn.role != "P":
                continue
            raw[turn.act.speech if turn.act else "not_one_annotated_act"] += 1
            if turn.act and turn.literal and (polarity := proposal_response(turn.act)):
                candidates.append(Reply(participant, polarity, turn.literal, turn.act.task, (), 0))
            previous = turns[i - 1] if i else None
            following = turns[i + 1] if i + 1 < len(turns) else None
            why = exclusion(turn, previous, following)
            if why:
                exclusions[why] += 1
                continue
            label = outcome(turn.act, previous.act)
            replies.append(
                Reply(
                    participant,
                    label,
                    turn.literal,
                    turn.act.task,
                    previous.literal,
                    turn.end - turn.start,
                )
            )
    spec = SPEC["feasibility"]
    contrasts = [spec["primary"], *spec["controls"]]
    surfaces = [{r.literal for r in candidates if r.outcome == label} for label in spec["primary"]]
    labels = [*spec["primary"], *SPEC["construct"]["controls"]]
    counts = Counter(r.outcome for r in replies)
    return {
        "invalid_sessions": invalid,
        "participant_act_segments": segments,
        "primary_before_context_time_and_length_checks": {
            "turns": Counter(r.outcome for r in candidates),
            "shared_literal_types_across_all_participants": len(surfaces[0] & surfaces[1]),
            **pairs(candidates, spec["primary"]),
        },
        "participant_turns": sum(raw.values()),
        "whole_turn_speech_acts": raw,
        "excluded_turns": exclusions,
        "eligible_turns": len(replies),
        "eligible_by_label": {k: counts[k] for k in labels},
        "participants_by_label": {k: len({r.participant for r in replies if r.outcome == k}) for k in labels},
        "literal_matches": {
            "_vs_".join(c): {
                "reply": pairs(replies, c),
                "reply_duration": pairs(replies, c, duration=True),
                "reply_task_prompt": pairs(replies, c, context=True),
                "reply_task_prompt_duration": pairs(replies, c, context=True, duration=True),
            }
            for c in contrasts
        },
    }


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--official", action="store_true", help="Read only the pinned annotation ZIP and two public indexes"
    )
    source.add_argument(
        "--local", type=Path, help="Directory containing match.zip, chooser.html and signals.html"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split", action="store_true", help="Print local label-free observation and split TSV")
    mode.add_argument(
        "--check", action="store_true", help="Compare the metadata inventory with the committed counts"
    )
    args = parser.parse_args()
    files = metadata(args.local)
    with ZipFile(io.BytesIO(files["match.zip"])) as archive:
        sessions, summary = blind_split(archive, files["chooser.html"], files["signals.html"])
        if args.split:
            print(manifest(sessions).decode("ascii"), end="")
            return
        result = {
            "protocol_sha256": digest(PROTOCOL),
            "split": summary,
            "train": inventory(archive, sessions),
        }
    if args.check and result != json.loads((STUDY / "independent_moves_inventory.json").read_bytes()):
        raise SystemExit("Inventory mismatch")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
