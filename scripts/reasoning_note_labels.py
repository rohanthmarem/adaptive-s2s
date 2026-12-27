import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from reasoning_note_archive import ARCHIVE, ROOT, SPLITS, entries, require, sha
from reasoning_note_data import ARCHIVE_SHA, SPLIT_NAMES, index_names, source

ICSI = ROOT / "data/conversation/icsi/ICSI_plus_NXT.zip"
AMI = ROOT / "data/conversation/ami_scenario/manifest.json"


@dataclass(frozen=True, slots=True)
class Evidence:
    kind: str
    core: frozenset
    peripheral: frozenset
    facets: tuple
    first_relevant: int | None
    unmatched: int

    def prefix_status(self, end, turns):
        if not self.core or self.unmatched:
            return "unknown"
        if min(self.core) < end:
            return "present"
        if (
            (not self.peripheral or min(self.peripheral) >= end)
            and self.first_relevant is not None
            and end
            and self.first_relevant > turns[end - 1]
        ):
            return "absent"
        return "ambiguous"


def gold(meeting, counts):
    units = dict(source(meeting))
    lookup = {key: i for i, key in enumerate(units)}
    result = []
    for qtype, kind in zip(SPLIT_NAMES, ("specific", "general"), strict=True):
        for question in meeting["explainable_qmsum"][qtype]:
            counts[kind] += 1
            labels = {"CES": set(), "PES": set()}
            unmatched = 0
            facets = []
            for claim in question["explainable_answer"]:
                annotated = set()
                for e in claim["evidence"]:
                    kind_code = e["type"]
                    require(kind_code in labels, "Unknown evidence category")
                    key = e["turn_index"], e["sent_index"]
                    counts[kind_code] += 1
                    unit = units.get(key)
                    if unit is None:
                        counts["missing"] += 1
                        unmatched += 1
                        continue
                    if unit.text != e["content"] or unit.speaker != e["speaker"]:
                        counts["inconsistent"] += 1
                        unmatched += 1
                    index = lookup[key]
                    labels[kind_code].add(index)
                    if kind_code == "CES":
                        annotated.add(index)
                if annotated:
                    facets.append(frozenset(annotated))
                else:
                    counts["no_core_claims"] += 1
            if not labels["CES"]:
                counts["no_core_" + kind] += 1
            if unmatched:
                counts["incomplete_" + kind] += 1
            ranges = question.get("relevant_text_span", [])
            try:
                first = min(
                    int(a)
                    for a, b in ranges
                    if 0 <= int(a) <= int(b) < len(meeting["meeting_transcripts"])
                )
            except (ValueError, TypeError):
                first = None
            result.append(
                Evidence(
                    kind,
                    frozenset(labels["CES"]),
                    frozenset(labels["PES"]),
                    tuple(facets),
                    first,
                    unmatched,
                )
            )
    return result, tuple(i for i, _ in units)


def labels(split):
    require(sha(ARCHIVE) == ARCHIVE_SHA, "Unexpected dataset")
    counts = Counter()
    with zipfile.ZipFile(ARCHIVE) as src:
        for path in entries(src, split):
            data = json.loads(src.read(path))
            rows, turns = gold(data, counts)
            yield Path(path).stem, rows, turns, counts


def people():
    meetings = index_names()
    sessions = {name for split in SPLITS for name in meetings[split]}
    meta = {m["meeting"]: m for m in json.loads(AMI.read_bytes())}
    out = {k: set(x["speakers"].values()) for k, x in meta.items() if k in sessions}
    with zipfile.ZipFile(ICSI) as z:
        for filename in z.namelist():
            if not filename.startswith("ICSIplus/Segments/") or not filename.endswith(
                ".segs.xml"
            ):
                continue
            name = Path(filename).name.split(".")[0]
            if name in sessions:
                found = set(re.findall(rb'participant="([^"]+)"', z.read(filename)))
                out.setdefault(name, set()).update(x.decode("ascii") for x in found)
    require(all(out.get(k) for k in sessions if "_" not in k), "Speaker coverage")
    return meetings, out, meta


def domain(k):
    if "_" in k:
        return "committee"
    return "icsi" if k.startswith("B") else "ami"


def intersection_groups(assignments):
    groups = []
    for key, values in sorted(assignments.items()):
        block = {key}
        members = set(values)
        separate = []
        for names, spk in groups:
            if members & spk:
                block.update(names)
                members.update(spk)
            else:
                separate.append((names, spk))
        groups = separate + [(block, members)]
    return {name: min(names) for names, _ in groups for name in names}


def families(split, meetings, speakers):
    return intersection_groups(
        {
            name: {(domain(name), v) for v in speakers[name]}
            if name in speakers
            else {("committee", name.split("_")[0])}
            for name in meetings[split]
        }
    )


def exposure():
    meetings, persons, meta = people()
    data = {}
    for label in ("ami", "icsi"):
        actors = {
            s: set().union(*(persons[k] for k in names if domain(k) == label))
            for s, names in meetings.items()
        }
        data[label] = {}
        for split, names in meetings.items():
            subset = [k for k in names if domain(k) == label]
            others = set().union(*(v for k, v in actors.items() if k != split))
            data[label][split] = {
                "speakers": len(actors[split]),
                "meetings": len(subset),
                "speakers_also_elsewhere": len(actors[split] & others),
                "meetings_with_overlap": sum(bool(persons[k] & others) for k in subset),
                "speakers_shared": {
                    k: len(actors[split] & v) for k, v in actors.items() if k != split
                },
            }
            if label == "ami":
                data[label][split]["other_project_splits"] = dict(
                    Counter(meta[k]["split"] for k in subset)
                )
    data["connected_sizes"] = {
        s: {
            d: sorted(
                Counter(
                    f
                    for k, f in families(s, meetings, persons).items()
                    if domain(k) == d
                ).values()
            )
            for d in ("ami", "icsi", "committee")
        }
        for s in meetings
    }
    data["metadata"] = {"ami": sha(AMI), "icsi": sha(ICSI)}
    return data


def train_inventory():
    state = {}
    units = 0
    for _, _, turns, counts in labels("train"):
        state = dict(counts)
        units += len(turns)
    print(units, state)
    print(exposure())


if __name__ == "__main__":
    train_inventory()
