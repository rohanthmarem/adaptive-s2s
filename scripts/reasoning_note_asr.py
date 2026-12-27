import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from statistics import fmean
from xml.etree import ElementTree as XML

from reasoning_note_archive import ARCHIVE, ROOT, SOURCE, require, sha
from reasoning_note_data import ARCHIVE_SHA, DEMO, DEMO_ID, DEMO_SHA, input_path, open_input, source
from reasoning_note_labels import gold
from reasoning_note_overlap import normalized
from reasoning_note_replay import BUDGETS, location
from reasoning_note_retrieve import IGNORE
from reasoning_note_units import segment_note

MANUAL = ROOT / "data/conversation/ami_public_manual_1.6.2.zip"
NITE = "{http://nite.sourceforge.net/}id"
SYSTEMS = ("latest", "keyword", "bm25", "passage", "near")
CLOCKS = (250, 500, 1000)


@dataclass(frozen=True, slots=True)
class Word:
    surface: str
    row: int
    start: int | None
    end: int | None
    channel: str | None

    @property
    def center(self):
        return (self.start + self.end) / 2 if self.start is not None else None


def xml_clock(element):
    try:
        start = round(float(element.attrib["starttime"]) * 1000)
        end = round(float(element.attrib["endtime"]) * 1000)
    except (KeyError, ValueError, OverflowError):
        return None, None
    return (start, end) if 0 <= start <= end else (None, None)


def acts(archive, channel):
    key = f"{DEMO_ID}.{channel}"
    words = list(XML.fromstring(archive.read(f"words/{key}.words.xml")))
    positions = {w.attrib[NITE]: j for j, w in enumerate(words) if NITE in w.attrib}
    result = {}
    for act in XML.fromstring(archive.read(f"dialogueActs/{key}.dialog-act.xml")):
        lexical = []
        for child in act:
            link = child.get("href", "")
            if ".words.xml#" not in link:
                continue
            references = re.findall(r"id\(([^)]+)\)", link)
            require(references and all(v in positions for v in references), "Missing source range")
            for w in words[positions[references[0]] : positions[references[-1]] + 1]:
                if w.tag.rsplit("}", 1)[-1] != "w":
                    continue
                for k, text in enumerate(normalized(w.text or "")):
                    lexical.append((text, (w.attrib[NITE], k), xml_clock(w), channel))
        if NITE in act.attrib:
            result[act.attrib[NITE]] = lexical
    return result


def reference(meeting):
    dialogue = {}
    with zipfile.ZipFile(MANUAL) as archive:
        for channel in "ABCD":
            dialogue.update(acts(archive, channel))
    mapping = {
        (s["turn_index"], s["sent_index"]): s.get("dialogue-act_id")
        for t in meeting["meeting_transcripts"]
        for s in t["sentence_level_content"]
    }
    result = []
    used = set()
    counts = Counter()
    for j, (key, unit) in enumerate(source(meeting)):
        values = normalized(unit.text)
        samples = dialogue.get(mapping[key], [])
        counts["rows"] += 1
        counts["rows_without_xml_words"] += int(not samples)
        align = SequenceMatcher(None, values, [t[0] for t in samples], autojunk=False)
        mapped = {}
        for i, left, size in align.get_matching_blocks():
            for k in range(size):
                token, marked, clock, channel = samples[left + k]
                require(values[i + k] == token, "Non-exact local alignment")
                if marked in used:
                    counts["repeated_xml_word"] += 1
                    continue
                used.add(marked)
                mapped[i + k] = (*clock, channel)
        for i, word in enumerate(values):
            start, end, channel = mapped.get(i, (None, None, None))
            counts["words"] += 1
            counts["unmapped"] += int(start is None)
            result.append(Word(word, j, start, end, channel))
    require(result and counts["unmapped"] < len(result), "Missing reference coverage")
    return result, counts


def observed(note):
    result = []
    units = segment_note(note)
    for j, unit in enumerate(units):
        for word in note["words"][unit.word_start : unit.word_stop]:
            for token in normalized(word["text"]):
                start = round(word["start"] * 1000)
                end = round(word["end"] * 1000)
                result.append(Word(token, j, start, end, None))
    return result


def competing_channels(reference_words):
    overlapping = set()
    active = []
    ordered = sorted((w.start, i) for i, w in enumerate(reference_words) if w.start is not None)
    for start, i in ordered:
        w = reference_words[i]
        active = [j for j in active if reference_words[j].end > start]
        if w.end > start:
            for j in active:
                if reference_words[j].channel != w.channel:
                    overlapping.update((i, j))
            active.append(i)
    return overlapping


def match_words(original, heard, tolerance):
    order = sorted(range(len(heard)), key=lambda i: heard[i].center)
    positions = defaultdict(list)
    for i, j in enumerate(order):
        positions[heard[j].surface].append(i)
    state = [(0, 0, 0)] * (1 + len(order))
    back = [None]

    def best(stop):
        result = (0, 0, 0)
        while stop:
            result = max(result, state[stop])
            stop -= stop & -stop
        return result

    active = sorted((w.center, i) for i, w in enumerate(original) if w.center is not None)
    for center, i in active:
        for j in reversed(positions[original[i].surface]):
            gap = abs(heard[order[j]].center - center)
            if gap > tolerance:
                continue
            size, score, tail = best(j)
            back.append((tail, i, order[j]))
            candidate = (size + 1, score - gap, len(back) - 1)
            k = j + 1
            while k < len(state):
                state[k] = max(state[k], candidate)
                k += k & -k
    size, _, tail = best(len(order))
    matches = {}
    while tail:
        tail, i, j = back[tail]
        matches[i] = j
    require(len(matches) == len(set(matches.values())) == size, "Duplicated lexical alignment")
    return matches


def negative(token):
    return token in {"no", "not", "never", "cannot", "neither", "nor", "without"} or token.endswith("n't")


def fractions(data):
    return {k: fmean(v) for k, v in data.items() if v}


def retained(core, selected, original, heard, match):
    ids = {j for j, word in enumerate(heard) if word.row in selected}
    available = core.intersection(match)
    hits = {i for i in available if match[i] in ids}
    relevant = {i for i in core if original[i].surface not in IGNORE}
    negatives = {i for i in core if negative(original[i].surface)}
    record = {
        "ceiling": len(available) / len(core),
        "recall": len(hits) / len(core),
        "precision": len(hits) / len(ids) if ids else 0,
        "available_recall": len(hits) / len(available) if available else 0,
        "selected_words": len(ids),
    }
    if relevant:
        record["content_recall"] = len(relevant & hits) / len(relevant)
    if negatives:
        record["negation_ceiling"] = len(negatives & available) / len(negatives)
        record["negation_recall"] = len(negatives & hits) / len(negatives)
    return record


def selected(dataset, name):
    source_path = input_path(dataset, DEMO_ID)
    output = json.loads((location(dataset) / source_path.name).read_bytes())
    require(output["sha256"] == sha(source_path), "Mismatched prediction source")
    return output["views"][name]


def comparison(gold_rows, original, heard, manual, demo, match):
    results = {}
    for b, budget in enumerate(BUDGETS):
        for system in SYSTEMS:
            measures = defaultdict(list)
            for i, label in enumerate(gold_rows):
                if label.kind != "specific" or not label.core or label.unmatched:
                    continue
                core = {j for j, w in enumerate(original) if w.row in label.core}
                require(core, "No support words")
                ids = set(demo[i]["rows"][system][b])
                clean = set(manual[i]["rows"][system][b])
                metrics = retained(core, ids, original, heard, match)
                metrics["anonymous_reference_recall"] = fmean(original[j].row in clean for j in core)
                for key, val in metrics.items():
                    measures[key].append(val)
            result = fractions(measures)
            result["questions"] = len(measures["recall"])
            result["questions_with_negation"] = len(measures["negation_recall"])
            results[f"{system}/{budget}"] = result
    return results


def audit():
    require(sha(ARCHIVE) == ARCHIVE_SHA and sha(DEMO) == DEMO_SHA, "Demo source changed")
    note = json.loads(DEMO.read_bytes())
    with zipfile.ZipFile(ARCHIVE) as archive:
        meeting = json.loads(archive.read(f"{SOURCE}train/{DEMO_ID}.json"))
    annotations, _ = gold(meeting, Counter())
    original, counts = reference(meeting)
    heard = observed(note)
    overlap = competing_channels(original)
    units, queries = open_input(input_path("demo", DEMO_ID))
    require(all(word.speaker is None for word in units), "Unexpected ASR speaker cue")
    require(queries == open_input(input_path("train", DEMO_ID))[1], "Question identity")
    require(len(annotations) == len(queries), "Question count")
    view = [(v.text, v.start_ms, v.end_ms) for v in segment_note(note)]
    require(view == [(v.text, v.start_ms, v.end_ms) for v in units], "Segment identity")
    manual = selected("train", "anonymous")
    demo = selected("demo", "attributed")
    report = {
        "scope": "single_training_meeting_unknown_speakers_different_segmentation",
        "manual_sha256": sha(MANUAL),
        "recording_sha256": DEMO_SHA,
        "counts": dict(counts),
        "asr_rows": len(units),
        "asr_words": len(heard),
        "multi_channel_overlap_words": len(overlap),
        "clocks": {},
    }
    for gap in CLOCKS:
        aligned = match_words(original, heard, gap)
        report["clocks"][str(gap)] = {
            "aligned": len(aligned),
            "overlap_aligned": len(overlap.intersection(aligned)),
            "systems": comparison(annotations, original, heard, manual, demo, aligned),
        }
    return report
