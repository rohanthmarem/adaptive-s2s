import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from statistics import fmean

from reasoning_note_archive import RECORD, SPLITS, encode, require
from reasoning_note_data import input_path, open_input
from reasoning_note_labels import families, labels, people
from reasoning_note_metrics import groups_ci
from reasoning_note_replay import location, paths, verify
from reasoning_note_retrieve import terms

WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
LENGTH = 12
HALF = LENGTH // 2
DISTINCT = 8


def normalized(text):
    value = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return tuple(WORD.findall(value))


def one_edit(a, b):
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    for i, token in enumerate(a):
        if token != b[i]:
            if len(a) == len(b):
                return a[i + 1 :] == b[i + 1 :]
            return a[i:] == b[i + 1 :]
    return True


class Windows:
    def __init__(self):
        self.anchors = defaultdict(list)
        self.eligible = set()
        self.hits = defaultdict(set)
        self.boxes = 0

    def add(self, target, tokens):
        for j in range(len(tokens) - LENGTH + 1):
            window = tokens[j : j + LENGTH]
            if len(set(window)) < DISTINCT:
                continue
            self.boxes += 1
            self.eligible.add(target)
            self.anchors[window[:HALF]].append((target, window, True))
            self.anchors[window[HALF:]].append((target, window, False))

    def inspect(self, origin, tokens, split):
        if len(tokens) < LENGTH - 1:
            return
        for i in range(len(tokens) - HALF + 1):
            anchor = tokens[i : i + HALF]
            for target, window, leading in self.anchors.get(anchor, ()):
                if origin == target:
                    continue
                group = "same" if origin[0] == target[0] else split
                if target in self.hits[group]:
                    continue
                for width in (LENGTH, LENGTH - 1, LENGTH + 1):
                    start = i if leading else i + HALF - width
                    if 0 <= start and start + width <= len(tokens):
                        if one_edit(window, tokens[start : start + width]):
                            self.hits[group].add(target)
                            break


class Questions:
    def __init__(self):
        self.actual = defaultdict(list)
        self.index = defaultdict(set)
        self.content = {}
        self.hits = defaultdict(set)

    def add(self, key, text):
        phrase = normalized(text)
        self.actual[phrase].append(key)
        words = frozenset(terms(phrase))
        if len(words) >= 4:
            self.content[key] = words
            for word in words:
                self.index[word].add(key)

    def inspect(self, origin, text, split):
        phrase = normalized(text)
        for key in self.actual.get(phrase, ()):
            if key != origin:
                group = "same" if key[0] == origin[0] else split
                self.hits[group, "exact"].add(key)
        candidate = set(terms(phrase))
        if len(candidate) < 4:
            return
        possible = Counter()
        for t in candidate:
            possible.update(self.index.get(t, ()))
        for key, shared in possible.items():
            union = len(candidate) + len(self.content[key]) - shared
            if key != origin and 5 * shared >= 4 * union:
                group = "same" if key[0] == origin[0] else split
                self.hits[group, "near"].add(key)


def score_pair(core, chosen):
    return 2 * len(core.intersection(chosen)) / (len(core) + len(chosen))


def held_inputs():
    windows = Windows()
    queries = Questions()
    groups = {}
    scores = {}
    core_ids = {}
    target_units = set()
    meetings, actors, _ = people()
    team = families("test", meetings, actors)
    for name, gold, _, _ in labels("test"):
        path = input_path("test", name)
        units, questions = open_input(path)
        pred = json.loads((location("test") / path.name).read_bytes())
        rows = pred["views"]["attributed"]
        groups[path.stem] = team[name]
        for i, (q, label) in enumerate(zip(questions, gold, strict=True)):
            if label.kind != "specific" or not label.core or label.unmatched:
                continue
            key = path.stem, i
            queries.add(key, q)
            row = rows[i]["rows"]
            scores[key] = tuple(score_pair(label.core, row[m][0]) for m in ("near", "bm25"))
            core_ids[key] = {(path.stem, j) for j in label.core}
            for target in core_ids[key] - target_units:
                windows.add(target, normalized(units[target[1]].text))
            target_units.update(core_ids[key])
    return windows, queries, groups, scores, core_ids, target_units


def paired(scores, groups, excluded):
    by_meeting = defaultdict(list)
    for key, pair in scores.items():
        if key not in excluded:
            by_meeting[key[0]].append(pair)
    means = {}
    for key, rows in by_meeting.items():
        x, y = zip(*rows, strict=True)
        means[key] = fmean(x), fmean(y)
    report = {
        "retained": len(scores) - len(excluded),
        "meetings": len(means),
        "excluded": len(excluded),
    }
    if not means:
        return report
    report.update(near=fmean(v[0] for v in means.values()), bm25=fmean(v[1] for v in means.values()))
    if len({groups[k] for k in means}) >= 2:
        report["gain"] = groups_ci({k: a - b for k, (a, b) in means.items()}, groups)
    return report


def audit():
    verify("test")
    windows, queries, groups, scores, core, target_units = held_inputs()
    signatures = defaultdict(list)
    for split in SPLITS:
        for path, _ in paths(split):
            units, questions = open_input(path)
            digest = hashlib.sha256()
            for j, row in enumerate(units):
                tokens = normalized(row.text)
                digest.update(encode(tokens))
                windows.inspect((path.stem, j), tokens, split)
            signatures[digest.digest()].append(split)
            for i, q in enumerate(questions):
                queries.inspect((path.stem, i), q, split)
    results = {
        "meeting_repeats": sum(len(v) > 1 for v in signatures.values()),
        "held_questions": len(scores),
        "at_least_four_content_terms": len(queries.content),
        "unique_held_core_rows": len(target_units),
        "core_rows_with_eligible_window": len(windows.eligible),
        "eligible_windows": windows.boxes,
        "duplicate_counts": {},
        "paired": {"all": paired(scores, groups, set())},
    }
    for group in (*SPLITS, "same"):
        events = windows.hits[group]
        results["duplicate_counts"][group] = {
            "exact_question": len(queries.hits[group, "exact"]),
            "near_including_exact": len(queries.hits[group, "near"]),
            "core_rows": len(events),
            "questions_with_core_overlap": sum(bool(v & events) for v in core.values()),
        }
    prior = set()
    for split in ("train", "val"):
        prior.update(queries.hits[split, "exact"] | queries.hits[split, "near"])
    support = windows.hits["train"] | windows.hits["val"]
    supersets = {k for k, v in core.items() if v & support}
    all_support = set().union(*windows.hits.values())
    same_panel = set().union(*queries.hits.values()) | {
        k for k, v in core.items() if v & all_support
    }
    for key, excluded in (
        ("without_prior_questions", prior),
        ("without_prior_support", supersets),
        ("without_either", prior | supersets),
        ("without_any_repetition", same_panel),
    ):
        results["paired"][key] = paired(scores, groups, excluded)
    released = json.loads((RECORD / "note_results.json").read_bytes())
    for arm in ("near", "bm25"):
        ref = released["test"]["cells"][f"attributed/specific/512/{arm}"]
        check = results["paired"]["all"]
        require(check["retained"] == ref["items"] and abs(check[arm] - ref["f1"]) < 1e-7, "Independent F1 mismatch")
    return results
