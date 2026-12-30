from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data


PLAN = Path("experiments/policy/spokenwoz_link/plan.json")
PROTOCOL = "200dd0e6f14b887f641f2ffc26e2680471b4681d0f3d3e66afd50cdeea9d69b8"
SPEC = p87.json_object(p87.checked(PLAN, PROTOCOL, 32768))
CONFIG = SPEC["execution"]
WORK = Path(CONFIG["work"])
TRAIN = SPEC["train"]
FIXED = data.SPEC["source"]
LEXICAL = re.compile(r"\w+")
MAX_RECORD = 16 << 20


def identifier(raw):
    if type(raw) is not str:
        raise ValueError("Invalid dialogue identifier")
    name = raw.strip().casefold().removesuffix(".json")
    if not name or re.fullmatch(r"[a-z0-9_-]+", name) is None:
        raise ValueError("Invalid dialogue identifier")
    return name


def validation(path, size, blob, count):
    raw = p87.read(path, size)
    if len(raw) != size or hashlib.sha1(f"blob {size}\0".encode() + raw).hexdigest() != blob:
        raise ValueError("Development blob mismatch")
    names = [identifier(line) for line in raw.decode("utf-8").splitlines()]
    if len(names) != count or len(set(names)) != count:
        raise ValueError("Development membership mismatch")
    return set(names)


def development():
    spec = TRAIN["development"]
    return validation(Path(TRAIN["root"]) / spec["name"], spec["bytes"], spec["git_blob"], TRAIN["exclude"])


class Cursor:
    def __init__(self, file, size):
        self.file, self.size = file, size
        self.text, self.at = "", 0

    def more(self):
        if len(self.text) - self.at > MAX_RECORD:
            raise ValueError("Unbounded JSON record")
        piece = self.file.read(self.size)
        self.text, self.at = self.text[self.at:] + piece, 0
        return bool(piece)

    def peek(self):
        while True:
            self.at = data.SPACE.match(self.text, self.at).end()
            if self.at < len(self.text):
                return self.text[self.at]
            if not self.more():
                return ""

    def expect(self, symbol):
        if self.peek() != symbol:
            raise ValueError("Invalid JSON container")
        self.at += 1

    def value(self):
        if not self.peek():
            raise ValueError("Missing JSON value")
        while True:
            try:
                result, self.at = data.DECODER.raw_decode(self.text, self.at)
                return result
            except json.JSONDecodeError:
                if not self.more():
                    raise ValueError("Incomplete JSON record") from None


def dialogues(file, expected, size=131072):
    parser = Cursor(file, size)
    parser.expect("{")
    seen = set()
    for i in range(expected):
        if i:
            parser.expect(",")
        key = identifier(parser.value())
        if key in seen:
            raise ValueError("Duplicate or aliased dialogue")
        seen.add(key)
        parser.expect(":")
        dialog = parser.value()
        if type(dialog) is not dict:
            raise ValueError("Missing call object")
        yield key, dialog
    parser.expect("}")
    if parser.peek():
        raise ValueError("Trailing JSON content")


def stream(path, size, sha, count, check=None):
    if not p87.local(path).is_file():
        raise ValueError("Missing corpus")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
        before = os.fstat(file.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != size:
            raise ValueError("Invalid source file")
        h = hashlib.sha256()
        while chunk := file.read(1 << 20):
            h.update(chunk)
            if check:
                check()
        if h.hexdigest() != sha:
            raise ValueError("Corpus digest mismatch")
        file.seek(0)
        with io.TextIOWrapper(file, "utf-8", newline="") as text:
            for key, row in dialogues(text, count):
                if check:
                    check()
                yield key, row
            after = os.fstat(file.fileno())
            if (
                not os.path.samestat(before, path.stat()) or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns or after.st_ctime_ns != before.st_ctime_ns
            ):
                raise ValueError("Source changed during pass")


def train_stream(check):
    spec = TRAIN["data"]
    return stream(Path(TRAIN["root"]) / spec["name"], spec["bytes"], spec["sha256"], TRAIN["calls"], check)


def held_stream(check):
    path = p87.local(Path(FIXED["path"]))
    size = path.stat().st_size
    if size > FIXED["max_bytes"] or FIXED["sha256"] != SPEC["held"]["sha256"]:
        raise ValueError("Incorrect Fixed binding")
    return stream(path, size, FIXED["sha256"], SPEC["held"]["calls"], check)


def training_calls(check):
    omit = development()
    seen = set()
    for name, row in train_stream(check):
        if name in omit:
            seen.add(name)
        else:
            yield row
    if seen != omit:
        raise ValueError("Unknown development identifier")


def key_of(value):
    return data.digest(data.canonical(value))


@dataclass(frozen=True, slots=True)
class Cell:
    memory: tuple[tuple[str | None, str], ...]
    query: str

    def __post_init__(self):
        if not 1 <= len(self.memory) <= 3 or type(self.query) is not str or data.mask(self.query) != self.query:
            raise ValueError("Malformed query")
        for index, (question, reply) in enumerate(self.memory):
            if (
                (question is None) != (index == 0) or type(reply) is not str or data.mask(reply) != reply
                or question is not None and (type(question) is not str or data.mask(question) != question)
            ):
                raise ValueError("Unmasked or unpaired caller content")

    @property
    def prompt(self):
        return data.Prompt("\n".join(reply for _, reply in self.memory), self.query)

    def encoded(self):
        return data.canonical({"memory": self.memory, "query": self.query})

    def key(self):
        return data.digest(self.encoded())

    def history_key(self):
        return key_of([data.words(reply) for _, reply in self.memory])

    def texts(self):
        return {self.query} | {text for pair in self.memory for text in pair if text is not None}


def cells(window):
    queries = [window.cells[0].request]
    if window.kind == "quartet":
        queries.append(window.cells[1].request)
    result = []
    for prompt in window.cells:
        replies = prompt.history.split("\n")
        history = tuple(zip([None, *queries[:len(replies) - 1]], replies, strict=True))
        cell = Cell(history, prompt.request)
        if cell.prompt != prompt:
            raise ValueError("P87 prompt mismatch")
        result.append(cell)
    return tuple(result)


def unseen(group, training_histories):
    return all(cell.history_key() not in training_histories for cell in group)


def unpack(raw):
    rows, previous = [], ""
    for line in raw.splitlines(keepends=True):
        obj = p87.json_object(line)
        if (
            set(obj) != {"memory", "query"} or type(obj["memory"]) is not list
            or any(type(pair) is not list or len(pair) != 2 for pair in obj["memory"])
        ):
            raise ValueError("Unexpected model input")
        cell = Cell(tuple(map(tuple, obj["memory"])), obj["query"])
        current = cell.key()
        if cell.encoded() != line or current <= previous:
            raise ValueError("Invalid or duplicate cell")
        rows.append(cell)
        previous = current
    return tuple(rows)


def fingerprints(row):
    log = row["log"]
    if type(log) is dict:
        log = [log[str(j)] for j in range(len(log))]
    turn_tokens, caller, flat = [], [], []
    for turn in log:
        role = "a" if turn["metadata"] else "u"
        text = data.mask(unicodedata.normalize("NFKC", turn["text"]).casefold())
        tokens = LEXICAL.findall(text)
        turn_tokens.append((role, tokens))
        if role == "u":
            caller.extend(tokens)
        flat.extend(role + ":" + token for token in tokens)
    shingles = {
        hashlib.sha256(" ".join(flat[i:i + 5]).encode()).digest()[:12]
        for i in range(len(flat) - 4)
    }
    return key_of(turn_tokens), key_of(caller) if caller else None, shingles


class Contamination:
    def __init__(self):
        self.ids, self.calls, self.callers = set(), set(), set()
        self.shingles, self.postings = [], defaultdict(list)
        self.pairs, self.affected, self.matched = 0, set(), 0

    def add_fixed(self, name, row):
        full, caller, grams = fingerprints(row)
        self.ids.add(name)
        self.calls.add(full)
        if caller is not None:
            self.callers.add(caller)
        if len(grams) >= 30:
            index = len(self.shingles)
            self.shingles.append(grams)
            for gram in grams:
                self.postings[gram].append(index)

    def inspect(self, row):
        full, caller, grams = fingerprints(row)
        if full in self.calls or caller in self.callers:
            raise ValueError("Cross-split transcript duplicate")
        if len(grams) < 30:
            return
        unseen_words = sum(gram not in self.postings for gram in grams)
        if 10 * unseen_words > len(grams):
            return
        prefix = sorted(grams, key=lambda g: len(self.postings.get(g, ())))[:len(grams) // 10 + 1]
        candidates = {index for gram in prefix for index in self.postings.get(gram, ())}
        near = False
        for index in candidates:
            other = self.shingles[index]
            if 10 * min(len(grams), len(other)) < 9 * max(len(grams), len(other)):
                continue
            shared = len(grams & other)
            if 10 * shared >= 9 * (len(grams) + len(other) - shared):
                self.pairs += 1
                self.affected.add(index)
                near = True
        self.matched += near


def projection(population):
    types = {k: set() for k in ("history", "query", "reply", "pair", "input")}
    for row in population:
        types["history"].add(row.history_key())
        types["query"].add(key_of(data.words(row.query)))
        types["input"].add(row.key())
        for question, reply in row.memory:
            types["reply"].add(key_of(data.words(reply)))
            if question is not None:
                types["pair"].add(key_of((data.words(question), data.words(reply))))
    return types


def enumerate_cells(dialogs, remember=False):
    population, masks = set(), []

    def visit(call, turns, win):
        group = cells(win)
        population.update(group)
        if remember:
            masks.append((win.kind, tuple(cell.history_key() for cell in group)))

    survey, prompts = data.survey(dialogs, visit)
    stamp, size = hashlib.sha256(), 0
    for prompt in prompts:
        raw = prompt.encoded()
        stamp.update(raw)
        size += len(raw)
    probe = {"survey": survey, "inputs_sha256": stamp.hexdigest(), "bytes": size}
    return probe, tuple(sorted(population, key=Cell.key)), masks


def compare(training, fixed, development_ids):
    audit = Contamination()
    train_names = set()

    def test_rows():
        for name, row in fixed:
            name = identifier(name)
            if name in audit.ids:
                raise ValueError("Repeated test identifier")
            audit.add_fixed(name, row)
            yield row

    def training_rows():
        for name, row in training:
            name = identifier(name)
            if name in train_names or name in audit.ids:
                raise ValueError("Overlapping or repeated release identifier")
            train_names.add(name)
            if name not in development_ids:
                audit.inspect(row)
                yield row
        if not development_ids.issubset(train_names):
            raise ValueError("Development set outside release")

    held_report, held, masks = enumerate_cells(test_rows(), True)
    train_report, train, _ = enumerate_cells(training_rows())
    left, right = projection(train), projection(held)
    disjoint = Counter({"quartet": 0, "singleton": 0})
    for kind, histories in masks:
        disjoint[kind] += left["history"].isdisjoint(histories)
    overlap = {
        "ids": 0, "full_calls": 0, "caller_transcripts": 0, "near_pairs": audit.pairs,
        "near_train_calls": audit.matched, "near_fixed_calls": len(audit.affected),
        "distinct": {
            key: {"train": len(left[key]), "held": len(right[key]), "shared": len(left[key] & right[key])}
            for key in left
        },
    }
    return {
        "train": train_report, "held": held_report, "overlap": overlap, "unseen": dict(disjoint),
        "excluded_dev": len(development_ids),
    }, {"train": train, "held": held}


def packet_path(split):
    if split not in ("train", "held"):
        raise ValueError("Invalid split")
    return WORK / (split + ".jsonl")


def population(split, report):
    info = report["packets"][split]
    raw = p87.checked(packet_path(split), info["sha256"], info["bytes"])
    packet = unpack(raw)
    if len(raw) != info["bytes"] or len(packet) != info["rows"]:
        raise ValueError("Changed P91 packet")
    return packet


def conduct(frozen, check):
    report, tables = compare(train_stream(check), held_stream(check), development())
    if (
        report["held"] != frozen or report["train"]["survey"]["counts"]["dialogs"] != TRAIN["training"]
        or len(p87.inputs(frozen)) != report["held"]["survey"]["unique_inputs"]
    ):
        raise ValueError("Changed P87 masks or split")
    report["packets"] = {}
    for split, packet in tables.items():
        check()
        raw = b"".join(cell.encoded() for cell in packet)
        path = packet_path(split)
        if path.exists():
            p87.checked(path, data.digest(raw), len(raw))
        else:
            p87.publish(path, raw)
        report["packets"][split] = {"bytes": len(raw), "sha256": data.digest(raw), "rows": len(packet)}
        if unpack(raw) != packet:
            raise ValueError("Input round trip failed")
    return report
