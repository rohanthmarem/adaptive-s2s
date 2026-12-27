from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

EXP = Path("experiments/encoder_v6")
PLAN = EXP / "turn_warning_plan.json"
CFG = json.loads(PLAN.read_bytes())
LOCK = CFG["locks"]
CACHE = Path("out/encoder_v6/lego")
ARCHIVE = CACHE / "LEGOv2.zip"
ARMS = ("joint", "v5", "acoustic_frames", "partial9", "partial12", "expand18")
WIDTH = CFG["features"]["words"]["width"]
END, GAP, TIMEOUT, NOT_VOICE, UNRATED = range(-1, -6, -1)
STATES = {"complete", "no match", "no input", ""}
OUTCOME = CFG["question"]


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(sha(path) == expected, "Input digest mismatch")
    return path


def archived_rows(archive, kind, expected):
    name = "LEGOv2/corpus/csv/" + kind + ".csv"
    with archive.open(name) as raw:
        require(
            hashlib.file_digest(raw, "sha256").hexdigest() == expected,
            "CSV digest mismatch",
        )
    with (
        archive.open(name) as binary,
        io.TextIOWrapper(binary, encoding="latin1", newline="") as stream,
    ):
        yield from csv.reader(stream, delimiter=";", escapechar="\\")


def tokenize(s):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def recognized(row):
    return tokenize(row[2]) if row[3] == "complete" else ()


def hash_word(words):
    return hashlib.sha256(" ".join(words).encode()).hexdigest() if words else ""


def logged_terms(row, current, previous):
    encoded = np.zeros(WIDTH, dtype=np.float32)

    def emit(namespace, term, value):
        token = hashlib.blake2s(f"{namespace}:{term}".encode(), digest_size=4).digest()
        bucket = int.from_bytes(token, "little")
        encoded[bucket % WIDTH] += value if bucket < 2**31 else -value

    for name, text in (
        ("prompt", tokenize(row[1])),
        ("current", current),
        ("previous", previous),
        ("parse", tokenize(row[32]) if current else ()),
    ):
        scale = 1 / math.sqrt(max(1, 2 * len(text) - 1))
        for j, word in enumerate(text):
            emit(name, word, scale)
            if j:
                emit(name, text[j - 1] + " " + word, scale)
    for key in (24, 25, 37, 38, 41, 46):
        emit(key, row[key], 0.5)
    return encoded / max(1e-8, math.sqrt(float(np.sum(encoded**2))))


def numeric(text):
    try:
        value = float(text)
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def emotion(text):
    if text in OUTCOME["positive"]:
        return 1
    if text in OUTCOME["negative"]:
        return 0
    require(text in OUTCOME["unrated"], "Unknown emotional state")
    return -1


def histories(values, call):
    previous = np.zeros_like(values)
    means = np.zeros_like(values)
    recent = np.zeros_like(values)
    starts = np.r_[0, np.flatnonzero(np.diff(call) != 0) + 1, len(call)]
    for a, b in pairwise(starts):
        observed = values[a:b]
        accum = np.vstack(
            [np.zeros(values.shape[1]), np.cumsum(observed, dtype=float, axis=0)]
        )
        past = np.arange(1, b - a)
        previous[a + 1 : b] = observed[:-1]
        means[a + 1 : b] = accum[past] / past[:, None]
        recent[a + 1 : b] = (accum[past] - accum[np.maximum(0, past - 3)]) / np.minimum(
            past, 3
        )[:, None]
    return previous, means, recent


class Prefix:
    def __init__(self):
        self.last_words = ()
        self.seen = Counter()
        self.attempts = []
        self.voices = 0
        self.last_position = -1
        self.last_time = 0.0
        self.last_activity = ""
        self.reprompt_count = 0

    def consume(self, row):
        status = row[3]
        require(status in STATES, "Unknown recognition status")
        position = int(row[47])
        voiced = status in {"complete", "no match"} and row[25] == "voice"
        complete = float(status == "complete")
        barge = float(row[16])
        reprompt = float(row[42])
        confidence = float(row[20]) if voiced else 0.0
        words = recognized(row) if voiced else ()
        features = None
        if voiced:
            t = numeric(row[39])
            earlier = self.attempts
            past = np.asarray(earlier or [[0.0] * 6])
            recent = past[-3:]
            repeats = self.seen[words] if words else 0
            overlap = len(set(words) & set(self.last_words)) / max(
                1, len(set(words) | set(self.last_words))
            )
            log = [
                complete,
                barge,
                confidence,
                confidence**2,
                reprompt,
                int(row[26]),
                int(row[33]),
                math.log1p(position),
                math.log1p(self.voices),
                math.log1p(len(earlier)),
                math.log1p(float(row[23])),
                math.log1p(t),
                math.log1p(float(row[30])),
                math.log1p(float(row[31])),
                math.log1p(float(row[40])),
                len(words),
                len(tokenize(row[32])) if complete else 0,
                row[37] == self.last_activity,
                self.voices == 0,
                math.log1p(repeats),
                bool(words) and words == self.last_words,
                overlap,
                math.log1p(self.reprompt_count),
                position - self.last_position,
                math.log1p(max(0, t - self.last_time))
                if math.isfinite(t - self.last_time)
                else math.nan,
                *past[-1],
                *past.mean(axis=0),
                *recent.mean(axis=0),
                *np.log1p(past.sum(axis=0)[:4]),
            ]
            features = (log, logged_terms(row, words, self.last_words))
            self.voices += 1
            self.last_position = position
            self.last_time = t
            self.seen[words] += 1
            self.last_words = words
        self.reprompt_count += int(reprompt)
        self.last_activity = row[37]
        if status:
            self.attempts.append(
                [
                    complete,
                    float(status == "no match"),
                    float(status == "no input"),
                    barge,
                    reprompt,
                    confidence,
                ]
            )
        return features


@dataclass(frozen=True)
class OutcomeRow:
    turn: int
    status: str
    voice: bool
    rating: int


def outcomes(rows):
    result = []
    pending = False
    last = -1
    for row in rows:
        if pending and row.turn != last + 1:
            result.append(GAP)
            pending = False
        if pending and row.status:
            if row.status == "no input":
                result.append(TIMEOUT)
            elif not row.voice:
                result.append(NOT_VOICE)
            else:
                result.append(row.rating if row.rating >= 0 else UNRATED)
            pending = False
        if row.voice:
            pending = True
        last = row.turn
    if pending:
        result.append(END)
    return result


def recount(rows):
    result = []
    for i, anchor in enumerate(rows):
        if not anchor.voice:
            continue
        for j in range(i + 1, len(rows)):
            future = rows[j]
            if future.turn != anchor.turn + j - i:
                result.append(GAP)
                break
            if not future.status:
                continue
            if future.status == "no input":
                result.append(TIMEOUT)
            elif future.voice:
                result.append(UNRATED if future.rating < 0 else future.rating)
            else:
                result.append(NOT_VOICE)
            break
        else:
            result.append(END)
    return result


@dataclass(frozen=True)
class Corpus:
    day: np.ndarray
    call: np.ndarray
    target: np.ndarray
    current: np.ndarray
    recognized: np.ndarray
    first: np.ndarray
    blocks: dict


def interaction_data(archive, metadata, source):
    positions = {(m["call"], m["turn"]): i for i, m in enumerate(metadata)}
    keys = sorted({m["call"] for m in metadata})
    sessions = {k: i for i, k in enumerate(keys)}
    schedules = sorted({m["file"].split("/")[0] for m in metadata})
    call_days = {}
    context = {}
    entries = {k: [] for k in keys}
    used = set()
    log = []
    indices = []
    day = []
    call = []
    words = np.empty((CFG["known"]["current_voice_clips"], WIDTH), dtype=np.float32)
    count = 0
    for r in archived_rows(archive, "interactions", source["csv"]):
        count += 1
        require(len(r) == 60, "Unexpected interaction record")
        c = int(r[0])
        if c not in sessions:
            continue
        turn = int(r[47])
        if c not in context:
            context[c] = Prefix()
        source_rows = entries[c]
        require(not source_rows or source_rows[-1].turn < turn, "Inverted chronology")
        available = {k: r[k] for k in CFG["features"]["indices_zero_based"]}
        features = context[c].consume(available)
        if r[3] in ("complete", "no match"):
            idx = positions[c, turn]
            m = metadata[idx]
            require(
                idx not in used
                and m["file"] == r[54]
                and m["barge_in"] == int(r[16])
                and m["low_asr_confidence"] == -float(r[20])
                and m["asr"] == hash_word(recognized(r)),
                "Log and audio mismatch",
            )
            used.add(idx)
            date = schedules.index(r[54].split("/")[0])
            require(call_days.setdefault(c, date) == date, "Call crossed days")
            if features is not None:
                words[len(indices)] = features[1]
                log.append(features[0])
                indices.append(idx)
                day.append(date)
                call.append(sessions[c])
        else:
            require(
                (c, turn) not in positions and features is None, "Unexpected recording"
            )
        source_rows.append(
            OutcomeRow(
                turn,
                r[3],
                features is not None,
                emotion(r[55]) if features is not None else -1,
            )
        )
    require(
        count == source["rows"]
        and len(used) == len(metadata)
        and len(indices) == len(words),
        "Incomplete interaction table",
    )
    require(
        len(keys) == source["calls"] and len(schedules) == CFG["known"]["days"],
        "Invalid groups",
    )
    order = np.argsort(indices)
    ordered = np.array(indices)[order]
    current = []
    targets = []
    aligned = []
    for key, rows in entries.items():
        aligned.extend(positions[key, r.turn] for r in rows if r.voice)
        labels = outcomes(rows)
        require(labels == recount(rows), "Future offset audit failed")
        targets.extend(labels)
        current.extend(r.rating for r in rows if r.voice)
    require(
        len(targets) == len(indices) and np.array_equal(ordered, aligned),
        "Target order mismatch",
    )
    require(
        len(set(call)) == len(keys) - CFG["partition"]["excluded_dtmf_only_calls"],
        "Spoken call count drift",
    )
    return (
        ordered,
        np.array(day)[order],
        np.array(call)[order],
        np.array(targets),
        np.array(current),
        np.asarray(log, float)[order],
        words[order],
    )


def low_cost(archive, index, indices):
    meta = index["meta"]
    lookup = {(r["call"], r["file"]): i for i, r in enumerate(meta)}
    praat = np.empty((len(meta), 53), float)
    for r in archived_rows(archive, "acoustics", LOCK["praat"]):
        require(len(r) == 55, "Unexpected acoustic width")
        praat[lookup.pop((int(r[0]), r[1]))] = [numeric(x) for x in r[2:]]
    require(not lookup, "Incomplete acoustic summaries")
    cue = np.empty((len(meta), 20), float)
    pos = 0
    for part in index["shards"]:
        with np.load(
            checked(CACHE / part["name"], part["sha"]), allow_pickle=False
        ) as pack:
            x = pack["x"]
            ticks = pack["ticks"]
        start = 0
        require(
            len(ticks) == part["clips"] and x.shape == (4 * sum(ticks), 42),
            "Unexpected frame order",
        )
        for size in ticks:
            length = math.ceil(meta[pos]["length"] * 50 - 1e-9)
            stop = start + int(size) * 4
            require(0 <= stop - start - length <= 3 and length > 0, "Duration mismatch")
            frames = x[start : start + length, -10:].astype(float)
            cue[pos] = np.r_[frames.mean(axis=0), frames.std(axis=0)]
            start = stop
            pos += 1
    require(pos == len(meta) and np.isfinite(cue).all(), "Nonfinite cached audio")
    level = np.array(
        [[math.log(r["length"]), math.log(max(1e-8, r["rms"]))] for r in meta]
    )
    cheap = np.column_stack((level, praat, np.isnan(praat).any(axis=1), cue))
    return cheap[indices], np.column_stack(
        (level, cue[:, [0, 1, 3, 4, 5, 6, 10, 11, 14]])
    )[indices]


def read():
    source = json.loads(checked(EXP / "lego_plan.json", LOCK["plan"]).read_bytes())
    seal = json.loads(
        checked(EXP / "lego_predictions.json", LOCK["predictions"]).read_bytes()
    )
    checked(EXP / "lego_eval.json", LOCK["scores"])
    checked(Path("scripts/v6_lego.py"), LOCK["source"])
    checked(Path("scripts/v6_lego_score.py"), LOCK["scorer"])
    index = json.loads(checked(CACHE / "index.json", seal["index"]).read_bytes())
    require(
        seal["plan"] == LOCK["plan"] == index["plan"]
        and seal["readout"] == LOCK["scorer"]
        and index["source"] == LOCK["source"]
        and set(seal["predictions"]) == set(ARMS),
        "Source mismatch",
    )
    with zipfile.ZipFile(checked(ARCHIVE, source["archive"])) as archive:
        indices, day, call, target, current, log, words = interaction_data(
            archive, index["meta"], source
        )
        cheap, low = low_cost(archive, index, indices)
    first = np.r_[True, call[1:] != call[:-1]]
    require(
        np.bincount(day[first]).tolist()
        == CFG["partition"]["voice_calls_before_outcome_censoring"]
        and len(call) == CFG["known"]["current_voice_clips"],
        "Missing spoken calls",
    )
    previous, means, recent = histories(low, call)
    delta = low - means
    delta[first] = 0
    blocks = {
        "log": log,
        "words": words,
        "cheap": cheap,
        "cheap_history": np.column_stack((previous, means, recent, delta)),
    }
    for name in ARMS:
        with np.load(
            checked(CACHE / (name + ".npz"), seal["predictions"][name]),
            allow_pickle=False,
        ) as pack:
            require(
                str(pack["index"]) == seal["index"]
                and json.loads(str(pack["inputs"])) == seal["sources"],
                "Bad transfer",
            )
            pred = pack["pred"].astype(float)
        require(
            pred.shape == (source["clips"], 3) and np.isfinite(pred).all(),
            "Incomplete forecast",
        )
        v = pred[indices]
        current_voice = np.column_stack((v, v[:, 1] - v[:, 0]))
        previous, means, _ = histories(current_voice, call)
        residual = current_voice - means
        residual[first] = 0
        blocks[name + "_past"] = np.column_stack((previous, means))
        blocks[name] = np.column_stack((current_voice, residual))
        if name == "joint":
            blocks["lag"] = np.column_stack((previous, previous - means))
    return Corpus(day, call, target, current, log[:, 0].astype(bool), first, blocks)
